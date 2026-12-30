// Clean-room M3TiS x86-64 AVX2+FMA+F16C Async Hybrid CPU EXL3 (MCG codebook) MoE Engine.
// Executes Tier-2 Pinned-RAM-resident EXL3 experts directly on background host CPU cores
// CONCURRENTLY with NVMe io_uring reads and RTX 3090 Tensor Core VRAM MoE execution — eliminating
// 6-9 MiB PCIe transfers and Tier-1 VRAM evictions!
//
// Microarchitectural tuning for Intel 13th Gen i5-13600K (6 P-cores + 8 E-cores, 74 GB/s DDR5):
// - 64-byte cache-line padded atomics (zero MESI false sharing!).
// - Only ONE internal barrier per batch:
//     * Prep `xh_g`/`xh_u` inline for single-expert batches (~3 us), parallelized only when `n_jobs >= 3`.
//     * Phase 0: Fused Gate+Up (2-tile register-resident AVX2+F16C) + L1-resident FWHT128 + SwiGLU + FWHT128 -> `xd`.
//     * Phase 1: Fused Down (2-tile register-resident AVX2+F16C) + L1-resident FWHT128 + weighted sum -> `out_f32`.
// - Non-blocking `submit_async` returns in <2 us so the main thread immediately drives NVMe + GPU!
//
// `Mul1Pool` below runs MUL1 experts (Qwen3.5-MoE / Ornith) for hybrid verify waves. Compile this file with
// `-ffp-contract=off`: its rounding steps are written out as separate operations.

#include "cpu_pool.h"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace m3tis_cpu {

static constexpr float HAD_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr int MAX_TOTAL_ROWS = 16;
static constexpr int MAX_JOB_ROWS = 8;
static constexpr int MAX_JOBS = 64;

struct alignas(64) PaddedAtomicInt {
    std::atomic<int> v{0};
};

struct alignas(64) PaddedAtomicU64 {
    std::atomic<uint64_t> v{0};
};

struct alignas(64) PaddedAtomicBool {
    std::atomic<bool> v{false};
};

struct CpuExl3ExpertJob {
    const uint32_t* gate_t;
    const uint32_t* up_t;
    const uint32_t* down_t;
    const uint16_t* suh_g;
    const uint16_t* suh_u;
    const uint16_t* svh_g;
    const uint16_t* svh_u;
    const uint16_t* suh_d;
    const uint16_t* svh_d;
    int32_t k2_g;
    int32_t k2_u;
    int32_t k2_d;
    int32_t num_rows;
    int32_t row_idx[MAX_JOB_ROWS];
    float row_wt[MAX_JOB_ROWS];
};

static inline float bf16_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) return x;
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t r = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    float out;
    std::memcpy(&out, &r, 4);
    return out;
}

static inline void fwht128_avx2(float* p) {
    __m256 v[16];
    for (int i = 0; i < 16; ++i) v[i] = _mm256_loadu_ps(p + i * 8);

    for (int i = 0; i < 8; ++i) {
        __m256 a = _mm256_add_ps(v[i], v[i + 8]);
        __m256 b = _mm256_sub_ps(v[i], v[i + 8]);
        v[i] = a;
        v[i + 8] = b;
    }
    for (int g = 0; g < 16; g += 8) {
        for (int i = 0; i < 4; ++i) {
            __m256 a = _mm256_add_ps(v[g + i], v[g + i + 4]);
            __m256 b = _mm256_sub_ps(v[g + i], v[g + i + 4]);
            v[g + i] = a;
            v[g + i + 4] = b;
        }
    }
    for (int g = 0; g < 16; g += 4) {
        for (int i = 0; i < 2; ++i) {
            __m256 a = _mm256_add_ps(v[g + i], v[g + i + 2]);
            __m256 b = _mm256_sub_ps(v[g + i], v[g + i + 2]);
            v[g + i] = a;
            v[g + i + 2] = b;
        }
    }
    for (int g = 0; g < 16; g += 2) {
        __m256 a = _mm256_add_ps(v[g], v[g + 1]);
        __m256 b = _mm256_sub_ps(v[g], v[g + 1]);
        v[g] = a;
        v[g + 1] = b;
    }

    const __m256 scale = _mm256_set1_ps(HAD_SCALE);
    for (int i = 0; i < 16; ++i) {
        __m256 x = v[i];
        __m256 s4 = _mm256_permute2f128_ps(x, x, 0x01);
        x = _mm256_blend_ps(_mm256_add_ps(x, s4), _mm256_sub_ps(s4, x), 0xF0);
        __m256 s2 = _mm256_permute_ps(x, 0x4E);
        x = _mm256_blend_ps(_mm256_add_ps(x, s2), _mm256_sub_ps(s2, x), 0xCC);
        __m256 s1 = _mm256_permute_ps(x, 0xB1);
        x = _mm256_blend_ps(_mm256_add_ps(x, s1), _mm256_sub_ps(s1, x), 0xAA);
        _mm256_storeu_ps(p + i * 8, _mm256_mul_ps(x, scale));
    }
}

static inline __m256 decode8_mcg(__m256i s8) {
    const __m256i mul_c = _mm256_set1_epi32((int)0xCBAC1FEDu);
    const __m256i and_c = _mm256_set1_epi32((int)0x8FFF8FFFu);
    const __m256i xor_c = _mm256_set1_epi32((int)0x3B603B60u);
    const __m256i shuf = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15
    );
    __m256i x = _mm256_xor_si256(_mm256_and_si256(_mm256_mullo_epi32(s8, mul_c), and_c), xor_c);
    __m256i p = _mm256_shuffle_epi8(x, shuf);
    __m256i lh = _mm256_permute4x64_epi64(p, 0xD8);
    __m128i lo16 = _mm256_castsi256_si128(lh);
    __m128i hi16 = _mm256_extracti128_si256(lh, 1);
    return _mm256_add_ps(_mm256_cvtph_ps(lo16), _mm256_cvtph_ps(hi16));
}

// Eight MUL1 weights, bit for bit `decode2_mul1` of exl3_moe.cu: the four bytes of `s * 0x83DCD12D` sum to
// `b`, and the weight is `(1024 + b) * K_INV + K_BIAS` rounded once to binary16.
static inline __m256 decode8_mul1(__m256i s8) {
    constexpr float K_INV = 0x1.bb8p-8f;   // binary16 0x1EEE
    constexpr float K_BIAS = -0x1.4c4p+3f; // binary16 0xC931
    const __m256i x = _mm256_mullo_epi32(s8, _mm256_set1_epi32((int)0x83DCD12Du));
    const __m256i ones = _mm256_set1_epi8(1);
    // The bits of 2^23 + 1024, so the sum lands in the mantissa of a float.
    const __m256i base = _mm256_set1_epi32(0x4B000400);
#ifdef __AVXVNNI__
    const __m256i sum = _mm256_dpbusd_avx_epi32(base, x, ones);
#else
    const __m256i sum =
        _mm256_add_epi32(base, _mm256_madd_epi16(_mm256_maddubs_epi16(x, ones), _mm256_set1_epi16(1)));
#endif
    const __m256 h = _mm256_sub_ps(_mm256_castsi256_ps(sum), _mm256_set1_ps(0x1p23f));
    // Both products are exact, so `wide` is the exact weight times 2^13. Adding the weight itself drops its
    // 13 low bits with ties to even, and the difference is the weight in binary16 precision.
    const __m256 wide = _mm256_fmadd_ps(h, _mm256_set1_ps(8192.f * K_INV), _mm256_set1_ps(8192.f * K_BIAS));
    const __m256 sum13 = _mm256_fmadd_ps(h, _mm256_set1_ps(8193.f * K_INV), _mm256_set1_ps(8193.f * K_BIAS));
    return _mm256_sub_ps(sum13, wide);
}

enum Codebook { MCG = 1, MUL1 = 2 };

template <Codebook CB>
static inline __m256 decode8(__m256i s8) {
    if constexpr (CB == MCG) return decode8_mcg(s8);
    else return decode8_mul1(s8);
}

template <int POS>
static inline __m256i extract_win16(__m256i hi32, __m256i lo32, __m256i mask16) {
    if constexpr (POS == 0) {
        return _mm256_srli_epi32(hi32, 16);
    } else if constexpr (POS < 16) {
        return _mm256_and_si256(_mm256_srli_epi32(hi32, 16 - POS), mask16);
    } else if constexpr (POS == 16) {
        return _mm256_and_si256(hi32, mask16);
    } else if constexpr (POS < 32) {
        __m256i a = _mm256_slli_epi32(hi32, POS - 16);
        __m256i b = _mm256_srli_epi32(lo32, 48 - POS);
        return _mm256_and_si256(_mm256_or_si256(a, b), mask16);
    } else if constexpr (POS == 32) {
        return _mm256_srli_epi32(lo32, 16);
    } else if constexpr (POS < 48) {
        return _mm256_and_si256(_mm256_srli_epi32(lo32, 48 - POS), mask16);
    } else {
        return _mm256_and_si256(lo32, mask16);
    }
}

template <Codebook CB, int M, int OFF, int STEP, int Q>
static inline void accum_q_group(
    __m256i hi32,
    __m256i lo32,
    __m256i mask16,
    const float* const (&xk)[M],
    __m256 (&acc0)[M],
    __m256 (&acc1)[M]
) {
    constexpr int R0 = 2 * Q;
    constexpr int R1 = 2 * Q + 1;
    constexpr int R2 = 2 * Q + 8;
    constexpr int R3 = 2 * Q + 9;
    {
        __m256 w = decode8<CB>(extract_win16<OFF + 0 * STEP>(hi32, lo32, mask16));
        for (int r = 0; r < M; ++r) acc0[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(xk[r] + R0), w, acc0[r]);
    }
    {
        __m256 w = decode8<CB>(extract_win16<OFF + 1 * STEP>(hi32, lo32, mask16));
        for (int r = 0; r < M; ++r) acc0[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(xk[r] + R1), w, acc0[r]);
    }
    {
        __m256 w = decode8<CB>(extract_win16<OFF + 2 * STEP>(hi32, lo32, mask16));
        for (int r = 0; r < M; ++r) acc0[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(xk[r] + R2), w, acc0[r]);
    }
    {
        __m256 w = decode8<CB>(extract_win16<OFF + 3 * STEP>(hi32, lo32, mask16));
        for (int r = 0; r < M; ++r) acc0[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(xk[r] + R3), w, acc0[r]);
    }
    {
        __m256 w = decode8<CB>(extract_win16<OFF + 4 * STEP>(hi32, lo32, mask16));
        for (int r = 0; r < M; ++r) acc1[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(xk[r] + R0), w, acc1[r]);
    }
    {
        __m256 w = decode8<CB>(extract_win16<OFF + 5 * STEP>(hi32, lo32, mask16));
        for (int r = 0; r < M; ++r) acc1[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(xk[r] + R1), w, acc1[r]);
    }
    {
        __m256 w = decode8<CB>(extract_win16<OFF + 6 * STEP>(hi32, lo32, mask16));
        for (int r = 0; r < M; ++r) acc1[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(xk[r] + R2), w, acc1[r]);
    }
    {
        __m256 w = decode8<CB>(extract_win16<OFF + 7 * STEP>(hi32, lo32, mask16));
        for (int r = 0; r < M; ++r) acc1[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(xk[r] + R3), w, acc1[r]);
    }
}

template <Codebook CB, int M>
static inline void tile_k2_4(
    const uint32_t* t,
    const float* const (&xk)[M],
    __m256 (&acc0)[M],
    __m256 (&acc1)[M]
) {
    const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
    __m256 v0 = _mm256_loadu_ps(reinterpret_cast<const float*>(t));
    __m256 v1 = _mm256_loadu_ps(reinterpret_cast<const float*>(t + 8));

    __m256i evens = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(v0, v1, 0x88)), 0xD8);
    __m256i odds = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(v0, v1, 0xDD)), 0xD8);
    __m256i odds_r1 = _mm256_permutevar8x32_epi32(odds, _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6));
    __m256i evens_l1 = _mm256_permutevar8x32_epi32(evens, _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0));

    accum_q_group<CB, M, 18, 2, 0>(odds_r1, evens, mask16, xk, acc0, acc1);
    accum_q_group<CB, M, 2, 2, 1>(evens, odds, mask16, xk, acc0, acc1);
    accum_q_group<CB, M, 18, 2, 2>(evens, odds, mask16, xk, acc0, acc1);
    accum_q_group<CB, M, 2, 2, 3>(odds, evens_l1, mask16, xk, acc0, acc1);
}

template <Codebook CB, int M>
static inline void tile_k2_6(
    const uint32_t* t,
    const float* const (&xk)[M],
    __m256 (&acc0)[M],
    __m256 (&acc1)[M]
) {
    const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t));
    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 8));
    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 16));

    __m256i w0 = _mm256_blend_epi32(
        _mm256_blend_epi32(
            _mm256_permutevar8x32_epi32(v0, _mm256_setr_epi32(0, 3, 6, 0, 0, 0, 0, 0)),
            _mm256_permutevar8x32_epi32(v1, _mm256_setr_epi32(0, 0, 0, 1, 4, 7, 0, 0)),
            0x38
        ),
        _mm256_permutevar8x32_epi32(v2, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 2, 5)),
        0xC0
    );
    __m256i w1 = _mm256_blend_epi32(
        _mm256_blend_epi32(
            _mm256_permutevar8x32_epi32(v0, _mm256_setr_epi32(1, 4, 7, 0, 0, 0, 0, 0)),
            _mm256_permutevar8x32_epi32(v1, _mm256_setr_epi32(0, 0, 0, 2, 5, 0, 0, 0)),
            0x18
        ),
        _mm256_permutevar8x32_epi32(v2, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 3, 6)),
        0xE0
    );
    __m256i w2 = _mm256_blend_epi32(
        _mm256_blend_epi32(
            _mm256_permutevar8x32_epi32(v0, _mm256_setr_epi32(2, 5, 0, 0, 0, 0, 0, 0)),
            _mm256_permutevar8x32_epi32(v1, _mm256_setr_epi32(0, 0, 0, 3, 6, 0, 0, 0)),
            0x1C
        ),
        _mm256_permutevar8x32_epi32(v2, _mm256_setr_epi32(0, 0, 0, 0, 0, 1, 4, 7)),
        0xE0
    );
    __m256i w2_r1 = _mm256_permutevar8x32_epi32(w2, _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6));

    accum_q_group<CB, M, 19, 3, 0>(w2_r1, w0, mask16, xk, acc0, acc1);
    accum_q_group<CB, M, 11, 3, 1>(w0, w1, mask16, xk, acc0, acc1);
    accum_q_group<CB, M, 3, 3, 2>(w1, w2, mask16, xk, acc0, acc1);
    accum_q_group<CB, M, 27, 3, 3>(w1, w2, mask16, xk, acc0, acc1);
}

// 4 bits per weight: word `4 * c + q` ends in the eight states of column `c`'s row group `q`.
template <Codebook CB, int M>
static inline void tile_k2_8(
    const uint32_t* t,
    const float* const (&xk)[M],
    __m256 (&acc0)[M],
    __m256 (&acc1)[M]
) {
    const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 8));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 16));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 24));

    const __m256i lo01 = _mm256_unpacklo_epi32(v0, v1), hi01 = _mm256_unpackhi_epi32(v0, v1);
    const __m256i lo23 = _mm256_unpacklo_epi32(v2, v3), hi23 = _mm256_unpackhi_epi32(v2, v3);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i w0 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(lo01, lo23), order);
    const __m256i w1 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(lo01, lo23), order);
    const __m256i w2 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(hi01, hi23), order);
    const __m256i w3 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(hi01, hi23), order);
    const __m256i w3_r1 = _mm256_permutevar8x32_epi32(w3, _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6));

    accum_q_group<CB, M, 20, 4, 0>(w3_r1, w0, mask16, xk, acc0, acc1);
    accum_q_group<CB, M, 20, 4, 1>(w0, w1, mask16, xk, acc0, acc1);
    accum_q_group<CB, M, 20, 4, 2>(w1, w2, mask16, xk, acc0, acc1);
    accum_q_group<CB, M, 20, 4, 3>(w2, w3, mask16, xk, acc0, acc1);
}

template <Codebook CB>
static inline void tile_generic(
    const uint32_t* t,
    int k2,
    int m,
    const float* const* xk,
    float out_acc[][16]
) {
    const int tw = 4 * k2;
    const int total_bits = tw * 32;
    auto stream_end = [k2](int p) -> int {
        return (k2 & 1) ? (((p + 1) * k2 - ((p + 1) & 1)) / 2) : ((p + 1) * (k2 / 2));
    };
    for (int lane = 0; lane < 32; ++lane) {
        for (int j = 0; j < 8; ++j) {
            int p = 8 * lane + j;
            int end = stream_end(p);
            int start = (end + total_bits - 16) % total_bits;
            int w0 = start >> 5;
            int off = start & 31;
            uint64_t pair = (uint64_t(t[w0]) << 32) | uint64_t(t[(w0 + 1) % tw]);
            uint32_t st = (uint32_t)((pair >> (48 - off)) & 0xFFFFu);
            float w = _mm256_cvtss_f32(decode8<CB>(_mm256_set1_epi32((int)st)));
            int row = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
            int col = (lane >> 2) + 8 * (j >> 2);
            for (int r = 0; r < m; ++r) {
                out_acc[r][col] += xk[r][row] * w;
            }
        }
    }
}

template <Codebook CB, int K2, int M>
static void matmul_chunk128_specialized(
    const uint32_t* T,
    int kt,
    int nt,
    int ni0,
    const float* const (&x_rows)[M],
    float (&z_out)[M][128]
) {
    constexpr int TW = 4 * K2;
    const size_t kstride = (size_t)nt * (size_t)TW;
    alignas(32) float buf[8][M][16];
    std::memset(buf, 0, sizeof(buf));
    const uint32_t* base = T + (size_t)ni0 * TW;
    for (int ki = 0; ki < kt; ++ki) {
        const float* xk[M];
        for (int r = 0; r < M; ++r) xk[r] = x_rows[r] + ki * 16;
        const uint32_t* row_t = base + (size_t)ki * kstride;
        // Rows lie kilobytes apart, so the hardware prefetcher does not follow them.
        if (ki + 4 < kt) {
            const char* pf = reinterpret_cast<const char*>(row_t + 4 * kstride);
            for (size_t b = 0; b < 8 * TW * sizeof(uint32_t); b += 64) _mm_prefetch(pf + b, _MM_HINT_T0);
        }
        for (int ti = 0; ti < 8; ++ti) {
            __m256 a0[M], a1[M];
            for (int r = 0; r < M; ++r) {
                a0[r] = _mm256_load_ps(buf[ti][r]);
                a1[r] = _mm256_load_ps(buf[ti][r] + 8);
            }
            if constexpr (K2 == 4) {
                tile_k2_4<CB, M>(row_t + ti * TW, xk, a0, a1);
            } else if constexpr (K2 == 6) {
                tile_k2_6<CB, M>(row_t + ti * TW, xk, a0, a1);
            } else {
                static_assert(K2 == 8);
                tile_k2_8<CB, M>(row_t + ti * TW, xk, a0, a1);
            }
            for (int r = 0; r < M; ++r) {
                _mm256_store_ps(buf[ti][r], a0[r]);
                _mm256_store_ps(buf[ti][r] + 8, a1[r]);
            }
        }
    }
    for (int ti = 0; ti < 8; ++ti) {
        for (int r = 0; r < M; ++r) {
            std::memcpy(&z_out[r][ti * 16], buf[ti][r], 64);
        }
    }
}

template <Codebook CB, int K2, int M>
static void matmul_rows(const uint32_t* T, int kt, int nt, int ni0, const float* const* x, float z_out[][128]) {
    const float* xr[M];
    for (int r = 0; r < M; ++r) xr[r] = x[r];
    matmul_chunk128_specialized<CB, K2, M>(T, kt, nt, ni0, xr, *reinterpret_cast<float (*)[M][128]>(z_out));
}

template <Codebook CB>
static void matmul_chunk128(
    const uint32_t* T,
    int k2,
    int kt,
    int nt,
    int ni0,
    int num_rows,
    const float* const* x_rows,
    float z_out[][128]
) {
    if (k2 == 4 || k2 == 6 || k2 == 8) {
        // One decode serves every row of a pass.
        for (int r0 = 0; r0 < num_rows;) {
            const int m = std::min(num_rows - r0, 4);
            const auto run = [&]<int M>() {
                if (k2 == 4) matmul_rows<CB, 4, M>(T, kt, nt, ni0, x_rows + r0, z_out + r0);
                else if (k2 == 6) matmul_rows<CB, 6, M>(T, kt, nt, ni0, x_rows + r0, z_out + r0);
                else matmul_rows<CB, 8, M>(T, kt, nt, ni0, x_rows + r0, z_out + r0);
            };
            if (m == 4) run.template operator()<4>();
            else if (m == 3) run.template operator()<3>();
            else if (m == 2) run.template operator()<2>();
            else run.template operator()<1>();
            r0 += m;
        }
        return;
    }
    const int tw = 4 * k2;
    const size_t kstride = (size_t)nt * (size_t)tw;
    for (int r = 0; r < num_rows; ++r) std::memset(z_out[r], 0, 128 * sizeof(float));
    const float* xk[MAX_JOB_ROWS];
    for (int ki = 0; ki < kt; ++ki) {
        for (int r = 0; r < num_rows; ++r) xk[r] = x_rows[r] + ki * 16;
        const uint32_t* row_t = T + (size_t)ki * kstride + (size_t)ni0 * tw;
        for (int ti = 0; ti < 8; ++ti) {
            float acc[MAX_JOB_ROWS][16];
            std::memset(acc, 0, sizeof(acc));
            tile_generic<CB>(row_t + ti * tw, k2, num_rows, xk, acc);
            for (int r = 0; r < num_rows; ++r) {
                for (int c = 0; c < 16; ++c) z_out[r][ti * 16 + c] += acc[r][c];
            }
        }
    }
}

class CpuExl3Pool {
public:
    explicit CpuExl3Pool(int requested_threads) {
        int hw = (int)std::thread::hardware_concurrency();
        if (hw <= 0) hw = 8;
        // Use 6 physical-core workers on 16+ thread hybrid hosts (leaves main reactor + NVMe + CUDA + E-cores
        // completely uncontended, zero SMT spin starvation!).
        int nt = requested_threads > 0 ? requested_threads : (hw >= 16 ? 6 : (hw > 2 ? hw / 2 : 1));
        if (const char* env = std::getenv("M3TIS_CPU_THREADS")) {
            int v = std::atoi(env);
            if (v >= 1 && v <= 64) nt = v;
        }
        num_threads_ = nt;
        workers_.reserve((size_t)nt);
        for (int tid = 0; tid < nt; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~CpuExl3Pool() {
        wait_async();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.v.store(true, std::memory_order_release);
            batch_gen_.v.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    int num_threads() const { return num_threads_; }

    void submit_async(
        const uint16_t* x_bf16,
        int total_rows,
        int dims,
        int inter,
        float swiglu_limit,
        const CpuExl3ExpertJob* jobs,
        int num_jobs,
        float* out_f32
    ) {
        wait_async();
        if (num_jobs <= 0 || total_rows <= 0) return;
        if (num_jobs > MAX_JOBS) num_jobs = MAX_JOBS;

        const size_t need_xf = (size_t)total_rows * (size_t)dims;
        const size_t need_xhu = (size_t)num_jobs * MAX_JOB_ROWS * (size_t)dims;
        const size_t need_xd = (size_t)num_jobs * MAX_JOB_ROWS * (size_t)inter;
        if (x_f32_.size() < need_xf) x_f32_.resize(need_xf);
        if (xh_g_.size() < need_xhu) {
            xh_g_.resize(need_xhu);
            xh_u_.resize(need_xhu);
        }
        if (xd_.size() < need_xd) xd_.resize(need_xd);

        for (size_t i = 0; i < need_xf; i += 8) {
            __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_bf16 + i));
            __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
            _mm256_storeu_ps(x_f32_.data() + i, _mm256_castsi256_ps(u));
        }

        // Inline input Hadamard prep (~3 us/expert) -> eliminates Phase-0 barrier completely!
        std::memcpy(jobs_copy_, jobs, (size_t)num_jobs * sizeof(CpuExl3ExpertJob));
        for (int j = 0; j < num_jobs; ++j) {
            const auto& job = jobs_copy_[j];
            float* dg_base = xh_g_.data() + (size_t)j * MAX_JOB_ROWS * dims;
            float* du_base = xh_u_.data() + (size_t)j * MAX_JOB_ROWS * dims;
            for (int r = 0; r < job.num_rows; ++r) {
                const float* xsrc = x_f32_.data() + (size_t)job.row_idx[r] * dims;
                float* dg = dg_base + (size_t)r * dims;
                float* du = du_base + (size_t)r * dims;
                for (int i = 0; i < dims; i += 8) {
                    __m256 xv = _mm256_loadu_ps(xsrc + i);
                    __m256 sg = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(job.suh_g + i)));
                    __m256 su = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(job.suh_u + i)));
                    _mm256_storeu_ps(dg + i, _mm256_mul_ps(xv, sg));
                    _mm256_storeu_ps(du + i, _mm256_mul_ps(xv, su));
                }
                for (int b = 0; b < dims; b += 128) {
                    fwht128_avx2(dg + b);
                    fwht128_avx2(du + b);
                }
            }
        }

        cur_num_jobs_ = num_jobs;
        cur_total_rows_ = total_rows;
        cur_dims_ = dims;
        cur_inter_ = inter;
        cur_limit_ = swiglu_limit;
        cur_out_ = out_f32;

        p0_next_.v.store(0, std::memory_order_relaxed);
        p0_arrived_.v.store(0, std::memory_order_relaxed);
        p0_sense_.v.store(0, std::memory_order_relaxed);
        p1_next_.v.store(0, std::memory_order_relaxed);
        p1_arrived_.v.store(0, std::memory_order_relaxed);
        inflight_.v.store(true, std::memory_order_release);
        batch_done_.v.store(false, std::memory_order_relaxed);

        uint64_t next_g = batch_gen_.v.load(std::memory_order_relaxed) + 1;
        batch_gen_.v.store(next_g, std::memory_order_seq_cst);
        if (sleeping_.v.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }

    void wait_async() {
        if (!inflight_.v.load(std::memory_order_acquire)) return;
        while (!batch_done_.v.load(std::memory_order_acquire)) {
            _mm_pause();
        }
        inflight_.v.store(false, std::memory_order_release);
    }

    void run_batch(
        const uint16_t* x_bf16,
        int total_rows,
        int dims,
        int inter,
        float swiglu_limit,
        const CpuExl3ExpertJob* jobs,
        int num_jobs,
        float* out_f32
    ) {
        submit_async(x_bf16, total_rows, dims, inter, swiglu_limit, jobs, num_jobs, out_f32);
        wait_async();
    }

private:
    void worker_loop(int /*tid*/) {
        uint64_t seen = 0;
        while (true) {
            int spins = 0;
            uint64_t g = batch_gen_.v.load(std::memory_order_acquire);
            while (g == seen && spins < 6000) {
                _mm_pause();
                ++spins;
                g = batch_gen_.v.load(std::memory_order_acquire);
            }
            if (g == seen) {
                sleeping_.v.fetch_add(1, std::memory_order_seq_cst);
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return batch_gen_.v.load(std::memory_order_acquire) != seen || stop_.v.load(std::memory_order_acquire);
                });
                lk.unlock();
                sleeping_.v.fetch_sub(1, std::memory_order_acq_rel);
                g = batch_gen_.v.load(std::memory_order_acquire);
            }
            if (stop_.v.load(std::memory_order_acquire)) break;
            seen = g;
            run_two_phases();
        }
    }

    void run_two_phases() {
        const int dims = cur_dims_;
        const int inter = cur_inter_;
        const int n_jobs = cur_num_jobs_;
        const int total_rows = cur_total_rows_;

        // Phase 0: Fused Gate + Up + FWHT128 + SwiGLU + suh_d + FWHT128 -> xd (100% L1-resident!)
        {
            const int chunks = inter / 128; // 16 for inter=2048
            const int total = n_jobs * chunks;
            const int kt = dims / 16;
            const int nt = inter / 16;
            const float lim = cur_limit_;
            while (true) {
                int t = p0_next_.v.fetch_add(1, std::memory_order_relaxed);
                if (t >= total) break;
                int j = t / chunks;
                int ch = t % chunks;
                int ni0 = ch * 8;
                int col0 = ch * 128;
                const auto& job = jobs_copy_[j];
                int m = job.num_rows;

                const float* xg_ptrs[MAX_JOB_ROWS];
                const float* xu_ptrs[MAX_JOB_ROWS];
                float* xg_base = xh_g_.data() + (size_t)j * MAX_JOB_ROWS * dims;
                float* xu_base = xh_u_.data() + (size_t)j * MAX_JOB_ROWS * dims;
                for (int r = 0; r < m; ++r) {
                    xg_ptrs[r] = xg_base + (size_t)r * dims;
                    xu_ptrs[r] = xu_base + (size_t)r * dims;
                }

                float zg[MAX_JOB_ROWS][128];
                float zu[MAX_JOB_ROWS][128];
                matmul_chunk128<MCG>(job.gate_t, job.k2_g, kt, nt, ni0, m, xg_ptrs, zg);
                matmul_chunk128<MCG>(job.up_t, job.k2_u, kt, nt, ni0, m, xu_ptrs, zu);

                float* xd_base = xd_.data() + (size_t)j * MAX_JOB_ROWS * inter;
                for (int r = 0; r < m; ++r) {
                    fwht128_avx2(zg[r]);
                    fwht128_avx2(zu[r]);
                    float* xd_chunk = xd_base + (size_t)r * inter + col0;
                    for (int c = 0; c < 128; c += 8) {
                        __m256 sg = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(job.svh_g + col0 + c)));
                        __m256 su = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(job.svh_u + col0 + c)));
                        __m256 sd = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(job.suh_d + col0 + c)));
                        float g8[8], u8[8], d8[8];
                        _mm256_storeu_ps(g8, _mm256_mul_ps(_mm256_loadu_ps(&zg[r][c]), sg));
                        _mm256_storeu_ps(u8, _mm256_mul_ps(_mm256_loadu_ps(&zu[r][c]), su));
                        _mm256_storeu_ps(d8, sd);
                        for (int k = 0; k < 8; ++k) {
                            float gg = bf16_round(g8[k]);
                            float uu = bf16_round(u8[k]);
                            if (lim > 0.0f) {
                                if (gg > lim) gg = lim;
                                if (uu > lim) uu = lim;
                                else if (uu < -lim) uu = -lim;
                            }
                            float silu = bf16_round(gg / (1.0f + std::exp(-gg)));
                            float act = bf16_round(silu * uu);
                            xd_chunk[c + k] = act * d8[k];
                        }
                    }
                    fwht128_avx2(xd_chunk);
                }
            }
        }

        // Single internal barrier between Phase 0 and Phase 1
        if (num_threads_ > 1) {
            if (p0_arrived_.v.fetch_add(1, std::memory_order_acq_rel) == num_threads_ - 1) {
                p0_sense_.v.store(1, std::memory_order_release);
            } else {
                while (p0_sense_.v.load(std::memory_order_acquire) == 0) {
                    _mm_pause();
                }
            }
        }

        // Phase 1: Fused Down + FWHT128 + svh_d + weighted accumulate directly into cur_out_ (0 write races!)
        {
            const int chunks = dims / 128; // 32 for dims=4096
            const int kt = inter / 16;
            const int nt = dims / 16;
            while (true) {
                int ch = p1_next_.v.fetch_add(1, std::memory_order_relaxed);
                if (ch >= chunks) break;
                int ni0 = ch * 8;
                int col0 = ch * 128;

                float accum[MAX_TOTAL_ROWS][128];
                for (int r = 0; r < total_rows; ++r) std::memset(accum[r], 0, 128 * sizeof(float));

                for (int j = 0; j < n_jobs; ++j) {
                    const auto& job = jobs_copy_[j];
                    int m = job.num_rows;
                    const float* xd_ptrs[MAX_JOB_ROWS];
                    float* xd_base = xd_.data() + (size_t)j * MAX_JOB_ROWS * inter;
                    for (int r = 0; r < m; ++r) xd_ptrs[r] = xd_base + (size_t)r * inter;
                    float zd[MAX_JOB_ROWS][128];
                    matmul_chunk128<MCG>(job.down_t, job.k2_d, kt, nt, ni0, m, xd_ptrs, zd);
                    for (int r = 0; r < m; ++r) {
                        fwht128_avx2(zd[r]);
                        int dst_row = job.row_idx[r];
                        __m256 wv = _mm256_set1_ps(job.row_wt[r]);
                        for (int c = 0; c < 128; c += 8) {
                            __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(job.svh_d + col0 + c)));
                            __m256 yv = _mm256_mul_ps(_mm256_loadu_ps(&zd[r][c]), sv);
                            __m256 cur = _mm256_loadu_ps(&accum[dst_row][c]);
                            _mm256_storeu_ps(&accum[dst_row][c], _mm256_fmadd_ps(wv, yv, cur));
                        }
                    }
                }
                for (int r = 0; r < total_rows; ++r) {
                    std::memcpy(cur_out_ + (size_t)r * dims + col0, accum[r], 128 * sizeof(float));
                }
            }
        }

        if (p1_arrived_.v.fetch_add(1, std::memory_order_acq_rel) == num_threads_ - 1) {
            batch_done_.v.store(true, std::memory_order_release);
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;

    PaddedAtomicU64 batch_gen_;
    PaddedAtomicInt sleeping_;
    PaddedAtomicBool stop_;
    PaddedAtomicBool inflight_;
    PaddedAtomicBool batch_done_;

    PaddedAtomicInt p0_next_;
    PaddedAtomicInt p0_arrived_;
    PaddedAtomicInt p0_sense_;
    PaddedAtomicInt p1_next_;
    PaddedAtomicInt p1_arrived_;

    CpuExl3ExpertJob jobs_copy_[MAX_JOBS];
    int cur_num_jobs_ = 0;
    int cur_total_rows_ = 0;
    int cur_dims_ = 0;
    int cur_inter_ = 0;
    float cur_limit_ = 0.0f;
    float* cur_out_ = nullptr;

    std::vector<float> x_f32_;
    std::vector<float> xh_g_;
    std::vector<float> xh_u_;
    std::vector<float> xd_;
};

// ================================================================================================
// MUL1 experts for hybrid verify waves
// ================================================================================================

struct Mul1Job {
    const uint32_t *gate, *up, *down;
    const uint16_t *suh_g, *suh_u, *svh_g, *svh_u, *suh_d, *svh_d;
    uint32_t k2[3], rows; // twice the bits per weight of gate, up and down
    uint32_t row_idx[MAX_JOB_ROWS];
    uint32_t out_slot[MAX_JOB_ROWS];
    uint32_t inter; // columns of gate and up, rows of down
};
static_assert(sizeof(Mul1Job) == 160 && offsetof(Mul1Job, inter) == 152); // `CpuMul1Job` in cpu_mul1.rs

// Round to binary16 and widen again, as the GPU stores its GEMM inputs.
static inline __m256 half8(__m256 x) {
    return _mm256_cvtph_ps(_mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

static inline __m256 load_half8(const uint16_t* p) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

// Cephes `expf`, within about one ulp.
static inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    const __m256 n = _mm256_round_ps(
        _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
    );
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.f)));
    const __m256i e = _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23);
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), e));
}

// An expert is one ticket that rotates its input, `job.inter / 128` that turn it into the intermediate vector, and
// `dims / 128` that write its output rows. A ticket can only be claimed once all it reads is written: the first
// unlocks the second kind, and the last of those unlocks the third. So the owner of a ticket never waits for
// another thread, and a preempted worker holds up nothing but the ticket it is on and what that unlocks.
class Mul1Pool {
    struct alignas(64) Progress {
        // The batch in the upper half, then the tickets claimed so far and those unlocked, 16 bits each.
        std::atomic<uint64_t> tickets{0};
        std::atomic<uint32_t> first_left{0}; // first-half tickets not finished
        std::atomic<uint32_t> first{0};      // first-half tickets in all. `claim` only orders by it, so it may be stale.
    };
    struct Ticket {
        size_t job, index;
    };
    static constexpr uint64_t CLAIM = 1 << 16;
    // About 40 us: longer than any gap inside a batch, shorter than those between layers. Workers that spin
    // on through those run into the scheduler's fair share, and then lose their core in the next batch.
    static constexpr int IDLE_SPINS = 1500;

    std::vector<std::thread> workers;
    // The current batch in the upper half, then its experts.
    alignas(64) std::atomic<uint64_t> batch{0};
    alignas(64) std::atomic<uint32_t> signal{0}; // changes when there are new tickets
    alignas(64) std::atomic<uint32_t> sleeping{0};
    alignas(64) std::atomic<size_t> remaining{0};
    alignas(64) std::atomic<uint32_t> done{1};
    std::atomic<bool> stop{false};
    Progress progress[MAX_JOBS];

    // Written between batches. Only the owner of a ticket may read these.
    Mul1Job jobs[MAX_JOBS];
    size_t row0[MAX_JOBS]; // the expert's first row in the scratch buffers
    const uint16_t* input = nullptr;
    float* output = nullptr;
    size_t dims = 0, stride = 0; // floats per row of `rotated` and `hidden`
    float limit = 0.f;
    std::vector<float> rotated, hidden;

    float* input_of(size_t job, size_t row, size_t mat) {
        return rotated.data() + (2 * (row0[job] + row) + mat) * dims;
    }

    void rotate_input(size_t job) {
        const Mul1Job& j = jobs[job];
        for (size_t r = 0; r < j.rows; ++r) {
            const uint16_t* x = input + j.row_idx[r] * dims;
            for (size_t mat = 0; mat < 2; ++mat) {
                const uint16_t* suh = mat ? j.suh_u : j.suh_g;
                float* out = input_of(job, r, mat);
                for (size_t b = 0; b < dims; b += 128) {
                    alignas(32) float v[128];
                    for (size_t c = 0; c < 128; c += 8) {
                        const __m128i bf = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + b + c));
                        const __m256 xv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf), 16));
                        _mm256_store_ps(v + c, _mm256_mul_ps(xv, load_half8(suh + b + c)));
                    }
                    fwht128_avx2(v);
                    for (size_t c = 0; c < 128; c += 8) _mm256_storeu_ps(out + b + c, half8(_mm256_load_ps(v + c)));
                }
            }
        }
    }

    // Gate and up GEMMs of 128 columns, then the fp32 SwiGLU of `m3tis_exl3_gateup_epilogue` (act_mode 1).
    void first_half(size_t job, size_t col0) {
        const Mul1Job& j = jobs[job];
        const int kt = int(dims / 16), nt = int(j.inter / 16), ni0 = int(col0 / 16);
        const float *xg[MAX_JOB_ROWS], *xu[MAX_JOB_ROWS];
        for (size_t r = 0; r < j.rows; ++r) {
            xg[r] = input_of(job, r, 0);
            xu[r] = input_of(job, r, 1);
        }
        alignas(32) float g[MAX_JOB_ROWS][128], u[MAX_JOB_ROWS][128], v[128];
        matmul_chunk128<MUL1>(j.gate, int(j.k2[0]), kt, nt, ni0, int(j.rows), xg, g);
        matmul_chunk128<MUL1>(j.up, int(j.k2[1]), kt, nt, ni0, int(j.rows), xu, u);
        const __m256 one = _mm256_set1_ps(1.f), flip = _mm256_set1_ps(-0.f);
        for (size_t r = 0; r < j.rows; ++r) {
            fwht128_avx2(g[r]);
            fwht128_avx2(u[r]);
            for (size_t c = 0; c < 128; c += 8) {
                __m256 gg = _mm256_mul_ps(_mm256_loadu_ps(g[r] + c), load_half8(j.svh_g + col0 + c));
                __m256 uu = _mm256_mul_ps(_mm256_loadu_ps(u[r] + c), load_half8(j.svh_u + col0 + c));
                if (limit > 0.f) {
                    const __m256 lim = _mm256_set1_ps(limit);
                    gg = _mm256_min_ps(gg, lim);
                    uu = _mm256_max_ps(_mm256_min_ps(uu, lim), _mm256_xor_ps(lim, flip));
                }
                const __m256 silu = _mm256_div_ps(gg, _mm256_add_ps(one, exp8(_mm256_xor_ps(gg, flip))));
                const __m256 act = _mm256_mul_ps(silu, uu);
                _mm256_store_ps(v + c, _mm256_mul_ps(act, load_half8(j.suh_d + col0 + c)));
            }
            fwht128_avx2(v);
            float* out = hidden.data() + (row0[job] + r) * stride + col0;
            for (size_t c = 0; c < 128; c += 8) _mm256_storeu_ps(out + c, half8(_mm256_load_ps(v + c)));
        }
    }

    void second_half(size_t job, size_t col0) {
        const Mul1Job& j = jobs[job];
        const float* x[MAX_JOB_ROWS];
        for (size_t r = 0; r < j.rows; ++r) x[r] = hidden.data() + (row0[job] + r) * stride;
        alignas(32) float z[MAX_JOB_ROWS][128];
        matmul_chunk128<MUL1>(
            j.down, int(j.k2[2]), int(j.inter / 16), int(dims / 16), int(col0 / 16), int(j.rows), x, z
        );
        for (size_t r = 0; r < j.rows; ++r) {
            fwht128_avx2(z[r]);
            float* out = output + j.out_slot[r] * dims + col0;
            for (size_t c = 0; c < 128; c += 8) {
                _mm256_storeu_ps(out + c, _mm256_mul_ps(_mm256_loadu_ps(z[r] + c), load_half8(j.svh_d + col0 + c)));
            }
        }
    }

    // Takes a ticket that is ready to run, if there is one. Second halves come last: they unlock nothing.
    bool claim(Ticket& t) {
        const uint64_t b = batch.load(std::memory_order_acquire);
        const size_t count = b & 0xffffffff;
        for (const bool second : {false, true}) {
            for (size_t job = 0; job < count; ++job) {
                std::atomic<uint64_t>& tickets = progress[job].tickets;
                const size_t end = second ? 0xffff : progress[job].first.load(std::memory_order_relaxed) + 1;
                uint64_t w = tickets.load(std::memory_order_relaxed);
                for (;;) {
                    const size_t index = w >> 16 & 0xffff;
                    if (w >> 32 != b >> 32 || index >= std::min<size_t>(w & 0xffff, end)) break;
                    if (tickets.compare_exchange_weak(
                            w, w + CLAIM, std::memory_order_acquire, std::memory_order_relaxed
                        )) {
                        t = {job, index};
                        return true;
                    }
                }
            }
        }
        return false;
    }

    void unlock(size_t job, size_t count) {
        progress[job].tickets.fetch_add(count, std::memory_order_release);
        signal.fetch_add(1);
        if (sleeping.load()) signal.notify_all();
    }

    void run(Ticket t) {
        const size_t first = size_t(jobs[t.job].inter) / 128;
        if (t.index == 0) {
            rotate_input(t.job);
            unlock(t.job, first);
        } else if (t.index <= first) {
            first_half(t.job, (t.index - 1) * 128);
            if (progress[t.job].first_left.fetch_sub(1, std::memory_order_acq_rel) == 1) unlock(t.job, dims / 128);
        } else {
            second_half(t.job, (t.index - 1 - first) * 128);
        }
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            done.store(1, std::memory_order_release);
            done.notify_one();
        }
    }

    void worker(cpu_set_t cpus) {
        pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus);
        pthread_setname_np(pthread_self(), "m3tis-mul1");
        while (!stop.load()) {
            // Read before looking for tickets, so tickets that appear after the look end the sleep.
            const uint32_t seen = signal.load();
            Ticket t;
            if (claim(t)) {
                run(t);
                continue;
            }
            for (int i = 0; i < IDLE_SPINS && signal.load(std::memory_order_relaxed) == seen; ++i) _mm_pause();
            if (signal.load(std::memory_order_relaxed) != seen) continue;
            sleeping.fetch_add(1);
            signal.wait(seen);
            sleeping.fetch_sub(1);
        }
    }

  public:
    explicit Mul1Pool(size_t requested) {
        size_t cores;
        const auto cpus = performance_cores(cores);
        size_t n = requested ? requested : std::min(cores, DEFAULT_WORKERS);
        // Past one worker per P-core the rest share cores with the first ones. E-cores stay out: they slow
        // the pool down.
        n = std::min(n, std::max<size_t>(1, cpus.size()));
        workers.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            // Either hyperthread of a core of its own. Free to use every P-core, workers woken together on a
            // busy machine pile up on a few of them, and the batch takes two to three times as long.
            cpu_set_t set;
            if (i < cpus.size()) set = core_mask(cpus[i], cpus);
            else sched_getaffinity(0, sizeof(set), &set);
            workers.emplace_back([this, set] { worker(set); });
        }
    }

    ~Mul1Pool() {
        wait();
        stop.store(true);
        signal.fetch_add(1);
        signal.notify_all();
        for (auto& w : workers) w.join();
    }

    static constexpr size_t DEFAULT_WORKERS = 6;

    size_t threads() const { return workers.size(); }

    void wait() {
        for (int i = 0; i < IDLE_SPINS; ++i) {
            if (done.load(std::memory_order_acquire)) return;
            _mm_pause();
        }
        done.wait(0, std::memory_order_acquire);
    }

    void submit(
        const uint16_t* x, size_t width, size_t mid, float clamp, const Mul1Job* list, size_t count, float* out
    ) {
        wait();
        if (!count) return;
        input = x;
        output = out;
        dims = width;
        stride = mid;
        limit = clamp;
        size_t rows = 0, tickets = 0;
        for (size_t i = 0; i < count; ++i) {
            jobs[i] = list[i];
            row0[i] = rows;
            rows += list[i].rows;
            tickets += 1 + size_t(list[i].inter) / 128 + dims / 128;
        }
        if (rotated.size() < 2 * rows * dims) rotated.resize(2 * rows * dims);
        if (hidden.size() < rows * stride) hidden.resize(rows * stride);
        const uint64_t id = uint64_t(uint32_t(batch.load(std::memory_order_relaxed) >> 32) + 1) << 32;
        remaining.store(tickets, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t first = uint32_t(list[i].inter) / 128;
            progress[i].first.store(first, std::memory_order_relaxed);
            progress[i].first_left.store(first, std::memory_order_relaxed);
            progress[i].tickets.store(id | 1, std::memory_order_release);
        }
        batch.store(id | count, std::memory_order_release);
        signal.fetch_add(1);
        // One wake-up is all the caller pays for. The first ticket to finish wakes the other workers.
        if (sleeping.load()) signal.notify_one();
    }
};

} // namespace m3tis_cpu

extern "C" {

void* m3tis_cpu_exl3_create(int requested_threads) {
    return static_cast<void*>(new m3tis_cpu::CpuExl3Pool(requested_threads));
}

void m3tis_cpu_exl3_destroy(void* handle) {
    delete static_cast<m3tis_cpu::CpuExl3Pool*>(handle);
}

int m3tis_cpu_exl3_num_threads(const void* handle) {
    return static_cast<const m3tis_cpu::CpuExl3Pool*>(handle)->num_threads();
}

void m3tis_cpu_exl3_submit_async(
    void* handle,
    const uint16_t* x_bf16,
    int total_rows,
    int dims,
    int inter,
    float swiglu_limit,
    const m3tis_cpu::CpuExl3ExpertJob* jobs,
    int num_jobs,
    float* out_f32
) {
    static_cast<m3tis_cpu::CpuExl3Pool*>(handle)->submit_async(
        x_bf16, total_rows, dims, inter, swiglu_limit, jobs, num_jobs, out_f32
    );
}

void m3tis_cpu_exl3_wait_async(void* handle) {
    static_cast<m3tis_cpu::CpuExl3Pool*>(handle)->wait_async();
}

void m3tis_cpu_exl3_run_batch(
    void* handle,
    const uint16_t* x_bf16,
    int total_rows,
    int dims,
    int inter,
    float swiglu_limit,
    const m3tis_cpu::CpuExl3ExpertJob* jobs,
    int num_jobs,
    float* out_f32
) {
    static_cast<m3tis_cpu::CpuExl3Pool*>(handle)->run_batch(
        x_bf16, total_rows, dims, inter, swiglu_limit, jobs, num_jobs, out_f32
    );
}

m3tis_cpu::Mul1Pool* m3tis_cpu_mul1_create(size_t threads) {
    return new m3tis_cpu::Mul1Pool(threads);
}

void m3tis_cpu_mul1_destroy(m3tis_cpu::Mul1Pool* pool) {
    delete pool;
}

size_t m3tis_cpu_mul1_threads(const m3tis_cpu::Mul1Pool* pool) {
    return pool->threads();
}

void m3tis_cpu_mul1_submit(
    m3tis_cpu::Mul1Pool* pool,
    const uint16_t* x,
    size_t dims,
    size_t inter,
    float limit,
    const m3tis_cpu::Mul1Job* jobs,
    size_t count,
    float* out
) {
    pool->submit(x, dims, inter, limit, jobs, count, out);
}

void m3tis_cpu_mul1_wait(m3tis_cpu::Mul1Pool* pool) {
    pool->wait();
}

// The GEMM of 128 columns behind a job, for tests of its tiles: `z[r] = x[r] * W[:, 16 * ni0 .. 16 * ni0 + 128]`.
void m3tis_cpu_mul1_matmul(
    const uint32_t* trellis, int k2, int kt, int nt, int ni0, int rows, const float* x, float (*z)[128]
) {
    const float* x_rows[m3tis_cpu::MAX_JOB_ROWS];
    for (int r = 0; r < rows; ++r) x_rows[r] = x + r * kt * 16;
    m3tis_cpu::matmul_chunk128<m3tis_cpu::MUL1>(trellis, k2, kt, nt, ni0, rows, x_rows, z);
}

// Decodes `8 * n` trellis states, for tests against the GPU's decoder.
void m3tis_cpu_mul1_decode(const uint32_t* states, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 8 * i));
        _mm256_storeu_ps(out + 8 * i, m3tis_cpu::decode8<m3tis_cpu::MUL1>(s));
    }
}

} // extern "C"
