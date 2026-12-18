// Split GPU+CPU DDR5 Cold-KV Attention Engine for M3TiS (`--kv-tier ddr5`).
//
// Keeps cold FP16 KV blocks in demand-paged MADV_HUGEPAGE host DDR5 RAM (`0 MiB` cold VRAM).
// During decode & DFlash2/MTP verify (`rows = 1..=8`, inside captured CUDA Driver Graphs),
// a low-latency dispatcher + AVX2+F16C+FMA SpinPool services per-layer mapped-pinned doorbells
// concurrently while the GPU computes hot-ring + sink attention splits.
//
// Supports both Qwen4-35B-A3B (`NH_Q = 16`, `G = 8`) and Qwen3.8-Flash-Next (`NH_Q = 24`, `G = 12`)
// with `NH_KV = 2`, `HEAD_DIM = 256`, `KV_BLOCK_TOKENS = 4`.

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>

namespace {

constexpr int MAX_ROWS = 8;
constexpr int MAX_NH_Q = 24;
constexpr int NH_KV = 2;
constexpr int MAX_G = MAX_NH_Q / NH_KV;  // 12
constexpr int MAX_G_PAD = 16;            // rounded up to multiple of 8 for AVX2 stores
constexpr int HEAD_DIM = 256;
constexpr int BLK_TOK = 4;
constexpr int TOP_K_MAX = 512;
constexpr int MAX_UNIQ_BLOCKS = MAX_ROWS * TOP_K_MAX;  // 4096
constexpr int HT_SIZE = 16384;                         // power-of-2, load factor <= 0.25
constexpr int HT_MASK = HT_SIZE - 1;
constexpr float Q_SCALE = 1.0f / 16.0f;  // 1 / sqrt(256)
constexpr int MAX_THREADS = 64;

// Spin grace window after last GPU doorbell or guard release before parking workers to 0% CPU.
constexpr uint64_t IDLE_GRACE_NS = 50ULL * 1000ULL * 1000ULL;  // 50 ms

// KV-head-major cold block: each KV head's 4 tokens of K (2 KiB) and V (2 KiB) are contiguous.
// Total size = 8,192 bytes (exact 8 KiB, 64B cache-line aligned).
struct alignas(64) ColdBlockF16 {
    uint16_t k[NH_KV][BLK_TOK][HEAD_DIM];
    uint16_t v[NH_KV][BLK_TOK][HEAD_DIM];
};
static_assert(sizeof(ColdBlockF16) == 8192, "ColdBlockF16 must be exactly 8192 bytes");
static_assert(alignof(ColdBlockF16) == 64, "ColdBlockF16 must be 64-byte aligned");

// Shared mapped-pinned doorbell struct per QSA layer.
// Exact layout mirrored in `kernels/qwen4_sparse_decode.cuh` and `crates/m3tis-cache/src/ddr5_kv.rs`.
struct alignas(64) Ddr5LayerDoorbell {
    // Cache line 0 (GPU -> CPU request header; `req_seq` published last with st.release.sys)
    uint64_t req_seq;
    int32_t rows;
    int32_t nh_q;
    int32_t pos;
    int32_t cold_end;
    int32_t n_sink;
    int32_t top_k;
    uint64_t _pad_req[4];

    // Cache line 1 (CPU -> GPU ack header; `ack_seq` published last with memory_order_release)
    uint64_t ack_seq;
    int32_t status;
    int32_t cold_blocks_used;
    uint64_t _pad_ack[6];

    // Payload A (GPU -> CPU, 64B-aligned)
    uint16_t q_f16[MAX_ROWS * MAX_NH_Q * HEAD_DIM];
    int32_t blocks[MAX_ROWS * TOP_K_MAX];

    // Payload B (CPU -> GPU, 64B-aligned)
    float out_ml[MAX_ROWS * MAX_NH_Q * 2];  // interleaved float2 (m, l) per (row, head)
    float out_o[MAX_ROWS * MAX_NH_Q * HEAD_DIM];
};

static_assert(offsetof(Ddr5LayerDoorbell, req_seq) == 0);
static_assert(offsetof(Ddr5LayerDoorbell, ack_seq) == 64);
static_assert(offsetof(Ddr5LayerDoorbell, status) == 72);
static_assert(offsetof(Ddr5LayerDoorbell, cold_blocks_used) == 76);
static_assert(offsetof(Ddr5LayerDoorbell, q_f16) == 128);
static_assert(offsetof(Ddr5LayerDoorbell, blocks) == 98432);
static_assert(offsetof(Ddr5LayerDoorbell, out_ml) == 114816);
static_assert(offsetof(Ddr5LayerDoorbell, out_o) == 116352);
static_assert(sizeof(Ddr5LayerDoorbell) == 312960);
static_assert(sizeof(Ddr5LayerDoorbell) % 64 == 0);

static inline uint64_t monotonic_ns() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

// Pure-SIMD AVX2 expf for 8 floats (x <= 0). Zero libm calls, max rel err < 3e-7.
// Inputs < -87.33654f or NaN flush cleanly to exact +0.0f (no subnormals, no NaN propagation).
static inline __m256 exp256_neg_ps(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.33654f);
    const __m256 keep = _mm256_cmp_ps(x, lo, _CMP_GE_OQ);
    x = _mm256_max_ps(x, lo);
    const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi  = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo  = _mm256_set1_ps(1.428606765330187e-6f);
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, ln2_hi, x);
    r = _mm256_fnmadd_ps(n, ln2_lo, r);

    __m256 p = _mm256_set1_ps(0.008333334f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666668f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i ni = _mm256_cvtps_epi32(n);
    ni = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    __m256 res = _mm256_mul_ps(p, _mm256_castsi256_ps(ni));
    return _mm256_and_ps(keep, res);
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Fast M=1 direct FP16 -> YMM path (1 pass over K, 1 pass over V, zero stack buffer, pure AVX2).
// Templated on G in {8, 12} (for NH_Q in {16, 24}).
template <int G>
static inline void process_block_m1(
    const float* __restrict__ q_grp,  // [G, 256]
    const ColdBlockF16* __restrict__ blk,
    int kv,
    float* __restrict__ o_grp,        // [G, 256]
    __m256* __restrict__ m_vecs,      // [NV]
    __m256* __restrict__ l_vecs       // [NV]
) {
    static_assert(G == 8 || G == 12);
    constexpr int NV = (G + 7) / 8;
    __m256 s_vec[4][NV];

    for (int t = 0; t < BLK_TOK; ++t) {
        const uint16_t* kp = &blk->k[kv][t][0];
        if constexpr (G == 8) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            for (int d = 0; d < HEAD_DIM; d += 8) {
                __m256 kf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kp + d)));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp + 0 * HEAD_DIM + d), kf, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp + 1 * HEAD_DIM + d), kf, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp + 2 * HEAD_DIM + d), kf, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp + 3 * HEAD_DIM + d), kf, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp + 4 * HEAD_DIM + d), kf, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp + 5 * HEAD_DIM + d), kf, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp + 6 * HEAD_DIM + d), kf, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp + 7 * HEAD_DIM + d), kf, a7);
            }
            alignas(32) float tmp[8] = {
                hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3),
                hsum256_ps(a4), hsum256_ps(a5), hsum256_ps(a6), hsum256_ps(a7),
            };
            s_vec[t][0] = _mm256_load_ps(tmp);
        } else {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            __m256 a8 = _mm256_setzero_ps(), a9 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            for (int d = 0; d < HEAD_DIM; d += 8) {
                __m256 kf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kp + d)));
                a0  = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp +  0 * HEAD_DIM + d), kf, a0);
                a1  = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp +  1 * HEAD_DIM + d), kf, a1);
                a2  = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp +  2 * HEAD_DIM + d), kf, a2);
                a3  = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp +  3 * HEAD_DIM + d), kf, a3);
                a4  = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp +  4 * HEAD_DIM + d), kf, a4);
                a5  = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp +  5 * HEAD_DIM + d), kf, a5);
                a6  = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp +  6 * HEAD_DIM + d), kf, a6);
                a7  = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp +  7 * HEAD_DIM + d), kf, a7);
                a8  = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp +  8 * HEAD_DIM + d), kf, a8);
                a9  = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp +  9 * HEAD_DIM + d), kf, a9);
                a10 = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp + 10 * HEAD_DIM + d), kf, a10);
                a11 = _mm256_fmadd_ps(_mm256_loadu_ps(q_grp + 11 * HEAD_DIM + d), kf, a11);
            }
            alignas(32) float tmp0[8] = {
                hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3),
                hsum256_ps(a4), hsum256_ps(a5), hsum256_ps(a6), hsum256_ps(a7),
            };
            alignas(32) float tmp1[8] = {
                hsum256_ps(a8), hsum256_ps(a9), hsum256_ps(a10), hsum256_ps(a11),
                -1e30f, -1e30f, -1e30f, -1e30f,
            };
            s_vec[t][0] = _mm256_load_ps(tmp0);
            s_vec[t][1] = _mm256_load_ps(tmp1);
        }
    }

    alignas(32) float al_a[MAX_G_PAD], w0_a[MAX_G_PAD], w1_a[MAX_G_PAD], w2_a[MAX_G_PAD], w3_a[MAX_G_PAD];
    for (int v = 0; v < NV; ++v) {
        __m256 bm = _mm256_max_ps(_mm256_max_ps(s_vec[0][v], s_vec[1][v]),
                                  _mm256_max_ps(s_vec[2][v], s_vec[3][v]));
        __m256 mn = _mm256_max_ps(m_vecs[v], bm);
        __m256 al = exp256_neg_ps(_mm256_sub_ps(m_vecs[v], mn));
        __m256 p0 = exp256_neg_ps(_mm256_sub_ps(s_vec[0][v], mn));
        __m256 p1 = exp256_neg_ps(_mm256_sub_ps(s_vec[1][v], mn));
        __m256 p2 = exp256_neg_ps(_mm256_sub_ps(s_vec[2][v], mn));
        __m256 p3 = exp256_neg_ps(_mm256_sub_ps(s_vec[3][v], mn));
        m_vecs[v] = mn;
        l_vecs[v] = _mm256_fmadd_ps(l_vecs[v], al,
                                    _mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3)));
        _mm256_store_ps(al_a + v * 8, al);
        _mm256_store_ps(w0_a + v * 8, p0);
        _mm256_store_ps(w1_a + v * 8, p1);
        _mm256_store_ps(w2_a + v * 8, p2);
        _mm256_store_ps(w3_a + v * 8, p3);
    }

    for (int d = 0; d < HEAD_DIM; d += 8) {
        __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&blk->v[kv][0][d])));
        __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&blk->v[kv][1][d])));
        __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&blk->v[kv][2][d])));
        __m256 v3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&blk->v[kv][3][d])));
        for (int h = 0; h < G; ++h) {
            float* dst = o_grp + h * HEAD_DIM + d;
            __m256 cur = _mm256_mul_ps(_mm256_loadu_ps(dst), _mm256_set1_ps(al_a[h]));
            cur = _mm256_fmadd_ps(_mm256_set1_ps(w0_a[h]), v0, cur);
            cur = _mm256_fmadd_ps(_mm256_set1_ps(w1_a[h]), v1, cur);
            cur = _mm256_fmadd_ps(_mm256_set1_ps(w2_a[h]), v2, cur);
            cur = _mm256_fmadd_ps(_mm256_set1_ps(w3_a[h]), v3, cur);
            _mm256_storeu_ps(dst, cur);
        }
    }
}

// Multi-row TileKV path (M = 2..8): decode K[4, 256] and V[4, 256] ONCE into 8 KiB L1,
// score all active rows in `mask` using pure AVX2 exp256_neg_ps.
template <int G>
static inline void process_block_multirow(
    const float* __restrict__ q_all,  // [M, 2*G, 256]
    const ColdBlockF16* __restrict__ blk,
    int kv,
    uint8_t mask,
    float* __restrict__ o_thr,        // [M, G, 256]
    __m256 m_thr[][((G + 7) / 8)],    // [M][NV]
    __m256 l_thr[][((G + 7) / 8)]     // [M][NV]
) {
    constexpr int NH_Q = G * NH_KV;
    constexpr int NV = (G + 7) / 8;
    if ((mask & (mask - 1)) == 0) {
        int r = __builtin_ctz(static_cast<unsigned>(mask));
        process_block_m1<G>(
            q_all + (static_cast<size_t>(r) * NH_Q + kv * G) * HEAD_DIM,
            blk, kv, o_thr + static_cast<size_t>(r) * G * HEAD_DIM,
            m_thr[r], l_thr[r]
        );
        return;
    }

    alignas(32) float kf[BLK_TOK][HEAD_DIM];
    alignas(32) float vf[BLK_TOK][HEAD_DIM];
    for (int t = 0; t < BLK_TOK; ++t) {
        const uint16_t* ks = &blk->k[kv][t][0];
        const uint16_t* vs = &blk->v[kv][t][0];
        for (int d = 0; d < HEAD_DIM; d += 16) {
            _mm256_store_ps(kf[t] + d,     _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ks + d))));
            _mm256_store_ps(kf[t] + d + 8, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ks + d + 8))));
            _mm256_store_ps(vf[t] + d,     _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vs + d))));
            _mm256_store_ps(vf[t] + d + 8, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vs + d + 8))));
        }
    }

    while (mask) {
        int r = __builtin_ctz(static_cast<unsigned>(mask));
        mask &= static_cast<uint8_t>(mask - 1);
        const float* q_grp = q_all + (static_cast<size_t>(r) * NH_Q + kv * G) * HEAD_DIM;
        float* o_grp = o_thr + static_cast<size_t>(r) * G * HEAD_DIM;

        alignas(32) float s_arr[BLK_TOK][MAX_G_PAD];
        for (int h = 0; h < G; ++h) {
            const float* qh = q_grp + h * HEAD_DIM;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int d = 0; d < HEAD_DIM; d += 8) {
                __m256 qv = _mm256_loadu_ps(qh + d);
                a0 = _mm256_fmadd_ps(qv, _mm256_load_ps(kf[0] + d), a0);
                a1 = _mm256_fmadd_ps(qv, _mm256_load_ps(kf[1] + d), a1);
                a2 = _mm256_fmadd_ps(qv, _mm256_load_ps(kf[2] + d), a2);
                a3 = _mm256_fmadd_ps(qv, _mm256_load_ps(kf[3] + d), a3);
            }
            s_arr[0][h] = hsum256_ps(a0);
            s_arr[1][h] = hsum256_ps(a1);
            s_arr[2][h] = hsum256_ps(a2);
            s_arr[3][h] = hsum256_ps(a3);
        }
        if constexpr (G < MAX_G_PAD) {
            for (int t = 0; t < BLK_TOK; ++t) {
                for (int h = G; h < NV * 8; ++h) s_arr[t][h] = -1e30f;
            }
        }

        alignas(32) float al_a[MAX_G_PAD], w0_a[MAX_G_PAD], w1_a[MAX_G_PAD], w2_a[MAX_G_PAD], w3_a[MAX_G_PAD];
        for (int v = 0; v < NV; ++v) {
            __m256 s0 = _mm256_load_ps(s_arr[0] + v * 8);
            __m256 s1 = _mm256_load_ps(s_arr[1] + v * 8);
            __m256 s2 = _mm256_load_ps(s_arr[2] + v * 8);
            __m256 s3 = _mm256_load_ps(s_arr[3] + v * 8);
            __m256 bm = _mm256_max_ps(_mm256_max_ps(s0, s1), _mm256_max_ps(s2, s3));
            __m256 mn = _mm256_max_ps(m_thr[r][v], bm);
            __m256 al = exp256_neg_ps(_mm256_sub_ps(m_thr[r][v], mn));
            __m256 p0 = exp256_neg_ps(_mm256_sub_ps(s0, mn));
            __m256 p1 = exp256_neg_ps(_mm256_sub_ps(s1, mn));
            __m256 p2 = exp256_neg_ps(_mm256_sub_ps(s2, mn));
            __m256 p3 = exp256_neg_ps(_mm256_sub_ps(s3, mn));
            m_thr[r][v] = mn;
            l_thr[r][v] = _mm256_fmadd_ps(l_thr[r][v], al,
                                          _mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3)));
            _mm256_store_ps(al_a + v * 8, al);
            _mm256_store_ps(w0_a + v * 8, p0);
            _mm256_store_ps(w1_a + v * 8, p1);
            _mm256_store_ps(w2_a + v * 8, p2);
            _mm256_store_ps(w3_a + v * 8, p3);
        }

        for (int h = 0; h < G; ++h) {
            float* dst = o_grp + h * HEAD_DIM;
            __m256 val = _mm256_set1_ps(al_a[h]);
            __m256 vw0 = _mm256_set1_ps(w0_a[h]);
            __m256 vw1 = _mm256_set1_ps(w1_a[h]);
            __m256 vw2 = _mm256_set1_ps(w2_a[h]);
            __m256 vw3 = _mm256_set1_ps(w3_a[h]);
            for (int d = 0; d < HEAD_DIM; d += 16) {
                __m256 c0 = _mm256_mul_ps(_mm256_loadu_ps(dst + d), val);
                __m256 c1 = _mm256_mul_ps(_mm256_loadu_ps(dst + d + 8), val);
                c0 = _mm256_fmadd_ps(vw0, _mm256_load_ps(vf[0] + d), c0);
                c1 = _mm256_fmadd_ps(vw0, _mm256_load_ps(vf[0] + d + 8), c1);
                c0 = _mm256_fmadd_ps(vw1, _mm256_load_ps(vf[1] + d), c0);
                c1 = _mm256_fmadd_ps(vw1, _mm256_load_ps(vf[1] + d + 8), c1);
                c0 = _mm256_fmadd_ps(vw2, _mm256_load_ps(vf[2] + d), c0);
                c1 = _mm256_fmadd_ps(vw2, _mm256_load_ps(vf[2] + d + 8), c1);
                c0 = _mm256_fmadd_ps(vw3, _mm256_load_ps(vf[3] + d), c0);
                c1 = _mm256_fmadd_ps(vw3, _mm256_load_ps(vf[3] + d + 8), c1);
                _mm256_storeu_ps(dst + d, c0);
                _mm256_storeu_ps(dst + d + 8, c1);
            }
        }
    }
}

struct AttnJob {
    const float* q;
    const ColdBlockF16* pool;
    const int32_t* uniq_blocks;
    const uint8_t* row_masks;
    int n_uniq;
    int M;
    alignas(64) std::atomic<int> cursor0{0};
    alignas(64) std::atomic<int> cursor1{0};
    float* part_o;  // [nt, M, G, D] (or for nt==1: [2, M, G, D])
    float* part_m;  // [nt, M, MAX_G_PAD]
    float* part_l;  // [nt, M, MAX_G_PAD]
    float* out_o;   // [M, NH_Q, D]
    float* out_ml;  // [M, NH_Q, 2]
};

template <int G>
static void attn_worker_run_one_kv(int slot, int kv, AttnJob* j) {
    constexpr int NV = (G + 7) / 8;
    const int M = j->M;
    auto& cur = (kv == 0) ? j->cursor0 : j->cursor1;

    float* po = j->part_o + static_cast<size_t>(slot) * M * G * HEAD_DIM;
    std::memset(po, 0, static_cast<size_t>(M) * G * HEAD_DIM * sizeof(float));
    __m256 mv[MAX_ROWS][NV];
    __m256 lv[MAX_ROWS][NV];
    for (int r = 0; r < M; ++r) {
        for (int v = 0; v < NV; ++v) {
            mv[r][v] = _mm256_set1_ps(-1e30f);
            lv[r][v] = _mm256_setzero_ps();
        }
    }

    const int CHUNK = (j->n_uniq <= 128) ? 4 : ((M == 1) ? 16 : 8);
    while (true) {
        int b0 = cur.fetch_add(CHUNK, std::memory_order_relaxed);
        if (b0 >= j->n_uniq) break;
        int b1 = std::min(b0 + CHUNK, j->n_uniq);
        for (int bi = b0; bi < b1; ++bi) {
            if (bi + 2 < b1) {
                const ColdBlockF16* pf = j->pool + j->uniq_blocks[bi + 2];
                _mm_prefetch(reinterpret_cast<const char*>(&pf->k[kv][0][0]), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(&pf->v[kv][0][0]), _MM_HINT_T0);
            }
            if (M == 1) {
                process_block_m1<G>(
                    j->q + (kv * G) * HEAD_DIM,
                    j->pool + j->uniq_blocks[bi],
                    kv, po, mv[0], lv[0]
                );
            } else {
                process_block_multirow<G>(
                    j->q,
                    j->pool + j->uniq_blocks[bi],
                    kv, j->row_masks[bi], po, mv, lv
                );
            }
        }
    }

    for (int r = 0; r < M; ++r) {
        for (int v = 0; v < NV; ++v) {
            _mm256_storeu_ps(j->part_m + (static_cast<size_t>(slot) * M + r) * MAX_G_PAD + v * 8, mv[r][v]);
            _mm256_storeu_ps(j->part_l + (static_cast<size_t>(slot) * M + r) * MAX_G_PAD + v * 8, lv[r][v]);
        }
    }
}

template <int G>
static void attn_worker_fn(int tid, int nt, void* vctx) {
    auto* j = static_cast<AttnJob*>(vctx);
    if (nt == 1) {
        attn_worker_run_one_kv<G>(0, 0, j);
        attn_worker_run_one_kv<G>(1, 1, j);
    } else {
        attn_worker_run_one_kv<G>(tid, tid & 1, j);
    }
}

template <int G>
static void attn_merge(AttnJob& j, int nt) {
    constexpr int NH_Q = G * NH_KV;
    constexpr int NV = (G + 7) / 8;
    const int n_slots = (nt == 1) ? 2 : nt;
    const __m256 zero = _mm256_setzero_ps();
    const __m256 neg_inf = _mm256_set1_ps(-1e30f);

    for (int r = 0; r < j.M; ++r) {
        for (int kv = 0; kv < NH_KV; ++kv) {
            __m256 m_all[NV];
            __m256 l_all[NV];
            for (int v = 0; v < NV; ++v) {
                m_all[v] = neg_inf;
                l_all[v] = zero;
            }
            for (int t = kv; t < n_slots; t += 2) {
                for (int v = 0; v < NV; ++v) {
                    const size_t off = (static_cast<size_t>(t) * j.M + r) * MAX_G_PAD + v * 8;
                    __m256 mt = _mm256_loadu_ps(j.part_m + off);
                    __m256 lt = _mm256_loadu_ps(j.part_l + off);
                    __m256 valid = _mm256_cmp_ps(lt, zero, _CMP_GT_OQ);
                    __m256 m_eff = _mm256_blendv_ps(neg_inf, mt, valid);
                    m_all[v] = _mm256_max_ps(m_all[v], m_eff);
                }
            }

            float* dst_grp = j.out_o + (static_cast<size_t>(r) * NH_Q + kv * G) * HEAD_DIM;
            std::memset(dst_grp, 0, static_cast<size_t>(G) * HEAD_DIM * sizeof(float));

            for (int t = kv; t < n_slots; t += 2) {
                alignas(32) float wa[MAX_G_PAD];
                for (int v = 0; v < NV; ++v) {
                    const size_t off = (static_cast<size_t>(t) * j.M + r) * MAX_G_PAD + v * 8;
                    __m256 mt = _mm256_loadu_ps(j.part_m + off);
                    __m256 lt = _mm256_loadu_ps(j.part_l + off);
                    __m256 valid = _mm256_cmp_ps(lt, zero, _CMP_GT_OQ);
                    __m256 w = _mm256_and_ps(valid, exp256_neg_ps(_mm256_sub_ps(mt, m_all[v])));
                    l_all[v] = _mm256_fmadd_ps(w, lt, l_all[v]);
                    _mm256_store_ps(wa + v * 8, w);
                }
                const float* src_grp = j.part_o + (static_cast<size_t>(t) * j.M + r) * G * HEAD_DIM;
                for (int h = 0; h < G; ++h) {
                    if (wa[h] == 0.0f) continue;
                    __m256 wv = _mm256_set1_ps(wa[h]);
                    float* dh = dst_grp + h * HEAD_DIM;
                    const float* sh = src_grp + h * HEAD_DIM;
                    for (int d = 0; d < HEAD_DIM; d += 8) {
                        _mm256_storeu_ps(dh + d, _mm256_fmadd_ps(wv, _mm256_loadu_ps(sh + d), _mm256_loadu_ps(dh + d)));
                    }
                }
            }

            alignas(32) float ma[MAX_G_PAD], la[MAX_G_PAD];
            for (int v = 0; v < NV; ++v) {
                _mm256_store_ps(ma + v * 8, m_all[v]);
                _mm256_store_ps(la + v * 8, l_all[v]);
            }
            for (int h = 0; h < G; ++h) {
                const size_t idx = (static_cast<size_t>(r) * NH_Q + kv * G + h) * 2;
                if (la[h] > 0.0f) {
                    j.out_ml[idx + 0] = ma[h];
                    j.out_ml[idx + 1] = la[h];
                } else {
                    j.out_ml[idx + 0] = -1e30f;
                    j.out_ml[idx + 1] = 0.0f;
                }
            }
        }
    }
}

struct GatherJob {
    const ColdBlockF16* pool;
    const int32_t* block_ids;
    uint16_t* dst_slab;  // [n_blocks][2 (K,V)][4 tok][2 kv][256]
    int n_blocks;
};

static void gather_worker_fn(int tid, int nt, void* vctx) {
    auto* g = static_cast<GatherJob*>(vctx);
    const int b0 = (g->n_blocks * tid) / nt;
    const int b1 = (g->n_blocks * (tid + 1)) / nt;
    for (int i = b0; i < b1; ++i) {
        const ColdBlockF16* src = g->pool + g->block_ids[i];
        uint16_t* dst_k = g->dst_slab + static_cast<size_t>(i) * 4096;
        uint16_t* dst_v = dst_k + 2048;
        for (int t = 0; t < BLK_TOK; ++t) {
            std::memcpy(dst_k + (t * 2 + 0) * HEAD_DIM, src->k[0][t], HEAD_DIM * sizeof(uint16_t));
            std::memcpy(dst_k + (t * 2 + 1) * HEAD_DIM, src->k[1][t], HEAD_DIM * sizeof(uint16_t));
            std::memcpy(dst_v + (t * 2 + 0) * HEAD_DIM, src->v[0][t], HEAD_DIM * sizeof(uint16_t));
            std::memcpy(dst_v + (t * 2 + 1) * HEAD_DIM, src->v[1][t], HEAD_DIM * sizeof(uint16_t));
        }
    }
}

static std::vector<int> detect_allowed_cpus() {
    std::vector<int> cpus;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (pthread_getaffinity_np(pthread_self(), sizeof(set), &set) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
        }
    }
    return cpus;
}

static void pin_current_thread(int cpu_id) {
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_id, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}

static void zero_out_ml(float* out_ml, int rows, int nh_q) {
    const int total = rows * nh_q;
    for (int i = 0; i < total; ++i) {
        out_ml[i * 2 + 0] = -1e30f;
        out_ml[i * 2 + 1] = 0.0f;
    }
}

static void convert_q_f16_scaled(const uint16_t* src, float* dst, int n_elems) {
    const __m256 scale = _mm256_set1_ps(Q_SCALE);
    for (int i = 0; i < n_elems; i += 8) {
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(v, scale));
    }
}

}  // namespace

struct Ddr5KvHandle {
    int n_layers = 0;
    int max_blocks_per_layer = 0;
    int n_threads = 1;
    std::vector<int> pin_cpus;

    // Demand-paged MADV_HUGEPAGE cold KV arenas (one per layer)
    std::vector<ColdBlockF16*> arenas;
    size_t arena_bytes_per_layer = 0;

    // Mapped-pinned doorbells owned by Rust (`PinnedHostBuf`); nullptr in CPU-only test mode
    Ddr5LayerDoorbell* doorbells = nullptr;
    uint32_t* fault_ptr = nullptr;
    std::unique_ptr<std::atomic<uint64_t>[]> seen_seq;

    // Thread pool synchronization
    std::mutex pool_mu;
    std::mutex worker_mu;
    std::condition_variable worker_cv;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> workers_sleep{true};
    alignas(64) std::atomic<bool> stop{false};
    void (*work_fn)(int tid, int nt, void* ctx) = nullptr;
    void* work_ctx = nullptr;

    // Dispatcher synchronization
    std::mutex disp_mu;
    std::condition_variable disp_cv;
    std::thread dispatcher;
    alignas(64) std::atomic<int> active_guards{0};
    alignas(64) std::atomic<uint64_t> spin_until_ns{0};
    alignas(64) std::atomic<bool> busy{false};

    // Stats (relaxed atomics, updated by dispatcher)
    std::atomic<uint64_t> requests_served{0};
    std::atomic<uint64_t> blocks_computed{0};
    std::atomic<uint64_t> total_compute_ns{0};
    std::atomic<uint64_t> prefills_gathered{0};

    // Scratch buffers (used only under `pool_mu`!)
    std::vector<float> q_scaled;   // MAX_ROWS * MAX_NH_Q * HEAD_DIM
    std::vector<float> part_o;     // max(2, nt) * MAX_ROWS * MAX_G * HEAD_DIM
    std::vector<float> part_m;     // max(2, nt) * MAX_ROWS * MAX_G_PAD
    std::vector<float> part_l;     // max(2, nt) * MAX_ROWS * MAX_G_PAD
    std::vector<int32_t> uniq_blocks;
    std::vector<uint8_t> row_masks;
    std::vector<int32_t> ht_keys;
    std::vector<uint16_t> ht_idx;
    std::vector<uint32_t> ht_gen_arr;
    uint32_t ht_gen = 1;

    void wake_workers() {
        if (workers_sleep.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lk(worker_mu);
                workers_sleep.store(false, std::memory_order_release);
            }
            worker_cv.notify_all();
        }
    }

    void park_workers() {
        if (!workers_sleep.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(worker_mu);
            workers_sleep.store(true, std::memory_order_release);
        }
    }

    // Must be called with `pool_mu` held!
    void run_parallel_locked(void (*fn)(int, int, void*), void* ctx) {
        if (n_threads <= 1) {
            fn(0, 1, ctx);
            return;
        }
        work_fn = fn;
        work_ctx = ctx;
        done.store(0, std::memory_order_relaxed);
        // Clear `workers_sleep` and advance `epoch` atomically under `worker_mu` so an idle
        // dispatcher calling `park_workers()` can never strand a sleeping worker on a missed wakeup.
        {
            std::lock_guard<std::mutex> lk(worker_mu);
            workers_sleep.store(false, std::memory_order_release);
            epoch.fetch_add(1, std::memory_order_release);
        }
        worker_cv.notify_all();
        fn(0, n_threads, ctx);
        while (done.load(std::memory_order_acquire) < n_threads - 1) {
            _mm_pause();
        }
    }

    int eval_attention_locked(
        int layer,
        const uint16_t* q_f16,
        const int32_t* blocks,
        int rows,
        int nh_q,
        int pos,
        int cold_end,
        int n_sink,
        int top_k,
        float* out_o,
        float* out_ml,
        int* out_cold_blocks_used
    ) {
        if (out_cold_blocks_used) *out_cold_blocks_used = 0;
        if (layer < 0 || layer >= n_layers || rows < 1 || rows > MAX_ROWS ||
            (nh_q != 16 && nh_q != 24) || pos < 0 || n_sink < 0 || cold_end < 0 ||
            (n_sink & 3) != 0 || (cold_end & 3) != 0 ||
            (cold_end / BLK_TOK) > max_blocks_per_layer ||
            top_k < 0 || top_k > TOP_K_MAX) {
            if (rows >= 1 && rows <= MAX_ROWS && (nh_q == 16 || nh_q == 24)) {
                zero_out_ml(out_ml, rows, nh_q);
            }
            return -1;
        }

        const int cold_lo = n_sink / BLK_TOK;
        const int cold_hi = cold_end / BLK_TOK;
        if (cold_hi <= cold_lo) {
            zero_out_ml(out_ml, rows, nh_q);
            return 0;
        }

        int n_uniq = 0;
        if (rows == 1) {
            const int length = pos + 1;
            if (length / BLK_TOK <= TOP_K_MAX) {
                const int lim = std::min(cold_hi, length / BLK_TOK);
                for (int blk = cold_lo; blk < lim; ++blk) {
                    uniq_blocks[n_uniq] = blk;
                    row_masks[n_uniq] = 1u;
                    ++n_uniq;
                }
            } else {
                if (!blocks || top_k == 0) {
                    zero_out_ml(out_ml, rows, nh_q);
                    return -2;
                }
                for (int k = 0; k < top_k; ++k) {
                    const int blk = blocks[k];
                    if (blk >= cold_lo && blk < cold_hi) {
                        uniq_blocks[n_uniq] = blk;
                        row_masks[n_uniq] = 1u;
                        ++n_uniq;
                    }
                }
            }
        } else {
            ++ht_gen;
            if (ht_gen == 0) {
                std::fill(ht_gen_arr.begin(), ht_gen_arr.end(), 0u);
                ht_gen = 1;
            }
            auto add_blk = [&](int blk, uint8_t bit) {
                uint32_t slot = (static_cast<uint32_t>(blk) * 2654435761u) & HT_MASK;
                while (true) {
                    if (ht_gen_arr[slot] != ht_gen) {
                        if (n_uniq >= MAX_UNIQ_BLOCKS) return;
                        ht_gen_arr[slot] = ht_gen;
                        ht_keys[slot] = blk;
                        ht_idx[slot] = static_cast<uint16_t>(n_uniq);
                        uniq_blocks[n_uniq] = blk;
                        row_masks[n_uniq] = bit;
                        ++n_uniq;
                        return;
                    }
                    if (ht_keys[slot] == blk) {
                        const uint16_t idx = ht_idx[slot];
                        if ((row_masks[idx] & bit) == 0) {
                            row_masks[idx] |= bit;
                        } else if (n_uniq < MAX_UNIQ_BLOCKS) {
                            // Preserve exact multiplicity if a synthetic test passes duplicates in one row.
                            uniq_blocks[n_uniq] = blk;
                            row_masks[n_uniq] = bit;
                            ++n_uniq;
                        }
                        return;
                    }
                    slot = (slot + 1u) & HT_MASK;
                }
            };

            for (int r = 0; r < rows; ++r) {
                const int length = pos + r + 1;
                const uint8_t bit = static_cast<uint8_t>(1u << r);
                if (length / BLK_TOK <= TOP_K_MAX) {
                    const int lim = std::min(cold_hi, length / BLK_TOK);
                    for (int blk = cold_lo; blk < lim; ++blk) {
                        add_blk(blk, bit);
                    }
                } else {
                    if (!blocks || top_k == 0) {
                        zero_out_ml(out_ml, rows, nh_q);
                        return -2;
                    }
                    const int32_t* rb = blocks + static_cast<size_t>(r) * top_k;
                    for (int k = 0; k < top_k; ++k) {
                        const int blk = rb[k];
                        if (blk >= cold_lo && blk < cold_hi) {
                            add_blk(blk, bit);
                        }
                    }
                }
            }
        }

        if (out_cold_blocks_used) *out_cold_blocks_used = n_uniq;
        if (n_uniq == 0) {
            zero_out_ml(out_ml, rows, nh_q);
            return 0;
        }

        convert_q_f16_scaled(q_f16, q_scaled.data(), rows * nh_q * HEAD_DIM);

        AttnJob job;
        job.q = q_scaled.data();
        job.pool = arenas[layer];
        job.uniq_blocks = uniq_blocks.data();
        job.row_masks = row_masks.data();
        job.n_uniq = n_uniq;
        job.M = rows;
        job.cursor0.store(0, std::memory_order_relaxed);
        job.cursor1.store(0, std::memory_order_relaxed);
        job.part_o = part_o.data();
        job.part_m = part_m.data();
        job.part_l = part_l.data();
        job.out_o = out_o;
        job.out_ml = out_ml;

        if (nh_q == 16) {
            run_parallel_locked(attn_worker_fn<8>, &job);
            attn_merge<8>(job, n_threads);
        } else {
            run_parallel_locked(attn_worker_fn<12>, &job);
            attn_merge<12>(job, n_threads);
        }
        return 0;
    }

    void dispatcher_loop() {
        if (!pin_cpus.empty()) {
            pin_current_thread(pin_cpus[0]);
        }
        while (!stop.load(std::memory_order_acquire)) {
            bool found_any = false;
            for (int l = 0; l < n_layers; ++l) {
                Ddr5LayerDoorbell* db = doorbells + l;
                auto* req_atom = reinterpret_cast<std::atomic<uint64_t>*>(&db->req_seq);
                const uint64_t req = req_atom->load(std::memory_order_acquire);
                if (req > seen_seq[l].load(std::memory_order_acquire)) {
                    found_any = true;
                    busy.store(true, std::memory_order_release);
                    {
                        std::lock_guard<std::mutex> plk(pool_mu);
                        const uint64_t req_now = req_atom->load(std::memory_order_acquire);
                        if (req_now > seen_seq[l].load(std::memory_order_acquire)) {
                            const uint64_t t0 = monotonic_ns();
                            int used = 0;
                            const int st = eval_attention_locked(
                                l,
                                db->q_f16,
                                db->top_k > 0 ? db->blocks : nullptr,
                                db->rows,
                                db->nh_q,
                                db->pos,
                                db->cold_end,
                                db->n_sink,
                                db->top_k,
                                db->out_o,
                                db->out_ml,
                                &used
                            );
                            const uint64_t t1 = monotonic_ns();
                            db->status = st;
                            db->cold_blocks_used = used;
                            seen_seq[l].store(req_now, std::memory_order_release);
                            auto* ack_atom = reinterpret_cast<std::atomic<uint64_t>*>(&db->ack_seq);
                            ack_atom->store(req_now, std::memory_order_release);

                            requests_served.fetch_add(1, std::memory_order_relaxed);
                            blocks_computed.fetch_add(static_cast<uint64_t>(used), std::memory_order_relaxed);
                            total_compute_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
                            spin_until_ns.store(t1 + IDLE_GRACE_NS, std::memory_order_release);
                        }
                    }
                    busy.store(false, std::memory_order_release);
                }
            }
            if (found_any) continue;

            if (active_guards.load(std::memory_order_acquire) > 0 ||
                monotonic_ns() < spin_until_ns.load(std::memory_order_acquire)) {
                _mm_pause();
                continue;
            }

            // Idle: park worker threads to 0% CPU and sleep dispatcher with 1 ms safety wakeup
            // so even an unguarded late GPU submit can never deadlock.
            park_workers();
            std::unique_lock<std::mutex> dlk(disp_mu);
            disp_cv.wait_for(dlk, std::chrono::milliseconds(1), [&]() {
                return stop.load(std::memory_order_acquire) ||
                       active_guards.load(std::memory_order_acquire) > 0 ||
                       monotonic_ns() < spin_until_ns.load(std::memory_order_acquire);
            });
        }
    }
};

extern "C" {

size_t m3tis_ddr5_kv_doorbell_bytes() {
    return sizeof(Ddr5LayerDoorbell);
}

Ddr5KvHandle* m3tis_ddr5_kv_create(
    int n_layers,
    int max_blocks_per_layer,
    int requested_threads,
    void* doorbells_ptr,
    uint32_t* fault_ptr
) {
    if (n_layers <= 0 || max_blocks_per_layer <= 0) return nullptr;

    auto* h = new (std::nothrow) Ddr5KvHandle();
    if (!h) return nullptr;

    h->n_layers = n_layers;
    h->max_blocks_per_layer = max_blocks_per_layer;
    h->doorbells = static_cast<Ddr5LayerDoorbell*>(doorbells_ptr);
    h->fault_ptr = fault_ptr;

    std::vector<int> avail_cpus = detect_allowed_cpus();
    int hw = static_cast<int>(avail_cpus.empty() ? std::thread::hardware_concurrency() : avail_cpus.size());
    if (hw < 1) hw = 1;

    int nt = requested_threads;
    if (nt <= 0) {
        if (hw >= 20) {
            nt = 16;  // 12 P-core threads + 4 E-cores on i5-13600K; leaves 4 E-cores free for OS + CUDA
        } else if (hw >= 12) {
            nt = (hw - 2) & ~1;
        } else if (hw >= 4) {
            nt = (hw - 1) & ~1;
            if (nt < 2) nt = 2;
        } else {
            nt = hw;
        }
    }
    nt = std::clamp(nt, 1, MAX_THREADS);
    h->n_threads = nt;

    // Only pin threads when at least 2 logical CPUs remain free for OS, CUDA driver, and MoE reactor.
    // On hybrid Intel CPUs (e.g., i5-13600K 12P SMT + 8E), pinning `0..15` intentionally keeps P-core
    // SMT siblings paired to hide DDR5 cache-miss latency while leaving 4 E-cores free.
    if (static_cast<int>(avail_cpus.size()) >= nt + 2) {
        h->pin_cpus.assign(avail_cpus.begin(), avail_cpus.begin() + nt);
    }

    // Allocate demand-paged MADV_HUGEPAGE arenas (0 physical RAM until written).
    const size_t raw_bytes = static_cast<size_t>(max_blocks_per_layer) * sizeof(ColdBlockF16);
    const size_t page_sz = 4096;
    h->arena_bytes_per_layer = (raw_bytes + page_sz - 1) & ~(page_sz - 1);
    h->arenas.assign(static_cast<size_t>(n_layers), nullptr);
    for (int l = 0; l < n_layers; ++l) {
        void* p = mmap(nullptr, h->arena_bytes_per_layer, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            for (int j = 0; j < l; ++j) {
                munmap(h->arenas[j], h->arena_bytes_per_layer);
            }
            delete h;
            return nullptr;
        }
#ifdef MADV_HUGEPAGE
        (void)madvise(p, h->arena_bytes_per_layer, MADV_HUGEPAGE);
#endif
        h->arenas[l] = static_cast<ColdBlockF16*>(p);
    }

    const int n_slots = std::max(2, nt);
    h->q_scaled.resize(static_cast<size_t>(MAX_ROWS) * MAX_NH_Q * HEAD_DIM, 0.0f);
    h->part_o.resize(static_cast<size_t>(n_slots) * MAX_ROWS * MAX_G * HEAD_DIM, 0.0f);
    h->part_m.resize(static_cast<size_t>(n_slots) * MAX_ROWS * MAX_G_PAD, -1e30f);
    h->part_l.resize(static_cast<size_t>(n_slots) * MAX_ROWS * MAX_G_PAD, 0.0f);
    h->uniq_blocks.resize(MAX_UNIQ_BLOCKS, 0);
    h->row_masks.resize(MAX_UNIQ_BLOCKS, 0);
    h->ht_keys.resize(HT_SIZE, 0);
    h->ht_idx.resize(HT_SIZE, 0);
    h->ht_gen_arr.resize(HT_SIZE, 0);
    h->seen_seq.reset(new std::atomic<uint64_t>[static_cast<size_t>(n_layers)]);
    for (int l = 0; l < n_layers; ++l) {
        h->seen_seq[l].store(0ULL, std::memory_order_relaxed);
    }

    // Initialize doorbell sequences cleanly if mapped-pinned doorbells were provided.
    if (h->doorbells) {
        for (int l = 0; l < n_layers; ++l) {
            std::memset(h->doorbells + l, 0, sizeof(Ddr5LayerDoorbell));
            zero_out_ml(h->doorbells[l].out_ml, MAX_ROWS, MAX_NH_Q);
        }
    }

    // Spawn worker threads `1 .. nt-1`.
    for (int i = 1; i < nt; ++i) {
        h->workers.emplace_back([h, i]() {
            if (i < static_cast<int>(h->pin_cpus.size())) {
                pin_current_thread(h->pin_cpus[i]);
            }
            uint64_t seen = 0;
            while (true) {
                uint64_t cur = h->epoch.load(std::memory_order_acquire);
                if (cur != seen) {
                    seen = cur;
                    if (h->stop.load(std::memory_order_acquire)) return;
                    h->work_fn(i, h->n_threads, h->work_ctx);
                    h->done.fetch_add(1, std::memory_order_release);
                    continue;
                }
                if (h->stop.load(std::memory_order_acquire)) return;
                if (h->workers_sleep.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(h->worker_mu);
                    h->worker_cv.wait(lk, [&]() {
                        return !h->workers_sleep.load(std::memory_order_acquire) ||
                               h->epoch.load(std::memory_order_acquire) != seen ||
                               h->stop.load(std::memory_order_acquire);
                    });
                } else {
                    _mm_pause();
                }
            }
        });
    }

    // Spawn dispatcher thread if GPU doorbells are attached.
    if (h->doorbells) {
        h->dispatcher = std::thread([h]() { h->dispatcher_loop(); });
    }

    return h;
}

void m3tis_ddr5_kv_destroy(Ddr5KvHandle* h) {
    if (!h) return;
    {
        std::lock_guard<std::mutex> dlk(h->disp_mu);
        h->stop.store(true, std::memory_order_release);
    }
    h->disp_cv.notify_all();
    if (h->dispatcher.joinable()) {
        h->dispatcher.join();
    }
    {
        std::lock_guard<std::mutex> wlk(h->worker_mu);
        h->workers_sleep.store(false, std::memory_order_release);
    }
    h->worker_cv.notify_all();
    for (auto& w : h->workers) {
        if (w.joinable()) w.join();
    }
    for (ColdBlockF16* p : h->arenas) {
        if (p) munmap(p, h->arena_bytes_per_layer);
    }
    delete h;
}

int m3tis_ddr5_kv_num_threads(const Ddr5KvHandle* h) {
    return h ? h->n_threads : 0;
}

void m3tis_ddr5_kv_guard_enter(Ddr5KvHandle* h) {
    if (!h) return;
    h->spin_until_ns.store(monotonic_ns() + IDLE_GRACE_NS, std::memory_order_release);
    h->active_guards.fetch_add(1, std::memory_order_acq_rel);
    h->wake_workers();
    {
        std::lock_guard<std::mutex> dlk(h->disp_mu);
    }
    h->disp_cv.notify_all();
}

void m3tis_ddr5_kv_guard_exit(Ddr5KvHandle* h) {
    if (!h) return;
    h->spin_until_ns.store(monotonic_ns() + IDLE_GRACE_NS, std::memory_order_release);
    h->active_guards.fetch_sub(1, std::memory_order_acq_rel);
}

// Wait until dispatcher is completely idle and synchronize `seen_seq` / `req_seq` / `ack_seq`
// (caller must have already synchronized the GPU compute stream!).
void m3tis_ddr5_kv_sync_doorbells(Ddr5KvHandle* h) {
    if (!h || !h->doorbells) return;
    // Wait until any in-flight layer dispatch completes.
    while (h->busy.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    std::lock_guard<std::mutex> plk(h->pool_mu);
    for (int l = 0; l < h->n_layers; ++l) {
        Ddr5LayerDoorbell* db = h->doorbells + l;
        auto* req_atom = reinterpret_cast<std::atomic<uint64_t>*>(&db->req_seq);
        auto* ack_atom = reinterpret_cast<std::atomic<uint64_t>*>(&db->ack_seq);
        const uint64_t req = req_atom->load(std::memory_order_acquire);
        h->seen_seq[l].store(req, std::memory_order_release);
        db->status = 0;
        ack_atom->store(req, std::memory_order_release);
    }
}

// Ingest packed 4-token blocks produced by `SparseKvPoolKernels::pack_f16_blocks`:
// each block is `[2(K,V)][4 tok][2 kv][256]` FP16 (4096 uint16 = 8192 bytes).
int m3tis_ddr5_kv_ingest_packed_blocks(
    Ddr5KvHandle* h,
    int layer,
    int block_start,
    const uint16_t* src_packed,
    int n_blocks
) {
    if (!h || layer < 0 || layer >= h->n_layers || block_start < 0 || n_blocks < 0) return -1;
    if (n_blocks == 0) return 0;
    if (!src_packed || block_start + n_blocks > h->max_blocks_per_layer) return -1;

    ColdBlockF16* base = h->arenas[layer] + block_start;
    for (int b = 0; b < n_blocks; ++b) {
        const uint16_t* sk = src_packed + static_cast<size_t>(b) * 4096;
        const uint16_t* sv = sk + 2048;
        ColdBlockF16* dst = base + b;
        for (int t = 0; t < BLK_TOK; ++t) {
            std::memcpy(dst->k[0][t], sk + (t * 2 + 0) * HEAD_DIM, HEAD_DIM * sizeof(uint16_t));
            std::memcpy(dst->k[1][t], sk + (t * 2 + 1) * HEAD_DIM, HEAD_DIM * sizeof(uint16_t));
            std::memcpy(dst->v[0][t], sv + (t * 2 + 0) * HEAD_DIM, HEAD_DIM * sizeof(uint16_t));
            std::memcpy(dst->v[1][t], sv + (t * 2 + 1) * HEAD_DIM, HEAD_DIM * sizeof(uint16_t));
        }
    }
    return 0;
}

// Parallel gather of `n_blocks` cold blocks into `PagedF16View::pool_slab` layout:
// `[slot][2(K,V)][4 tok][2 kv][256]` FP16.
int m3tis_ddr5_kv_gather_paged_slab(
    Ddr5KvHandle* h,
    int layer,
    const int32_t* block_ids,
    int n_blocks,
    uint16_t* dst_slab
) {
    if (!h || layer < 0 || layer >= h->n_layers || n_blocks < 0) return -1;
    if (n_blocks == 0) return 0;
    if (!block_ids || !dst_slab) return -1;

    for (int i = 0; i < n_blocks; ++i) {
        if (block_ids[i] < 0 || block_ids[i] >= h->max_blocks_per_layer) return -1;
    }

    GatherJob job{h->arenas[layer], block_ids, dst_slab, n_blocks};
    if (n_blocks < 32 || h->n_threads <= 1) {
        gather_worker_fn(0, 1, &job);
    } else {
        std::lock_guard<std::mutex> plk(h->pool_mu);
        h->run_parallel_locked(gather_worker_fn, &job);
    }
    h->prefills_gathered.fetch_add(static_cast<uint64_t>(n_blocks), std::memory_order_relaxed);
    return 0;
}

// Direct raw block export/import for RAM & M3TISPFX v2 disk prefix caching (8192 B/block).
int m3tis_ddr5_kv_export_blocks(
    const Ddr5KvHandle* h,
    int layer,
    int block_start,
    int n_blocks,
    uint8_t* dst_bytes
) {
    if (!h || layer < 0 || layer >= h->n_layers || block_start < 0 || n_blocks < 0) return -1;
    if (n_blocks == 0) return 0;
    if (!dst_bytes || block_start + n_blocks > h->max_blocks_per_layer) return -1;
    std::memcpy(dst_bytes, h->arenas[layer] + block_start,
                static_cast<size_t>(n_blocks) * sizeof(ColdBlockF16));
    return 0;
}

int m3tis_ddr5_kv_import_blocks(
    Ddr5KvHandle* h,
    int layer,
    int block_start,
    int n_blocks,
    const uint8_t* src_bytes
) {
    if (!h || layer < 0 || layer >= h->n_layers || block_start < 0 || n_blocks < 0) return -1;
    if (n_blocks == 0) return 0;
    if (!src_bytes || block_start + n_blocks > h->max_blocks_per_layer) return -1;
    std::memcpy(h->arenas[layer] + block_start, src_bytes,
                static_cast<size_t>(n_blocks) * sizeof(ColdBlockF16));
    return 0;
}

// Synchronous CPU evaluation entry point (for unit tests without GPU doorbells).
int m3tis_ddr5_kv_eval_sync(
    Ddr5KvHandle* h,
    int layer,
    const uint16_t* q_f16,
    const int32_t* blocks,
    int rows,
    int nh_q,
    int pos,
    int cold_end,
    int n_sink,
    int top_k,
    float* out_o,
    float* out_ml,
    int* out_cold_blocks_used
) {
    if (!h || !q_f16 || !out_o || !out_ml) return -1;
    std::lock_guard<std::mutex> plk(h->pool_mu);
    return h->eval_attention_locked(
        layer, q_f16, blocks, rows, nh_q, pos, cold_end, n_sink, top_k,
        out_o, out_ml, out_cold_blocks_used
    );
}

void m3tis_ddr5_kv_get_stats(
    const Ddr5KvHandle* h,
    uint64_t* requests_served,
    uint64_t* blocks_computed,
    uint64_t* total_compute_ns,
    uint64_t* prefills_gathered
) {
    if (!h) return;
    if (requests_served) *requests_served = h->requests_served.load(std::memory_order_relaxed);
    if (blocks_computed) *blocks_computed = h->blocks_computed.load(std::memory_order_relaxed);
    if (total_compute_ns) *total_compute_ns = h->total_compute_ns.load(std::memory_order_relaxed);
    if (prefills_gathered) *prefills_gathered = h->prefills_gathered.load(std::memory_order_relaxed);
}

}  // extern "C"
