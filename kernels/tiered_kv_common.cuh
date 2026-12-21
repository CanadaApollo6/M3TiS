#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>

namespace m3tis_tkv {

__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t lop3_fe(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xFE;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float rht_sign(int i) {
    uint32_t h = (uint32_t)(i + 1) * 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

// In-register normalized Walsh-Hadamard transform of length `D = 32 * E` across one 32-lane warp.
// Satisfies `H_D^T = H_D` and `H_D * H_D = I_D`.
template <int E>
__device__ __forceinline__ void wht_warp(float x[E], int lane) {
    // Intra-lane butterflies (size E in {2, 4, 8})
#pragma unroll
    for (int j = 0; j < E; j += 2) {
        const float a = x[j];
        const float b = x[j + 1];
        x[j]     = a + b;
        x[j + 1] = a - b;
    }
    if constexpr (E >= 4) {
#pragma unroll
        for (int j = 0; j < E; j += 4) {
            const float a0 = x[j],     a1 = x[j + 1];
            const float b0 = x[j + 2], b1 = x[j + 3];
            x[j]     = a0 + b0;
            x[j + 1] = a1 + b1;
            x[j + 2] = a0 - b0;
            x[j + 3] = a1 - b1;
        }
    }
    if constexpr (E >= 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = x[j];
            const float b = x[j + 4];
            x[j]     = a + b;
            x[j + 4] = a - b;
        }
    }

    // Inter-lane butterflies (size 32)
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int j = 0; j < E; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, x[j], off);
            x[j] = hi ? (other - x[j]) : (x[j] + other);
        }
    }

    constexpr float inv_sqrt_d = (E == 2) ? 0.125f : ((E == 4) ? 0.08838834764831845f : 0.0625f);
#pragma unroll
    for (int j = 0; j < E; ++j) {
        x[j] *= inv_sqrt_d;
    }
}

// Forward Randomized Hadamard Transform: `y = H_D (S x)`
template <int E>
__device__ __forceinline__ void rht_fwd(float x[E], int lane) {
    const int base = lane * E;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        x[j] *= rht_sign(base + j);
    }
    wht_warp<E>(x, lane);
}

// Inverse Randomized Hadamard Transform: `x = S (H_D y)` (exact inverse since `H_D^2 = I` and `S^2 = I`)
template <int E>
__device__ __forceinline__ void rht_inv(float x[E], int lane) {
    wht_warp<E>(x, lane);
    const int base = lane * E;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        x[j] *= rht_sign(base + j);
    }
}

template <int E>
__device__ __forceinline__ void load_bf16_vec(const __nv_bfloat16* src, float out[E], int lane) {
    const __nv_bfloat16* p = src + lane * E;
    if constexpr (E == 2) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(p);
        const float2 f = __bfloat1622float2(b2);
        out[0] = f.x;
        out[1] = f.y;
    } else if constexpr (E == 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else {
        const uint4 u = *reinterpret_cast<const uint4*>(p);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b2[i]);
            out[2 * i]     = f.x;
            out[2 * i + 1] = f.y;
        }
    }
}

// Quantize one rotated warp vector `x[E]` into per-group-32 affine Q4 (`gs = 32`).
// `D = 32 * E`, `G = E` groups of 32 elements (`32 / E` consecutive lanes per group).
template <int D>
__device__ __forceinline__ void pack_q4_gs32(
    const float x[D / 32],
    uint8_t* __restrict__ q_dst,   // [D / 2] bytes for this (slot, kv_head)
    half2* __restrict__ s_dst,     // [D / 32] half2 for this (slot, kv_head)
    int lane
) {
    constexpr int E = D / 32;              // 2, 4, 8
    constexpr int LANES_PER_G = 32 / E;    // 16, 8, 4
    const int grp = lane / LANES_PER_G;    // 0 .. E-1
    const int sub = lane & (LANES_PER_G - 1);

    float mn = x[0];
    float mx = x[0];
#pragma unroll
    for (int j = 1; j < E; ++j) {
        mn = fminf(mn, x[j]);
        mx = fmaxf(mx, x[j]);
    }
#pragma unroll
    for (int off = LANES_PER_G >> 1; off >= 1; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }

    const float span = mx - mn;
    const half h_sc = __float2half_rn((span > 0.0f) ? (span * (1.0f / 15.0f)) : 0.0f);
    const half h_zr = __float2half_rn(mn);
    const float f_sc = __half2float(h_sc);
    const float f_zr = __half2float(h_zr);
    const float inv_sc = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;

    uint32_t packed = 0u;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        int q = (inv_sc > 0.0f) ? __float2int_rn(fminf(15.0f, fmaxf(0.0f, (x[j] - f_zr) * inv_sc))) : 0;
        packed |= ((uint32_t)(q & 0xF)) << (j * 4);
    }

    if constexpr (E == 2) {
        q_dst[lane] = (uint8_t)packed;
    } else if constexpr (E == 4) {
        reinterpret_cast<uint16_t*>(q_dst)[lane] = (uint16_t)packed;
    } else {
        reinterpret_cast<uint32_t*>(q_dst)[lane] = packed;
    }
    if (sub == 0) {
        s_dst[grp] = __halves2half2(h_sc, h_zr);
    }
}

// Quantize one rotated warp vector `x[E]` into StrataFlux-KV nested 2-bit VRAM + 4-bit pinned-RAM
// (`gs = 64`, 6-bit total = 64 levels, 2.50 bpw VRAM).
template <int D>
__device__ __forceinline__ void pack_kvarn2_gs64(
    const float x[D / 32],
    uint8_t* __restrict__ q2_dst,   // [D / 4] bytes in VRAM (top 2 bits per elem)
    uint8_t* __restrict__ ref4_dst, // nullable [D / 2] bytes in pinned RAM (lower 4 bits per elem)
    half2* __restrict__ s_dst,      // [D / 64] half2 (scale, zero) in VRAM
    int lane
) {
    constexpr int E = D / 32;               // 2, 4, 8
    constexpr int LANES_PER_G64 = 64 / E;   // 32, 16, 8
    const int grp = lane / LANES_PER_G64;   // 0 .. D/64 - 1
    const int sub = lane & (LANES_PER_G64 - 1);

    float mn = x[0];
    float mx = x[0];
#pragma unroll
    for (int j = 1; j < E; ++j) {
        mn = fminf(mn, x[j]);
        mx = fmaxf(mx, x[j]);
    }
#pragma unroll
    for (int off = LANES_PER_G64 >> 1; off >= 1; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }

    const float span = mx - mn;
    const float sc_raw = (span > 0.0f) ? fminf(span * (1.0f / 63.0f), 65504.0f) : 0.0f;
    const float zr_raw = fminf(fmaxf(mn, -65504.0f), 65504.0f);
    const half h_sc = __float2half_rn(sc_raw);
    const half h_zr = __float2half_rn(zr_raw);
    const float f_sc = __half2float(h_sc);
    const float f_zr = __half2float(h_zr);
    const float inv_sc = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;

    uint32_t packed2 = 0u;
    uint32_t packed4 = 0u;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        const int q6 = (inv_sc > 0.0f)
            ? __float2int_rn(fminf(63.0f, fmaxf(0.0f, (x[j] - f_zr) * inv_sc)))
            : 0;
        packed2 |= ((uint32_t)((q6 >> 4) & 3)) << (j * 2);
        packed4 |= ((uint32_t)(q6 & 0xF)) << (j * 4);
    }

    if constexpr (E == 2) {
        const uint32_t partner = __shfl_xor_sync(0xffffffffu, packed2, 1);
        if ((lane & 1) == 0) {
            q2_dst[lane >> 1] = (uint8_t)(packed2 | (partner << 4));
        }
    } else if constexpr (E == 4) {
        q2_dst[lane] = (uint8_t)packed2;
    } else {
        reinterpret_cast<uint16_t*>(q2_dst)[lane] = (uint16_t)packed2;
    }

    if (ref4_dst != nullptr) {
        if constexpr (E == 2) {
            ref4_dst[lane] = (uint8_t)packed4;
        } else if constexpr (E == 4) {
            reinterpret_cast<uint16_t*>(ref4_dst)[lane] = (uint16_t)packed4;
        } else {
            reinterpret_cast<uint32_t*>(ref4_dst)[lane] = packed4;
        }
    }
    if (sub == 0) {
        s_dst[grp] = __halves2half2(h_sc, h_zr);
    }
}

// Coarse 2-bit VRAM-only dequant (unbiased midpoint `q2 * 16 + 7.5` of each 16-level bucket).
template <int D>
__device__ __forceinline__ void dequant_kvarn2_2b_gs64(
    const uint8_t* __restrict__ q2_src,
    const half2* __restrict__ s_src,
    float out[D / 32],
    int lane
) {
    constexpr int E = D / 32;
    constexpr int LANES_PER_G64 = 64 / E;
    const int grp = lane / LANES_PER_G64;

    uint32_t packed2;
    if constexpr (E == 2) {
        const uint8_t b = __ldg(q2_src + (lane >> 1));
        packed2 = (lane & 1) ? ((uint32_t)b >> 4) : ((uint32_t)b & 0xFu);
    } else if constexpr (E == 4) {
        packed2 = (uint32_t)__ldg(q2_src + lane);
    } else {
        packed2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(q2_src) + lane);
    }
    const half2 sz = __ldg(s_src + grp);
    const float sc = __low2float(sz);
    const float zr = __high2float(sz);

#pragma unroll
    for (int j = 0; j < E; ++j) {
        const uint32_t q2 = (packed2 >> (j * 2)) & 3u;
        const float q2_16 = __uint_as_float(lop3_ea(q2 << 4, 0x00000030u, 0x4B000000u)) - 8388608.0f;
        out[j] = (sc > 0.0f) ? fmaf(q2_16 + 7.5f, sc, zr) : zr;
    }
}

// Refined 6-bit nested dequant combining VRAM top-2 bits + pinned-RAM lower-4 refinement bits.
template <int D>
__device__ __forceinline__ void dequant_kvarn2_6b_gs64(
    const uint8_t* __restrict__ q2_src,
    const uint8_t* __restrict__ ref4_src,
    const half2* __restrict__ s_src,
    float out[D / 32],
    int lane
) {
    if (ref4_src == nullptr) {
        dequant_kvarn2_2b_gs64<D>(q2_src, s_src, out, lane);
        return;
    }
    constexpr int E = D / 32;
    constexpr int LANES_PER_G64 = 64 / E;
    const int grp = lane / LANES_PER_G64;

    uint32_t packed2;
    uint32_t packed4;
    if constexpr (E == 2) {
        const uint8_t b = __ldg(q2_src + (lane >> 1));
        packed2 = (lane & 1) ? ((uint32_t)b >> 4) : ((uint32_t)b & 0xFu);
        packed4 = (uint32_t)ref4_src[lane];
    } else if constexpr (E == 4) {
        packed2 = (uint32_t)__ldg(q2_src + lane);
        packed4 = (uint32_t)reinterpret_cast<const uint16_t*>(ref4_src)[lane];
    } else {
        packed2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(q2_src) + lane);
        packed4 = reinterpret_cast<const uint32_t*>(ref4_src)[lane];
    }
    const half2 sz = __ldg(s_src + grp);
    const float sc = __low2float(sz);
    const float zr = __high2float(sz);

#pragma unroll
    for (int j = 0; j < E; ++j) {
        const uint32_t q2 = (packed2 >> (j * 2)) & 3u;
        const uint32_t q4 = (packed4 >> (j * 4)) & 0xFu;
        const float q6 = __uint_as_float(lop3_fe(q2 << 4, q4, 0x4B000000u)) - 8388608.0f;
        out[j] = fmaf(q6, sc, zr);
    }
}

template <int D>
__device__ __forceinline__ void dequant_q4_gs32(
    const uint8_t* __restrict__ q_src,
    const half2* __restrict__ s_src,
    float out[D / 32],
    int lane
) {
    constexpr int E = D / 32;
    constexpr int LANES_PER_G = 32 / E;
    const int grp = lane / LANES_PER_G;

    uint32_t packed;
    if constexpr (E == 2) {
        packed = (uint32_t)__ldg(q_src + lane);
    } else if constexpr (E == 4) {
        packed = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(q_src) + lane);
    } else {
        packed = __ldg(reinterpret_cast<const uint32_t*>(q_src) + lane);
    }
    const half2 sz = __ldg(s_src + grp);
    const float sc = __low2float(sz);
    const float zr = __high2float(sz);

    // 0-ULP bit-exact LOP3 nibble decode (zero I2FP.F32.U32; 0 shifts for E<=4, 1 shift for E==8).
    out[0] = fmaf(__uint_as_float(lop3_ea(packed, 0x0000000Fu, 0x4B000000u)) - 8388608.0f, sc, zr);
    out[1] = fmaf(__uint_as_float(lop3_ea(packed, 0x000000F0u, 0x49000000u)) - 524288.0f,  sc, zr);
    if constexpr (E >= 4) {
        out[2] = fmaf(__uint_as_float(lop3_ea(packed, 0x00000F00u, 0x47000000u)) - 32768.0f, sc, zr);
        out[3] = fmaf(__uint_as_float(lop3_ea(packed, 0x0000F000u, 0x45000000u)) - 2048.0f,  sc, zr);
    }
    if constexpr (E == 8) {
        out[4] = fmaf(__uint_as_float(lop3_ea(packed, 0x000F0000u, 0x43000000u)) - 128.0f, sc, zr);
        const uint32_t phi = packed >> 20;
        out[5] = fmaf(__uint_as_float(lop3_ea(phi, 0x0000000Fu, 0x4B000000u)) - 8388608.0f, sc, zr);
        out[6] = fmaf(__uint_as_float(lop3_ea(phi, 0x000000F0u, 0x49000000u)) - 524288.0f,  sc, zr);
        out[7] = fmaf(__uint_as_float(lop3_ea(phi, 0x00000F00u, 0x47000000u)) - 32768.0f,   sc, zr);
    }
}

template <int D>
__device__ __forceinline__ void pack_int8_vec(
    const float x[D / 32],
    int8_t* __restrict__ q_dst, // [D] int8
    float* __restrict__ s_dst,  // [1] f32
    int lane
) {
    constexpr int E = D / 32;
    float amax = fabsf(x[0]);
#pragma unroll
    for (int j = 1; j < E; ++j) amax = fmaxf(amax, fabsf(x[j]));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    int8_t* dst = q_dst + lane * E;
    if constexpr (E == 2) {
        int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, x[0] * inv_sc)));
        int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, x[1] * inv_sc)));
        uint16_t w = (uint16_t)((uint8_t)(int8_t)q0) | ((uint16_t)((uint8_t)(int8_t)q1) << 8);
        *reinterpret_cast<uint16_t*>(dst) = w;
    } else if constexpr (E == 4) {
        uint32_t w = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, x[j] * inv_sc)));
            w |= ((uint32_t)(uint8_t)(int8_t)q) << (j * 8);
        }
        *reinterpret_cast<uint32_t*>(dst) = w;
    } else {
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, x[j] * inv_sc)));
            int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, x[j + 4] * inv_sc)));
            w0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (j * 8);
            w1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (j * 8);
        }
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
    }
    if (lane == 0) *s_dst = sc;
}

template <int D>
__device__ __forceinline__ void dequant_int8_vec(
    const int8_t* __restrict__ q_src,
    float sc,
    float out[D / 32],
    int lane
) {
    constexpr int E = D / 32;
    const int8_t* src = q_src + lane * E;
    if constexpr (E == 2) {
        uint16_t w = __ldg(reinterpret_cast<const uint16_t*>(src));
        out[0] = (float)(int8_t)(w & 0xFFu) * sc;
        out[1] = (float)(int8_t)(w >> 8) * sc;
    } else if constexpr (E == 4) {
        uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(src));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j] = (float)(int8_t)((w >> (j * 8)) & 0xFFu) * sc;
        }
    } else {
        uint2 w = __ldg(reinterpret_cast<const uint2*>(src));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j]     = (float)(int8_t)((w.x >> (j * 8)) & 0xFFu) * sc;
            out[j + 4] = (float)(int8_t)((w.y >> (j * 8)) & 0xFFu) * sc;
        }
    }
}

template<int E>
__device__ __forceinline__ void load_f16_vec(const half* src, float out[E], int lane) {
    using Vec = typename std::conditional<E == 8, uint4,
                typename std::conditional<E == 4, uint2, uint32_t>::type>::type;
    const Vec packed = reinterpret_cast<const Vec*>(src)[lane];
    #pragma unroll
    for (int i = 0; i < E / 2; ++i) {
        float2 pair = __half22float2(reinterpret_cast<const half2*>(&packed)[i]);
        out[2*i] = pair.x;
        out[2*i+1] = pair.y;
    }
}

template<int E>
__device__ __forceinline__ void store_f16_vec(half* dst, const float x[E]) {
    #pragma unroll
    for (int i = 0; i < E / 2; ++i)
        reinterpret_cast<half2*>(dst)[i] = __floats2half2_rn(x[2*i], x[2*i+1]);
}

// By-value kernel argument. Layout matches Rust TieredKvF16View.
struct F16View {
    const half *hot_k, *hot_v, *sink_k, *sink_v;
    const void *cold_k_q, *cold_k_s, *cold_v_q, *cold_v_s;
    const uint8_t *cold_k_ref, *cold_v_ref;
    int hot_cap, n_sink, cold_end, cold_fmt;

    __device__ void control(const int* position) {
        if (position) {
            cold_end = position[2];
            n_sink = position[3];
        }
    }
};
static_assert(sizeof(F16View) == 96);

// By-value Qwen4 argument. Each global slot is four tokens of K followed by four of V.
struct PagedF16View {
    const half *hot_k, *hot_v, *sink_k, *sink_v, *pool_slab;
    const int* block_table;
    int hot_cap, n_sink, cold_end, block_tokens, pool_slots, max_blocks;

    __device__ void control(const int* position) {
        if (position) {
            cold_end = position[2];
            n_sink = position[3];
        }
    }
};
static_assert(sizeof(PagedF16View) == 72);

template<bool V>
__device__ __forceinline__ uint4 load_paged_kv_token_f16(
        const PagedF16View& view, int token, int head, int lane) {
    if (token < 0) return make_uint4(0, 0, 0, 0);
    const half* base;
    int offset;
    if (token >= view.cold_end) {
        base = V ? view.hot_v : view.hot_k;
        offset = token % view.hot_cap;
    } else if (token < view.n_sink) {
        base = V ? view.sink_v : view.sink_k;
        offset = token;
    } else {
        const int blk = token / view.block_tokens;
        if (unsigned(blk) >= unsigned(view.max_blocks)) return make_uint4(0, 0, 0, 0);
        const int slot = __ldg(view.block_table + blk);
        if (unsigned(slot) >= unsigned(view.pool_slots)) return make_uint4(0, 0, 0, 0);
        base = view.pool_slab + size_t(slot) * 4096 + (V ? 2048 : 0);
        offset = token % view.block_tokens;
    }
    return reinterpret_cast<const uint4*>(base)[(size_t(offset) * 2 + head) * 32 + lane];
}

// By-value Qwen4 argument for Split GPU+CPU DDR5 cold-KV attention (GPU attends sinks + hot ring only).
struct Ddr5HotSinkView {
    const half *hot_k, *hot_v, *sink_k, *sink_v;
    int hot_cap, n_sink, cold_end, _pad;

    __device__ void control(const int* position) {
        if (position) {
            cold_end = position[2];
            n_sink = position[3];
        }
    }
};
static_assert(sizeof(Ddr5HotSinkView) == 48);

template<bool V>
__device__ __forceinline__ uint4 load_ddr5_hotsink_token_f16(
        const Ddr5HotSinkView& view, int token, int head, int lane) {
    if (token < 0) return make_uint4(0, 0, 0, 0);
    const half* base;
    int offset;
    if (token >= view.cold_end) {
        base = V ? view.hot_v : view.hot_k;
        offset = token % view.hot_cap;
    } else if (token < view.n_sink) {
        base = V ? view.sink_v : view.sink_k;
        offset = token;
    } else {
        return make_uint4(0, 0, 0, 0);
    }
    return reinterpret_cast<const uint4*>(base)[(size_t(offset) * 2 + head) * 32 + lane];
}

__device__ __forceinline__ int q4_cache_token_abs(const int* blocks, int index, int length) {
    if (length / 4 <= 512) return index;
    return index < 2048 ? blocks[index / 4] * 4 + index % 4 : length / 4 * 4 + index - 2048;
}

// The whole warp owns one absolute token and KV head. V selects the value plane.
template<int D, int MODE, bool V>
__device__ __forceinline__ void load_tiered_kv_token_f32(const F16View& kv, int token, int head,
                                                         int lane, float out[D / 32]) {
    if (token >= kv.cold_end || token < kv.n_sink) {
        const bool hot = token >= kv.cold_end;
        const half* base = hot ? (V ? kv.hot_v : kv.hot_k) : (V ? kv.sink_v : kv.sink_k);
        const int slot = hot ? token % kv.hot_cap : token;
        load_f16_vec<D / 32>(base + (size_t(slot) * 2 + head) * D, out, lane);
        return;
    }
    const size_t slot = size_t(token - kv.n_sink) * 2 + head;
    const void* q = V ? kv.cold_v_q : kv.cold_k_q;
    const void* scales = V ? kv.cold_v_s : kv.cold_k_s;
    if constexpr (MODE == 1) {
        dequant_q4_gs32<D>(static_cast<const uint8_t*>(q) + slot * (D / 2),
            static_cast<const half2*>(scales) + slot * (D / 32), out, lane);
        rht_inv<D / 32>(out, lane);
    } else if constexpr (MODE == 4) {
        const uint8_t* ref = V ? kv.cold_v_ref : kv.cold_k_ref;
        dequant_kvarn2_6b_gs64<D>(
            static_cast<const uint8_t*>(q) + slot * (D / 4),
            ref ? (ref + slot * (D / 2)) : nullptr,
            static_cast<const half2*>(scales) + slot * (D / 64),
            out,
            lane
        );
        rht_inv<D / 32>(out, lane);
#pragma unroll
        for (int i = 0; i < D / 32; ++i) {
            out[i] = fminf(fmaxf(out[i], -65504.0f), 65504.0f);
        }
    } else {
        dequant_int8_vec<D>(static_cast<const int8_t*>(q) + slot * D,
            static_cast<const float*>(scales)[slot], out, lane);
    }
}

template<int D, int MODE, bool V>
__device__ __forceinline__ uint4 load_tiered_kv_token_f16(const F16View& kv, int token, int head, int lane) {
    static_assert(D == 256);
    if (token >= kv.cold_end || token < kv.n_sink) {
        const bool hot = token >= kv.cold_end;
        const half* base = hot ? (V ? kv.hot_v : kv.hot_k) : (V ? kv.sink_v : kv.sink_k);
        const int slot = hot ? token % kv.hot_cap : token;
        return reinterpret_cast<const uint4*>(base)[(size_t(slot) * 2 + head) * 32 + lane];
    }
    float x[D / 32];
    load_tiered_kv_token_f32<D, MODE, V>(kv, token, head, lane, x);
    uint4 result;
    store_f16_vec<D / 32>(reinterpret_cast<half*>(&result), x);
    return result;
}

}  // namespace m3tis_tkv
