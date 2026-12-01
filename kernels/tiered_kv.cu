// Clean-room Apache-2.0 NVIDIA Ampere (sm_86) shared Tiered KV Cache kernels for M3TiS.
//
// Layout for global-attention layers (head_dim D in {64, 128, 256}):
//   - Sinks:       positions `0 .. min(pos, n_sink)` pinned in BF16 (`sink_k`, `sink_v`).
//   - Cold archive: positions `n_sink .. cold_end` compressed as either:
//       * WhtQ4 (`mode == 1`): Randomized Walsh-Hadamard Transform (H_D * S) + per-group-32 affine Q4
//         (`5.0 bits/elem`, `3.20x` compression vs BF16; orthogonal so `(H S q).(H S k) = q.k` and
//         `S H sum(p_t H S v_t) = sum(p_t v_t)` with ZERO inverse WHT inside the inner KV loop!).
//       * Int8 (`mode == 2`): per-head-token symmetric INT8 + FP32 scale (`~1.94x` compression).
//   - Hot window:  positions `hot_start .. pos` in BF16 circular ring buffer (`hot_k`, `hot_v`).
//
// Kernels:
//   1. `m3tis_tiered_kv_copy_sinks`: copy newly written positions `< n_sink` from hot ring to BF16 sinks.
//   2. `m3tis_tiered_kv_evict_q4_{64,128,256}` / `m3tis_tiered_kv_evict_int8_{64,128,256}`:
//      compress `n_evict` tokens from hot BF16 ring into cold archive.
//   3. `m3tis_tiered_kv_attend_splitk_{q4,int8}_{64,128,256}`:
//      4-row-tiled split-K online softmax over BF16 sinks (split 0) + cold archive (splits `0..n_cold_splits`),
//      writing directly into `[rows, nh_q, total_splits]` partial softmax buffers.
//   4. `m3tis_tiered_kv_attend_prefill_{q4,int8}_{64,128,256}`:
//      4-row-tiled non-causal prefill pass over BF16 sinks + cold archive, writing initial
//      `(init_m [rows, nh_q], init_l [rows, nh_q], init_o [rows, nh_q, D])` for the hot prefill kernel.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

namespace m3tis_tkv {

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

#pragma unroll
    for (int j = 0; j < E; ++j) {
        const float q = (float)((packed >> (j * 4)) & 0xFu);
        out[j] = fmaf(q, sc, zr);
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

// ============================================================================
// Templated Eviction (Hot BF16 Ring -> Cold WhtQ4 or Int8 Archive)
// ============================================================================
template <int D, bool USE_Q4>
__device__ __forceinline__ void evict_impl(
    const __nv_bfloat16* __restrict__ hot_k,
    const __nv_bfloat16* __restrict__ hot_v,
    void* __restrict__ cold_k_q,
    void* __restrict__ cold_k_s,
    void* __restrict__ cold_v_q,
    void* __restrict__ cold_v_s,
    int32_t evict_pos0,
    int32_t n_evict,
    int32_t n_sink,
    int32_t nh_kv,
    int32_t hot_cap
) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= n_evict || kh >= nh_kv) return;

    constexpr int E = D / 32;
    const int pos = evict_pos0 + t;
    const int h_slot = pos % hot_cap;
    const int c_slot = pos - n_sink;
    const size_t h_off = ((size_t)h_slot * (size_t)nh_kv + (size_t)kh) * (size_t)D;

    float k_reg[E], v_reg[E];
    load_bf16_vec<E>(hot_k + h_off, k_reg, lane);
    load_bf16_vec<E>(hot_v + h_off, v_reg, lane);

    const size_t c_idx = (size_t)c_slot * (size_t)nh_kv + (size_t)kh;
    if constexpr (USE_Q4) {
        rht_fwd<E>(k_reg, lane);
        rht_fwd<E>(v_reg, lane);
        pack_q4_gs32<D>(
            k_reg,
            static_cast<uint8_t*>(cold_k_q) + c_idx * (size_t)(D / 2),
            static_cast<half2*>(cold_k_s) + c_idx * (size_t)E,
            lane
        );
        pack_q4_gs32<D>(
            v_reg,
            static_cast<uint8_t*>(cold_v_q) + c_idx * (size_t)(D / 2),
            static_cast<half2*>(cold_v_s) + c_idx * (size_t)E,
            lane
        );
    } else {
        pack_int8_vec<D>(
            k_reg,
            static_cast<int8_t*>(cold_k_q) + c_idx * (size_t)D,
            static_cast<float*>(cold_k_s) + c_idx,
            lane
        );
        pack_int8_vec<D>(
            v_reg,
            static_cast<int8_t*>(cold_v_q) + c_idx * (size_t)D,
            static_cast<float*>(cold_v_s) + c_idx,
            lane
        );
    }
}

// ============================================================================
// Templated 4-Row-Tiled Split-K Cold + Sink Attention (Decode & Prefill!)
// ============================================================================
// When `n_cold_splits == 1 && total_splits == 1`, acts directly as the prefill
// `(init_m, init_l, init_o)` generator!
// Processes:
//   - Split 0 ALSO folds in `0 .. n_sink` BF16 sinks (exact unrotated dot + V sum),
//     then combines with split 0's cold tokens via exact log-sum-exp after inverse RHT!
//   - Splits `0 .. n_cold_splits` partition `0 .. cold_len` evenly.
// Launch: grid(n_cold_splits, (nh_q + 3) / 4, (rows + 3) / 4), block(32, 4, 1)
template <int D, bool USE_Q4>
__device__ __forceinline__ void attend_cold_splitk_impl(
    const __nv_bfloat16* __restrict__ q,       // [rows, q_row_stride] (Q head h at h * D)
    int32_t q_row_stride,
    const __nv_bfloat16* __restrict__ sink_k,  // [n_sink, nh_kv, D] BF16
    const __nv_bfloat16* __restrict__ sink_v,  // [n_sink, nh_kv, D] BF16
    const void* __restrict__ cold_k_q,
    const void* __restrict__ cold_k_s,
    const void* __restrict__ cold_v_q,
    const void* __restrict__ cold_v_s,
    float* __restrict__ part_m,                // [rows, nh_q, total_splits]
    float* __restrict__ part_l,                // [rows, nh_q, total_splits]
    float* __restrict__ part_o,                // [rows, nh_q, total_splits, D]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t n_sink,
    int32_t cold_len,
    int32_t n_cold_splits,
    int32_t total_splits,
    float scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int sp = blockIdx.x;
    const int h = blockIdx.y * 4 + threadIdx.y;
    const int r0 = blockIdx.z * 4;
    const int lane = threadIdx.x;
    if (sp >= n_cold_splits || h >= nh_q || r0 >= rows) return;
    if (ctrl_ptr != nullptr) {
        cold_len = ctrl_ptr[1];
        n_sink = ctrl_ptr[3];
    }

    constexpr int E = D / 32;
    const int nr = min(4, rows - r0);
    const int kh = h / (nh_q / nh_kv);

    float q_reg[4][E];
    float m_c[4], l_c[4], acc_c[4][E];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        m_c[j] = -1e30f;
        l_c[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            q_reg[j][i] = 0.0f;
            acc_c[j][i] = 0.0f;
        }
        if (j < nr) {
            const __nv_bfloat16* qh = q + (size_t)(r0 + j) * (size_t)q_row_stride + (size_t)h * (size_t)D;
            load_bf16_vec<E>(qh, q_reg[j], lane);
#pragma unroll
            for (int i = 0; i < E; ++i) q_reg[j][i] *= scale;
        }
    }

    // 1. Partition `0 .. cold_len` across `n_cold_splits`.
    const int chunk = (cold_len + n_cold_splits - 1) / n_cold_splits;
    const int c0 = sp * chunk;
    const int c1 = min(cold_len, c0 + chunk);

    if (c0 < c1) {
        if constexpr (USE_Q4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < nr) rht_fwd<E>(q_reg[j], lane);
            }
        }

        for (int ci = c0; ci < c1; ++ci) {
            const size_t c_idx = (size_t)ci * (size_t)nh_kv + (size_t)kh;
            float kf[E];
            if constexpr (USE_Q4) {
                dequant_q4_gs32<D>(
                    static_cast<const uint8_t*>(cold_k_q) + c_idx * (size_t)(D / 2),
                    static_cast<const half2*>(cold_k_s) + c_idx * (size_t)E,
                    kf,
                    lane
                );
            } else {
                const float ksc = __ldg(static_cast<const float*>(cold_k_s) + c_idx);
                dequant_int8_vec<D>(
                    static_cast<const int8_t*>(cold_k_q) + c_idx * (size_t)D,
                    ksc,
                    kf,
                    lane
                );
            }

            float alpha_j[4], p_j[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < nr) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < E; ++i) dot = fmaf(q_reg[j][i], kf[i], dot);
                    const float score = warp_sum(dot);
                    const float m_new = fmaxf(m_c[j], score);
                    alpha_j[j] = (l_c[j] > 0.0f) ? __expf(m_c[j] - m_new) : 0.0f;
                    p_j[j] = __expf(score - m_new);
                    l_c[j] = l_c[j] * alpha_j[j] + p_j[j];
                    m_c[j] = m_new;
                } else {
                    alpha_j[j] = 1.0f;
                    p_j[j] = 0.0f;
                }
            }

            float vf[E];
            if constexpr (USE_Q4) {
                dequant_q4_gs32<D>(
                    static_cast<const uint8_t*>(cold_v_q) + c_idx * (size_t)(D / 2),
                    static_cast<const half2*>(cold_v_s) + c_idx * (size_t)E,
                    vf,
                    lane
                );
            } else {
                const float vsc = __ldg(static_cast<const float*>(cold_v_s) + c_idx);
                dequant_int8_vec<D>(
                    static_cast<const int8_t*>(cold_v_q) + c_idx * (size_t)D,
                    vsc,
                    vf,
                    lane
                );
            }

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j >= nr) break;
                const float aj = alpha_j[j];
                const float pj = p_j[j];
#pragma unroll
                for (int i = 0; i < E; ++i) acc_c[j][i] = fmaf(pj, vf[i], acc_c[j][i] * aj);
            }
        }

        // One inverse RHT per row brings `acc_c` back to the unrotated domain!
        if constexpr (USE_Q4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < nr && l_c[j] > 0.0f) rht_inv<E>(acc_c[j], lane);
            }
        }
    }

    // 2. Split 0 folds BF16 sinks `0 .. n_sink` directly into `(m_c, l_c, acc_c)` in the unrotated domain!
    if (sp == 0 && n_sink > 0) {
        if constexpr (USE_Q4) {
            if (c0 < c1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < nr) {
                        const __nv_bfloat16* qh =
                            q + (size_t)(r0 + j) * (size_t)q_row_stride + (size_t)h * (size_t)D;
                        load_bf16_vec<E>(qh, q_reg[j], lane);
#pragma unroll
                        for (int i = 0; i < E; ++i) q_reg[j][i] *= scale;
                    }
                }
            }
        }
        for (int t = 0; t < n_sink; ++t) {
            const size_t off = ((size_t)t * (size_t)nh_kv + (size_t)kh) * (size_t)D;
            float kf[E], vf[E];
            load_bf16_vec<E>(sink_k + off, kf, lane);
            load_bf16_vec<E>(sink_v + off, vf, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j >= nr) break;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < E; ++i) dot = fmaf(q_reg[j][i], kf[i], dot);
                const float score = warp_sum(dot);
                const float m_new = fmaxf(m_c[j], score);
                const float alpha = (l_c[j] > 0.0f) ? __expf(m_c[j] - m_new) : 0.0f;
                const float p = __expf(score - m_new);
                l_c[j] = l_c[j] * alpha + p;
                m_c[j] = m_new;
#pragma unroll
                for (int i = 0; i < E; ++i) acc_c[j][i] = fmaf(p, vf[i], acc_c[j][i] * alpha);
            }
        }
    }

    // 3. Store `(m_c, l_c, acc_c)` into `part_{m,l,o}`.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= nr) break;
        const size_t slot = ((size_t)(r0 + j) * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)sp;
        if (lane == 0) {
            part_m[slot] = m_c[j];
            part_l[slot] = l_c[j];
        }
        float* po = part_o + slot * (size_t)D + (size_t)lane * (size_t)E;
#pragma unroll
        for (int i = 0; i < E; ++i) po[i] = acc_c[j][i];
    }
}

template <int E>
__device__ __forceinline__ void store_bf16_vec(__nv_bfloat16* __restrict__ dst, const float x[E], int lane) {
    __nv_bfloat16* p = dst + lane * E;
    if constexpr (E == 2) {
        *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(x[0], x[1]);
    } else if constexpr (E == 4) {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(x[0], x[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(x[2], x[3]);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(p) = u;
    } else {
        uint4 u;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(x[0], x[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(x[2], x[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(x[4], x[5]);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(x[6], x[7]);
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        u.z = *reinterpret_cast<const uint32_t*>(&b2);
        u.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(p) = u;
    }
}

template <int E>
__device__ __forceinline__ void copy_bf16_vec(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int lane
) {
    __nv_bfloat16* dp = dst + lane * E;
    const __nv_bfloat16* sp = src + lane * E;
    if constexpr (E == 2) {
        *reinterpret_cast<uint32_t*>(dp) = __ldg(reinterpret_cast<const uint32_t*>(sp));
    } else if constexpr (E == 4) {
        *reinterpret_cast<uint2*>(dp) = __ldg(reinterpret_cast<const uint2*>(sp));
    } else {
        *reinterpret_cast<uint4*>(dp) = __ldg(reinterpret_cast<const uint4*>(sp));
    }
}

template <int E>
__device__ __forceinline__ void zero_bf16_vec(__nv_bfloat16* __restrict__ dst, int lane) {
    __nv_bfloat16* dp = dst + lane * E;
    if constexpr (E == 2) {
        *reinterpret_cast<uint32_t*>(dp) = 0u;
    } else if constexpr (E == 4) {
        *reinterpret_cast<uint2*>(dp) = make_uint2(0u, 0u);
    } else {
        *reinterpret_cast<uint4*>(dp) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// One 16-key Ampere sm_86 BF16 Tensor Core FlashAttention-2 step (`mma.sync.m16n8k16`),
// shared by both the compressed cold archive loop and the exact BF16 sink loop.
template <int D>
__device__ __forceinline__ void tc_step_16(
    const uint32_t q_frag[D / 64][4],
    const __nv_bfloat16* sh_k,          // [16, D]
    const __nv_bfloat16* sh_v,          // [16, D + 8]
    float sh_s_part[4][16][16],
    __nv_bfloat16 sh_p[16][16],
    float sh_alpha[16],
    float o_acc[D / 32][4],
    float m_max[2],
    float l_sum[2],
    int q_rows,
    int valid_keys,
    float scale,
    int warp,
    int lane
) {
    constexpr int D_W = D / 4;
    constexpr int K_STEPS = D_W / 16;
    constexpr int N_TILES = D_W / 8;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = warp * D_W;
    const int h_sub = lane >> 4;
    const int kk_lane = lane & 15;
    const int qr0 = warp * 4 + h_sub * 2;
    const uint32_t half_mask = (h_sub == 0) ? 0x0000ffffu : 0xffff0000u;

    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        const int k0 = c0 + ks * 16 + 2 * t;
        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(sh_k + g * D + k0);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(sh_k + g * D + k0 + 8);
        const uint32_t b10 = *reinterpret_cast<const uint32_t*>(sh_k + (g + 8) * D + k0);
        const uint32_t b11 = *reinterpret_cast<const uint32_t*>(sh_k + (g + 8) * D + k0 + 8);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(s0[0]), "+f"(s0[1]), "+f"(s0[2]), "+f"(s0[3])
            : "r"(q_frag[ks][0]), "r"(q_frag[ks][1]), "r"(q_frag[ks][2]), "r"(q_frag[ks][3]), "r"(b00), "r"(b01)
        );
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(s1[0]), "+f"(s1[1]), "+f"(s1[2]), "+f"(s1[3])
            : "r"(q_frag[ks][0]), "r"(q_frag[ks][1]), "r"(q_frag[ks][2]), "r"(q_frag[ks][3]), "r"(b10), "r"(b11)
        );
    }
    sh_s_part[warp][g][2 * t]             = s0[0];
    sh_s_part[warp][g][2 * t + 1]         = s0[1];
    sh_s_part[warp][g + 8][2 * t]         = s0[2];
    sh_s_part[warp][g + 8][2 * t + 1]     = s0[3];
    sh_s_part[warp][g][8 + 2 * t]         = s1[0];
    sh_s_part[warp][g][8 + 2 * t + 1]     = s1[1];
    sh_s_part[warp][g + 8][8 + 2 * t]     = s1[2];
    sh_s_part[warp][g + 8][8 + 2 * t + 1] = s1[3];
    __syncthreads();

#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int qr = qr0 + ri;
        const bool valid = (qr < q_rows) && (kk_lane < valid_keys);
        float sc = sh_s_part[0][qr][kk_lane] + sh_s_part[1][qr][kk_lane]
                 + sh_s_part[2][qr][kk_lane] + sh_s_part[3][qr][kk_lane];
        sc = valid ? (sc * scale) : -1e30f;

        float m_blk = sc;
        m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 8));
        m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 4));
        m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 2));
        m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 1));

        const bool has_any = (m_blk > -1e29f);
        const float m_new = has_any ? fmaxf(m_max[ri], m_blk) : m_max[ri];
        const float alpha = has_any ? ((m_max[ri] > -1e29f) ? __expf(m_max[ri] - m_new) : 0.0f) : 1.0f;
        const float p = (has_any && valid) ? __expf(sc - m_new) : 0.0f;
        float l_blk = p;
        l_blk += __shfl_xor_sync(half_mask, l_blk, 8);
        l_blk += __shfl_xor_sync(half_mask, l_blk, 4);
        l_blk += __shfl_xor_sync(half_mask, l_blk, 2);
        l_blk += __shfl_xor_sync(half_mask, l_blk, 1);
        if (has_any) {
            l_sum[ri] = fmaf(l_sum[ri], alpha, l_blk);
            m_max[ri] = m_new;
        }
        sh_p[qr][kk_lane] = __float2bfloat16_rn(p);
        if (kk_lane == 0) sh_alpha[qr] = alpha;
    }
    __syncthreads();

    const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sh_p[g][2 * t]);
    const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sh_p[g + 8][2 * t]);
    const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&sh_p[g][8 + 2 * t]);
    const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&sh_p[g + 8][8 + 2 * t]);
    const float al0 = sh_alpha[g];
    const float al1 = sh_alpha[g + 8];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        o_acc[nt][0] *= al0;
        o_acc[nt][1] *= al0;
        o_acc[nt][2] *= al1;
        o_acc[nt][3] *= al1;
        const int vc = c0 + nt * 8 + g;
        const uint16_t v0a = *reinterpret_cast<const uint16_t*>(sh_v + (2 * t) * (D + 8) + vc);
        const uint16_t v0b = *reinterpret_cast<const uint16_t*>(sh_v + (2 * t + 1) * (D + 8) + vc);
        const uint16_t v1a = *reinterpret_cast<const uint16_t*>(sh_v + (8 + 2 * t) * (D + 8) + vc);
        const uint16_t v1b = *reinterpret_cast<const uint16_t*>(sh_v + (8 + 2 * t + 1) * (D + 8) + vc);
        const uint32_t vb0 = (uint32_t)v0a | ((uint32_t)v0b << 16);
        const uint32_t vb1 = (uint32_t)v1a | ((uint32_t)v1b << 16);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
            : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(vb0), "r"(vb1)
        );
    }
    __syncthreads();
}

// ============================================================================
// Ampere sm_86 Tensor Core Cold + Sink Prefill Attention (`rows >= 16`, `total_splits == 1`)
// ============================================================================
// Cooperatively dequantizes 16 cold tokens into BF16 SMEM once and reuses across
// all 16 query rows via `mma.sync.m16n8k16` (4 warps split `D` into `D/4` each).
// Launch: grid((rows + 15) / 16, nh_q, 1), block(128, 1, 1)
template <int D, bool USE_Q4>
__device__ __forceinline__ void attend_cold_tc_impl(
    const __nv_bfloat16* __restrict__ q,
    int32_t q_row_stride,
    const __nv_bfloat16* __restrict__ sink_k,
    const __nv_bfloat16* __restrict__ sink_v,
    const void* __restrict__ cold_k_q,
    const void* __restrict__ cold_k_s,
    const void* __restrict__ cold_v_q,
    const void* __restrict__ cold_v_s,
    float* __restrict__ out_m, // [rows, nh_q, total_splits]
    float* __restrict__ out_l, // [rows, nh_q, total_splits]
    float* __restrict__ out_o, // [rows, nh_q, total_splits, D]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t n_sink,
    int32_t cold_len,
    int32_t n_splits,
    int32_t total_splits,
    float scale
) {
    const int r0 = blockIdx.x * 16;
    const int h = blockIdx.y;
    const int sp = blockIdx.z;
    if (r0 >= rows || h >= nh_q || sp >= n_splits) return;

    constexpr int E = D / 32;
    constexpr int D_W = D / 4;
    constexpr int K_STEPS = D_W / 16;
    constexpr int N_TILES = D_W / 8;

    const int q_rows = min(16, rows - r0);
    const int kh = h / (nh_q / nh_kv);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = warp * D_W;
    const int h_sub = lane >> 4;
    const int kk_lane = lane & 15;
    const int qr0 = warp * 4 + h_sub * 2;

    union SmemKVOrO {
        struct {
            uint16_t k[16][D];
            uint16_t v[16][D + 8];
        } kv;
        float o[16][D];
    };
    __shared__ SmemKVOrO smem;
    __shared__ float sh_s_part[4][16][16];
    __shared__ __nv_bfloat16 sh_p[16][16];
    __shared__ float sh_alpha[16];

    __nv_bfloat16* sh_k = reinterpret_cast<__nv_bfloat16*>(&smem.kv.k[0][0]);
    __nv_bfloat16* sh_v = reinterpret_cast<__nv_bfloat16*>(&smem.kv.v[0][0]);

    uint32_t q_frag[K_STEPS][4];
    float o_acc[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) o_acc[nt][c] = 0.0f;
    }
    float m_max[2] = {-1e30f, -1e30f};
    float l_sum[2] = {0.0f, 0.0f};

    auto load_q = [&](bool rotate) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rl = warp * 4 + i;
            if (rl < q_rows) {
                const __nv_bfloat16* qsrc = q + (size_t)(r0 + rl) * (size_t)q_row_stride + (size_t)h * (size_t)D;
                if (rotate) {
                    float q_tmp[E];
                    load_bf16_vec<E>(qsrc, q_tmp, lane);
                    rht_fwd<E>(q_tmp, lane);
                    store_bf16_vec<E>(sh_k + rl * D, q_tmp, lane);
                } else {
                    copy_bf16_vec<E>(sh_k + rl * D, qsrc, lane);
                }
            } else {
                zero_bf16_vec<E>(sh_k + rl * D, lane);
            }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int k0 = c0 + ks * 16 + 2 * t;
            q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(sh_k + g * D + k0);
            q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(sh_k + (g + 8) * D + k0);
            q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(sh_k + g * D + k0 + 8);
            q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(sh_k + (g + 8) * D + k0 + 8);
        }
        __syncthreads();
    };

    // 1. Cold compressed archive loop (in rotated space if USE_Q4), sharded across `blockIdx.z`.
    const int n_tiles = (cold_len + 15) >> 4;
    const int tiles_per_sp = (n_tiles + n_splits - 1) / n_splits;
    const int cb_beg = min(cold_len, sp * tiles_per_sp * 16);
    const int cb_end = min(cold_len, (sp + 1) * tiles_per_sp * 16);
    if (cb_beg < cb_end) {
        load_q(USE_Q4);
        for (int cb = cb_beg; cb < cb_end; cb += 16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kk = warp * 4 + i;
                const int ci = cb + kk;
                if (ci < cb_end) {
                    const size_t c_idx = (size_t)ci * (size_t)nh_kv + (size_t)kh;
                    float kf[E], vf[E];
                    if constexpr (USE_Q4) {
                        dequant_q4_gs32<D>(
                            static_cast<const uint8_t*>(cold_k_q) + c_idx * (size_t)(D / 2),
                            static_cast<const half2*>(cold_k_s) + c_idx * (size_t)E,
                            kf,
                            lane
                        );
                        dequant_q4_gs32<D>(
                            static_cast<const uint8_t*>(cold_v_q) + c_idx * (size_t)(D / 2),
                            static_cast<const half2*>(cold_v_s) + c_idx * (size_t)E,
                            vf,
                            lane
                        );
                    } else {
                        const float ksc = __ldg(static_cast<const float*>(cold_k_s) + c_idx);
                        const float vsc = __ldg(static_cast<const float*>(cold_v_s) + c_idx);
                        dequant_int8_vec<D>(static_cast<const int8_t*>(cold_k_q) + c_idx * (size_t)D, ksc, kf, lane);
                        dequant_int8_vec<D>(static_cast<const int8_t*>(cold_v_q) + c_idx * (size_t)D, vsc, vf, lane);
                    }
                    store_bf16_vec<E>(sh_k + kk * D, kf, lane);
                    store_bf16_vec<E>(sh_v + kk * (D + 8), vf, lane);
                } else {
                    zero_bf16_vec<E>(sh_k + kk * D, lane);
                    zero_bf16_vec<E>(sh_v + kk * (D + 8), lane);
                }
            }
            __syncthreads();
            tc_step_16<D>(
                q_frag, sh_k, sh_v, sh_s_part, sh_p, sh_alpha,
                o_acc, m_max, l_sum, q_rows, min(16, cb_end - cb), scale, warp, lane
            );
        }

        if constexpr (USE_Q4) {
            // Unrotate FP32 accumulator ONCE in-place via unioned `smem.o`.
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int oc = c0 + nt * 8 + 2 * t;
                smem.o[g][oc]         = o_acc[nt][0];
                smem.o[g][oc + 1]     = o_acc[nt][1];
                smem.o[g + 8][oc]     = o_acc[nt][2];
                smem.o[g + 8][oc + 1] = o_acc[nt][3];
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rl = warp * 4 + i;
                if (rl < q_rows) {
                    float o_reg[E];
                    float* op = &smem.o[rl][lane * E];
#pragma unroll
                    for (int j = 0; j < E; ++j) o_reg[j] = op[j];
                    rht_inv<E>(o_reg, lane);
#pragma unroll
                    for (int j = 0; j < E; ++j) op[j] = o_reg[j];
                }
            }
            __syncthreads();
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int oc = c0 + nt * 8 + 2 * t;
                o_acc[nt][0] = smem.o[g][oc];
                o_acc[nt][1] = smem.o[g][oc + 1];
                o_acc[nt][2] = smem.o[g + 8][oc];
                o_acc[nt][3] = smem.o[g + 8][oc + 1];
            }
            __syncthreads();
        }
    }

    // 2. Fold exact unrotated BF16 sinks `0 .. n_sink` into `(m_max, l_sum, o_acc)` on split 0 only.
    if (sp == 0 && n_sink > 0) {
        if constexpr (USE_Q4) {
            load_q(false);
        } else if (cb_beg >= cb_end) {
            load_q(false);
        }
        for (int sb = 0; sb < n_sink; sb += 16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kk = warp * 4 + i;
                const int s = sb + kk;
                if (s < n_sink) {
                    const size_t soff = ((size_t)s * (size_t)nh_kv + (size_t)kh) * (size_t)D;
                    copy_bf16_vec<E>(sh_k + kk * D, sink_k + soff, lane);
                    copy_bf16_vec<E>(sh_v + kk * (D + 8), sink_v + soff, lane);
                } else {
                    zero_bf16_vec<E>(sh_k + kk * D, lane);
                    zero_bf16_vec<E>(sh_v + kk * (D + 8), lane);
                }
            }
            __syncthreads();
            tc_step_16<D>(
                q_frag, sh_k, sh_v, sh_s_part, sh_p, sh_alpha,
                o_acc, m_max, l_sum, q_rows, min(16, n_sink - sb), scale, warp, lane
            );
        }
    }

    // 3. Store `(out_m, out_l, out_o)` at `((row * nh_q + h) * total_splits + sp)`.
    if (kk_lane == 0) {
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int qr = qr0 + ri;
            if (qr < q_rows) {
                const size_t rh = ((size_t)(r0 + qr) * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)sp;
                out_m[rh] = m_max[ri];
                out_l[rh] = l_sum[ri];
            }
        }
    }
    if (g < q_rows) {
        const size_t rh = ((size_t)(r0 + g) * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)sp;
        float* po = out_o + rh * (size_t)D + c0;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int oc = nt * 8 + 2 * t;
            po[oc]     = o_acc[nt][0];
            po[oc + 1] = o_acc[nt][1];
        }
    }
    if (g + 8 < q_rows) {
        const size_t rh = ((size_t)(r0 + g + 8) * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)sp;
        float* po = out_o + rh * (size_t)D + c0;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int oc = nt * 8 + 2 * t;
            po[oc]     = o_acc[nt][2];
            po[oc + 1] = o_acc[nt][3];
        }
    }
}

} // namespace m3tis_tkv

extern "C" {

// 1. Copy BF16 sink tokens (`pos < n_sink`) from hot circular buffer into pinned `sink_k`/`sink_v`.
// Launch: grid(count, nh_kv, 1), block(min(256, D), 1, 1)
__global__ void __launch_bounds__(256) m3tis_tiered_kv_copy_sinks(
    const __nv_bfloat16* __restrict__ hot_k,
    const __nv_bfloat16* __restrict__ hot_v,
    __nv_bfloat16* __restrict__ sink_k,
    __nv_bfloat16* __restrict__ sink_v,
    int32_t pos0,
    int32_t count,
    int32_t nh_kv,
    int32_t head_dim,
    int32_t hot_cap
) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= count || kh >= nh_kv || d >= head_dim) return;
    const int pos = pos0 + t;
    const int h_slot = pos % hot_cap;
    const size_t src = ((size_t)h_slot * (size_t)nh_kv + (size_t)kh) * (size_t)head_dim + (size_t)d;
    const size_t dst = ((size_t)pos * (size_t)nh_kv + (size_t)kh) * (size_t)head_dim + (size_t)d;
    sink_k[dst] = hot_k[src];
    sink_v[dst] = hot_v[src];
}

// 2. Evict hot BF16 ring slots -> cold archive (WhtQ4 or Int8) for D in {64, 128, 256}.
// Launch: grid(n_evict, nh_kv, 1), block(32, 1, 1)
#define DEFINE_EVICT(NAME, D, USE_Q4) \
__global__ void __launch_bounds__(32) NAME( \
    const __nv_bfloat16* __restrict__ hot_k, \
    const __nv_bfloat16* __restrict__ hot_v, \
    void* __restrict__ cold_k_q, \
    void* __restrict__ cold_k_s, \
    void* __restrict__ cold_v_q, \
    void* __restrict__ cold_v_s, \
    int32_t evict_pos0, \
    int32_t n_evict, \
    int32_t n_sink, \
    int32_t nh_kv, \
    int32_t hot_cap \
) { \
    m3tis_tkv::evict_impl<D, USE_Q4>( \
        hot_k, hot_v, cold_k_q, cold_k_s, cold_v_q, cold_v_s, \
        evict_pos0, n_evict, n_sink, nh_kv, hot_cap); \
}

DEFINE_EVICT(m3tis_tiered_kv_evict_q4_64,    64,  true)
DEFINE_EVICT(m3tis_tiered_kv_evict_q4_128,   128, true)
DEFINE_EVICT(m3tis_tiered_kv_evict_q4_256,   256, true)
DEFINE_EVICT(m3tis_tiered_kv_evict_int8_64,  64,  false)
DEFINE_EVICT(m3tis_tiered_kv_evict_int8_128, 128, false)
DEFINE_EVICT(m3tis_tiered_kv_evict_int8_256, 256, false)

// 3. 4-Row-Tiled Split-K Cold + Sink Attention for D in {64, 128, 256} (both Decode & Prefill!).
// Launch: grid(n_cold_splits, (nh_q + 3) / 4, (rows + 3) / 4), block(32, 4, 1)
#define DEFINE_ATTEND(NAME, D, USE_Q4) \
__global__ void __launch_bounds__(128, 2) NAME( \
    const __nv_bfloat16* __restrict__ q, \
    int32_t q_row_stride, \
    const __nv_bfloat16* __restrict__ sink_k, \
    const __nv_bfloat16* __restrict__ sink_v, \
    const void* __restrict__ cold_k_q, \
    const void* __restrict__ cold_k_s, \
    const void* __restrict__ cold_v_q, \
    const void* __restrict__ cold_v_s, \
    float* __restrict__ part_m, \
    float* __restrict__ part_l, \
    float* __restrict__ part_o, \
    int32_t rows, \
    int32_t nh_q, \
    int32_t nh_kv, \
    int32_t n_sink, \
    int32_t cold_len, \
    int32_t n_cold_splits, \
    int32_t total_splits, \
    float scale, \
    const int32_t* __restrict__ ctrl_ptr \
) { \
    m3tis_tkv::attend_cold_splitk_impl<D, USE_Q4>( \
        q, q_row_stride, sink_k, sink_v, cold_k_q, cold_k_s, cold_v_q, cold_v_s, \
        part_m, part_l, part_o, rows, nh_q, nh_kv, n_sink, cold_len, \
        n_cold_splits, total_splits, scale, ctrl_ptr); \
}

DEFINE_ATTEND(m3tis_tiered_kv_attend_q4_64,    64,  true)
DEFINE_ATTEND(m3tis_tiered_kv_attend_q4_128,   128, true)
DEFINE_ATTEND(m3tis_tiered_kv_attend_q4_256,   256, true)
DEFINE_ATTEND(m3tis_tiered_kv_attend_int8_64,  64,  false)
DEFINE_ATTEND(m3tis_tiered_kv_attend_int8_128, 128, false)
DEFINE_ATTEND(m3tis_tiered_kv_attend_int8_256, 256, false)

// 3b. Ampere sm_86 Tensor Core Cold + Sink Prefill Attention for D in {64, 128, 256} (`rows >= 16`).
// Launch: grid((rows + 15) / 16, nh_q, n_splits), block(128, 1, 1)
#define DEFINE_ATTEND_TC(NAME, D, USE_Q4) \
__global__ void __launch_bounds__(128) NAME( \
    const __nv_bfloat16* __restrict__ q, \
    int32_t q_row_stride, \
    const __nv_bfloat16* __restrict__ sink_k, \
    const __nv_bfloat16* __restrict__ sink_v, \
    const void* __restrict__ cold_k_q, \
    const void* __restrict__ cold_k_s, \
    const void* __restrict__ cold_v_q, \
    const void* __restrict__ cold_v_s, \
    float* __restrict__ out_m, \
    float* __restrict__ out_l, \
    float* __restrict__ out_o, \
    int32_t rows, \
    int32_t nh_q, \
    int32_t nh_kv, \
    int32_t n_sink, \
    int32_t cold_len, \
    int32_t n_splits, \
    int32_t total_splits, \
    float scale \
) { \
    m3tis_tkv::attend_cold_tc_impl<D, USE_Q4>( \
        q, q_row_stride, sink_k, sink_v, cold_k_q, cold_k_s, cold_v_q, cold_v_s, \
        out_m, out_l, out_o, rows, nh_q, nh_kv, n_sink, cold_len, n_splits, total_splits, scale); \
}

DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_q4_64,    64,  true)
DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_q4_128,   128, true)
DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_q4_256,   256, true)
DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_int8_64,  64,  false)
DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_int8_128, 128, false)
DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_int8_256, 256, false)

// 4. Reduce `n_splits` partial softmax states into a single `(out_m, out_l, out_o)` per `(row, head)`.
// Used when prefill tail `rows` is small (e.g. 9..32) so split-K saturates all SMs on long cold archives!
// Launch: grid(rows, nh_q, 1), block(D, 1, 1) (D <= 256)
__global__ void __launch_bounds__(256) m3tis_tiered_kv_reduce_splits(
    const float* __restrict__ part_m, // [rows, nh_q, n_splits]
    const float* __restrict__ part_l, // [rows, nh_q, n_splits]
    const float* __restrict__ part_o, // [rows, nh_q, n_splits, D]
    float* __restrict__ out_m,        // [rows, nh_q]
    float* __restrict__ out_l,        // [rows, nh_q]
    float* __restrict__ out_o,        // [rows, nh_q, D]
    int32_t rows,
    int32_t nh_q,
    int32_t n_splits,
    int32_t D
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (r >= rows || h >= nh_q || d >= D) return;

    const size_t rh = (size_t)r * (size_t)nh_q + (size_t)h;
    const size_t base = rh * (size_t)n_splits;
    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[base + s] > 0.0f) {
            m_max = fmaxf(m_max, part_m[base + s]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float w = expf(part_m[base + s] - m_max);
            l_tot = fmaf(w, ls, l_tot);
            o_tot = fmaf(w, part_o[(base + (size_t)s) * (size_t)D + (size_t)d], o_tot);
        }
    }
    if (d == 0) {
        out_m[rh] = m_max;
        out_l[rh] = l_tot;
    }
    out_o[rh * (size_t)D + (size_t)d] = o_tot;
}

} // extern "C"
