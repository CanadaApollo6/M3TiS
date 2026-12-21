// Clean-room M3TiS sm_86 CUDA kernels for Qwen3.5-MoE (Ornith-1.5 35B / 122B / 397B).
// Implements exact upstream Apache-2.0 transformers Qwen3_5Moe equations:
// - Zero-centered RMSNorm: rmsnorm(x, eps) * (1.0 + w)
// - Gated RMSNorm (NO +1.0): bf16(rmsnorm(o, eps)) * w * silu(z)
// - 4-tap causal depthwise Conv1D + SiLU with rolling [3, C] state & speculative commit
// - Register-resident GatedDeltaNet recurrence (FP32 state [nh_v, 128, 128], zero-copy speculative verify)
// - Full-attention Q/Gate split + Q/K zero-centered norm + partial RoPE (rotary_dim=64, theta=1e7) + BF16 KV cache
// - Online-softmax causal GQA attention (single-pass & Split-KV FlashDecoding) + sigmoid output gate
// - FP32 Softmax Top-K router + renormalize (E=256/512, K=8/10) + fused MoE shared-gate residual add

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>
#include "qwen4_rotary.cuh"
#include "qwen4_routes.cuh"

namespace m3tis_q35 {

constexpr float INV_SQRT_128 = 0.08838834764831845f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ void atomic_max_f32(float* addr, float val) {
    int* iaddr = reinterpret_cast<int*>(addr);
    int old = *iaddr;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(iaddr, assumed, __float_as_int(val));
    } while (assumed != old);
}

template<bool Merge>
__device__ __forceinline__ unsigned long long sort_warp_descending(unsigned long long x) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int size = Merge ? 32 : 2; size <= 32; size <<= 1) {
        #pragma unroll
        for (int stride = size >> 1; stride; stride >>= 1) {
            const auto other = __shfl_xor_sync(0xffffffff, x, stride);
            const bool upper = ((lane & size) != 0) ^ ((lane & stride) != 0);
            x = upper ? min(x, other) : max(x, other);
        }
    }
    return x;
}

// Order-preserving bit key for non-negative finite probabilities; masked/negative sentinels map
// to 0u so live experts (including +0.0f -> 0x80000000u) strictly outrank pruned entries.
__device__ __forceinline__ unsigned int prob_sort_bits(float p) {
    return (p >= 0.0f && isfinite(p)) ? (__float_as_uint(p) | 0x80000000u) : 0u;
}

// For 512-way routing, eight warps sort independent 64-expert lists. Three
// merges produce the ten winners. Probability and expert ID form a total order.
// Each thread of the 256-thread block passes the probabilities of experts tid and
// tid + 256. Warp 0 returns the 32 largest keys, descending, one per lane.
__device__ __forceinline__ unsigned long long sort_keys_512(float p0, float p1) {
    using Key = unsigned long long;
    __shared__ Key ranked[2][8][16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    Key a = (Key(prob_sort_bits(p0)) << 9) | (511 - tid);
    Key b = (Key(prob_sort_bits(p1)) << 9) | (255 - tid);
    a = sort_warp_descending<false>(a);
    b = sort_warp_descending<false>(b);
    a = sort_warp_descending<true>(max(a, __shfl_xor_sync(0xffffffff, b, 31)));
    if (lane < 16) ranked[0][warp][lane] = a;
    __syncthreads();
    #pragma unroll
    for (int step = 0; step < 3; ++step) {
        if (warp < (4 >> step)) {
            a = lane < 16 ? ranked[step & 1][warp * 2][lane] : ranked[step & 1][warp * 2 + 1][31 - lane];
            a = sort_warp_descending<true>(a);
            if (step < 2 && lane < 16) ranked[(step + 1) & 1][warp][lane] = a;
        }
        if (step < 2) __syncthreads();
    }
    return a;
}

// Warp 0 with the keys from sort_keys_512: lanes 0..9 store the winners and their weights,
// renormalized by the sum of the ten probabilities in rank order. Returns this lane's expert.
__device__ __forceinline__ int store_top10(unsigned long long key, const float* probs, int* picks, float* weights) {
    const int lane = threadIdx.x & 31;
    const int e = 511 - int(key & 511);
    const float p = fmaxf(probs[e], 0.f);
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 10; ++i) sum += __shfl_sync(0xffffffffu, p, i);
    const float inv = sum > 0.f ? 1.f / sum : 1.f;
    if (lane < 10) {
        picks[lane] = e;
        weights[lane] = p * inv;
    }
    return e;
}

__device__ __forceinline__ void select_top10(const float* probs, int* picks, float* weights) {
    const int tid = threadIdx.x;
    const auto key = sort_keys_512(probs[tid], probs[tid + 256]);
    if (tid < 32) store_top10(key, probs, picks, weights);
}

// For 256-way routing (Qwen4-35B-A3B), eight warps sort independent 32-expert lists and merge
// into warp 0's top 32 keys descending. Probability and inverted expert ID form a total order.
__device__ __forceinline__ unsigned long long sort_keys_256(float p0) {
    using Key = unsigned long long;
    __shared__ Key ranked[2][8][16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    Key a = (Key(prob_sort_bits(p0)) << 8) | (255 - tid);
    a = sort_warp_descending<false>(a);
    if (lane < 16) ranked[0][warp][lane] = a;
    __syncthreads();
    #pragma unroll
    for (int step = 0; step < 3; ++step) {
        if (warp < (4 >> step)) {
            a = lane < 16 ? ranked[step & 1][warp * 2][lane] : ranked[step & 1][warp * 2 + 1][31 - lane];
            a = sort_warp_descending<true>(a);
            if (step < 2 && lane < 16) ranked[(step + 1) & 1][warp][lane] = a;
        }
        if (step < 2) __syncthreads();
    }
    return a;
}

__device__ __forceinline__ int store_top8(unsigned long long key, const float* probs, int* picks, float* weights) {
    const int lane = threadIdx.x & 31;
    const int e = 255 - int(key & 255);
    const float p = fmaxf(probs[e], 0.f);
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += __shfl_sync(0xffffffffu, p, i);
    const float inv = sum > 0.f ? 1.f / sum : 1.f;
    if (lane < 8) {
        picks[lane] = e;
        weights[lane] = p * inv;
    }
    return e;
}

__device__ __forceinline__ void select_top8(const float* probs, int* picks, float* weights) {
    const int tid = threadIdx.x;
    const auto key = sort_keys_256(probs[tid]);
    if (tid < 32) store_top8(key, probs, picks, weights);
}

// Warp 0, after it stored the picks: same miss mask as q4_publish_routes.
__device__ __forceinline__ void record_misses(const int* picks, int top_k, int E, const int* map, unsigned* missing) {
    __syncwarp();
    const int lane = threadIdx.x & 31;
    const unsigned e = lane < top_k ? unsigned(picks[lane]) : 0;
    const int slot = lane < top_k && e < unsigned(E) ? map[e] : -1;
    const unsigned miss = __ballot_sync(0xffffffffu, lane < top_k && slot < 0);
    if (lane == 0) *missing = miss;
}

// Body of m3tis_qwen35_softmax_topk for row r (block of 256 threads). `Coherent` reads the
// logits through L2 because other blocks of the same launch wrote them.
template<bool Coherent>
__device__ __forceinline__ float load_logit(const float* p) { return Coherent ? __ldcg(p) : *p; }

template<bool Coherent>
__device__ __forceinline__ void softmax_topk_row(const float* __restrict__ lr, int r, int32_t E, int32_t top_k,
        int32_t norm_k, int32_t* __restrict__ out_picks, float* __restrict__ out_wts,
        const int32_t* __restrict__ miss_map, uint32_t* __restrict__ missing) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float probs[1024];
    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ float smem_max;
    __shared__ float smem_inv;

    float local_max = -1e30f;
    for (int e = tid; e < E; e += 256) {
        local_max = fmaxf(local_max, load_logit<Coherent>(lr + e));
    }
    local_max = warp_max(local_max);
    if (lane == 0) smem_v[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? smem_v[lane] : -1e30f;
        m = warp_max(m);
        if (lane == 0) smem_max = m;
    }
    __syncthreads();
    const float max_v = smem_max;

    float local_sum = 0.0f;
    for (int e = tid; e < E; e += 256) {
        const float lg = load_logit<Coherent>(lr + e);
        if (isinf(lg) && lg < 0.0f) {
            probs[e] = -2.0f;
        } else {
            const float p = expf(lg - max_v);
            probs[e] = p;
            local_sum += p;
        }
    }
    local_sum = warp_sum(local_sum);
    if (lane == 0) smem_v[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? smem_v[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) smem_inv = 1.0f / fmaxf(s, 1e-30f);
    }
    __syncthreads();
    const float inv_sum = smem_inv;
    for (int e = tid; e < E; e += 256) {
        if (probs[e] >= 0.0f) probs[e] *= inv_sum;
    }
    const int32_t eff_norm_k = (norm_k > 0) ? min(norm_k, E) : top_k;
    if (E == 512 && top_k == 10 && eff_norm_k == 10) {
        // Each thread just normalized its two entries. Masked sentinels (-2.0) map to key 0u
        // inside sort_keys_512 so pruned rows stay on the fast warp-bitonic selector.
        if (__syncthreads_and(isfinite(probs[tid]) && isfinite(probs[tid + 256]))) {
            select_top10(probs, out_picks + r * 10, out_wts + r * 10);
            if (miss_map && warp == 0) record_misses(out_picks + r * 10, top_k, E, miss_map, missing);
            return;
        }
    } else if (E == 256 && top_k == 8 && eff_norm_k == 8) {
        if (__syncthreads_and(isfinite(probs[tid]))) {
            select_top8(probs, out_picks + r * 8, out_wts + r * 8);
            if (miss_map && warp == 0) record_misses(out_picks + r * 8, top_k, E, miss_map, missing);
            return;
        }
    } else {
        __syncthreads();
    }

    __shared__ int32_t chosen_idx[32];
    __shared__ float chosen_val[32];
    const int32_t n_pick = max(top_k, eff_norm_k);
    float w_sum = 0.0f;
    for (int k = 0; k < n_pick; ++k) {
        float best_v = -1.0f;
        int32_t best_i = -1;
        for (int e = tid; e < E; e += 256) {
            const float v = probs[e];
            if (v > best_v || (v == best_v && (best_i < 0 || e < best_i))) {
                best_v = v;
                best_i = e;
            }
        }
        // Warp argmax reduction
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            smem_v[warp] = best_v;
            smem_i[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -1.0f;
            int32_t gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (smem_i[w] >= 0 && (smem_v[w] > gv || (smem_v[w] == gv && (gi < 0 || smem_i[w] < gi)))) {
                    gv = smem_v[w];
                    gi = smem_i[w];
                }
            }
            if (gi >= 0) {
                chosen_idx[k] = gi;
                chosen_val[k] = gv;
                probs[gi] = -2.0f;
            } else {
                int32_t fb = 0;
                for (int e = 0; e < E; ++e) {
                    if (!(probs[e] == -2.0f)) {
                        fb = e;
                        probs[e] = -2.0f;
                        break;
                    }
                }
                chosen_idx[k] = fb;
                chosen_val[k] = 0.0f;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int k = 0; k < eff_norm_k; ++k) w_sum += chosen_val[k];
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            out_picks[(size_t)r * top_k + k] = chosen_idx[k];
            out_wts[(size_t)r * top_k + k] = chosen_val[k] * inv_w;
        }
    }
    if (miss_map && warp == 0) record_misses(out_picks + (size_t)r * top_k, top_k, E, miss_map, missing);
}

} // namespace m3tis_q35

extern "C" {

// 1. Zero-centered RMSNorm: out[r, i] = bf16(rmsnorm(x[r, i], eps) * (1.0 + w[i])).
// in_f32: 0 = x is __nv_bfloat16, 1 = x is float.
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_rmsnorm(
    const void* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t dim,
    float eps,
    int32_t in_f32
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[8];

    float sq = 0.0f;
    if (in_f32) {
        const float* xr = reinterpret_cast<const float*>(x) + (size_t)r * dim;
        for (int i = tid; i < dim; i += 256) {
            float v = xr[i];
            sq = fmaf(v, v, sq);
        }
    } else {
        const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(x) + (size_t)r * dim;
        for (int i = tid; i < dim; i += 256) {
            float v = __bfloat162float(xr[i]);
            sq = fmaf(v, v, sq);
        }
    }
    sq = m3tis_q35::warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0) {
        tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    __nv_bfloat16* dst = out + (size_t)r * dim;
    if (in_f32) {
        const float* xr = reinterpret_cast<const float*>(x) + (size_t)r * dim;
        for (int i = tid; i < dim; i += 256) {
            float y = xr[i] * inv * (1.0f + __bfloat162float(w[i]));
            dst[i] = __float2bfloat16_rn(y);
        }
    } else {
        const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(x) + (size_t)r * dim;
        for (int i = tid; i < dim; i += 256) {
            float y = __bfloat162float(xr[i]) * inv * (1.0f + __bfloat162float(w[i]));
            dst[i] = __float2bfloat16_rn(y);
        }
    }
}

// 2. 4-tap causal depthwise Conv1D + SiLU with coalesced rolling state [3, C].
// w: [C, 4] BF16 where w[c*4 + 3] is current token tap and w[c*4 + 0] is t-3 tap.
// update_state: 1 = update conv_state in-place after `rows` tokens; 0 = read-only (speculative verify).
// Launch: grid((C + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_conv1d_silu(
    const __nv_bfloat16* __restrict__ qkv_raw, // [rows, in_stride] (first C cols = QKV)
    const __nv_bfloat16* __restrict__ w,       // [C, 4]
    __nv_bfloat16* __restrict__ conv_state,    // [3, C]
    __nv_bfloat16* __restrict__ out_qkv,       // [rows, C]
    int32_t rows,
    int32_t C,
    int32_t in_stride,
    int32_t update_state
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;

    const float w0 = __bfloat162float(w[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(w[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(w[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(w[(size_t)c * 4 + 3]);

    __nv_bfloat16 b0 = conv_state[(size_t)0 * C + c];
    __nv_bfloat16 b1 = conv_state[(size_t)1 * C + c];
    __nv_bfloat16 b2 = conv_state[(size_t)2 * C + c];
    float s0 = __bfloat162float(b0);
    float s1 = __bfloat162float(b1);
    float s2 = __bfloat162float(b2);

    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16 bx = qkv_raw[(size_t)r * in_stride + c];
        const float x = __bfloat162float(bx);
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
        out_qkv[(size_t)r * C + c] = __float2bfloat16_rn(m3tis_q35::silu_f32(acc));
        b0 = b1;
        b1 = b2;
        b2 = bx;
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    if (update_state) {
        conv_state[(size_t)0 * C + c] = b0;
        conv_state[(size_t)1 * C + c] = b1;
        conv_state[(size_t)2 * C + c] = b2;
    }
}

// 2b. Advance conv_state[3, C] by `commit_rows` tokens from saved pre-conv `qkv_raw[commit_rows, in_stride]`.
// Launch: grid((C + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_conv1d_commit(
    const __nv_bfloat16* __restrict__ qkv_raw,
    __nv_bfloat16* __restrict__ conv_state,
    int32_t commit_rows,
    int32_t C,
    int32_t in_stride,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (ctrl_ptr != nullptr) commit_rows = ctrl_ptr[4];
    if (c >= C || commit_rows <= 0) return;

    __nv_bfloat16 n0, n1, n2;
    if (commit_rows >= 3) {
        n0 = qkv_raw[(size_t)(commit_rows - 3) * in_stride + c];
        n1 = qkv_raw[(size_t)(commit_rows - 2) * in_stride + c];
        n2 = qkv_raw[(size_t)(commit_rows - 1) * in_stride + c];
    } else if (commit_rows == 2) {
        n0 = conv_state[(size_t)2 * C + c];
        n1 = qkv_raw[(size_t)0 * in_stride + c];
        n2 = qkv_raw[(size_t)1 * in_stride + c];
    } else {
        n0 = conv_state[(size_t)1 * C + c];
        n1 = conv_state[(size_t)2 * C + c];
        n2 = qkv_raw[(size_t)0 * in_stride + c];
    }
    conv_state[(size_t)0 * C + c] = n0;
    conv_state[(size_t)1 * C + c] = n1;
    conv_state[(size_t)2 * C + c] = n2;
}

// 2c. Tree-indexed 4-tap causal depthwise Conv1D + SiLU (read-only over `conv_state[3, C]`).
// `tree_parents[r]` gives the parent node index in `0..r` (or `-1` for root node 0).
// Launch: grid((C + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_conv1d_silu_tree(
    const __nv_bfloat16* __restrict__ qkv_raw, // [rows, in_stride]
    const __nv_bfloat16* __restrict__ w,       // [C, 4]
    const __nv_bfloat16* __restrict__ conv_state, // [3, C] (read-only)
    __nv_bfloat16* __restrict__ out_qkv,       // [rows, C]
    const int32_t* __restrict__ tree_parents,  // [rows]
    int32_t rows,
    int32_t C,
    int32_t in_stride
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C || rows <= 0) return;

    const float w0 = __bfloat162float(w[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(w[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(w[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(w[(size_t)c * 4 + 3]);

    const float cs0 = __bfloat162float(conv_state[(size_t)0 * C + c]);
    const float cs1 = __bfloat162float(conv_state[(size_t)1 * C + c]);
    const float cs2 = __bfloat162float(conv_state[(size_t)2 * C + c]);

    auto load_tap = [&](int32_t idx) -> float {
        if (idx >= 0) return __bfloat162float(qkv_raw[(size_t)idx * in_stride + c]);
        if (idx == -1) return cs2;
        if (idx == -2) return cs1;
        return cs0;
    };

    for (int r = 0; r < rows; ++r) {
        const int32_t p1 = tree_parents[r];
        const int32_t p2 = (p1 >= 0) ? tree_parents[p1] : (p1 - 1);
        const int32_t p3 = (p2 >= 0) ? tree_parents[p2] : (p2 - 1);
        const float x0 = __bfloat162float(qkv_raw[(size_t)r * in_stride + c]);
        const float x1 = load_tap(p1);
        const float x2 = load_tap(p2);
        const float x3 = load_tap(p3);
        const float acc = fmaf(w0, x3, fmaf(w1, x2, fmaf(w2, x1, w3 * x0)));
        out_qkv[(size_t)r * C + c] = __float2bfloat16_rn(m3tis_q35::silu_f32(acc));
    }
}

// 3. Register-resident GatedDeltaNet recurrence (key_head_dim = 128, val_head_dim = 128).
// Reads S_in[nh_v, 128, 128] once into registers, steps `rows` tokens purely in registers+smem,
// optionally writes out_f32[rows, nh_v, 128] (if non-null) and optionally writes S_out (if non-null).
// Setting S_out = nullptr enables zero-copy, zero-extra-VRAM speculative verification!
// Launch: grid(nh_v, 4, 1), block(32, 4, 1)  (4 CTAs per value head, 32 V-cols per CTA)
__global__ void __launch_bounds__(128) m3tis_qwen35_gdn_step(
    const __nv_bfloat16* __restrict__ qkv_conv, // [rows, 2*nh_k*128 + nh_v*128]
    const float* __restrict__ a_f32,            // [rows, ab_stride]
    const float* __restrict__ b_f32,            // [rows, ab_stride]
    const float* __restrict__ a_log,            // [nh_v] fp32
    const float* __restrict__ dt_bias,          // [nh_v] fp32
    const float* __restrict__ s_in,             // [nh_v, 128, 128] fp32
    float* __restrict__ s_out,                  // nullable [nh_v, 128, 128] fp32 (may alias s_in)
    float* __restrict__ out_f32,                // nullable [rows, nh_v, 128] fp32
    int32_t rows,
    int32_t nh_k,
    int32_t nh_v,
    int32_t ab_stride,
    const int32_t* __restrict__ ctrl_ptr
) {
    if (ctrl_ptr != nullptr) rows = ctrl_ptr[4];
    if (rows <= 0) return;
    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y; // 0..3 -> 32 columns of V
    const int tx = threadIdx.x;   // 0..31 -> local V column
    const int ty = threadIdx.y;   // 0..3  -> 32 rows of K
    const int tid = ty * 32 + tx; // 0..127
    const int v0 = v_blk * 32;
    const int v_col = v0 + tx;

    const int groups = nh_v / nh_k;
    const int hk = hv / groups;
    const int key_dim = nh_k * 128;
    const int C = 2 * key_dim + nh_v * 128;

    const size_t s_base = (size_t)hv * (128 * 128);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int k_idx = ty * 32 + j;
        s_reg[j] = s_in[s_base + (size_t)k_idx * 128 + v_col];
    }

    __shared__ float q_sh[128];
    __shared__ float k_sh[128];
    __shared__ float red[4][32];
    __shared__ float red_o[4][32];
    __shared__ float scalars[2];

    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    for (int t = 0; t < rows; ++t) {
        const size_t row_off = (size_t)t * C;
        const float qv = __bfloat162float(qkv_conv[row_off + (size_t)hk * 128 + tid]);
        const float kv = __bfloat162float(qkv_conv[row_off + (size_t)key_dim + (size_t)hk * 128 + tid]);

        const float q2 = m3tis_q35::warp_sum(qv * qv);
        const float k2 = m3tis_q35::warp_sum(kv * kv);
        if (tx == 0) {
            red[ty][0] = q2;
            red[ty][1] = k2;
        }
        if (tid == 0) {
            const float a_val = a_f32[(size_t)t * ab_stride + hv];
            const float b_val = b_f32[(size_t)t * ab_stride + hv];
            const float g = neg_exp_a * m3tis_q35::softplus_f32(a_val + dt_b);
            scalars[0] = expf(g);
            scalars[1] = m3tis_q35::sigmoid_f32(b_val);
        }
        __syncthreads();

        const float q_norm = rsqrtf(red[0][0] + red[1][0] + red[2][0] + red[3][0] + 1e-6f) * m3tis_q35::INV_SQRT_128;
        const float k_norm = rsqrtf(red[0][1] + red[1][1] + red[2][1] + red[3][1] + 1e-6f);
        q_sh[tid] = qv * q_norm;
        k_sh[tid] = kv * k_norm;
        __syncthreads();

        const float decay = scalars[0];
        const float beta = scalars[1];
        float kv_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            s_reg[j] *= decay;
            kv_part = fmaf(s_reg[j], k_sh[ty * 32 + j], kv_part);
        }
        red[ty][tx] = kv_part;
        __syncthreads();

        const float kv_mem = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
        const float v_val = __bfloat162float(qkv_conv[row_off + (size_t)(2 * key_dim) + (size_t)hv * 128 + v_col]);
        const float delta = (v_val - kv_mem) * beta;

        float o_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int k_idx = ty * 32 + j;
            s_reg[j] = fmaf(k_sh[k_idx], delta, s_reg[j]);
            o_part = fmaf(s_reg[j], q_sh[k_idx], o_part);
        }
        red_o[ty][tx] = o_part;
        __syncthreads();

        if (ty == 0 && out_f32 != nullptr) {
            out_f32[((size_t)t * nh_v + hv) * 128 + v_col] =
                red_o[0][tx] + red_o[1][tx] + red_o[2][tx] + red_o[3][tx];
        }
        __syncthreads();
    }

    if (s_out != nullptr) {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int k_idx = ty * 32 + j;
            s_out[s_base + (size_t)k_idx * 128 + v_col] = s_reg[j];
        }
    }
}

// Per-layer device-pointer descriptor for multi-layer fused conv1d + HybridSpec WY GDN commit.
// Must match `#[repr(C)] pub struct GdnCommitLayerDesc` in `m3tis-cuda/src/qwen35_ops.rs`.
struct M3tisGdnCommitLayerDesc {
    const __nv_bfloat16* qkv_raw;
    __nv_bfloat16* conv_state;
    const __nv_bfloat16* qkv_conv;
    const float* a_f32;
    const float* b_f32;
    const float* a_log;
    const float* dt_bias;
    float* s_io;
};

// 3b. Multi-layer fused conv1d state commit across `num_layers` linear layers in ONE launch.
// Launch: grid((C + 255) / 256, num_layers, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_conv1d_commit_multi(
    const M3tisGdnCommitLayerDesc* __restrict__ descs,
    int32_t num_layers,
    int32_t commit_rows,
    int32_t C,
    int32_t in_stride,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int li = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (ctrl_ptr != nullptr) commit_rows = ctrl_ptr[4];
    if (li >= num_layers || c >= C || commit_rows <= 0) return;

    const M3tisGdnCommitLayerDesc d = descs[li];
    const __nv_bfloat16* __restrict__ qkv_raw = d.qkv_raw;
    __nv_bfloat16* __restrict__ conv_state = d.conv_state;

    __nv_bfloat16 n0, n1, n2;
    if (commit_rows >= 3) {
        n0 = qkv_raw[(size_t)(commit_rows - 3) * in_stride + c];
        n1 = qkv_raw[(size_t)(commit_rows - 2) * in_stride + c];
        n2 = qkv_raw[(size_t)(commit_rows - 1) * in_stride + c];
    } else if (commit_rows == 2) {
        n0 = conv_state[(size_t)2 * C + c];
        n1 = qkv_raw[(size_t)0 * in_stride + c];
        n2 = qkv_raw[(size_t)1 * in_stride + c];
    } else {
        n0 = conv_state[(size_t)1 * C + c];
        n1 = conv_state[(size_t)2 * C + c];
        n2 = qkv_raw[(size_t)0 * in_stride + c];
    }
    conv_state[(size_t)0 * C + c] = n0;
    conv_state[(size_t)1 * C + c] = n1;
    conv_state[(size_t)2 * C + c] = n2;
}

// 3c. HybridSpec (arXiv:2611.04055 Eq. 7) block-parallel WY GatedDeltaNet verify/step kernel.
// Processes `rows` in chunks of up to 16 tokens with ONE read pass over S_0 per chunk,
// parallel lower-triangular K-K / Q-K precomputation, and a register-only triangular solve
// (zero sequential S mutations when `s_out == nullptr` and `rows <= 16`).
// Launch: grid(nh_v, 4, 1), block(32, 4, 1)
__global__ void __launch_bounds__(128) m3tis_qwen35_gdn_verify_wy(
    const __nv_bfloat16* __restrict__ qkv_conv, // [rows, 2*nh_k*128 + nh_v*128]
    const float* __restrict__ a_f32,            // [rows, ab_stride]
    const float* __restrict__ b_f32,            // [rows, ab_stride]
    const float* __restrict__ a_log,            // [nh_v] fp32
    const float* __restrict__ dt_bias,          // [nh_v] fp32
    const float* s_in,                          // [nh_v, 128, 128] fp32 (may alias s_out)
    float* s_out,                               // nullable [nh_v, 128, 128] fp32 (may alias s_in)
    float* __restrict__ out_f32,                // nullable [rows, nh_v, 128] fp32
    int32_t rows,
    int32_t nh_k,
    int32_t nh_v,
    int32_t ab_stride,
    const int32_t* __restrict__ ctrl_ptr
) {
    if (ctrl_ptr != nullptr) rows = ctrl_ptr[4];
    if (rows <= 0) return;

    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y; // 0..3 -> 32 columns of V
    const int tx = threadIdx.x;   // 0..31 -> local V column
    const int ty = threadIdx.y;   // 0..3  -> 32 rows of K
    const int tid = ty * 32 + tx; // 0..127
    const int v_col = v_blk * 32 + tx;

    const int groups = nh_v / nh_k;
    const int hk = hv / groups;
    const int key_dim = nh_k * 128;
    const int C = 2 * key_dim + nh_v * 128;

    const size_t s_base = (size_t)hv * (128 * 128);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int k_idx = ty * 32 + j;
        s_reg[j] = s_in[s_base + (size_t)k_idx * 128 + v_col];
    }

    __shared__ float q_sh[16][128];
    __shared__ float k_sh[16][128];
    __shared__ float kk_sh[16][16];
    __shared__ float qk_sh[16][16];
    __shared__ float red[4][16][32];
    __shared__ float g_sh[16];
    __shared__ float beta_sh[16];
    __shared__ float cum_dec_sh[16];

    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const bool want_out = (out_f32 != nullptr);

    for (int base = 0; base < rows; base += 16) {
        const int m = (rows - base < 16) ? (rows - base) : 16;

        // 1. Load unnormalized q, k + compute warp sums + load decay/beta scalars.
        for (int t = 0; t < m; ++t) {
            const size_t row_off = (size_t)(base + t) * C;
            const float kv = __bfloat162float(qkv_conv[row_off + (size_t)key_dim + (size_t)hk * 128 + tid]);
            k_sh[t][tid] = kv;
            const float k2 = m3tis_q35::warp_sum(kv * kv);
            if (tx == 0) {
                red[ty][t][1] = k2;
            }
            if (want_out) {
                const float qv = __bfloat162float(qkv_conv[row_off + (size_t)hk * 128 + tid]);
                q_sh[t][tid] = qv;
                const float q2 = m3tis_q35::warp_sum(qv * qv);
                if (tx == 0) {
                    red[ty][t][0] = q2;
                }
            }
        }
        if (tid < m) {
            const float a_val = a_f32[(size_t)(base + tid) * ab_stride + hv];
            const float b_val = b_f32[(size_t)(base + tid) * ab_stride + hv];
            g_sh[tid] = neg_exp_a * m3tis_q35::softplus_f32(a_val + dt_b);
            beta_sh[tid] = m3tis_q35::sigmoid_f32(b_val);
        }
        __syncthreads();

        // 2. Normalize q_sh, k_sh in place & compute cumulative log-decay exp(sum_{i=0..t} g_i).
        if (tid == 0) {
            float acc_g = 0.0f;
            for (int t = 0; t < m; ++t) {
                acc_g += g_sh[t];
                cum_dec_sh[t] = expf(acc_g);
            }
        }
        for (int t = 0; t < m; ++t) {
            const float k_norm = rsqrtf(red[0][t][1] + red[1][t][1] + red[2][t][1] + red[3][t][1] + 1e-6f);
            k_sh[t][tid] *= k_norm;
            if (want_out) {
                const float q_norm = rsqrtf(red[0][t][0] + red[1][t][0] + red[2][t][0] + red[3][t][0] + 1e-6f)
                    * m3tis_q35::INV_SQRT_128;
                q_sh[t][tid] *= q_norm;
            }
        }
        __syncthreads();

        // 3. Parallel lower-triangular K-K (j < t) and Q-K (j <= t) decayed Gram matrices.
        // Direct sum of g_sh[j+1..=t] avoids prefix-sum cancellation under extreme decays.
        const int n_kk = (m * (m - 1)) >> 1;
        if (tid < n_kk) {
            int t = 1;
            int acc = 0;
            while (acc + t <= tid) {
                acc += t;
                ++t;
            }
            const int j = tid - acc;
            float dot = 0.0f;
#pragma unroll 4
            for (int d = 0; d < 128; ++d) {
                dot = fmaf(k_sh[j][d], k_sh[t][d], dot);
            }
            float log_d = 0.0f;
            for (int r = j + 1; r <= t; ++r) {
                log_d += g_sh[r];
            }
            kk_sh[t][j] = dot * expf(log_d);
        }
        if (want_out) {
            const int n_qk = (m * (m + 1)) >> 1;
            for (int idx = tid; idx < n_qk; idx += 128) {
                int t = 0;
                int acc = 0;
                while (acc + t + 1 <= idx) {
                    acc += t + 1;
                    ++t;
                }
                const int j = idx - acc;
                float dot = 0.0f;
#pragma unroll 4
                for (int d = 0; d < 128; ++d) {
                    dot = fmaf(k_sh[j][d], q_sh[t][d], dot);
                }
                float log_d = 0.0f;
                for (int r = j + 1; r <= t; ++r) {
                    log_d += g_sh[r];
                }
                qk_sh[t][j] = dot * expf(log_d);
            }
        }
        __syncthreads();

        // 4. Single pass over S_0 projecting all m keys (and m queries if want_out).
        float u_part[16];
        float o0_part[16];
        for (int t = 0; t < m; ++t) {
            u_part[t] = 0.0f;
            o0_part[t] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float sv = s_reg[j];
            const int k_idx = ty * 32 + j;
            for (int t = 0; t < m; ++t) {
                u_part[t] = fmaf(sv, k_sh[t][k_idx], u_part[t]);
                if (want_out) {
                    o0_part[t] = fmaf(sv, q_sh[t][k_idx], o0_part[t]);
                }
            }
        }
        for (int t = 0; t < m; ++t) {
            red[ty][t][tx] = u_part[t];
        }
        __syncthreads();

        // 5. Register-only lower-triangular solve for delta[0..m] on warp 0.
        float delta[16];
        if (ty == 0) {
            for (int t = 0; t < m; ++t) {
                const float u_t = red[0][t][tx] + red[1][t][tx] + red[2][t][tx] + red[3][t][tx];
                const float v_val = __bfloat162float(
                    qkv_conv[(size_t)(base + t) * C + (size_t)(2 * key_dim) + (size_t)hv * 128 + v_col]
                );
                float kv_mem = cum_dec_sh[t] * u_t;
                for (int j = 0; j < t; ++j) {
                    kv_mem = fmaf(kk_sh[t][j], delta[j], kv_mem);
                }
                delta[t] = (v_val - kv_mem) * beta_sh[t];
            }
        }

        if (want_out) {
            __syncthreads();
            for (int t = 0; t < m; ++t) {
                red[ty][t][tx] = o0_part[t];
            }
            __syncthreads();
            if (ty == 0) {
                for (int t = 0; t < m; ++t) {
                    const float o0_t = red[0][t][tx] + red[1][t][tx] + red[2][t][tx] + red[3][t][tx];
                    float o_val = cum_dec_sh[t] * o0_t;
                    for (int j = 0; j <= t; ++j) {
                        o_val = fmaf(qk_sh[t][j], delta[j], o_val);
                    }
                    out_f32[((size_t)(base + t) * nh_v + hv) * 128 + v_col] = o_val;
                }
            }
        }

        // 6. Optional rank-m state update (skipped completely on single-chunk read-only verify!).
        const bool need_state_update = (s_out != nullptr) || (base + m < rows);
        if (need_state_update) {
            __syncthreads();
            if (ty == 0) {
                float tail_g = 0.0f;
                for (int t = m - 1; t >= 0; --t) {
                    red[0][t][tx] = delta[t] * expf(tail_g);
                    tail_g += g_sh[t];
                }
            }
            __syncthreads();
            const float chunk_dec = cum_dec_sh[m - 1];
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                float acc = s_reg[j] * chunk_dec;
                const int k_idx = ty * 32 + j;
                for (int t = 0; t < m; ++t) {
                    acc = fmaf(k_sh[t][k_idx], red[0][t][tx], acc);
                }
                s_reg[j] = acc;
            }
        }
        if (base + m < rows) {
            __syncthreads();
        }
    }

    if (s_out != nullptr) {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int k_idx = ty * 32 + j;
            s_out[s_base + (size_t)k_idx * 128 + v_col] = s_reg[j];
        }
    }
}

// 3d. Multi-layer fused HybridSpec WY GDN state commit across `num_layers` linear layers in ONE launch.
// Omits Q/output path completely (~19.2 KiB smem -> high SM occupancy across all layers in blockIdx.z).
// Launch: grid(nh_v, 4, num_layers), block(32, 4, 1)
__global__ void __launch_bounds__(128) m3tis_qwen35_gdn_commit_wy_multi(
    const M3tisGdnCommitLayerDesc* __restrict__ descs,
    int32_t num_layers,
    int32_t rows,
    int32_t nh_k,
    int32_t nh_v,
    int32_t ab_stride,
    const int32_t* __restrict__ ctrl_ptr
) {
    if (ctrl_ptr != nullptr) rows = ctrl_ptr[4];
    const int li = blockIdx.z;
    if (li >= num_layers || rows <= 0) return;

    const M3tisGdnCommitLayerDesc d = descs[li];
    const __nv_bfloat16* __restrict__ qkv_conv = d.qkv_conv;
    const float* __restrict__ a_f32 = d.a_f32;
    const float* __restrict__ b_f32 = d.b_f32;
    float* __restrict__ s_io = d.s_io;

    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y; // 0..3 -> 32 columns of V
    const int tx = threadIdx.x;   // 0..31 -> local V column
    const int ty = threadIdx.y;   // 0..3  -> 32 rows of K
    const int tid = ty * 32 + tx; // 0..127
    const int v_col = v_blk * 32 + tx;

    const int groups = nh_v / nh_k;
    const int hk = hv / groups;
    const int key_dim = nh_k * 128;
    const int C = 2 * key_dim + nh_v * 128;

    const size_t s_base = (size_t)hv * (128 * 128);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int k_idx = ty * 32 + j;
        s_reg[j] = s_io[s_base + (size_t)k_idx * 128 + v_col];
    }

    __shared__ float k_sh[16][128];
    __shared__ float kk_sh[16][16];
    __shared__ float red[4][16][32];
    __shared__ float wdelta_sh[16][32];
    __shared__ float g_sh[16];
    __shared__ float beta_sh[16];
    __shared__ float cum_dec_sh[16];

    const float neg_exp_a = -expf(d.a_log[hv]);
    const float dt_b = d.dt_bias[hv];

    for (int base = 0; base < rows; base += 16) {
        const int m = (rows - base < 16) ? (rows - base) : 16;

        for (int t = 0; t < m; ++t) {
            const size_t row_off = (size_t)(base + t) * C;
            const float kv = __bfloat162float(qkv_conv[row_off + (size_t)key_dim + (size_t)hk * 128 + tid]);
            k_sh[t][tid] = kv;
            const float k2 = m3tis_q35::warp_sum(kv * kv);
            if (tx == 0) {
                red[ty][t][0] = k2;
            }
        }
        if (tid < m) {
            const float a_val = a_f32[(size_t)(base + tid) * ab_stride + hv];
            const float b_val = b_f32[(size_t)(base + tid) * ab_stride + hv];
            g_sh[tid] = neg_exp_a * m3tis_q35::softplus_f32(a_val + dt_b);
            beta_sh[tid] = m3tis_q35::sigmoid_f32(b_val);
        }
        __syncthreads();

        if (tid == 0) {
            float acc_g = 0.0f;
            for (int t = 0; t < m; ++t) {
                acc_g += g_sh[t];
                cum_dec_sh[t] = expf(acc_g);
            }
        }
        for (int t = 0; t < m; ++t) {
            const float k_norm = rsqrtf(red[0][t][0] + red[1][t][0] + red[2][t][0] + red[3][t][0] + 1e-6f);
            k_sh[t][tid] *= k_norm;
        }
        __syncthreads();

        const int n_kk = (m * (m - 1)) >> 1;
        if (tid < n_kk) {
            int t = 1;
            int acc = 0;
            while (acc + t <= tid) {
                acc += t;
                ++t;
            }
            const int j = tid - acc;
            float dot = 0.0f;
#pragma unroll 4
            for (int dd = 0; dd < 128; ++dd) {
                dot = fmaf(k_sh[j][dd], k_sh[t][dd], dot);
            }
            float log_d = 0.0f;
            for (int r = j + 1; r <= t; ++r) {
                log_d += g_sh[r];
            }
            kk_sh[t][j] = dot * expf(log_d);
        }
        __syncthreads();

        float u_part[16];
        for (int t = 0; t < m; ++t) {
            u_part[t] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float sv = s_reg[j];
            const int k_idx = ty * 32 + j;
            for (int t = 0; t < m; ++t) {
                u_part[t] = fmaf(sv, k_sh[t][k_idx], u_part[t]);
            }
        }
        for (int t = 0; t < m; ++t) {
            red[ty][t][tx] = u_part[t];
        }
        __syncthreads();

        if (ty == 0) {
            float delta[16];
            for (int t = 0; t < m; ++t) {
                const float u_t = red[0][t][tx] + red[1][t][tx] + red[2][t][tx] + red[3][t][tx];
                const float v_val = __bfloat162float(
                    qkv_conv[(size_t)(base + t) * C + (size_t)(2 * key_dim) + (size_t)hv * 128 + v_col]
                );
                float kv_mem = cum_dec_sh[t] * u_t;
                for (int j = 0; j < t; ++j) {
                    kv_mem = fmaf(kk_sh[t][j], delta[j], kv_mem);
                }
                delta[t] = (v_val - kv_mem) * beta_sh[t];
            }
            float tail_g = 0.0f;
            for (int t = m - 1; t >= 0; --t) {
                wdelta_sh[t][tx] = delta[t] * expf(tail_g);
                tail_g += g_sh[t];
            }
        }
        __syncthreads();

        const float chunk_dec = cum_dec_sh[m - 1];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            float acc = s_reg[j] * chunk_dec;
            const int k_idx = ty * 32 + j;
            for (int t = 0; t < m; ++t) {
                acc = fmaf(k_sh[t][k_idx], wdelta_sh[t][tx], acc);
            }
            s_reg[j] = acc;
        }
        if (base + m < rows) {
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int k_idx = ty * 32 + j;
        s_io[s_base + (size_t)k_idx * 128 + v_col] = s_reg[j];
    }
}

// 3e. Bit-exact multi-layer fused GDN state commit across `num_layers` linear layers in ONE launch.
// Executes the exact sequential FP32 arithmetic of `m3tis_qwen35_gdn_step` (0-ULP parity, ~1 KiB smem)
// without computing Q/output so greedy verification matches 1-row serial decode bit for bit.
// Launch: grid(nh_v, 4, num_layers), block(32, 4, 1)
__global__ void __launch_bounds__(128) m3tis_qwen35_gdn_commit_exact_multi(
    const M3tisGdnCommitLayerDesc* __restrict__ descs,
    int32_t num_layers,
    int32_t rows,
    int32_t nh_k,
    int32_t nh_v,
    int32_t ab_stride,
    const int32_t* __restrict__ ctrl_ptr
) {
    if (ctrl_ptr != nullptr) rows = ctrl_ptr[4];
    const int li = blockIdx.z;
    if (li >= num_layers || rows <= 0) return;

    const M3tisGdnCommitLayerDesc d = descs[li];
    const __nv_bfloat16* __restrict__ qkv_conv = d.qkv_conv;
    const float* __restrict__ a_f32 = d.a_f32;
    const float* __restrict__ b_f32 = d.b_f32;
    float* __restrict__ s_io = d.s_io;

    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y; // 0..3 -> 32 columns of V
    const int tx = threadIdx.x;   // 0..31 -> local V column
    const int ty = threadIdx.y;   // 0..3  -> 32 rows of K
    const int tid = ty * 32 + tx; // 0..127
    const int v_col = v_blk * 32 + tx;

    const int groups = nh_v / nh_k;
    const int hk = hv / groups;
    const int key_dim = nh_k * 128;
    const int C = 2 * key_dim + nh_v * 128;

    const size_t s_base = (size_t)hv * (128 * 128);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int k_idx = ty * 32 + j;
        s_reg[j] = s_io[s_base + (size_t)k_idx * 128 + v_col];
    }

    __shared__ float k_sh[128];
    __shared__ float red[4][32];
    __shared__ float scalars[2];

    const float neg_exp_a = -expf(d.a_log[hv]);
    const float dt_b = d.dt_bias[hv];

    for (int t = 0; t < rows; ++t) {
        const size_t row_off = (size_t)t * C;
        const float kv = __bfloat162float(qkv_conv[row_off + (size_t)key_dim + (size_t)hk * 128 + tid]);
        const float k2 = m3tis_q35::warp_sum(kv * kv);
        if (tx == 0) {
            red[ty][0] = k2;
        }
        if (tid == 0) {
            const float a_val = a_f32[(size_t)t * ab_stride + hv];
            const float b_val = b_f32[(size_t)t * ab_stride + hv];
            const float g = neg_exp_a * m3tis_q35::softplus_f32(a_val + dt_b);
            scalars[0] = expf(g);
            scalars[1] = m3tis_q35::sigmoid_f32(b_val);
        }
        __syncthreads();

        const float k_norm = rsqrtf(red[0][0] + red[1][0] + red[2][0] + red[3][0] + 1e-6f);
        k_sh[tid] = kv * k_norm;
        __syncthreads();

        const float decay = scalars[0];
        const float beta = scalars[1];
        float kv_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            s_reg[j] *= decay;
            kv_part = fmaf(s_reg[j], k_sh[ty * 32 + j], kv_part);
        }
        red[ty][tx] = kv_part;
        __syncthreads();

        const float kv_mem = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
        const float v_val = __bfloat162float(qkv_conv[row_off + (size_t)(2 * key_dim) + (size_t)hv * 128 + v_col]);
        const float delta = (v_val - kv_mem) * beta;

#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int k_idx = ty * 32 + j;
            s_reg[j] = fmaf(k_sh[k_idx], delta, s_reg[j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int k_idx = ty * 32 + j;
        s_io[s_base + (size_t)k_idx * 128 + v_col] = s_reg[j];
    }
}

// 4. Qwen3_5MoeRMSNormGated (NO +1.0!):
// out[h, d] = bf16(bf16(rmsnorm(o[h, d], eps)) * w[d] * silu(z[h, d])).
// Launch: grid(rows * nh_v, 1, 1), block(128, 1, 1)
__global__ void m3tis_qwen35_rmsnorm_gated(
    const float* __restrict__ o_f32,      // [rows * nh_v, 128]
    const __nv_bfloat16* __restrict__ z,  // [rows, z_row_stride] (first nh_v*128 cols = Z)
    const __nv_bfloat16* __restrict__ w,  // [128]
    __nv_bfloat16* __restrict__ out_bf16, // [rows * nh_v, 128]
    int32_t total_heads,
    int32_t nh_v,
    int32_t z_row_stride,
    float eps,
    int sigmoid_gate
) {
    const int h = blockIdx.x;
    if (h >= total_heads) return;
    const int tid = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[4];

    const size_t idx = (size_t)h * 128 + tid;
    const int r = h / nh_v;
    const int hv = h - r * nh_v;
    const size_t z_idx = (size_t)r * (size_t)z_row_stride + (size_t)hv * 128 + tid;
    const float ov = o_f32[idx];
    const float sq = m3tis_q35::warp_sum(ov * ov);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    const float var = (smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / 128.0f);
    const float inv = rsqrtf(var + eps);
    const float normed = __bfloat162float(__float2bfloat16_rn(ov * inv));
    const float wv = __bfloat162float(w[tid]);
    const float zv = __bfloat162float(z[z_idx]);
    const float y = (wv * normed) * (sigmoid_gate ? m3tis_q35::sigmoid_f32(zv) : m3tis_q35::silu_f32(zv));
    out_bf16[idx] = __float2bfloat16_rn(y);
}

// 5. Fused Full-Attention Q/K zero-centered norm + partial RoPE (non-interleaved rotate_half) + BF16 KV cache write.
// qg_raw: [rows, qg_stride] BF16 (first nh_q * 512 cols = interleaved Q+gate).
// k_raw, v_raw: [rows, kv_stride] BF16 (first nh_kv * 256 cols = K / V).
// k_cache, v_cache: [max_seq, nh_kv, head_dim] BF16 (written at `(pos0 + r) % max_seq`).
// Requires head_dim == 256, rotary_dim <= 256 (even).
// Launch: grid(rows, nh_q + nh_kv, 1), block(256, 1, 1)
} // extern "C"

template <typename T>
__device__ __forceinline__ void qkv_prep_rope_kv(
    const T* __restrict__ qg_raw,
    const T* __restrict__ k_raw,
    const T* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    T* __restrict__ q_out,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t rotary_dim,
    int32_t pos0,
    int32_t max_seq,
    float rope_theta,
    float eps,
    int32_t qg_stride,
    int32_t kv_stride,
    const int32_t* __restrict__ ctrl_ptr,
    int32_t rope_delta,
    const int32_t* __restrict__ tree_depths = nullptr
) {
    const int r = blockIdx.x;
    const int head_blk = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    if (r >= rows) return;
    if (ctrl_ptr != nullptr) {
        pos0 = ctrl_ptr[0];
        rope_delta = ctrl_ptr[5];
    }

    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ float smem[8];
    __shared__ float x_sh[256];

    const bool is_q = head_blk < nh_q;
    float xv;
    const __nv_bfloat16* norm_w;
    if (is_q) {
        const size_t off = (size_t)r * (size_t)qg_stride + (size_t)head_blk * 512 + d;
        xv = float(qg_raw[off]);
        norm_w = q_norm_w;
    } else {
        const int kh = head_blk - nh_q;
        const size_t off = (size_t)r * (size_t)kv_stride + (size_t)kh * 256 + d;
        xv = float(k_raw[off]);
        norm_w = k_norm_w;
    }

    const float sq = m3tis_q35::warp_sum(xv * xv);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    const float normed = xv * smem[0] * (1.0f + __bfloat162float(norm_w[d]));
    x_sh[d] = float(T(normed));
    __syncthreads();

    float out_v = x_sh[d];
    const int half_rot = rotary_dim >> 1;
    if (d < rotary_dim) {
        const int pair_i = (d < half_rot) ? d : (d - half_rot);
        const int32_t pos_off = (tree_depths != nullptr) ? tree_depths[r] : r;
        float s, c;
        if (std::is_same_v<T, half> && pos0 + pos_off >= QWEN4_DENSE_LIMIT) {
            qwen4_rotary_sincos(pos0 + rope_delta + pos_off, pair_i, half_rot, rope_theta, &s, &c);
        } else {
            const float inv_freq = exp2f(-2.0f * (float)pair_i * (1.0f / (float)rotary_dim) * log2f(rope_theta));
            double ang = (double)(pos0 + rope_delta + pos_off) * (double)inv_freq;
            ang -= floor(ang * 0.15915494309189533577) * 6.2831853071795864769;
            sincosf((float)ang, &s, &c);
        }
        if (d < half_rot) {
            out_v = x_sh[d] * c - x_sh[d + half_rot] * s;
        } else {
            out_v = x_sh[d] * c + x_sh[d - half_rot] * s;
        }
    }

    if (is_q) {
        q_out[((size_t)r * nh_q + head_blk) * 256 + d] = T(out_v);
    } else {
        const int kh = head_blk - nh_q;
        const int pos = (pos0 + r) % max_seq;
        const size_t dst_off = ((size_t)pos * nh_kv + kh) * 256 + d;
        const size_t src_off = (size_t)r * (size_t)kv_stride + (size_t)kh * 256 + d;
        k_cache[dst_off] = T(out_v);
        v_cache[dst_off] = v_raw[src_off];
    }
}

extern "C" {
#define DEFINE_QKV_PREP_ROPE_KV(NAME, T) \
__global__ void NAME( \
    const T* __restrict__ qg_raw, \
    const T* __restrict__ k_raw, \
    const T* __restrict__ v_raw, \
    const __nv_bfloat16* __restrict__ q_norm_w, \
    const __nv_bfloat16* __restrict__ k_norm_w, \
    T* __restrict__ q_out, \
    T* __restrict__ k_cache, \
    T* __restrict__ v_cache, \
    int32_t rows, \
    int32_t nh_q, \
    int32_t nh_kv, \
    int32_t rotary_dim, \
    int32_t pos0, \
    int32_t max_seq, \
    float rope_theta, \
    float eps, \
    int32_t qg_stride, \
    int32_t kv_stride, \
    const int32_t* __restrict__ ctrl_ptr, \
    int32_t rope_delta) { \
    qkv_prep_rope_kv<T>(qg_raw, k_raw, v_raw, q_norm_w, k_norm_w, q_out, k_cache, v_cache, rows, nh_q, nh_kv, rotary_dim, pos0, max_seq, rope_theta, eps, qg_stride, kv_stride, ctrl_ptr, rope_delta); \
}
DEFINE_QKV_PREP_ROPE_KV(m3tis_qwen35_qkv_prep_rope_kv, __nv_bfloat16)
DEFINE_QKV_PREP_ROPE_KV(m3tis_qwen35_qkv_prep_rope_kv_f16, half)
#undef DEFINE_QKV_PREP_ROPE_KV

__global__ void m3tis_qwen35_qkv_prep_rope_kv_tree(
    const __nv_bfloat16* __restrict__ qg_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t rotary_dim,
    int32_t pos0,
    int32_t max_seq,
    float rope_theta,
    float eps,
    int32_t qg_stride,
    int32_t kv_stride,
    const int32_t* __restrict__ ctrl_ptr,
    int32_t rope_delta,
    const int32_t* __restrict__ tree_depths
) {
    qkv_prep_rope_kv<__nv_bfloat16>(
        qg_raw, k_raw, v_raw, q_norm_w, k_norm_w, q_out, k_cache, v_cache,
        rows, nh_q, nh_kv, rotary_dim, pos0, max_seq, rope_theta, eps,
        qg_stride, kv_stride, ctrl_ptr, rope_delta, tree_depths
    );
}

// 5b. Fused Full-Attention Q/K zero-centered norm + 3D Interleaved M-RoPE + BF16/FP16 KV cache write.
// Used during multimodal prefill when image tokens carry 3D `(t, h, w)` positions while KV cache
// writes remain sequential at `(pos0 + r) % max_seq`.
// mrope_pos: [rows, 3] i32 = (t, h, w) per row.
// mrope_h, mrope_w: section counts for H and W (e.g. 11, 10 for mrope_section=[11, 11, 10]).
// Launch: grid(rows, nh_q + nh_kv, 1), block(256, 1, 1)
} // extern "C"

template <typename T>
__device__ __forceinline__ void qkv_prep_mrope_kv(
    const T* __restrict__ qg_raw,
    const T* __restrict__ k_raw,
    const T* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ mrope_pos, // [rows, 3]
    T* __restrict__ q_out,                 // [rows, nh_q, 256]
    T* __restrict__ k_cache,               // [max_seq, nh_kv, 256]
    T* __restrict__ v_cache,               // [max_seq, nh_kv, 256]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t rotary_dim,
    int32_t pos0,
    int32_t max_seq,
    float rope_theta,
    float eps,
    int32_t qg_stride,
    int32_t kv_stride,
    int32_t mrope_h,
    int32_t mrope_w
) {
    const int r = blockIdx.x;
    const int head_blk = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    if (r >= rows) return;

    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ float smem[8];
    __shared__ float x_sh[256];

    const bool is_q = head_blk < nh_q;
    float xv;
    const __nv_bfloat16* norm_w;
    if (is_q) {
        const size_t off = (size_t)r * (size_t)qg_stride + (size_t)head_blk * 512 + d;
        xv = float(qg_raw[off]);
        norm_w = q_norm_w;
    } else {
        const int kh = head_blk - nh_q;
        const size_t off = (size_t)r * (size_t)kv_stride + (size_t)kh * 256 + d;
        xv = float(k_raw[off]);
        norm_w = k_norm_w;
    }

    const float sq = m3tis_q35::warp_sum(xv * xv);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    const float normed = xv * smem[0] * (1.0f + __bfloat162float(norm_w[d]));
    x_sh[d] = float(T(normed));
    __syncthreads();

    float out_v = x_sh[d];
    const int half_rot = rotary_dim >> 1;
    if (d < rotary_dim) {
        const int pair_i = (d < half_rot) ? d : (d - half_rot);
        int32_t pos_axis = mrope_pos[r * 3 + 0]; // T default
        if ((pair_i % 3) == 1 && pair_i < mrope_h * 3) {
            pos_axis = mrope_pos[r * 3 + 1]; // H
        } else if ((pair_i % 3) == 2 && pair_i < mrope_w * 3) {
            pos_axis = mrope_pos[r * 3 + 2]; // W
        }
        float s, c;
        if (std::is_same_v<T, half> && pos0 + r >= QWEN4_DENSE_LIMIT) {
            qwen4_rotary_sincos(pos_axis, pair_i, half_rot, rope_theta, &s, &c);
        } else {
            const float inv_freq = exp2f(-2.0f * (float)pair_i * (1.0f / (float)rotary_dim) * log2f(rope_theta));
            double ang = (double)pos_axis * (double)inv_freq;
            ang -= floor(ang * 0.15915494309189533577) * 6.2831853071795864769;
            sincosf((float)ang, &s, &c);
        }
        if (d < half_rot) {
            out_v = x_sh[d] * c - x_sh[d + half_rot] * s;
        } else {
            out_v = x_sh[d] * c + x_sh[d - half_rot] * s;
        }
    }

    if (is_q) {
        q_out[((size_t)r * nh_q + head_blk) * 256 + d] = T(out_v);
    } else {
        const int kh = head_blk - nh_q;
        const int pos = (pos0 + r) % max_seq;
        const size_t dst_off = ((size_t)pos * nh_kv + kh) * 256 + d;
        const size_t src_off = (size_t)r * (size_t)kv_stride + (size_t)kh * 256 + d;
        k_cache[dst_off] = T(out_v);
        v_cache[dst_off] = v_raw[src_off];
    }
}

extern "C" {
#define DEFINE_QKV_PREP_MROPE_KV(NAME, T) \
__global__ void NAME( \
    const T* __restrict__ qg_raw, \
    const T* __restrict__ k_raw, \
    const T* __restrict__ v_raw, \
    const __nv_bfloat16* __restrict__ q_norm_w, \
    const __nv_bfloat16* __restrict__ k_norm_w, \
    const int32_t* __restrict__ mrope_pos, \
    T* __restrict__ q_out, \
    T* __restrict__ k_cache, \
    T* __restrict__ v_cache, \
    int32_t rows, \
    int32_t nh_q, \
    int32_t nh_kv, \
    int32_t rotary_dim, \
    int32_t pos0, \
    int32_t max_seq, \
    float rope_theta, \
    float eps, \
    int32_t qg_stride, \
    int32_t kv_stride, \
    int32_t mrope_h, \
    int32_t mrope_w) { \
    qkv_prep_mrope_kv<T>(qg_raw, k_raw, v_raw, q_norm_w, k_norm_w, mrope_pos, q_out, k_cache, v_cache, rows, nh_q, nh_kv, rotary_dim, pos0, max_seq, rope_theta, eps, qg_stride, kv_stride, mrope_h, mrope_w); \
}
DEFINE_QKV_PREP_MROPE_KV(m3tis_qwen35_qkv_prep_mrope_kv, __nv_bfloat16)
DEFINE_QKV_PREP_MROPE_KV(m3tis_qwen35_qkv_prep_mrope_kv_f16, half)
#undef DEFINE_QKV_PREP_MROPE_KV

// 6a. Warp-per-Q-head, zero-barrier, uint4-vectorized Online-Softmax Causal GQA + Sigmoid Gate (head_dim = 256).
// 8 warps/CTA handle 8 Q heads sharing the same KV head (L1-broadcast K/V, 0 __syncthreads() in KV loop!).
// Launch: grid(rows, (nh_q + 7) / 8, 1), block(32, 8, 1)
} // extern "C"

__device__ inline float2 unpack(half2 v) { return __half22float2(v); }
__device__ inline float2 unpack(__nv_bfloat162 v) { return __bfloat1622float2(v); }
__device__ inline half2 gate_attention(float x, float y, half2 gate, bool sparse) {
    // Preserve the reviewed dense operator, including rows before the boundary in a sparse chunk.
    if (!sparse) {
        const float2 g = unpack(gate);
        return __floats2half2_rn(float(half(x)) * m3tis_q35::sigmoid_f32(g.x),
                                 float(half(y)) * m3tis_q35::sigmoid_f32(g.y));
    }
    const half2 exp_neg = h2exp(__hneg2(gate));
    const half2 sigmoid = h2rcp(__hadd2(__float2half2_rn(1.f), exp_neg));
    return __hmul2(__floats2half2_rn(x, y), sigmoid);
}

__device__ inline __nv_bfloat162 gate_attention(float x, float y, __nv_bfloat162 gate, bool) {
    const float2 g = unpack(gate);
    return __floats2bfloat162_rn(x * m3tis_q35::sigmoid_f32(g.x), y * m3tis_q35::sigmoid_f32(g.y));
}

template <typename T, typename Pair>
__device__ __forceinline__ void gqa_attend_gated(
    const T* __restrict__ q,
    const T* __restrict__ qg_raw,
    const T* __restrict__ k_cache,
    const T* __restrict__ v_cache,
    T* __restrict__ out_bf16,
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t pos0,
    int32_t max_seq,
    float scale,
    int32_t qg_stride,
    const int* block_ids = nullptr
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y * 8 + threadIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 8 contiguous BF16 dims (d = lane*8 .. lane*8+7)
    if (r >= rows || h >= nh_q) return;

    const int groups = nh_q / nh_kv;
    const int kh = h / groups;
    const int d0 = lane * 8;

    const uint4 q_u4 = *reinterpret_cast<const uint4*>(q + ((size_t)r * nh_q + h) * 256 + d0);
    const Pair* q_b2 = reinterpret_cast<const Pair*>(&q_u4);
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = unpack(q_b2[i]);
        q_reg[2 * i]     = f.x * scale;
        q_reg[2 * i + 1] = f.y * scale;
    }

    const int kv_len = pos0 + r + 1;
    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int complete = kv_len / 4;
    const bool sparse = block_ids && complete > 512;
    const int count = sparse ? 2048 + kv_len % 4 : kv_len;
    for (int i = 0; i < count; ++i) {
        const int t = !sparse ? i : i < 2048 ? block_ids[r * 512 + i / 4] * 4 + i % 4
                                              : complete * 4 + i - 2048;
        const size_t kv_off = ((size_t)(t % max_seq) * nh_kv + kh) * 256 + d0;
        const uint4 k_u4 = *reinterpret_cast<const uint4*>(k_cache + kv_off);
        const Pair* k_b2 = reinterpret_cast<const Pair*>(&k_u4);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = unpack(k_b2[i]);
            dot = fmaf(q_reg[2 * i], kf.x, dot);
            dot = fmaf(q_reg[2 * i + 1], kf.y, dot);
        }
        const float score = m3tis_q35::warp_sum(dot);
        const float m_new = fmaxf(m_val, score);
        const float alpha = __expf(m_val - m_new);
        const float p = __expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;

        const uint4 v_u4 = *reinterpret_cast<const uint4*>(v_cache + kv_off);
        const Pair* v_b2 = reinterpret_cast<const Pair*>(&v_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = unpack(v_b2[i]);
            acc[2 * i]     = fmaf(p, vf.x, acc[2 * i] * alpha);
            acc[2 * i + 1] = fmaf(p, vf.y, acc[2 * i + 1] * alpha);
        }
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    const uint4 g_u4 = *reinterpret_cast<const uint4*>(qg_raw + (size_t)r * (size_t)qg_stride + (size_t)h * 512 + 256 + d0);
    const Pair* g_b2 = reinterpret_cast<const Pair*>(&g_u4);
    uint4 out_u4;
    Pair* out_b2 = reinterpret_cast<Pair*>(&out_u4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out_b2[i] = gate_attention(acc[2 * i] * inv_l, acc[2 * i + 1] * inv_l, g_b2[i], sparse);
    }
    *reinterpret_cast<uint4*>(out_bf16 + ((size_t)r * nh_q + h) * 256 + d0) = out_u4;
}

extern "C" {
#define DEFINE_GQA_ATTEND_GATED(NAME, T, Pair) \
__global__ __launch_bounds__(256) void NAME( \
    const T* __restrict__ q, \
    const T* __restrict__ qg_raw, \
    const T* __restrict__ k_cache, \
    const T* __restrict__ v_cache, \
    T* __restrict__ out_bf16, \
    int32_t rows, \
    int32_t nh_q, \
    int32_t nh_kv, \
    int32_t pos0, \
    int32_t max_seq, \
    float scale, \
    int32_t qg_stride) { \
    gqa_attend_gated<T, Pair>(q, qg_raw, k_cache, v_cache, out_bf16, rows, nh_q, nh_kv, pos0, max_seq, scale, qg_stride); \
}
DEFINE_GQA_ATTEND_GATED(m3tis_qwen35_gqa_attend_gated, __nv_bfloat16, __nv_bfloat162)
DEFINE_GQA_ATTEND_GATED(m3tis_qwen35_gqa_attend_gated_f16, half, half2)

__global__ __launch_bounds__(256) void m3tis_qwen4_dense_one(
    const half* q, const half* gate, const half* k, const half* v, half* out,
    const int* position, int capacity) {
    gqa_attend_gated<half, half2>(q, gate, k, v, out, 1, 24, 2, *position, capacity,
                                  1.f / 16.f, 24 * 512);
}

__global__ __launch_bounds__(256) void m3tis_qwen4_dense_one_h16(
    const half* q, const half* gate, const half* k, const half* v, half* out,
    const int* position, int capacity) {
    gqa_attend_gated<half, half2>(q, gate, k, v, out, 1, 16, 2, *position, capacity,
                                  1.f / 16.f, 16 * 512);
}

__global__ __launch_bounds__(256) void m3tis_qwen4_sparse_gqa(
    const half* q, const half* gate, const half* k, const half* v, half* out,
    const int* blocks, int rows, int pos, int cap) {
    gqa_attend_gated<half, half2>(q, gate, k, v, out, rows, 24, 2, pos, cap,
                                   1.f / 16.f, 24 * 512, blocks);
}

__global__ __launch_bounds__(256) void m3tis_qwen4_sparse_gqa_h16(
    const half* q, const half* gate, const half* k, const half* v, half* out,
    const int* blocks, int rows, int pos, int cap) {
    gqa_attend_gated<half, half2>(q, gate, k, v, out, rows, 16, 2, pos, cap,
                                   1.f / 16.f, 16 * 512, blocks);
}
#include "qwen4_sparse_decode.cuh"
#undef DEFINE_GQA_ATTEND_GATED

// 6a-r8. Zero-Spill 8-Row-Per-CTA Causal GQA + Output Sigmoid Gate (1 row/warp, 1 Q-head/CTA -> 8x L1 KV reuse, ~38 regs!).
// Launch: grid((rows + 7) / 8, nh_q, 1), block(32, 8, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_gqa_attend_gated_r8(
    const __nv_bfloat16* __restrict__ q,       // [rows, nh_q, 256]
    const __nv_bfloat16* __restrict__ qg_raw,  // [rows, qg_stride]
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, nh_kv, 256]
    __nv_bfloat16* __restrict__ out_bf16,      // [rows, nh_q, 256]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t pos0,
    int32_t max_seq,
    float scale,
    int32_t qg_stride
) {
    const int r = blockIdx.x * 8 + threadIdx.y;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (r >= rows || h >= nh_q) return;

    const int groups = nh_q / nh_kv;
    const int kh = h / groups;
    const int d0 = lane * 8;

    const uint4 q_u4 = *reinterpret_cast<const uint4*>(q + ((size_t)r * nh_q + h) * 256 + d0);
    const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(q_b2[i]);
        q_reg[2 * i]     = f.x * scale;
        q_reg[2 * i + 1] = f.y * scale;
    }

    const int kv_len = pos0 + r + 1;
    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < kv_len; ++t) {
        const size_t kv_off = ((size_t)(t % max_seq) * nh_kv + kh) * 256 + d0;
        const uint4 k_u4 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
        const __nv_bfloat162* k_b2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __bfloat1622float2(k_b2[i]);
            dot = fmaf(q_reg[2 * i], kf.x, dot);
            dot = fmaf(q_reg[2 * i + 1], kf.y, dot);
        }
        const float score = m3tis_q35::warp_sum(dot);
        const float m_new = fmaxf(m_val, score);
        const float alpha = __expf(m_val - m_new);
        const float p = __expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;

        const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));
        const __nv_bfloat162* v_b2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __bfloat1622float2(v_b2[i]);
            acc[2 * i]     = fmaf(p, vf.x, acc[2 * i] * alpha);
            acc[2 * i + 1] = fmaf(p, vf.y, acc[2 * i + 1] * alpha);
        }
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    const uint4 g_u4 = *reinterpret_cast<const uint4*>(qg_raw + (size_t)r * (size_t)qg_stride + (size_t)h * 512 + 256 + d0);
    const __nv_bfloat162* g_b2 = reinterpret_cast<const __nv_bfloat162*>(&g_u4);
    uint4 out_u4;
    __nv_bfloat162* out_b2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 gf = __bfloat1622float2(g_b2[i]);
        const float o0 = (acc[2 * i] * inv_l) * m3tis_q35::sigmoid_f32(gf.x);
        const float o1 = (acc[2 * i + 1] * inv_l) * m3tis_q35::sigmoid_f32(gf.y);
        out_b2[i] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<uint4*>(out_bf16 + ((size_t)r * nh_q + h) * 256 + d0) = out_u4;
}

// 6b. Warp-per-Q-head Split-KV FlashDecoding Phase 1 (1-row decode, zero barriers, uint4 + __expf).
// Launch: grid(splits, (nh_q + 7) / 8, rows), block(32, 8, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_gqa_split_part(
    const __nv_bfloat16* __restrict__ q,       // [rows, nh_q, 256]
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, nh_kv, 256]
    float* __restrict__ part_m,                // [rows, nh_q, splits]
    float* __restrict__ part_l,                // [rows, nh_q, splits]
    float* __restrict__ part_o,                // [rows, nh_q, splits, 256]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t splits,
    int32_t pos0,
    int32_t max_seq,
    float scale,
    int32_t kv_start_override,
    int32_t split_offset,
    int32_t total_splits,
    const int32_t* __restrict__ ctrl_ptr,
    int32_t bidirectional,
    const uint32_t* __restrict__ tree_anc_mask,
    const uint64_t* __restrict__ packed_mask64,
    int32_t packed_v_rows,
    float* __restrict__ tile_max_out,
    int32_t tile_max_stride,
    const int32_t* __restrict__ sparse_tiles,
    int32_t n_sparse_tiles,
    int32_t sparse_local_win,
    int32_t sparse_row_start
) {
    const int sp = blockIdx.x;
    const int h = blockIdx.y * 8 + threadIdx.y;
    const int r = blockIdx.z;
    const int lane = threadIdx.x;
    if (r >= rows || h >= nh_q || sp >= splits) return;
    if (ctrl_ptr != nullptr) {
        pos0 = ctrl_ptr[0];
        kv_start_override = ctrl_ptr[2];
    }

    const int kv_len = (packed_mask64 != nullptr)
        ? ((r < packed_v_rows) ? (pos0 + r + 1) : (pos0 + rows))
        : ((tree_anc_mask != nullptr) ? (pos0 + r + 1)
            : (bidirectional ? (pos0 + rows) : (pos0 + r + 1)));
    const int local_start = (pos0 > sparse_local_win + 64) ? (pos0 - sparse_local_win) : 64;
    const bool use_sparse = (sparse_tiles != nullptr)
        && (n_sparse_tiles > 0)
        && (kv_start_override == 0)
        && (r >= sparse_row_start)
        && (pos0 > (n_sparse_tiles + 1) * 64 + sparse_local_win);
    const bool record_tile_max = (tile_max_out != nullptr)
        && (tile_max_stride > 0)
        && (kv_start_override == 0)
        && !use_sparse
        && (sparse_row_start == 0 || r < sparse_row_start)
        && (local_start > 64);

    const int n_sel = n_sparse_tiles * 64;
    const int span = use_sparse
        ? (64 + n_sel + (kv_len - local_start))
        : (kv_len - kv_start_override);
    const int chunk = (span > 0) ? ((span + splits - 1) / splits) : 0;
    const int i0 = use_sparse ? (sp * chunk) : (kv_start_override + sp * chunk);
    const int i_end = use_sparse ? span : kv_len;
    const int i1 = (i0 + chunk < i_end) ? (i0 + chunk) : i_end;

    const size_t slot = ((size_t)r * nh_q + h) * total_splits + (split_offset + sp);
    const int d0 = lane * 8;
    if (i0 >= i1) {
        if (lane == 0) {
            part_m[slot] = -1e30f;
            part_l[slot] = 0.0f;
        }
        float* po = part_o + slot * 256 + d0;
#pragma unroll
        for (int j = 0; j < 8; ++j) po[j] = 0.0f;
        return;
    }

    const int groups = nh_q / nh_kv;
    const int kh = h / groups;
    const int32_t* kh_tiles = use_sparse ? (sparse_tiles + (size_t)kh * (size_t)n_sparse_tiles) : nullptr;
    const uint4 q_u4 = *reinterpret_cast<const uint4*>(q + ((size_t)r * nh_q + h) * 256 + d0);
    const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(q_b2[i]);
        q_reg[2 * i]     = f.x * scale;
        q_reg[2 * i + 1] = f.y * scale;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int cur_tile = -1;
    float cur_tmax = -1e30f;
    for (int idx = i0; idx < i1; ++idx) {
        int t;
        if (use_sparse) {
            if (idx < 64) {
                t = idx;
            } else if (idx < 64 + n_sel) {
                const int rel_s = idx - 64;
                const int tile_id = kh_tiles[rel_s >> 6];
                if (tile_id < 0) continue;
                t = 64 + tile_id * 64 + (rel_s & 63);
                if (t >= local_start) continue;
            } else {
                t = local_start + (idx - 64 - n_sel);
            }
        } else {
            t = idx;
        }
        if (packed_mask64 != nullptr && t >= pos0) {
            const int rel = t - pos0;
            if (rel >= 64 || ((packed_mask64[r] >> rel) & 1ULL) == 0ULL) continue;
        } else if (tree_anc_mask != nullptr && t >= pos0) {
            const int rel = t - pos0;
            if (rel >= 32 || ((tree_anc_mask[r] >> rel) & 1u) == 0u) continue;
        }
        const size_t kv_off = ((size_t)(t % max_seq) * nh_kv + kh) * 256 + d0;
        const uint4 k_u4 = *reinterpret_cast<const uint4*>(k_cache + kv_off);
        const __nv_bfloat162* k_b2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __bfloat1622float2(k_b2[i]);
            dot = fmaf(q_reg[2 * i], kf.x, dot);
            dot = fmaf(q_reg[2 * i + 1], kf.y, dot);
        }
        const float score = m3tis_q35::warp_sum(dot);
        if (record_tile_max && t >= 64 && t < local_start) {
            const int tid64 = (t - 64) >> 6;
            if (tid64 != cur_tile) {
                if (cur_tile >= 0 && cur_tile < tile_max_stride && lane == 0) {
                    m3tis_q35::atomic_max_f32(tile_max_out + (size_t)kh * (size_t)tile_max_stride + (size_t)cur_tile, cur_tmax);
                }
                cur_tile = tid64;
                cur_tmax = score;
            } else {
                cur_tmax = fmaxf(cur_tmax, score);
            }
        }
        const float m_new = fmaxf(m_val, score);
        const float alpha = __expf(m_val - m_new);
        const float p = __expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;

        const uint4 v_u4 = *reinterpret_cast<const uint4*>(v_cache + kv_off);
        const __nv_bfloat162* v_b2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __bfloat1622float2(v_b2[i]);
            acc[2 * i]     = fmaf(p, vf.x, acc[2 * i] * alpha);
            acc[2 * i + 1] = fmaf(p, vf.y, acc[2 * i + 1] * alpha);
        }
    }
    if (record_tile_max && cur_tile >= 0 && cur_tile < tile_max_stride && lane == 0) {
        m3tis_q35::atomic_max_f32(tile_max_out + (size_t)kh * (size_t)tile_max_stride + (size_t)cur_tile, cur_tmax);
    }

    if (lane == 0) {
        part_m[slot] = m_val;
        part_l[slot] = l_val;
    }
    float* po = part_o + slot * 256 + d0;
#pragma unroll
    for (int j = 0; j < 8; ++j) po[j] = acc[j];
}

// 6b-m4. 4-Row-Tiled Split-KV FlashDecoding Phase 1 (8 Q-heads/CTA in L1 x 4 rows = 32x KV reuse, splits=20, __expf!).
// Launch: grid(splits, (nh_q + 7) / 8, (rows + 3) / 4), block(32, 8, 1)
__global__ void __launch_bounds__(256, 2) m3tis_qwen35_gqa_split_part_m4(
    const __nv_bfloat16* __restrict__ q,       // [rows, nh_q, 256]
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, nh_kv, 256]
    float* __restrict__ part_m,                // [rows, nh_q, splits]
    float* __restrict__ part_l,                // [rows, nh_q, splits]
    float* __restrict__ part_o,                // [rows, nh_q, splits, 256]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t splits,
    int32_t pos0,
    int32_t max_seq,
    float scale,
    int32_t kv_start_override,
    int32_t split_offset,
    int32_t total_splits,
    const int32_t* __restrict__ ctrl_ptr,
    int32_t bidirectional,
    const uint32_t* __restrict__ tree_anc_mask,
    const uint64_t* __restrict__ packed_mask64,
    int32_t packed_v_rows,
    float* __restrict__ tile_max_out,
    int32_t tile_max_stride,
    const int32_t* __restrict__ sparse_tiles,
    int32_t n_sparse_tiles,
    int32_t sparse_local_win,
    int32_t sparse_row_start
) {
    const int sp = blockIdx.x;
    const int h = blockIdx.y * 8 + threadIdx.y;
    const int r0 = blockIdx.z * 4;
    const int lane = threadIdx.x;
    if (r0 >= rows || h >= nh_q || sp >= splits) return;
    if (ctrl_ptr != nullptr) {
        pos0 = ctrl_ptr[0];
        kv_start_override = ctrl_ptr[2];
    }

    const int nr = (rows - r0 < 4) ? (rows - r0) : 4;
    const bool all_verify_cta = (packed_mask64 != nullptr) && (r0 + nr <= packed_v_rows);
    const int kv_max = (packed_mask64 != nullptr)
        ? (all_verify_cta ? (pos0 + r0 + nr) : (pos0 + rows))
        : ((tree_anc_mask != nullptr) ? (pos0 + r0 + nr)
            : (bidirectional ? (pos0 + rows) : (pos0 + r0 + nr)));
    const int local_start = (pos0 > sparse_local_win + 64) ? (pos0 - sparse_local_win) : 64;
    const bool use_sparse = (sparse_tiles != nullptr)
        && (n_sparse_tiles > 0)
        && (kv_start_override == 0)
        && (r0 >= sparse_row_start)
        && (pos0 > (n_sparse_tiles + 1) * 64 + sparse_local_win);
    const bool record_tile_max = (tile_max_out != nullptr)
        && (tile_max_stride > 0)
        && (kv_start_override == 0)
        && !use_sparse
        && (sparse_row_start == 0 || r0 + nr <= sparse_row_start)
        && (local_start > 64);

    const int n_sel = n_sparse_tiles * 64;
    const int span = use_sparse
        ? (64 + n_sel + (kv_max - local_start))
        : (kv_max - kv_start_override);
    const int chunk = (span > 0) ? ((span + splits - 1) / splits) : 0;
    const int i0 = use_sparse ? (sp * chunk) : (kv_start_override + sp * chunk);
    const int i_end = use_sparse ? span : kv_max;
    const int i1 = (i0 + chunk < i_end) ? (i0 + chunk) : i_end;
    const int d0 = lane * 8;

    float q_reg[4][8];
    float m_val[4], l_val[4], acc[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        m_val[j] = -1e30f;
        l_val[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;
        if (j < nr && i0 < i1) {
            const uint4 q_u4 = *reinterpret_cast<const uint4*>(q + ((size_t)(r0 + j) * nh_q + h) * 256 + d0);
            const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(q_b2[i]);
                q_reg[j][2 * i]     = f.x * scale;
                q_reg[j][2 * i + 1] = f.y * scale;
            }
        }
    }

    const int groups = nh_q / nh_kv;
    const int kh = h / groups;
    const int32_t* kh_tiles = use_sparse ? (sparse_tiles + (size_t)kh * (size_t)n_sparse_tiles) : nullptr;
    int cur_tile = -1;
    float cur_tmax = -1e30f;
    for (int idx = i0; idx < i1; ++idx) {
        int t;
        if (use_sparse) {
            if (idx < 64) {
                t = idx;
            } else if (idx < 64 + n_sel) {
                const int rel_s = idx - 64;
                const int tile_id = kh_tiles[rel_s >> 6];
                if (tile_id < 0) continue;
                t = 64 + tile_id * 64 + (rel_s & 63);
                if (t >= local_start) continue;
            } else {
                t = local_start + (idx - 64 - n_sel);
            }
        } else {
            t = idx;
        }
        const size_t kv_off = ((size_t)(t % max_seq) * nh_kv + kh) * 256 + d0;
        const uint4 k_u4 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
        const __nv_bfloat162* k_b2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
        float kf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(k_b2[i]);
            kf[2 * i]     = f.x;
            kf[2 * i + 1] = f.y;
        }
        bool vis[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= nr) {
                vis[j] = false;
            } else if (packed_mask64 != nullptr) {
                if (t < pos0) {
                    vis[j] = true;
                } else {
                    const int rel = t - pos0;
                    vis[j] = (rel < 64) && (((packed_mask64[r0 + j] >> rel) & 1ULL) != 0ULL);
                }
            } else if (tree_anc_mask != nullptr) {
                if (t < pos0) {
                    vis[j] = true;
                } else {
                    const int rel = t - pos0;
                    vis[j] = (rel < 32) && (((tree_anc_mask[r0 + j] >> rel) & 1u) != 0u);
                }
            } else {
                vis[j] = bidirectional || (t <= pos0 + r0 + j);
            }
        }
        float alpha_j[4], p_j[4];
        float row_max_sc = -1e30f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (vis[j]) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[j][i], kf[i], dot);
                const float score = m3tis_q35::warp_sum(dot);
                row_max_sc = fmaxf(row_max_sc, score);
                const float m_new = fmaxf(m_val[j], score);
                alpha_j[j] = __expf(m_val[j] - m_new);
                p_j[j] = __expf(score - m_new);
                l_val[j] = l_val[j] * alpha_j[j] + p_j[j];
                m_val[j] = m_new;
            } else {
                alpha_j[j] = 1.0f;
                p_j[j] = 0.0f;
            }
        }
        if (record_tile_max && t >= 64 && t < local_start) {
            const int tid64 = (t - 64) >> 6;
            if (tid64 != cur_tile) {
                if (cur_tile >= 0 && cur_tile < tile_max_stride && lane == 0) {
                    m3tis_q35::atomic_max_f32(tile_max_out + (size_t)kh * (size_t)tile_max_stride + (size_t)cur_tile, cur_tmax);
                }
                cur_tile = tid64;
                cur_tmax = row_max_sc;
            } else {
                cur_tmax = fmaxf(cur_tmax, row_max_sc);
            }
        }
        const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));
        const __nv_bfloat162* v_b2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
        float vf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(v_b2[i]);
            vf[2 * i]     = f.x;
            vf[2 * i + 1] = f.y;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (vis[j]) {
                const float aj = alpha_j[j];
                const float pj = p_j[j];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(pj, vf[i], acc[j][i] * aj);
            }
        }
    }
    if (record_tile_max && cur_tile >= 0 && cur_tile < tile_max_stride && lane == 0) {
        m3tis_q35::atomic_max_f32(tile_max_out + (size_t)kh * (size_t)tile_max_stride + (size_t)cur_tile, cur_tmax);
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= nr) break;
        const size_t slot = ((size_t)(r0 + j) * nh_q + h) * total_splits + (split_offset + sp);
        if (lane == 0) {
            part_m[slot] = m_val[j];
            part_l[slot] = l_val[j];
        }
        float* po = part_o + slot * 256 + d0;
#pragma unroll
        for (int i = 0; i < 8; ++i) po[i] = acc[j][i];
    }
}

// 6c. Split-KV FlashDecoding Phase 2: log-sum-exp combine + sigmoid output gate -> BF16.
// Launch: grid(rows, nh_q, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_gqa_split_reduce_gated(
    const float* __restrict__ part_m,         // [rows, nh_q, splits]
    const float* __restrict__ part_l,         // [rows, nh_q, splits]
    const float* __restrict__ part_o,         // [rows, nh_q, splits, 256]
    const __nv_bfloat16* __restrict__ qg_raw, // [rows, qg_stride]
    __nv_bfloat16* __restrict__ out_bf16,     // [rows, nh_q, 256]
    int32_t rows,
    int32_t nh_q,
    int32_t splits,
    int32_t qg_stride
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (r >= rows || h >= nh_q) return;

    const size_t base = ((size_t)r * nh_q + h) * splits;
    float m_max = -1e30f;
    for (int s = 0; s < splits; ++s) {
        if (part_l[base + s] > 0.0f) {
            m_max = fmaxf(m_max, part_m[base + s]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float w = expf(part_m[base + s] - m_max);
            l_tot = fmaf(w, ls, l_tot);
            o_tot = fmaf(w, part_o[(base + s) * 256 + d], o_tot);
        }
    }
    const float attn_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    const float gate_v = __bfloat162float(qg_raw[(size_t)r * (size_t)qg_stride + (size_t)h * 512 + 256 + d]);
    out_bf16[((size_t)r * nh_q + h) * 256 + d] = __float2bfloat16_rn(attn_v * m3tis_q35::sigmoid_f32(gate_v));
}

// 6d. Ampere sm_86 BF16 Tensor Core FlashAttention-2 Causal GQA + Sigmoid Output Gate (`head_dim == 256`).
// Processes 16 query rows per CTA with 4 warps splitting D=256 (64 dims/warp) and 16-token KV tiles.
// Cuts 8K Full-Attention prefill compute & HBM traffic by ~8-10x vs scalar online softmax!
// Launch: grid((rows + 15) / 16, nh_q, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_qwen35_gqa_flash_tc_gated(
    const __nv_bfloat16* __restrict__ q,       // [rows, nh_q, 256]
    const __nv_bfloat16* __restrict__ qg_raw,  // [rows, nh_q, 512] (second half = gate)
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, nh_kv, 256]
    __nv_bfloat16* __restrict__ out_bf16,      // [rows, nh_q, 256]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t pos0,
    int32_t max_seq,
    float scale,
    int32_t kv_start_override,
    const float* __restrict__ init_m, // nullptr normally; [rows, nh_q] from tiered cold+sink
    const float* __restrict__ init_l, // nullptr normally; [rows, nh_q]
    const float* __restrict__ init_o, // nullptr normally; [rows, nh_q, 256]
    int32_t qg_stride
) {
    const int r0 = blockIdx.x * 16;
    const int h = blockIdx.y;
    if (r0 >= rows || h >= nh_q) return;
    const int q_rows = min(16, rows - r0);
    const int groups = nh_q / nh_kv;
    const int kh = h / groups;

    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7 (mma row group)
    const int t = lane & 3;      // 0..3 (mma col pair)
    const int c0 = warp * 64;    // 64 head dims owned by this warp

    __shared__ __nv_bfloat16 sh_k[16][256];
    __shared__ __nv_bfloat16 sh_v[16][264]; // +8 BF16 padding -> zero bank conflicts on transposed V loads
    __shared__ float sh_s_part[4][16][16];
    __shared__ __nv_bfloat16 sh_p[16][16];
    __shared__ float sh_alpha[16];
    __shared__ float sh_inv_l[16];

    // Load Q[r0..r0+16, h, 0..256] into sh_k -> register fragment q_frag[4][4]
    const int lc = (tid & 31) * 8; // 0, 8, ..., 248
    const int lr0 = tid >> 5;      // 0..3
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + lr0;
        if (rl < q_rows) {
            const __nv_bfloat16* qsrc = q + ((size_t)(r0 + rl) * nh_q + h) * 256 + lc;
            *reinterpret_cast<uint4*>(&sh_k[rl][lc]) = *reinterpret_cast<const uint4*>(qsrc);
        } else {
            *reinterpret_cast<uint4*>(&sh_k[rl][lc]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    uint32_t q_frag[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int k0 = c0 + ks * 16 + 2 * t;
        q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&sh_k[g][k0]);
        q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&sh_k[g + 8][k0]);
        q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&sh_k[g][k0 + 8]);
        q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&sh_k[g + 8][k0 + 8]);
    }
    __syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) o_acc[nt][c] = 0.0f;

    // 8 half-warps across 4 warps handle 16 query rows (2 query rows per half-warp)
    const int h_sub = lane >> 4;   // 0..1
    const int kk_lane = lane & 15; // 0..15 (KV index inside 16-token tile)
    const int qr0 = warp * 4 + h_sub * 2;
    float m_max[2] = {-1e30f, -1e30f};
    float l_sum[2] = {0.0f, 0.0f};

    if (init_m != nullptr && init_l != nullptr && init_o != nullptr) {
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int qr = qr0 + ri;
            if (qr < q_rows) {
                const size_t rh = (size_t)(r0 + qr) * nh_q + h;
                const float cl = init_l[rh];
                if (cl > 0.0f) {
                    m_max[ri] = init_m[rh];
                    l_sum[ri] = cl;
                }
            }
        }
        if (g < q_rows) {
            const float* row0 = init_o + ((size_t)(r0 + g) * nh_q + h) * 256 + c0;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int oc = nt * 8 + 2 * t;
                o_acc[nt][0] = row0[oc];
                o_acc[nt][1] = row0[oc + 1];
            }
        }
        if (g + 8 < q_rows) {
            const float* row1 = init_o + ((size_t)(r0 + g + 8) * nh_q + h) * 256 + c0;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int oc = nt * 8 + 2 * t;
                o_acc[nt][2] = row1[oc];
                o_acc[nt][3] = row1[oc + 1];
            }
        }
    }

    const int total_k = pos0 + r0 + q_rows;
    for (int kb = kv_start_override; kb < total_k; kb += 16) {
        // Cooperatively load K[kb..kb+16, kh, 0..256] and V[kb..kb+16, kh, 0..256]
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kk = i * 4 + lr0;
            const int kp = kb + kk;
            if (kp < total_k) {
                const size_t kv_off = ((size_t)(kp % max_seq) * nh_kv + kh) * 256 + lc;
                *reinterpret_cast<uint4*>(&sh_k[kk][lc]) = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
                *reinterpret_cast<uint4*>(&sh_v[kk][lc]) = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));
            } else {
                *reinterpret_cast<uint4*>(&sh_k[kk][lc]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_v[kk][lc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // QK^T partial across this warp's 64 dims -> [16, 16]
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = c0 + ks * 16 + 2 * t;
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sh_k[g][k0]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sh_k[g][k0 + 8]);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sh_k[g + 8][k0]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sh_k[g + 8][k0 + 8]);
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

        // Online softmax over 16 keys for 2 query rows per half-warp
        const int k_pos = kb + kk_lane;
        const uint32_t half_mask = (h_sub == 0) ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int qr = qr0 + ri;
            const bool valid = (qr < q_rows) && (k_pos <= pos0 + r0 + qr);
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

        // Rescale o_acc + PV matmul ([16, 16] x [16, 64] per warp)
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sh_p[g][2 * t]);
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sh_p[g + 8][2 * t]);
        const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&sh_p[g][8 + 2 * t]);
        const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&sh_p[g + 8][8 + 2 * t]);
        const float al0 = sh_alpha[g];
        const float al1 = sh_alpha[g + 8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= al0;
            o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1;
            o_acc[nt][3] *= al1;
            const int vc = c0 + nt * 8 + g;
            const uint16_t v0a = *reinterpret_cast<const uint16_t*>(&sh_v[2 * t][vc]);
            const uint16_t v0b = *reinterpret_cast<const uint16_t*>(&sh_v[2 * t + 1][vc]);
            const uint16_t v1a = *reinterpret_cast<const uint16_t*>(&sh_v[8 + 2 * t][vc]);
            const uint16_t v1b = *reinterpret_cast<const uint16_t*>(&sh_v[8 + 2 * t + 1][vc]);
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

    if (kk_lane == 0) {
        sh_inv_l[qr0]     = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
        sh_inv_l[qr0 + 1] = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    }
    __syncthreads();

    // Normalize by 1/l, apply sigmoid output gate from qg_raw[:, h, 256..512], store BF16
    if (g < q_rows) {
        const float il0 = sh_inv_l[g];
        const __nv_bfloat16* grow0 = qg_raw + (size_t)(r0 + g) * (size_t)qg_stride + (size_t)h * 512 + 256 + c0;
        __nv_bfloat16* orow0 = out_bf16 + ((size_t)(r0 + g) * nh_q + h) * 256 + c0;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int oc = nt * 8 + 2 * t;
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(grow0 + oc);
            const float2 gf = __bfloat1622float2(g2);
            const float y0 = (o_acc[nt][0] * il0) * m3tis_q35::sigmoid_f32(gf.x);
            const float y1 = (o_acc[nt][1] * il0) * m3tis_q35::sigmoid_f32(gf.y);
            *reinterpret_cast<__nv_bfloat162*>(orow0 + oc) = __floats2bfloat162_rn(y0, y1);
        }
    }
    if (g + 8 < q_rows) {
        const float il1 = sh_inv_l[g + 8];
        const __nv_bfloat16* grow1 = qg_raw + (size_t)(r0 + g + 8) * (size_t)qg_stride + (size_t)h * 512 + 256 + c0;
        __nv_bfloat16* orow1 = out_bf16 + ((size_t)(r0 + g + 8) * nh_q + h) * 256 + c0;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int oc = nt * 8 + 2 * t;
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(grow1 + oc);
            const float2 gf = __bfloat1622float2(g2);
            const float y0 = (o_acc[nt][2] * il1) * m3tis_q35::sigmoid_f32(gf.x);
            const float y1 = (o_acc[nt][3] * il1) * m3tis_q35::sigmoid_f32(gf.y);
            *reinterpret_cast<__nv_bfloat162*>(orow1 + oc) = __floats2bfloat162_rn(y0, y1);
        }
    }
}

// 7. FP32 Softmax + Top-K + Renormalize Router (supports E <= 1024, e.g. 256 for 35B/122B, 512 for 397B).
// Launch: grid(rows, 1, 1), block(256, 1, 1)
// Mask structurally pruned experts (`live_mask[e] == 0`) to `-INFINITY` in `logits[rows, stride]`
// before softmax/top-k routing. Only launched when a REAP-pruned pack is loaded.
__global__ void m3tis_qwen35_mask_router_logits(
    float* __restrict__ logits,
    const uint8_t* __restrict__ live_mask,
    int32_t rows,
    int32_t stride,
    int32_t E
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    float* lr = logits + (size_t)r * (size_t)stride;
    const float neg_inf = -__int_as_float(0x7f800000);
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        if (live_mask[e] == 0) lr[e] = neg_inf;
    }
}

__global__ void m3tis_qwen35_softmax_topk(
    const float* __restrict__ logits, // [rows, E]
    int32_t* __restrict__ out_picks,  // [rows, top_k]
    float* __restrict__ out_wts,      // [rows, top_k]
    int32_t rows,
    int32_t E,
    int32_t top_k,
    const int32_t* __restrict__ miss_map, // optional [E] -> slot (< 0: not resident), rows == 1 only
    uint32_t* __restrict__ missing,       // bit k set when pick k has no slot
    int32_t norm_k                        // 0 or top_k = standard renorm; >0 = token_alpha denominator top-norm_k mass
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    m3tis_q35::softmax_topk_row<false>(
        logits + (size_t)r * E, r, E, top_k, norm_k, out_picks, out_wts, miss_map, missing);
}

// 7a1. Qwen4 decode router for one row: the 2,560 x 512 FP16 projection and softmax top-10 in one
// launch, bit-identical to q4_linear_k2560 + m3tis_qwen35_softmax_topk with `map`. Each warp computes
// one logit as q4_linear_k2560 does (same loads, fmaf chain and shfl_down sum). The last of the 64
// blocks to finish resets `counter` (zero before the first launch) and runs the softmax with the same
// arithmetic, staging the expert map in shared memory while the logits load. With `row`, warp 0 also
// does what q4_publish_routes does with `missing` and the groups.
// Launch: grid(64, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen4_route_one(
    const float* __restrict__ x, const half* __restrict__ w, float* logits, int32_t* __restrict__ out_picks,
    float* __restrict__ out_wts, const int32_t* __restrict__ map, uint32_t* __restrict__ missing,
    uint32_t* counter, unsigned* row, int* mapped, int* uids, int* count, int* members,
    const uint8_t* __restrict__ live_mask) {
    constexpr int K = 2560;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, o = blockIdx.x * 8 + warp;
    const half* wrow = w + size_t(o) * K;
    half weights[K / 32];
    #pragma unroll
    for (int j = 0; j < K / 32; ++j)
        weights[j] = __ldcs(wrow + lane + 32 * j);
    float v = 0;
    #pragma unroll
    for (int j = 0; j < K / 32; ++j)
        v = fmaf(x[lane + 32 * j], __half2float(weights[j]), v);
    for (int s = 16; s; s >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, s);
    if (!lane) logits[o] = (live_mask && live_mask[o] == 0) ? -__int_as_float(0x7f800000) : v;
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    if (tid == 0) *counter = 0;
    __threadfence();

    // The m3tis_qwen35_softmax_topk body with each thread's two logits held in registers.
    __shared__ float probs[512];
    __shared__ int smap[512];
    __shared__ float smem_v[8];
    __shared__ float smem_max, smem_inv;
    const float l0 = __ldcg(logits + tid), l1 = __ldcg(logits + tid + 256);
    const bool m0 = isinf(l0) && l0 < 0.0f;
    const bool m1 = isinf(l1) && l1 < 0.0f;
    smap[tid] = map[tid];
    smap[tid + 256] = map[tid + 256];
    float local_max = fmaxf(fmaxf(-1e30f, l0), l1);
    local_max = m3tis_q35::warp_max(local_max);
    if (lane == 0) smem_v[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? smem_v[lane] : -1e30f;
        m = m3tis_q35::warp_max(m);
        if (lane == 0) smem_max = m;
    }
    __syncthreads();
    const float max_v = smem_max;
    const float p0 = m0 ? 0.0f : expf(l0 - max_v), p1 = m1 ? 0.0f : expf(l1 - max_v);
    float local_sum = 0.0f;
    local_sum += p0;
    local_sum += p1;
    local_sum = m3tis_q35::warp_sum(local_sum);
    if (lane == 0) smem_v[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? smem_v[lane] : 0.0f;
        s = m3tis_q35::warp_sum(s);
        if (lane == 0) smem_inv = 1.0f / fmaxf(s, 1e-30f);
    }
    __syncthreads();
    const float q0 = m0 ? -2.0f : (p0 * smem_inv), q1 = m1 ? -2.0f : (p1 * smem_inv);
    probs[tid] = q0;
    probs[tid + 256] = q1;
    int e;
    if (__syncthreads_and(isfinite(q0) && isfinite(q1))) {
        const auto key = m3tis_q35::sort_keys_512(q0, q1);
        if (warp) return;
        e = m3tis_q35::store_top10(key, probs, out_picks, out_wts);
    } else {
        // Nonfinite probabilities: the general router's tie order, as m3tis_qwen35_softmax_topk.
        m3tis_q35::softmax_topk_row<true>(logits, 0, 512, 10, 0, out_picks, out_wts, nullptr, nullptr);
        __syncthreads();
        if (warp) return;
        e = lane < 10 ? out_picks[lane] : 0;
    }
    const int slot = lane < 10 ? smap[e] : -1;
    const unsigned misses = __ballot_sync(0xffffffffu, lane < 10 && slot < 0);
    if (lane == 0 && missing) *missing = misses;
    if (mapped) q4_record_singleton_groups(lane, slot, slot >= 0, mapped, uids, count, members);
    if (!row) return;
    int ids[10];
    #pragma unroll
    for (int i = 0; i < 10; ++i) ids[i] = __shfl_sync(0xffffffffu, e, i);
    if (!lane)
        q4_release_routes(row, make_uint4(ids[0], ids[1], ids[2], ids[3]), make_uint4(ids[4], ids[5], ids[6], ids[7]),
                          make_uint2(ids[8], ids[9]), misses);
}

// 7a1b. Qwen4-35B-A3B decode router for one row: 2,048 x 256 FP16 projection + softmax top-8
// in one launch, bit-identical to q4_linear_k2048 + m3tis_qwen35_softmax_topk. Records singleton
// groups directly when `mapped != nullptr` (enabling zero-sync 100%-VRAM decode with `row == nullptr`),
// and publishes routes to the host when `row != nullptr`.
// Launch: grid(32, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen4_route_one_e256(
    const float* __restrict__ x, const half* __restrict__ w, float* logits, int32_t* __restrict__ out_picks,
    float* __restrict__ out_wts, const int32_t* __restrict__ map, uint32_t* __restrict__ missing,
    uint32_t* counter, unsigned* row, int* mapped, int* uids, int* count, int* members,
    const uint8_t* __restrict__ live_mask) {
    constexpr int K = 2048;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, o = blockIdx.x * 8 + warp;
    const half* wrow = w + size_t(o) * K;
    half weights[K / 32];
    #pragma unroll
    for (int j = 0; j < K / 32; ++j)
        weights[j] = __ldcs(wrow + lane + 32 * j);
    float v = 0;
    #pragma unroll
    for (int j = 0; j < K / 32; ++j)
        v = fmaf(x[lane + 32 * j], __half2float(weights[j]), v);
    for (int s = 16; s; s >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, s);
    if (!lane) logits[o] = (live_mask && live_mask[o] == 0) ? -__int_as_float(0x7f800000) : v;
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    if (tid == 0) *counter = 0;
    __threadfence();

    __shared__ float probs[256];
    __shared__ int smap[256];
    __shared__ float smem_v[8];
    __shared__ float smem_max, smem_inv;
    const float l0 = __ldcg(logits + tid);
    const bool m0 = isinf(l0) && l0 < 0.0f;
    smap[tid] = map[tid];
    float local_max = m3tis_q35::warp_max(fmaxf(-1e30f, l0));
    if (lane == 0) smem_v[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? smem_v[lane] : -1e30f;
        m = m3tis_q35::warp_max(m);
        if (lane == 0) smem_max = m;
    }
    __syncthreads();
    const float p0 = m0 ? 0.0f : expf(l0 - smem_max);
    float local_sum = m3tis_q35::warp_sum(p0);
    if (lane == 0) smem_v[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? smem_v[lane] : 0.0f;
        s = m3tis_q35::warp_sum(s);
        if (lane == 0) smem_inv = 1.0f / fmaxf(s, 1e-30f);
    }
    __syncthreads();
    const float q0 = m0 ? -2.0f : (p0 * smem_inv);
    probs[tid] = q0;
    int e;
    if (__syncthreads_and(isfinite(q0))) {
        const auto key = m3tis_q35::sort_keys_256(q0);
        if (warp) return;
        e = m3tis_q35::store_top8(key, probs, out_picks, out_wts);
    } else {
        m3tis_q35::softmax_topk_row<true>(logits, 0, 256, 8, 0, out_picks, out_wts, nullptr, nullptr);
        __syncthreads();
        if (warp) return;
        e = lane < 8 ? out_picks[lane] : 0;
    }
    const int slot = lane < 8 ? smap[e] : -1;
    const unsigned misses = __ballot_sync(0xffffffffu, lane < 8 && slot < 0);
    if (lane == 0 && missing) *missing = misses;
    if (mapped) q4_record_singleton_groups<8>(lane, slot, slot >= 0, mapped, uids, count, members);
    if (!row) return;
    int ids[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) ids[i] = __shfl_sync(0xffffffffu, e, i);
    if (!lane)
        q4_release_routes(row, make_uint4(ids[0], ids[1], ids[2], ids[3]), make_uint4(ids[4], ids[5], ids[6], ids[7]),
                          make_uint2(0, 0), misses);
}

// 7a2. Fused 1-CTA Softmax Top-K + VRAM Remap + O(P) EXL3 Grouper (+ optional stacked shared-gate split).
// Replaces 3 separate launches (`softmax_topk` + `remap_i32` + `exl3_group`) with one ~2.5 us launch
// when all experts are VRAM-resident (`rows <= 16`, `E <= 512`, `top_k <= 16`, `rows * top_k <= 256`).
// Launch: grid(1, 1, 1), block(rows * 32, 1, 1)
__global__ void __launch_bounds__(512) m3tis_qwen35_route_remap_group(
    const float* __restrict__ logits,      // [rows, logits_stride] (first E cols = router, optional col E = shared gate)
    int32_t logits_stride,
    const int32_t* __restrict__ layer_map, // [E] -> VRAM slot in [0, vram_slots)
    int32_t* __restrict__ out_mapped,      // [rows, top_k]
    float* __restrict__ out_wts,           // [rows, top_k]
    int32_t* __restrict__ out_uids,        // [rows * top_k]
    int32_t* __restrict__ out_ucount,      // [1]
    int32_t* __restrict__ out_members,     // [rows * top_k, rows]
    float* __restrict__ out_sh_gate,       // nullable [rows] (if non-null, writes logits[r, E])
    int32_t rows,
    int32_t E,
    int32_t top_k,
    int32_t vram_slots,
    int32_t norm_k
) {
    __shared__ int32_t sh_pick[256];
    __shared__ int32_t warp_tot[16];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int r = tid >> 5;
    if (r >= rows) return;

    const float* lr = logits + (size_t)r * (size_t)logits_stride;
    if (out_sh_gate != nullptr && lane == 0) {
        out_sh_gate[r] = lr[E];
    }

    const int n_it = (E + 31) >> 5;
    float p[16];
    float local_max = -1e30f;
    if (E <= 256) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = (i << 5) + lane;
            const float v = (e < E) ? lr[e] : -1e30f;
            p[i] = v;
            local_max = fmaxf(local_max, v);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < n_it) {
                const int e = (i << 5) + lane;
                const float v = (e < E) ? lr[e] : -1e30f;
                p[i] = v;
                local_max = fmaxf(local_max, v);
            } else {
                p[i] = -1e30f;
            }
        }
    }
    const float max_v = m3tis_q35::warp_max(local_max);

    float local_sum = 0.0f;
    if (E <= 256) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = (i << 5) + lane;
            const bool alive = (e < E) && !(isinf(p[i]) && p[i] < 0.0f);
            const float ex = alive ? __expf(p[i] - max_v) : 0.0f;
            p[i] = alive ? ex : -2.0f;
            local_sum += ex;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < n_it) {
                const int e = (i << 5) + lane;
                const bool alive = (e < E) && !(isinf(p[i]) && p[i] < 0.0f);
                const float ex = alive ? __expf(p[i] - max_v) : 0.0f;
                p[i] = alive ? ex : -2.0f;
                local_sum += ex;
            } else {
                p[i] = -2.0f;
            }
        }
    }
    const float inv_sum = 1.0f / fmaxf(m3tis_q35::warp_sum(local_sum), 1e-30f);
    if (E <= 256) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (((i << 5) + lane) < E && p[i] >= 0.0f) p[i] *= inv_sum;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < n_it && ((i << 5) + lane) < E && p[i] >= 0.0f) p[i] *= inv_sum;
        }
    }

    const int32_t eff_norm_k = (norm_k > 0) ? min(norm_k, E) : top_k;
    const int32_t n_pick = max(top_k, eff_norm_k);
    int32_t my_e = -1;
    float my_v = 0.0f;
    float w_sum = 0.0f;
    for (int k = 0; k < n_pick; ++k) {
        float best_v = -1.0f;
        int32_t best_i = -1;
        if (E <= 256) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = (i << 5) + lane;
                const float v = p[i];
                if (e < E && (v > best_v || (v == best_v && (best_i < 0 || e < best_i)))) {
                    best_v = v;
                    best_i = e;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i < n_it) {
                    const int e = (i << 5) + lane;
                    const float v = p[i];
                    if (e < E && (v > best_v || (v == best_v && (best_i < 0 || e < best_i)))) {
                        best_v = v;
                        best_i = e;
                    }
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (best_i < 0) {
            int32_t fb_i = E;
            if (E <= 256) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int e = (i << 5) + lane;
                    if (e < E && !(p[i] == -2.0f) && e < fb_i) fb_i = e;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i < n_it) {
                        const int e = (i << 5) + lane;
                        if (e < E && !(p[i] == -2.0f) && e < fb_i) fb_i = e;
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                fb_i = min(fb_i, __shfl_xor_sync(0xffffffffu, fb_i, off));
            }
            if (fb_i < E) {
                best_i = fb_i;
                best_v = 0.0f;
            }
        }
        if (best_i >= 0 && (best_i & 31) == lane) {
            const int bi = best_i >> 5;
            if (E <= 256) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i == bi) p[i] = -2.0f;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i == bi) p[i] = -2.0f;
                }
            }
        }
        if (k < top_k && lane == k) {
            my_e = best_i;
            my_v = (best_i >= 0) ? best_v : 0.0f;
        }
        if (k < eff_norm_k && best_i >= 0) w_sum += best_v;
    }

    if (lane < top_k) {
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        int32_t mapped = (my_e >= 0 && my_e < E) ? layer_map[my_e] : vram_slots;
        if (mapped < 0 || mapped >= vram_slots) mapped = vram_slots;
        const int idx = r * top_k + lane;
        out_mapped[idx] = mapped;
        out_wts[idx] = my_v * inv_w;
        sh_pick[idx] = mapped;
    }
    __syncthreads();

    // O(P) parallel deduplication directly into EXL3 grouper scratch (`rows * top_k <= rows * 32`)
    const int n = rows * top_k;
    const int32_t e = (tid < n) ? sh_pick[tid] : -1;
    int is_first = (tid < n && e >= 0 && e < vram_slots) ? 1 : 0;
    if (is_first) {
        for (int j = 0; j < tid; ++j) {
            if (sh_pick[j] == e) {
                is_first = 0;
                break;
            }
        }
    }
    const unsigned mask = __ballot_sync(0xffffffffu, is_first);
    const int w_cnt = __popc(mask);
    const int l_off = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) warp_tot[r] = w_cnt;
    __syncthreads();

    if (r == 0) {
        const int v = (lane < rows) ? warp_tot[lane] : 0;
        int s = v;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        if (lane < rows) warp_tot[lane] = s - v;
        if (lane == rows - 1) out_ucount[0] = s;
    }
    __syncthreads();

    if (is_first) {
        const int place = warp_tot[r] + l_off;
        out_uids[place] = e;
        int cnt = 0;
        for (int j = tid; j < n && cnt < rows; ++j) {
            if (sh_pick[j] == e) {
                out_members[place * rows + cnt++] = (j / top_k) * 32 + (j % top_k);
            }
        }
        for (; cnt < rows; ++cnt) out_members[place * rows + cnt] = -1;
    }
}

// 7b. Residency-Biased + Optional DynTopK FP32 Softmax Top-K Router (decode/verify only, E <= 1024).
// - Primary ranks `0..strict_k-1` NEVER apply any residency bonus (100% exact top primary experts!).
// - Tail ranks `strict_k..top_k-1` multiply candidate softmax probabilities by:
//     * `1.0 + residency_bias * 36.0` for Tier-1 VRAM residents (`layer_map[e] >= 0`)
//     * `1.0 + residency_bias * 16.0` for Tier-2 RAM residents (`layer_map[e] == -2`)
//   (scale-invariant in logit space, so near-zero irrelevant VRAM experts can never hijack strong RAM experts).
// - Final output weights ALWAYS use the true unbiased softmax probabilities `probs[chosen]`!
// - Optional `dyn_topk_mass > 0.0` drops low-mass tail picks beyond `dyn_topk_min_k` once cumulative weight
//   reaches `dyn_topk_mass * topk_sum`, writing `pick = -1, wt = 0.0` and renormalizing kept weights to 1.0.
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_softmax_topk_biased(
    const float* __restrict__ logits,    // [rows, E]
    const int32_t* __restrict__ layer_map, // [E] (>=0 VRAM, -2 RAM, -1 cold), nullable
    int32_t* __restrict__ out_picks,     // [rows, top_k]
    float* __restrict__ out_wts,         // [rows, top_k]
    int32_t rows,
    int32_t E,
    int32_t top_k,
    float residency_bias,
    int32_t strict_k,
    float dyn_topk_mass,
    int32_t dyn_topk_min_k,
    int32_t norm_k
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float probs[1024];
    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ float smem_max;
    __shared__ float smem_inv;

    const float* lr = logits + (size_t)r * E;
    float local_max = -1e30f;
    for (int e = tid; e < E; e += 256) {
        local_max = fmaxf(local_max, lr[e]);
    }
    local_max = m3tis_q35::warp_max(local_max);
    if (lane == 0) smem_v[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? smem_v[lane] : -1e30f;
        m = m3tis_q35::warp_max(m);
        if (lane == 0) smem_max = m;
    }
    __syncthreads();
    const float max_v = smem_max;

    float local_sum = 0.0f;
    for (int e = tid; e < E; e += 256) {
        const float lg = lr[e];
        if (isinf(lg) && lg < 0.0f) {
            probs[e] = -2.0f;
        } else {
            const float p = expf(lg - max_v);
            probs[e] = p;
            local_sum += p;
        }
    }
    local_sum = m3tis_q35::warp_sum(local_sum);
    if (lane == 0) smem_v[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? smem_v[lane] : 0.0f;
        s = m3tis_q35::warp_sum(s);
        if (lane == 0) smem_inv = 1.0f / fmaxf(s, 1e-30f);
    }
    __syncthreads();
    const float inv_sum = smem_inv;
    for (int e = tid; e < E; e += 256) {
        if (probs[e] >= 0.0f) probs[e] *= inv_sum;
    }
    __syncthreads();

    const bool has_rb = (layer_map != nullptr && residency_bias > 0.0f);
    const float vram_mult = 1.0f + residency_bias * 36.0f;
    const float ram_mult = 1.0f + residency_bias * 16.0f;

    __shared__ int32_t chosen_idx[32];
    __shared__ float chosen_val[32];
    __shared__ float sh_ub_mass;
    const int32_t eff_norm_k = (norm_k > 0) ? min(norm_k, E) : 0;
    if (eff_norm_k > 0) {
        for (int k = 0; k < eff_norm_k; ++k) {
            float best_v = -1.0f;
            int32_t best_i = -1;
            for (int e = tid; e < E; e += 256) {
                const float p = probs[e];
                if (p > best_v || (p == best_v && (best_i < 0 || e < best_i))) {
                    best_v = p;
                    best_i = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                smem_v[warp] = best_v;
                smem_i[warp] = best_i;
            }
            __syncthreads();
            if (tid == 0) {
                float gv = -1.0f;
                int32_t gi = -1;
                for (int w = 0; w < 8; ++w) {
                    if (smem_i[w] >= 0 && (smem_v[w] > gv || (smem_v[w] == gv && (gi < 0 || smem_i[w] < gi)))) {
                        gv = smem_v[w];
                        gi = smem_i[w];
                    }
                }
                if (gi >= 0) {
                    chosen_idx[k] = gi;
                    chosen_val[k] = probs[gi];
                    probs[gi] = -2.0f;
                } else {
                    chosen_idx[k] = -1;
                    chosen_val[k] = 0.0f;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            float ub = 0.0f;
            for (int k = 0; k < eff_norm_k; ++k) {
                if (chosen_idx[k] >= 0) {
                    ub += chosen_val[k];
                    probs[chosen_idx[k]] = chosen_val[k];
                }
            }
            sh_ub_mass = ub;
        }
        __syncthreads();
    }
    for (int k = 0; k < top_k; ++k) {
        const bool apply_rb = has_rb && (k >= strict_k);
        float best_v = -1.0f;
        int32_t best_i = -1;
        for (int e = tid; e < E; e += 256) {
            const float p = probs[e];
            float score = p;
            if (apply_rb && p > 0.0f) {
                const int32_t slot = layer_map[e];
                if (slot >= 0) score = p * vram_mult;
                else if (slot == -2) score = p * ram_mult;
            }
            if (score > best_v || (score == best_v && (best_i < 0 || e < best_i))) {
                best_v = score;
                best_i = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            smem_v[warp] = best_v;
            smem_i[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -1.0f;
            int32_t gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (smem_i[w] >= 0 && (smem_v[w] > gv || (smem_v[w] == gv && (gi < 0 || smem_i[w] < gi)))) {
                    gv = smem_v[w];
                    gi = smem_i[w];
                }
            }
            if (gi >= 0) {
                chosen_idx[k] = gi;
                chosen_val[k] = probs[gi]; // ALWAYS use true unbiased softmax probability!
                probs[gi] = -2.0f;
            } else {
                int32_t fb = 0;
                for (int e = 0; e < E; ++e) {
                    if (!(probs[e] == -2.0f)) {
                        fb = e;
                        probs[e] = -2.0f;
                        break;
                    }
                }
                chosen_idx[k] = fb;
                chosen_val[k] = 0.0f;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float full_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) full_sum += chosen_val[k];

        int kept = top_k;
        float kept_sum = full_sum;
        if (dyn_topk_mass > 0.0f && dyn_topk_mass < 1.0f && full_sum > 0.0f) {
            const int min_k = max(1, min(dyn_topk_min_k, top_k));
            const float thresh = dyn_topk_mass * full_sum;
            float cum = 0.0f;
            kept = 0;
            for (int k = 0; k < top_k; ++k) {
                cum += chosen_val[k];
                kept = k + 1;
                if (kept >= min_k && cum >= thresh) break;
            }
            kept_sum = cum;
        }

        const float denom = (eff_norm_k > 0) ? sh_ub_mass : kept_sum;
        const float inv_w = (denom > 0.0f) ? (1.0f / denom) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            if (k < kept) {
                out_picks[(size_t)r * top_k + k] = chosen_idx[k];
                out_wts[(size_t)r * top_k + k] = chosen_val[k] * inv_w;
            } else {
                out_picks[(size_t)r * top_k + k] = -1;
                out_wts[(size_t)r * top_k + k] = 0.0f;
            }
        }
    }
}

// 8. Fused MoE residual add: x_f32[r, d] += routed_f32[r, d] + sigmoid(gate_logit[r]) * shared_f32[r, d].
// Launch: grid((rows * D + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_moe_residual_add(
    float* __restrict__ x_f32,
    const float* __restrict__ routed_f32,
    const float* __restrict__ shared_f32,
    const float* __restrict__ shared_gate_logit, // [rows]
    int32_t rows,
    int32_t D
) {
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t total = (size_t)rows * (size_t)D;
    if (idx >= total) return;
    const int r = (int)(idx / D);
    const float g = m3tis_q35::sigmoid_f32(shared_gate_logit[r]);
    x_f32[idx] += routed_f32[idx] + g * shared_f32[idx];
}

// 8b. Shared-only gated residual add (used in macro-batch prefill Phase A before routed scatter-add):
// x_f32[r, d] += sigmoid(gate_logit[r]) * shared_f32[r, d].
// Launch: grid((rows * D + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_shared_residual_add(
    float* __restrict__ x_f32,
    const float* __restrict__ shared_f32,
    const float* __restrict__ shared_gate_logit, // [rows]
    int32_t rows,
    int32_t D
) {
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t total = (size_t)rows * (size_t)D;
    if (idx >= total) return;
    const int r = (int)(idx / D);
    const float g = m3tis_q35::sigmoid_f32(shared_gate_logit[r]);
    x_f32[idx] += g * shared_f32[idx];
}

// 9. Simple elementwise residual add & f32 <-> bf16 conversions.
__global__ void m3tis_qwen35_residual_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int64_t n
) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void m3tis_qwen35_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t n
) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void m3tis_qwen35_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int64_t n
) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// Copy target layer FP32 hidden state `x_f32[rows, D]` into concatenated BF16 tap slice
// `taps_bf16[r * (n_taps * D) + tap_slot * D + d]` for DFlash / DFlash2 context conditioning.
__global__ void m3tis_qwen35_copy_tap_f32_to_bf16(
    const float* __restrict__ x_f32,
    __nv_bfloat16* __restrict__ taps_bf16,
    int32_t rows,
    int32_t D,
    int32_t n_taps,
    int32_t tap_slot
) {
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t total = (size_t)rows * (size_t)D;
    if (idx >= total) return;
    const int r = (int)(idx / D);
    const int d = (int)(idx % D);
    taps_bf16[(size_t)r * (size_t)(n_taps * D) + (size_t)tap_slot * (size_t)D + d] =
        __float2bfloat16_rn(x_f32[idx]);
}

// 10. Two-stage exact greedy FP32 argmax (`logits[rows, vocab]` -> `out_argmax[rows]`).
// Matches CPU left-to-right `if v > best_v` (lowest index wins on exact tie).
// Stage 1: grid(32, rows, 1), block(256, 1, 1) -> writes 32 partial (val, idx) per row.
__global__ void __launch_bounds__(256) m3tis_qwen35_argmax_part_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_val,   // [rows, 32]
    int32_t* __restrict__ part_idx, // [rows, 32]
    int32_t rows,
    int32_t vocab
) {
    const int b = blockIdx.x; // 0..31
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* row = logits + (size_t)r * (size_t)vocab;
    float best_v = -__int_as_float(0x7f800000); // -INFINITY
    int32_t best_i = vocab;
    for (int i = b * 256 + tid; i < vocab; i += 32 * 256) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sm_v[lane] : -__int_as_float(0x7f800000);
        int32_t bi = (lane < 8) ? sm_i[lane] : vocab;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            part_val[(size_t)r * 32 + b] = bv;
            part_idx[(size_t)r * 32 + b] = bi;
        }
    }
}

// Stage 2: grid(rows, 1, 1), block(32, 1, 1) -> reduces 32 partial pairs per row -> out_argmax[rows].
__global__ void __launch_bounds__(32) m3tis_qwen35_argmax_reduce_f32(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ out_argmax,
    int32_t rows,
    int32_t vocab
) {
    const int r = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    if (r >= rows) return;
    float bv = part_val[(size_t)r * 32 + lane];
    int32_t bi = part_idx[(size_t)r * 32 + lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        // The CPU scan starts with winner zero and only accepts a strictly larger score.
        out_argmax[r] = (bi < vocab && bv > -__int_as_float(0x7f800000)) ? bi : 0;
    }
}

// Bitwise IEEE classification helpers (immune to --use_fast_math folding).
__device__ __forceinline__ bool m3tis_is_nan_f32(float x) {
    const uint32_t u = __float_as_uint(x);
    return ((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u);
}

__device__ __forceinline__ bool m3tis_is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ float m3tis_safe_exp_neg(float d) {
    if (d >= 0.0f) return 1.0f;
    if (d < -103.97f) return 0.0f;
    return __expf(d);
}

__device__ __forceinline__ void m3tis_argmax_prob_merge(
    float& av, int32_t& ai, float& as,
    float bv, int32_t bi, float bs
) {
    if (m3tis_is_nan_f32(bv)) return;
    if (bv > av) {
        if (m3tis_is_finite_f32(av) && m3tis_is_finite_f32(bv)) {
            as = as * m3tis_safe_exp_neg(av - bv) + bs;
        } else {
            as = bs;
        }
        av = bv;
        ai = bi;
    } else if (bv == av) {
        if (bi < ai) ai = bi;
        as += bs;
    } else if (m3tis_is_finite_f32(av) && m3tis_is_finite_f32(bv)) {
        as += bs * m3tis_safe_exp_neg(bv - av);
    }
}

// 10a. Single-pass two-stage exact FP32 argmax + top-1 softmax probability `p_max`.
// Matches `m3tis_qwen35_argmax_part_f32`/`reduce_f32` lowest-ID tie-break identically, and packs
// `{int32 id, float p_max}` into one 8-byte word per row (`id` in low 32 bits, `p_max` in high 32).
// Stage 1: grid(32, rows, 1), block(256, 1, 1).
__global__ void __launch_bounds__(256) m3tis_qwen35_argmax_prob_part_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_val,   // [rows, 32]
    int32_t* __restrict__ part_idx, // [rows, 32]
    float* __restrict__ part_sum,   // [rows, 32]
    int32_t rows,
    int32_t vocab
) {
    const int b = blockIdx.x; // 0..31
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* row = logits + (size_t)r * (size_t)vocab;
    float best_v = -__int_as_float(0x7f800000); // -INFINITY
    int32_t best_i = vocab;
    float sum_exp = 0.0f;
    for (int i = b * 256 + tid; i < vocab; i += 32 * 256) {
        const float v = row[i];
        if (m3tis_is_nan_f32(v)) continue;
        if (v > best_v) {
            if (m3tis_is_finite_f32(best_v) && m3tis_is_finite_f32(v)) {
                sum_exp = sum_exp * m3tis_safe_exp_neg(best_v - v) + 1.0f;
            } else {
                sum_exp = 1.0f;
            }
            best_v = v;
            best_i = i;
        } else if (v == best_v) {
            if (i < best_i) best_i = i;
            sum_exp += 1.0f;
        } else if (m3tis_is_finite_f32(best_v) && m3tis_is_finite_f32(v)) {
            sum_exp += m3tis_safe_exp_neg(v - best_v);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        const float os = __shfl_xor_sync(0xffffffffu, sum_exp, off);
        m3tis_argmax_prob_merge(best_v, best_i, sum_exp, ov, oi, os);
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ float sm_s[8];
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_i[warp] = best_i;
        sm_s[warp] = sum_exp;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sm_v[lane] : -__int_as_float(0x7f800000);
        int32_t bi = (lane < 8) ? sm_i[lane] : vocab;
        float bs = (lane < 8) ? sm_s[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const float os = __shfl_xor_sync(0xffffffffu, bs, off);
            m3tis_argmax_prob_merge(bv, bi, bs, ov, oi, os);
        }
        if (lane == 0) {
            const size_t dst = (size_t)r * 32 + b;
            part_val[dst] = bv;
            part_idx[dst] = bi;
            part_sum[dst] = bs;
        }
    }
}

// Stage 2: grid(rows, 1, 1), block(32, 1, 1) -> writes packed `{int32 id, float p_max}` per row.
__global__ void __launch_bounds__(32) m3tis_qwen35_argmax_prob_reduce_f32(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    const float* __restrict__ part_sum,
    uint64_t* __restrict__ out_pair,
    int32_t rows,
    int32_t vocab
) {
    const int r = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    if (r >= rows) return;
    const size_t src = (size_t)r * 32 + lane;
    float bv = part_val[src];
    int32_t bi = part_idx[src];
    float bs = part_sum[src];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        const float os = __shfl_xor_sync(0xffffffffu, bs, off);
        m3tis_argmax_prob_merge(bv, bi, bs, ov, oi, os);
    }
    if (lane == 0) {
        const float neg_inf = -__int_as_float(0x7f800000);
        const bool valid = (bi < vocab) && (bv > neg_inf);
        const int32_t out_id = valid ? bi : 0;
        float p_max = 0.0f;
        if (valid && m3tis_is_finite_f32(bs)) {
            const float denom = fmaxf(bs, 1.0f);
            const float inv = __fdividef(1.0f, denom);
            if (m3tis_is_finite_f32(inv) && inv > 0.0f && inv <= 1.0f) {
                p_max = inv;
            }
        }
        out_pair[r] = (uint64_t)uint32_t(out_id) | ((uint64_t)__float_as_uint(p_max) << 32);
    }
}

// 10b. Suppress a single token column (`mask_id`) to -INFINITY across `rows` rows of FP32 logits.
// Launch: grid((rows + 31) / 32, 1, 1), block(32, 1, 1)
__global__ void m3tis_qwen35_solospec_mask_logit_f32(
    float* __restrict__ logits,
    int32_t rows,
    int32_t vocab,
    int32_t mask_id
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || mask_id < 0 || mask_id >= vocab) return;
    logits[(size_t)r * (size_t)vocab + (size_t)mask_id] = -__int_as_float(0x7f800000);
}

// 10c. Exact GPU top-8 + softmax Prediction Carry kernel for SoloSpec (`carry_rows <= 30`).
// Extracts top-8 finite non-`mask_id` logits from `logits[row_offset + r, :]`, breaks exact ties
// by lowest token ID, and writes softmax-normalized `(out_ids[r, 8], out_wts[r, 8])`.
// Launch: grid(carry_rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_solospec_carry_topk8_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_wts,
    int32_t carry_rows,
    int32_t row_offset,
    int32_t vocab,
    int32_t mask_id,
    const int32_t* __restrict__ src_rows
) {
    const int r = blockIdx.x;
    if (r >= carry_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float neg_inf = -__int_as_float(0x7f800000);

    float tv[8];
    int32_t ti[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        tv[k] = neg_inf;
        ti[k] = vocab;
    }

    const int32_t src_r = (src_rows != nullptr) ? src_rows[r] : (row_offset + r);
    const float* row = logits + (size_t)src_r * (size_t)vocab;
    for (int i = tid; i < vocab; i += 256) {
        if (i == mask_id) continue;
        const float v = row[i];
        if (!isfinite(v)) continue;
        if (v > tv[7] || (v == tv[7] && i < ti[7])) {
            int pos = 7;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && i < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t sm_t[8];
    __shared__ int32_t win_tid;

    float global_v[8];
    int32_t global_i[8];
    int head = 0;

    for (int p = 0; p < 8; ++p) {
        float cv = (head < 8) ? tv[head] : neg_inf;
        int32_t ci = (head < 8) ? ti[head] : vocab;
        int32_t ct = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
            const int32_t ot = __shfl_xor_sync(0xffffffffu, ct, off);
            if (ov > cv || (ov == cv && oi < ci)) {
                cv = ov;
                ci = oi;
                ct = ot;
            }
        }
        if (lane == 0) {
            sm_v[warp] = cv;
            sm_i[warp] = ci;
            sm_t[warp] = ct;
        }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < 8) ? sm_v[lane] : neg_inf;
            int32_t bi = (lane < 8) ? sm_i[lane] : vocab;
            int32_t bt = (lane < 8) ? sm_t[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bt = ot;
                }
            }
            if (lane == 0) {
                global_v[p] = bv;
                global_i[p] = bi;
                win_tid = bt;
            }
        }
        __syncthreads();
        if (tid == win_tid && head < 8) {
            head += 1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float max_v = global_v[0];
        if (global_i[0] >= vocab || !isfinite(max_v)) {
            out_ids[(size_t)r * 8 + 0] = mask_id;
            out_wts[(size_t)r * 8 + 0] = 1.0f;
            for (int k = 1; k < 8; ++k) {
                out_ids[(size_t)r * 8 + k] = mask_id;
                out_wts[(size_t)r * 8 + k] = 0.0f;
            }
            return;
        }
        float exps[8];
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (global_i[k] < vocab && isfinite(global_v[k])) {
                exps[k] = expf(global_v[k] - max_v);
                sum += exps[k];
            } else {
                exps[k] = 0.0f;
            }
        }
        const float inv = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (global_i[k] < vocab && isfinite(global_v[k]) && inv > 0.0f) {
                out_ids[(size_t)r * 8 + k] = global_i[k];
                out_wts[(size_t)r * 8 + k] = exps[k] * inv;
            } else {
                out_ids[(size_t)r * 8 + k] = mask_id;
                out_wts[(size_t)r * 8 + k] = (k == 0 && inv == 0.0f) ? 1.0f : 0.0f;
            }
        }
    }
}

// ============================================================================
// 11. Shared-Prefix Batched Decode Kernels (`batch = 1..8`, indirect `slot_map`)
// ============================================================================

// 11a. Batched 1-token Conv1D + SiLU across `batch` independent branch slots.
// conv_states: [max_slots, 3, C] BF16; slot_map: [batch] i32.
// Launch: grid((C + 255) / 256, batch, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_conv1d_silu_batched(
    const __nv_bfloat16* __restrict__ qkv_raw, // [batch, in_stride]
    const __nv_bfloat16* __restrict__ w,       // [C, 4]
    __nv_bfloat16* __restrict__ conv_states,   // [max_slots, 3, C]
    __nv_bfloat16* __restrict__ out_qkv,       // [batch, C]
    const int32_t* __restrict__ slot_map,      // [batch]
    int32_t batch,
    int32_t C,
    int32_t in_stride
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= C || r >= batch) return;
    const int slot = slot_map[r];
    __nv_bfloat16* cs = conv_states + (size_t)slot * 3 * (size_t)C;

    const float w0 = __bfloat162float(w[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(w[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(w[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(w[(size_t)c * 4 + 3]);

    const __nv_bfloat16 b0 = cs[(size_t)0 * C + c];
    const __nv_bfloat16 b1 = cs[(size_t)1 * C + c];
    const __nv_bfloat16 b2 = cs[(size_t)2 * C + c];
    const __nv_bfloat16 bx = qkv_raw[(size_t)r * in_stride + c];

    const float acc = fmaf(
        w0, __bfloat162float(b0),
        fmaf(w1, __bfloat162float(b1), fmaf(w2, __bfloat162float(b2), w3 * __bfloat162float(bx)))
    );
    out_qkv[(size_t)r * C + c] = __float2bfloat16_rn(m3tis_q35::silu_f32(acc));

    cs[(size_t)0 * C + c] = b1;
    cs[(size_t)1 * C + c] = b2;
    cs[(size_t)2 * C + c] = bx;
}

// 11b. Batched 1-token GatedDeltaNet recurrence across `batch` independent branch slots.
// s_all: [max_slots, nh_v, 128, 128] FP32 (updated in place); slot_map: [batch] i32.
// Launch: grid(nh_v, 4, batch), block(32, 4, 1)
__global__ void __launch_bounds__(128) m3tis_qwen35_gdn_step_batched(
    const __nv_bfloat16* __restrict__ qkv_conv, // [batch, 2*nh_k*128 + nh_v*128]
    const float* __restrict__ a_f32,            // [batch, ab_stride]
    const float* __restrict__ b_f32,            // [batch, ab_stride]
    const float* __restrict__ a_log,            // [nh_v] fp32
    const float* __restrict__ dt_bias,          // [nh_v] fp32
    float* __restrict__ s_all,                  // [max_slots, nh_v, 128, 128] fp32
    float* __restrict__ out_f32,                // [batch, nh_v, 128] fp32
    const int32_t* __restrict__ slot_map,       // [batch]
    int32_t batch,
    int32_t nh_k,
    int32_t nh_v,
    int32_t ab_stride
) {
    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y;
    const int r = blockIdx.z;
    if (r >= batch || hv >= nh_v) return;
    const int slot = slot_map[r];
    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..3
    const int tid = ty * 32 + tx; // 0..127
    const int v_col = v_blk * 32 + tx;

    const int groups = nh_v / nh_k;
    const int hk = hv / groups;
    const int key_dim = nh_k * 128;
    const int C = 2 * key_dim + nh_v * 128;

    const size_t s_base = ((size_t)slot * (size_t)nh_v + (size_t)hv) * (128 * 128);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int k_idx = ty * 32 + j;
        s_reg[j] = s_all[s_base + (size_t)k_idx * 128 + v_col];
    }

    __shared__ float q_sh[128];
    __shared__ float k_sh[128];
    __shared__ float red[4][32];
    __shared__ float red_o[4][32];
    __shared__ float scalars[2];

    const size_t row_off = (size_t)r * C;
    const float qv = __bfloat162float(qkv_conv[row_off + (size_t)hk * 128 + tid]);
    const float kv = __bfloat162float(qkv_conv[row_off + (size_t)key_dim + (size_t)hk * 128 + tid]);

    const float q2 = m3tis_q35::warp_sum(qv * qv);
    const float k2 = m3tis_q35::warp_sum(kv * kv);
    if (tx == 0) {
        red[ty][0] = q2;
        red[ty][1] = k2;
    }
    if (tid == 0) {
        const float neg_exp_a = -expf(a_log[hv]);
        const float a_val = a_f32[(size_t)r * ab_stride + hv];
        const float b_val = b_f32[(size_t)r * ab_stride + hv];
        const float g = neg_exp_a * m3tis_q35::softplus_f32(a_val + dt_bias[hv]);
        scalars[0] = expf(g);
        scalars[1] = m3tis_q35::sigmoid_f32(b_val);
    }
    __syncthreads();

    const float q_norm = rsqrtf(red[0][0] + red[1][0] + red[2][0] + red[3][0] + 1e-6f) * m3tis_q35::INV_SQRT_128;
    const float k_norm = rsqrtf(red[0][1] + red[1][1] + red[2][1] + red[3][1] + 1e-6f);
    q_sh[tid] = qv * q_norm;
    k_sh[tid] = kv * k_norm;
    __syncthreads();

    const float decay = scalars[0];
    const float beta = scalars[1];
    float kv_part = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        s_reg[j] *= decay;
        kv_part = fmaf(s_reg[j], k_sh[ty * 32 + j], kv_part);
    }
    red[ty][tx] = kv_part;
    __syncthreads();

    const float kv_mem = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
    const float v_val = __bfloat162float(qkv_conv[row_off + (size_t)(2 * key_dim) + (size_t)hv * 128 + v_col]);
    const float delta = (v_val - kv_mem) * beta;

    float o_part = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int k_idx = ty * 32 + j;
        s_reg[j] = fmaf(k_sh[k_idx], delta, s_reg[j]);
        o_part = fmaf(s_reg[j], q_sh[k_idx], o_part);
    }
    red_o[ty][tx] = o_part;
    __syncthreads();

    if (ty == 0) {
        out_f32[((size_t)r * nh_v + hv) * 128 + v_col] =
            red_o[0][tx] + red_o[1][tx] + red_o[2][tx] + red_o[3][tx];
    }
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int k_idx = ty * 32 + j;
        s_all[s_base + (size_t)k_idx * 128 + v_col] = s_reg[j];
    }
}

// 11c. Batched Q/K zero-centered norm + partial RoPE (per-row `row_rope_pos[r]`) + per-branch suffix KV store.
// branch_k, branch_v: [max_slots, suffix_cap, nh_kv, 256] BF16.
// Launch: grid(batch, nh_q + nh_kv, 1), block(256, 1, 1)
} // extern "C"

template <typename T>
__device__ __forceinline__ void qkv_prep_rope_kv_batched(
    const T* __restrict__ qg_raw,
    const T* __restrict__ k_raw,
    const T* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    T* __restrict__ q_out,                     // [batch, nh_q, 256]
    T* __restrict__ branch_k,                  // [max_slots, suffix_cap, nh_kv, 256]
    T* __restrict__ branch_v,                  // [max_slots, suffix_cap, nh_kv, 256]
    const int32_t* __restrict__ slot_map,      // [batch]
    const int32_t* __restrict__ row_rope_pos,  // [batch] (already includes prefix rope_delta)
    const int32_t* __restrict__ row_suffix_idx,// [batch] (0..suffix_cap-1)
    int32_t batch,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t rotary_dim,
    int32_t suffix_cap,
    float rope_theta,
    float eps,
    int32_t qg_stride,
    int32_t kv_stride,
    int32_t prefix_len
) {
    const int r = blockIdx.x;
    const int head_blk = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    if (r >= batch) return;

    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ float smem[8];
    __shared__ float x_sh[256];

    const bool is_q = head_blk < nh_q;
    float xv;
    const __nv_bfloat16* norm_w;
    if (is_q) {
        const size_t off = (size_t)r * (size_t)qg_stride + (size_t)head_blk * 512 + d;
        xv = float(qg_raw[off]);
        norm_w = q_norm_w;
    } else {
        const int kh = head_blk - nh_q;
        const size_t off = (size_t)r * (size_t)kv_stride + (size_t)kh * 256 + d;
        xv = float(k_raw[off]);
        norm_w = k_norm_w;
    }

    const float sq = m3tis_q35::warp_sum(xv * xv);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    const float normed = xv * smem[0] * (1.0f + __bfloat162float(norm_w[d]));
    x_sh[d] = float(T(normed));
    __syncthreads();

    float out_v = x_sh[d];
    const int half_rot = rotary_dim >> 1;
    if (d < rotary_dim) {
        const int pair_i = (d < half_rot) ? d : (d - half_rot);
        float s, c;
        if (std::is_same_v<T, half> && prefix_len + row_suffix_idx[r] >= QWEN4_DENSE_LIMIT) {
            qwen4_rotary_sincos(row_rope_pos[r], pair_i, half_rot, rope_theta, &s, &c);
        } else {
            const float inv_freq = exp2f(-2.0f * (float)pair_i * (1.0f / (float)rotary_dim) * log2f(rope_theta));
            double ang = (double)row_rope_pos[r] * (double)inv_freq;
            ang -= floor(ang * 0.15915494309189533577) * 6.2831853071795864769;
            sincosf((float)ang, &s, &c);
        }
        if (d < half_rot) {
            out_v = x_sh[d] * c - x_sh[d + half_rot] * s;
        } else {
            out_v = x_sh[d] * c + x_sh[d - half_rot] * s;
        }
    }

    if (is_q) {
        q_out[((size_t)r * nh_q + head_blk) * 256 + d] = T(out_v);
    } else {
        const int kh = head_blk - nh_q;
        const int slot = slot_map[r];
        const int sidx = row_suffix_idx[r];
        if (sidx < 0 || sidx >= suffix_cap) return;
        const size_t dst_off = (((size_t)slot * (size_t)suffix_cap + (size_t)sidx) * (size_t)nh_kv + (size_t)kh) * 256 + d;
        const size_t src_off = (size_t)r * (size_t)kv_stride + (size_t)kh * 256 + d;
        branch_k[dst_off] = T(out_v);
        branch_v[dst_off] = v_raw[src_off];
    }
}

extern "C" {
__global__ void m3tis_qwen35_qkv_prep_rope_kv_batched(
    const __nv_bfloat16* __restrict__ qg_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ branch_k,
    __nv_bfloat16* __restrict__ branch_v,
    const int32_t* __restrict__ slot_map,
    const int32_t* __restrict__ row_rope_pos,
    const int32_t* __restrict__ row_suffix_idx,
    int32_t batch,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t rotary_dim,
    int32_t suffix_cap,
    float rope_theta,
    float eps,
    int32_t qg_stride,
    int32_t kv_stride
) {
    qkv_prep_rope_kv_batched<__nv_bfloat16>(
        qg_raw, k_raw, v_raw, q_norm_w, k_norm_w, q_out, branch_k, branch_v,
        slot_map, row_rope_pos, row_suffix_idx, batch, nh_q, nh_kv, rotary_dim,
        suffix_cap, rope_theta, eps, qg_stride, kv_stride, 0
    );
}

__global__ void m3tis_qwen35_qkv_prep_rope_kv_batched_f16(
    const half* __restrict__ qg_raw,
    const half* __restrict__ k_raw,
    const half* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    half* __restrict__ q_out,
    half* __restrict__ branch_k,
    half* __restrict__ branch_v,
    const int32_t* __restrict__ slot_map,
    const int32_t* __restrict__ row_rope_pos,
    const int32_t* __restrict__ row_suffix_idx,
    int32_t batch,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t rotary_dim,
    int32_t suffix_cap,
    float rope_theta,
    float eps,
    int32_t qg_stride,
    int32_t kv_stride,
    int32_t prefix_len
) {
    qkv_prep_rope_kv_batched<half>(
        qg_raw, k_raw, v_raw, q_norm_w, k_norm_w, q_out, branch_k, branch_v,
        slot_map, row_rope_pos, row_suffix_idx, batch, nh_q, nh_kv, rotary_dim,
        suffix_cap, rope_theta, eps, qg_stride, kv_stride, prefix_len
    );
}

// 11d. 4-Row-Tiled Split-KV Shared-Prefix Attention Phase 1 over read-only BF16 hot prefix `[kv_start..prefix_len)`.
// All `batch` rows share the exact same prefix KV range -> 4 rows x 8 Q-heads = 32x KV reuse per HBM load!
// Launch: grid(splits, (nh_q + 7) / 8, (batch + 3) / 4), block(32, 8, 1)
__global__ void __launch_bounds__(256, 2) m3tis_qwen35_gqa_split_part_shared_prefix(
    const __nv_bfloat16* __restrict__ q,       // [batch, nh_q, 256]
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, nh_kv, 256] (shared read-only prefix)
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, nh_kv, 256]
    float* __restrict__ part_m,                // [batch, nh_q, total_splits]
    float* __restrict__ part_l,                // [batch, nh_q, total_splits]
    float* __restrict__ part_o,                // [batch, nh_q, total_splits, 256]
    int32_t batch,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t splits,
    int32_t kv_start,
    int32_t prefix_len,
    int32_t max_seq,
    float scale,
    int32_t split_offset,
    int32_t total_splits
) {
    const int sp = blockIdx.x;
    const int h = blockIdx.y * 8 + threadIdx.y;
    const int r0 = blockIdx.z * 4;
    const int lane = threadIdx.x;
    if (r0 >= batch || h >= nh_q || sp >= splits) return;

    const int nr = (batch - r0 < 4) ? (batch - r0) : 4;
    const int span = prefix_len - kv_start;
    const int chunk = (span > 0) ? ((span + splits - 1) / splits) : 0;
    const int t0 = kv_start + sp * chunk;
    const int t1 = (t0 + chunk < prefix_len) ? (t0 + chunk) : prefix_len;
    const int d0 = lane * 8;

    float q_reg[4][8];
    float m_val[4], l_val[4], acc[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        m_val[j] = -1e30f;
        l_val[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;
        if (j < nr && t0 < t1) {
            const uint4 q_u4 = *reinterpret_cast<const uint4*>(q + ((size_t)(r0 + j) * nh_q + h) * 256 + d0);
            const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(q_b2[i]);
                q_reg[j][2 * i]     = f.x * scale;
                q_reg[j][2 * i + 1] = f.y * scale;
            }
        }
    }

    const int groups = nh_q / nh_kv;
    const int kh = h / groups;
    for (int t = t0; t < t1; ++t) {
        const size_t kv_off = ((size_t)(t % max_seq) * nh_kv + kh) * 256 + d0;
        const uint4 k_u4 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
        const __nv_bfloat162* k_b2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
        float kf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(k_b2[i]);
            kf[2 * i]     = f.x;
            kf[2 * i + 1] = f.y;
        }
        float alpha_j[4], p_j[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < nr) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[j][i], kf[i], dot);
                const float score = m3tis_q35::warp_sum(dot);
                const float m_new = fmaxf(m_val[j], score);
                alpha_j[j] = (l_val[j] > 0.0f) ? __expf(m_val[j] - m_new) : 0.0f;
                p_j[j] = __expf(score - m_new);
                l_val[j] = l_val[j] * alpha_j[j] + p_j[j];
                m_val[j] = m_new;
            } else {
                alpha_j[j] = 1.0f;
                p_j[j] = 0.0f;
            }
        }
        const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));
        const __nv_bfloat162* v_b2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
        float vf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(v_b2[i]);
            vf[2 * i]     = f.x;
            vf[2 * i + 1] = f.y;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < nr) {
                const float aj = alpha_j[j];
                const float pj = p_j[j];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(pj, vf[i], acc[j][i] * aj);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= nr) break;
        const size_t slot = ((size_t)(r0 + j) * nh_q + h) * total_splits + (split_offset + sp);
        if (lane == 0) {
            part_m[slot] = m_val[j];
            part_l[slot] = l_val[j];
        }
        float* po = part_o + slot * 256 + d0;
#pragma unroll
        for (int i = 0; i < 8; ++i) po[i] = acc[j][i];
    }
}

// 11e. Per-Branch Private Suffix Attention Phase 1 over `branch_k/v[slot, 0..row_suffix_len[r])`.
// Launch: grid(splits, (nh_q + 7) / 8, batch), block(32, 8, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_gqa_suffix_part_batched(
    const __nv_bfloat16* __restrict__ q,        // [batch, nh_q, 256]
    const __nv_bfloat16* __restrict__ branch_k, // [max_slots, suffix_cap, nh_kv, 256]
    const __nv_bfloat16* __restrict__ branch_v, // [max_slots, suffix_cap, nh_kv, 256]
    float* __restrict__ part_m,                 // [batch, nh_q, total_splits]
    float* __restrict__ part_l,                 // [batch, nh_q, total_splits]
    float* __restrict__ part_o,                 // [batch, nh_q, total_splits, 256]
    const int32_t* __restrict__ slot_map,       // [batch]
    const int32_t* __restrict__ row_suffix_len, // [batch] (number of valid suffix tokens including current)
    int32_t batch,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t suffix_cap,
    int32_t splits,
    float scale,
    int32_t split_offset,
    int32_t total_splits
) {
    const int sp = blockIdx.x;
    const int h = blockIdx.y * 8 + threadIdx.y;
    const int r = blockIdx.z;
    const int lane = threadIdx.x;
    if (r >= batch || h >= nh_q || sp >= splits) return;

    const int kv_len = row_suffix_len[r];
    const int chunk = (kv_len > 0) ? ((kv_len + splits - 1) / splits) : 0;
    const int t0 = sp * chunk;
    const int t1 = (t0 + chunk < kv_len) ? (t0 + chunk) : kv_len;

    const size_t p_slot = ((size_t)r * nh_q + h) * total_splits + (split_offset + sp);
    const int d0 = lane * 8;
    if (t0 >= t1) {
        if (lane == 0) {
            part_m[p_slot] = -1e30f;
            part_l[p_slot] = 0.0f;
        }
        float* po = part_o + p_slot * 256 + d0;
#pragma unroll
        for (int j = 0; j < 8; ++j) po[j] = 0.0f;
        return;
    }

    const int groups = nh_q / nh_kv;
    const int kh = h / groups;
    const int b_slot = slot_map[r];
    const size_t branch_base = (size_t)b_slot * (size_t)suffix_cap;

    const uint4 q_u4 = *reinterpret_cast<const uint4*>(q + ((size_t)r * nh_q + h) * 256 + d0);
    const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(q_b2[i]);
        q_reg[2 * i]     = f.x * scale;
        q_reg[2 * i + 1] = f.y * scale;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = t0; t < t1; ++t) {
        const size_t kv_off = ((branch_base + (size_t)t) * (size_t)nh_kv + (size_t)kh) * 256 + d0;
        const uint4 k_u4 = *reinterpret_cast<const uint4*>(branch_k + kv_off);
        const __nv_bfloat162* k_b2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __bfloat1622float2(k_b2[i]);
            dot = fmaf(q_reg[2 * i], kf.x, dot);
            dot = fmaf(q_reg[2 * i + 1], kf.y, dot);
        }
        const float score = m3tis_q35::warp_sum(dot);
        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
        const float p = __expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;

        const uint4 v_u4 = *reinterpret_cast<const uint4*>(branch_v + kv_off);
        const __nv_bfloat162* v_b2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __bfloat1622float2(v_b2[i]);
            acc[2 * i]     = fmaf(p, vf.x, acc[2 * i] * alpha);
            acc[2 * i + 1] = fmaf(p, vf.y, acc[2 * i + 1] * alpha);
        }
    }

    if (lane == 0) {
        part_m[p_slot] = m_val;
        part_l[p_slot] = l_val;
    }
    float* po = part_o + p_slot * 256 + d0;
#pragma unroll
    for (int j = 0; j < 8; ++j) po[j] = acc[j];
}

// ============================================================================
// 12. SoloSpec Phase 2 — Tree Verify (GDN WY Tree, Compaction) & LiteTree Head
// ============================================================================

// 12a. Block-parallel WY GatedDeltaNet tree verify (`rows <= 32`, read-only over `s_in`, 0 extra VRAM).
// `tree_parents[r]` in `0..r` (`-1` for root 0); `tree_anc_mask[r]` has bit `j` set iff `j` is an
// ancestor of `r` (including `r` itself). Zero stack frame, ~33 KiB SMEM (3 CTAs/SM on Ampere).
// Launch: grid(nh_v, 4, 1), block(32, 4, 1)
__global__ void __launch_bounds__(128) m3tis_qwen35_gdn_verify_wy_tree(
    const __nv_bfloat16* __restrict__ qkv_conv, // [rows, 2*nh_k*128 + nh_v*128]
    const float* __restrict__ a_f32,            // [rows, ab_stride]
    const float* __restrict__ b_f32,            // [rows, ab_stride]
    const float* __restrict__ a_log,            // [nh_v] fp32
    const float* __restrict__ dt_bias,          // [nh_v] fp32
    const float* __restrict__ s_in,             // [nh_v, 128, 128] fp32 (read-only)
    float* __restrict__ out_f32,                // [rows, nh_v, 128] fp32
    const int32_t* __restrict__ tree_parents,   // [rows]
    const uint32_t* __restrict__ tree_anc_mask, // [rows]
    int32_t rows,
    int32_t nh_k,
    int32_t nh_v,
    int32_t ab_stride
) {
    if (rows <= 0 || rows > 32) return;

    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y; // 0..3 -> 32 columns of V
    const int tx = threadIdx.x;   // 0..31 -> local V column
    const int ty = threadIdx.y;   // 0..3  -> 32 rows of K
    const int tid = ty * 32 + tx; // 0..127
    const int v_col = v_blk * 32 + tx;

    const int groups = nh_v / nh_k;
    const int hk = hv / groups;
    const int key_dim = nh_k * 128;
    const int C = 2 * key_dim + nh_v * 128;

    const size_t s_base = (size_t)hv * (128 * 128);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int k_idx = ty * 32 + j;
        s_reg[j] = s_in[s_base + (size_t)k_idx * 128 + v_col];
    }

    __shared__ float k_sh[32][128];    // 16384 B
    union PhaseBuf {
        float kk[32][32];              //  4096 B (Phase A only)
        struct {
            float q_sh[4][128];        //  2048 B (Phase B only)
            float qk[4][32];           //   512 B (Phase B only)
        } b;
    };
    __shared__ PhaseBuf phase;         //  4096 B
    __shared__ float delta_sh[32][32]; //  4096 B (delta[t][tx], zero register spill)
    union RedBuf {
        float norm[4][32];             //   512 B
        float group[4][8][32];         //  4096 B
    };
    __shared__ RedBuf red;             //  4096 B
    __shared__ float g_sh[32];
    __shared__ float beta_sh[32];
    __shared__ float cum_g_sh[32];
    __shared__ float cum_dec_sh[32];
    __shared__ int32_t par_sh[32];
    __shared__ uint32_t anc_sh[32];

    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    // 1. Load & normalize all `rows` keys + tree metadata + decay/beta scalars.
    for (int t = 0; t < rows; ++t) {
        const size_t row_off = (size_t)t * C;
        const float kv = __bfloat162float(qkv_conv[row_off + (size_t)key_dim + (size_t)hk * 128 + tid]);
        k_sh[t][tid] = kv;
        const float k2 = m3tis_q35::warp_sum(kv * kv);
        if (tx == 0) red.norm[ty][t] = k2;
    }
    if (tid < rows) {
        const float a_val = a_f32[(size_t)tid * ab_stride + hv];
        const float b_val = b_f32[(size_t)tid * ab_stride + hv];
        g_sh[tid] = neg_exp_a * m3tis_q35::softplus_f32(a_val + dt_b);
        beta_sh[tid] = m3tis_q35::sigmoid_f32(b_val);
        par_sh[tid] = tree_parents[tid];
        anc_sh[tid] = tree_anc_mask[tid];
    }
    __syncthreads();

    if (tid == 0) {
        for (int t = 0; t < rows; ++t) {
            const int p = par_sh[t];
            const float cg = (p >= 0 ? cum_g_sh[p] : 0.0f) + g_sh[t];
            cum_g_sh[t] = cg;
            cum_dec_sh[t] = expf(cg);
        }
    }
    for (int t = 0; t < rows; ++t) {
        const float k_norm = rsqrtf(red.norm[0][t] + red.norm[1][t] + red.norm[2][t] + red.norm[3][t] + 1e-6f);
        k_sh[t][tid] *= k_norm;
    }
    __syncthreads();

    // 2. Parallel ancestor-masked K-K (j < t) decayed Gram matrix.
    const int n_kk = (rows * (rows - 1)) >> 1;
    for (int idx = tid; idx < n_kk; idx += 128) {
        int t = 1;
        int acc = 0;
        while (acc + t <= idx) {
            acc += t;
            ++t;
        }
        const int j = idx - acc;
        if (((anc_sh[t] >> j) & 1u) != 0u) {
            float dot = 0.0f;
#pragma unroll 4
            for (int d = 0; d < 128; ++d) {
                dot = fmaf(k_sh[j][d], k_sh[t][d], dot);
            }
            float log_d = 0.0f;
            int u = t;
            while (u != j && u >= 0) {
                log_d += g_sh[u];
                u = par_sh[u];
            }
            phase.kk[t][j] = dot * expf(log_d);
        } else {
            phase.kk[t][j] = 0.0f;
        }
    }
    __syncthreads();

    // 3. Phase A: project `k_sh` against register-resident `s_reg` in 8-row tiles (pure scalar regs)
    //    and immediately solve `delta_sh[t][tx]` along ancestor paths on warp 0.
    for (int t0 = 0; t0 < rows; t0 += 8) {
        const int ng = (rows - t0 < 8) ? (rows - t0) : 8;
        const int last = rows - 1;
        const int r0 = t0;
        const int r1 = (t0 + 1 < rows) ? (t0 + 1) : last;
        const int r2 = (t0 + 2 < rows) ? (t0 + 2) : last;
        const int r3 = (t0 + 3 < rows) ? (t0 + 3) : last;
        const int r4 = (t0 + 4 < rows) ? (t0 + 4) : last;
        const int r5 = (t0 + 5 < rows) ? (t0 + 5) : last;
        const int r6 = (t0 + 6 < rows) ? (t0 + 6) : last;
        const int r7 = (t0 + 7 < rows) ? (t0 + 7) : last;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float sv = s_reg[j];
            const int ki = ty * 32 + j;
            u0 = fmaf(sv, k_sh[r0][ki], u0);
            u1 = fmaf(sv, k_sh[r1][ki], u1);
            u2 = fmaf(sv, k_sh[r2][ki], u2);
            u3 = fmaf(sv, k_sh[r3][ki], u3);
            u4 = fmaf(sv, k_sh[r4][ki], u4);
            u5 = fmaf(sv, k_sh[r5][ki], u5);
            u6 = fmaf(sv, k_sh[r6][ki], u6);
            u7 = fmaf(sv, k_sh[r7][ki], u7);
        }
        red.group[ty][0][tx] = u0;
        red.group[ty][1][tx] = u1;
        red.group[ty][2][tx] = u2;
        red.group[ty][3][tx] = u3;
        red.group[ty][4][tx] = u4;
        red.group[ty][5][tx] = u5;
        red.group[ty][6][tx] = u6;
        red.group[ty][7][tx] = u7;
        __syncthreads();
        if (ty == 0) {
            for (int g = 0; g < ng; ++g) {
                const int t = t0 + g;
                const float ks0 = red.group[0][g][tx] + red.group[1][g][tx]
                    + red.group[2][g][tx] + red.group[3][g][tx];
                const float v_val = __bfloat162float(
                    qkv_conv[(size_t)t * C + (size_t)(2 * key_dim) + (size_t)hv * 128 + v_col]
                );
                float kv_mem = cum_dec_sh[t] * ks0;
                uint32_t mask = anc_sh[t] & ~(1u << t);
                while (mask != 0u) {
                    const int j = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    kv_mem = fmaf(phase.kk[t][j], delta_sh[j][tx], kv_mem);
                }
                delta_sh[t][tx] = (v_val - kv_mem) * beta_sh[t];
            }
        }
        __syncthreads();
    }

    // 4. Phase B: load `phase.b.q_sh[4][128]` per 4-row tile (reusing dead `kk`), project `s_reg`, emit outputs.
    for (int t0 = 0; t0 < rows; t0 += 4) {
        const int ng = (rows - t0 < 4) ? (rows - t0) : 4;
        for (int g = 0; g < ng; ++g) {
            const size_t row_off = (size_t)(t0 + g) * C;
            const float qv = __bfloat162float(qkv_conv[row_off + (size_t)hk * 128 + tid]);
            phase.b.q_sh[g][tid] = qv;
            const float q2 = m3tis_q35::warp_sum(qv * qv);
            if (tx == 0) red.norm[ty][g] = q2;
        }
        __syncthreads();
        for (int g = 0; g < ng; ++g) {
            const float q_norm = rsqrtf(red.norm[0][g] + red.norm[1][g] + red.norm[2][g] + red.norm[3][g] + 1e-6f)
                * m3tis_q35::INV_SQRT_128;
            phase.b.q_sh[g][tid] *= q_norm;
        }
        __syncthreads();

        const int n_pairs = ng * 32;
        if (tid < n_pairs) {
            const int g = tid >> 5;
            const int j = tid & 31;
            const int t = t0 + g;
            if (j <= t && (((anc_sh[t] >> j) & 1u) != 0u)) {
                float dot = 0.0f;
#pragma unroll 4
                for (int d = 0; d < 128; ++d) {
                    dot = fmaf(k_sh[j][d], phase.b.q_sh[g][d], dot);
                }
                float log_d = 0.0f;
                int u = t;
                while (u != j && u >= 0) {
                    log_d += g_sh[u];
                    u = par_sh[u];
                }
                phase.b.qk[g][j] = dot * expf(log_d);
            } else {
                phase.b.qk[g][j] = 0.0f;
            }
        }
        __syncthreads();

        const int last_g = ng - 1;
        const int g0 = 0;
        const int g1 = (1 < ng) ? 1 : last_g;
        const int g2 = (2 < ng) ? 2 : last_g;
        const int g3 = (3 < ng) ? 3 : last_g;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float sv = s_reg[j];
            const int ki = ty * 32 + j;
            u0 = fmaf(sv, phase.b.q_sh[g0][ki], u0);
            u1 = fmaf(sv, phase.b.q_sh[g1][ki], u1);
            u2 = fmaf(sv, phase.b.q_sh[g2][ki], u2);
            u3 = fmaf(sv, phase.b.q_sh[g3][ki], u3);
        }
        red.group[ty][0][tx] = u0;
        red.group[ty][1][tx] = u1;
        red.group[ty][2][tx] = u2;
        red.group[ty][3][tx] = u3;
        __syncthreads();
        if (ty == 0) {
            for (int g = 0; g < ng; ++g) {
                const int t = t0 + g;
                const float o0_t = red.group[0][g][tx] + red.group[1][g][tx]
                    + red.group[2][g][tx] + red.group[3][g][tx];
                float o_val = cum_dec_sh[t] * o0_t;
                uint32_t mask = anc_sh[t];
                while (mask != 0u) {
                    const int j = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    o_val = fmaf(phase.b.qk[g][j], delta_sh[j][tx], o_val);
                }
                out_f32[((size_t)t * nh_v + hv) * 128 + v_col] = o_val;
            }
        }
        if (t0 + 4 < rows) {
            __syncthreads();
        }
    }
}

// 12b. Multi-layer in-place compaction of accepted tree verify rows `[accepted_nodes[0..accept_len]]`
// into contiguous `[0..accept_len]` inside `verify_qkvz`, `verify_qkv_conv`, and `verify_ab`
// (strictly increasing `accepted_nodes[k] >= k` guarantees race-free in-place copy).
// Launch: grid((max_cols + 255) / 256, num_layers, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_gather_tree_verify_multi(
    const M3tisGdnCommitLayerDesc* __restrict__ descs,
    const int32_t* __restrict__ accepted_nodes,
    int32_t num_layers,
    int32_t accept_len,
    int32_t qkvz_stride,
    int32_t c_dim,
    int32_t ab_stride
) {
    const int li = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (li >= num_layers || accept_len <= 1) return;

    const M3tisGdnCommitLayerDesc d = descs[li];
    __nv_bfloat16* qkv_raw = const_cast<__nv_bfloat16*>(d.qkv_raw);
    __nv_bfloat16* qkv_conv = const_cast<__nv_bfloat16*>(d.qkv_conv);
    float* ab = const_cast<float*>(d.a_f32);

    if (col < qkvz_stride) {
        for (int k = 0; k < accept_len; ++k) {
            const int src = accepted_nodes[k];
            if (src != k) {
                qkv_raw[(size_t)k * qkvz_stride + col] = qkv_raw[(size_t)src * qkvz_stride + col];
            }
        }
    }
    if (col < c_dim) {
        for (int k = 0; k < accept_len; ++k) {
            const int src = accepted_nodes[k];
            if (src != k) {
                qkv_conv[(size_t)k * c_dim + col] = qkv_conv[(size_t)src * c_dim + col];
            }
        }
    }
    if (col < ab_stride) {
        for (int k = 0; k < accept_len; ++k) {
            const int src = accepted_nodes[k];
            if (src != k) {
                ab[(size_t)k * ab_stride + col] = ab[(size_t)src * ab_stride + col];
            }
        }
    }
}

// 12c. Multi-layer ring-safe in-place compaction of accepted Full-Attention BF16 KV slots:
// moves `(pos0 + accepted_nodes[k]) % max_seq -> (pos0 + k) % max_seq` for `k = 0..accept_len`.
// Strictly increasing `accepted_nodes[k] >= k` with `accept_len <= m <= max_seq` is race-free.
// Launch: grid(nh_kv, num_full_layers, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_kv_compact_tree(
    const uint64_t* __restrict__ k_ptrs,
    const uint64_t* __restrict__ v_ptrs,
    const int32_t* __restrict__ accepted_nodes,
    int32_t num_full,
    int32_t accept_len,
    int32_t pos0,
    int32_t max_seq,
    int32_t nh_kv
) {
    const int kh = blockIdx.x;
    const int fi = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    if (kh >= nh_kv || fi >= num_full || accept_len <= 1) return;

    __nv_bfloat16* k_cache = reinterpret_cast<__nv_bfloat16*>(k_ptrs[fi]);
    __nv_bfloat16* v_cache = reinterpret_cast<__nv_bfloat16*>(v_ptrs[fi]);
    for (int k = 0; k < accept_len; ++k) {
        const int src_node = accepted_nodes[k];
        if (src_node != k) {
            const int src_slot = (pos0 + src_node) % max_seq;
            const int dst_slot = (pos0 + k) % max_seq;
            const size_t src_off = ((size_t)src_slot * nh_kv + kh) * 256 + d;
            const size_t dst_off = ((size_t)dst_slot * nh_kv + kh) * 256 + d;
            k_cache[dst_off] = k_cache[src_off];
            v_cache[dst_off] = v_cache[src_off];
        }
    }
}

// 12d. Exact per-row log-softmax + top-20 `(id, log_p)` extractor for LiteTree draft rows.
// Excludes `mask_id` and non-finite values; breaks ties by lowest token ID.
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_solospec_topk20_logp_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids, // [rows, 20]
    float* __restrict__ out_lp,    // [rows, 20]
    int32_t rows,
    int32_t row_offset,
    int32_t vocab,
    int32_t mask_id
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float neg_inf = -__int_as_float(0x7f800000);

    float tv[20];
    int32_t ti[20];
#pragma unroll
    for (int k = 0; k < 20; ++k) {
        tv[k] = neg_inf;
        ti[k] = vocab;
    }

    const float* row = logits + (size_t)(row_offset + r) * (size_t)vocab;
    float local_max = neg_inf;
    for (int i = tid; i < vocab; i += 256) {
        if (i == mask_id) continue;
        const float v = row[i];
        if (!isfinite(v)) continue;
        local_max = fmaxf(local_max, v);
        if (v > tv[19] || (v == tv[19] && i < ti[19])) {
            int pos = 19;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && i < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t sm_t[8];
    __shared__ float sm_max;
    __shared__ float sm_lse;
    __shared__ int32_t win_tid;

    local_max = m3tis_q35::warp_max(local_max);
    if (lane == 0) sm_v[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm_v[lane] : neg_inf;
        m = m3tis_q35::warp_max(m);
        if (lane == 0) sm_max = m;
    }
    __syncthreads();
    const float max_v = sm_max;

    float local_sum = 0.0f;
    if (isfinite(max_v)) {
        for (int i = tid; i < vocab; i += 256) {
            if (i == mask_id) continue;
            const float v = row[i];
            if (isfinite(v)) local_sum += expf(v - max_v);
        }
    }
    local_sum = m3tis_q35::warp_sum(local_sum);
    if (lane == 0) sm_v[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm_v[lane] : 0.0f;
        s = m3tis_q35::warp_sum(s);
        if (lane == 0) sm_lse = (isfinite(max_v) && s > 0.0f) ? (max_v + logf(s)) : 0.0f;
    }
    __syncthreads();
    const float lse = sm_lse;

    int head = 0;
    for (int p = 0; p < 20; ++p) {
        float cv = (head < 20) ? tv[head] : neg_inf;
        int32_t ci = (head < 20) ? ti[head] : vocab;
        int32_t ct = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
            const int32_t ot = __shfl_xor_sync(0xffffffffu, ct, off);
            if (ov > cv || (ov == cv && oi < ci)) {
                cv = ov;
                ci = oi;
                ct = ot;
            }
        }
        if (lane == 0) {
            sm_v[warp] = cv;
            sm_i[warp] = ci;
            sm_t[warp] = ct;
        }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < 8) ? sm_v[lane] : neg_inf;
            int32_t bi = (lane < 8) ? sm_i[lane] : vocab;
            int32_t bt = (lane < 8) ? sm_t[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bt = ot;
                }
            }
            if (lane == 0) {
                if (bi < vocab && isfinite(bv)) {
                    out_ids[(size_t)r * 20 + p] = bi;
                    out_lp[(size_t)r * 20 + p] = bv - lse;
                } else {
                    out_ids[(size_t)r * 20 + p] = (mask_id == 0 && vocab > 1) ? 1 : 0;
                    out_lp[(size_t)r * 20 + p] = -1e9f;
                }
                win_tid = bt;
            }
        }
        __syncthreads();
        if (tid == win_tid && head < 20) {
            head += 1;
        }
        __syncthreads();
    }
}

// 12e. LiteTree plain RMSNorm -> BF16, plus optional `none0[rows]` from top-K log-probs.
// - Two-Pass (`litetree_head.py`): `eps=1e-5`, `round_inv_bf16=0`, `none_floor=1e-6`.
// - One-Pass (`head.py:16-18` `rms_bf16`): `eps=1e-6`, `round_inv_bf16=1`, `none_floor=1e-7`.
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_litetree_rmsnorm_bf16(
    const void* __restrict__ x,
    __nv_bfloat16* __restrict__ out_bf16,
    const float* __restrict__ lp_in, // nullable [rows, K]
    float* __restrict__ none0_out,   // nullable [rows]
    int32_t rows,
    int32_t dim,
    int32_t in_f32,
    int32_t K,
    float eps,
    int32_t round_inv_bf16,
    float none_floor
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[8];

    float sq = 0.0f;
    if (in_f32) {
        const float* xr = reinterpret_cast<const float*>(x) + (size_t)r * dim;
        for (int i = tid; i < dim; i += 256) {
            const float v = round_inv_bf16 ? __bfloat162float(__float2bfloat16_rn(xr[i])) : xr[i];
            sq = fmaf(v, v, sq);
        }
    } else {
        const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(x) + (size_t)r * dim;
        for (int i = tid; i < dim; i += 256) {
            const float v = __bfloat162float(xr[i]);
            sq = fmaf(v, v, sq);
        }
    }
    sq = m3tis_q35::warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) {
            float inv0 = rsqrtf(tot / (float)dim + eps);
            if (round_inv_bf16) inv0 = __bfloat162float(__float2bfloat16_rn(inv0));
            smem[0] = inv0;
        }
    }
    __syncthreads();
    const float inv = smem[0];

    __nv_bfloat16* dst = out_bf16 + (size_t)r * dim;
    if (in_f32) {
        const float* xr = reinterpret_cast<const float*>(x) + (size_t)r * dim;
        for (int i = tid; i < dim; i += 256) {
            const float v = round_inv_bf16 ? __bfloat162float(__float2bfloat16_rn(xr[i])) : xr[i];
            dst[i] = __float2bfloat16_rn(v * inv);
        }
    } else {
        const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(x) + (size_t)r * dim;
        for (int i = tid; i < dim; i += 256) {
            dst[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv);
        }
    }

    if (lp_in != nullptr && none0_out != nullptr && warp == 0) {
        const float neg_inf = -__int_as_float(0x7f800000);
        const float lv = (lane < K) ? lp_in[(size_t)r * K + lane] : neg_inf;
        float m = m3tis_q35::warp_max(lv);
        if (isinf(m)) m = 0.0f;
        const float e = (lane < K) ? expf(lv - m) : 0.0f;
        const float s = m3tis_q35::warp_sum(e);
        if (lane == 0) {
            const float mass = fminf(logf(s) + m, 0.0f);
            none0_out[r] = logf(fmaxf(-expm1f(mass), none_floor));
        }
    }
}

// 12f. LiteTree plain LayerNorm (no affine, eps=1e-5) on FP32 [rows, dim].
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_litetree_layernorm_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t rows,
    int32_t dim
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[8];
    __shared__ float s_mu;
    __shared__ float s_inv;

    const float* xr = x + (size_t)r * dim;
    float s1 = 0.0f;
    for (int i = tid; i < dim; i += 256) s1 += xr[i];
    s1 = m3tis_q35::warp_sum(s1);
    if (lane == 0) smem[warp] = s1;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) s_mu = tot / (float)dim;
    }
    __syncthreads();
    const float mu = s_mu;

    float s2 = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float d = xr[i] - mu;
        s2 = fmaf(d, d, s2);
    }
    s2 = m3tis_q35::warp_sum(s2);
    if (lane == 0) smem[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float)dim + 1e-5f);
    }
    __syncthreads();
    const float inv = s_inv;

    float* dst = out + (size_t)r * dim;
    for (int i = tid; i < dim; i += 256) {
        dst[i] = (xr[i] - mu) * inv;
    }
}

// 12f2. Fused LiteTree plain LayerNorm (eps=1e-5) on `hraw[rows, 512]` -> `hp[rows, 512]` +
// exact FP32 projection `mhm[rows, 544] = hp @ mix^T` (`mix[544, 512] = [M; Wm]`).
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_litetree_ln_mix_f32(
    const float* __restrict__ hraw, // [rows, 512]
    const float* __restrict__ mix,  // [544, 512]
    float* __restrict__ hp_out,     // [rows, 512]
    float* __restrict__ mhm_out,    // [rows, 544]
    int32_t rows
) {
    constexpr int R = 512;
    constexpr int NCOL = 544;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float hp_sh[R];
    __shared__ float smem[8];
    __shared__ float s_mu;
    __shared__ float s_inv;

    const float* xr = hraw + (size_t)r * R;
    const float x0 = xr[tid];
    const float x1 = xr[tid + 256];
    float s1 = m3tis_q35::warp_sum(x0 + x1);
    if (lane == 0) smem[warp] = s1;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) s_mu = tot * (1.0f / (float)R);
    }
    __syncthreads();
    const float mu = s_mu;
    const float d0 = x0 - mu;
    const float d1 = x1 - mu;
    float s2 = m3tis_q35::warp_sum(fmaf(d0, d0, d1 * d1));
    if (lane == 0) smem[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot * (1.0f / (float)R) + 1e-5f);
    }
    __syncthreads();
    const float inv = s_inv;
    const float h0 = d0 * inv;
    const float h1 = d1 * inv;
    hp_sh[tid] = h0;
    hp_sh[tid + 256] = h1;
    float* hp_dst = hp_out + (size_t)r * R;
    hp_dst[tid] = h0;
    hp_dst[tid + 256] = h1;
    __syncthreads();

    float* mhm_dst = mhm_out + (size_t)r * NCOL;
    for (int col = warp; col < NCOL; col += 8) {
        const float* mw = mix + (size_t)col * R;
        float acc = 0.0f;
#pragma unroll
        for (int i = lane; i < R; i += 32) {
            acc = fmaf(hp_sh[i], mw[i], acc);
        }
        acc = m3tis_q35::warp_sum(acc);
        if (lane == 0) mhm_dst[col] = acc;
    }
}

// 12g. Exact LiteTree candidate scorer (`D=31, K=20, NS=21, HID=512, R=512, MH=32, NO=22`).
// Matches NVIDIA `solospec/litetree_kernels.py::_head_scores_kernel` using compact on-the-fly
// unique-ID projected tables `unary_u[U]`, `parent_u[U, 512]`, `child_u[U, 512]` (~26 MiB VRAM
// instead of 1.05 GiB vocab tables).
// Launch: grid(31, 21, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_qwen35_litetree_score_f32(
    const int32_t* __restrict__ ids,      // [31, 20] raw vocab IDs
    const int32_t* __restrict__ uids,     // [31, 20] unique-table indices in 0..U-1
    const float* __restrict__ lp,         // [31, 20] log-probs
    const float* __restrict__ none0,      // [31]
    const float* __restrict__ mhm,        // [31, 544] = [Mh(512), hm(32)]
    const float* __restrict__ hp,         // [31, 512]
    const float* __restrict__ w1_t,       // [147, 512] transposed mlp.0.weight
    const float* __restrict__ b1,         // [512]
    const float* __restrict__ w2,         // [22, 512] mlp.2.weight
    const float* __restrict__ b2,         // [22]
    const float* __restrict__ q_w,        // [42] = [q_nxt(21), q_prv(21)]
    const float* __restrict__ g,          // [31, 512]
    const float* __restrict__ gh,         // [31, 512]
    const float* __restrict__ log_a,      // [31]
    const float* __restrict__ tlat,       // [31, 21, 20]
    const float* __restrict__ eqw,        // [31]
    const float* __restrict__ bn,         // [31]
    const float* __restrict__ unary_u,    // [U]
    const float* __restrict__ parent_u,   // [U, 512]
    const float* __restrict__ child_u,    // [U, 512]
    float* __restrict__ out_scores,       // [31, 21, 20]
    int32_t root_id,
    int32_t u_root
) {
    constexpr int D = 31;
    constexpr int K = 20;
    constexpr int NS = 21;
    constexpr int HID = 512;
    constexpr int R = 512;
    constexpr int MH = 32;
    constexpr int NO = 22;
    constexpr float INV_SQRT_R = 0.044194173824159216f;

    const int j = blockIdx.x;
    const int s = blockIdx.y;
    if (j >= D || s >= NS) return;
    const int tid = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;   // 0..3

    __shared__ float act_sh[HID];
    __shared__ float q_sh[R];
    __shared__ int32_t ids_j[K];
    __shared__ int32_t uids_j[K];
    __shared__ float lp_j[K];
    __shared__ float lp_prev[K];
    __shared__ float hm_j[MH];
    __shared__ float qcf_sh[K];
    __shared__ float eqm_sh[K];
    __shared__ float o_sh[NO];
    __shared__ float qv_sh[K];
    __shared__ int32_t s_ptok;
    __shared__ int32_t s_uptok;
    __shared__ int32_t s_pin;
    __shared__ float s_plp;

    if (tid < K) {
        ids_j[tid] = ids[j * K + tid];
        uids_j[tid] = uids[j * K + tid];
        lp_j[tid] = lp[j * K + tid];
        lp_prev[tid] = (j >= 1) ? lp[(j - 1) * K + tid] : 0.0f;
    }
    if (tid < MH) {
        hm_j[tid] = mhm[j * (R + MH) + R + tid];
    }
    __syncthreads();

    if (tid == 0) {
        const bool has_par = (j >= 1) && (s < K);
        const int32_t ptok = has_par ? ids[(j - 1) * K + s] : root_id;
        const int32_t uptok = has_par ? uids[(j - 1) * K + s] : u_root;
        const float plp = has_par ? lp[(j - 1) * K + s] : 0.0f;
        int32_t pin = K;
        for (int c = 0; c < K; ++c) {
            if (ids_j[c] == ptok) {
                pin = c;
                break;
            }
        }
        s_ptok = ptok;
        s_uptok = uptok;
        s_pin = pin;
        s_plp = plp;
    }
    __syncthreads();

    const int32_t ptok = s_ptok;
    const int32_t uptok = s_uptok;
    const int32_t pin = s_pin;
    const float plp = s_plp;

    if (tid < K) {
        const int32_t id_c = ids_j[tid];
        eqm_sh[tid] = (id_c == ptok) ? 1.0f : 0.0f;
        int rn = K;
        if (j + 1 < D) {
            const int32_t* ids_n = ids + (j + 1) * K;
            for (int cc = 0; cc < K; ++cc) {
                if (ids_n[cc] == id_c) {
                    rn = cc;
                    break;
                }
            }
        }
        int rp = K;
        if (j >= 1) {
            const int32_t* ids_p = ids + (j - 1) * K;
            for (int cc = 0; cc < K; ++cc) {
                if (ids_p[cc] == id_c) {
                    rp = cc;
                    break;
                }
            }
        }
        qcf_sh[tid] = q_w[rn] + q_w[NS + rp];
    }

    const float none0_j = none0[j];
    const float* par_vec = parent_u + (size_t)uptok * R;
    const float* g_j = g + (size_t)j * R;
    const float* mhm_j = mhm + (size_t)j * (R + MH);
    const float* gh_j = gh + (size_t)j * R;
    const float* hp_j = hp + (size_t)j * R;

    // MLP Layer 1 (`147 -> 512` + SiLU) & bilinear query vector `Q(s)[512]`.
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int h = tid + k * 128;
        float pre = b1[h]
            + w1_t[(size_t)(41 + j) * HID + h]
            + w1_t[(size_t)(72 + s) * HID + h]
            + plp * w1_t[(size_t)93 * HID + h]
            + w1_t[(size_t)(94 + pin) * HID + h]
            + none0_j * w1_t[(size_t)40 * HID + h];
#pragma unroll 4
        for (int c = 0; c < K; ++c) {
            pre = fmaf(lp_j[c], w1_t[(size_t)c * HID + h], pre);
        }
        if (j >= 1) {
#pragma unroll 4
            for (int c = 0; c < K; ++c) {
                pre = fmaf(lp_prev[c], w1_t[(size_t)(K + c) * HID + h], pre);
            }
        }
#pragma unroll 4
        for (int im = 0; im < MH; ++im) {
            pre = fmaf(hm_j[im], w1_t[(size_t)(115 + im) * HID + h], pre);
        }
        act_sh[h] = m3tis_q35::silu_f32(pre);
        q_sh[h] = fmaf(par_vec[h], g_j[h] + mhm_j[h], gh_j[h] * hp_j[h]);
    }
    __syncthreads();

    // MLP Layer 2 (`512 -> 22`) across 4 warps.
    for (int oo = warp; oo < NO; oo += 4) {
        const float* w2_row = w2 + (size_t)oo * HID;
        float acc = 0.0f;
#pragma unroll
        for (int i = lane; i < HID; i += 32) {
            acc = fmaf(act_sh[i], w2_row[i], acc);
        }
        acc = m3tis_q35::warp_sum(acc);
        if (lane == 0) o_sh[oo] = acc + b2[oo];
    }

    // Bilinear dot products `Q(s) @ child_u[uids_j[c]]^T * inv_sqrt_r` across 4 warps.
    for (int c = warp; c < K; c += 4) {
        const float* ch_vec = child_u + (size_t)uids_j[c] * R;
        float acc = 0.0f;
#pragma unroll
        for (int i = lane; i < R; i += 32) {
            acc = fmaf(q_sh[i], ch_vec[i], acc);
        }
        acc = m3tis_q35::warp_sum(acc);
        if (lane == 0) qv_sh[c] = acc * INV_SQRT_R;
    }
    __syncthreads();

    if (warp == 0) {
        const float temp = expf(log_a[j] + o_sh[K + 1]);
        const float zn = none0_j + bn[j] + o_sh[K];
        const float neg_inf = -__int_as_float(0x7f800000);
        float zc = neg_inf;
        if (lane < K) {
            const size_t t_off = ((size_t)j * NS + (size_t)s) * K + (size_t)lane;
            zc = temp * lp_j[lane]
                + o_sh[lane]
                + tlat[t_off]
                + unary_u[uids_j[lane]]
                + qcf_sh[lane]
                + eqw[j] * eqm_sh[lane]
                + qv_sh[lane];
        }
        float m = m3tis_q35::warp_max(zc);
        m = fmaxf(m, zn);
        const float e = (lane < K) ? expf(zc - m) : 0.0f;
        const float sum_e = m3tis_q35::warp_sum(e) + expf(zn - m);
        const float lse = m + logf(sum_e);
        if (lane < K) {
            out_scores[((size_t)j * NS + (size_t)s) * K + (size_t)lane] = zc - lse;
        }
    }
}

// =================================================================================================
// SoloSpec Phase 3 Kernels:
// - Strided FP32/BF16 LoRA residual adds (generalized multi-projection & row-selective One-Pass)
// - Sparse Draft Attention top-K 64-key tile selector (`m3tis_qwen35_select_sparse_tiles`)
// - One-Pass LiteTree scorer (`head.py::OnePassScorer`, R=256, affine LN, live_rows tail mask)
// - MoE Block-Shared & VRAM-Only Lossy Draft Router (`arXiv:2612.23239` App A.3 Eq. 9)
// =================================================================================================

// 13a. Add `[rows, cols]` FP32 into strided FP32 `[..., dst_stride]` at `(dst_row_off, dst_col_off)`.
// Launch: grid((rows * cols + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_add_strided_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int32_t rows,
    int32_t cols,
    int32_t dst_stride,
    int32_t dst_row_off,
    int32_t dst_col_off
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = rows * cols;
    if (idx >= tot) return;
    const int r = idx / cols;
    const int c = idx % cols;
    const size_t doff = (size_t)(dst_row_off + r) * (size_t)dst_stride + (size_t)(dst_col_off + c);
    dst[doff] += src[idx];
}

// 13b. Add `[rows, cols]` FP32 residual into strided BF16 `[..., dst_stride]` at `(dst_row_off, dst_col_off)`.
// Launch: grid((rows * cols + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_qwen35_add_strided_bf16_f32(
    __nv_bfloat16* __restrict__ dst,
    const float* __restrict__ src,
    int32_t rows,
    int32_t cols,
    int32_t dst_stride,
    int32_t dst_row_off,
    int32_t dst_col_off
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = rows * cols;
    if (idx >= tot) return;
    const int r = idx / cols;
    const int c = idx % cols;
    const size_t doff = (size_t)(dst_row_off + r) * (size_t)dst_stride + (size_t)(dst_col_off + c);
    dst[doff] = __float2bfloat16_rn(__bfloat162float(dst[doff]) + src[idx]);
}

// 13c. Select top-`k_tiles` (`<= 128`) 64-key KV tiles per `(full_layer, kv_head)` from per-tile max
// logits recorded during exact verify, sort chosen tile IDs ascending for sequential HBM reads, and
// reset `tile_max` to `-1e30f` for the next verify pass. Fully CUDA Graph safe via `ctrl_ptr`.
// Launch: grid(num_full, nh_kv, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_select_sparse_tiles(
    float* __restrict__ tile_max,        // [num_full, nh_kv, max_tiles]
    int32_t* __restrict__ sparse_tiles,  // [num_full, nh_kv, k_tiles]
    int32_t num_full,
    int32_t nh_kv,
    int32_t max_tiles,
    int32_t k_tiles,
    int32_t n_valid_tiles,
    int32_t sparse_local_win,
    const int32_t* __restrict__ ctrl_ptr,
    int32_t is_tiered
) {
    const int fi = blockIdx.x;
    const int kh = blockIdx.y;
    if (fi >= num_full || kh >= nh_kv) return;
    if (ctrl_ptr != nullptr) {
        if (is_tiered) {
            n_valid_tiles = ctrl_ptr[1] / 64;
        } else {
            const int avail = ctrl_ptr[0] - sparse_local_win - 64;
            n_valid_tiles = (avail > 0) ? (avail / 64) : 0;
        }
    }
    if (n_valid_tiles > max_tiles) n_valid_tiles = max_tiles;
    if (n_valid_tiles < 0) n_valid_tiles = 0;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* row_max = tile_max + ((size_t)fi * (size_t)nh_kv + (size_t)kh) * (size_t)max_tiles;
    int32_t* row_out = sparse_tiles + ((size_t)fi * (size_t)nh_kv + (size_t)kh) * (size_t)k_tiles;

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t chosen[128];
    __shared__ int32_t s_win;

    const int eff_k = min(min(k_tiles, 128), n_valid_tiles);
    for (int p = 0; p < eff_k; ++p) {
        float best_v = -1e35f;
        int32_t best_i = -1;
        for (int t = tid; t < n_valid_tiles; t += 256) {
            const float v = row_max[t];
            if (v > best_v || (v == best_v && (best_i < 0 || t < best_i))) {
                best_v = v;
                best_i = t;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            sm_v[warp] = best_v;
            sm_i[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e35f;
            int32_t gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (sm_i[w] >= 0 && (sm_v[w] > gv || (sm_v[w] == gv && (gi < 0 || sm_i[w] < gi)))) {
                    gv = sm_v[w];
                    gi = sm_i[w];
                }
            }
            s_win = gi;
            chosen[p] = gi;
            if (gi >= 0) row_max[gi] = -1e36f;
        }
        __syncthreads();
    }

    // Sort `chosen[0..eff_k]` ascending on thread 0 (eff_k <= 128 -> tiny insertion sort, ~2 us).
    if (tid == 0) {
        for (int i = 1; i < eff_k; ++i) {
            const int32_t key = chosen[i];
            int j = i - 1;
            while (j >= 0 && chosen[j] > key) {
                chosen[j + 1] = chosen[j];
                --j;
            }
            chosen[j + 1] = key;
        }
    }
    __syncthreads();
    if (tid < k_tiles) {
        row_out[tid] = (tid < eff_k) ? chosen[tid] : -1;
    }
    // Reset `tile_max` to `-1e30f` for the next verify pass.
    for (int t = tid; t < max_tiles; t += 256) {
        row_max[t] = -1e30f;
    }
}

// 13d. Fill inactive tail rows `[live_rows..total_rows)` for One-Pass LiteTree scoring
// (`ids = mask_id`, `lp = -60.0f`, `none0 = -60.0f`, `h_norm_bf16 = 0`; optionally zeros `h` at `j >= 16`).
// Launch: grid(total_rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_litetree_mask_tail(
    int32_t* __restrict__ ids,            // [total_rows, 20]
    float* __restrict__ lp,               // [total_rows, 20]
    float* __restrict__ none0,            // [total_rows]
    __nv_bfloat16* __restrict__ h_norm,   // nullable [total_rows, dim]
    int32_t total_rows,
    int32_t live_rows,
    int32_t dim,
    int32_t mask_id,
    int32_t zero_h_ge16
) {
    const int r = blockIdx.x;
    if (r >= total_rows) return;
    const int tid = threadIdx.x;
    if (r >= live_rows) {
        if (tid < 20) {
            ids[(size_t)r * 20 + tid] = mask_id;
            lp[(size_t)r * 20 + tid] = -60.0f;
        }
        if (tid == 0 && none0 != nullptr) {
            none0[r] = -60.0f;
        }
    }
    if (h_norm != nullptr && (r >= live_rows || (zero_h_ge16 != 0 && r >= 16))) {
        __nv_bfloat16* dst = h_norm + (size_t)r * (size_t)dim;
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int i = tid; i < dim; i += 256) dst[i] = z;
    }
}

// 13e. Affine LayerNorm (eps=1e-5) on FP32 [rows, dim] for One-Pass LiteTree (`ln_h`, `ln_u`).
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_litetree_layernorm_affine_f32(
    const float* __restrict__ x,
    const float* __restrict__ w, // [dim]
    const float* __restrict__ b, // [dim]
    float* __restrict__ out,
    int32_t rows,
    int32_t dim
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[8];
    __shared__ float s_mu;
    __shared__ float s_inv;

    const float* xr = x + (size_t)r * dim;
    float s1 = 0.0f;
    for (int i = tid; i < dim; i += 256) s1 += xr[i];
    s1 = m3tis_q35::warp_sum(s1);
    if (lane == 0) smem[warp] = s1;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) s_mu = tot / (float)dim;
    }
    __syncthreads();
    const float mu = s_mu;

    float s2 = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float d = xr[i] - mu;
        s2 = fmaf(d, d, s2);
    }
    s2 = m3tis_q35::warp_sum(s2);
    if (lane == 0) smem[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_q35::warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float)dim + 1e-5f);
    }
    __syncthreads();
    const float inv = s_inv;

    float* dst = out + (size_t)r * dim;
    for (int i = tid; i < dim; i += 256) {
        dst[i] = (xr[i] - mu) * inv * w[i] + b[i];
    }
}

// 13f. Exact One-Pass LiteTree candidate scorer (`NVlabs/SoloSpec/serving/sglang_qwen38_onepass/head.py`,
// `D=31, K=20, NS=21, R=256, MH=32, HID<=1024, NO=22`).
// Launch: grid(31, 21, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_qwen35_litetree_onepass_score_f32(
    const int32_t* __restrict__ ids,      // [31, 20] raw vocab IDs
    const int32_t* __restrict__ uids,     // [31, 20] unique-table indices in 0..U-1
    const float* __restrict__ lp,         // [31, 20] log-probs
    const float* __restrict__ none_lp,    // [31] residual log-prob outside top-20
    const float* __restrict__ hm,         // [31, 32] compressed_h = Wm(h)
    const float* __restrict__ proj_h,     // [31, 256] projected_h = ln_h(Wh(h))
    const float* __restrict__ m_proj_h,   // [31, 256] proj_h @ M^T
    const float* __restrict__ w1_t,       // [147, hid] transposed mlp1.weight
    const float* __restrict__ b1,         // [hid]
    const float* __restrict__ w2,         // [22, hid] mlp2.weight
    const float* __restrict__ b2,         // [22]
    const float* __restrict__ cross_w,    // [42] = [cross_prev(21), cross_next(21)]
    const float* __restrict__ g,          // [31, 256]
    const float* __restrict__ gh,         // [31, 256]
    const float* __restrict__ log_a,      // [31]
    const float* __restrict__ tlat,       // [31, 21, 20]
    const float* __restrict__ eqw,        // [31]
    const float* __restrict__ bn,         // [31]
    const float* __restrict__ unary_u,    // [U]
    const float* __restrict__ parent_u,   // [U, 256]
    const float* __restrict__ child_u,    // [U, 256]
    float* __restrict__ out_scores,       // [31, 21, 20]
    int32_t hid,
    int32_t root_id,
    int32_t u_root,
    int32_t mask_id
) {
    constexpr int D = 31;
    constexpr int K = 20;
    constexpr int NS = 21;
    constexpr int R = 256;
    constexpr int MH = 32;
    constexpr int NO = 22;
    constexpr float INV_SQRT_R = 0.0625f; // 1 / sqrt(256)

    const int j = blockIdx.x;
    const int s = blockIdx.y;
    if (j >= D || s >= NS) return;
    const int tid = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const bool valid_slot = ((j == 0) == (s == K));
    if (!valid_slot) {
        if (tid < K) {
            out_scores[((size_t)j * NS + (size_t)s) * K + (size_t)tid] = -1e9f;
        }
        return;
    }

    __shared__ float act_sh[1024];
    __shared__ float q_sh[R];
    __shared__ int32_t ids_j[K];
    __shared__ int32_t uids_j[K];
    __shared__ float lp_j[K];
    __shared__ float lp_prev[K];
    __shared__ float hm_j[MH];
    __shared__ float cross_sh[K];
    __shared__ float eqm_sh[K];
    __shared__ float o_sh[NO];
    __shared__ float qv_sh[K];
    __shared__ int32_t s_ptok;
    __shared__ int32_t s_uptok;
    __shared__ int32_t s_pin;
    __shared__ float s_plp;
    __shared__ float s_soft_miss;

    if (tid < K) {
        ids_j[tid] = ids[j * K + tid];
        uids_j[tid] = uids[j * K + tid];
        lp_j[tid] = lp[j * K + tid];
        lp_prev[tid] = (j >= 1) ? lp[(j - 1) * K + tid] : 0.0f;
    }
    if (tid < MH) {
        hm_j[tid] = hm[j * MH + tid];
    }
    __syncthreads();

    if (tid == 0) {
        const bool has_par = (j >= 1) && (s < K);
        const int32_t ptok = has_par ? ids[(j - 1) * K + s] : root_id;
        const int32_t uptok = has_par ? uids[(j - 1) * K + s] : u_root;
        const float plp = has_par ? lp[(j - 1) * K + s] : 0.0f;
        int32_t pin = K;
        for (int c = 0; c < K; ++c) {
            if (ids_j[c] == ptok) {
                pin = c;
                break;
            }
        }
        float sum8 = 0.0f;
        for (int c = 0; c < 8; ++c) sum8 += expf(lp_j[c]);
        s_soft_miss = logf(fmaxf(1.0f - sum8, 1e-7f));
        s_ptok = ptok;
        s_uptok = uptok;
        s_pin = pin;
        s_plp = plp;
    }
    __syncthreads();

    const int32_t ptok = s_ptok;
    const int32_t uptok = s_uptok;
    const int32_t pin = s_pin;
    const float plp = s_plp;
    const float soft_miss = s_soft_miss;

    if (tid < K) {
        const int32_t id_c = ids_j[tid];
        eqm_sh[tid] = (id_c == ptok) ? 1.0f : 0.0f;
        int rp = K;
        if (j == 0) {
            if (id_c == root_id) rp = 0;
            else if (id_c == mask_id) rp = 1;
        } else {
            const int32_t* ids_p = ids + (j - 1) * K;
            for (int cc = 0; cc < K; ++cc) {
                if (ids_p[cc] == id_c) {
                    rp = cc;
                    break;
                }
            }
        }
        int rn = K;
        if (j + 1 < D) {
            const int32_t* ids_n = ids + (j + 1) * K;
            for (int cc = 0; cc < K; ++cc) {
                if (ids_n[cc] == id_c) {
                    rn = cc;
                    break;
                }
            }
        }
        cross_sh[tid] = cross_w[rp] + cross_w[NS + rn];
    }

    const float* par_vec = parent_u + (size_t)uptok * R;
    const float* g_j = g + (size_t)j * R;
    const float* mh_j = m_proj_h + (size_t)j * R;
    const float* gh_j = gh + (size_t)j * R;
    const float* ph_j = proj_h + (size_t)j * R;

    for (int h = tid; h < R; h += 128) {
        q_sh[h] = fmaf(par_vec[h], g_j[h] + mh_j[h], gh_j[h] * ph_j[h]);
    }
    for (int h = tid; h < hid; h += 128) {
        float pre = b1[h]
            + soft_miss * w1_t[(size_t)40 * hid + h]
            + w1_t[(size_t)(41 + j) * hid + h]
            + w1_t[(size_t)(72 + s) * hid + h]
            + plp * w1_t[(size_t)93 * hid + h]
            + w1_t[(size_t)(94 + pin) * hid + h];
#pragma unroll 4
        for (int c = 0; c < K; ++c) {
            pre = fmaf(lp_j[c], w1_t[(size_t)c * hid + h], pre);
        }
        if (j >= 1) {
#pragma unroll 4
            for (int c = 0; c < K; ++c) {
                pre = fmaf(lp_prev[c], w1_t[(size_t)(K + c) * hid + h], pre);
            }
        }
#pragma unroll 4
        for (int im = 0; im < MH; ++im) {
            pre = fmaf(hm_j[im], w1_t[(size_t)(115 + im) * hid + h], pre);
        }
        act_sh[h] = m3tis_q35::silu_f32(pre);
    }
    __syncthreads();

    for (int oo = warp; oo < NO; oo += 4) {
        const float* w2_row = w2 + (size_t)oo * hid;
        float acc = 0.0f;
        for (int i = lane; i < hid; i += 32) {
            acc = fmaf(act_sh[i], w2_row[i], acc);
        }
        acc = m3tis_q35::warp_sum(acc);
        if (lane == 0) o_sh[oo] = acc + b2[oo];
    }

    for (int c = warp; c < K; c += 4) {
        const float* ch_vec = child_u + (size_t)uids_j[c] * R;
        float acc = 0.0f;
#pragma unroll
        for (int i = lane; i < R; i += 32) {
            acc = fmaf(q_sh[i], ch_vec[i], acc);
        }
        acc = m3tis_q35::warp_sum(acc);
        if (lane == 0) qv_sh[c] = acc * INV_SQRT_R;
    }
    __syncthreads();

    if (warp == 0) {
        const float temp = expf(log_a[j] + o_sh[K + 1]);
        const float zn = none_lp[j] + bn[j] + o_sh[K];
        const float neg_inf = -__int_as_float(0x7f800000);
        float zc = neg_inf;
        if (lane < K) {
            const size_t t_off = ((size_t)j * NS + (size_t)s) * K + (size_t)lane;
            zc = temp * lp_j[lane]
                + o_sh[lane]
                + tlat[t_off]
                + unary_u[uids_j[lane]]
                + cross_sh[lane]
                + eqw[j] * eqm_sh[lane]
                + qv_sh[lane];
        }
        float m = m3tis_q35::warp_max(zc);
        m = fmaxf(m, zn);
        const float e = (lane < K) ? expf(zc - m) : 0.0f;
        const float sum_e = m3tis_q35::warp_sum(e) + expf(zn - m);
        const float lse = m + logf(sum_e);
        if (lane < K) {
            out_scores[((size_t)j * NS + (size_t)s) * K + (size_t)lane] = zc - lse;
        }
    }
}

// 13g. SoloSpec MoE Block-Shared & VRAM-Only Lossy Draft Router (`arXiv:2612.23239` App A.3 Eq. 9).
// Selects ONE shared expert set `S` of size `draft_k` (`<= top_k`) for all `rows` (`<= 32`) of the
// draft block using depth-decaying pooled probabilities `nu_r * rho_{r,e}` + reserves (top-2 of
// draft row 1, top-2 of pending row 0, top-1 of draft rows 2 & 3), optionally restricted strictly
// to Tier-1 VRAM-resident experts (`layer_map[e] >= 0`) so 3-tier offloaded MoEs incur ZERO PCIe
// or NVMe misses on draft passes while target verification stays 100% lossless!
// Also populates pre-grouped EXL3 `(uids, ucount, members)` directly for zero-sync GPU execution.
// Launch: grid(1, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_qwen35_block_shared_route(
    const float* __restrict__ logits,      // [rows, logits_stride] (first E cols = router, opt col E = sh_gate)
    int32_t logits_stride,
    const int32_t* __restrict__ layer_map, // nullable [E] (>= 0 VRAM slot, < 0 RAM/NVMe)
    int32_t* __restrict__ out_picks,       // nullable [rows, top_k]
    int32_t* __restrict__ out_mapped,      // nullable [rows, top_k]
    float* __restrict__ out_wts,           // [rows, top_k]
    int32_t* __restrict__ out_uids,        // nullable [top_k]
    int32_t* __restrict__ out_ucount,      // nullable [1]
    int32_t* __restrict__ out_members,     // nullable [top_k * rows]
    float* __restrict__ out_sh_gate,       // nullable [rows]
    int32_t rows,
    int32_t E,
    int32_t top_k,
    int32_t draft_k,
    int32_t vram_slots,
    int32_t vram_only,
    float eta
) {
    if (rows <= 0 || E <= 0 || E > 512 || top_k <= 0 || top_k > 16) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float sh_row[512];
    __shared__ float sh_pool[512];
    __shared__ uint8_t sh_elig[512];
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ float s_max;
    __shared__ float s_inv;
    __shared__ int32_t s_res[6];
    __shared__ int32_t s_sel[16];
    __shared__ int32_t s_nsel;
    __shared__ int32_t s_elig_cnt;

    for (int e = tid; e < E; e += 256) {
        sh_pool[e] = 0.0f;
        const bool alive = !(isinf(logits[e]) && logits[e] < 0.0f);
        const bool ok = alive && ((layer_map == nullptr || vram_only == 0)
            ? true
            : (layer_map[e] >= 0 && layer_map[e] < vram_slots));
        sh_elig[e] = ok ? 1u : 0u;
    }
    if (tid < 6) s_res[tid] = -1;
    __syncthreads();

    // Count eligible experts; if `vram_only` finds 0 VRAM experts on a cold layer, fall back to all live experts.
    {
        int cnt = 0;
        for (int e = tid; e < E; e += 256) cnt += (int)sh_elig[e];
        cnt = (int)m3tis_q35::warp_sum((float)cnt);
        if (lane == 0) sm_i[warp] = cnt;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += sm_i[w];
            s_elig_cnt = tot;
        }
        __syncthreads();
        const int32_t elig0 = s_elig_cnt;
        __syncthreads();
        if (elig0 == 0) {
            int live_cnt = 0;
            for (int e = tid; e < E; e += 256) {
                const bool alive = !(isinf(logits[e]) && logits[e] < 0.0f);
                sh_elig[e] = alive ? 1u : 0u;
                live_cnt += alive ? 1 : 0;
            }
            live_cnt = (int)m3tis_q35::warp_sum((float)live_cnt);
            if (lane == 0) sm_i[warp] = live_cnt;
            __syncthreads();
            if (tid == 0) {
                int tot = 0;
                for (int w = 0; w < 8; ++w) tot += sm_i[w];
                s_elig_cnt = tot;
            }
            __syncthreads();
        }
    }

    auto compute_row_softmax = [&](int r) {
        const float* lr = logits + (size_t)r * (size_t)logits_stride;
        float lmax = -1e30f;
        for (int e = tid; e < E; e += 256) lmax = fmaxf(lmax, lr[e]);
        lmax = m3tis_q35::warp_max(lmax);
        if (lane == 0) sm_v[warp] = lmax;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? sm_v[lane] : -1e30f;
            m = m3tis_q35::warp_max(m);
            if (lane == 0) s_max = m;
        }
        __syncthreads();
        const float mv = s_max;
        float lsum = 0.0f;
        for (int e = tid; e < E; e += 256) {
            const float p = expf(lr[e] - mv);
            sh_row[e] = p;
            lsum += p;
        }
        lsum = m3tis_q35::warp_sum(lsum);
        if (lane == 0) sm_v[warp] = lsum;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? sm_v[lane] : 0.0f;
            s = m3tis_q35::warp_sum(s);
            if (lane == 0) s_inv = 1.0f / fmaxf(s, 1e-30f);
        }
        __syncthreads();
        const float inv = s_inv;
        for (int e = tid; e < E; e += 256) sh_row[e] *= inv;
        __syncthreads();
    };

    auto pick_top_elig = [&](const float* arr, int32_t exclude0) -> int32_t {
        float bv = -1.0f;
        int32_t bi = -1;
        for (int e = tid; e < E; e += 256) {
            if (sh_elig[e] && e != exclude0) {
                const float v = arr[e];
                if (v > bv || (v == bv && (bi < 0 || e < bi))) {
                    bv = v;
                    bi = e;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sm_v[warp] = bv;
            sm_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -1.0f;
            int32_t gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (sm_i[w] >= 0 && (sm_v[w] > gv || (sm_v[w] == gv && (gi < 0 || sm_i[w] < gi)))) {
                    gv = sm_v[w];
                    gi = sm_i[w];
                }
            }
            sm_i[0] = gi;
        }
        __syncthreads();
        const int32_t res = sm_i[0];
        __syncthreads();
        return res;
    };

    // Pass 1: pool weighted probabilities `nu_r * rho_{r,e}` + capture Appendix A.3 reserves.
    float nu_sum = 0.0f;
    for (int r = 0; r < rows; ++r) {
        if (out_sh_gate != nullptr && tid == 0) {
            out_sh_gate[r] = logits[(size_t)r * (size_t)logits_stride + (size_t)E];
        }
        compute_row_softmax(r);
        float nu = 0.0f;
        if (rows == 1) {
            nu = 1.0f;
        } else if (rows == 8) {
            static constexpr float NU8[8] = {0.0f, 10.0f, 8.0f, 7.0f, 6.0f, 5.0f, 4.0f, 3.0f};
            nu = NU8[r];
        } else if (r >= 1) {
            nu = (float)(rows - r + 2);
        }
        nu_sum += nu;
        if (nu > 0.0f) {
            for (int e = tid; e < E; e += 256) sh_pool[e] = fmaf(nu, sh_row[e], sh_pool[e]);
        }
        __syncthreads();

        // Reserve order (App A.3): top-2 of draft row 1 (`s_res[0..2]`), top-2 of pending row 0 (`s_res[2..4]`),
        // top-1 of draft row 2 (`s_res[4]`), top-1 of draft row 3 (`s_res[5]`).
        if (r == 1) {
            const int32_t a = pick_top_elig(sh_row, -1);
            const int32_t b = pick_top_elig(sh_row, a);
            if (tid == 0) { s_res[0] = a; s_res[1] = b; }
        } else if (r == 0) {
            const int32_t a = pick_top_elig(sh_row, -1);
            const int32_t b = pick_top_elig(sh_row, a);
            if (tid == 0) { s_res[2] = a; s_res[3] = b; }
        } else if (r == 2) {
            const int32_t a = pick_top_elig(sh_row, -1);
            if (tid == 0) s_res[4] = a;
        } else if (r == 3) {
            const int32_t a = pick_top_elig(sh_row, -1);
            if (tid == 0) s_res[5] = a;
        }
        __syncthreads();
    }

    if (nu_sum > 0.0f) {
        const float inv_nu = 1.0f / nu_sum;
        for (int e = tid; e < E; e += 256) sh_pool[e] *= inv_nu;
    }
    __syncthreads();

    // Assemble shared set `S[0..k_eff]` from reserves first, then highest pooled score.
    const int k_eff = min(min(draft_k, top_k), s_elig_cnt);
    if (tid == 0) {
        int nsel = 0;
        for (int i = 0; i < 6 && nsel < k_eff; ++i) {
            const int32_t cand = s_res[i];
            if (cand < 0 || cand >= E || !sh_elig[cand]) continue;
            bool dup = false;
            for (int j = 0; j < nsel; ++j) {
                if (s_sel[j] == cand) { dup = true; break; }
            }
            if (!dup) {
                s_sel[nsel++] = cand;
                sh_elig[cand] = 0u; // mark already picked
            }
        }
        s_nsel = nsel;
    }
    __syncthreads();

    while (s_nsel < k_eff) {
        const int32_t next_e = pick_top_elig(sh_pool, -1);
        if (next_e < 0) break;
        if (tid == 0) {
            s_sel[s_nsel++] = next_e;
            sh_elig[next_e] = 0u;
        }
        __syncthreads();
    }
    const int nsel = s_nsel;

    // Pass 2: compute Eq. (9) per-row renormalized gates `rho_{r,e}^eta / sum` over shared set `S`.
    for (int r = 0; r < rows; ++r) {
        compute_row_softmax(r);
        if (tid == 0) {
            float w_raw[16];
            float w_sum = 0.0f;
            for (int k = 0; k < nsel; ++k) {
                const float p = fmaxf(sh_row[s_sel[k]], 1e-30f);
                const float pw = (eta == 1.0f) ? p : powf(p, eta);
                w_raw[k] = pw;
                w_sum += pw;
            }
            const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : (nsel > 0 ? (1.0f / (float)nsel) : 0.0f);
            for (int k = 0; k < top_k; ++k) {
                const int idx = r * top_k + k;
                if (k < nsel) {
                    const int32_t eid = s_sel[k];
                    if (out_picks != nullptr) out_picks[idx] = eid;
                    if (out_mapped != nullptr) {
                        int32_t mp = (layer_map != nullptr) ? layer_map[eid] : eid;
                        if (mp < 0 || mp >= vram_slots) mp = vram_slots;
                        out_mapped[idx] = mp;
                    }
                    out_wts[idx] = (w_sum > 0.0f) ? (w_raw[k] * inv_w) : inv_w;
                } else {
                    if (out_picks != nullptr) out_picks[idx] = -1;
                    if (out_mapped != nullptr) out_mapped[idx] = vram_slots;
                    out_wts[idx] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    // Write pre-grouped EXL3 `(uids, ucount, members)` for zero-sync VRAM execution when requested.
    if (out_uids != nullptr && out_ucount != nullptr && out_members != nullptr && tid == 0) {
        int ucnt = 0;
        for (int k = 0; k < nsel; ++k) {
            const int32_t eid = s_sel[k];
            const int32_t mp = (layer_map != nullptr) ? layer_map[eid] : eid;
            if (mp >= 0 && mp < vram_slots) {
                out_uids[ucnt] = mp;
                for (int r = 0; r < rows; ++r) {
                    out_members[ucnt * rows + r] = r * 32 + k;
                }
                ++ucnt;
            }
        }
        out_ucount[0] = ucnt;
    }
}

} // extern "C"
