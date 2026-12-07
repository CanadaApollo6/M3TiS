// Clean-room Apache-2.0 NVIDIA Ampere (sm_86) CUDA kernels for Inkling-2-Mini DSpark + Markov RNN MTP drafter
// (`mtp.safetensors`) and exact speculative SConv history commit/rollback.
//
// Operators:
// 1. `m3tis_dspark_mix_rmsnorm`: weighted sum of 4 target hidden-state taps + RMSNorm -> BF16.
// 2. `m3tis_dspark_qk_norm_rope`: in-place per-head Q/K RMSNorm (BF16-rounded) + NeoX RoPE on fused QKV.
// 3. `m3tis_dspark_ctx_k_norm_rope_store`: fused context K RMSNorm + NeoX RoPE + circular/linear KV store.
// 4. `m3tis_dspark_block_kv_store`: copy 8 draft block K/V slots from fused QKV into draft KV cache.
// 5. `m3tis_dspark_block_attn` + `splitk_part`/`splitk_reduce`: bidirectional 8-token block GQA (local SWA or global).
// 6. `m3tis_dspark_add_rmsnorm_bf16`: fused in-place residual add + RMSNorm from unrounded FP32 sum.
// 7. `m3tis_dspark_silu_mul_bf16`: FP32 `silu(gate) * up` on concatenated `[gate | up]` -> BF16.
// 8. `m3tis_dspark_markov_gate`: exact BF16-rounded recurrent Markov RNN gate `(state, latent)`.
// 9. `m3tis_dspark_add_softcap_argmax_stage1`/`stage2`: fused `softcap * tanh(bf16(base + bias) / softcap)` + GPU argmax
//    (optional full FP32 logits output for stochastic sampling).
// 10. `m3tis_inkling2_sconv_commit_from_history`: O(1) bit-exact rollback of 3-slot SConv state after accepting `n_acc` tokens.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float dspark_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float dspark_block_sum_256(float v) {
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = dspark_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        tot = dspark_warp_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float dspark_round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

extern "C" {

// ============================================================================
// 1. DFlare Mix + RMSNorm: out[r, d] = RMSNorm(sum_k alpha[k] * taps[r, k, d], norm_w)
// ============================================================================
// targets: [rows, n_taps, D] BF16 (contiguous; up to 16 taps)
// alpha:   [n_taps] F32 (softmax(fuse_weight[row]))
// norm_w:  [D] BF16
// out:     [rows, D] BF16
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dspark_mix_rmsnorm(
    const __nv_bfloat16* __restrict__ targets,
    const float* __restrict__ alpha,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t n_taps,
    int32_t D,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;

    float a[16];
    for (int k = 0; k < n_taps; ++k) a[k] = alpha[k];

    const __nv_bfloat16* base = targets + (size_t)r * (size_t)n_taps * (size_t)D;
    float mixed[24];
    int n_regs = 0;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        float acc = 0.0f;
        for (int k = 0; k < n_taps; ++k) {
            acc = fmaf(a[k], __bfloat162float(base[(size_t)k * (size_t)D + (size_t)d]), acc);
        }
        mixed[n_regs++] = acc;
        sq = fmaf(acc, acc, sq);
    }
    const float rstd = rsqrtf(dspark_block_sum_256(sq) / (float)D + eps);
    __nv_bfloat16* dst = out + (size_t)r * (size_t)D;
    int idx = 0;
    for (int d = threadIdx.x; d < D; d += 256) {
        dst[d] = __float2bfloat16_rn(mixed[idx++] * rstd * __bfloat162float(norm_w[d]));
    }
}

// ============================================================================
// 2. In-Place Q/K Per-Head RMSNorm (BF16-rounded) + NeoX RoPE on Fused QKV
// ============================================================================
// qkv:      [rows, row_stride] BF16  (`q` at [0, nh_q*D), `k` at [nh_q*D, (nh_q+nh_k)*D))
// q_norm_w: [D] BF16
// k_norm_w: [D] BF16
// Assumes `D == 128` (`HALF == 64`), 1 block of 64 threads per (row, head).
// Launch: grid(rows, nh_q + nh_k, 1), block(64, 1, 1)
__global__ void __launch_bounds__(64) m3tis_dspark_qk_norm_rope(
    __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    int32_t rows,
    int32_t row_stride,
    int32_t nh_q,
    int32_t nh_k,
    int32_t pos0,
    float rope_theta,
    float eps
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= rows || h >= nh_q + nh_k) return;

    const int i = threadIdx.x; // 0..63 (HALF = 64)
    const bool is_q = (h < nh_q);
    const int col0 = h * 128;
    __nv_bfloat16* head = qkv + (size_t)t * (size_t)row_stride + (size_t)col0;
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    const float v1 = __bfloat162float(head[i]);
    const float v2 = __bfloat162float(head[i + 64]);

    // 64-thread sum of squares (2 warps)
    __shared__ float sm[2];
    const int lane = i & 31;
    const int warp = i >> 5;
    float wsum = dspark_warp_sum(v1 * v1 + v2 * v2);
    if (lane == 0) sm[warp] = wsum;
    __syncthreads();
    const float rstd = rsqrtf((sm[0] + sm[1]) * (1.0f / 128.0f) + eps);

    // Reference (`ops/dspark.py` lines 105-106) rounds normalized Q/K to BF16 before RoPE!
    const float x1 = dspark_round_bf16(v1 * rstd * __bfloat162float(nw[i]));
    const float x2 = dspark_round_bf16(v2 * rstd * __bfloat162float(nw[i + 64]));

    const float pos = (float)(pos0 + t);
    const float freq = powf(rope_theta, -(float)(2 * i) * (1.0f / 128.0f));
    const float angle = pos * freq;
    float s_val, c_val;
    __sincosf(angle, &s_val, &c_val);

    head[i]      = __float2bfloat16_rn(x1 * c_val - x2 * s_val);
    head[i + 64] = __float2bfloat16_rn(x2 * c_val + x1 * s_val);
}

// ============================================================================
// 3. Fused Context K RMSNorm + NeoX RoPE + KV Cache Store (circular or linear)
// ============================================================================
// kv_ctx:   [rows, 2 * nh_kv * 128] BF16 (`k` at [0, kv_dim), `v` at [kv_dim, 2*kv_dim))
// k_norm_w: [128] BF16
// k_cache, v_cache: [kv_cap, nh_kv, 128] BF16
// Launch: grid(rows, nh_kv, 1), block(64, 1, 1)
__global__ void __launch_bounds__(64) m3tis_dspark_ctx_k_norm_rope_store(
    const __nv_bfloat16* __restrict__ kv_ctx,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int32_t rows,
    int32_t nh_kv,
    int32_t pos0,
    int32_t kv_cap,
    float rope_theta,
    float eps
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= rows || h >= nh_kv) return;

    const int i = threadIdx.x; // 0..63
    const size_t kv_dim = (size_t)nh_kv * 128;
    const __nv_bfloat16* k_src = kv_ctx + (size_t)t * (2 * kv_dim) + (size_t)h * 128;
    const __nv_bfloat16* v_src = k_src + kv_dim;

    const float v1 = __bfloat162float(k_src[i]);
    const float v2 = __bfloat162float(k_src[i + 64]);

    __shared__ float sm[2];
    const int lane = i & 31;
    const int warp = i >> 5;
    float wsum = dspark_warp_sum(v1 * v1 + v2 * v2);
    if (lane == 0) sm[warp] = wsum;
    __syncthreads();
    const float rstd = rsqrtf((sm[0] + sm[1]) * (1.0f / 128.0f) + eps);

    // Reference: `k = k_norm_ctx(k)` -> BF16 -> `rope_(k)`!
    const float x1 = dspark_round_bf16(v1 * rstd * __bfloat162float(k_norm_w[i]));
    const float x2 = dspark_round_bf16(v2 * rstd * __bfloat162float(k_norm_w[i + 64]));

    const int pos_i = pos0 + t;
    const float freq = powf(rope_theta, -(float)(2 * i) * (1.0f / 128.0f));
    float s_val, c_val;
    __sincosf((float)pos_i * freq, &s_val, &c_val);

    const int slot = pos_i % kv_cap;
    const size_t dst_off = ((size_t)slot * (size_t)nh_kv + (size_t)h) * 128;
    k_cache[dst_off + i]      = __float2bfloat16_rn(x1 * c_val - x2 * s_val);
    k_cache[dst_off + i + 64] = __float2bfloat16_rn(x2 * c_val + x1 * s_val);
    v_cache[dst_off + i]      = v_src[i];
    v_cache[dst_off + i + 64] = v_src[i + 64];
}

// ============================================================================
// 4. Copy Draft Block K/V from Fused QKV into Draft KV Cache
// ============================================================================
// qkv: [block_size, (nh_q + 2*nh_kv) * 128] BF16
// Launch: grid(block_size, nh_kv, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_dspark_block_kv_store(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int32_t block_size,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t pos0,
    int32_t kv_cap
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= block_size || h >= nh_kv || d >= 128) return;

    const size_t q_dim = (size_t)nh_q * 128;
    const size_t kv_dim = (size_t)nh_kv * 128;
    const size_t row_stride = q_dim + 2 * kv_dim;
    const __nv_bfloat16* row = qkv + (size_t)t * row_stride;

    const int slot = (pos0 + t) % kv_cap;
    const size_t dst = ((size_t)slot * (size_t)nh_kv + (size_t)h) * 128 + (size_t)d;
    k_cache[dst] = row[q_dim + (size_t)h * 128 + (size_t)d];
    v_cache[dst] = row[q_dim + kv_dim + (size_t)h * 128 + (size_t)d];
}

// ============================================================================
// 5A. Bidirectional Block GQA Attention (Single-Pass Shared-KV, block_size <= 8)
// ============================================================================
// qkv:     [block_size, qkv_stride] BF16 (Q lives in [0, nh_q * 128))
// k_cache, v_cache: [kv_cap, nh_kv, 128] BF16
// out:     [block_size, nh_q * 128] BF16
// Every query `t in 0..block_size-1` sees ALL keys in `[kv_start, kv_end)` where:
//   `kv_end = pos0 + block_size`, `kv_start = (window > 0) ? max(0, kv_end - window) : 0`.
// Launch: grid(nh_q, 1, 1), block(256, 1, 1) (8 warps = 8 block queries sharing sh_k/sh_v!)
__global__ void __launch_bounds__(256) m3tis_dspark_block_attn(
    const __nv_bfloat16* __restrict__ qkv,
    int32_t qkv_stride,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int32_t block_size,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t pos0,
    int32_t kv_cap,
    int32_t window,
    float scale
) {
    const int warp = threadIdx.x >> 5; // 0..7 -> query index t
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x;
    if (h >= nh_q) return;
    const int h_kv = h / (nh_q / nh_kv);
    const bool valid_t = (warp < block_size);

    __shared__ __nv_bfloat16 sh_k[16][128];
    __shared__ __nv_bfloat16 sh_v[16][128];

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_t) {
        const __nv_bfloat16* qh = qkv + (size_t)warp * (size_t)qkv_stride + (size_t)h * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_reg[i] = __bfloat162float(qh[lane * 4 + i]) * scale;
        }
    }

    const int kv_end = pos0 + block_size;
    const int kv_start = (window > 0) ? max(0, kv_end - window) : 0;
    const size_t kv_stride = (size_t)nh_kv * 128;
    const size_t head_kv_off = (size_t)h_kv * 128;

    const int load_j = threadIdx.x >> 4;        // 0..15
    const int load_c = (threadIdx.x & 15) << 3; // 0, 8, ..., 120

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = kv_start; k0 < kv_end; k0 += 16) {
        const int kp = k0 + load_j;
        if (kp < kv_end) {
            const int slot = kp % kv_cap;
            const size_t off = (size_t)slot * kv_stride + head_kv_off + (size_t)load_c;
            *reinterpret_cast<uint4*>(&sh_k[load_j][load_c]) = *reinterpret_cast<const uint4*>(k_cache + off);
            *reinterpret_cast<uint4*>(&sh_v[load_j][load_c]) = *reinterpret_cast<const uint4*>(v_cache + off);
        } else {
            *reinterpret_cast<uint4*>(&sh_k[load_j][load_c]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh_v[load_j][load_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if (valid_t) {
            const int j_lim = min(16, kv_end - k0);
            for (int j = 0; j < j_lim; ++j) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dot = fmaf(q_reg[i], __bfloat162float(sh_k[j][lane * 4 + i]), dot);
                }
                const float score = dspark_warp_sum(dot);
                const float m_new = fmaxf(m_val, score);
                const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                const float beta = expf(score - m_new);
                l_val = l_val * alpha + beta;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i] = fmaf(beta, __bfloat162float(sh_v[j][lane * 4 + i]), acc[i] * alpha);
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        __nv_bfloat16* oh = out + ((size_t)warp * (size_t)nh_q + (size_t)h) * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            oh[lane * 4 + i] = __float2bfloat16_rn(acc[i] * inv_l);
        }
    }
}

// ============================================================================
// 5B. Split-K Bidirectional Block GQA (for global draft layer at long context)
// ============================================================================
// Stage 1: grid(n_splits, nh_q, 1), block(256, 1, 1) (8 warps = 8 block queries share KV tile!)
__global__ void __launch_bounds__(256) m3tis_dspark_block_attn_splitk_part(
    const __nv_bfloat16* __restrict__ qkv,
    int32_t qkv_stride,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ part_m, // [block_size, nh_q, n_splits]
    float* __restrict__ part_l, // [block_size, nh_q, n_splits]
    float* __restrict__ part_o, // [block_size, nh_q, n_splits, 128]
    int32_t block_size,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t pos0,
    int32_t kv_cap,
    int32_t window,
    int32_t n_splits,
    float scale,
    int32_t kv_start_override,
    int32_t split_offset,
    int32_t total_splits
) {
    const int sp = blockIdx.x;
    const int h = blockIdx.y;
    if (sp >= n_splits || h >= nh_q) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h_kv = h / (nh_q / nh_kv);
    const bool valid_t = (warp < block_size);

    const int kv_end = pos0 + block_size;
    const int kv_start = max(kv_start_override, (window > 0) ? max(0, kv_end - window) : 0);
    const int kv_len = kv_end - kv_start;
    const int chunk = (kv_len + n_splits - 1) / n_splits;
    const int s_beg = kv_start + sp * chunk;
    const int s_end = min(kv_end, s_beg + chunk);

    const size_t p_idx = ((size_t)warp * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)(split_offset + sp);
    if (s_beg >= s_end) {
        if (valid_t) {
            if (lane == 0) {
                part_m[p_idx] = -1e30f;
                part_l[p_idx] = 0.0f;
            }
            for (int i = 0; i < 4; ++i) part_o[p_idx * 128 + lane * 4 + i] = 0.0f;
        }
        return;
    }

    __shared__ __nv_bfloat16 sh_k[16][128];
    __shared__ __nv_bfloat16 sh_v[16][128];

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_t) {
        const __nv_bfloat16* qh = qkv + (size_t)warp * (size_t)qkv_stride + (size_t)h * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) q_reg[i] = __bfloat162float(qh[lane * 4 + i]) * scale;
    }

    const size_t kv_stride = (size_t)nh_kv * 128;
    const size_t head_kv_off = (size_t)h_kv * 128;
    const int load_j = threadIdx.x >> 4;
    const int load_c = (threadIdx.x & 15) << 3;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = s_beg; k0 < s_end; k0 += 16) {
        const int kp = k0 + load_j;
        if (kp < s_end) {
            const int slot = kp % kv_cap;
            const size_t off = (size_t)slot * kv_stride + head_kv_off + (size_t)load_c;
            *reinterpret_cast<uint4*>(&sh_k[load_j][load_c]) = *reinterpret_cast<const uint4*>(k_cache + off);
            *reinterpret_cast<uint4*>(&sh_v[load_j][load_c]) = *reinterpret_cast<const uint4*>(v_cache + off);
        } else {
            *reinterpret_cast<uint4*>(&sh_k[load_j][load_c]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh_v[load_j][load_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if (valid_t) {
            const int j_lim = min(16, s_end - k0);
            for (int j = 0; j < j_lim; ++j) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dot = fmaf(q_reg[i], __bfloat162float(sh_k[j][lane * 4 + i]), dot);
                }
                const float score = dspark_warp_sum(dot);
                const float m_new = fmaxf(m_val, score);
                const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                const float beta = expf(score - m_new);
                l_val = l_val * alpha + beta;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i] = fmaf(beta, __bfloat162float(sh_v[j][lane * 4 + i]), acc[i] * alpha);
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        if (lane == 0) {
            part_m[p_idx] = m_val;
            part_l[p_idx] = l_val;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            part_o[p_idx * 128 + lane * 4 + i] = acc[i];
        }
    }
}

// Stage 2: Combine splits -> BF16 `out[block_size, nh_q, 128]`.
// Launch: grid(block_size, nh_q, 1), block(32, 1, 1)
__global__ void __launch_bounds__(32) m3tis_dspark_block_attn_splitk_reduce(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    __nv_bfloat16* __restrict__ out,
    int32_t block_size,
    int32_t nh_q,
    int32_t n_splits
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= block_size || h >= nh_q) return;
    const int lane = threadIdx.x;

    const size_t base_p = ((size_t)t * (size_t)nh_q + (size_t)h) * (size_t)n_splits;
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (part_l[base_p + sp] > 0.0f) {
            m_max = fmaxf(m_max, part_m[base_p + sp]);
        }
    }

    float l_tot = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < n_splits; ++sp) {
        const float lp = part_l[base_p + sp];
        if (lp <= 0.0f) continue;
        const float w = expf(part_m[base_p + sp] - m_max);
        l_tot += lp * w;
        const float* po = part_o + (base_p + (size_t)sp) * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = fmaf(w, po[lane * 4 + i], acc[i]);
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    __nv_bfloat16* oh = out + ((size_t)t * (size_t)nh_q + (size_t)h) * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        oh[lane * 4 + i] = __float2bfloat16_rn(acc[i] * inv_l);
    }
}

// ============================================================================
// 6. Fused In-Place Residual Add + RMSNorm (from unrounded FP32 sum)
// ============================================================================
// residual[r, d] = bf16(residual + x); out[r, d] = bf16(RMSNorm(unrounded_sum, norm_w))
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dspark_add_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t D,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;

    const __nv_bfloat16* xr = x + (size_t)r * (size_t)D;
    __nv_bfloat16* rr = residual + (size_t)r * (size_t)D;
    __nv_bfloat16* yr = out + (size_t)r * (size_t)D;

    float sum_v[24];
    int n_regs = 0;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float s = __bfloat162float(rr[d]) + __bfloat162float(xr[d]);
        rr[d] = __float2bfloat16_rn(s);
        sum_v[n_regs++] = s;
        sq = fmaf(s, s, sq);
    }
    const float rstd = rsqrtf(dspark_block_sum_256(sq) / (float)D + eps);
    int idx = 0;
    for (int d = threadIdx.x; d < D; d += 256) {
        yr[d] = __float2bfloat16_rn(sum_v[idx++] * rstd * __bfloat162float(norm_w[d]));
    }
}

// ============================================================================
// 7. Standard SiLU * Up on Concatenated [gate | up] -> BF16
// ============================================================================
// gate_up: [rows, 2 * I] BF16 (gate in [0..I), up in [I..2*I))
// out:     [rows, I]     BF16
// Launch: grid((rows * I + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dspark_silu_mul_bf16(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t I
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * I) return;
    const int r = idx / I;
    const int c = idx - r * I;
    const __nv_bfloat16* row = gate_up + (size_t)r * (size_t)(2 * I);
    const float g = __bfloat162float(row[c]);
    const float u = __bfloat162float(row[I + c]);
    const float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
}

// ============================================================================
// 8. Exact BF16-Rounded Markov RNN Gate + Context Bias Add
// ============================================================================
// step_raw: [3 * rank] F32 (from `[state, markov_w1[prev]] @ rnn_proj[:, :2*rank].T`)
// ctx_row:  [3 * rank] F32 (precomputed `rnn_bias + [hidden[s], f_rnn] @ rnn_proj[:, 2*rank:].T`)
// state_in: [rank] BF16
// state_out:[rank] BF16 (may alias state_in)
// latent:   [rank] BF16
// Launch: grid(1, 1, 1), block(256, 1, 1)  (for markov_rank = 256)
__global__ void __launch_bounds__(256) m3tis_dspark_markov_gate(
    const float* __restrict__ step_raw,
    const float* __restrict__ ctx_row,
    const __nv_bfloat16* __restrict__ state_in,
    __nv_bfloat16* __restrict__ state_out,
    __nv_bfloat16* __restrict__ latent,
    int32_t rank
) {
    const int c = threadIdx.x;
    if (c >= rank) return;
    const float g_in = dspark_round_bf16(step_raw[c] + ctx_row[c]);
    const float c_in = dspark_round_bf16(step_raw[rank + c] + ctx_row[rank + c]);
    const float o_in = dspark_round_bf16(step_raw[2 * rank + c] + ctx_row[2 * rank + c]);
    const float st = __bfloat162float(state_in[c]);

    const float g = dspark_round_bf16(1.0f / (1.0f + expf(-g_in)));
    const float cand = dspark_round_bf16(tanhf(c_in));
    const float keep = dspark_round_bf16(g * st);
    const float upd = dspark_round_bf16(dspark_round_bf16(1.0f - g) * cand);
    state_out[c] = __float2bfloat16_rn(keep + upd);
    latent[c] = __float2bfloat16_rn(tanhf(o_in));
}

// ============================================================================
// 9. Fused Softcap(bf16(base_logits + fold_bias + bias)) + Fast 2-Stage GPU Argmax
// ============================================================================
// Stage 1: Each block of 256 threads scans a chunk of vocab `V`, computes exact softcapped logits
// (optionally writing FP32 `out_logits[v]` if non-null), and emits per-block `(max_val, max_idx)`.
// Launch: grid(num_blocks, 1, 1), block(256, 1, 1) (num_blocks <= 256, e.g. 256)
__global__ void __launch_bounds__(256) m3tis_dspark_add_softcap_argmax_stage1(
    const __nv_bfloat16* __restrict__ base_logits, // [V] BF16
    const __nv_bfloat16* __restrict__ step_bias,   // [V] BF16 (from `latent @ fold_weight.T`)
    const __nv_bfloat16* __restrict__ fold_bias,   // [V] BF16 (from `lm_head @ hidden_out.bias`)
    float* __restrict__ out_logits_f32,            // nullable [V] F32
    float* __restrict__ block_vals,                // [num_blocks] F32
    int32_t* __restrict__ block_ids,               // [num_blocks] I32
    int32_t V,
    float softcap
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = gridDim.x * 256;

    float best_v = -1e30f;
    int best_i = 0;

    for (int v = bid * 256 + tid; v < V; v += stride) {
        const float b = dspark_round_bf16(
            __bfloat162float(step_bias[v]) + __bfloat162float(fold_bias[v])
        );
        const float sum_bf = dspark_round_bf16(__bfloat162float(base_logits[v]) + b);
        const float sc = (softcap > 0.0f) ? (softcap * tanhf(sum_bf / softcap)) : sum_bf;
        const float logit = dspark_round_bf16(sc);
        if (out_logits_f32 != nullptr) {
            out_logits_f32[v] = logit;
        }
        if (logit > best_v || (logit == best_v && v < best_i)) {
            best_v = logit;
            best_i = v;
        }
    }

    // Warp reduce argmax (lower-id tiebreak)
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? sm_v[lane] : -1e30f;
        int bi = (lane < 8) ? sm_i[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            block_vals[bid] = bv;
            block_ids[bid] = bi;
        }
    }
}

// Stage 2: Final 1-block reduction over `num_blocks` (<= 256) -> single winning token ID `out_id[0]`.
// Launch: grid(1, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dspark_argmax_stage2(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_ids,
    int32_t* __restrict__ out_id,
    int32_t num_blocks
) {
    const int tid = threadIdx.x;
    float best_v = (tid < num_blocks) ? block_vals[tid] : -1e30f;
    int best_i = (tid < num_blocks) ? block_ids[tid] : 0x7fffffff;

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? sm_v[lane] : -1e30f;
        int bi = (lane < 8) ? sm_i[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_id[0] = bi;
        }
    }
}

// ============================================================================
// 10. Exact SConv History Save & Commit-from-History Rollback
// ============================================================================
// Copies `conv_state[0..3]` into `hist[0..3]` and `x[0..T]` into `hist[3..3+T]` (`hist: [11, C] BF16`).
// Launch: grid(((3 + T) * C + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_sconv_save_history(
    const __nv_bfloat16* __restrict__ conv_state, // [3, C]
    const __nv_bfloat16* __restrict__ x,          // [T, C]
    __nv_bfloat16* __restrict__ hist,             // [3 + T, C]
    int32_t T,
    int32_t C
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_pre = 3 * C;
    const int total = (3 + T) * C;
    if (idx >= total) return;
    if (idx < n_pre) {
        hist[idx] = conv_state[idx];
    } else {
        hist[idx] = x[idx - n_pre];
    }
}

// Commits exact 3-slot `conv_state` after accepting `n_acc` (`1 <= n_acc <= T`) tokens:
// `conv_state[0..3, c] = hist[n_acc .. n_acc + 3, c]`.
// Launch: grid((3 * C + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_sconv_commit_history(
    const __nv_bfloat16* __restrict__ hist, // [11, C]
    __nv_bfloat16* __restrict__ conv_state, // [3, C]
    int32_t n_acc,
    int32_t C,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * C) return;
    if (ctrl_ptr != nullptr) n_acc = ctrl_ptr[0];
    conv_state[idx] = hist[(size_t)n_acc * (size_t)C + (size_t)idx];
}

// ============================================================================
// 11. Concatenate [hidden[s], f_rnn] for Markov Head Context (`[n_spec, 2*D] BF16`)
// ============================================================================
// hidden: [n_spec, D] BF16 (`h_all[1..8]`)
// f_rnn:  [D]         BF16
// out:    [n_spec, 2*D] BF16
// Launch: grid((n_spec * 2 * D + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dspark_concat_markov_ctx(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ f_rnn,
    __nv_bfloat16* __restrict__ out,
    int32_t n_spec,
    int32_t D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int row_w = 2 * D;
    if (idx >= n_spec * row_w) return;
    const int s = idx / row_w;
    const int c = idx - s * row_w;
    if (c < D) {
        out[idx] = hidden[(size_t)s * (size_t)D + (size_t)c];
    } else {
        out[idx] = f_rnn[c - D];
    }
}

// ============================================================================
// 12. Add F32 Bias Vector to Every Row of F32 Matrix (in-place: `x[r, c] += bias[c]`)
// ============================================================================
// Launch: grid((rows * C + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dspark_add_bias_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int32_t rows,
    int32_t C
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * C) return;
    const int c = idx % C;
    x[idx] += bias[c];
}

// ============================================================================
// 13. Gather Target Tap Rows into `[rows, 4, D]` BF16 (`dst[r, tap_idx, d] = src[r, d]`)
// ============================================================================
// Launch: grid((rows * D + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dspark_store_tap(
    const __nv_bfloat16* __restrict__ src, // [rows, D] BF16
    __nv_bfloat16* __restrict__ dst,       // [rows, n_taps, D] BF16
    int32_t rows,
    int32_t n_taps,
    int32_t tap_idx,
    int32_t D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * D) return;
    const int r = idx / D;
    const int d = idx - r * D;
    dst[((size_t)r * (size_t)n_taps + (size_t)tap_idx) * (size_t)D + (size_t)d] = src[idx];
}

// ============================================================================
// 14. Zero-Sync Markov RNN Step Input Gather (`step_in = [st_in, markov_w1[*prev_tok_ptr]]`)
// ============================================================================
// `markov_w1` may reside in zero-copy mapped pinned host RAM (`CU_MEMHOSTALLOC_DEVICEMAP`),
// letting all `k_draft` greedy Markov steps run back-to-back on GPU with ZERO host syncs!
// Launch: grid((rank + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dspark_markov_step_in(
    const __nv_bfloat16* __restrict__ st_in,
    const int32_t* __restrict__ prev_tok_ptr,
    const __nv_bfloat16* __restrict__ markov_w1,
    __nv_bfloat16* __restrict__ step_in,
    int32_t rank,
    int32_t w1_vocab
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rank) return;
    int tok = prev_tok_ptr[0];
    if (tok < 0) tok = 0;
    if (tok >= w1_vocab) tok = w1_vocab - 1;
    step_in[i] = st_in[i];
    step_in[rank + i] = markov_w1[(size_t)tok * (size_t)rank + (size_t)i];
}

} // extern "C"
