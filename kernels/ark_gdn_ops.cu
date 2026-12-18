// Clean-room M3TiS sm_86 CUDA kernels for Dense RoPE Transformers (Qwen3) and
// Block-Routed Window-Exit Ark-GDN (v2) frozen-backbone side-adapters.
//
// Compiled with --ftz=false (no --use_fast_math) to preserve exact FP32 L2-norm
// epsilons (1e-12 / 1e-6), causal running z-score thresholds, and log-sum-exp parity
// with ark_gdn/block_exit.py across prefill and autoregressive decode.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace m3tis_ark {

constexpr float INV_SQRT_128 = 0.08838834764831845f;
constexpr float INV_SQRT_256 = 0.0625f;
constexpr float NEG_INF = -1e38f;
constexpr float VALID_LSE = -1e30f;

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

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float block_sum_128(float v, float* smem4) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float s = warp_sum(v);
    if (lane == 0) smem4[warp] = s;
    __syncthreads();
    const float res = smem4[0] + smem4[1] + smem4[2] + smem4[3];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem8) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float s = warp_sum(v);
    if (lane == 0) smem8[warp] = s;
    __syncthreads();
    const float res = smem8[0] + smem8[1] + smem8[2] + smem8[3] +
                      smem8[4] + smem8[5] + smem8[6] + smem8[7];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_max_256(float v, float* smem8) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float m = warp_max(v);
    if (lane == 0) smem8[warp] = m;
    __syncthreads();
    const float m0 = fmaxf(fmaxf(smem8[0], smem8[1]), fmaxf(smem8[2], smem8[3]));
    const float m1 = fmaxf(fmaxf(smem8[4], smem8[5]), fmaxf(smem8[6], smem8[7]));
    const float res = fmaxf(m0, m1);
    __syncthreads();
    return res;
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* ptr, float& f0, float& f1, float& f2, float& f3) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 a = __bfloat1622float2(lo);
    const float2 b = __bfloat1622float2(hi);
    f0 = a.x;
    f1 = a.y;
    f2 = b.x;
    f3 = b.y;
}

// Compute sin/cos for half-split RoPE at position `pos`, pair index `pair_i` in [0, D/2).
__device__ __forceinline__ void rope_sincos_d128(
    int32_t pos,
    int32_t pair_i,
    float rope_theta,
    float linear_factor,
    float* s_out,
    float* c_out
) {
    const double inv_freq = 1.0 / pow((double)rope_theta, (double)(2 * pair_i) / 128.0);
    double ang = ((double)pos / (double)linear_factor) * inv_freq;
    ang -= floor(ang * 0.15915494309189533577) * 6.2831853071795864769;
    sincosf((float)ang, s_out, c_out);
}

__device__ __forceinline__ void rope_sincos_partial(
    int32_t pos,
    int32_t pair_i,
    int32_t rotary_dim,
    float rope_theta,
    float linear_factor,
    float* s_out,
    float* c_out
) {
    const double inv_freq = 1.0 / pow((double)rope_theta, (double)(2 * pair_i) / (double)rotary_dim);
    double ang = ((double)pos / (double)linear_factor) * inv_freq;
    ang -= floor(ang * 0.15915494309189533577) * 6.2831853071795864769;
    sincosf((float)ang, s_out, c_out);
}

// Exact online-softmax merge of 4 warps' partial (m, l, acc[4]) over D=128 (4 dims/lane).
// Writes normalized output o_out[0..127] and scalar lse (or NEG_INF if empty).
__device__ __forceinline__ void reduce_4warp_attn_d128(
    float m_w,
    float l_w,
    float a0,
    float a1,
    float a2,
    float a3,
    float* sh_m,         // [4]
    float* sh_l,         // [4]
    float* sh_acc,       // [4][128]
    float* out_f32_128,  // [128] (or nullptr if caller consumes sh_acc/regs)
    float* out_lse
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        sh_m[warp] = m_w;
        sh_l[warp] = l_w;
    }
    sh_acc[warp * 128 + lane * 4 + 0] = a0;
    sh_acc[warp * 128 + lane * 4 + 1] = a1;
    sh_acc[warp * 128 + lane * 4 + 2] = a2;
    sh_acc[warp * 128 + lane * 4 + 3] = a3;
    __syncthreads();

    float m_all = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
    if (m_all <= VALID_LSE) {
        if (out_f32_128 != nullptr) out_f32_128[tid] = 0.0f;
        if (tid == 0 && out_lse != nullptr) *out_lse = NEG_INF;
        return;
    }
    float w0 = (sh_m[0] > VALID_LSE && sh_l[0] > 0.0f) ? expf(sh_m[0] - m_all) : 0.0f;
    float w1 = (sh_m[1] > VALID_LSE && sh_l[1] > 0.0f) ? expf(sh_m[1] - m_all) : 0.0f;
    float w2 = (sh_m[2] > VALID_LSE && sh_l[2] > 0.0f) ? expf(sh_m[2] - m_all) : 0.0f;
    float w3 = (sh_m[3] > VALID_LSE && sh_l[3] > 0.0f) ? expf(sh_m[3] - m_all) : 0.0f;
    float l_all = w0 * sh_l[0] + w1 * sh_l[1] + w2 * sh_l[2] + w3 * sh_l[3];
    float inv_l = (l_all > 1e-30f) ? (1.0f / l_all) : 0.0f;
    float val = (w0 * sh_acc[0 * 128 + tid] + w1 * sh_acc[1 * 128 + tid] +
                 w2 * sh_acc[2 * 128 + tid] + w3 * sh_acc[3 * 128 + tid]) * inv_l;
    if (out_f32_128 != nullptr) out_f32_128[tid] = val;
    if (tid == 0 && out_lse != nullptr) {
        *out_lse = (l_all > 0.0f) ? (m_all + logf(fmaxf(l_all, 1e-30f))) : NEG_INF;
    }
}

// Exact online-softmax merge of 4 warps' partial (m, l, acc[8]) over D=256 (8 dims/lane).
// Writes normalized output o_out[0..255] and scalar lse (or NEG_INF if empty).
__device__ __forceinline__ void reduce_4warp_attn_d256(
    float m_w,
    float l_w,
    float a0, float a1, float a2, float a3,
    float a4, float a5, float a6, float a7,
    float* sh_m,         // [4]
    float* sh_l,         // [4]
    float* sh_acc,       // [4][256]
    float* out_f32_256,  // [256]
    float* out_lse
) {
    const int tid = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        sh_m[warp] = m_w;
        sh_l[warp] = l_w;
    }
    sh_acc[warp * 256 + lane * 4 + 0] = a0;
    sh_acc[warp * 256 + lane * 4 + 1] = a1;
    sh_acc[warp * 256 + lane * 4 + 2] = a2;
    sh_acc[warp * 256 + lane * 4 + 3] = a3;
    sh_acc[warp * 256 + 128 + lane * 4 + 0] = a4;
    sh_acc[warp * 256 + 128 + lane * 4 + 1] = a5;
    sh_acc[warp * 256 + 128 + lane * 4 + 2] = a6;
    sh_acc[warp * 256 + 128 + lane * 4 + 3] = a7;
    __syncthreads();

    float m_all = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
    if (m_all <= VALID_LSE) {
        if (out_f32_256 != nullptr) {
            out_f32_256[tid] = 0.0f;
            out_f32_256[tid + 128] = 0.0f;
        }
        if (tid == 0 && out_lse != nullptr) *out_lse = NEG_INF;
        return;
    }
    float w0 = (sh_m[0] > VALID_LSE && sh_l[0] > 0.0f) ? expf(sh_m[0] - m_all) : 0.0f;
    float w1 = (sh_m[1] > VALID_LSE && sh_l[1] > 0.0f) ? expf(sh_m[1] - m_all) : 0.0f;
    float w2 = (sh_m[2] > VALID_LSE && sh_l[2] > 0.0f) ? expf(sh_m[2] - m_all) : 0.0f;
    float w3 = (sh_m[3] > VALID_LSE && sh_l[3] > 0.0f) ? expf(sh_m[3] - m_all) : 0.0f;
    float l_all = w0 * sh_l[0] + w1 * sh_l[1] + w2 * sh_l[2] + w3 * sh_l[3];
    float inv_l = (l_all > 1e-30f) ? (1.0f / l_all) : 0.0f;
    if (out_f32_256 != nullptr) {
        out_f32_256[tid] = (w0 * sh_acc[0 * 256 + tid] + w1 * sh_acc[1 * 256 + tid] +
                            w2 * sh_acc[2 * 256 + tid] + w3 * sh_acc[3 * 256 + tid]) * inv_l;
        const int d2 = tid + 128;
        out_f32_256[d2] = (w0 * sh_acc[0 * 256 + d2] + w1 * sh_acc[1 * 256 + d2] +
                           w2 * sh_acc[2 * 256 + d2] + w3 * sh_acc[3 * 256 + d2]) * inv_l;
    }
    if (tid == 0 && out_lse != nullptr) {
        *out_lse = (l_all > 0.0f) ? (m_all + logf(fmaxf(l_all, 1e-30f))) : NEG_INF;
    }
}

__device__ __forceinline__ float silu_bf16(float x) {
    const float xb = __bfloat162float(__float2bfloat16_rn(x));
    return __bfloat162float(__float2bfloat16_rn(xb * sigmoid_f32(xb)));
}

// V5 residual 2-layer SiLU bottleneck MLP term added to linear router_proj(x).
// router_mlp_a(x) lives at gr[mlp_off .. mlp_off + router_mlp_rank).
__device__ __forceinline__ float add_router_mlp_residual(
    float r_base,
    const float* __restrict__ gr,
    int32_t mlp_off,
    int32_t router_mlp_rank,
    const __nv_bfloat16* __restrict__ router_mlp_b,
    int hkv
) {
    if (router_mlp_rank <= 0 || router_mlp_b == nullptr) return r_base;
    const __nv_bfloat16* wb = router_mlp_b + (size_t)hkv * router_mlp_rank;
    float acc = 0.0f;
    for (int k = 0; k < router_mlp_rank; ++k) {
        const float h = silu_bf16(gr[mlp_off + k]);
        acc = fmaf(h, __bfloat162float(wb[k]), acc);
    }
    return __bfloat162float(__float2bfloat16_rn(r_base + __bfloat162float(__float2bfloat16_rn(acc))));
}

// V5 lag-1 Bayesian-prior causal block z-score (or V4 inclusive z-score when router_prior_count == 0).
__device__ __forceinline__ float compute_z_blk_v5(
    float blk_score,
    int32_t b_idx,
    float& blks_reg,
    float& blkq_reg,
    float router_prior_count,
    const float* __restrict__ router_blk_prior_mean,
    const float* __restrict__ router_blk_prior_std,
    int hkv
) {
    if (router_prior_count > 0.0f && router_blk_prior_mean != nullptr && router_blk_prior_std != nullptr) {
        const float mu0 = router_blk_prior_mean[hkv];
        const float sd0 = fmaxf(router_blk_prior_std[hkv], 1e-2f);
        const float p_sum = router_prior_count * mu0;
        const float p_sq = router_prior_count * (sd0 * sd0 + mu0 * mu0);
        const float cnt_eff = router_prior_count + (float)b_idx;
        const float b_mean = (p_sum + blks_reg) / cnt_eff;
        const float b_std = sqrtf(fmaxf((p_sq + blkq_reg) / cnt_eff - b_mean * b_mean, 1e-4f));
        const float z = fminf(fmaxf((blk_score - b_mean) / b_std, -4.0f), 4.0f);
        blks_reg += blk_score;
        blkq_reg += blk_score * blk_score;
        return z;
    }
    const int32_t b_cnt = b_idx + 1;
    blks_reg += blk_score;
    blkq_reg += blk_score * blk_score;
    const float b_mean = blks_reg / (float)b_cnt;
    const float b_std = sqrtf(fmaxf(blkq_reg / (float)b_cnt - b_mean * b_mean, 1e-4f));
    return fminf(fmaxf((blk_score - b_mean) / b_std, -4.0f), 4.0f);
}

} // namespace m3tis_ark

extern "C" {

// ============================================================================
// 1. Standard RMSNorm (BF16 -> BF16), arbitrary hidden_size H.
// Launch: grid(rows, 1, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t H,
    float eps,
    int32_t add_one
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[8];

    const __nv_bfloat16* xr = x + (size_t)r * H;
    __nv_bfloat16* yr = out + (size_t)r * H;

    float sq = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float v = __bfloat162float(xr[i]);
        sq = fmaf(v, v, sq);
    }
    sq = m3tis_ark::warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_ark::warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    for (int i = tid; i < H; i += 256) {
        float v = __bfloat162float(xr[i]) * inv;
        float wv = __bfloat162float(w[i]);
        if (add_one) wv += 1.0f;
        yr[i] = __float2bfloat16_rn(v * wv);
    }
}

// ============================================================================
// 2. In-place BF16 residual add: x[i] = bf16(f32(x[i]) + f32(delta[i])).
// Launch: grid((count + 255) / 256, 1, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_residual_add_bf16(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    int32_t count
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(delta[i]));
}

// ============================================================================
// 3. Fused QK-Norm + Half-Split RoPE (D=128) + optional V copy / dense KV write.
// Launch: grid(rows, nh_q + nh_kv, 1), block(128, 1, 1)
// If dense_max_seq > 0: k_exp and v_out are indexed by `((pos0 + r) % dense_max_seq) * nh_kv * 128`.
// Otherwise: k_exp and v_out are indexed by `r * nh_kv * 128`.
// ============================================================================
__global__ void m3tis_ark_qknorm_rope_d128(
    const __nv_bfloat16* __restrict__ q_raw,      // [rows, q_stride]
    const __nv_bfloat16* __restrict__ k_raw,      // [rows, kv_stride]
    const __nv_bfloat16* __restrict__ v_raw,      // nullable [rows, kv_stride]
    const __nv_bfloat16* __restrict__ q_norm_w,   // nullable [128]
    const __nv_bfloat16* __restrict__ k_norm_w,   // nullable [128]
    __nv_bfloat16* __restrict__ q_exp_out,        // [rows, nh_q, 128]
    __nv_bfloat16* __restrict__ k_norope_out,     // nullable [rows, nh_kv, 128]
    __nv_bfloat16* __restrict__ k_exp_out,        // [rows or dense_max_seq, nh_kv, 128]
    __nv_bfloat16* __restrict__ v_out,            // nullable [rows or dense_max_seq, nh_kv, 128]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t q_stride,
    int32_t kv_stride,
    int32_t pos0,
    int32_t dense_max_seq,
    float rope_theta,
    float rope_linear_factor,
    float eps,
    int32_t add_one_norm,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int r = blockIdx.x;
    const int head_blk = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (r >= rows) return;
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];

    __shared__ float smem[4];
    __shared__ float x_sh[128];

    const bool is_q = head_blk < nh_q;
    const __nv_bfloat16* norm_w;
    float xv;
    if (is_q) {
        xv = __bfloat162float(q_raw[(size_t)r * q_stride + (size_t)head_blk * 128 + d]);
        norm_w = q_norm_w;
    } else {
        const int kh = head_blk - nh_q;
        xv = __bfloat162float(k_raw[(size_t)r * kv_stride + (size_t)kh * 128 + d]);
        norm_w = k_norm_w;
    }

    float normed = xv;
    if (norm_w != nullptr) {
        float tot = m3tis_ark::block_sum_128(xv * xv, smem);
        float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
        float wv = __bfloat162float(norm_w[d]);
        if (add_one_norm) wv += 1.0f;
        normed = __bfloat162float(__float2bfloat16_rn(xv * inv * wv));
    }
    x_sh[d] = normed;
    __syncthreads();

    if (!is_q && k_norope_out != nullptr) {
        const int kh = head_blk - nh_q;
        k_norope_out[((size_t)r * nh_kv + kh) * 128 + d] = __float2bfloat16_rn(normed);
    }

    const int pair_i = (d < 64) ? d : (d - 64);
    float s, c;
    m3tis_ark::rope_sincos_d128(pos0 + r, pair_i, rope_theta, rope_linear_factor, &s, &c);
    float rot_v = (d < 64) ? (x_sh[d] * c - x_sh[d + 64] * s) : (x_sh[d] * c + x_sh[d - 64] * s);

    if (is_q) {
        q_exp_out[((size_t)r * nh_q + head_blk) * 128 + d] = __float2bfloat16_rn(rot_v);
    } else {
        const int kh = head_blk - nh_q;
        const size_t dst_row = (dense_max_seq > 0) ? (size_t)((pos0 + r) % dense_max_seq) : (size_t)r;
        const size_t dst_off = (dst_row * nh_kv + kh) * 128 + d;
        k_exp_out[dst_off] = __float2bfloat16_rn(rot_v);
        if (v_out != nullptr && v_raw != nullptr) {
            v_out[dst_off] = v_raw[(size_t)r * kv_stride + (size_t)kh * 128 + d];
        }
    }
}

// ============================================================================
// 4. Q-Tiled Dense Causal GQA Prefill Attention (D=128, 32 queries/CTA, KV_TILE=16).
// 8 warps x 4 queries/warp share 16-token BF16 K/V tiles in 8 KiB smem -> 32x fewer KV HBM reads!
// Launch: grid((rows + 31) / 32, nh_q, 1), block(256, 1, 1)
// ============================================================================
__global__ void __launch_bounds__(256) m3tis_ark_dense_gqa_prefill_d128(
    const __nv_bfloat16* __restrict__ q_exp,   // [rows, nh_q, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, nh_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, nh_kv, 128]
    __nv_bfloat16* __restrict__ out_bf16,      // [rows, nh_q, 128]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t pos0,
    float attn_scale
) {
    const int r_base = blockIdx.x * 32;
    const int hq = blockIdx.y;
    if (r_base >= rows || hq >= nh_q) return;

    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31;   // 0..31 -> 4 dims/lane
    const int warp = tid >> 5;   // 0..7  -> 4 queries/warp
    const int hkv = hq / (nh_q / nh_kv);

    float q0[4], q1[4], q2[4], q3[4];
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_w[4] = {m3tis_ark::NEG_INF, m3tis_ark::NEG_INF, m3tis_ark::NEG_INF, m3tis_ark::NEG_INF};
    float l_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int r_q[4];
    int lim_q[4];

#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const int r = r_base + warp * 4 + qi;
        r_q[qi] = r;
        if (r < rows) {
            lim_q[qi] = pos0 + r + 1;
            m3tis_ark::load_bf16x4(
                q_exp + ((size_t)r * nh_q + hq) * 128 + lane * 4,
                q0[qi], q1[qi], q2[qi], q3[qi]
            );
        } else {
            lim_q[qi] = 0;
            q0[qi] = q1[qi] = q2[qi] = q3[qi] = 0.0f;
        }
    }

    const int last_r = min(r_base + 31, rows - 1);
    const int t_max = pos0 + last_r + 1;

    __shared__ __align__(16) __nv_bfloat16 k_sh[16][128];
    __shared__ __align__(16) __nv_bfloat16 v_sh[16][128];

    const int k_row = tid >> 4;        // 0..15
    const int k_col8 = (tid & 15) * 8; // 0, 8, ..., 120

    for (int t0 = 0; t0 < t_max; t0 += 16) {
        const int t_load = t0 + k_row;
        if (t_load < t_max) {
            const size_t kv_off = ((size_t)t_load * nh_kv + hkv) * 128 + k_col8;
            *reinterpret_cast<uint4*>(&k_sh[k_row][k_col8]) =
                *reinterpret_cast<const uint4*>(k_cache + kv_off);
            *reinterpret_cast<uint4*>(&v_sh[k_row][k_col8]) =
                *reinterpret_cast<const uint4*>(v_cache + kv_off);
        }
        __syncthreads();

        const int tile_len = min(16, t_max - t0);
        for (int tk = 0; tk < tile_len; ++tk) {
            const int t = t0 + tk;
            float k0, k1, k2, k3;
            float v0, v1, v2, v3;
            m3tis_ark::load_bf16x4(&k_sh[tk][lane * 4], k0, k1, k2, k3);
            m3tis_ark::load_bf16x4(&v_sh[tk][lane * 4], v0, v1, v2, v3);
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                if (t < lim_q[qi]) {
                    float dot = m3tis_ark::warp_sum(
                        fmaf(q0[qi], k0, fmaf(q1[qi], k1, fmaf(q2[qi], k2, q3[qi] * k3)))
                    ) * attn_scale;
                    float m_new = fmaxf(m_w[qi], dot);
                    float alpha = (m_w[qi] > m3tis_ark::VALID_LSE) ? expf(m_w[qi] - m_new) : 0.0f;
                    float p = expf(dot - m_new);
                    l_w[qi] = l_w[qi] * alpha + p;
                    m_w[qi] = m_new;
                    a0[qi] = fmaf(p, v0, a0[qi] * alpha);
                    a1[qi] = fmaf(p, v1, a1[qi] * alpha);
                    a2[qi] = fmaf(p, v2, a2[qi] * alpha);
                    a3[qi] = fmaf(p, v3, a3[qi] * alpha);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const int r = r_q[qi];
        if (r < rows) {
            const float inv_l = (l_w[qi] > 1e-30f) ? (1.0f / l_w[qi]) : 0.0f;
            __nv_bfloat16* dst = out_bf16 + ((size_t)r * nh_q + hq) * 128 + lane * 4;
            dst[0] = __float2bfloat16_rn(a0[qi] * inv_l);
            dst[1] = __float2bfloat16_rn(a1[qi] * inv_l);
            dst[2] = __float2bfloat16_rn(a2[qi] * inv_l);
            dst[3] = __float2bfloat16_rn(a3[qi] * inv_l);
        }
    }
}

// ============================================================================
// 5a. GQA-Grouped Dense Split-KV Decode (D=128, CUDA-graph-ready via ctrl_ptr).
// Loads each KV token ONCE from HBM across up to 4 query heads sharing `hkv`!
// Launch: grid(nh_kv, num_splits, 1), block(128, 1, 1)
// ============================================================================
__global__ void __launch_bounds__(128) m3tis_ark_dense_gqa_decode_split_d128(
    const __nv_bfloat16* __restrict__ q_exp,   // [nh_q, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, nh_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, nh_kv, 128]
    float* __restrict__ o_part,                // [nh_q, num_splits, 128]
    float* __restrict__ lse_part,              // [nh_q, num_splits]
    int32_t nh_q,
    int32_t nh_kv,
    int32_t num_splits,
    int32_t pos0,
    float attn_scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int hkv = blockIdx.x;
    const int sp = blockIdx.y;
    if (hkv >= nh_kv || sp >= num_splits) return;
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];
    const int G = nh_q / nh_kv;
    const int kv_len = pos0 + 1;
    const int chunk = (kv_len + num_splits - 1) / num_splits;
    const int t_lo = sp * chunk;
    const int t_hi = min(t_lo + chunk, kv_len);

    const int tid = threadIdx.x;
    if (t_lo >= t_hi) {
        for (int g = 0; g < G; ++g) {
            const int out_idx = (hkv * G + g) * num_splits + sp;
            if (tid == 0) lse_part[out_idx] = m3tis_ark::NEG_INF;
            o_part[(size_t)out_idx * 128 + tid] = 0.0f;
        }
        return;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_acc[4 * 128];

    for (int g_base = 0; g_base < G; g_base += 4) {
        const int g_cnt = min(4, G - g_base);
        float q0[4], q1[4], q2[4], q3[4];
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m_w[4] = {m3tis_ark::NEG_INF, m3tis_ark::NEG_INF, m3tis_ark::NEG_INF, m3tis_ark::NEG_INF};
        float l_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < g_cnt) {
                const int hq = hkv * G + g_base + gi;
                m3tis_ark::load_bf16x4(q_exp + (size_t)hq * 128 + lane * 4, q0[gi], q1[gi], q2[gi], q3[gi]);
            } else {
                q0[gi] = q1[gi] = q2[gi] = q3[gi] = 0.0f;
            }
        }

        for (int t = t_lo + warp; t < t_hi; t += 4) {
            const size_t kv_off = ((size_t)t * nh_kv + hkv) * 128 + lane * 4;
            float k0, k1, k2, k3;
            float v0, v1, v2, v3;
            m3tis_ark::load_bf16x4(k_cache + kv_off, k0, k1, k2, k3);
            m3tis_ark::load_bf16x4(v_cache + kv_off, v0, v1, v2, v3);
#pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                if (gi < g_cnt) {
                    float dot = m3tis_ark::warp_sum(
                        fmaf(q0[gi], k0, fmaf(q1[gi], k1, fmaf(q2[gi], k2, q3[gi] * k3)))
                    ) * attn_scale;
                    float m_new = fmaxf(m_w[gi], dot);
                    float alpha = (m_w[gi] > m3tis_ark::VALID_LSE) ? expf(m_w[gi] - m_new) : 0.0f;
                    float p = expf(dot - m_new);
                    l_w[gi] = l_w[gi] * alpha + p;
                    m_w[gi] = m_new;
                    a0[gi] = fmaf(p, v0, a0[gi] * alpha);
                    a1[gi] = fmaf(p, v1, a1[gi] * alpha);
                    a2[gi] = fmaf(p, v2, a2[gi] * alpha);
                    a3[gi] = fmaf(p, v3, a3[gi] * alpha);
                }
            }
        }

        for (int gi = 0; gi < g_cnt; ++gi) {
            const int out_idx = (hkv * G + g_base + gi) * num_splits + sp;
            m3tis_ark::reduce_4warp_attn_d128(
                m_w[gi], l_w[gi], a0[gi], a1[gi], a2[gi], a3[gi], sh_m, sh_l, sh_acc,
                o_part + (size_t)out_idx * 128,
                lse_part + out_idx
            );
            __syncthreads();
        }
    }
}

// ============================================================================
// 5b. Dense GQA Split-KV Reduce (D=128).
// Launch: grid(nh_q, 1, 1), block(128, 1, 1)
// ============================================================================
__global__ void m3tis_ark_dense_gqa_decode_reduce_d128(
    const float* __restrict__ o_part,   // [nh_q, num_splits, 128]
    const float* __restrict__ lse_part, // [nh_q, num_splits]
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t nh_q,
    int32_t num_splits
) {
    const int hq = blockIdx.x;
    const int d = threadIdx.x;
    if (hq >= nh_q) return;

    float m_all = m3tis_ark::NEG_INF;
    for (int sp = 0; sp < num_splits; ++sp) {
        m_all = fmaxf(m_all, lse_part[hq * num_splits + sp]);
    }
    if (m_all <= m3tis_ark::VALID_LSE) {
        out_bf16[(size_t)hq * 128 + d] = __float2bfloat16_rn(0.0f);
        return;
    }
    float z = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float lse = lse_part[hq * num_splits + sp];
        if (lse > m3tis_ark::VALID_LSE) {
            float w = expf(lse - m_all);
            z += w;
            acc = fmaf(w, o_part[((size_t)hq * num_splits + sp) * 128 + d], acc);
        }
    }
    out_bf16[(size_t)hq * 128 + d] = __float2bfloat16_rn(acc / fmaxf(z, 1e-30f));
}

// ============================================================================
// 6. Fast GPU Argmax over FP32 logits (2-stage reduction).
// ============================================================================
__global__ void m3tis_ark_argmax_part_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_idxs,
    int32_t n
) {
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = blockIdx.x * 256 + tid; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sh_v[256];
    __shared__ int32_t sh_i[256];
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sh_v[tid + s] > sh_v[tid] || (sh_v[tid + s] == sh_v[tid] && sh_i[tid + s] < sh_i[tid])) {
                sh_v[tid] = sh_v[tid + s];
                sh_i[tid] = sh_i[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_vals[blockIdx.x] = sh_v[0];
        part_idxs[blockIdx.x] = sh_i[0];
    }
}

__global__ void m3tis_ark_argmax_reduce_f32(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    int32_t* __restrict__ out_idx,
    int32_t num_parts
) {
    const int tid = threadIdx.x;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < num_parts; i += 256) {
        float v = part_vals[i];
        int32_t idx = part_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    __shared__ float sh_v[256];
    __shared__ int32_t sh_i[256];
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sh_v[tid + s] > sh_v[tid] || (sh_v[tid + s] == sh_v[tid] && sh_i[tid + s] < sh_i[tid])) {
                sh_v[tid] = sh_v[tid + s];
                sh_i[tid] = sh_i[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = sh_i[0];
}

// ============================================================================
// 7. Fused Ark-GDN LoRA-B + Residual Add + Optional QK-Norm Rec (D=128).
// Computes q_r = q_norm_rec(q_raw + lora_mid_q @ B_q_t), k_r, v_r in ONE launch!
// Launch: grid(rows, nh_q + 2 * nh_kv, 1), block(128, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_lora_b_add_norm_d128(
    const __nv_bfloat16* __restrict__ q_raw,       // [rows, q_stride]
    const __nv_bfloat16* __restrict__ k_raw,       // [rows, kv_stride]
    const __nv_bfloat16* __restrict__ v_raw,       // [rows, kv_stride]
    const __nv_bfloat16* __restrict__ lora_mid,    // [rows, r_q + r_k + r_v]
    const __nv_bfloat16* __restrict__ q_b_t,       // [r_q, nh_q * 128]
    const __nv_bfloat16* __restrict__ k_b_t,       // [r_k, nh_kv * 128]
    const __nv_bfloat16* __restrict__ v_b_t,       // [r_v, nh_kv * 128]
    const __nv_bfloat16* __restrict__ q_norm_rec,  // nullable [128]
    const __nv_bfloat16* __restrict__ k_norm_rec,  // nullable [128]
    __nv_bfloat16* __restrict__ q_r_out,           // [rows, nh_q, 128]
    __nv_bfloat16* __restrict__ k_r_out,           // [rows, nh_kv, 128]
    __nv_bfloat16* __restrict__ v_r_out,           // [rows, nh_kv, 128]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t q_stride,
    int32_t kv_stride,
    int32_t r_q,
    int32_t r_k,
    int32_t r_v,
    float eps,
    int32_t add_one_norm
) {
    const int r = blockIdx.x;
    const int blk = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (r >= rows) return;

    __shared__ float mid_sh[256];
    __shared__ float smem[4];

    const int mid_stride = r_q + r_k + r_v;
    const __nv_bfloat16* mid_row = lora_mid + (size_t)r * mid_stride;

    int rank, out_dim, col;
    const __nv_bfloat16* b_t;
    const __nv_bfloat16* norm_w = nullptr;
    __nv_bfloat16* dst;
    float base_v;

    if (blk < nh_q) {
        rank = r_q;
        out_dim = nh_q * 128;
        col = blk * 128 + d;
        b_t = q_b_t;
        norm_w = q_norm_rec;
        dst = q_r_out + ((size_t)r * nh_q + blk) * 128;
        base_v = __bfloat162float(q_raw[(size_t)r * q_stride + col]);
        for (int i = d; i < rank; i += 128) mid_sh[i] = __bfloat162float(mid_row[i]);
    } else if (blk < nh_q + nh_kv) {
        const int hkv = blk - nh_q;
        rank = r_k;
        out_dim = nh_kv * 128;
        col = hkv * 128 + d;
        b_t = k_b_t;
        norm_w = k_norm_rec;
        dst = k_r_out + ((size_t)r * nh_kv + hkv) * 128;
        base_v = __bfloat162float(k_raw[(size_t)r * kv_stride + col]);
        for (int i = d; i < rank; i += 128) mid_sh[i] = __bfloat162float(mid_row[r_q + i]);
    } else {
        const int hkv = blk - nh_q - nh_kv;
        rank = r_v;
        out_dim = nh_kv * 128;
        col = hkv * 128 + d;
        b_t = v_b_t;
        dst = v_r_out + ((size_t)r * nh_kv + hkv) * 128;
        base_v = __bfloat162float(v_raw[(size_t)r * kv_stride + col]);
        for (int i = d; i < rank; i += 128) mid_sh[i] = __bfloat162float(mid_row[r_q + r_k + i]);
    }
    __syncthreads();

    float delta = 0.0f;
    for (int i = 0; i < rank; ++i) {
        delta = fmaf(mid_sh[i], __bfloat162float(b_t[(size_t)i * out_dim + col]), delta);
    }
    // Match PyTorch BF16 linear + residual add rounding: (raw + dq_bf16)
    float sum_v = __bfloat162float(__float2bfloat16_rn(base_v + __bfloat162float(__float2bfloat16_rn(delta))));

    if (norm_w != nullptr) {
        float tot = m3tis_ark::block_sum_128(sum_v * sum_v, smem);
        float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
        float wv = __bfloat162float(norm_w[d]);
        if (add_one_norm) wv += 1.0f;
        sum_v = sum_v * inv * wv;
    }
    dst[d] = __float2bfloat16_rn(sum_v);
}

// ============================================================================
// 7b. Layer-wise Causal Hidden-State Novelty Z-Score (V3 Router h_nov).
// Computes h_hat = x / max(||x||, 1e-12), hnov = max(1 - dot(h_hat, norm(h_sum)), 1e-4),
// updates h_sum/hnov_sum/hnov_sq, and writes hnov_r_out[r] = hnov_scale * z_hnov.
// Skips sink tokens (t < S). CUDA-graph-ready via ctrl_ptr[0] = offset.
// Launch: grid(1, 1, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_hnov_zscore_bf16(
    const __nv_bfloat16* __restrict__ x_norm, // [rows, H]
    float* __restrict__ h_sum,                // [H]
    float* __restrict__ hnov_sum,             // [1]
    float* __restrict__ hnov_sq,              // [1]
    float* __restrict__ hnov_r_out,           // [rows]
    int32_t rows,
    int32_t H,
    int32_t S,
    int32_t pos0,
    float hnov_scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;
    const int32_t eff_rows = (rows < 0 && ctrl_ptr != nullptr) ? ctrl_ptr[4] : rows;

    __shared__ float smem_a[8];
    __shared__ float smem_b[8];
    __shared__ float sh_inv_h;

    float hns_reg = (tid == 0) ? hnov_sum[0] : 0.0f;
    float hnq_reg = (tid == 0) ? hnov_sq[0] : 0.0f;

    for (int r = 0; r < eff_rows; ++r) {
        const int32_t t = offset + r;
        if (t < S) {
            if (tid == 0) hnov_r_out[r] = 0.0f;
            continue;
        }
        const __nv_bfloat16* xr = x_norm + (size_t)r * H;

        // Pass 1: ||x||_2
        float x_sq = 0.0f;
        for (int i = tid; i < H; i += 256) {
            const float xv = __bfloat162float(xr[i]);
            x_sq = fmaf(xv, xv, x_sq);
        }
        x_sq = m3tis_ark::warp_sum(x_sq);
        if (lane == 0) smem_a[warp] = x_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? smem_a[lane] : 0.0f;
            tot = m3tis_ark::warp_sum(tot);
            if (lane == 0) sh_inv_h = 1.0f / fmaxf(sqrtf(tot), 1e-12f);
        }
        __syncthreads();
        const float inv_h = sh_inv_h;

        // Pass 2: dot(h_hat, h_sum), ||h_sum||^2, and h_sum += h_hat
        float hs_sq = 0.0f;
        float dot_hs = 0.0f;
        for (int i = tid; i < H; i += 256) {
            const float h_hat = __bfloat162float(xr[i]) * inv_h;
            const float hs_old = h_sum[i];
            hs_sq = fmaf(hs_old, hs_old, hs_sq);
            dot_hs = fmaf(h_hat, hs_old, dot_hs);
            h_sum[i] = hs_old + h_hat;
        }
        hs_sq = m3tis_ark::warp_sum(hs_sq);
        dot_hs = m3tis_ark::warp_sum(dot_hs);
        if (lane == 0) {
            smem_a[warp] = hs_sq;
            smem_b[warp] = dot_hs;
        }
        __syncthreads();
        if (warp == 0) {
            float tot_hs = (lane < 8) ? smem_a[lane] : 0.0f;
            float tot_dot = (lane < 8) ? smem_b[lane] : 0.0f;
            tot_hs = m3tis_ark::warp_sum(tot_hs);
            tot_dot = m3tis_ark::warp_sum(tot_dot);
            if (lane == 0) {
                const int32_t prev_cnt = t - S;
                const int32_t new_cnt = prev_cnt + 1;
                const float hnov_cur =
                    (prev_cnt > 0) ? fmaxf(1.0f - tot_dot / fmaxf(sqrtf(tot_hs), 1e-12f), 1e-4f) : 1e-4f;
                hns_reg += hnov_cur;
                hnq_reg += hnov_cur * hnov_cur;
                const float hn_m = hns_reg / (float)new_cnt;
                const float hn_sd = sqrtf(fmaxf(hnq_reg / (float)new_cnt - hn_m * hn_m, 1e-4f));
                const float z_hnov = fminf(fmaxf((hnov_cur - hn_m) / hn_sd, -4.0f), 4.0f);
                hnov_r_out[r] = hnov_scale * z_hnov;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        hnov_sum[0] = hns_reg;
        hnov_sq[0] = hnq_reg;
    }
}

// ============================================================================
// 8. Block-Exit Ark-GDN Single-Token Decode: Route + Block Evict + Ring Write (D=128).
// Zero host-GPU syncs, CUDA-graph-ready via ctrl_ptr[0] = offset.
// Launch: grid(nh_kv, 1, 1), block(128, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_decode_route_ring_d128(
    const __nv_bfloat16* __restrict__ k_norope,     // [nh_kv, 128]
    const __nv_bfloat16* __restrict__ k_exp,        // [nh_kv, 128]
    const __nv_bfloat16* __restrict__ v_cur,        // [nh_kv, 128]
    const __nv_bfloat16* __restrict__ k_r_cur,      // [nh_kv, 128]
    const __nv_bfloat16* __restrict__ v_r_cur,      // [nh_kv, 128]
    const float* __restrict__ gates_raw,            // [3*nh_kv + nh_q]: [a, b, router, mass]
    const float* __restrict__ a_log,                // [nh_kv]
    const float* __restrict__ dt_bias,              // [nh_kv]
    const float* __restrict__ b_proj_bias,          // [nh_kv]
    const float* __restrict__ router_proj_bias,     // [nh_kv]
    const float* __restrict__ router_stat_weights,  // [nh_kv, 3]
    const float* __restrict__ router_threshold,     // [nh_kv]
    // Mutable layer state:
    __nv_bfloat16* __restrict__ sink_k,             // [nh_kv, S, 128]
    __nv_bfloat16* __restrict__ sink_v,             // [nh_kv, S, 128]
    __nv_bfloat16* __restrict__ ring_k_exp,         // [nh_kv, W, 128]
    __nv_bfloat16* __restrict__ ring_v,             // [nh_kv, W, 128]
    __nv_bfloat16* __restrict__ ring_k_r,           // [nh_kv, W, 128]
    __nv_bfloat16* __restrict__ ring_v_r,           // [nh_kv, W, 128]
    float* __restrict__ ring_g,                     // [nh_kv, W]
    __nv_bfloat16* __restrict__ ring_beta,          // [nh_kv, W]
    int32_t* __restrict__ ring_pos,                 // [W]
    float* __restrict__ ring_win_mid,               // [nh_kv, W]
    float* __restrict__ ring_partial_score,         // [nh_kv, W]
    // Running router moments & decayed evicted count:
    float* __restrict__ k_sum,                      // [nh_kv, 128]
    float* __restrict__ knov_sum,                   // [nh_kv]
    float* __restrict__ knov_sq,                    // [nh_kv]
    float* __restrict__ vnorm_sum,                  // [nh_kv]
    float* __restrict__ vnorm_sq,                   // [nh_kv]
    float* __restrict__ rp_sum,                     // [nh_kv]
    float* __restrict__ rp_sq,                      // [nh_kv]
    const float* __restrict__ hnov_r_out,           // nullable [1]
    float* __restrict__ wmid_sum,                   // [nh_kv]
    float* __restrict__ wmid_sq,                    // [nh_kv]
    float* __restrict__ blk_sum,                    // [nh_kv]
    float* __restrict__ blk_sq,                     // [nh_kv]
    uint8_t* __restrict__ pending_keep_block,       // [nh_kv]
    float* __restrict__ d_eff,                      // [nh_kv]
    // Paged global KV pool:
    __nv_bfloat16* __restrict__ global_k_pool,      // [cap_blocks, kv_block_size, 128]
    __nv_bfloat16* __restrict__ global_v_pool,      // [cap_blocks, kv_block_size, 128]
    int32_t* __restrict__ block_table,              // [nh_kv, max_blocks_per_head]
    int32_t* __restrict__ kv_lens,                  // [nh_kv]
    int32_t* __restrict__ next_free_block,          // [1]
    // Scratch outputs for GDN eviction kernel:
    __nv_bfloat16* __restrict__ ev_k_r,             // [nh_kv, 128]
    __nv_bfloat16* __restrict__ ev_v_r,             // [nh_kv, 128]
    float* __restrict__ ev_g,                       // [nh_kv]
    __nv_bfloat16* __restrict__ ev_beta,            // [nh_kv]
    uint8_t* __restrict__ ev_keep,                  // [nh_kv]
    // Scalars:
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t B_span,
    int32_t kv_block_size,
    int32_t max_blocks_per_head,
    int32_t cap_blocks,
    int32_t pos0,
    int32_t force_mode, // 0=learned, 1=window_only, 2=no_gdn
    float threshold_scale,
    int32_t router_sem_zscore,
    float router_sem_scale,
    int32_t min_evict_pos,
    const int32_t* __restrict__ ctrl_ptr,
    // V5 optional router MLP, lag-1 Bayesian prior, 2-token straddle carry, and short-ctx skip:
    const __nv_bfloat16* __restrict__ router_mlp_b,       // nullable [nh_kv, router_mlp_rank]
    const float* __restrict__ router_blk_prior_mean,      // nullable [nh_kv]
    const float* __restrict__ router_blk_prior_std,       // nullable [nh_kv]
    float* __restrict__ prev_blk_tail,                    // [nh_kv]
    int32_t router_mlp_rank,
    int32_t mlp_off,
    float router_prior_count,
    float router_block_carry,
    int32_t skip_gdn
) {
    const int hkv = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    if (hkv >= nh_kv) return;
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;

    // 1. Sink prefix: offset < S
    if (offset < S) {
        const size_t dst = ((size_t)hkv * S + offset) * 128 + d;
        sink_k[dst] = k_exp[(size_t)hkv * 128 + d];
        sink_v[dst] = v_cur[(size_t)hkv * 128 + d];
        return;
    }

    __shared__ float smem[4];
    __shared__ int32_t sh_phys;
    __shared__ int32_t sh_off;
    __shared__ uint8_t sh_keep;

    // 2. Ring eviction: offset >= S + W
    if (offset >= S + W) {
        const int32_t j_evict = offset - W;
        const int32_t ev_slot = (j_evict - S) % W;

        if (d == 0) {
            if ((j_evict - S) % B_span == 0) {
                const int32_t b_idx = (j_evict - S) / B_span;
                int32_t w_cnt = b_idx * B_span;
                float ws = wmid_sum[hkv];
                float wq = wmid_sq[hkv];
                const float w1 = router_stat_weights[hkv * 3 + 1];
                const int k_pool = (B_span >= 2) ? 2 : 1;
                float top1 = m3tis_ark::NEG_INF;
                float top2 = m3tis_ark::NEG_INF;
                float tail_max = m3tis_ark::NEG_INF;
                for (int bi = 0; bi < B_span; ++bi) {
                    const int slot_bi = (j_evict + bi - S) % W;
                    const float wm_log = logf(ring_win_mid[(size_t)hkv * W + slot_bi] + 1e-4f);
                    w_cnt += 1;
                    ws += wm_log;
                    wq += wm_log * wm_log;
                    const float mean = ws / (float)w_cnt;
                    const float std = sqrtf(fmaxf(wq / (float)w_cnt - mean * mean, 1e-4f));
                    const float z_wm = fminf(fmaxf((wm_log - mean) / std, -4.0f), 4.0f);
                    const float sc = ring_partial_score[(size_t)hkv * W + slot_bi] + w1 * z_wm;
                    if (sc >= top1) {
                        top2 = top1;
                        top1 = sc;
                    } else if (sc > top2) {
                        top2 = sc;
                    }
                    if (bi >= B_span - k_pool) {
                        tail_max = fmaxf(tail_max, sc);
                    }
                }
                wmid_sum[hkv] = ws;
                wmid_sq[hkv] = wq;
                float blk_score = (B_span >= 2) ? (0.5f * (top1 + top2)) : top1;
                if (router_block_carry > 0.0f) {
                    blk_score += router_block_carry * prev_blk_tail[hkv];
                }
                prev_blk_tail[hkv] = fmaxf(tail_max, 0.0f);
                float bs = blk_sum[hkv];
                float bq = blk_sq[hkv];
                const float z_blk = m3tis_ark::compute_z_blk_v5(
                    blk_score, b_idx, bs, bq, router_prior_count,
                    router_blk_prior_mean, router_blk_prior_std, hkv
                );
                blk_sum[hkv] = bs;
                blk_sq[hkv] = bq;
                const uint8_t force_keep = (min_evict_pos > 0 && j_evict < min_evict_pos) ? 1u : 0u;
                pending_keep_block[hkv] =
                    (force_mode == 1) ? 0u : ((force_keep != 0u || z_blk >= router_threshold[hkv] * threshold_scale) ? 1u : 0u);
            }
            sh_keep = pending_keep_block[hkv];
        }
        __syncthreads();

        const uint8_t keep_j = sh_keep;
        const size_t ev_vec_off = ((size_t)hkv * W + ev_slot) * 128 + d;
        if (skip_gdn == 0) {
            ev_k_r[(size_t)hkv * 128 + d] = ring_k_r[ev_vec_off];
            ev_v_r[(size_t)hkv * 128 + d] = ring_v_r[ev_vec_off];
        }
        if (d == 0) {
            const float g_ev = ring_g[(size_t)hkv * W + ev_slot];
            ev_g[hkv] = g_ev;
            ev_beta[hkv] = ring_beta[(size_t)hkv * W + ev_slot];
            ev_keep[hkv] = keep_j;
            d_eff[hkv] = d_eff[hkv] * expf(fmaxf(g_ev, -80.0f)) + ((keep_j != 0) ? 0.0f : 1.0f);
        }

        if (keep_j != 0) {
            if (d == 0) {
                const int32_t pos_g = kv_lens[hkv];
                const int32_t l_blk = pos_g / kv_block_size;
                const int32_t off_in_blk = pos_g % kv_block_size;
                int32_t phys = -1;
                if (l_blk < max_blocks_per_head) {
                    if (off_in_blk == 0) {
                        phys = atomicAdd(next_free_block, 1);
                        if (phys < cap_blocks) {
                            block_table[(size_t)hkv * max_blocks_per_head + l_blk] = phys;
                        }
                    } else {
                        phys = block_table[(size_t)hkv * max_blocks_per_head + l_blk];
                    }
                    if (phys >= 0 && phys < cap_blocks) {
                        kv_lens[hkv] = pos_g + 1;
                    } else {
                        phys = -1;
                    }
                }
                sh_phys = phys;
                sh_off = off_in_blk;
            }
            __syncthreads();
            if (sh_phys >= 0) {
                const size_t dst = ((size_t)sh_phys * kv_block_size + sh_off) * 128 + d;
                global_k_pool[dst] = ring_k_exp[ev_vec_off];
                global_v_pool[dst] = ring_v[ev_vec_off];
            }
        }
        __syncthreads();
    }

    // 3. Current token write-time router features (k_nov, v_norm, router_proj) + ring write
    const float kn_v = __bfloat162float(k_norope[(size_t)hkv * 128 + d]);
    const float v_v = __bfloat162float(v_cur[(size_t)hkv * 128 + d]);

    const float kn_sq = m3tis_ark::block_sum_128(kn_v * kn_v, smem);
    const float k_hat = kn_v / fmaxf(sqrtf(kn_sq), 1e-12f);

    const float ks_old = k_sum[(size_t)hkv * 128 + d];
    const float ks_sq = m3tis_ark::block_sum_128(ks_old * ks_old, smem);
    const float dot_ks = m3tis_ark::block_sum_128(k_hat * ks_old, smem);
    const float v_sq = m3tis_ark::block_sum_128(v_v * v_v, smem);

    k_sum[(size_t)hkv * 128 + d] = ks_old + k_hat;

    const int32_t cur_slot = (offset - S) % W;
    if (d == 0) {
        const int32_t prev_cnt = offset - S;
        const int32_t new_cnt = prev_cnt + 1;
        const float knov_cur =
            (prev_cnt > 0) ? fmaxf(1.0f - dot_ks / fmaxf(sqrtf(ks_sq), 1e-12f), 1e-4f) : 1e-4f;
        const float kns = knov_sum[hkv] + knov_cur;
        const float knq = knov_sq[hkv] + knov_cur * knov_cur;
        knov_sum[hkv] = kns;
        knov_sq[hkv] = knq;
        const float kn_m = kns / (float)new_cnt;
        const float kn_sd = sqrtf(fmaxf(knq / (float)new_cnt - kn_m * kn_m, 1e-4f));
        const float z_knov = fminf(fmaxf((knov_cur - kn_m) / kn_sd, -4.0f), 4.0f);

        const float vnorm_log = logf(sqrtf(v_sq) + 1e-4f);
        const float vns = vnorm_sum[hkv] + vnorm_log;
        const float vnq = vnorm_sq[hkv] + vnorm_log * vnorm_log;
        vnorm_sum[hkv] = vns;
        vnorm_sq[hkv] = vnq;
        const float vn_m = vns / (float)new_cnt;
        const float vn_sd = sqrtf(fmaxf(vnq / (float)new_cnt - vn_m * vn_m, 1e-4f));
        const float z_vnorm = fminf(fmaxf((vnorm_log - vn_m) / vn_sd, -4.0f), 4.0f);

        float r_raw = __bfloat162float(__float2bfloat16_rn(gates_raw[2 * nh_kv + hkv] + router_proj_bias[hkv]));
        r_raw = m3tis_ark::add_router_mlp_residual(r_raw, gates_raw, mlp_off, router_mlp_rank, router_mlp_b, hkv);
        float r_sem;
        if (router_sem_zscore != 0) {
            const float rps = rp_sum[hkv] + r_raw;
            const float rpq = rp_sq[hkv] + r_raw * r_raw;
            rp_sum[hkv] = rps;
            rp_sq[hkv] = rpq;
            const float rp_m = rps / (float)new_cnt;
            const float rp_sd = sqrtf(fmaxf(rpq / (float)new_cnt - rp_m * rp_m, 1e-4f));
            const float z_rp = fminf(fmaxf((r_raw - rp_m) / rp_sd, -4.0f), 4.0f);
            r_sem = router_sem_scale * z_rp;
        } else {
            r_sem = router_sem_scale * tanhf(r_raw);
        }
        const float r_hnov = (hnov_r_out != nullptr) ? hnov_r_out[0] : 0.0f;
        const float w0 = router_stat_weights[hkv * 3 + 0];
        const float w2 = router_stat_weights[hkv * 3 + 2];
        const float partial_cur = r_sem + w0 * z_knov + w2 * z_vnorm + r_hnov;

        const float a_val = __bfloat162float(__float2bfloat16_rn(gates_raw[hkv]));
        const float g_cur = -expf(a_log[hkv]) * m3tis_ark::softplus_f32(a_val + dt_bias[hkv]);
        const float b_val = __bfloat162float(__float2bfloat16_rn(gates_raw[nh_kv + hkv] + b_proj_bias[hkv]));
        const __nv_bfloat16 beta_cur = __float2bfloat16_rn(m3tis_ark::sigmoid_f32(b_val));

        ring_g[(size_t)hkv * W + cur_slot] = g_cur;
        ring_beta[(size_t)hkv * W + cur_slot] = beta_cur;
        ring_win_mid[(size_t)hkv * W + cur_slot] = 0.0f;
        ring_partial_score[(size_t)hkv * W + cur_slot] = partial_cur;
        if (hkv == 0) ring_pos[cur_slot] = offset;
    }

    const size_t cur_vec_off = ((size_t)hkv * W + cur_slot) * 128 + d;
    ring_k_exp[cur_vec_off] = k_exp[(size_t)hkv * 128 + d];
    ring_v[cur_vec_off] = v_cur[(size_t)hkv * 128 + d];
    if (skip_gdn == 0) {
        ring_k_r[cur_vec_off] = k_r_cur[(size_t)hkv * 128 + d];
        ring_v_r[cur_vec_off] = v_r_cur[(size_t)hkv * 128 + d];
    }
}

// ============================================================================
// 9. Fused Register-Resident GDN Eviction Update + All-G Query Readout (D=128).
// Reads gdn_state[hkv, 128, 128] ONCE into registers, updates on exiting token,
// updates d_eff[hkv], reads out all G query heads from registers, writes state ONCE!
// Launch: grid(nh_kv, 4, 1), block(32, 4, 1)
// ============================================================================
__global__ void __launch_bounds__(128) m3tis_ark_gdn_decode_evict_and_readout_d128(
    const __nv_bfloat16* __restrict__ q_r,        // [nh_q, 128]
    const __nv_bfloat16* __restrict__ ev_k_r,     // [nh_kv, 128]
    const __nv_bfloat16* __restrict__ ev_v_r,     // [nh_kv, 128]
    const float* __restrict__ ev_g,               // [nh_kv]
    const __nv_bfloat16* __restrict__ ev_beta,    // [nh_kv]
    const uint8_t* __restrict__ ev_keep,          // [nh_kv]
    const float* __restrict__ gdn_scale,          // [nh_q, 128]
    float* __restrict__ gdn_state,                // [nh_kv, 128, 128]
    const float* __restrict__ d_eff,              // [nh_kv] (already updated by decode_route_ring)
    float* __restrict__ o_gdn_out,                // [nh_q, 128]
    int32_t nh_q,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t force_mode,
    const int32_t* __restrict__ ctrl_ptr,
    int32_t allow_neg_eigval,
    int32_t min_evict_pos
) {
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;
    if (offset < S + W || (force_mode != 1 && min_evict_pos > 0 && offset < min_evict_pos + W)) return;

    const int hkv = blockIdx.x;
    const int v_blk = blockIdx.y; // 0..3
    const int tx = threadIdx.x;   // 0..31 -> V col offset
    const int ty = threadIdx.y;   // 0..3  -> 32 rows of K
    const int tid = ty * 32 + tx; // 0..127
    const int v_col = v_blk * 32 + tx;
    const int G = nh_q / nh_kv;

    const size_t s_base = (size_t)hkv * (128 * 128);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        s_reg[j] = gdn_state[s_base + (size_t)(ty * 32 + j) * 128 + v_col];
    }

    __shared__ float k_sh[128];
    __shared__ float q_sh[128];
    __shared__ float red[4][32];

    const float g_ev = ev_g[hkv];
    const uint8_t keep_j = ev_keep[hkv];
    const float decay = expf(g_ev);
    if (keep_j != 0) {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int k_idx = ty * 32 + j;
            s_reg[j] *= decay;
            gdn_state[s_base + (size_t)k_idx * 128 + v_col] = s_reg[j];
        }
    } else {
        const float kv = __bfloat162float(ev_k_r[(size_t)hkv * 128 + tid]);
        const float k2 = m3tis_ark::warp_sum(kv * kv);
        if (tx == 0) red[ty][0] = k2;
        __syncthreads();
        const float k_norm = rsqrtf(red[0][0] + red[1][0] + red[2][0] + red[3][0] + 1e-6f);
        k_sh[tid] = kv * k_norm;
        __syncthreads();

        const float beta_scale = (allow_neg_eigval != 0) ? 2.0f : 1.0f;
        const float beta_eff = __bfloat162float(ev_beta[hkv]) * beta_scale;

        float kv_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            s_reg[j] *= decay;
            kv_part = fmaf(s_reg[j], k_sh[ty * 32 + j], kv_part);
        }
        red[ty][tx] = kv_part;
        __syncthreads();

        const float kv_mem = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
        const float v_val = __bfloat162float(ev_v_r[(size_t)hkv * 128 + v_col]);
        const float delta = (v_val - kv_mem) * beta_eff;

#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int k_idx = ty * 32 + j;
            s_reg[j] = fmaf(k_sh[k_idx], delta, s_reg[j]);
            gdn_state[s_base + (size_t)k_idx * 128 + v_col] = s_reg[j];
        }
    }

    const float d_new = d_eff[hkv];
    if (force_mode != 0 || d_new <= 1e-6f) return;

    // Read out all G query heads directly from registers!
    for (int g = 0; g < G; ++g) {
        const int hq = hkv * G + g;
        const float qv = __bfloat162float(q_r[(size_t)hq * 128 + tid]);
        const float q2 = m3tis_ark::warp_sum(qv * qv);
        __syncthreads();
        if (tx == 0) red[ty][0] = q2;
        __syncthreads();
        const float q_sum = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        const float q_inv = (1.0f / fmaxf(sqrtf(q_sum), 1e-12f)) * m3tis_ark::INV_SQRT_128;
        q_sh[tid] = qv * q_inv;
        __syncthreads();

        float o_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            o_part = fmaf(s_reg[j], q_sh[ty * 32 + j], o_part);
        }
        red[ty][tx] = o_part;
        __syncthreads();

        if (ty == 0) {
            const float o_val = (red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx]) *
                                gdn_scale[(size_t)hq * 128 + v_col];
            o_gdn_out[(size_t)hq * 128 + v_col] = o_val;
        }
    }
}

// ============================================================================
// 10. Decode Base Softmax Attention (Sinks U Active Ring) + win_mid Accumulation (D=128).
// One CTA per KV head (handles all G query heads -> zero atomics for win_mid!).
// Supports up to S + W <= 256.
// Launch: grid(nh_kv, 1, 1), block(128, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_decode_base_attn_winmid_d128(
    const __nv_bfloat16* __restrict__ q_exp,      // [nh_q, 128]
    const __nv_bfloat16* __restrict__ sink_k,     // [nh_kv, S, 128]
    const __nv_bfloat16* __restrict__ sink_v,     // [nh_kv, S, 128]
    const __nv_bfloat16* __restrict__ ring_k_exp, // [nh_kv, W, 128]
    const __nv_bfloat16* __restrict__ ring_v,     // [nh_kv, W, 128]
    const int32_t* __restrict__ ring_pos,         // [W]
    float* __restrict__ ring_win_mid,             // [nh_kv, W]
    float* __restrict__ o_base_out,               // [nh_q, 128]
    float* __restrict__ lse_base_out,             // [nh_q]
    int32_t nh_q,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t win_min_d,
    int32_t win_obs_w,
    int32_t pos0,
    float attn_scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int hkv = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    if (hkv >= nh_kv) return;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int G = nh_q / nh_kv;
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;

    const int sink_len = min(offset + 1, S);
    const int j_lo = max(S, offset - W + 1);
    const int n_ring = (offset < S) ? 0 : (offset - j_lo + 1);
    const int total_k = sink_len + n_ring;

    __shared__ float sc_sh[256];
    __shared__ float p_ring_sum[256];
    __shared__ float smem[4];

    for (int i = tid; i < n_ring; i += 128) p_ring_sum[i] = 0.0f;
    __syncthreads();

    const __nv_bfloat16* sk_base = sink_k + (size_t)hkv * S * 128;
    const __nv_bfloat16* sv_base = sink_v + (size_t)hkv * S * 128;
    const __nv_bfloat16* rk_base = ring_k_exp + (size_t)hkv * W * 128;
    const __nv_bfloat16* rv_base = ring_v + (size_t)hkv * W * 128;

    for (int g = 0; g < G; ++g) {
        const int hq = hkv * G + g;
        float q0, q1, q2, q3;
        m3tis_ark::load_bf16x4(q_exp + (size_t)hq * 128 + lane * 4, q0, q1, q2, q3);

        for (int idx = warp; idx < total_k; idx += 4) {
            const __nv_bfloat16* k_ptr;
            if (idx < sink_len) {
                k_ptr = sk_base + (size_t)idx * 128 + lane * 4;
            } else {
                const int slot = (j_lo + (idx - sink_len) - S) % W;
                k_ptr = rk_base + (size_t)slot * 128 + lane * 4;
            }
            float k0, k1, k2, k3;
            m3tis_ark::load_bf16x4(k_ptr, k0, k1, k2, k3);
            float dot = m3tis_ark::warp_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))) * attn_scale;
            if (lane == 0) sc_sh[idx] = dot;
        }
        __syncthreads();

        // Max across total_k
        float local_m = m3tis_ark::NEG_INF;
        for (int idx = tid; idx < total_k; idx += 128) {
            local_m = fmaxf(local_m, sc_sh[idx]);
        }
        local_m = m3tis_ark::warp_max(local_m);
        if (lane == 0) smem[warp] = local_m;
        __syncthreads();
        const float max_sc = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        __syncthreads();

        // Exp & sum
        float local_s = 0.0f;
        for (int idx = tid; idx < total_k; idx += 128) {
            float e = expf(sc_sh[idx] - max_sc);
            sc_sh[idx] = e;
            local_s += e;
        }
        const float sum_e = m3tis_ark::block_sum_128(local_s, smem);
        const float inv_s = 1.0f / fmaxf(sum_e, 1e-30f);
        if (tid == 0) {
            lse_base_out[hq] = max_sc + logf(fmaxf(sum_e, 1e-30f));
        }

        for (int idx = tid; idx < total_k; idx += 128) {
            float p = sc_sh[idx] * inv_s;
            sc_sh[idx] = p;
            if (idx >= sink_len) {
                p_ring_sum[idx - sink_len] += p;
            }
        }
        __syncthreads();

        // Accumulate V in chronological order (matching prefill_base_attn_d128 to 0 ULP)
        float acc = 0.0f;
        for (int idx = 0; idx < sink_len; ++idx) {
            acc = fmaf(sc_sh[idx], __bfloat162float(sv_base[(size_t)idx * 128 + tid]), acc);
        }
        for (int idx = 0; idx < n_ring; ++idx) {
            const int slot = (j_lo + idx - S) % W;
            acc = fmaf(sc_sh[sink_len + idx], __bfloat162float(rv_base[(size_t)slot * 128 + tid]), acc);
        }
        o_base_out[(size_t)hq * 128 + tid] = acc;
        __syncthreads();
    }

    // Update ring_win_mid for slots inside [win_min_d, win_obs_w)
    if (n_ring > 0) {
        const float inv_g = 1.0f / (float)G;
        for (int idx = tid; idx < n_ring; idx += 128) {
            const int32_t j = j_lo + idx;
            const int32_t dist = offset - j;
            if (dist >= win_min_d && dist < win_obs_w) {
                const int slot = (j - S) % W;
                ring_win_mid[(size_t)hkv * W + slot] += p_ring_sum[idx] * inv_g;
            }
        }
    }
}

// ============================================================================
// 11. GQA-Grouped Decode Paged Global Split-KV FlashDecoding (D=128).
// Loads each paged KV token ONCE from HBM across up to 4 query heads sharing `hkv`!
// Launch: grid(nh_kv, num_splits, 1), block(128, 1, 1)
// ============================================================================
__global__ void __launch_bounds__(128) m3tis_ark_gdn_decode_global_split_d128(
    const __nv_bfloat16* __restrict__ q_exp,         // [nh_q, 128]
    const __nv_bfloat16* __restrict__ global_k_pool, // [cap_blocks, kv_block_size, 128]
    const __nv_bfloat16* __restrict__ global_v_pool, // [cap_blocks, kv_block_size, 128]
    const int32_t* __restrict__ block_table,         // [nh_kv, max_blocks_per_head]
    const int32_t* __restrict__ kv_lens,             // [nh_kv]
    float* __restrict__ o_part,                      // [nh_q, num_splits, 128]
    float* __restrict__ lse_part,                    // [nh_q, num_splits]
    int32_t nh_q,
    int32_t nh_kv,
    int32_t num_splits,
    int32_t kv_block_size,
    int32_t max_blocks_per_head,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t force_mode,
    float attn_scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int hkv = blockIdx.x;
    const int sp = blockIdx.y;
    if (hkv >= nh_kv || sp >= num_splits) return;
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;
    const int G = nh_q / nh_kv;
    const int kv_len = (force_mode == 1 || offset < S + W) ? 0 : kv_lens[hkv];

    const int tid = threadIdx.x;
    const int chunk = (kv_len > 0) ? ((kv_len + num_splits - 1) / num_splits) : 0;
    const int t_lo = sp * chunk;
    const int t_hi = min(t_lo + chunk, kv_len);
    if (kv_len <= 0 || t_lo >= t_hi) {
        for (int g = 0; g < G; ++g) {
            const int out_idx = (hkv * G + g) * num_splits + sp;
            if (tid == 0) lse_part[out_idx] = m3tis_ark::NEG_INF;
            o_part[(size_t)out_idx * 128 + tid] = 0.0f;
        }
        return;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t* bt = block_table + (size_t)hkv * max_blocks_per_head;
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_acc[4 * 128];

    for (int g_base = 0; g_base < G; g_base += 4) {
        const int g_cnt = min(4, G - g_base);
        float q0[4], q1[4], q2[4], q3[4];
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m_w[4] = {m3tis_ark::NEG_INF, m3tis_ark::NEG_INF, m3tis_ark::NEG_INF, m3tis_ark::NEG_INF};
        float l_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < g_cnt) {
                const int hq = hkv * G + g_base + gi;
                m3tis_ark::load_bf16x4(q_exp + (size_t)hq * 128 + lane * 4, q0[gi], q1[gi], q2[gi], q3[gi]);
            } else {
                q0[gi] = q1[gi] = q2[gi] = q3[gi] = 0.0f;
            }
        }

        for (int t = t_lo + warp; t < t_hi; t += 4) {
            const int l_blk = t / kv_block_size;
            const int off = t - l_blk * kv_block_size;
            const int phys = bt[l_blk];
            const size_t kv_off = ((size_t)phys * kv_block_size + off) * 128 + lane * 4;

            float k0, k1, k2, k3;
            float v0, v1, v2, v3;
            m3tis_ark::load_bf16x4(global_k_pool + kv_off, k0, k1, k2, k3);
            m3tis_ark::load_bf16x4(global_v_pool + kv_off, v0, v1, v2, v3);
#pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                if (gi < g_cnt) {
                    float dot = m3tis_ark::warp_sum(
                        fmaf(q0[gi], k0, fmaf(q1[gi], k1, fmaf(q2[gi], k2, q3[gi] * k3)))
                    ) * attn_scale;
                    float m_new = fmaxf(m_w[gi], dot);
                    float alpha = (m_w[gi] > m3tis_ark::VALID_LSE) ? expf(m_w[gi] - m_new) : 0.0f;
                    float p = expf(dot - m_new);
                    l_w[gi] = l_w[gi] * alpha + p;
                    m_w[gi] = m_new;
                    a0[gi] = fmaf(p, v0, a0[gi] * alpha);
                    a1[gi] = fmaf(p, v1, a1[gi] * alpha);
                    a2[gi] = fmaf(p, v2, a2[gi] * alpha);
                    a3[gi] = fmaf(p, v3, a3[gi] * alpha);
                }
            }
        }

        for (int gi = 0; gi < g_cnt; ++gi) {
            const int out_idx = (hkv * G + g_base + gi) * num_splits + sp;
            m3tis_ark::reduce_4warp_attn_d128(
                m_w[gi], l_w[gi], a0[gi], a1[gi], a2[gi], a3[gi], sh_m, sh_l, sh_acc,
                o_part + (size_t)out_idx * 128,
                lse_part + out_idx
            );
            __syncthreads();
        }
    }
}

// ============================================================================
// 12. Decode Final Merge: Base + Paged Global Splits -> (o_E, lse_E) + Partition-Ratio GDN Merge!
// Launch: grid(nh_q, 1, 1), block(128, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_decode_final_merge_d128(
    const float* __restrict__ o_base,         // [nh_q, 128]
    const float* __restrict__ lse_base,       // [nh_q]
    const float* __restrict__ o_part,         // [nh_q, num_splits, 128]
    const float* __restrict__ lse_part,       // [nh_q, num_splits]
    const float* __restrict__ o_gdn,          // [nh_q, 128]
    const float* __restrict__ d_eff,          // [nh_kv]
    const float* __restrict__ gates_raw,      // [3*nh_kv + nh_q]
    const float* __restrict__ mass_proj_bias, // [nh_q]
    const float* __restrict__ raw_mass_scale, // [nh_q]
    __nv_bfloat16* __restrict__ out_bf16,     // [nh_q, 128]
    int32_t nh_q,
    int32_t nh_kv,
    int32_t num_splits,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t force_mode,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int hq = blockIdx.x;
    const int d = threadIdx.x;
    if (hq >= nh_q) return;
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;
    const int hkv = hq / (nh_q / nh_kv);

    float m_all = lse_base[hq];
    for (int sp = 0; sp < num_splits; ++sp) {
        m_all = fmaxf(m_all, lse_part[hq * num_splits + sp]);
    }
    float o_E = 0.0f;
    float lse_E = m3tis_ark::NEG_INF;
    if (m_all > m3tis_ark::VALID_LSE) {
        float wb = (lse_base[hq] > m3tis_ark::VALID_LSE) ? expf(lse_base[hq] - m_all) : 0.0f;
        float z = wb;
        float acc = wb * o_base[(size_t)hq * 128 + d];
        for (int sp = 0; sp < num_splits; ++sp) {
            float lse = lse_part[hq * num_splits + sp];
            if (lse > m3tis_ark::VALID_LSE) {
                float w = expf(lse - m_all);
                z += w;
                acc = fmaf(w, o_part[((size_t)hq * num_splits + sp) * 128 + d], acc);
            }
        }
        float z_safe = fmaxf(z, 1e-30f);
        o_E = acc / z_safe;
        lse_E = m_all + logf(z_safe);
    }

    float o_merged = o_E;
    const float d_val = (offset < S + W) ? 0.0f : d_eff[hkv];
    if (force_mode == 0 && d_val > 1e-6f && lse_E > m3tis_ark::VALID_LSE) {
        const float s_gdn = __bfloat162float(__float2bfloat16_rn(gates_raw[3 * nh_kv + hq] + mass_proj_bias[hq]));
        const float ms = m3tis_ark::softplus_f32(raw_mass_scale[hq]);
        const float log_d = log1pf(fmaxf(d_val, 0.0f));
        const float w_E = m3tis_ark::sigmoid_f32(ms * (lse_E - log_d - s_gdn));
        o_merged = w_E * o_E + (1.0f - w_E) * o_gdn[(size_t)hq * 128 + d];
    }
    out_bf16[(size_t)hq * 128 + d] = __float2bfloat16_rn(o_merged);
}

// ============================================================================
// 13. Chunked Prefill Step 1: Parallel Base Attention (Sinks U Local W) + p_loc_kv (D=128).
// Reads pre-chunk sink/ring without mutating them; zero atomics!
// Launch: grid(C, nh_kv, 1), block(128, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_prefill_base_attn_d128(
    const __nv_bfloat16* __restrict__ q_exp,      // [C, nh_q, 128]
    const __nv_bfloat16* __restrict__ k_exp,      // [C, nh_kv, 128]
    const __nv_bfloat16* __restrict__ v_cur,      // [C, nh_kv, 128]
    const __nv_bfloat16* __restrict__ sink_k,     // [nh_kv, S, 128]
    const __nv_bfloat16* __restrict__ sink_v,     // [nh_kv, S, 128]
    const __nv_bfloat16* __restrict__ ring_k_exp, // [nh_kv, W, 128]
    const __nv_bfloat16* __restrict__ ring_v,     // [nh_kv, W, 128]
    float* __restrict__ o_base_out,               // [C, nh_q, 128]
    float* __restrict__ lse_base_out,             // [C, nh_q]
    float* __restrict__ p_loc_kv_out,             // [C, nh_kv, W]
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    float attn_scale
) {
    const int r = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    if (r >= C || hkv >= nh_kv) return;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int G = nh_q / nh_kv;
    const int32_t t = pos0 + r;

    const int n_sink = min(t + 1, S);
    const int j_lo = max(S, t - W + 1);
    const int n_loc = (t >= S) ? (t - j_lo + 1) : 0;
    const int total_k = n_sink + n_loc;

    __shared__ float sc_sh[256];
    __shared__ float p_loc_sum[256];
    __shared__ float smem[4];

    for (int i = tid; i < W; i += 128) p_loc_sum[i] = 0.0f;
    __syncthreads();

    const __nv_bfloat16* sk_base = sink_k + (size_t)hkv * S * 128;
    const __nv_bfloat16* sv_base = sink_v + (size_t)hkv * S * 128;
    const __nv_bfloat16* rk_base = ring_k_exp + (size_t)hkv * W * 128;
    const __nv_bfloat16* rv_base = ring_v + (size_t)hkv * W * 128;

    auto key_ptr = [&](int idx, int col_off) -> const __nv_bfloat16* {
        const int j = (idx < n_sink) ? idx : (j_lo + (idx - n_sink));
        if (j < pos0) {
            if (j < S) return sk_base + (size_t)j * 128 + col_off;
            return rk_base + (size_t)((j - S) % W) * 128 + col_off;
        }
        return k_exp + ((size_t)(j - pos0) * nh_kv + hkv) * 128 + col_off;
    };
    auto val_ptr = [&](int idx, int col_off) -> const __nv_bfloat16* {
        const int j = (idx < n_sink) ? idx : (j_lo + (idx - n_sink));
        if (j < pos0) {
            if (j < S) return sv_base + (size_t)j * 128 + col_off;
            return rv_base + (size_t)((j - S) % W) * 128 + col_off;
        }
        return v_cur + ((size_t)(j - pos0) * nh_kv + hkv) * 128 + col_off;
    };

    for (int g = 0; g < G; ++g) {
        const int hq = hkv * G + g;
        float q0, q1, q2, q3;
        m3tis_ark::load_bf16x4(q_exp + ((size_t)r * nh_q + hq) * 128 + lane * 4, q0, q1, q2, q3);

        for (int idx = warp; idx < total_k; idx += 4) {
            float k0, k1, k2, k3;
            m3tis_ark::load_bf16x4(key_ptr(idx, lane * 4), k0, k1, k2, k3);
            float dot = m3tis_ark::warp_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))) * attn_scale;
            if (lane == 0) sc_sh[idx] = dot;
        }
        __syncthreads();

        float local_m = m3tis_ark::NEG_INF;
        for (int idx = tid; idx < total_k; idx += 128) local_m = fmaxf(local_m, sc_sh[idx]);
        local_m = m3tis_ark::warp_max(local_m);
        if (lane == 0) smem[warp] = local_m;
        __syncthreads();
        const float max_sc = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        __syncthreads();

        float local_s = 0.0f;
        for (int idx = tid; idx < total_k; idx += 128) {
            float e = expf(sc_sh[idx] - max_sc);
            sc_sh[idx] = e;
            local_s += e;
        }
        const float sum_e = m3tis_ark::block_sum_128(local_s, smem);
        const float inv_s = 1.0f / fmaxf(sum_e, 1e-30f);
        if (tid == 0) lse_base_out[(size_t)r * nh_q + hq] = max_sc + logf(fmaxf(sum_e, 1e-30f));

        for (int idx = tid; idx < total_k; idx += 128) {
            float p = sc_sh[idx] * inv_s;
            sc_sh[idx] = p;
            if (idx >= n_sink) {
                p_loc_sum[idx - n_sink] += p;
            }
        }
        __syncthreads();

        float acc = 0.0f;
        for (int idx = 0; idx < total_k; ++idx) {
            acc = fmaf(sc_sh[idx], __bfloat162float(*val_ptr(idx, tid)), acc);
        }
        o_base_out[((size_t)r * nh_q + hq) * 128 + tid] = acc;
        __syncthreads();
    }

    const float inv_g = 1.0f / (float)G;
    float* p_dst = p_loc_kv_out + ((size_t)r * nh_kv + hkv) * W;
    for (int u = tid; u < W; u += 128) {
        p_dst[u] = (u < n_loc) ? (p_loc_sum[u] * inv_g) : 0.0f;
    }
}

// ============================================================================
// 14. Chunked Prefill Step 2: Deterministic win_mid + Routing + Block Eviction to Paged KV.
// Does NOT overwrite ring_* yet (prefill_gdn_chunk reads pre-chunk ring_* next!).
// Launch: grid(nh_kv, 1, 1), block(128, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_prefill_route_evict_d128(
    const __nv_bfloat16* __restrict__ k_norope,     // [C, nh_kv, 128]
    const __nv_bfloat16* __restrict__ k_exp,        // [C, nh_kv, 128]
    const __nv_bfloat16* __restrict__ v_cur,        // [C, nh_kv, 128]
    const float* __restrict__ gates_raw,            // [C, gates_stride]
    const float* __restrict__ p_loc_kv,             // [C, nh_kv, W]
    const float* __restrict__ a_log,                // [nh_kv]
    const float* __restrict__ dt_bias,              // [nh_kv]
    const float* __restrict__ b_proj_bias,          // [nh_kv]
    const float* __restrict__ router_proj_bias,     // [nh_kv]
    const float* __restrict__ router_stat_weights,  // [nh_kv, 3]
    const float* __restrict__ router_threshold,     // [nh_kv]
    // Read-only pre-chunk ring state:
    const __nv_bfloat16* __restrict__ ring_k_exp,   // [nh_kv, W, 128]
    const __nv_bfloat16* __restrict__ ring_v,       // [nh_kv, W, 128]
    const float* __restrict__ ring_g,               // [nh_kv, W]
    const float* __restrict__ ring_win_mid,         // [nh_kv, W]
    const float* __restrict__ ring_partial_score,   // [nh_kv, W]
    // Mutable running moments, d_eff & paged KV pool:
    float* __restrict__ k_sum,                      // [nh_kv, 128]
    float* __restrict__ knov_sum,                   // [nh_kv]
    float* __restrict__ knov_sq,                    // [nh_kv]
    float* __restrict__ vnorm_sum,                  // [nh_kv]
    float* __restrict__ vnorm_sq,                   // [nh_kv]
    float* __restrict__ rp_sum,                     // [nh_kv]
    float* __restrict__ rp_sq,                      // [nh_kv]
    const float* __restrict__ hnov_r_out,           // nullable [C]
    float* __restrict__ wmid_sum,                   // [nh_kv]
    float* __restrict__ wmid_sq,                    // [nh_kv]
    float* __restrict__ blk_sum,                    // [nh_kv]
    float* __restrict__ blk_sq,                     // [nh_kv]
    uint8_t* __restrict__ pending_keep_block,       // [nh_kv]
    float* __restrict__ d_eff,                      // [nh_kv]
    __nv_bfloat16* __restrict__ global_k_pool,      // [cap_blocks, kv_block_size, 128]
    __nv_bfloat16* __restrict__ global_v_pool,      // [cap_blocks, kv_block_size, 128]
    int32_t* __restrict__ block_table,              // [nh_kv, max_blocks_per_head]
    int32_t* __restrict__ kv_lens,                  // [nh_kv]
    int32_t* __restrict__ next_free_block,          // [1]
    // Chunk scratch outputs:
    float* __restrict__ chunk_win_mid,              // [nh_kv, W + C]
    float* __restrict__ chunk_partial,              // [nh_kv, W + C]
    float* __restrict__ chunk_g,                    // [C, nh_kv]
    __nv_bfloat16* __restrict__ chunk_beta,         // [C, nh_kv]
    uint8_t* __restrict__ ev_keep_chunk,            // [C, nh_kv]
    float* __restrict__ d_eff_chunk,                // [C, nh_kv]
    int32_t* __restrict__ global_frontier,          // [C, nh_kv]
    // Scalars:
    int32_t C,
    int32_t nh_kv,
    int32_t gates_stride,
    int32_t S,
    int32_t W,
    int32_t B_span,
    int32_t win_min_d,
    int32_t win_obs_w,
    int32_t kv_block_size,
    int32_t max_blocks_per_head,
    int32_t cap_blocks,
    int32_t pos0,
    int32_t force_mode,
    float threshold_scale,
    int32_t router_sem_zscore,
    float router_sem_scale,
    int32_t min_evict_pos,
    const __nv_bfloat16* __restrict__ router_mlp_b,
    const float* __restrict__ router_blk_prior_mean,
    const float* __restrict__ router_blk_prior_std,
    float* __restrict__ prev_blk_tail,
    int32_t router_mlp_rank,
    int32_t mlp_off,
    float router_prior_count,
    float router_block_carry
) {
    const int hkv = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    if (hkv >= nh_kv) return;

    const int span_len = W + C;
    float* c_wmid = chunk_win_mid + (size_t)hkv * span_len;
    float* c_part = chunk_partial + (size_t)hkv * span_len;

    // 1. Initialize flat chunk_win_mid & chunk_partial for [pos0 - W .. pos0 + C)
    //    and accumulate p_loc_kv deterministically in ascending query order!
    const int prev_ring_lo = (pos0 > S) ? max(S, pos0 - W) : pos0;
    for (int u = d; u < span_len; u += 128) {
        const int32_t j = pos0 - W + u;
        float wm = 0.0f;
        float ps = 0.0f;
        if (j < pos0 && j >= prev_ring_lo) {
            const int slot = (j - S) % W;
            wm = ring_win_mid[(size_t)hkv * W + slot];
            ps = ring_partial_score[(size_t)hkv * W + slot];
        }
        if (j >= S) {
            const int t_lo = max(pos0, j + win_min_d);
            const int t_hi = min(pos0 + C, j + win_obs_w);
            for (int t = t_lo; t < t_hi; ++t) {
                const int r = t - pos0;
                const int j_lo = max(S, t - W + 1);
                const int loc_idx = j - j_lo;
                if (loc_idx >= 0 && loc_idx < W) {
                    wm += p_loc_kv[((size_t)r * nh_kv + hkv) * W + loc_idx];
                }
            }
        }
        c_wmid[u] = wm;
        c_part[u] = ps;
    }
    __syncthreads();

    __shared__ float smem[4];
    __shared__ int32_t sh_phys;
    __shared__ int32_t sh_off;
    __shared__ uint8_t sh_keep;

    // Keep k_sum[hkv, d] hot in a register across the entire chunk!
    float ks_reg = k_sum[(size_t)hkv * 128 + d];
    float kns_reg = (d == 0) ? knov_sum[hkv] : 0.0f;
    float knq_reg = (d == 0) ? knov_sq[hkv] : 0.0f;
    float vns_reg = (d == 0) ? vnorm_sum[hkv] : 0.0f;
    float vnq_reg = (d == 0) ? vnorm_sq[hkv] : 0.0f;
    float rps_reg = (d == 0) ? rp_sum[hkv] : 0.0f;
    float rpq_reg = (d == 0) ? rp_sq[hkv] : 0.0f;
    float wms_reg = (d == 0) ? wmid_sum[hkv] : 0.0f;
    float wmq_reg = (d == 0) ? wmid_sq[hkv] : 0.0f;
    float blks_reg = (d == 0) ? blk_sum[hkv] : 0.0f;
    float blkq_reg = (d == 0) ? blk_sq[hkv] : 0.0f;
    float prev_tail_reg = (d == 0) ? prev_blk_tail[hkv] : 0.0f;
    float deff_reg = (d == 0) ? d_eff[hkv] : 0.0f;
    uint8_t pend_reg = pending_keep_block[hkv];

    const float w0 = router_stat_weights[hkv * 3 + 0];
    const float w1 = router_stat_weights[hkv * 3 + 1];
    const float w2 = router_stat_weights[hkv * 3 + 2];
    const float thr_eff = router_threshold[hkv] * threshold_scale;
    const float neg_exp_a = -expf(a_log[hkv]);
    const float dt_b = dt_bias[hkv];
    const float b_b = b_proj_bias[hkv];
    const float r_b = router_proj_bias[hkv];

    for (int r = 0; r < C; ++r) {
        const int32_t t = pos0 + r;
        if (t < S) {
            if (d == 0) {
                ev_keep_chunk[(size_t)r * nh_kv + hkv] = 0u;
                d_eff_chunk[(size_t)r * nh_kv + hkv] = 0.0f;
                global_frontier[(size_t)r * nh_kv + hkv] = 0;
            }
            continue;
        }

        // A. Ring eviction at t >= S + W
        if (t >= S + W) {
            const int32_t j_evict = t - W;
            if (d == 0) {
                if ((j_evict - S) % B_span == 0) {
                    const int32_t b_idx = (j_evict - S) / B_span;
                    int32_t w_cnt = b_idx * B_span;
                    const int k_pool = (B_span >= 2) ? 2 : 1;
                    float top1 = m3tis_ark::NEG_INF;
                    float top2 = m3tis_ark::NEG_INF;
                    float tail_max = m3tis_ark::NEG_INF;
                    for (int bi = 0; bi < B_span; ++bi) {
                        const int u_bi = (j_evict + bi) - pos0 + W;
                        const float wm_log = logf(c_wmid[u_bi] + 1e-4f);
                        w_cnt += 1;
                        wms_reg += wm_log;
                        wmq_reg += wm_log * wm_log;
                        const float mean = wms_reg / (float)w_cnt;
                        const float std = sqrtf(fmaxf(wmq_reg / (float)w_cnt - mean * mean, 1e-4f));
                        const float z_wm = fminf(fmaxf((wm_log - mean) / std, -4.0f), 4.0f);
                        const float sc = c_part[u_bi] + w1 * z_wm;
                        if (sc >= top1) {
                            top2 = top1;
                            top1 = sc;
                        } else if (sc > top2) {
                            top2 = sc;
                        }
                        if (bi >= B_span - k_pool) {
                            tail_max = fmaxf(tail_max, sc);
                        }
                    }
                    float blk_score = (B_span >= 2) ? (0.5f * (top1 + top2)) : top1;
                    if (router_block_carry > 0.0f) {
                        blk_score += router_block_carry * prev_tail_reg;
                    }
                    prev_tail_reg = fmaxf(tail_max, 0.0f);
                    const float z_blk = m3tis_ark::compute_z_blk_v5(
                        blk_score, b_idx, blks_reg, blkq_reg, router_prior_count,
                        router_blk_prior_mean, router_blk_prior_std, hkv
                    );
                    const uint8_t force_keep = (min_evict_pos > 0 && j_evict < min_evict_pos) ? 1u : 0u;
                    pend_reg = (force_mode == 1) ? 0u : ((force_keep != 0u || z_blk >= thr_eff) ? 1u : 0u);
                    pending_keep_block[hkv] = pend_reg;
                }
                sh_keep = pend_reg;
            }
            __syncthreads();
            const uint8_t keep_j = sh_keep;
            if (d == 0) {
                ev_keep_chunk[(size_t)r * nh_kv + hkv] = keep_j;
                const float g_ev = (j_evict < pos0)
                    ? ring_g[(size_t)hkv * W + ((j_evict - S) % W)]
                    : chunk_g[(size_t)(j_evict - pos0) * nh_kv + hkv];
                deff_reg = deff_reg * expf(fmaxf(g_ev, -80.0f)) + ((keep_j != 0) ? 0.0f : 1.0f);
                d_eff_chunk[(size_t)r * nh_kv + hkv] = deff_reg;
            }

            if (keep_j != 0) {
                if (d == 0) {
                    const int32_t pos_g = kv_lens[hkv];
                    const int32_t l_blk = pos_g / kv_block_size;
                    const int32_t off_in_blk = pos_g % kv_block_size;
                    int32_t phys = -1;
                    if (l_blk < max_blocks_per_head) {
                        if (off_in_blk == 0) {
                            phys = atomicAdd(next_free_block, 1);
                            if (phys < cap_blocks) {
                                block_table[(size_t)hkv * max_blocks_per_head + l_blk] = phys;
                            }
                        } else {
                            phys = block_table[(size_t)hkv * max_blocks_per_head + l_blk];
                        }
                        if (phys >= 0 && phys < cap_blocks) {
                            kv_lens[hkv] = pos_g + 1;
                        } else {
                            phys = -1;
                        }
                    }
                    sh_phys = phys;
                    sh_off = off_in_blk;
                }
                __syncthreads();
                if (sh_phys >= 0) {
                    const size_t dst = ((size_t)sh_phys * kv_block_size + sh_off) * 128 + d;
                    if (j_evict < pos0) {
                        const int ev_slot = (j_evict - S) % W;
                        const size_t src = ((size_t)hkv * W + ev_slot) * 128 + d;
                        global_k_pool[dst] = ring_k_exp[src];
                        global_v_pool[dst] = ring_v[src];
                    } else {
                        const size_t src = ((size_t)(j_evict - pos0) * nh_kv + hkv) * 128 + d;
                        global_k_pool[dst] = k_exp[src];
                        global_v_pool[dst] = v_cur[src];
                    }
                }
            }
        } else {
            if (d == 0) {
                ev_keep_chunk[(size_t)r * nh_kv + hkv] = 0u;
                d_eff_chunk[(size_t)r * nh_kv + hkv] = 0.0f;
            }
        }
        if (d == 0) global_frontier[(size_t)r * nh_kv + hkv] = kv_lens[hkv];

        // B. Current token write-time router features + g/beta
        const size_t cur_off = ((size_t)r * nh_kv + hkv) * 128 + d;
        const float kn_v = __bfloat162float(k_norope[cur_off]);
        const float v_v = __bfloat162float(v_cur[cur_off]);

        const float kn_sq = m3tis_ark::block_sum_128(kn_v * kn_v, smem);
        const float k_hat = kn_v / fmaxf(sqrtf(kn_sq), 1e-12f);
        const float ks_sq = m3tis_ark::block_sum_128(ks_reg * ks_reg, smem);
        const float dot_ks = m3tis_ark::block_sum_128(k_hat * ks_reg, smem);
        const float v_sq = m3tis_ark::block_sum_128(v_v * v_v, smem);
        ks_reg += k_hat;

        if (d == 0) {
            const int32_t prev_cnt = t - S;
            const int32_t new_cnt = prev_cnt + 1;
            const float knov_cur =
                (prev_cnt > 0) ? fmaxf(1.0f - dot_ks / fmaxf(sqrtf(ks_sq), 1e-12f), 1e-4f) : 1e-4f;
            kns_reg += knov_cur;
            knq_reg += knov_cur * knov_cur;
            const float kn_m = kns_reg / (float)new_cnt;
            const float kn_sd = sqrtf(fmaxf(knq_reg / (float)new_cnt - kn_m * kn_m, 1e-4f));
            const float z_knov = fminf(fmaxf((knov_cur - kn_m) / kn_sd, -4.0f), 4.0f);

            const float vnorm_log = logf(sqrtf(v_sq) + 1e-4f);
            vns_reg += vnorm_log;
            vnq_reg += vnorm_log * vnorm_log;
            const float vn_m = vns_reg / (float)new_cnt;
            const float vn_sd = sqrtf(fmaxf(vnq_reg / (float)new_cnt - vn_m * vn_m, 1e-4f));
            const float z_vnorm = fminf(fmaxf((vnorm_log - vn_m) / vn_sd, -4.0f), 4.0f);

            const float* gr = gates_raw + (size_t)r * gates_stride;
            float r_raw = __bfloat162float(__float2bfloat16_rn(gr[2 * nh_kv + hkv] + r_b));
            r_raw = m3tis_ark::add_router_mlp_residual(r_raw, gr, mlp_off, router_mlp_rank, router_mlp_b, hkv);
            float r_sem;
            if (router_sem_zscore != 0) {
                rps_reg += r_raw;
                rpq_reg += r_raw * r_raw;
                const float rp_m = rps_reg / (float)new_cnt;
                const float rp_sd = sqrtf(fmaxf(rpq_reg / (float)new_cnt - rp_m * rp_m, 1e-4f));
                const float z_rp = fminf(fmaxf((r_raw - rp_m) / rp_sd, -4.0f), 4.0f);
                r_sem = router_sem_scale * z_rp;
            } else {
                r_sem = router_sem_scale * tanhf(r_raw);
            }
            const float r_hnov = (hnov_r_out != nullptr) ? hnov_r_out[r] : 0.0f;
            c_part[W + r] = r_sem + w0 * z_knov + w2 * z_vnorm + r_hnov;

            const float a_val = __bfloat162float(__float2bfloat16_rn(gr[hkv]));
            chunk_g[(size_t)r * nh_kv + hkv] = neg_exp_a * m3tis_ark::softplus_f32(a_val + dt_b);
            const float b_val = __bfloat162float(__float2bfloat16_rn(gr[nh_kv + hkv] + b_b));
            chunk_beta[(size_t)r * nh_kv + hkv] =
                __float2bfloat16_rn(m3tis_ark::sigmoid_f32(b_val));
        }
        __syncthreads();
    }

    // Write back updated running moments
    k_sum[(size_t)hkv * 128 + d] = ks_reg;
    if (d == 0) {
        knov_sum[hkv] = kns_reg;
        knov_sq[hkv] = knq_reg;
        vnorm_sum[hkv] = vns_reg;
        vnorm_sq[hkv] = vnq_reg;
        if (router_sem_zscore != 0) {
            rp_sum[hkv] = rps_reg;
            rp_sq[hkv] = rpq_reg;
        }
        wmid_sum[hkv] = wms_reg;
        wmid_sq[hkv] = wmq_reg;
        blk_sum[hkv] = blks_reg;
        blk_sq[hkv] = blkq_reg;
        prev_blk_tail[hkv] = prev_tail_reg;
        d_eff[hkv] = deff_reg;
    }
}

// ============================================================================
// 15. Chunked Prefill Step 3: Register-Resident GDN Chunk (D=128).
// Loads gdn_state[hkv] ONCE into registers, steps all C tokens purely in registers,
// reads out all G query heads per token, writes gdn_state ONCE!
// Launch: grid(nh_kv, 4, 1), block(32, 4, 1)
// ============================================================================
__global__ void __launch_bounds__(128) m3tis_ark_gdn_prefill_gdn_chunk_d128(
    const __nv_bfloat16* __restrict__ q_r,        // [C, nh_q, 128]
    const __nv_bfloat16* __restrict__ k_r,        // [C, nh_kv, 128]
    const __nv_bfloat16* __restrict__ v_r,        // [C, nh_kv, 128]
    const float* __restrict__ chunk_g,            // [C, nh_kv]
    const __nv_bfloat16* __restrict__ chunk_beta, // [C, nh_kv]
    const uint8_t* __restrict__ ev_keep_chunk,    // [C, nh_kv]
    // Read-only pre-chunk ring:
    const __nv_bfloat16* __restrict__ ring_k_r,   // [nh_kv, W, 128]
    const __nv_bfloat16* __restrict__ ring_v_r,   // [nh_kv, W, 128]
    const float* __restrict__ ring_g,             // [nh_kv, W]
    const __nv_bfloat16* __restrict__ ring_beta,  // [nh_kv, W]
    const float* __restrict__ gdn_scale,          // [nh_q, 128]
    // Mutable state:
    float* __restrict__ gdn_state,                // [nh_kv, 128, 128]
    // Read-only per-token d_eff (computed by prefill_route_evict):
    const float* __restrict__ d_eff_chunk,        // [C, nh_kv]
    // Output:
    float* __restrict__ o_gdn_out,                // [C, nh_q, 128]
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t force_mode,
    int32_t allow_neg_eigval,
    int32_t min_evict_pos
) {
    // Fast path: no token in this chunk ever reaches S + W (or min_evict_pos + W)
    if (pos0 + C - 1 < S + W || (force_mode != 1 && min_evict_pos > 0 && pos0 + C - 1 < min_evict_pos + W)) return;

    const int hkv = blockIdx.x;
    const int v_blk = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 32 + tx;
    const int v_col = v_blk * 32 + tx;
    const int G = nh_q / nh_kv;

    const size_t s_base = (size_t)hkv * (128 * 128);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        s_reg[j] = gdn_state[s_base + (size_t)(ty * 32 + j) * 128 + v_col];
    }

    __shared__ float k_sh[128];
    __shared__ float q_sh[128];
    __shared__ float red[4][32];

    for (int r = 0; r < C; ++r) {
        const int32_t t = pos0 + r;
        if (t < S + W) continue;
        const int32_t j_evict = t - W;
        const uint8_t keep_j = ev_keep_chunk[(size_t)r * nh_kv + hkv];
        const float g_ev = (j_evict < pos0)
            ? ring_g[(size_t)hkv * W + ((j_evict - S) % W)]
            : chunk_g[(size_t)(j_evict - pos0) * nh_kv + hkv];
        const float decay = expf(g_ev);
        if (keep_j != 0) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s_reg[j] *= decay;
            }
        } else {
            float kv, v_val, beta_raw;
            if (j_evict < pos0) {
                const int ev_slot = (j_evict - S) % W;
                kv = __bfloat162float(ring_k_r[((size_t)hkv * W + ev_slot) * 128 + tid]);
                v_val = __bfloat162float(ring_v_r[((size_t)hkv * W + ev_slot) * 128 + v_col]);
                beta_raw = __bfloat162float(ring_beta[(size_t)hkv * W + ev_slot]);
            } else {
                const int rr = j_evict - pos0;
                kv = __bfloat162float(k_r[((size_t)rr * nh_kv + hkv) * 128 + tid]);
                v_val = __bfloat162float(v_r[((size_t)rr * nh_kv + hkv) * 128 + v_col]);
                beta_raw = __bfloat162float(chunk_beta[(size_t)rr * nh_kv + hkv]);
            }

            const float k2 = m3tis_ark::warp_sum(kv * kv);
            if (tx == 0) red[ty][0] = k2;
            __syncthreads();
            const float k_norm = rsqrtf(red[0][0] + red[1][0] + red[2][0] + red[3][0] + 1e-6f);
            k_sh[tid] = kv * k_norm;
            __syncthreads();

            const float beta_scale = (allow_neg_eigval != 0) ? 2.0f : 1.0f;
            const float beta_eff = beta_raw * beta_scale;

            float kv_part = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s_reg[j] *= decay;
                kv_part = fmaf(s_reg[j], k_sh[ty * 32 + j], kv_part);
            }
            red[ty][tx] = kv_part;
            __syncthreads();

            const float kv_mem = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
            const float delta = (v_val - kv_mem) * beta_eff;

#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s_reg[j] = fmaf(k_sh[ty * 32 + j], delta, s_reg[j]);
            }
        }

        const float d_cur = d_eff_chunk[(size_t)r * nh_kv + hkv];
        if (force_mode == 0 && d_cur > 1e-6f) {
            for (int g = 0; g < G; ++g) {
                const int hq = hkv * G + g;
                const float qv = __bfloat162float(q_r[((size_t)r * nh_q + hq) * 128 + tid]);
                const float q2 = m3tis_ark::warp_sum(qv * qv);
                __syncthreads();
                if (tx == 0) red[ty][0] = q2;
                __syncthreads();
                const float q_sum = red[0][0] + red[1][0] + red[2][0] + red[3][0];
                const float q_inv = (1.0f / fmaxf(sqrtf(q_sum), 1e-12f)) * m3tis_ark::INV_SQRT_128;
                q_sh[tid] = qv * q_inv;
                __syncthreads();

                float o_part = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    o_part = fmaf(s_reg[j], q_sh[ty * 32 + j], o_part);
                }
                red[ty][tx] = o_part;
                __syncthreads();

                if (ty == 0) {
                    const float o_val = (red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx]) *
                                        gdn_scale[(size_t)hq * 128 + v_col];
                    o_gdn_out[((size_t)r * nh_q + hq) * 128 + v_col] = o_val;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 32; ++j) {
        gdn_state[s_base + (size_t)(ty * 32 + j) * 128 + v_col] = s_reg[j];
    }
}

// ============================================================================
// 16. Chunked Prefill Step 4: Commit Final Sink & Local Ring Buffer State (D=128).
// Launch: grid(nh_kv, 1, 1), block(128, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_prefill_commit_ring_d128(
    const __nv_bfloat16* __restrict__ k_exp,        // [C, nh_kv, 128]
    const __nv_bfloat16* __restrict__ v_cur,        // [C, nh_kv, 128]
    const __nv_bfloat16* __restrict__ k_r,          // [C, nh_kv, 128]
    const __nv_bfloat16* __restrict__ v_r,          // [C, nh_kv, 128]
    const float* __restrict__ chunk_g,              // [C, nh_kv]
    const __nv_bfloat16* __restrict__ chunk_beta,   // [C, nh_kv]
    const float* __restrict__ chunk_win_mid,        // [nh_kv, W + C]
    const float* __restrict__ chunk_partial,        // [nh_kv, W + C]
    // Mutable sink & ring state:
    __nv_bfloat16* __restrict__ sink_k,             // [nh_kv, S, 128]
    __nv_bfloat16* __restrict__ sink_v,             // [nh_kv, S, 128]
    __nv_bfloat16* __restrict__ ring_k_exp,         // [nh_kv, W, 128]
    __nv_bfloat16* __restrict__ ring_v,             // [nh_kv, W, 128]
    __nv_bfloat16* __restrict__ ring_k_r,           // [nh_kv, W, 128]
    __nv_bfloat16* __restrict__ ring_v_r,           // [nh_kv, W, 128]
    float* __restrict__ ring_g,                     // [nh_kv, W]
    __nv_bfloat16* __restrict__ ring_beta,          // [nh_kv, W]
    int32_t* __restrict__ ring_pos,                 // [W]
    float* __restrict__ ring_win_mid,               // [nh_kv, W]
    float* __restrict__ ring_partial_score,         // [nh_kv, W]
    int32_t C,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t skip_gdn
) {
    const int hkv = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    if (hkv >= nh_kv) return;

    const int32_t t_end = pos0 + C;

    // 1. Commit any new sink slots in [pos0 .. min(t_end, S))
    const int32_t sink_hi = min(t_end, S);
    for (int32_t j = pos0; j < sink_hi; ++j) {
        const size_t src = ((size_t)(j - pos0) * nh_kv + hkv) * 128 + d;
        const size_t dst = ((size_t)hkv * S + j) * 128 + d;
        sink_k[dst] = k_exp[src];
        sink_v[dst] = v_cur[src];
    }

    // 2. Commit final active non-sink ring tokens [max(S, t_end - W) .. t_end)
    if (t_end <= S) return;
    const int32_t ring_start = max(S, t_end - W);
    const int span_len = W + C;
    const float* c_wmid = chunk_win_mid + (size_t)hkv * span_len;
    const float* c_part = chunk_partial + (size_t)hkv * span_len;

    for (int32_t j = ring_start; j < t_end; ++j) {
        const int slot = (j - S) % W;
        const int u = j - pos0 + W;
        if (d == 0) {
            ring_win_mid[(size_t)hkv * W + slot] = c_wmid[u];
        }
        if (j >= pos0) {
            const int r = j - pos0;
            const size_t src = ((size_t)r * nh_kv + hkv) * 128 + d;
            const size_t dst = ((size_t)hkv * W + slot) * 128 + d;
            ring_k_exp[dst] = k_exp[src];
            ring_v[dst] = v_cur[src];
            if (skip_gdn == 0 && k_r != nullptr && v_r != nullptr) {
                ring_k_r[dst] = k_r[src];
                ring_v_r[dst] = v_r[src];
            }
            if (d == 0) {
                ring_g[(size_t)hkv * W + slot] = chunk_g[(size_t)r * nh_kv + hkv];
                ring_beta[(size_t)hkv * W + slot] = chunk_beta[(size_t)r * nh_kv + hkv];
                ring_partial_score[(size_t)hkv * W + slot] = c_part[u];
                if (hkv == 0) ring_pos[slot] = j;
            }
        }
    }
}

// ============================================================================
// 17. Chunked Prefill Step 5: Q-Tiled Paged Global Attention + LSE & Partition-Ratio Merge (D=128).
// 8 warps x 4 queries/warp share 16-token paged BF16 K/V tiles in 8 KiB smem -> 32x fewer KV HBM reads!
// Launch: grid((C + 31) / 32, nh_q, 1), block(256, 1, 1)
// ============================================================================
__global__ void __launch_bounds__(256) m3tis_ark_gdn_prefill_global_merge_d128(
    const __nv_bfloat16* __restrict__ q_exp,         // [C, nh_q, 128]
    const __nv_bfloat16* __restrict__ global_k_pool, // [cap_blocks, kv_block_size, 128]
    const __nv_bfloat16* __restrict__ global_v_pool, // [cap_blocks, kv_block_size, 128]
    const int32_t* __restrict__ block_table,         // [nh_kv, max_blocks_per_head]
    const int32_t* __restrict__ global_frontier,     // [C, nh_kv]
    const float* __restrict__ o_base,                // [C, nh_q, 128]
    const float* __restrict__ lse_base,              // [C, nh_q]
    const float* __restrict__ o_gdn,                 // [C, nh_q, 128]
    const float* __restrict__ d_eff_chunk,           // [C, nh_kv]
    const float* __restrict__ gates_raw,             // [C, gates_stride]
    const float* __restrict__ mass_proj_bias,        // [nh_q]
    const float* __restrict__ raw_mass_scale,        // [nh_q]
    __nv_bfloat16* __restrict__ out_bf16,            // [C, nh_q, 128]
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t gates_stride,
    int32_t kv_block_size,
    int32_t max_blocks_per_head,
    int32_t force_mode,
    float attn_scale
) {
    const int r_base = blockIdx.x * 32;
    const int hq = blockIdx.y;
    if (r_base >= C || hq >= nh_q) return;

    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hkv = hq / (nh_q / nh_kv);

    float q0[4], q1[4], q2[4], q3[4];
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_w[4] = {m3tis_ark::NEG_INF, m3tis_ark::NEG_INF, m3tis_ark::NEG_INF, m3tis_ark::NEG_INF};
    float l_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int r_q[4];
    int front_q[4];

#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const int r = r_base + warp * 4 + qi;
        r_q[qi] = r;
        if (r < C) {
            front_q[qi] = (force_mode == 1) ? 0 : global_frontier[(size_t)r * nh_kv + hkv];
            m3tis_ark::load_bf16x4(
                q_exp + ((size_t)r * nh_q + hq) * 128 + lane * 4,
                q0[qi], q1[qi], q2[qi], q3[qi]
            );
        } else {
            front_q[qi] = 0;
            q0[qi] = q1[qi] = q2[qi] = q3[qi] = 0.0f;
        }
    }

    const int last_r = min(r_base + 31, C - 1);
    const int max_front = (force_mode == 1) ? 0 : global_frontier[(size_t)last_r * nh_kv + hkv];

    if (max_front > 0) {
        const int32_t* bt = block_table + (size_t)hkv * max_blocks_per_head;
        __shared__ __align__(16) __nv_bfloat16 k_sh[16][128];
        __shared__ __align__(16) __nv_bfloat16 v_sh[16][128];

        const int k_row = tid >> 4;
        const int k_col8 = (tid & 15) * 8;

        for (int t0 = 0; t0 < max_front; t0 += 16) {
            const int t_load = t0 + k_row;
            if (t_load < max_front) {
                const int l_blk = t_load / kv_block_size;
                const int off = t_load - l_blk * kv_block_size;
                const int phys = bt[l_blk];
                const size_t kv_off = ((size_t)phys * kv_block_size + off) * 128 + k_col8;
                *reinterpret_cast<uint4*>(&k_sh[k_row][k_col8]) =
                    *reinterpret_cast<const uint4*>(global_k_pool + kv_off);
                *reinterpret_cast<uint4*>(&v_sh[k_row][k_col8]) =
                    *reinterpret_cast<const uint4*>(global_v_pool + kv_off);
            }
            __syncthreads();

            const int tile_len = min(16, max_front - t0);
            for (int tk = 0; tk < tile_len; ++tk) {
                const int t = t0 + tk;
                float k0, k1, k2, k3;
                float v0, v1, v2, v3;
                m3tis_ark::load_bf16x4(&k_sh[tk][lane * 4], k0, k1, k2, k3);
                m3tis_ark::load_bf16x4(&v_sh[tk][lane * 4], v0, v1, v2, v3);
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    if (t < front_q[qi]) {
                        float dot = m3tis_ark::warp_sum(
                            fmaf(q0[qi], k0, fmaf(q1[qi], k1, fmaf(q2[qi], k2, q3[qi] * k3)))
                        ) * attn_scale;
                        float m_new = fmaxf(m_w[qi], dot);
                        float alpha = (m_w[qi] > m3tis_ark::VALID_LSE) ? expf(m_w[qi] - m_new) : 0.0f;
                        float p = expf(dot - m_new);
                        l_w[qi] = l_w[qi] * alpha + p;
                        m_w[qi] = m_new;
                        a0[qi] = fmaf(p, v0, a0[qi] * alpha);
                        a1[qi] = fmaf(p, v1, a1[qi] * alpha);
                        a2[qi] = fmaf(p, v2, a2[qi] * alpha);
                        a3[qi] = fmaf(p, v3, a3[qi] * alpha);
                    }
                }
            }
            __syncthreads();
        }
    }

    const float ms = m3tis_ark::softplus_f32(raw_mass_scale[hq]);
    const float m_bias = mass_proj_bias[hq];

#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const int r = r_q[qi];
        if (r >= C) continue;
        const size_t base_off = ((size_t)r * nh_q + hq) * 128 + lane * 4;
        const float lse_b = lse_base[(size_t)r * nh_q + hq];
        float oE[4] = {
            o_base[base_off + 0],
            o_base[base_off + 1],
            o_base[base_off + 2],
            o_base[base_off + 3],
        };
        float lse_E = lse_b;

        if (m_w[qi] > m3tis_ark::VALID_LSE && l_w[qi] > 0.0f) {
            const float inv_l = 1.0f / fmaxf(l_w[qi], 1e-30f);
            const float lse_g = m_w[qi] + logf(fmaxf(l_w[qi], 1e-30f));
            const float m = fmaxf(lse_b, lse_g);
            const float wb = (lse_b > m3tis_ark::VALID_LSE) ? expf(lse_b - m) : 0.0f;
            const float wg = expf(lse_g - m);
            const float inv_z = 1.0f / fmaxf(wb + wg, 1e-30f);
            oE[0] = (wb * oE[0] + wg * (a0[qi] * inv_l)) * inv_z;
            oE[1] = (wb * oE[1] + wg * (a1[qi] * inv_l)) * inv_z;
            oE[2] = (wb * oE[2] + wg * (a2[qi] * inv_l)) * inv_z;
            oE[3] = (wb * oE[3] + wg * (a3[qi] * inv_l)) * inv_z;
            lse_E = m + logf(fmaxf(wb + wg, 1e-30f));
        }

        const float d_val = d_eff_chunk[(size_t)r * nh_kv + hkv];
        if (force_mode == 0 && d_val > 1e-6f && lse_E > m3tis_ark::VALID_LSE) {
            const float s_gdn = __bfloat162float(__float2bfloat16_rn(
                gates_raw[(size_t)r * gates_stride + 3 * nh_kv + hq] + m_bias
            ));
            const float log_d = log1pf(fmaxf(d_val, 0.0f));
            const float w_E = m3tis_ark::sigmoid_f32(ms * (lse_E - log_d - s_gdn));
            const float w_g = 1.0f - w_E;
            oE[0] = w_E * oE[0] + w_g * o_gdn[base_off + 0];
            oE[1] = w_E * oE[1] + w_g * o_gdn[base_off + 1];
            oE[2] = w_E * oE[2] + w_g * o_gdn[base_off + 2];
            oE[3] = w_E * oE[3] + w_g * o_gdn[base_off + 3];
        }

        __nv_bfloat16* dst = out_bf16 + base_off;
        dst[0] = __float2bfloat16_rn(oE[0]);
        dst[1] = __float2bfloat16_rn(oE[1]);
        dst[2] = __float2bfloat16_rn(oE[2]);
        dst[3] = __float2bfloat16_rn(oE[3]);
    }
}

// ============================================================================
// 18. Fused QK-Norm + Partial/3D-M-RoPE (D=256) + V copy (Ornith / Qwen3.5 / Gemma 3).
// Supports strided gated qg_raw (q_head_stride=512 -> Q at h*512+d, gate at h*512+256+d)
// and ungated q_raw (q_head_stride=256), zero-centered +1 QK-norm, rope_delta via ctrl_ptr[5],
// and optional 3D interleaved M-RoPE via mrope_pos[rows, 3].
// Launch: grid(rows, nh_q + nh_kv, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_qknorm_rope_d256(
    const __nv_bfloat16* __restrict__ q_raw,      // [rows, q_stride]
    const __nv_bfloat16* __restrict__ k_raw,      // [rows, kv_stride]
    const __nv_bfloat16* __restrict__ v_raw,      // nullable [rows, kv_stride]
    const __nv_bfloat16* __restrict__ q_norm_w,   // nullable [256]
    const __nv_bfloat16* __restrict__ k_norm_w,   // nullable [256]
    const int32_t* __restrict__ mrope_pos,        // nullable [rows, 3]
    __nv_bfloat16* __restrict__ q_exp_out,        // [rows, nh_q, 256]
    __nv_bfloat16* __restrict__ k_norope_out,     // nullable [rows, nh_kv, 256]
    __nv_bfloat16* __restrict__ k_exp_out,        // [rows, nh_kv, 256]
    __nv_bfloat16* __restrict__ v_out,            // nullable [rows, nh_kv, 256]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t q_stride,
    int32_t kv_stride,
    int32_t q_head_stride,                        // 512 for gated Qwen3.5, 256 for ungated
    int32_t rotary_dim,                           // e.g. 64 (partial) or 256 (full)
    int32_t pos0,
    int32_t rope_delta,
    int32_t mrope_h,
    int32_t mrope_w,
    float rope_theta,
    float rope_linear_factor,
    float eps,
    int32_t add_one_norm,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int r = blockIdx.x;
    const int head_blk = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    if (r >= rows) return;
    if (ctrl_ptr != nullptr) {
        pos0 = ctrl_ptr[0];
        rope_delta = ctrl_ptr[5];
    }

    __shared__ float smem[8];
    __shared__ float x_sh[256];

    const bool is_q = head_blk < nh_q;
    const __nv_bfloat16* norm_w;
    float xv;
    if (is_q) {
        xv = __bfloat162float(q_raw[(size_t)r * q_stride + (size_t)head_blk * q_head_stride + d]);
        norm_w = q_norm_w;
    } else {
        const int kh = head_blk - nh_q;
        xv = __bfloat162float(k_raw[(size_t)r * kv_stride + (size_t)kh * 256 + d]);
        norm_w = k_norm_w;
    }

    float normed = xv;
    if (norm_w != nullptr) {
        const float tot = m3tis_ark::block_sum_256(xv * xv, smem);
        const float inv = rsqrtf(tot * (1.0f / 256.0f) + eps);
        float wv = __bfloat162float(norm_w[d]);
        if (add_one_norm) wv += 1.0f;
        normed = __bfloat162float(__float2bfloat16_rn(xv * inv * wv));
    }
    x_sh[d] = normed;
    __syncthreads();

    if (!is_q && k_norope_out != nullptr) {
        const int kh = head_blk - nh_q;
        k_norope_out[((size_t)r * nh_kv + kh) * 256 + d] = __float2bfloat16_rn(normed);
    }

    float rot_v = x_sh[d];
    const int half_rot = rotary_dim >> 1;
    if (d < rotary_dim) {
        const int pair_i = (d < half_rot) ? d : (d - half_rot);
        int32_t pos_axis = pos0 + rope_delta + r;
        if (mrope_pos != nullptr) {
            pos_axis = mrope_pos[r * 3 + 0];
            if ((pair_i % 3) == 1 && pair_i < mrope_h * 3) {
                pos_axis = mrope_pos[r * 3 + 1];
            } else if ((pair_i % 3) == 2 && pair_i < mrope_w * 3) {
                pos_axis = mrope_pos[r * 3 + 2];
            }
        }
        float s, c;
        m3tis_ark::rope_sincos_partial(pos_axis, pair_i, rotary_dim, rope_theta, rope_linear_factor, &s, &c);
        rot_v = (d < half_rot) ? (x_sh[d] * c - x_sh[d + half_rot] * s)
                               : (x_sh[d] * c + x_sh[d - half_rot] * s);
    }

    if (is_q) {
        q_exp_out[((size_t)r * nh_q + head_blk) * 256 + d] = __float2bfloat16_rn(rot_v);
    } else {
        const int kh = head_blk - nh_q;
        const size_t dst_off = ((size_t)r * nh_kv + kh) * 256 + d;
        k_exp_out[dst_off] = __float2bfloat16_rn(rot_v);
        if (v_out != nullptr && v_raw != nullptr) {
            v_out[dst_off] = v_raw[(size_t)r * kv_stride + (size_t)kh * 256 + d];
        }
    }
}

// ============================================================================
// 19. Fused Ark-GDN LoRA-B + Residual Add + Optional QK-Norm Rec (D=256).
// Launch: grid(rows, nh_q + 2 * nh_kv, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_lora_b_add_norm_d256(
    const __nv_bfloat16* __restrict__ q_raw,       // [rows, q_stride]
    const __nv_bfloat16* __restrict__ k_raw,       // [rows, kv_stride]
    const __nv_bfloat16* __restrict__ v_raw,       // [rows, kv_stride]
    const __nv_bfloat16* __restrict__ lora_mid,    // [rows, r_q + r_k + r_v]
    const __nv_bfloat16* __restrict__ q_b_t,       // [r_q, nh_q * 256]
    const __nv_bfloat16* __restrict__ k_b_t,       // [r_k, nh_kv * 256]
    const __nv_bfloat16* __restrict__ v_b_t,       // [r_v, nh_kv * 256]
    const __nv_bfloat16* __restrict__ q_norm_rec,  // nullable [256]
    const __nv_bfloat16* __restrict__ k_norm_rec,  // nullable [256]
    __nv_bfloat16* __restrict__ q_r_out,           // [rows, nh_q, 256]
    __nv_bfloat16* __restrict__ k_r_out,           // [rows, nh_kv, 256]
    __nv_bfloat16* __restrict__ v_r_out,           // [rows, nh_kv, 256]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t q_stride,
    int32_t kv_stride,
    int32_t q_head_stride,                         // 512 for gated Qwen3.5, 256 for ungated
    int32_t r_q,
    int32_t r_k,
    int32_t r_v,
    float eps,
    int32_t add_one_norm
) {
    const int r = blockIdx.x;
    const int blk = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    if (r >= rows) return;

    __shared__ float mid_sh[256];
    __shared__ float smem[8];

    const int mid_stride = r_q + r_k + r_v;
    const __nv_bfloat16* mid_row = lora_mid + (size_t)r * mid_stride;

    int rank, out_dim, col;
    const __nv_bfloat16* b_t;
    const __nv_bfloat16* norm_w = nullptr;
    __nv_bfloat16* dst;
    float base_v;

    if (blk < nh_q) {
        rank = r_q;
        out_dim = nh_q * 256;
        col = blk * 256 + d;
        b_t = q_b_t;
        norm_w = q_norm_rec;
        dst = q_r_out + ((size_t)r * nh_q + blk) * 256;
        base_v = __bfloat162float(q_raw[(size_t)r * q_stride + (size_t)blk * q_head_stride + d]);
        if (d < rank) mid_sh[d] = __bfloat162float(mid_row[d]);
    } else if (blk < nh_q + nh_kv) {
        const int hkv = blk - nh_q;
        rank = r_k;
        out_dim = nh_kv * 256;
        col = hkv * 256 + d;
        b_t = k_b_t;
        norm_w = k_norm_rec;
        dst = k_r_out + ((size_t)r * nh_kv + hkv) * 256;
        base_v = __bfloat162float(k_raw[(size_t)r * kv_stride + col]);
        if (d < rank) mid_sh[d] = __bfloat162float(mid_row[r_q + d]);
    } else {
        const int hkv = blk - nh_q - nh_kv;
        rank = r_v;
        out_dim = nh_kv * 256;
        col = hkv * 256 + d;
        b_t = v_b_t;
        dst = v_r_out + ((size_t)r * nh_kv + hkv) * 256;
        base_v = __bfloat162float(v_raw[(size_t)r * kv_stride + col]);
        if (d < rank) mid_sh[d] = __bfloat162float(mid_row[r_q + r_k + d]);
    }
    __syncthreads();

    float delta = 0.0f;
    for (int i = 0; i < rank; ++i) {
        delta = fmaf(mid_sh[i], __bfloat162float(b_t[(size_t)i * out_dim + col]), delta);
    }
    float sum_v = __bfloat162float(__float2bfloat16_rn(base_v + __bfloat162float(__float2bfloat16_rn(delta))));

    if (norm_w != nullptr) {
        const float tot = m3tis_ark::block_sum_256(sum_v * sum_v, smem);
        const float inv = rsqrtf(tot * (1.0f / 256.0f) + eps);
        float wv = __bfloat162float(norm_w[d]);
        if (add_one_norm) wv += 1.0f;
        sum_v = sum_v * inv * wv;
    }
    dst[d] = __float2bfloat16_rn(sum_v);
}

// ============================================================================
// 20. Block-Exit Ark-GDN Single-Token Decode: Route + Block Evict + Ring Write (D=256).
// Launch: grid(nh_kv, 1, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_decode_route_ring_d256(
    const __nv_bfloat16* __restrict__ k_norope,     // [nh_kv, 256]
    const __nv_bfloat16* __restrict__ k_exp,        // [nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_cur,        // [nh_kv, 256]
    const __nv_bfloat16* __restrict__ k_r_cur,      // [nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_r_cur,      // [nh_kv, 256]
    const float* __restrict__ gates_raw,            // [3*nh_kv + nh_q]
    const float* __restrict__ a_log,                // [nh_kv]
    const float* __restrict__ dt_bias,              // [nh_kv]
    const float* __restrict__ b_proj_bias,          // [nh_kv]
    const float* __restrict__ router_proj_bias,     // [nh_kv]
    const float* __restrict__ router_stat_weights,  // [nh_kv, 3]
    const float* __restrict__ router_threshold,     // [nh_kv]
    __nv_bfloat16* __restrict__ sink_k,             // [nh_kv, S, 256]
    __nv_bfloat16* __restrict__ sink_v,             // [nh_kv, S, 256]
    __nv_bfloat16* __restrict__ ring_k_exp,         // [nh_kv, W, 256]
    __nv_bfloat16* __restrict__ ring_v,             // [nh_kv, W, 256]
    __nv_bfloat16* __restrict__ ring_k_r,           // [nh_kv, W, 256]
    __nv_bfloat16* __restrict__ ring_v_r,           // [nh_kv, W, 256]
    float* __restrict__ ring_g,                     // [nh_kv, W]
    __nv_bfloat16* __restrict__ ring_beta,          // [nh_kv, W]
    int32_t* __restrict__ ring_pos,                 // [W]
    float* __restrict__ ring_win_mid,               // [nh_kv, W]
    float* __restrict__ ring_partial_score,         // [nh_kv, W]
    float* __restrict__ k_sum,                      // [nh_kv, 256]
    float* __restrict__ knov_sum,                   // [nh_kv]
    float* __restrict__ knov_sq,                    // [nh_kv]
    float* __restrict__ vnorm_sum,                  // [nh_kv]
    float* __restrict__ vnorm_sq,                   // [nh_kv]
    float* __restrict__ rp_sum,                     // [nh_kv]
    float* __restrict__ rp_sq,                      // [nh_kv]
    const float* __restrict__ hnov_r_out,           // nullable [1]
    float* __restrict__ wmid_sum,                   // [nh_kv]
    float* __restrict__ wmid_sq,                    // [nh_kv]
    float* __restrict__ blk_sum,                    // [nh_kv]
    float* __restrict__ blk_sq,                     // [nh_kv]
    uint8_t* __restrict__ pending_keep_block,       // [nh_kv]
    float* __restrict__ d_eff,                      // [nh_kv]
    __nv_bfloat16* __restrict__ global_k_pool,      // [cap_blocks, kv_block_size, 256]
    __nv_bfloat16* __restrict__ global_v_pool,      // [cap_blocks, kv_block_size, 256]
    int32_t* __restrict__ block_table,              // [nh_kv, max_blocks_per_head]
    int32_t* __restrict__ kv_lens,                  // [nh_kv]
    int32_t* __restrict__ next_free_block,          // [1]
    __nv_bfloat16* __restrict__ ev_k_r,             // [nh_kv, 256]
    __nv_bfloat16* __restrict__ ev_v_r,             // [nh_kv, 256]
    float* __restrict__ ev_g,                       // [nh_kv]
    __nv_bfloat16* __restrict__ ev_beta,            // [nh_kv]
    uint8_t* __restrict__ ev_keep,                  // [nh_kv]
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t B_span,
    int32_t kv_block_size,
    int32_t max_blocks_per_head,
    int32_t cap_blocks,
    int32_t pos0,
    int32_t force_mode,
    float threshold_scale,
    int32_t router_sem_zscore,
    float router_sem_scale,
    int32_t min_evict_pos,
    const int32_t* __restrict__ ctrl_ptr,
    const __nv_bfloat16* __restrict__ router_mlp_b,
    const float* __restrict__ router_blk_prior_mean,
    const float* __restrict__ router_blk_prior_std,
    float* __restrict__ prev_blk_tail,
    int32_t router_mlp_rank,
    int32_t mlp_off,
    float router_prior_count,
    float router_block_carry,
    int32_t skip_gdn
) {
    const int hkv = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    if (hkv >= nh_kv) return;
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;

    if (offset < S) {
        const size_t dst = ((size_t)hkv * S + offset) * 256 + d;
        sink_k[dst] = k_exp[(size_t)hkv * 256 + d];
        sink_v[dst] = v_cur[(size_t)hkv * 256 + d];
        return;
    }

    __shared__ float smem[8];
    __shared__ int32_t sh_phys;
    __shared__ int32_t sh_off;
    __shared__ uint8_t sh_keep;

    if (offset >= S + W) {
        const int32_t j_evict = offset - W;
        const int32_t ev_slot = (j_evict - S) % W;

        if (d == 0) {
            if ((j_evict - S) % B_span == 0) {
                const int32_t b_idx = (j_evict - S) / B_span;
                int32_t w_cnt = b_idx * B_span;
                float ws = wmid_sum[hkv];
                float wq = wmid_sq[hkv];
                const float w1 = router_stat_weights[hkv * 3 + 1];
                const int k_pool = (B_span >= 2) ? 2 : 1;
                float top1 = m3tis_ark::NEG_INF;
                float top2 = m3tis_ark::NEG_INF;
                float tail_max = m3tis_ark::NEG_INF;
                for (int bi = 0; bi < B_span; ++bi) {
                    const int slot_bi = (j_evict + bi - S) % W;
                    const float wm_log = logf(ring_win_mid[(size_t)hkv * W + slot_bi] + 1e-4f);
                    w_cnt += 1;
                    ws += wm_log;
                    wq += wm_log * wm_log;
                    const float mean = ws / (float)w_cnt;
                    const float std = sqrtf(fmaxf(wq / (float)w_cnt - mean * mean, 1e-4f));
                    const float z_wm = fminf(fmaxf((wm_log - mean) / std, -4.0f), 4.0f);
                    const float sc = ring_partial_score[(size_t)hkv * W + slot_bi] + w1 * z_wm;
                    if (sc >= top1) {
                        top2 = top1;
                        top1 = sc;
                    } else if (sc > top2) {
                        top2 = sc;
                    }
                    if (bi >= B_span - k_pool) {
                        tail_max = fmaxf(tail_max, sc);
                    }
                }
                wmid_sum[hkv] = ws;
                wmid_sq[hkv] = wq;
                float blk_score = (B_span >= 2) ? (0.5f * (top1 + top2)) : top1;
                if (router_block_carry > 0.0f) {
                    blk_score += router_block_carry * prev_blk_tail[hkv];
                }
                prev_blk_tail[hkv] = fmaxf(tail_max, 0.0f);
                float bs = blk_sum[hkv];
                float bq = blk_sq[hkv];
                const float z_blk = m3tis_ark::compute_z_blk_v5(
                    blk_score, b_idx, bs, bq, router_prior_count,
                    router_blk_prior_mean, router_blk_prior_std, hkv
                );
                blk_sum[hkv] = bs;
                blk_sq[hkv] = bq;
                const uint8_t force_keep = (min_evict_pos > 0 && j_evict < min_evict_pos) ? 1u : 0u;
                pending_keep_block[hkv] =
                    (force_mode == 1) ? 0u : ((force_keep != 0u || z_blk >= router_threshold[hkv] * threshold_scale) ? 1u : 0u);
            }
            sh_keep = pending_keep_block[hkv];
        }
        __syncthreads();

        const uint8_t keep_j = sh_keep;
        const size_t ev_vec_off = ((size_t)hkv * W + ev_slot) * 256 + d;
        if (skip_gdn == 0) {
            ev_k_r[(size_t)hkv * 256 + d] = ring_k_r[ev_vec_off];
            ev_v_r[(size_t)hkv * 256 + d] = ring_v_r[ev_vec_off];
        }
        if (d == 0) {
            const float g_ev = ring_g[(size_t)hkv * W + ev_slot];
            ev_g[hkv] = g_ev;
            ev_beta[hkv] = ring_beta[(size_t)hkv * W + ev_slot];
            ev_keep[hkv] = keep_j;
            d_eff[hkv] = d_eff[hkv] * expf(fmaxf(g_ev, -80.0f)) + ((keep_j != 0) ? 0.0f : 1.0f);
        }

        if (keep_j != 0) {
            if (d == 0) {
                const int32_t pos_g = kv_lens[hkv];
                const int32_t l_blk = pos_g / kv_block_size;
                const int32_t off_in_blk = pos_g % kv_block_size;
                int32_t phys = -1;
                if (l_blk < max_blocks_per_head) {
                    if (off_in_blk == 0) {
                        phys = atomicAdd(next_free_block, 1);
                        if (phys < cap_blocks) {
                            block_table[(size_t)hkv * max_blocks_per_head + l_blk] = phys;
                        }
                    } else {
                        phys = block_table[(size_t)hkv * max_blocks_per_head + l_blk];
                    }
                    if (phys >= 0 && phys < cap_blocks) {
                        kv_lens[hkv] = pos_g + 1;
                    } else {
                        phys = -1;
                    }
                }
                sh_phys = phys;
                sh_off = off_in_blk;
            }
            __syncthreads();
            if (sh_phys >= 0) {
                const size_t dst = ((size_t)sh_phys * kv_block_size + sh_off) * 256 + d;
                global_k_pool[dst] = ring_k_exp[ev_vec_off];
                global_v_pool[dst] = ring_v[ev_vec_off];
            }
        }
        __syncthreads();
    }

    const float kn_v = __bfloat162float(k_norope[(size_t)hkv * 256 + d]);
    const float v_v = __bfloat162float(v_cur[(size_t)hkv * 256 + d]);

    const float kn_sq = m3tis_ark::block_sum_256(kn_v * kn_v, smem);
    const float k_hat = kn_v / fmaxf(sqrtf(kn_sq), 1e-12f);

    const float ks_old = k_sum[(size_t)hkv * 256 + d];
    const float ks_sq = m3tis_ark::block_sum_256(ks_old * ks_old, smem);
    const float dot_ks = m3tis_ark::block_sum_256(k_hat * ks_old, smem);
    const float v_sq = m3tis_ark::block_sum_256(v_v * v_v, smem);

    k_sum[(size_t)hkv * 256 + d] = ks_old + k_hat;

    const int32_t cur_slot = (offset - S) % W;
    if (d == 0) {
        const int32_t prev_cnt = offset - S;
        const int32_t new_cnt = prev_cnt + 1;
        const float knov_cur =
            (prev_cnt > 0) ? fmaxf(1.0f - dot_ks / fmaxf(sqrtf(ks_sq), 1e-12f), 1e-4f) : 1e-4f;
        const float kns = knov_sum[hkv] + knov_cur;
        const float knq = knov_sq[hkv] + knov_cur * knov_cur;
        knov_sum[hkv] = kns;
        knov_sq[hkv] = knq;
        const float kn_m = kns / (float)new_cnt;
        const float kn_sd = sqrtf(fmaxf(knq / (float)new_cnt - kn_m * kn_m, 1e-4f));
        const float z_knov = fminf(fmaxf((knov_cur - kn_m) / kn_sd, -4.0f), 4.0f);

        const float vnorm_log = logf(sqrtf(v_sq) + 1e-4f);
        const float vns = vnorm_sum[hkv] + vnorm_log;
        const float vnq = vnorm_sq[hkv] + vnorm_log * vnorm_log;
        vnorm_sum[hkv] = vns;
        vnorm_sq[hkv] = vnq;
        const float vn_m = vns / (float)new_cnt;
        const float vn_sd = sqrtf(fmaxf(vnq / (float)new_cnt - vn_m * vn_m, 1e-4f));
        const float z_vnorm = fminf(fmaxf((vnorm_log - vn_m) / vn_sd, -4.0f), 4.0f);

        float r_raw = __bfloat162float(__float2bfloat16_rn(gates_raw[2 * nh_kv + hkv] + router_proj_bias[hkv]));
        r_raw = m3tis_ark::add_router_mlp_residual(r_raw, gates_raw, mlp_off, router_mlp_rank, router_mlp_b, hkv);
        float r_sem;
        if (router_sem_zscore != 0) {
            const float rps = rp_sum[hkv] + r_raw;
            const float rpq = rp_sq[hkv] + r_raw * r_raw;
            rp_sum[hkv] = rps;
            rp_sq[hkv] = rpq;
            const float rp_m = rps / (float)new_cnt;
            const float rp_sd = sqrtf(fmaxf(rpq / (float)new_cnt - rp_m * rp_m, 1e-4f));
            const float z_rp = fminf(fmaxf((r_raw - rp_m) / rp_sd, -4.0f), 4.0f);
            r_sem = router_sem_scale * z_rp;
        } else {
            r_sem = router_sem_scale * tanhf(r_raw);
        }
        const float r_hnov = (hnov_r_out != nullptr) ? hnov_r_out[0] : 0.0f;
        const float w0 = router_stat_weights[hkv * 3 + 0];
        const float w2 = router_stat_weights[hkv * 3 + 2];
        const float partial_cur = r_sem + w0 * z_knov + w2 * z_vnorm + r_hnov;

        const float a_val = __bfloat162float(__float2bfloat16_rn(gates_raw[hkv]));
        const float g_cur = -expf(a_log[hkv]) * m3tis_ark::softplus_f32(a_val + dt_bias[hkv]);
        const float b_val = __bfloat162float(__float2bfloat16_rn(gates_raw[nh_kv + hkv] + b_proj_bias[hkv]));
        const __nv_bfloat16 beta_cur = __float2bfloat16_rn(m3tis_ark::sigmoid_f32(b_val));

        ring_g[(size_t)hkv * W + cur_slot] = g_cur;
        ring_beta[(size_t)hkv * W + cur_slot] = beta_cur;
        ring_win_mid[(size_t)hkv * W + cur_slot] = 0.0f;
        ring_partial_score[(size_t)hkv * W + cur_slot] = partial_cur;
        if (hkv == 0) ring_pos[cur_slot] = offset;
    }

    const size_t cur_vec_off = ((size_t)hkv * W + cur_slot) * 256 + d;
    ring_k_exp[cur_vec_off] = k_exp[(size_t)hkv * 256 + d];
    ring_v[cur_vec_off] = v_cur[(size_t)hkv * 256 + d];
    if (skip_gdn == 0) {
        ring_k_r[cur_vec_off] = k_r_cur[(size_t)hkv * 256 + d];
        ring_v_r[cur_vec_off] = v_r_cur[(size_t)hkv * 256 + d];
    }
}

// ============================================================================
// 21. Fused Register-Resident GDN Eviction Update + All-G Query Readout (D=256).
// 8 warps x 32 K-rows = 256 K-rows; grid.y=8 x 32 V-cols = 256 V-cols -> exact s_reg[32]!
// Launch: grid(nh_kv, 8, 1), block(32, 8, 1)
// ============================================================================
__global__ void __launch_bounds__(256) m3tis_ark_gdn_decode_evict_and_readout_d256(
    const __nv_bfloat16* __restrict__ q_r,        // [nh_q, 256]
    const __nv_bfloat16* __restrict__ ev_k_r,     // [nh_kv, 256]
    const __nv_bfloat16* __restrict__ ev_v_r,     // [nh_kv, 256]
    const float* __restrict__ ev_g,               // [nh_kv]
    const __nv_bfloat16* __restrict__ ev_beta,    // [nh_kv]
    const uint8_t* __restrict__ ev_keep,          // [nh_kv]
    const float* __restrict__ gdn_scale,          // [nh_q, 256]
    float* __restrict__ gdn_state,                // [nh_kv, 256, 256]
    const float* __restrict__ d_eff,              // [nh_kv]
    float* __restrict__ o_gdn_out,                // [nh_q, 256]
    int32_t nh_q,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t force_mode,
    const int32_t* __restrict__ ctrl_ptr,
    int32_t allow_neg_eigval,
    int32_t min_evict_pos
) {
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;
    if (offset < S + W || (force_mode != 1 && min_evict_pos > 0 && offset < min_evict_pos + W)) return;

    const int hkv = blockIdx.x;
    const int v_blk = blockIdx.y; // 0..7
    const int tx = threadIdx.x;   // 0..31 -> V col offset
    const int ty = threadIdx.y;   // 0..7  -> 32 rows of K
    const int tid = ty * 32 + tx; // 0..255
    const int v_col = v_blk * 32 + tx;
    const int G = nh_q / nh_kv;

    const size_t s_base = (size_t)hkv * (256 * 256);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        s_reg[j] = gdn_state[s_base + (size_t)(ty * 32 + j) * 256 + v_col];
    }

    __shared__ float k_sh[256];
    __shared__ float q_sh[256];
    __shared__ float red[8][32];

    const float g_ev = ev_g[hkv];
    const uint8_t keep_j = ev_keep[hkv];
    const float decay = expf(g_ev);
    if (keep_j != 0) {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int k_idx = ty * 32 + j;
            s_reg[j] *= decay;
            gdn_state[s_base + (size_t)k_idx * 256 + v_col] = s_reg[j];
        }
    } else {
        const float kv = __bfloat162float(ev_k_r[(size_t)hkv * 256 + tid]);
        const float k2 = m3tis_ark::warp_sum(kv * kv);
        if (tx == 0) red[ty][0] = k2;
        __syncthreads();
        const float k_sum8 = red[0][0] + red[1][0] + red[2][0] + red[3][0] +
                             red[4][0] + red[5][0] + red[6][0] + red[7][0];
        k_sh[tid] = kv * rsqrtf(k_sum8 + 1e-6f);
        __syncthreads();

        const float beta_scale = (allow_neg_eigval != 0) ? 2.0f : 1.0f;
        const float beta_eff = __bfloat162float(ev_beta[hkv]) * beta_scale;

        float kv_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            s_reg[j] *= decay;
            kv_part = fmaf(s_reg[j], k_sh[ty * 32 + j], kv_part);
        }
        red[ty][tx] = kv_part;
        __syncthreads();

        const float kv_mem = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx] +
                             red[4][tx] + red[5][tx] + red[6][tx] + red[7][tx];
        const float v_val = __bfloat162float(ev_v_r[(size_t)hkv * 256 + v_col]);
        const float delta = (v_val - kv_mem) * beta_eff;

#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int k_idx = ty * 32 + j;
            s_reg[j] = fmaf(k_sh[k_idx], delta, s_reg[j]);
            gdn_state[s_base + (size_t)k_idx * 256 + v_col] = s_reg[j];
        }
    }

    const float d_new = d_eff[hkv];
    if (force_mode != 0 || d_new <= 1e-6f) return;

    for (int g = 0; g < G; ++g) {
        const int hq = hkv * G + g;
        const float qv = __bfloat162float(q_r[(size_t)hq * 256 + tid]);
        const float q2 = m3tis_ark::warp_sum(qv * qv);
        __syncthreads();
        if (tx == 0) red[ty][0] = q2;
        __syncthreads();
        const float q_sum8 = red[0][0] + red[1][0] + red[2][0] + red[3][0] +
                             red[4][0] + red[5][0] + red[6][0] + red[7][0];
        const float q_inv = (1.0f / fmaxf(sqrtf(q_sum8), 1e-12f)) * m3tis_ark::INV_SQRT_256;
        q_sh[tid] = qv * q_inv;
        __syncthreads();

        float o_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            o_part = fmaf(s_reg[j], q_sh[ty * 32 + j], o_part);
        }
        red[ty][tx] = o_part;
        __syncthreads();

        if (ty == 0) {
            const float o_val = (red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx] +
                                 red[4][tx] + red[5][tx] + red[6][tx] + red[7][tx]) *
                                gdn_scale[(size_t)hq * 256 + v_col];
            o_gdn_out[(size_t)hq * 256 + v_col] = o_val;
        }
    }
}

// ============================================================================
// 22. Decode Base Softmax Attention (Sinks U Active Ring) + win_mid Accumulation (D=256).
// Launch: grid(nh_kv, 1, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_decode_base_attn_winmid_d256(
    const __nv_bfloat16* __restrict__ q_exp,      // [nh_q, 256]
    const __nv_bfloat16* __restrict__ sink_k,     // [nh_kv, S, 256]
    const __nv_bfloat16* __restrict__ sink_v,     // [nh_kv, S, 256]
    const __nv_bfloat16* __restrict__ ring_k_exp, // [nh_kv, W, 256]
    const __nv_bfloat16* __restrict__ ring_v,     // [nh_kv, W, 256]
    const int32_t* __restrict__ ring_pos,         // [W]
    float* __restrict__ ring_win_mid,             // [nh_kv, W]
    float* __restrict__ o_base_out,               // [nh_q, 256]
    float* __restrict__ lse_base_out,             // [nh_q]
    int32_t nh_q,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t win_min_d,
    int32_t win_obs_w,
    int32_t pos0,
    float attn_scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int hkv = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (hkv >= nh_kv) return;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int G = nh_q / nh_kv;
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;

    const int sink_len = min(offset + 1, S);
    const int j_lo = max(S, offset - W + 1);
    const int n_ring = (offset < S) ? 0 : (offset - j_lo + 1);
    const int total_k = sink_len + n_ring;

    __shared__ float sc_sh[256];
    __shared__ float p_ring_sum[256];
    __shared__ float smem[8];

    if (tid < n_ring) p_ring_sum[tid] = 0.0f;
    __syncthreads();

    const __nv_bfloat16* sk_base = sink_k + (size_t)hkv * S * 256;
    const __nv_bfloat16* sv_base = sink_v + (size_t)hkv * S * 256;
    const __nv_bfloat16* rk_base = ring_k_exp + (size_t)hkv * W * 256;
    const __nv_bfloat16* rv_base = ring_v + (size_t)hkv * W * 256;

    for (int g = 0; g < G; ++g) {
        const int hq = hkv * G + g;
        float q0, q1, q2, q3, q4, q5, q6, q7;
        m3tis_ark::load_bf16x4(q_exp + (size_t)hq * 256 + lane * 4, q0, q1, q2, q3);
        m3tis_ark::load_bf16x4(q_exp + (size_t)hq * 256 + 128 + lane * 4, q4, q5, q6, q7);

        for (int idx = warp; idx < total_k; idx += 8) {
            const __nv_bfloat16* k_row;
            if (idx < sink_len) {
                k_row = sk_base + (size_t)idx * 256;
            } else {
                const int slot = (j_lo + (idx - sink_len) - S) % W;
                k_row = rk_base + (size_t)slot * 256;
            }
            float k0, k1, k2, k3, k4, k5, k6, k7;
            m3tis_ark::load_bf16x4(k_row + lane * 4, k0, k1, k2, k3);
            m3tis_ark::load_bf16x4(k_row + 128 + lane * 4, k4, k5, k6, k7);
            float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))) +
                        fmaf(q4, k4, fmaf(q5, k5, fmaf(q6, k6, q7 * k7)));
            dot = m3tis_ark::warp_sum(dot) * attn_scale;
            if (lane == 0) sc_sh[idx] = dot;
        }
        __syncthreads();

        const float local_m = (tid < total_k) ? sc_sh[tid] : m3tis_ark::NEG_INF;
        const float max_sc = m3tis_ark::block_max_256(local_m, smem);

        float local_s = 0.0f;
        if (tid < total_k) {
            const float e = expf(sc_sh[tid] - max_sc);
            sc_sh[tid] = e;
            local_s = e;
        }
        const float sum_e = m3tis_ark::block_sum_256(local_s, smem);
        const float inv_s = 1.0f / fmaxf(sum_e, 1e-30f);
        if (tid == 0) {
            lse_base_out[hq] = max_sc + logf(fmaxf(sum_e, 1e-30f));
        }

        if (tid < total_k) {
            const float p = sc_sh[tid] * inv_s;
            sc_sh[tid] = p;
            if (tid >= sink_len) {
                p_ring_sum[tid - sink_len] += p;
            }
        }
        __syncthreads();

        float acc = 0.0f;
        for (int idx = 0; idx < sink_len; ++idx) {
            acc = fmaf(sc_sh[idx], __bfloat162float(sv_base[(size_t)idx * 256 + tid]), acc);
        }
        for (int idx = 0; idx < n_ring; ++idx) {
            const int slot = (j_lo + idx - S) % W;
            acc = fmaf(sc_sh[sink_len + idx], __bfloat162float(rv_base[(size_t)slot * 256 + tid]), acc);
        }
        o_base_out[(size_t)hq * 256 + tid] = acc;
        __syncthreads();
    }

    if (n_ring > 0 && tid < n_ring) {
        const float inv_g = 1.0f / (float)G;
        const int32_t j = j_lo + tid;
        const int32_t dist = offset - j;
        if (dist >= win_min_d && dist < win_obs_w) {
            const int slot = (j - S) % W;
            ring_win_mid[(size_t)hkv * W + slot] += p_ring_sum[tid] * inv_g;
        }
    }
}

// ============================================================================
// 23. GQA-Grouped Decode / Verify Paged Global Split-KV FlashDecoding (D=256).
// 4 warps, 8 dims/lane (lane*4 and 128+lane*4), loads KV ONCE per 4 query heads!
// Launch: grid(rows, nh_kv, num_splits), block(128, 1, 1)
// (rows in blockIdx.x co-schedules verify queries on the same (hkv, split) for L2 cache reuse)
// ============================================================================
__global__ void __launch_bounds__(128) m3tis_ark_gdn_decode_global_split_d256(
    const __nv_bfloat16* __restrict__ q_exp,         // [rows, nh_q, 256]
    const __nv_bfloat16* __restrict__ global_k_pool, // [cap_blocks, kv_block_size, 256]
    const __nv_bfloat16* __restrict__ global_v_pool, // [cap_blocks, kv_block_size, 256]
    const int32_t* __restrict__ block_table,         // [nh_kv, max_blocks_per_head]
    const int32_t* __restrict__ kv_lens,             // [nh_kv]
    float* __restrict__ o_part,                      // [rows, nh_q, num_splits, 256]
    float* __restrict__ lse_part,                    // [rows, nh_q, num_splits]
    int32_t nh_q,
    int32_t nh_kv,
    int32_t num_splits,
    int32_t kv_block_size,
    int32_t max_blocks_per_head,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t force_mode,
    float attn_scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int r = blockIdx.x;
    const int hkv = blockIdx.y;
    const int sp = blockIdx.z;
    if (hkv >= nh_kv || sp >= num_splits) return;
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;
    const int G = nh_q / nh_kv;
    const int kv_len = (force_mode == 1 || (offset + r) < S + W) ? 0 : kv_lens[hkv];
    q_exp += (size_t)r * nh_q * 256;
    o_part += (size_t)r * nh_q * num_splits * 256;
    lse_part += (size_t)r * nh_q * num_splits;

    const int tid = threadIdx.x; // 0..127
    const int chunk = (kv_len > 0) ? ((kv_len + num_splits - 1) / num_splits) : 0;
    const int t_lo = sp * chunk;
    const int t_hi = min(t_lo + chunk, kv_len);
    if (kv_len <= 0 || t_lo >= t_hi) {
        for (int g = 0; g < G; ++g) {
            const int out_idx = (hkv * G + g) * num_splits + sp;
            if (tid == 0) lse_part[out_idx] = m3tis_ark::NEG_INF;
            o_part[(size_t)out_idx * 256 + tid] = 0.0f;
            o_part[(size_t)out_idx * 256 + tid + 128] = 0.0f;
        }
        return;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t* bt = block_table + (size_t)hkv * max_blocks_per_head;
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_acc[4 * 256];

    for (int g_base = 0; g_base < G; g_base += 4) {
        const int g_cnt = min(4, G - g_base);
        float q0[4], q1[4], q2[4], q3[4], q4[4], q5[4], q6[4], q7[4];
        float a0[4] = {0}, a1[4] = {0}, a2[4] = {0}, a3[4] = {0};
        float a4[4] = {0}, a5[4] = {0}, a6[4] = {0}, a7[4] = {0};
        float m_w[4] = {m3tis_ark::NEG_INF, m3tis_ark::NEG_INF, m3tis_ark::NEG_INF, m3tis_ark::NEG_INF};
        float l_w[4] = {0};

#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < g_cnt) {
                const int hq = hkv * G + g_base + gi;
                m3tis_ark::load_bf16x4(q_exp + (size_t)hq * 256 + lane * 4, q0[gi], q1[gi], q2[gi], q3[gi]);
                m3tis_ark::load_bf16x4(q_exp + (size_t)hq * 256 + 128 + lane * 4, q4[gi], q5[gi], q6[gi], q7[gi]);
            } else {
                q0[gi] = q1[gi] = q2[gi] = q3[gi] = q4[gi] = q5[gi] = q6[gi] = q7[gi] = 0.0f;
            }
        }

        for (int t = t_lo + warp; t < t_hi; t += 4) {
            const int l_blk = t / kv_block_size;
            const int off = t - l_blk * kv_block_size;
            const int phys = bt[l_blk];
            const size_t kv_row = ((size_t)phys * kv_block_size + off) * 256;

            float k0, k1, k2, k3, k4, k5, k6, k7;
            float v0, v1, v2, v3, v4, v5, v6, v7;
            m3tis_ark::load_bf16x4(global_k_pool + kv_row + lane * 4, k0, k1, k2, k3);
            m3tis_ark::load_bf16x4(global_k_pool + kv_row + 128 + lane * 4, k4, k5, k6, k7);
            m3tis_ark::load_bf16x4(global_v_pool + kv_row + lane * 4, v0, v1, v2, v3);
            m3tis_ark::load_bf16x4(global_v_pool + kv_row + 128 + lane * 4, v4, v5, v6, v7);
#pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                if (gi < g_cnt) {
                    float dot = fmaf(q0[gi], k0, fmaf(q1[gi], k1, fmaf(q2[gi], k2, q3[gi] * k3))) +
                                fmaf(q4[gi], k4, fmaf(q5[gi], k5, fmaf(q6[gi], k6, q7[gi] * k7)));
                    dot = m3tis_ark::warp_sum(dot) * attn_scale;
                    float m_new = fmaxf(m_w[gi], dot);
                    float alpha = (m_w[gi] > m3tis_ark::VALID_LSE) ? expf(m_w[gi] - m_new) : 0.0f;
                    float p = expf(dot - m_new);
                    l_w[gi] = l_w[gi] * alpha + p;
                    m_w[gi] = m_new;
                    a0[gi] = fmaf(p, v0, a0[gi] * alpha);
                    a1[gi] = fmaf(p, v1, a1[gi] * alpha);
                    a2[gi] = fmaf(p, v2, a2[gi] * alpha);
                    a3[gi] = fmaf(p, v3, a3[gi] * alpha);
                    a4[gi] = fmaf(p, v4, a4[gi] * alpha);
                    a5[gi] = fmaf(p, v5, a5[gi] * alpha);
                    a6[gi] = fmaf(p, v6, a6[gi] * alpha);
                    a7[gi] = fmaf(p, v7, a7[gi] * alpha);
                }
            }
        }

        for (int gi = 0; gi < g_cnt; ++gi) {
            const int out_idx = (hkv * G + g_base + gi) * num_splits + sp;
            m3tis_ark::reduce_4warp_attn_d256(
                m_w[gi], l_w[gi],
                a0[gi], a1[gi], a2[gi], a3[gi], a4[gi], a5[gi], a6[gi], a7[gi],
                sh_m, sh_l, sh_acc,
                o_part + (size_t)out_idx * 256,
                lse_part + out_idx
            );
            __syncthreads();
        }
    }
}

// ============================================================================
// 24. Decode Final Merge: Base + Paged Global Splits + Partition-Ratio GDN + Optional Sigmoid Gate (D=256).
// Launch: grid(nh_q, 1, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_decode_final_merge_d256(
    const float* __restrict__ o_base,         // [nh_q, 256]
    const float* __restrict__ lse_base,       // [nh_q]
    const float* __restrict__ o_part,         // [nh_q, num_splits, 256]
    const float* __restrict__ lse_part,       // [nh_q, num_splits]
    const float* __restrict__ o_gdn,          // [nh_q, 256]
    const float* __restrict__ d_eff,          // [nh_kv]
    const float* __restrict__ gates_raw,      // [3*nh_kv + nh_q]
    const float* __restrict__ mass_proj_bias, // [nh_q]
    const float* __restrict__ raw_mass_scale, // [nh_q]
    const __nv_bfloat16* __restrict__ qg_raw, // nullable [nh_q * 512 + ...] (gate at hq*512+256+d)
    __nv_bfloat16* __restrict__ out_bf16,     // [nh_q, 256]
    int32_t nh_q,
    int32_t nh_kv,
    int32_t num_splits,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t force_mode,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int hq = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    if (hq >= nh_q) return;
    const int32_t offset = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;
    const int hkv = hq / (nh_q / nh_kv);

    float m_all = lse_base[hq];
    for (int sp = 0; sp < num_splits; ++sp) {
        m_all = fmaxf(m_all, lse_part[hq * num_splits + sp]);
    }
    float o_E = 0.0f;
    float lse_E = m3tis_ark::NEG_INF;
    if (m_all > m3tis_ark::VALID_LSE) {
        float wb = (lse_base[hq] > m3tis_ark::VALID_LSE) ? expf(lse_base[hq] - m_all) : 0.0f;
        float z = wb;
        float acc = wb * o_base[(size_t)hq * 256 + d];
        for (int sp = 0; sp < num_splits; ++sp) {
            float lse = lse_part[hq * num_splits + sp];
            if (lse > m3tis_ark::VALID_LSE) {
                float w = expf(lse - m_all);
                z += w;
                acc = fmaf(w, o_part[((size_t)hq * num_splits + sp) * 256 + d], acc);
            }
        }
        float z_safe = fmaxf(z, 1e-30f);
        o_E = acc / z_safe;
        lse_E = m_all + logf(z_safe);
    }

    float o_merged = o_E;
    const float d_val = (offset < S + W) ? 0.0f : d_eff[hkv];
    if (force_mode == 0 && d_val > 1e-6f && lse_E > m3tis_ark::VALID_LSE) {
        const float s_gdn = __bfloat162float(__float2bfloat16_rn(gates_raw[3 * nh_kv + hq] + mass_proj_bias[hq]));
        const float ms = m3tis_ark::softplus_f32(raw_mass_scale[hq]);
        const float log_d = log1pf(fmaxf(d_val, 0.0f));
        const float w_E = m3tis_ark::sigmoid_f32(ms * (lse_E - log_d - s_gdn));
        o_merged = w_E * o_E + (1.0f - w_E) * o_gdn[(size_t)hq * 256 + d];
    }
    if (qg_raw != nullptr) {
        // Match HF Qwen3.5: BF16(o_merged) * BF16(sigmoid(gate_bf16)) -> BF16
        const float o_bf = __bfloat162float(__float2bfloat16_rn(o_merged));
        const float g_val = __bfloat162float(qg_raw[(size_t)hq * 512 + 256 + d]);
        const float sig_bf = __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g_val)));
        o_merged = o_bf * sig_bf;
    }
    out_bf16[(size_t)hq * 256 + d] = __float2bfloat16_rn(o_merged);
}

// ============================================================================
// 25. Chunked Prefill / Verify Step 1: Parallel Base Attention (Sinks U Local W) + p_loc_kv (D=256).
// Launch: grid(C, nh_kv, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_prefill_base_attn_d256(
    const __nv_bfloat16* __restrict__ q_exp,      // [C, nh_q, 256]
    const __nv_bfloat16* __restrict__ k_exp,      // [C, nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_cur,      // [C, nh_kv, 256]
    const __nv_bfloat16* __restrict__ sink_k,     // [nh_kv, S, 256]
    const __nv_bfloat16* __restrict__ sink_v,     // [nh_kv, S, 256]
    const __nv_bfloat16* __restrict__ ring_k_exp, // [nh_kv, W, 256]
    const __nv_bfloat16* __restrict__ ring_v,     // [nh_kv, W, 256]
    float* __restrict__ o_base_out,               // [C, nh_q, 256]
    float* __restrict__ lse_base_out,             // [C, nh_q]
    float* __restrict__ p_loc_kv_out,             // [C, nh_kv, W]
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    float attn_scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int r = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    if (r >= C || hkv >= nh_kv) return;
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int G = nh_q / nh_kv;
    const int32_t t = pos0 + r;

    const int n_sink = min(t + 1, S);
    const int j_lo = max(S, t - W + 1);
    const int n_loc = (t >= S) ? (t - j_lo + 1) : 0;
    const int total_k = n_sink + n_loc;

    __shared__ float sc_sh[256];
    __shared__ float p_loc_sum[256];
    __shared__ float smem[8];

    if (tid < W) p_loc_sum[tid] = 0.0f;
    __syncthreads();

    const __nv_bfloat16* sk_base = sink_k + (size_t)hkv * S * 256;
    const __nv_bfloat16* sv_base = sink_v + (size_t)hkv * S * 256;
    const __nv_bfloat16* rk_base = ring_k_exp + (size_t)hkv * W * 256;
    const __nv_bfloat16* rv_base = ring_v + (size_t)hkv * W * 256;

    auto key_row_ptr = [&](int idx) -> const __nv_bfloat16* {
        const int j = (idx < n_sink) ? idx : (j_lo + (idx - n_sink));
        if (j < pos0) {
            if (j < S) return sk_base + (size_t)j * 256;
            return rk_base + (size_t)((j - S) % W) * 256;
        }
        return k_exp + ((size_t)(j - pos0) * nh_kv + hkv) * 256;
    };
    auto val_row_ptr = [&](int idx) -> const __nv_bfloat16* {
        const int j = (idx < n_sink) ? idx : (j_lo + (idx - n_sink));
        if (j < pos0) {
            if (j < S) return sv_base + (size_t)j * 256;
            return rv_base + (size_t)((j - S) % W) * 256;
        }
        return v_cur + ((size_t)(j - pos0) * nh_kv + hkv) * 256;
    };

    for (int g = 0; g < G; ++g) {
        const int hq = hkv * G + g;
        float q0, q1, q2, q3, q4, q5, q6, q7;
        m3tis_ark::load_bf16x4(q_exp + ((size_t)r * nh_q + hq) * 256 + lane * 4, q0, q1, q2, q3);
        m3tis_ark::load_bf16x4(q_exp + ((size_t)r * nh_q + hq) * 256 + 128 + lane * 4, q4, q5, q6, q7);

        for (int idx = warp; idx < total_k; idx += 8) {
            const __nv_bfloat16* kr = key_row_ptr(idx);
            float k0, k1, k2, k3, k4, k5, k6, k7;
            m3tis_ark::load_bf16x4(kr + lane * 4, k0, k1, k2, k3);
            m3tis_ark::load_bf16x4(kr + 128 + lane * 4, k4, k5, k6, k7);
            float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))) +
                        fmaf(q4, k4, fmaf(q5, k5, fmaf(q6, k6, q7 * k7)));
            dot = m3tis_ark::warp_sum(dot) * attn_scale;
            if (lane == 0) sc_sh[idx] = dot;
        }
        __syncthreads();

        const float local_m = (tid < total_k) ? sc_sh[tid] : m3tis_ark::NEG_INF;
        const float max_sc = m3tis_ark::block_max_256(local_m, smem);

        float local_s = 0.0f;
        if (tid < total_k) {
            const float e = expf(sc_sh[tid] - max_sc);
            sc_sh[tid] = e;
            local_s = e;
        }
        const float sum_e = m3tis_ark::block_sum_256(local_s, smem);
        const float inv_s = 1.0f / fmaxf(sum_e, 1e-30f);
        if (tid == 0) lse_base_out[(size_t)r * nh_q + hq] = max_sc + logf(fmaxf(sum_e, 1e-30f));

        if (tid < total_k) {
            const float p = sc_sh[tid] * inv_s;
            sc_sh[tid] = p;
            if (tid >= n_sink) {
                p_loc_sum[tid - n_sink] += p;
            }
        }
        __syncthreads();

        float acc = 0.0f;
        for (int idx = 0; idx < total_k; ++idx) {
            acc = fmaf(sc_sh[idx], __bfloat162float(val_row_ptr(idx)[tid]), acc);
        }
        o_base_out[((size_t)r * nh_q + hq) * 256 + tid] = acc;
        __syncthreads();
    }

    if (tid < W) {
        const float inv_g = 1.0f / (float)G;
        p_loc_kv_out[((size_t)r * nh_kv + hkv) * W + tid] = (tid < n_loc) ? (p_loc_sum[tid] * inv_g) : 0.0f;
    }
}

// ============================================================================
// 26. Chunked Prefill / Verify / Commit Step 2: Deterministic win_mid + Routing + Block Eviction (D=256).
// When `read_only != 0` (DFlash speculative verify), leaves all persistent state and global KV untouched,
// writing only `ev_keep_chunk`, `d_eff_chunk`, `global_frontier`, `chunk_g`, `chunk_beta`.
// When `ctrl_ptr != nullptr`: reads `pos0 = ctrl_ptr[0]` and (if `C < 0`) `C = ctrl_ptr[4]`.
// Launch: grid(nh_kv, 1, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_prefill_route_evict_d256(
    const __nv_bfloat16* __restrict__ k_norope,     // [C, nh_kv, 256]
    const __nv_bfloat16* __restrict__ k_exp,        // [C, nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_cur,        // [C, nh_kv, 256]
    const float* __restrict__ gates_raw,            // [C, gates_stride]
    const float* __restrict__ p_loc_kv,             // [C, nh_kv, W]
    const float* __restrict__ a_log,                // [nh_kv]
    const float* __restrict__ dt_bias,              // [nh_kv]
    const float* __restrict__ b_proj_bias,          // [nh_kv]
    const float* __restrict__ router_proj_bias,     // [nh_kv]
    const float* __restrict__ router_stat_weights,  // [nh_kv, 3]
    const float* __restrict__ router_threshold,     // [nh_kv]
    const __nv_bfloat16* __restrict__ ring_k_exp,   // [nh_kv, W, 256]
    const __nv_bfloat16* __restrict__ ring_v,       // [nh_kv, W, 256]
    const float* __restrict__ ring_g,               // [nh_kv, W]
    const float* __restrict__ ring_win_mid,         // [nh_kv, W]
    const float* __restrict__ ring_partial_score,   // [nh_kv, W]
    float* __restrict__ k_sum,                      // [nh_kv, 256]
    float* __restrict__ knov_sum,                   // [nh_kv]
    float* __restrict__ knov_sq,                    // [nh_kv]
    float* __restrict__ vnorm_sum,                  // [nh_kv]
    float* __restrict__ vnorm_sq,                   // [nh_kv]
    float* __restrict__ rp_sum,                     // [nh_kv]
    float* __restrict__ rp_sq,                      // [nh_kv]
    const float* __restrict__ hnov_r_out,           // nullable [C]
    float* __restrict__ wmid_sum,                   // [nh_kv]
    float* __restrict__ wmid_sq,                    // [nh_kv]
    float* __restrict__ blk_sum,                    // [nh_kv]
    float* __restrict__ blk_sq,                     // [nh_kv]
    uint8_t* __restrict__ pending_keep_block,       // [nh_kv]
    float* __restrict__ d_eff,                      // [nh_kv]
    __nv_bfloat16* __restrict__ global_k_pool,      // [cap_blocks, kv_block_size, 256]
    __nv_bfloat16* __restrict__ global_v_pool,      // [cap_blocks, kv_block_size, 256]
    int32_t* __restrict__ block_table,              // [nh_kv, max_blocks_per_head]
    int32_t* __restrict__ kv_lens,                  // [nh_kv]
    int32_t* __restrict__ next_free_block,          // [1]
    float* __restrict__ chunk_win_mid,              // [nh_kv, W + C_max]
    float* __restrict__ chunk_partial,              // [nh_kv, W + C_max]
    float* __restrict__ chunk_g,                    // [C, nh_kv]
    __nv_bfloat16* __restrict__ chunk_beta,         // [C, nh_kv]
    uint8_t* __restrict__ ev_keep_chunk,            // [C, nh_kv]
    float* __restrict__ d_eff_chunk,                // [C, nh_kv]
    int32_t* __restrict__ global_frontier,          // [C, nh_kv]
    int32_t C,
    int32_t span_stride,                            // >= W + eff_C (e.g. W + max_chunk)
    int32_t nh_kv,
    int32_t gates_stride,
    int32_t S,
    int32_t W,
    int32_t B_span,
    int32_t win_min_d,
    int32_t win_obs_w,
    int32_t kv_block_size,
    int32_t max_blocks_per_head,
    int32_t cap_blocks,
    int32_t pos0,
    int32_t force_mode,
    float threshold_scale,
    int32_t router_sem_zscore,
    float router_sem_scale,
    int32_t min_evict_pos,
    int32_t read_only,
    const int32_t* __restrict__ ctrl_ptr,
    const __nv_bfloat16* __restrict__ router_mlp_b,
    const float* __restrict__ router_blk_prior_mean,
    const float* __restrict__ router_blk_prior_std,
    float* __restrict__ prev_blk_tail,
    int32_t router_mlp_rank,
    int32_t mlp_off,
    float router_prior_count,
    float router_block_carry
) {
    const int hkv = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    if (hkv >= nh_kv) return;
    if (ctrl_ptr != nullptr) {
        pos0 = ctrl_ptr[0];
        if (C < 0) C = ctrl_ptr[4];
    }
    if (C <= 0) return;

    const int span_len = W + C;
    float* c_wmid = chunk_win_mid + (size_t)hkv * span_stride;
    float* c_part = chunk_partial + (size_t)hkv * span_stride;

    const int prev_ring_lo = (pos0 > S) ? max(S, pos0 - W) : pos0;
    for (int u = d; u < span_len; u += 256) {
        const int32_t j = pos0 - W + u;
        float wm = 0.0f;
        float ps = 0.0f;
        if (j < pos0 && j >= prev_ring_lo) {
            const int slot = (j - S) % W;
            wm = ring_win_mid[(size_t)hkv * W + slot];
            ps = ring_partial_score[(size_t)hkv * W + slot];
        }
        if (j >= S) {
            const int t_lo = max(pos0, j + win_min_d);
            const int t_hi = min(pos0 + C, j + win_obs_w);
            for (int t = t_lo; t < t_hi; ++t) {
                const int r = t - pos0;
                const int j_lo = max(S, t - W + 1);
                const int loc_idx = j - j_lo;
                if (loc_idx >= 0 && loc_idx < W) {
                    wm += p_loc_kv[((size_t)r * nh_kv + hkv) * W + loc_idx];
                }
            }
        }
        c_wmid[u] = wm;
        c_part[u] = ps;
    }
    __syncthreads();

    __shared__ float smem[8];
    __shared__ int32_t sh_phys;
    __shared__ int32_t sh_off;
    __shared__ uint8_t sh_keep;

    float ks_reg = k_sum[(size_t)hkv * 256 + d];
    float kns_reg = (d == 0) ? knov_sum[hkv] : 0.0f;
    float knq_reg = (d == 0) ? knov_sq[hkv] : 0.0f;
    float vns_reg = (d == 0) ? vnorm_sum[hkv] : 0.0f;
    float vnq_reg = (d == 0) ? vnorm_sq[hkv] : 0.0f;
    float rps_reg = (d == 0) ? rp_sum[hkv] : 0.0f;
    float rpq_reg = (d == 0) ? rp_sq[hkv] : 0.0f;
    float wms_reg = (d == 0) ? wmid_sum[hkv] : 0.0f;
    float wmq_reg = (d == 0) ? wmid_sq[hkv] : 0.0f;
    float blks_reg = (d == 0) ? blk_sum[hkv] : 0.0f;
    float blkq_reg = (d == 0) ? blk_sq[hkv] : 0.0f;
    float prev_tail_reg = (d == 0) ? prev_blk_tail[hkv] : 0.0f;
    float deff_reg = (d == 0) ? d_eff[hkv] : 0.0f;
    uint8_t pend_reg = pending_keep_block[hkv];
    const int32_t base_kv_len = (d == 0) ? kv_lens[hkv] : 0;

    const float w0 = router_stat_weights[hkv * 3 + 0];
    const float w1 = router_stat_weights[hkv * 3 + 1];
    const float w2 = router_stat_weights[hkv * 3 + 2];
    const float thr_eff = router_threshold[hkv] * threshold_scale;
    const float neg_exp_a = -expf(a_log[hkv]);
    const float dt_b = dt_bias[hkv];
    const float b_b = b_proj_bias[hkv];
    const float r_b = router_proj_bias[hkv];

    for (int r = 0; r < C; ++r) {
        const int32_t t = pos0 + r;
        if (t < S) {
            if (d == 0) {
                ev_keep_chunk[(size_t)r * nh_kv + hkv] = 0u;
                d_eff_chunk[(size_t)r * nh_kv + hkv] = 0.0f;
                global_frontier[(size_t)r * nh_kv + hkv] = 0;
            }
            continue;
        }

        if (t >= S + W) {
            const int32_t j_evict = t - W;
            if (d == 0) {
                if ((j_evict - S) % B_span == 0) {
                    const int32_t b_idx = (j_evict - S) / B_span;
                    int32_t w_cnt = b_idx * B_span;
                    const int k_pool = (B_span >= 2) ? 2 : 1;
                    float top1 = m3tis_ark::NEG_INF;
                    float top2 = m3tis_ark::NEG_INF;
                    float tail_max = m3tis_ark::NEG_INF;
                    for (int bi = 0; bi < B_span; ++bi) {
                        const int u_bi = (j_evict + bi) - pos0 + W;
                        const float wm_log = logf(c_wmid[u_bi] + 1e-4f);
                        w_cnt += 1;
                        wms_reg += wm_log;
                        wmq_reg += wm_log * wm_log;
                        const float mean = wms_reg / (float)w_cnt;
                        const float std = sqrtf(fmaxf(wmq_reg / (float)w_cnt - mean * mean, 1e-4f));
                        const float z_wm = fminf(fmaxf((wm_log - mean) / std, -4.0f), 4.0f);
                        const float sc = c_part[u_bi] + w1 * z_wm;
                        if (sc >= top1) {
                            top2 = top1;
                            top1 = sc;
                        } else if (sc > top2) {
                            top2 = sc;
                        }
                        if (bi >= B_span - k_pool) {
                            tail_max = fmaxf(tail_max, sc);
                        }
                    }
                    float blk_score = (B_span >= 2) ? (0.5f * (top1 + top2)) : top1;
                    if (router_block_carry > 0.0f) {
                        blk_score += router_block_carry * prev_tail_reg;
                    }
                    prev_tail_reg = fmaxf(tail_max, 0.0f);
                    const float z_blk = m3tis_ark::compute_z_blk_v5(
                        blk_score, b_idx, blks_reg, blkq_reg, router_prior_count,
                        router_blk_prior_mean, router_blk_prior_std, hkv
                    );
                    const uint8_t force_keep = (min_evict_pos > 0 && j_evict < min_evict_pos) ? 1u : 0u;
                    pend_reg = (force_mode == 1) ? 0u : ((force_keep != 0u || z_blk >= thr_eff) ? 1u : 0u);
                    if (read_only == 0) pending_keep_block[hkv] = pend_reg;
                }
                sh_keep = pend_reg;
            }
            __syncthreads();
            const uint8_t keep_j = sh_keep;
            if (d == 0) {
                ev_keep_chunk[(size_t)r * nh_kv + hkv] = keep_j;
                const float g_ev = (j_evict < pos0)
                    ? ring_g[(size_t)hkv * W + ((j_evict - S) % W)]
                    : chunk_g[(size_t)(j_evict - pos0) * nh_kv + hkv];
                deff_reg = deff_reg * expf(fmaxf(g_ev, -80.0f)) + ((keep_j != 0) ? 0.0f : 1.0f);
                d_eff_chunk[(size_t)r * nh_kv + hkv] = deff_reg;
            }

            if (read_only == 0 && keep_j != 0) {
                if (d == 0) {
                    const int32_t pos_g = kv_lens[hkv];
                    const int32_t l_blk = pos_g / kv_block_size;
                    const int32_t off_in_blk = pos_g % kv_block_size;
                    int32_t phys = -1;
                    if (l_blk < max_blocks_per_head) {
                        if (off_in_blk == 0) {
                            phys = atomicAdd(next_free_block, 1);
                            if (phys < cap_blocks) {
                                block_table[(size_t)hkv * max_blocks_per_head + l_blk] = phys;
                            }
                        } else {
                            phys = block_table[(size_t)hkv * max_blocks_per_head + l_blk];
                        }
                        if (phys >= 0 && phys < cap_blocks) {
                            kv_lens[hkv] = pos_g + 1;
                        } else {
                            phys = -1;
                        }
                    }
                    sh_phys = phys;
                    sh_off = off_in_blk;
                }
                __syncthreads();
                if (sh_phys >= 0) {
                    const size_t dst = ((size_t)sh_phys * kv_block_size + sh_off) * 256 + d;
                    if (j_evict < pos0) {
                        const int ev_slot = (j_evict - S) % W;
                        const size_t src = ((size_t)hkv * W + ev_slot) * 256 + d;
                        global_k_pool[dst] = ring_k_exp[src];
                        global_v_pool[dst] = ring_v[src];
                    } else {
                        const size_t src = ((size_t)(j_evict - pos0) * nh_kv + hkv) * 256 + d;
                        global_k_pool[dst] = k_exp[src];
                        global_v_pool[dst] = v_cur[src];
                    }
                }
            }
        } else {
            if (d == 0) {
                ev_keep_chunk[(size_t)r * nh_kv + hkv] = 0u;
                d_eff_chunk[(size_t)r * nh_kv + hkv] = 0.0f;
            }
        }
        if (d == 0) {
            global_frontier[(size_t)r * nh_kv + hkv] = (read_only != 0) ? base_kv_len : kv_lens[hkv];
        }

        const size_t cur_off = ((size_t)r * nh_kv + hkv) * 256 + d;
        const float kn_v = __bfloat162float(k_norope[cur_off]);
        const float v_v = __bfloat162float(v_cur[cur_off]);

        const float kn_sq = m3tis_ark::block_sum_256(kn_v * kn_v, smem);
        const float k_hat = kn_v / fmaxf(sqrtf(kn_sq), 1e-12f);
        const float ks_sq = m3tis_ark::block_sum_256(ks_reg * ks_reg, smem);
        const float dot_ks = m3tis_ark::block_sum_256(k_hat * ks_reg, smem);
        const float v_sq = m3tis_ark::block_sum_256(v_v * v_v, smem);
        ks_reg += k_hat;

        if (d == 0) {
            const int32_t prev_cnt = t - S;
            const int32_t new_cnt = prev_cnt + 1;
            const float knov_cur =
                (prev_cnt > 0) ? fmaxf(1.0f - dot_ks / fmaxf(sqrtf(ks_sq), 1e-12f), 1e-4f) : 1e-4f;
            kns_reg += knov_cur;
            knq_reg += knov_cur * knov_cur;
            const float kn_m = kns_reg / (float)new_cnt;
            const float kn_sd = sqrtf(fmaxf(knq_reg / (float)new_cnt - kn_m * kn_m, 1e-4f));
            const float z_knov = fminf(fmaxf((knov_cur - kn_m) / kn_sd, -4.0f), 4.0f);

            const float vnorm_log = logf(sqrtf(v_sq) + 1e-4f);
            vns_reg += vnorm_log;
            vnq_reg += vnorm_log * vnorm_log;
            const float vn_m = vns_reg / (float)new_cnt;
            const float vn_sd = sqrtf(fmaxf(vnq_reg / (float)new_cnt - vn_m * vn_m, 1e-4f));
            const float z_vnorm = fminf(fmaxf((vnorm_log - vn_m) / vn_sd, -4.0f), 4.0f);

            const float* gr = gates_raw + (size_t)r * gates_stride;
            float r_raw = __bfloat162float(__float2bfloat16_rn(gr[2 * nh_kv + hkv] + r_b));
            r_raw = m3tis_ark::add_router_mlp_residual(r_raw, gr, mlp_off, router_mlp_rank, router_mlp_b, hkv);
            float r_sem;
            if (router_sem_zscore != 0) {
                rps_reg += r_raw;
                rpq_reg += r_raw * r_raw;
                const float rp_m = rps_reg / (float)new_cnt;
                const float rp_sd = sqrtf(fmaxf(rpq_reg / (float)new_cnt - rp_m * rp_m, 1e-4f));
                const float z_rp = fminf(fmaxf((r_raw - rp_m) / rp_sd, -4.0f), 4.0f);
                r_sem = router_sem_scale * z_rp;
            } else {
                r_sem = router_sem_scale * tanhf(r_raw);
            }
            const float r_hnov = (hnov_r_out != nullptr) ? hnov_r_out[r] : 0.0f;
            c_part[W + r] = r_sem + w0 * z_knov + w2 * z_vnorm + r_hnov;

            const float a_val = __bfloat162float(__float2bfloat16_rn(gr[hkv]));
            chunk_g[(size_t)r * nh_kv + hkv] = neg_exp_a * m3tis_ark::softplus_f32(a_val + dt_b);
            const float b_val = __bfloat162float(__float2bfloat16_rn(gr[nh_kv + hkv] + b_b));
            chunk_beta[(size_t)r * nh_kv + hkv] =
                __float2bfloat16_rn(m3tis_ark::sigmoid_f32(b_val));
        }
        __syncthreads();
    }

    if (read_only == 0) {
        k_sum[(size_t)hkv * 256 + d] = ks_reg;
        if (d == 0) {
            knov_sum[hkv] = kns_reg;
            knov_sq[hkv] = knq_reg;
            vnorm_sum[hkv] = vns_reg;
            vnorm_sq[hkv] = vnq_reg;
            if (router_sem_zscore != 0) {
                rp_sum[hkv] = rps_reg;
                rp_sq[hkv] = rpq_reg;
            }
            wmid_sum[hkv] = wms_reg;
            wmid_sq[hkv] = wmq_reg;
            blk_sum[hkv] = blks_reg;
            blk_sq[hkv] = blkq_reg;
            prev_blk_tail[hkv] = prev_tail_reg;
            d_eff[hkv] = deff_reg;
        }
    }
}

// ============================================================================
// 27. Chunked Prefill / Verify / Commit Step 3: Register-Resident GDN Chunk (D=256).
// Supports read-only verify (`gdn_state_out == nullptr`) and commit-only (`o_gdn_out == nullptr`).
// Launch: grid(nh_kv, 8, 1), block(32, 8, 1)
// ============================================================================
__global__ void __launch_bounds__(256) m3tis_ark_gdn_prefill_gdn_chunk_d256(
    const __nv_bfloat16* __restrict__ q_r,        // nullable [C, nh_q, 256] (only if o_gdn_out != nullptr)
    const __nv_bfloat16* __restrict__ k_r,        // [C, nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_r,        // [C, nh_kv, 256]
    const float* __restrict__ chunk_g,            // [C, nh_kv]
    const __nv_bfloat16* __restrict__ chunk_beta, // [C, nh_kv]
    const uint8_t* __restrict__ ev_keep_chunk,    // [C, nh_kv]
    const __nv_bfloat16* __restrict__ ring_k_r,   // [nh_kv, W, 256]
    const __nv_bfloat16* __restrict__ ring_v_r,   // [nh_kv, W, 256]
    const float* __restrict__ ring_g,             // [nh_kv, W]
    const __nv_bfloat16* __restrict__ ring_beta,  // [nh_kv, W]
    const float* __restrict__ gdn_scale,          // [nh_q, 256]
    const float* __restrict__ gdn_state_in,       // [nh_kv, 256, 256]
    float* __restrict__ gdn_state_out,            // nullable [nh_kv, 256, 256] (nullptr for read-only verify)
    const float* __restrict__ d_eff_chunk,        // [C, nh_kv]
    float* __restrict__ o_gdn_out,                // nullable [C, nh_q, 256] (nullptr for commit_verify)
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t force_mode,
    const int32_t* __restrict__ ctrl_ptr,
    int32_t allow_neg_eigval,
    int32_t min_evict_pos
) {
    if (ctrl_ptr != nullptr) {
        pos0 = ctrl_ptr[0];
        if (C < 0) C = ctrl_ptr[4];
    }
    if (C <= 0 || pos0 + C - 1 < S + W || (force_mode != 1 && min_evict_pos > 0 && pos0 + C - 1 < min_evict_pos + W)) return;

    const int hkv = blockIdx.x;
    const int v_blk = blockIdx.y; // 0..7
    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..7
    const int tid = ty * 32 + tx; // 0..255
    const int v_col = v_blk * 32 + tx;
    const int G = nh_q / nh_kv;

    const size_t s_base = (size_t)hkv * (256 * 256);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        s_reg[j] = gdn_state_in[s_base + (size_t)(ty * 32 + j) * 256 + v_col];
    }

    __shared__ float k_sh[256];
    __shared__ float q_sh[256];
    __shared__ float red[8][32];

    for (int r = 0; r < C; ++r) {
        const int32_t t = pos0 + r;
        if (t < S + W) continue;
        const int32_t j_evict = t - W;
        const uint8_t keep_j = ev_keep_chunk[(size_t)r * nh_kv + hkv];
        const float g_ev = (j_evict < pos0)
            ? ring_g[(size_t)hkv * W + ((j_evict - S) % W)]
            : chunk_g[(size_t)(j_evict - pos0) * nh_kv + hkv];
        const float decay = expf(g_ev);
        if (keep_j != 0) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s_reg[j] *= decay;
            }
        } else {
            float kv, v_val, beta_raw;
            if (j_evict < pos0) {
                const int ev_slot = (j_evict - S) % W;
                kv = __bfloat162float(ring_k_r[((size_t)hkv * W + ev_slot) * 256 + tid]);
                v_val = __bfloat162float(ring_v_r[((size_t)hkv * W + ev_slot) * 256 + v_col]);
                beta_raw = __bfloat162float(ring_beta[(size_t)hkv * W + ev_slot]);
            } else {
                const int rr = j_evict - pos0;
                kv = __bfloat162float(k_r[((size_t)rr * nh_kv + hkv) * 256 + tid]);
                v_val = __bfloat162float(v_r[((size_t)rr * nh_kv + hkv) * 256 + v_col]);
                beta_raw = __bfloat162float(chunk_beta[(size_t)rr * nh_kv + hkv]);
            }

            const float k2 = m3tis_ark::warp_sum(kv * kv);
            if (tx == 0) red[ty][0] = k2;
            __syncthreads();
            const float k_sum8 = red[0][0] + red[1][0] + red[2][0] + red[3][0] +
                                 red[4][0] + red[5][0] + red[6][0] + red[7][0];
            k_sh[tid] = kv * rsqrtf(k_sum8 + 1e-6f);
            __syncthreads();

            const float beta_scale = (allow_neg_eigval != 0) ? 2.0f : 1.0f;
            const float beta_eff = beta_raw * beta_scale;

            float kv_part = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s_reg[j] *= decay;
                kv_part = fmaf(s_reg[j], k_sh[ty * 32 + j], kv_part);
            }
            red[ty][tx] = kv_part;
            __syncthreads();

            const float kv_mem = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx] +
                                 red[4][tx] + red[5][tx] + red[6][tx] + red[7][tx];
            const float delta = (v_val - kv_mem) * beta_eff;

#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s_reg[j] = fmaf(k_sh[ty * 32 + j], delta, s_reg[j]);
            }
        }

        const float d_cur = d_eff_chunk[(size_t)r * nh_kv + hkv];
        if (o_gdn_out != nullptr && q_r != nullptr && force_mode == 0 && d_cur > 1e-6f) {
            for (int g = 0; g < G; ++g) {
                const int hq = hkv * G + g;
                const float qv = __bfloat162float(q_r[((size_t)r * nh_q + hq) * 256 + tid]);
                const float q2 = m3tis_ark::warp_sum(qv * qv);
                __syncthreads();
                if (tx == 0) red[ty][0] = q2;
                __syncthreads();
                const float q_sum8 = red[0][0] + red[1][0] + red[2][0] + red[3][0] +
                                     red[4][0] + red[5][0] + red[6][0] + red[7][0];
                const float q_inv = (1.0f / fmaxf(sqrtf(q_sum8), 1e-12f)) * m3tis_ark::INV_SQRT_256;
                q_sh[tid] = qv * q_inv;
                __syncthreads();

                float o_part = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    o_part = fmaf(s_reg[j], q_sh[ty * 32 + j], o_part);
                }
                red[ty][tx] = o_part;
                __syncthreads();

                if (ty == 0) {
                    const float o_val = (red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx] +
                                         red[4][tx] + red[5][tx] + red[6][tx] + red[7][tx]) *
                                        gdn_scale[(size_t)hq * 256 + v_col];
                    o_gdn_out[((size_t)r * nh_q + hq) * 256 + v_col] = o_val;
                }
            }
        }
        __syncthreads();
    }

    if (gdn_state_out != nullptr) {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            gdn_state_out[s_base + (size_t)(ty * 32 + j) * 256 + v_col] = s_reg[j];
        }
    }
}

// ============================================================================
// 28. Chunked Prefill / Commit Step 4: Commit Final Sink & Local Ring Buffer State (D=256).
// Launch: grid(nh_kv, 1, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_prefill_commit_ring_d256(
    const __nv_bfloat16* __restrict__ k_exp,        // [C, nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_cur,        // [C, nh_kv, 256]
    const __nv_bfloat16* __restrict__ k_r,          // [C, nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_r,          // [C, nh_kv, 256]
    const float* __restrict__ chunk_g,              // [C, nh_kv]
    const __nv_bfloat16* __restrict__ chunk_beta,   // [C, nh_kv]
    const float* __restrict__ chunk_win_mid,        // [nh_kv, span_stride]
    const float* __restrict__ chunk_partial,        // [nh_kv, span_stride]
    __nv_bfloat16* __restrict__ sink_k,             // [nh_kv, S, 256]
    __nv_bfloat16* __restrict__ sink_v,             // [nh_kv, S, 256]
    __nv_bfloat16* __restrict__ ring_k_exp,         // [nh_kv, W, 256]
    __nv_bfloat16* __restrict__ ring_v,             // [nh_kv, W, 256]
    __nv_bfloat16* __restrict__ ring_k_r,           // [nh_kv, W, 256]
    __nv_bfloat16* __restrict__ ring_v_r,           // [nh_kv, W, 256]
    float* __restrict__ ring_g,                     // [nh_kv, W]
    __nv_bfloat16* __restrict__ ring_beta,          // [nh_kv, W]
    int32_t* __restrict__ ring_pos,                 // [W]
    float* __restrict__ ring_win_mid,               // [nh_kv, W]
    float* __restrict__ ring_partial_score,         // [nh_kv, W]
    int32_t C,
    int32_t span_stride,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    const int32_t* __restrict__ ctrl_ptr,
    int32_t skip_gdn
) {
    const int hkv = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    if (hkv >= nh_kv) return;
    if (ctrl_ptr != nullptr) {
        pos0 = ctrl_ptr[0];
        if (C < 0) C = ctrl_ptr[4];
    }
    if (C <= 0) return;

    const int32_t t_end = pos0 + C;

    const int32_t sink_hi = min(t_end, S);
    for (int32_t j = pos0; j < sink_hi; ++j) {
        const size_t src = ((size_t)(j - pos0) * nh_kv + hkv) * 256 + d;
        const size_t dst = ((size_t)hkv * S + j) * 256 + d;
        sink_k[dst] = k_exp[src];
        sink_v[dst] = v_cur[src];
    }

    if (t_end <= S) return;
    const int32_t ring_start = max(S, t_end - W);
    const float* c_wmid = chunk_win_mid + (size_t)hkv * span_stride;
    const float* c_part = chunk_partial + (size_t)hkv * span_stride;

    for (int32_t j = ring_start; j < t_end; ++j) {
        const int slot = (j - S) % W;
        const int u = j - pos0 + W;
        if (d == 0) {
            ring_win_mid[(size_t)hkv * W + slot] = c_wmid[u];
        }
        if (j >= pos0) {
            const int r = j - pos0;
            const size_t src = ((size_t)r * nh_kv + hkv) * 256 + d;
            const size_t dst = ((size_t)hkv * W + slot) * 256 + d;
            ring_k_exp[dst] = k_exp[src];
            ring_v[dst] = v_cur[src];
            if (skip_gdn == 0 && k_r != nullptr && v_r != nullptr) {
                ring_k_r[dst] = k_r[src];
                ring_v_r[dst] = v_r[src];
            }
            if (d == 0) {
                ring_g[(size_t)hkv * W + slot] = chunk_g[(size_t)r * nh_kv + hkv];
                ring_beta[(size_t)hkv * W + slot] = chunk_beta[(size_t)r * nh_kv + hkv];
                ring_partial_score[(size_t)hkv * W + slot] = c_part[u];
                if (hkv == 0) ring_pos[slot] = j;
            }
        }
    }
}

// ============================================================================
// 29. Chunked Prefill / Verify Step 5: Q-Tiled Paged Global Attention + LSE & GDN Merge + Optional Gate (D=256).
// 8 warps x 2 queries/warp share 8-token BF16 K/V tiles in 8 KiB smem -> 16x fewer KV HBM reads!
// When `read_only != 0` (DFlash verify), also attends to any newly-promoted tokens in `0..r` straight from ring/chunk.
// Launch: grid((C + 15) / 16, nh_q, 1), block(256, 1, 1)
// ============================================================================
__global__ void __launch_bounds__(256) m3tis_ark_gdn_prefill_global_merge_d256(
    const __nv_bfloat16* __restrict__ q_exp,         // [C, nh_q, 256]
    const __nv_bfloat16* __restrict__ global_k_pool, // [cap_blocks, kv_block_size, 256]
    const __nv_bfloat16* __restrict__ global_v_pool, // [cap_blocks, kv_block_size, 256]
    const int32_t* __restrict__ block_table,         // [nh_kv, max_blocks_per_head]
    const int32_t* __restrict__ global_frontier,     // [C, nh_kv]
    const float* __restrict__ o_base,                // [C, nh_q, 256]
    const float* __restrict__ lse_base,              // [C, nh_q]
    const float* __restrict__ o_gdn,                 // [C, nh_q, 256]
    const float* __restrict__ d_eff_chunk,           // [C, nh_kv]
    const float* __restrict__ gates_raw,             // [C, gates_stride]
    const float* __restrict__ mass_proj_bias,        // [nh_q]
    const float* __restrict__ raw_mass_scale,        // [nh_q]
    const __nv_bfloat16* __restrict__ qg_raw,        // nullable [C, qg_stride] (gate at hq*512+256+d)
    const __nv_bfloat16* __restrict__ ring_k_exp,    // nullable (only for read_only verify)
    const __nv_bfloat16* __restrict__ ring_v,        // nullable (only for read_only verify)
    const __nv_bfloat16* __restrict__ k_exp_cur,     // nullable (only for read_only verify)
    const __nv_bfloat16* __restrict__ v_cur,         // nullable (only for read_only verify)
    const uint8_t* __restrict__ ev_keep_chunk,       // nullable (only for read_only verify)
    __nv_bfloat16* __restrict__ out_bf16,            // [C, nh_q, 256]
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t gates_stride,
    int32_t qg_stride,
    int32_t kv_block_size,
    int32_t max_blocks_per_head,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t force_mode,
    int32_t read_only,
    float attn_scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int r_base = blockIdx.x * 16;
    const int hq = blockIdx.y;
    if (r_base >= C || hq >= nh_q) return;
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];

    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hkv = hq / (nh_q / nh_kv);

    float q0[2], q1[2], q2[2], q3[2], q4[2], q5[2], q6[2], q7[2];
    float a0[2] = {0}, a1[2] = {0}, a2[2] = {0}, a3[2] = {0};
    float a4[2] = {0}, a5[2] = {0}, a6[2] = {0}, a7[2] = {0};
    float m_w[2] = {m3tis_ark::NEG_INF, m3tis_ark::NEG_INF};
    float l_w[2] = {0.0f, 0.0f};
    int r_q[2];
    int front_q[2];

#pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        const int r = r_base + warp * 2 + qi;
        r_q[qi] = r;
        if (r < C) {
            front_q[qi] = (force_mode == 1) ? 0 : global_frontier[(size_t)r * nh_kv + hkv];
            const __nv_bfloat16* qr = q_exp + ((size_t)r * nh_q + hq) * 256;
            m3tis_ark::load_bf16x4(qr + lane * 4, q0[qi], q1[qi], q2[qi], q3[qi]);
            m3tis_ark::load_bf16x4(qr + 128 + lane * 4, q4[qi], q5[qi], q6[qi], q7[qi]);
        } else {
            front_q[qi] = 0;
            q0[qi] = q1[qi] = q2[qi] = q3[qi] = q4[qi] = q5[qi] = q6[qi] = q7[qi] = 0.0f;
        }
    }

    const int last_r = min(r_base + 15, C - 1);
    const int max_front = (force_mode == 1) ? 0 : global_frontier[(size_t)last_r * nh_kv + hkv];

    if (max_front > 0) {
        const int32_t* bt = block_table + (size_t)hkv * max_blocks_per_head;
        __shared__ __align__(16) __nv_bfloat16 k_sh[8][256];
        __shared__ __align__(16) __nv_bfloat16 v_sh[8][256];

        const int k_row = tid >> 5;         // 0..7
        const int k_col8 = (tid & 31) * 8;  // 0, 8, ..., 248

        for (int t0 = 0; t0 < max_front; t0 += 8) {
            const int t_load = t0 + k_row;
            if (t_load < max_front) {
                const int l_blk = t_load / kv_block_size;
                const int off = t_load - l_blk * kv_block_size;
                const int phys = bt[l_blk];
                const size_t kv_off = ((size_t)phys * kv_block_size + off) * 256 + k_col8;
                *reinterpret_cast<uint4*>(&k_sh[k_row][k_col8]) =
                    *reinterpret_cast<const uint4*>(global_k_pool + kv_off);
                *reinterpret_cast<uint4*>(&v_sh[k_row][k_col8]) =
                    *reinterpret_cast<const uint4*>(global_v_pool + kv_off);
            }
            __syncthreads();

            const int tile_len = min(8, max_front - t0);
            for (int tk = 0; tk < tile_len; ++tk) {
                const int t = t0 + tk;
                float k0, k1, k2, k3, k4, k5, k6, k7;
                float v0, v1, v2, v3, v4, v5, v6, v7;
                m3tis_ark::load_bf16x4(&k_sh[tk][lane * 4], k0, k1, k2, k3);
                m3tis_ark::load_bf16x4(&k_sh[tk][128 + lane * 4], k4, k5, k6, k7);
                m3tis_ark::load_bf16x4(&v_sh[tk][lane * 4], v0, v1, v2, v3);
                m3tis_ark::load_bf16x4(&v_sh[tk][128 + lane * 4], v4, v5, v6, v7);
#pragma unroll
                for (int qi = 0; qi < 2; ++qi) {
                    if (t < front_q[qi]) {
                        float dot = fmaf(q0[qi], k0, fmaf(q1[qi], k1, fmaf(q2[qi], k2, q3[qi] * k3))) +
                                    fmaf(q4[qi], k4, fmaf(q5[qi], k5, fmaf(q6[qi], k6, q7[qi] * k7)));
                        dot = m3tis_ark::warp_sum(dot) * attn_scale;
                        float m_new = fmaxf(m_w[qi], dot);
                        float alpha = (m_w[qi] > m3tis_ark::VALID_LSE) ? expf(m_w[qi] - m_new) : 0.0f;
                        float p = expf(dot - m_new);
                        l_w[qi] = l_w[qi] * alpha + p;
                        m_w[qi] = m_new;
                        a0[qi] = fmaf(p, v0, a0[qi] * alpha);
                        a1[qi] = fmaf(p, v1, a1[qi] * alpha);
                        a2[qi] = fmaf(p, v2, a2[qi] * alpha);
                        a3[qi] = fmaf(p, v3, a3[qi] * alpha);
                        a4[qi] = fmaf(p, v4, a4[qi] * alpha);
                        a5[qi] = fmaf(p, v5, a5[qi] * alpha);
                        a6[qi] = fmaf(p, v6, a6[qi] * alpha);
                        a7[qi] = fmaf(p, v7, a7[qi] * alpha);
                    }
                }
            }
            __syncthreads();
        }
    }

    // DFlash read-only verify: also attend to any newly-promoted keys exiting during rows 0..r
    if (read_only != 0 && force_mode != 1 && ev_keep_chunk != nullptr) {
        const __nv_bfloat16* rk_base = ring_k_exp + (size_t)hkv * W * 256;
        const __nv_bfloat16* rv_base = ring_v + (size_t)hkv * W * 256;
#pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
            const int r = r_q[qi];
            if (r >= C) continue;
            for (int u = 0; u <= r; ++u) {
                const int32_t tu = pos0 + u;
                if (tu < S + W) continue;
                if (ev_keep_chunk[(size_t)u * nh_kv + hkv] == 0u) continue;
                const int32_t j = tu - W;
                const __nv_bfloat16* kp;
                const __nv_bfloat16* vp;
                if (j < pos0) {
                    const int slot = (j - S) % W;
                    kp = rk_base + (size_t)slot * 256;
                    vp = rv_base + (size_t)slot * 256;
                } else {
                    const size_t off_c = ((size_t)(j - pos0) * nh_kv + hkv) * 256;
                    kp = k_exp_cur + off_c;
                    vp = v_cur + off_c;
                }
                float k0, k1, k2, k3, k4, k5, k6, k7;
                float v0, v1, v2, v3, v4, v5, v6, v7;
                m3tis_ark::load_bf16x4(kp + lane * 4, k0, k1, k2, k3);
                m3tis_ark::load_bf16x4(kp + 128 + lane * 4, k4, k5, k6, k7);
                m3tis_ark::load_bf16x4(vp + lane * 4, v0, v1, v2, v3);
                m3tis_ark::load_bf16x4(vp + 128 + lane * 4, v4, v5, v6, v7);
                float dot = fmaf(q0[qi], k0, fmaf(q1[qi], k1, fmaf(q2[qi], k2, q3[qi] * k3))) +
                            fmaf(q4[qi], k4, fmaf(q5[qi], k5, fmaf(q6[qi], k6, q7[qi] * k7)));
                dot = m3tis_ark::warp_sum(dot) * attn_scale;
                float m_new = fmaxf(m_w[qi], dot);
                float alpha = (m_w[qi] > m3tis_ark::VALID_LSE) ? expf(m_w[qi] - m_new) : 0.0f;
                float p = expf(dot - m_new);
                l_w[qi] = l_w[qi] * alpha + p;
                m_w[qi] = m_new;
                a0[qi] = fmaf(p, v0, a0[qi] * alpha);
                a1[qi] = fmaf(p, v1, a1[qi] * alpha);
                a2[qi] = fmaf(p, v2, a2[qi] * alpha);
                a3[qi] = fmaf(p, v3, a3[qi] * alpha);
                a4[qi] = fmaf(p, v4, a4[qi] * alpha);
                a5[qi] = fmaf(p, v5, a5[qi] * alpha);
                a6[qi] = fmaf(p, v6, a6[qi] * alpha);
                a7[qi] = fmaf(p, v7, a7[qi] * alpha);
            }
        }
    }

    const float ms = m3tis_ark::softplus_f32(raw_mass_scale[hq]);
    const float m_bias = mass_proj_bias[hq];

#pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        const int r = r_q[qi];
        if (r >= C) continue;
        const size_t row_off = ((size_t)r * nh_q + hq) * 256;
        const size_t lo_off = row_off + lane * 4;
        const size_t hi_off = row_off + 128 + lane * 4;
        const float lse_b = lse_base[(size_t)r * nh_q + hq];
        float oE[8] = {
            o_base[lo_off + 0], o_base[lo_off + 1], o_base[lo_off + 2], o_base[lo_off + 3],
            o_base[hi_off + 0], o_base[hi_off + 1], o_base[hi_off + 2], o_base[hi_off + 3],
        };
        float lse_E = lse_b;

        if (m_w[qi] > m3tis_ark::VALID_LSE && l_w[qi] > 0.0f) {
            const float inv_l = 1.0f / fmaxf(l_w[qi], 1e-30f);
            const float lse_g = m_w[qi] + logf(fmaxf(l_w[qi], 1e-30f));
            const float m = fmaxf(lse_b, lse_g);
            const float wb = (lse_b > m3tis_ark::VALID_LSE) ? expf(lse_b - m) : 0.0f;
            const float wg = expf(lse_g - m);
            const float inv_z = 1.0f / fmaxf(wb + wg, 1e-30f);
            oE[0] = (wb * oE[0] + wg * (a0[qi] * inv_l)) * inv_z;
            oE[1] = (wb * oE[1] + wg * (a1[qi] * inv_l)) * inv_z;
            oE[2] = (wb * oE[2] + wg * (a2[qi] * inv_l)) * inv_z;
            oE[3] = (wb * oE[3] + wg * (a3[qi] * inv_l)) * inv_z;
            oE[4] = (wb * oE[4] + wg * (a4[qi] * inv_l)) * inv_z;
            oE[5] = (wb * oE[5] + wg * (a5[qi] * inv_l)) * inv_z;
            oE[6] = (wb * oE[6] + wg * (a6[qi] * inv_l)) * inv_z;
            oE[7] = (wb * oE[7] + wg * (a7[qi] * inv_l)) * inv_z;
            lse_E = m + logf(fmaxf(wb + wg, 1e-30f));
        }

        const float d_val = d_eff_chunk[(size_t)r * nh_kv + hkv];
        if (force_mode == 0 && d_val > 1e-6f && lse_E > m3tis_ark::VALID_LSE) {
            const float s_gdn = __bfloat162float(__float2bfloat16_rn(
                gates_raw[(size_t)r * gates_stride + 3 * nh_kv + hq] + m_bias
            ));
            const float log_d = log1pf(fmaxf(d_val, 0.0f));
            const float w_E = m3tis_ark::sigmoid_f32(ms * (lse_E - log_d - s_gdn));
            const float w_g = 1.0f - w_E;
            oE[0] = w_E * oE[0] + w_g * o_gdn[lo_off + 0];
            oE[1] = w_E * oE[1] + w_g * o_gdn[lo_off + 1];
            oE[2] = w_E * oE[2] + w_g * o_gdn[lo_off + 2];
            oE[3] = w_E * oE[3] + w_g * o_gdn[lo_off + 3];
            oE[4] = w_E * oE[4] + w_g * o_gdn[hi_off + 0];
            oE[5] = w_E * oE[5] + w_g * o_gdn[hi_off + 1];
            oE[6] = w_E * oE[6] + w_g * o_gdn[hi_off + 2];
            oE[7] = w_E * oE[7] + w_g * o_gdn[hi_off + 3];
        }

        if (qg_raw != nullptr) {
            const __nv_bfloat16* gp = qg_raw + (size_t)r * qg_stride + (size_t)hq * 512 + 256;
            float g0, g1, g2, g3, g4, g5, g6, g7;
            m3tis_ark::load_bf16x4(gp + lane * 4, g0, g1, g2, g3);
            m3tis_ark::load_bf16x4(gp + 128 + lane * 4, g4, g5, g6, g7);
            oE[0] = __bfloat162float(__float2bfloat16_rn(oE[0])) * __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g0)));
            oE[1] = __bfloat162float(__float2bfloat16_rn(oE[1])) * __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g1)));
            oE[2] = __bfloat162float(__float2bfloat16_rn(oE[2])) * __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g2)));
            oE[3] = __bfloat162float(__float2bfloat16_rn(oE[3])) * __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g3)));
            oE[4] = __bfloat162float(__float2bfloat16_rn(oE[4])) * __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g4)));
            oE[5] = __bfloat162float(__float2bfloat16_rn(oE[5])) * __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g5)));
            oE[6] = __bfloat162float(__float2bfloat16_rn(oE[6])) * __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g6)));
            oE[7] = __bfloat162float(__float2bfloat16_rn(oE[7])) * __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g7)));
        }

        __nv_bfloat16* dst_lo = out_bf16 + lo_off;
        dst_lo[0] = __float2bfloat16_rn(oE[0]);
        dst_lo[1] = __float2bfloat16_rn(oE[1]);
        dst_lo[2] = __float2bfloat16_rn(oE[2]);
        dst_lo[3] = __float2bfloat16_rn(oE[3]);
        __nv_bfloat16* dst_hi = out_bf16 + hi_off;
        dst_hi[0] = __float2bfloat16_rn(oE[4]);
        dst_hi[1] = __float2bfloat16_rn(oE[5]);
        dst_hi[2] = __float2bfloat16_rn(oE[6]);
        dst_hi[3] = __float2bfloat16_rn(oE[7]);
    }
}

// ============================================================================
// 30. Split-K DFlash Read-Only Verify Final Merge (D=256).
// Combines Base + Split-K Global Partials + <=r Newly-Promoted Verify Keys + Partition-Ratio GDN + Sigmoid Gate.
// Launch: grid(nh_q, C, 1), block(256, 1, 1)
// ============================================================================
__global__ void m3tis_ark_gdn_verify_final_merge_d256(
    const __nv_bfloat16* __restrict__ q_exp,         // [C, nh_q, 256]
    const float* __restrict__ o_base,                // [C, nh_q, 256]
    const float* __restrict__ lse_base,              // [C, nh_q]
    const float* __restrict__ o_part,                // [C, nh_q, num_splits, 256]
    const float* __restrict__ lse_part,              // [C, nh_q, num_splits]
    const float* __restrict__ o_gdn,                 // [C, nh_q, 256]
    const float* __restrict__ d_eff_chunk,           // [C, nh_kv]
    const float* __restrict__ gates_raw,             // [C, gates_stride]
    const float* __restrict__ mass_proj_bias,        // [nh_q]
    const float* __restrict__ raw_mass_scale,        // [nh_q]
    const __nv_bfloat16* __restrict__ qg_raw,        // nullable [C, qg_stride]
    const __nv_bfloat16* __restrict__ ring_k_exp,    // [nh_kv, W, 256]
    const __nv_bfloat16* __restrict__ ring_v,        // [nh_kv, W, 256]
    const __nv_bfloat16* __restrict__ k_exp_cur,     // [C, nh_kv, 256]
    const __nv_bfloat16* __restrict__ v_cur,         // [C, nh_kv, 256]
    const uint8_t* __restrict__ ev_keep_chunk,       // [C, nh_kv]
    __nv_bfloat16* __restrict__ out_bf16,            // [C, nh_q, 256]
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t num_splits,
    int32_t gates_stride,
    int32_t qg_stride,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t force_mode,
    float attn_scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int hq = blockIdx.x;
    const int r = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    if (hq >= nh_q || r >= C) return;
    const int32_t base_pos = (ctrl_ptr != nullptr) ? ctrl_ptr[0] : pos0;
    const int hkv = hq / (nh_q / nh_kv);
    const int lane = d & 31;
    const int warp = d >> 5;

    __shared__ float sh_warp[8];
    __shared__ float sh_dot;

    // 1. Online softmax over any newly-promoted verify keys exiting during rows 0..r
    float m_ext = m3tis_ark::NEG_INF;
    float l_ext = 0.0f;
    float a_ext = 0.0f;
    if (force_mode != 1 && ev_keep_chunk != nullptr) {
        const float q_val = __bfloat162float(q_exp[((size_t)r * nh_q + hq) * 256 + d]);
        const __nv_bfloat16* rk_base = ring_k_exp + (size_t)hkv * W * 256;
        const __nv_bfloat16* rv_base = ring_v + (size_t)hkv * W * 256;
        for (int u = 0; u <= r; ++u) {
            const int32_t tu = base_pos + u;
            if (tu < S + W) continue;
            if (ev_keep_chunk[(size_t)u * nh_kv + hkv] == 0u) continue;
            const int32_t j = tu - W;
            float k_val, v_val;
            if (j < base_pos) {
                const int slot = (j - S) % W;
                k_val = __bfloat162float(rk_base[(size_t)slot * 256 + d]);
                v_val = __bfloat162float(rv_base[(size_t)slot * 256 + d]);
            } else {
                const size_t off_c = ((size_t)(j - base_pos) * nh_kv + hkv) * 256 + d;
                k_val = __bfloat162float(k_exp_cur[off_c]);
                v_val = __bfloat162float(v_cur[off_c]);
            }
            const float w_part = m3tis_ark::warp_sum(q_val * k_val);
            if (lane == 0) sh_warp[warp] = w_part;
            __syncthreads();
            if (warp == 0) {
                float s = (lane < 8) ? sh_warp[lane] : 0.0f;
                s = m3tis_ark::warp_sum(s);
                if (lane == 0) sh_dot = s * attn_scale;
            }
            __syncthreads();
            const float dot = sh_dot;
            __syncthreads();
            const float m_new = fmaxf(m_ext, dot);
            const float alpha = (m_ext > m3tis_ark::VALID_LSE) ? expf(m_ext - m_new) : 0.0f;
            const float p = expf(dot - m_new);
            l_ext = l_ext * alpha + p;
            a_ext = fmaf(p, v_val, a_ext * alpha);
            m_ext = m_new;
        }
    }
    const float lse_ext = (m_ext > m3tis_ark::VALID_LSE && l_ext > 0.0f)
                              ? (m_ext + logf(fmaxf(l_ext, 1e-30f)))
                              : m3tis_ark::NEG_INF;
    const float o_ext = (l_ext > 0.0f) ? (a_ext / fmaxf(l_ext, 1e-30f)) : 0.0f;

    // 2. Exact LSE merge of Base + Split-K Global Partials + Newly-Promoted Extra
    const size_t rh_idx = (size_t)r * nh_q + hq;
    const float lse_b = lse_base[rh_idx];
    const float* lse_p_row = lse_part + rh_idx * num_splits;
    const float* o_p_row = o_part + rh_idx * num_splits * 256;

    float m_all = fmaxf(lse_b, lse_ext);
    for (int sp = 0; sp < num_splits; ++sp) {
        m_all = fmaxf(m_all, lse_p_row[sp]);
    }

    float o_E = 0.0f;
    float lse_E = m3tis_ark::NEG_INF;
    if (m_all > m3tis_ark::VALID_LSE) {
        float wb = (lse_b > m3tis_ark::VALID_LSE) ? expf(lse_b - m_all) : 0.0f;
        float z = wb;
        float acc = wb * o_base[rh_idx * 256 + d];
        for (int sp = 0; sp < num_splits; ++sp) {
            const float lse = lse_p_row[sp];
            if (lse > m3tis_ark::VALID_LSE) {
                const float w = expf(lse - m_all);
                z += w;
                acc = fmaf(w, o_p_row[(size_t)sp * 256 + d], acc);
            }
        }
        if (lse_ext > m3tis_ark::VALID_LSE) {
            const float we = expf(lse_ext - m_all);
            z += we;
            acc = fmaf(we, o_ext, acc);
        }
        const float z_safe = fmaxf(z, 1e-30f);
        o_E = acc / z_safe;
        lse_E = m_all + logf(z_safe);
    }

    // 3. Partition-ratio GDN merge + optional BF16 sigmoid output gate
    float o_merged = o_E;
    const float d_val = d_eff_chunk[(size_t)r * nh_kv + hkv];
    if (force_mode == 0 && d_val > 1e-6f && lse_E > m3tis_ark::VALID_LSE) {
        const float s_gdn = __bfloat162float(__float2bfloat16_rn(
            gates_raw[(size_t)r * gates_stride + 3 * nh_kv + hq] + mass_proj_bias[hq]
        ));
        const float ms = m3tis_ark::softplus_f32(raw_mass_scale[hq]);
        const float log_d = log1pf(fmaxf(d_val, 0.0f));
        const float w_E = m3tis_ark::sigmoid_f32(ms * (lse_E - log_d - s_gdn));
        o_merged = w_E * o_E + (1.0f - w_E) * o_gdn[rh_idx * 256 + d];
    }
    if (qg_raw != nullptr) {
        const float o_bf = __bfloat162float(__float2bfloat16_rn(o_merged));
        const float g_val = __bfloat162float(qg_raw[(size_t)r * qg_stride + (size_t)hq * 512 + 256 + d]);
        const float sig_bf = __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g_val)));
        o_merged = o_bf * sig_bf;
    }
    out_bf16[rh_idx * 256 + d] = __float2bfloat16_rn(o_merged);
}

// ============================================================================
// 31. Ampere sm_86 BF16 Tensor Core Paged Global Attention + LSE/GDN Merge + Gate (D=256).
// 4 warps (128 threads) cooperatively load 16 paged BF16 keys/values per step and execute
// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` with per-query causal `global_frontier`.
// Launch: grid((C + 15) / 16, nh_q, 1), block(128, 1, 1)
// ============================================================================
__global__ void __launch_bounds__(128) m3tis_ark_gdn_prefill_global_merge_tc_d256(
    const __nv_bfloat16* __restrict__ q_exp,         // [C, nh_q, 256]
    const __nv_bfloat16* __restrict__ global_k_pool, // [cap_blocks, kv_block_size, 256]
    const __nv_bfloat16* __restrict__ global_v_pool, // [cap_blocks, kv_block_size, 256]
    const int32_t* __restrict__ block_table,         // [nh_kv, max_blocks_per_head]
    const int32_t* __restrict__ global_frontier,     // [C, nh_kv]
    const float* __restrict__ o_base,                // [C, nh_q, 256]
    const float* __restrict__ lse_base,              // [C, nh_q]
    const float* __restrict__ o_gdn,                 // [C, nh_q, 256]
    const float* __restrict__ d_eff_chunk,           // [C, nh_kv]
    const float* __restrict__ gates_raw,             // [C, gates_stride]
    const float* __restrict__ mass_proj_bias,        // [nh_q]
    const float* __restrict__ raw_mass_scale,        // [nh_q]
    const __nv_bfloat16* __restrict__ qg_raw,        // nullable [C, qg_stride]
    __nv_bfloat16* __restrict__ out_bf16,            // [C, nh_q, 256]
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t gates_stride,
    int32_t qg_stride,
    int32_t kv_block_size,
    int32_t max_blocks_per_head,
    int32_t force_mode,
    float attn_scale
) {
    const int r_base = blockIdx.x * 16;
    const int hq = blockIdx.y;
    if (r_base >= C || hq >= nh_q) return;

    const int q_rows = min(16, C - r_base);
    const int hkv = hq / (nh_q / nh_kv);
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3
    const int c0 = warp * 64;
    const int h_sub = lane >> 4; // 0..1
    const int kk_lane = lane & 15; // 0..15
    const int qr0 = warp * 4 + h_sub * 2;
    const uint32_t half_mask = (h_sub == 0) ? 0x0000ffffu : 0xffff0000u;

    __shared__ __align__(16) __nv_bfloat16 sh_k[16][256];
    __shared__ __align__(16) __nv_bfloat16 sh_v[16][264];
    __shared__ float sh_s_part[4][16][16];
    __shared__ __nv_bfloat16 sh_p[16][16];
    __shared__ float sh_alpha[16];
    __shared__ int32_t sh_front[16];
    __shared__ float sh_m[16];
    __shared__ float sh_l[16];

    if (tid < 16) {
        sh_front[tid] = (tid < q_rows && force_mode != 1)
            ? global_frontier[(size_t)(r_base + tid) * nh_kv + hkv]
            : 0;
        sh_m[tid] = m3tis_ark::NEG_INF;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    const int max_front = (force_mode == 1) ? 0 : sh_front[q_rows - 1];

    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) o_acc[nt][c] = 0.0f;
    }

    if (max_front > 0) {
        // Cooperatively load Q[16, 256] into sh_k and pack into MMA fragments.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rl = warp * 4 + i;
            if (rl < q_rows) {
                const __nv_bfloat16* qr = q_exp + ((size_t)(r_base + rl) * nh_q + hq) * 256 + lane * 8;
                *reinterpret_cast<uint4*>(&sh_k[rl][lane * 8]) = *reinterpret_cast<const uint4*>(qr);
            } else {
                *reinterpret_cast<uint4*>(&sh_k[rl][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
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

        float m_max[2] = {m3tis_ark::NEG_INF, m3tis_ark::NEG_INF};
        float l_sum[2] = {0.0f, 0.0f};
        const int32_t* bt = block_table + (size_t)hkv * max_blocks_per_head;

        for (int t0 = 0; t0 < max_front; t0 += 16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kk = warp * 4 + i;
                const int t_load = t0 + kk;
                if (t_load < max_front) {
                    const int l_blk = t_load / kv_block_size;
                    const int off = t_load - l_blk * kv_block_size;
                    const int phys = bt[l_blk];
                    const size_t kv_off = ((size_t)phys * kv_block_size + off) * 256 + lane * 8;
                    *reinterpret_cast<uint4*>(&sh_k[kk][lane * 8]) =
                        *reinterpret_cast<const uint4*>(global_k_pool + kv_off);
                    *reinterpret_cast<uint4*>(&sh_v[kk][lane * 8]) =
                        *reinterpret_cast<const uint4*>(global_v_pool + kv_off);
                } else {
                    *reinterpret_cast<uint4*>(&sh_k[kk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sh_v[kk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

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

#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int qr = qr0 + ri;
                const bool valid = (qr < q_rows) && (t0 + kk_lane < sh_front[qr]);
                float sc = sh_s_part[0][qr][kk_lane] + sh_s_part[1][qr][kk_lane]
                         + sh_s_part[2][qr][kk_lane] + sh_s_part[3][qr][kk_lane];
                sc = valid ? (sc * attn_scale) : m3tis_ark::NEG_INF;

                float m_blk = sc;
                m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 8));
                m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 4));
                m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 2));
                m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 1));

                const bool has_any = (m_blk > m3tis_ark::VALID_LSE);
                const float m_new = has_any ? fmaxf(m_max[ri], m_blk) : m_max[ri];
                const float alpha = has_any
                    ? ((m_max[ri] > m3tis_ark::VALID_LSE) ? expf(m_max[ri] - m_new) : 0.0f)
                    : 1.0f;
                const float p = (has_any && valid) ? expf(sc - m_new) : 0.0f;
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
                if (kk_lane == 0) {
                    sh_alpha[qr] = alpha;
                }
            }
            __syncthreads();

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
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int qr = qr0 + ri;
                if (qr < q_rows) {
                    sh_m[qr] = m_max[ri];
                    sh_l[qr] = l_sum[ri];
                }
            }
        }
        __syncthreads();
    }

    const float ms = m3tis_ark::softplus_f32(raw_mass_scale[hq]);
    const float m_bias = mass_proj_bias[hq];

    auto finish_row = [&](int qr, int row_slot) {
        if (qr >= q_rows) return;
        const int r = r_base + qr;
        const size_t row_off = ((size_t)r * nh_q + hq) * 256;
        const float lse_b = lse_base[(size_t)r * nh_q + hq];
        const float mg = sh_m[qr];
        const float lg = sh_l[qr];
        const bool has_g = (mg > m3tis_ark::VALID_LSE && lg > 0.0f);
        float wb = 1.0f;
        float wg_inv_l = 0.0f;
        float lse_E = lse_b;
        if (has_g) {
            const float inv_l = 1.0f / fmaxf(lg, 1e-30f);
            const float lse_g = mg + logf(fmaxf(lg, 1e-30f));
            const float m = fmaxf(lse_b, lse_g);
            const float eb = (lse_b > m3tis_ark::VALID_LSE) ? expf(lse_b - m) : 0.0f;
            const float eg = expf(lse_g - m);
            const float inv_z = 1.0f / fmaxf(eb + eg, 1e-30f);
            wb = eb * inv_z;
            wg_inv_l = eg * inv_l * inv_z;
            lse_E = m + logf(fmaxf(eb + eg, 1e-30f));
        }
        const float d_val = d_eff_chunk[(size_t)r * nh_kv + hkv];
        const bool use_gdn = (force_mode == 0 && d_val > 1e-6f && lse_E > m3tis_ark::VALID_LSE);
        float w_E = 1.0f;
        float w_g = 0.0f;
        if (use_gdn) {
            const float s_gdn = __bfloat162float(__float2bfloat16_rn(
                gates_raw[(size_t)r * gates_stride + 3 * nh_kv + hq] + m_bias
            ));
            const float log_d = log1pf(fmaxf(d_val, 0.0f));
            w_E = m3tis_ark::sigmoid_f32(ms * (lse_E - log_d - s_gdn));
            w_g = 1.0f - w_E;
        }
        const __nv_bfloat16* gp = (qg_raw != nullptr)
            ? (qg_raw + (size_t)r * qg_stride + (size_t)hq * 512 + 256)
            : nullptr;

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int oc = c0 + nt * 8 + 2 * t;
            float v0 = has_g
                ? (wb * o_base[row_off + oc] + wg_inv_l * o_acc[nt][row_slot])
                : o_base[row_off + oc];
            float v1 = has_g
                ? (wb * o_base[row_off + oc + 1] + wg_inv_l * o_acc[nt][row_slot + 1])
                : o_base[row_off + oc + 1];
            if (use_gdn) {
                v0 = w_E * v0 + w_g * o_gdn[row_off + oc];
                v1 = w_E * v1 + w_g * o_gdn[row_off + oc + 1];
            }
            if (gp != nullptr) {
                const float g0 = __bfloat162float(gp[oc]);
                const float g1 = __bfloat162float(gp[oc + 1]);
                v0 = __bfloat162float(__float2bfloat16_rn(v0)) * __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g0)));
                v1 = __bfloat162float(__float2bfloat16_rn(v1)) * __bfloat162float(__float2bfloat16_rn(m3tis_ark::sigmoid_f32(g1)));
            }
            out_bf16[row_off + oc] = __float2bfloat16_rn(v0);
            out_bf16[row_off + oc + 1] = __float2bfloat16_rn(v1);
        }
    };

    finish_row(g, 0);
    finish_row(g + 8, 2);
}

// ============================================================================
// 32. Ampere sm_86 BF16 Tensor Core Paged Global Attention + LSE/GDN Merge (D=128).
// Exact D=128 counterpart of m3tis_ark_gdn_prefill_global_merge_tc_d256.
// Launch: grid((C + 15) / 16, nh_q, 1), block(128, 1, 1)
// ============================================================================
__global__ void __launch_bounds__(128) m3tis_ark_gdn_prefill_global_merge_tc_d128(
    const __nv_bfloat16* __restrict__ q_exp,         // [C, nh_q, 128]
    const __nv_bfloat16* __restrict__ global_k_pool, // [cap_blocks, kv_block_size, 128]
    const __nv_bfloat16* __restrict__ global_v_pool, // [cap_blocks, kv_block_size, 128]
    const int32_t* __restrict__ block_table,         // [nh_kv, max_blocks_per_head]
    const int32_t* __restrict__ global_frontier,     // [C, nh_kv]
    const float* __restrict__ o_base,                // [C, nh_q, 128]
    const float* __restrict__ lse_base,              // [C, nh_q]
    const float* __restrict__ o_gdn,                 // [C, nh_q, 128]
    const float* __restrict__ d_eff_chunk,           // [C, nh_kv]
    const float* __restrict__ gates_raw,             // [C, gates_stride]
    const float* __restrict__ mass_proj_bias,        // [nh_q]
    const float* __restrict__ raw_mass_scale,        // [nh_q]
    __nv_bfloat16* __restrict__ out_bf16,            // [C, nh_q, 128]
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t gates_stride,
    int32_t kv_block_size,
    int32_t max_blocks_per_head,
    int32_t force_mode,
    float attn_scale
) {
    const int r_base = blockIdx.x * 16;
    const int hq = blockIdx.y;
    if (r_base >= C || hq >= nh_q) return;

    const int q_rows = min(16, C - r_base);
    const int hkv = hq / (nh_q / nh_kv);
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3
    const int c0 = warp * 32;    // 32 dims per warp -> 4 warps = 128 dims
    const int h_sub = lane >> 4; // 0..1
    const int kk_lane = lane & 15; // 0..15
    const int qr0 = warp * 4 + h_sub * 2;
    const uint32_t half_mask = (h_sub == 0) ? 0x0000ffffu : 0xffff0000u;

    __shared__ __align__(16) __nv_bfloat16 sh_k[16][128];
    __shared__ __align__(16) __nv_bfloat16 sh_v[16][136];
    __shared__ float sh_s_part[4][16][16];
    __shared__ __nv_bfloat16 sh_p[16][16];
    __shared__ float sh_alpha[16];
    __shared__ int32_t sh_front[16];
    __shared__ float sh_m[16];
    __shared__ float sh_l[16];

    if (tid < 16) {
        sh_front[tid] = (tid < q_rows && force_mode != 1)
            ? global_frontier[(size_t)(r_base + tid) * nh_kv + hkv]
            : 0;
        sh_m[tid] = m3tis_ark::NEG_INF;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    const int max_front = (force_mode == 1) ? 0 : sh_front[q_rows - 1];

    float o_acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) o_acc[nt][c] = 0.0f;
    }

    if (max_front > 0) {
        // Cooperatively load Q[16, 128] (256 uint4s -> 2 per thread) into sh_k.
        const int col_u4 = tid & 15; // 0..15 -> 8 BF16 each = 128
        const int row_base = tid >> 4; // 0..7
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int rl = row_base + i * 8;
            if (rl < q_rows) {
                const __nv_bfloat16* qr = q_exp + ((size_t)(r_base + rl) * nh_q + hq) * 128 + col_u4 * 8;
                *reinterpret_cast<uint4*>(&sh_k[rl][col_u4 * 8]) = *reinterpret_cast<const uint4*>(qr);
            } else {
                *reinterpret_cast<uint4*>(&sh_k[rl][col_u4 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        uint32_t q_frag[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = c0 + ks * 16 + 2 * t;
            q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&sh_k[g][k0]);
            q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&sh_k[g + 8][k0]);
            q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&sh_k[g][k0 + 8]);
            q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&sh_k[g + 8][k0 + 8]);
        }
        __syncthreads();

        float m_max[2] = {m3tis_ark::NEG_INF, m3tis_ark::NEG_INF};
        float l_sum[2] = {0.0f, 0.0f};
        const int32_t* bt = block_table + (size_t)hkv * max_blocks_per_head;

        for (int t0 = 0; t0 < max_front; t0 += 16) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int kk = row_base + i * 8;
                const int t_load = t0 + kk;
                if (t_load < max_front) {
                    const int l_blk = t_load / kv_block_size;
                    const int off = t_load - l_blk * kv_block_size;
                    const int phys = bt[l_blk];
                    const size_t kv_off = ((size_t)phys * kv_block_size + off) * 128 + col_u4 * 8;
                    *reinterpret_cast<uint4*>(&sh_k[kk][col_u4 * 8]) =
                        *reinterpret_cast<const uint4*>(global_k_pool + kv_off);
                    *reinterpret_cast<uint4*>(&sh_v[kk][col_u4 * 8]) =
                        *reinterpret_cast<const uint4*>(global_v_pool + kv_off);
                } else {
                    *reinterpret_cast<uint4*>(&sh_k[kk][col_u4 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sh_v[kk][col_u4 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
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

#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int qr = qr0 + ri;
                const bool valid = (qr < q_rows) && (t0 + kk_lane < sh_front[qr]);
                float sc = sh_s_part[0][qr][kk_lane] + sh_s_part[1][qr][kk_lane]
                         + sh_s_part[2][qr][kk_lane] + sh_s_part[3][qr][kk_lane];
                sc = valid ? (sc * attn_scale) : m3tis_ark::NEG_INF;

                float m_blk = sc;
                m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 8));
                m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 4));
                m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 2));
                m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 1));

                const bool has_any = (m_blk > m3tis_ark::VALID_LSE);
                const float m_new = has_any ? fmaxf(m_max[ri], m_blk) : m_max[ri];
                const float alpha = has_any
                    ? ((m_max[ri] > m3tis_ark::VALID_LSE) ? expf(m_max[ri] - m_new) : 0.0f)
                    : 1.0f;
                const float p = (has_any && valid) ? expf(sc - m_new) : 0.0f;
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
                if (kk_lane == 0) {
                    sh_alpha[qr] = alpha;
                }
            }
            __syncthreads();

            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sh_p[g][2 * t]);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sh_p[g + 8][2 * t]);
            const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&sh_p[g][8 + 2 * t]);
            const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&sh_p[g + 8][8 + 2 * t]);
            const float al0 = sh_alpha[g];
            const float al1 = sh_alpha[g + 8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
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
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int qr = qr0 + ri;
                if (qr < q_rows) {
                    sh_m[qr] = m_max[ri];
                    sh_l[qr] = l_sum[ri];
                }
            }
        }
        __syncthreads();
    }

    const float ms = m3tis_ark::softplus_f32(raw_mass_scale[hq]);
    const float m_bias = mass_proj_bias[hq];

    auto finish_row = [&](int qr, int row_slot) {
        if (qr >= q_rows) return;
        const int r = r_base + qr;
        const size_t row_off = ((size_t)r * nh_q + hq) * 128;
        const float lse_b = lse_base[(size_t)r * nh_q + hq];
        const float mg = sh_m[qr];
        const float lg = sh_l[qr];
        const bool has_g = (mg > m3tis_ark::VALID_LSE && lg > 0.0f);
        float wb = 1.0f;
        float wg_inv_l = 0.0f;
        float lse_E = lse_b;
        if (has_g) {
            const float inv_l = 1.0f / fmaxf(lg, 1e-30f);
            const float lse_g = mg + logf(fmaxf(lg, 1e-30f));
            const float m = fmaxf(lse_b, lse_g);
            const float eb = (lse_b > m3tis_ark::VALID_LSE) ? expf(lse_b - m) : 0.0f;
            const float eg = expf(lse_g - m);
            const float inv_z = 1.0f / fmaxf(eb + eg, 1e-30f);
            wb = eb * inv_z;
            wg_inv_l = eg * inv_l * inv_z;
            lse_E = m + logf(fmaxf(eb + eg, 1e-30f));
        }
        const float d_val = d_eff_chunk[(size_t)r * nh_kv + hkv];
        const bool use_gdn = (force_mode == 0 && d_val > 1e-6f && lse_E > m3tis_ark::VALID_LSE);
        float w_E = 1.0f;
        float w_g = 0.0f;
        if (use_gdn) {
            const float s_gdn = __bfloat162float(__float2bfloat16_rn(
                gates_raw[(size_t)r * gates_stride + 3 * nh_kv + hq] + m_bias
            ));
            const float log_d = log1pf(fmaxf(d_val, 0.0f));
            w_E = m3tis_ark::sigmoid_f32(ms * (lse_E - log_d - s_gdn));
            w_g = 1.0f - w_E;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int oc = c0 + nt * 8 + 2 * t;
            float v0 = has_g
                ? (wb * o_base[row_off + oc] + wg_inv_l * o_acc[nt][row_slot])
                : o_base[row_off + oc];
            float v1 = has_g
                ? (wb * o_base[row_off + oc + 1] + wg_inv_l * o_acc[nt][row_slot + 1])
                : o_base[row_off + oc + 1];
            if (use_gdn) {
                v0 = w_E * v0 + w_g * o_gdn[row_off + oc];
                v1 = w_E * v1 + w_g * o_gdn[row_off + oc + 1];
            }
            out_bf16[row_off + oc] = __float2bfloat16_rn(v0);
            out_bf16[row_off + oc + 1] = __float2bfloat16_rn(v1);
        }
    };

    finish_row(g, 0);
    finish_row(g + 8, 2);
}

} // extern "C"

namespace m3tis_ark {

__device__ __forceinline__ uint32_t pack_bf16_u32(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    const uint16_t a = *reinterpret_cast<const uint16_t*>(&lo);
    const uint16_t b = *reinterpret_cast<const uint16_t*>(&hi);
    return (uint32_t)a | ((uint32_t)b << 16);
}

// ============================================================================
// 33. Chunkwise Tensor-Core WY GDN Prefill Stage 1: Prep (BT=64, D=128 or D=256).
// Computes K_hat, K_dec, G_cum, T=(I+A)^{-1}, W=T(beta*exp(G)*K), U0=T(beta*V).
// Layout of WY chunk tensors: [N_chunks, nh_kv, 64, D] BF16, wy_g_cum: [N_chunks, nh_kv, 64] F32.
// Launch: grid(N_chunks, nh_kv, 1), block(128, 1, 1)
// ============================================================================
template <int D>
__device__ void ark_gdn_wy_prep_impl(
    const __nv_bfloat16* __restrict__ k_r,        // [C, nh_kv, D]
    const __nv_bfloat16* __restrict__ v_r,        // [C, nh_kv, D]
    const float* __restrict__ chunk_g,            // [C, nh_kv]
    const __nv_bfloat16* __restrict__ chunk_beta, // [C, nh_kv]
    const uint8_t* __restrict__ ev_keep_chunk,    // [C, nh_kv]
    const __nv_bfloat16* __restrict__ ring_k_r,   // [nh_kv, W, D]
    const __nv_bfloat16* __restrict__ ring_v_r,   // [nh_kv, W, D]
    const float* __restrict__ ring_g,             // [nh_kv, W]
    const __nv_bfloat16* __restrict__ ring_beta,  // [nh_kv, W]
    __nv_bfloat16* __restrict__ wy_k_hat,         // [N_chunks, nh_kv, 64, D]
    __nv_bfloat16* __restrict__ wy_k_dec,         // [N_chunks, nh_kv, 64, D]
    __nv_bfloat16* __restrict__ wy_w,             // [N_chunks, nh_kv, 64, D]
    __nv_bfloat16* __restrict__ wy_u0,            // [N_chunks, nh_kv, 64, D]
    float* __restrict__ wy_g_cum,                 // [N_chunks, nh_kv, 64]
    int32_t C,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t allow_neg_eigval
) {
    const int chunk_id = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3
    if (hkv >= nh_kv) return;

    const size_t chunk_vec_base = ((size_t)chunk_id * nh_kv + hkv) * (64 * D);
    const size_t chunk_g_base = ((size_t)chunk_id * nh_kv + hkv) * 64;
    const float beta_scale = (allow_neg_eigval != 0) ? 2.0f : 1.0f;

    __shared__ __align__(16) float sh_a[64][64];
    __shared__ __align__(16) float sh_t[64][64];
    __shared__ __align__(16) __nv_bfloat16 sh_kv[64][72];
    __shared__ float sh_g[64];
    __shared__ float sh_g_cum[64];
    __shared__ float sh_beta[64];

    // 1. Load g & beta_eff for all 64 rows; compute cumulative log-decay G_cum[0..63]
    if (tid < 64) {
        const int r = chunk_id * 64 + tid;
        const int32_t pos = pos0 + r;
        float gv = 0.0f;
        float bv = 0.0f;
        if (r < C && pos >= S + W) {
            const int32_t j_evict = pos - W;
            float b_raw;
            if (j_evict < pos0) {
                const int ev_slot = (j_evict - S) % W;
                gv = ring_g[(size_t)hkv * W + ev_slot];
                b_raw = __bfloat162float(ring_beta[(size_t)hkv * W + ev_slot]);
            } else {
                const int rr = j_evict - pos0;
                gv = chunk_g[(size_t)rr * nh_kv + hkv];
                b_raw = __bfloat162float(chunk_beta[(size_t)rr * nh_kv + hkv]);
            }
            const uint8_t keep_j = ev_keep_chunk[(size_t)r * nh_kv + hkv];
            bv = (keep_j != 0) ? 0.0f : (b_raw * beta_scale);
        }
        sh_g[tid] = gv;
        sh_beta[tid] = bv;
    }
    __syncthreads();

    if (tid == 0) {
        float cs = 0.0f;
        for (int i = 0; i < 64; ++i) {
            cs += sh_g[i];
            sh_g_cum[i] = cs;
            wy_g_cum[chunk_g_base + i] = cs;
        }
    }
    __syncthreads();

    const float g_last = sh_g_cum[63];

    // 2. L2-normalize K_r -> wy_k_hat and wy_k_dec = exp(G_last - G_i) * K_hat
    constexpr int VEC = D / 32;
    for (int ri = 0; ri < 16; ++ri) {
        const int row = warp * 16 + ri;
        const int r = chunk_id * 64 + row;
        const int32_t pos = pos0 + r;
        float kv[VEC];
        float sq = 0.0f;
        if (r < C && pos >= S + W && sh_beta[row] > 0.0f) {
            const int32_t j_evict = pos - W;
            const __nv_bfloat16* src = (j_evict < pos0)
                ? (ring_k_r + ((size_t)hkv * W + ((j_evict - S) % W)) * D)
                : (k_r + ((size_t)(j_evict - pos0) * nh_kv + hkv) * D);
#pragma unroll
            for (int v = 0; v < VEC; ++v) {
                const float x = __bfloat162float(src[lane + v * 32]);
                kv[v] = x;
                sq = fmaf(x, x, sq);
            }
            const float k_inv = rsqrtf(warp_sum(sq) + 1e-6f);
            const float dec_last = expf(fmaxf(g_last - sh_g_cum[row], -80.0f));
            float sq_bf = 0.0f;
#pragma unroll
            for (int v = 0; v < VEC; ++v) {
                const float kh = kv[v] * k_inv;
                const __nv_bfloat16 kh_bf = __float2bfloat16_rn(kh);
                if (allow_neg_eigval != 0) {
                    const float khf = __bfloat162float(kh_bf);
                    sq_bf = fmaf(khf, khf, sq_bf);
                }
                const size_t dst = chunk_vec_base + (size_t)row * D + (lane + v * 32);
                wy_k_hat[dst] = kh_bf;
                wy_k_dec[dst] = __float2bfloat16_rn(kh * dec_last);
            }
            if (allow_neg_eigval != 0) {
                const float norm_bf = warp_sum(sq_bf);
                if (lane == 0 && norm_bf > 0.5f) {
                    sh_beta[row] /= norm_bf;
                }
            }
        } else {
#pragma unroll
            for (int v = 0; v < VEC; ++v) {
                const size_t dst = chunk_vec_base + (size_t)row * D + (lane + v * 32);
                wy_k_hat[dst] = __float2bfloat16_rn(0.0f);
                wy_k_dec[dst] = __float2bfloat16_rn(0.0f);
            }
        }
    }
    __syncthreads();

    // 3. Tensor-Core A = tril(K_hat @ K_hat^T, -1) * beta_i * exp(G_i - G_m)
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;
    }

    const int col_u4 = tid & 7;   // 0..7 -> 64 BF16
    const int row_u4 = tid >> 3;  // 0..15
    for (int d0 = 0; d0 < D; d0 += 64) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rl = row_u4 + i * 16;
            const __nv_bfloat16* src = wy_k_hat + chunk_vec_base + (size_t)rl * D + d0 + col_u4 * 8;
            *reinterpret_cast<uint4*>(&sh_kv[rl][col_u4 * 8]) = *reinterpret_cast<const uint4*>(src);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + 2 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_kv[warp * 16 + g][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_kv[warp * 16 + g + 8][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_kv[warp * 16 + g][k0 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_kv[warp * 16 + g + 8][k0 + 8]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv[nt * 8 + g][k0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv[nt * 8 + g][k0 + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    {
        const int r0 = warp * 16 + g;
        const int r1 = r0 + 8;
        const float b_r0 = sh_beta[r0];
        const float b_r1 = sh_beta[r1];
        const float g_r0 = sh_g_cum[r0];
        const float g_r1 = sh_g_cum[r1];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            sh_a[r0][c0] = (r0 > c0) ? (acc[nt][0] * b_r0 * expf(fmaxf(g_r0 - sh_g_cum[c0], -80.0f))) : 0.0f;
            sh_a[r0][c1] = (r0 > c1) ? (acc[nt][1] * b_r0 * expf(fmaxf(g_r0 - sh_g_cum[c1], -80.0f))) : 0.0f;
            sh_a[r1][c0] = (r1 > c0) ? (acc[nt][2] * b_r1 * expf(fmaxf(g_r1 - sh_g_cum[c0], -80.0f))) : 0.0f;
            sh_a[r1][c1] = (r1 > c1) ? (acc[nt][3] * b_r1 * expf(fmaxf(g_r1 - sh_g_cum[c1], -80.0f))) : 0.0f;
        }
    }
    for (int idx = tid; idx < 4096; idx += 128) {
        sh_t[idx >> 6][idx & 63] = 0.0f;
    }
    __syncthreads();

    // 4. Exact column-parallel forward substitution: T = (I + A)^{-1}
    if (tid < 64) {
        const int j = tid;
        sh_t[j][j] = 1.0f;
        for (int i = j + 1; i < 64; ++i) {
            float sum = 0.0f;
            for (int m = j; m < i; ++m) {
                sum = fmaf(sh_a[i][m], sh_t[m][j], sum);
            }
            sh_t[i][j] = -sum;
        }
    }
    __syncthreads();

    // 5. Exact FP32 triangular matmul: W = T @ (beta * exp(G) * K_hat) and U0 = T @ (beta * V).
    // Keeping T and RHS in FP32 preserves alternating cancellation when allow_neg_eigval=1 (beta near 2).
    // Reuse sh_a[64][64] (16 KB FP32) as the RHS tile buffer (zero extra shared memory).
    const int col64 = tid & 63; // 0..63
    const int half = tid >> 6;  // 0..1
    for (int d0 = 0; d0 < D; d0 += 64) {
        // 5a. W tile [64, 64]
        for (int idx = tid; idx < 4096; idx += 128) {
            const int rl = idx >> 6;
            const int cl = idx & 63;
            const float sc = sh_beta[rl] * expf(fmaxf(sh_g_cum[rl], -80.0f));
            const float kv = __bfloat162float(wy_k_hat[chunk_vec_base + (size_t)rl * D + d0 + cl]);
            sh_a[rl][cl] = kv * sc;
        }
        __syncthreads();

        for (int row = half; row < 64; row += 2) {
            float sum = 0.0f;
            for (int m = 0; m <= row; ++m) {
                sum = fmaf(sh_t[row][m], sh_a[m][col64], sum);
            }
            wy_w[chunk_vec_base + (size_t)row * D + d0 + col64] = __float2bfloat16_rn(sum);
        }
        __syncthreads();

        // 5b. U0 tile [64, 64]
        for (int idx = tid; idx < 4096; idx += 128) {
            const int rl = idx >> 6;
            const int cl = idx & 63;
            const int r = chunk_id * 64 + rl;
            const int32_t pos = pos0 + r;
            float vv = 0.0f;
            if (r < C && pos >= S + W && sh_beta[rl] > 0.0f) {
                const int32_t j_evict = pos - W;
                const __nv_bfloat16* src = (j_evict < pos0)
                    ? (ring_v_r + ((size_t)hkv * W + ((j_evict - S) % W)) * D)
                    : (v_r + ((size_t)(j_evict - pos0) * nh_kv + hkv) * D);
                vv = __bfloat162float(src[d0 + cl]) * sh_beta[rl];
            }
            sh_a[rl][cl] = vv;
        }
        __syncthreads();

        for (int row = half; row < 64; row += 2) {
            float sum = 0.0f;
            for (int m = 0; m <= row; ++m) {
                sum = fmaf(sh_t[row][m], sh_a[m][col64], sum);
            }
            wy_u0[chunk_vec_base + (size_t)row * D + d0 + col64] = __float2bfloat16_rn(sum);
        }
        __syncthreads();
    }
}

// ============================================================================
// 34. Chunkwise Tensor-Core WY GDN Prefill Stage 2: State Recurrence (BT=64).
// Keeps S[D, 32] in FP32 MMA registers across all N_chunks; saves H_c & U_c for Stage 3.
// Launch: grid(nh_kv, D / 32, 1), block(128, 1, 1)
// ============================================================================
template <int D>
__device__ void ark_gdn_wy_state_impl(
    const __nv_bfloat16* __restrict__ wy_k_dec,   // [N_chunks, nh_kv, 64, D]
    const __nv_bfloat16* __restrict__ wy_w,       // [N_chunks, nh_kv, 64, D]
    const __nv_bfloat16* __restrict__ wy_u0,      // [N_chunks, nh_kv, 64, D]
    const float* __restrict__ wy_g_cum,           // [N_chunks, nh_kv, 64]
    const float* __restrict__ gdn_state_in,       // [nh_kv, D, D]
    float* __restrict__ gdn_state_out,            // nullable [nh_kv, D, D]
    __nv_bfloat16* __restrict__ wy_h_chunks,      // nullable [N_chunks, nh_kv, D, D]
    __nv_bfloat16* __restrict__ wy_u,             // nullable [N_chunks, nh_kv, 64, D]
    int32_t n_chunks,
    int32_t nh_kv
) {
    const int hkv = blockIdx.x;
    const int v0 = blockIdx.y * 32;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3
    if (hkv >= nh_kv) return;

    constexpr int M_TILES = D / 64; // 4 for D=256, 2 for D=128
    constexpr int K_STRIDE = D + 8; // 264 or 136 (16-byte aligned, bank-conflict-free)
    constexpr int SH_W_ELEMS = (16 * K_STRIDE > 4096) ? (16 * K_STRIDE) : 4096;

    __shared__ __align__(16) __nv_bfloat16 sh_s[D][36];
    __shared__ __align__(16) __nv_bfloat16 sh_u[64][36];
    __shared__ __align__(16) __nv_bfloat16 sh_w_raw[SH_W_ELEMS];

    const size_t s_base = (size_t)hkv * D * D;
    float s_acc[M_TILES][4][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int kr0 = warp * (D / 4) + mt * 16 + g;
        const int kr1 = kr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int vc0 = v0 + nt * 8 + 2 * t;
            s_acc[mt][nt][0] = gdn_state_in[s_base + (size_t)kr0 * D + vc0];
            s_acc[mt][nt][1] = gdn_state_in[s_base + (size_t)kr0 * D + vc0 + 1];
            s_acc[mt][nt][2] = gdn_state_in[s_base + (size_t)kr1 * D + vc0];
            s_acc[mt][nt][3] = gdn_state_in[s_base + (size_t)kr1 * D + vc0 + 1];
        }
    }

    const int col_u4_64 = tid & 7;   // 0..7 -> 64 BF16
    const int row_u4_64 = tid >> 3;  // 0..15
    constexpr int D_U4 = D / 8;      // 32 for D=256, 16 for D=128
    const int col_u4_d = tid & (D_U4 - 1);
    const int row_u4_d = tid / D_U4;
    constexpr int ROW_STRIDE_D = 128 / D_U4; // 4 for D=256, 8 for D=128

    for (int c = 0; c < n_chunks; ++c) {
        const size_t chunk_vec_base = ((size_t)c * nh_kv + hkv) * (64 * D);
        const size_t h_base = ((size_t)c * nh_kv + hkv) * (D * D);

        // 1. Spill S_c registers -> sh_s[D][36] (BF16) and wy_h_chunks (if requested)
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int kr0 = warp * (D / 4) + mt * 16 + g;
            const int kr1 = kr0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int lc = nt * 8 + 2 * t;
                const __nv_bfloat16 s0 = __float2bfloat16_rn(s_acc[mt][nt][0]);
                const __nv_bfloat16 s1 = __float2bfloat16_rn(s_acc[mt][nt][1]);
                const __nv_bfloat16 s2 = __float2bfloat16_rn(s_acc[mt][nt][2]);
                const __nv_bfloat16 s3 = __float2bfloat16_rn(s_acc[mt][nt][3]);
                sh_s[kr0][lc]     = s0;
                sh_s[kr0][lc + 1] = s1;
                sh_s[kr1][lc]     = s2;
                sh_s[kr1][lc + 1] = s3;
                if (wy_h_chunks != nullptr) {
                    const int vc0 = v0 + lc;
                    wy_h_chunks[h_base + (size_t)kr0 * D + vc0]     = s0;
                    wy_h_chunks[h_base + (size_t)kr0 * D + vc0 + 1] = s1;
                    wy_h_chunks[h_base + (size_t)kr1 * D + vc0]     = s2;
                    wy_h_chunks[h_base + (size_t)kr1 * D + vc0 + 1] = s3;
                }
            }
        }
        __syncthreads();

        // 2. U_c = U0_c - W_c @ S_c ([64, 32] = [64, 32] - [64, D] @ [D, 32])
        float ws_acc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) ws_acc[nt][q] = 0.0f;
        }
        for (int k0 = 0; k0 < D; k0 += 64) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rl = row_u4_64 + i * 16;
                const __nv_bfloat16* src = wy_w + chunk_vec_base + (size_t)rl * D + k0 + col_u4_64 * 8;
                *reinterpret_cast<uint4*>(&sh_w_raw[rl * 64 + col_u4_64 * 8]) = *reinterpret_cast<const uint4*>(src);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ka = ks * 16 + 2 * t;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_w_raw[(warp * 16 + g) * 64 + ka]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_w_raw[(warp * 16 + g + 8) * 64 + ka]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_w_raw[(warp * 16 + g) * 64 + ka + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_w_raw[(warp * 16 + g + 8) * 64 + ka + 8]);
                const int kb = k0 + ks * 16;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int vc = nt * 8 + g;
                    const uint32_t b0 = pack_bf16_u32(sh_s[kb + 2 * t][vc], sh_s[kb + 2 * t + 1][vc]);
                    const uint32_t b1 = pack_bf16_u32(sh_s[kb + 8 + 2 * t][vc], sh_s[kb + 8 + 2 * t + 1][vc]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(ws_acc[nt][0]), "+f"(ws_acc[nt][1]), "+f"(ws_acc[nt][2]), "+f"(ws_acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncthreads();
        }

        {
            const int r0 = warp * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int lc = nt * 8 + 2 * t;
                const int vc0 = v0 + lc;
                const __nv_bfloat16 u0 = __float2bfloat16_rn(__bfloat162float(wy_u0[chunk_vec_base + (size_t)r0 * D + vc0]) - ws_acc[nt][0]);
                const __nv_bfloat16 u1 = __float2bfloat16_rn(__bfloat162float(wy_u0[chunk_vec_base + (size_t)r0 * D + vc0 + 1]) - ws_acc[nt][1]);
                const __nv_bfloat16 u2 = __float2bfloat16_rn(__bfloat162float(wy_u0[chunk_vec_base + (size_t)r1 * D + vc0]) - ws_acc[nt][2]);
                const __nv_bfloat16 u3 = __float2bfloat16_rn(__bfloat162float(wy_u0[chunk_vec_base + (size_t)r1 * D + vc0 + 1]) - ws_acc[nt][3]);
                sh_u[r0][lc]     = u0;
                sh_u[r0][lc + 1] = u1;
                sh_u[r1][lc]     = u2;
                sh_u[r1][lc + 1] = u3;
                if (wy_u != nullptr) {
                    wy_u[chunk_vec_base + (size_t)r0 * D + vc0]     = u0;
                    wy_u[chunk_vec_base + (size_t)r0 * D + vc0 + 1] = u1;
                    wy_u[chunk_vec_base + (size_t)r1 * D + vc0]     = u2;
                    wy_u[chunk_vec_base + (size_t)r1 * D + vc0 + 1] = u3;
                }
            }
        }
        __syncthreads();

        // 3. S_{c+1} = exp(G_last) * S_c + K_dec^T @ U_c ([D, 32] += [D, 64] @ [64, 32])
        const float decay_c = expf(fmaxf(wy_g_cum[((size_t)c * nh_kv + hkv) * 64 + 63], -80.0f));
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[mt][nt][0] *= decay_c;
                s_acc[mt][nt][1] *= decay_c;
                s_acc[mt][nt][2] *= decay_c;
                s_acc[mt][nt][3] *= decay_c;
            }
        }

        for (int t0 = 0; t0 < 64; t0 += 16) {
            for (int rl = row_u4_d; rl < 16; rl += ROW_STRIDE_D) {
                const __nv_bfloat16* src = wy_k_dec + chunk_vec_base + (size_t)(t0 + rl) * D + col_u4_d * 8;
                *reinterpret_cast<uint4*>(&sh_w_raw[rl * K_STRIDE + col_u4_d * 8]) = *reinterpret_cast<const uint4*>(src);
            }
            __syncthreads();

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int kr0 = warp * (D / 4) + mt * 16 + g;
                const int kr1 = kr0 + 8;
                const uint32_t a0 = pack_bf16_u32(sh_w_raw[(2 * t) * K_STRIDE + kr0], sh_w_raw[(2 * t + 1) * K_STRIDE + kr0]);
                const uint32_t a1 = pack_bf16_u32(sh_w_raw[(2 * t) * K_STRIDE + kr1], sh_w_raw[(2 * t + 1) * K_STRIDE + kr1]);
                const uint32_t a2 = pack_bf16_u32(sh_w_raw[(8 + 2 * t) * K_STRIDE + kr0], sh_w_raw[(8 + 2 * t + 1) * K_STRIDE + kr0]);
                const uint32_t a3 = pack_bf16_u32(sh_w_raw[(8 + 2 * t) * K_STRIDE + kr1], sh_w_raw[(8 + 2 * t + 1) * K_STRIDE + kr1]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int vc = nt * 8 + g;
                    const uint32_t b0 = pack_bf16_u32(sh_u[t0 + 2 * t][vc], sh_u[t0 + 2 * t + 1][vc]);
                    const uint32_t b1 = pack_bf16_u32(sh_u[t0 + 8 + 2 * t][vc], sh_u[t0 + 8 + 2 * t + 1][vc]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(s_acc[mt][nt][0]), "+f"(s_acc[mt][nt][1]), "+f"(s_acc[mt][nt][2]), "+f"(s_acc[mt][nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncthreads();
        }
    }

    if (gdn_state_out != nullptr) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int kr0 = warp * (D / 4) + mt * 16 + g;
            const int kr1 = kr0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int vc0 = v0 + nt * 8 + 2 * t;
                gdn_state_out[s_base + (size_t)kr0 * D + vc0]     = s_acc[mt][nt][0];
                gdn_state_out[s_base + (size_t)kr0 * D + vc0 + 1] = s_acc[mt][nt][1];
                gdn_state_out[s_base + (size_t)kr1 * D + vc0]     = s_acc[mt][nt][2];
                gdn_state_out[s_base + (size_t)kr1 * D + vc0 + 1] = s_acc[mt][nt][3];
            }
        }
    }
}

// ============================================================================
// 35. Chunkwise Tensor-Core WY GDN Prefill Stage 3: Parallel Readout (BT=64).
// Computes O = (exp(G) * Q_norm) @ H_c + tril(Q_norm @ K_hat^T * exp(G_i - G_m)) @ U_c.
// Launch: grid(N_chunks, nh_q, 1), block(128, 1, 1)
// ============================================================================
template <int D>
__device__ void ark_gdn_wy_readout_impl(
    const __nv_bfloat16* __restrict__ q_r,        // [C, nh_q, D]
    const __nv_bfloat16* __restrict__ wy_k_hat,   // [N_chunks, nh_kv, 64, D]
    const __nv_bfloat16* __restrict__ wy_h_chunks,// [N_chunks, nh_kv, D, D]
    const __nv_bfloat16* __restrict__ wy_u,       // [N_chunks, nh_kv, 64, D]
    const float* __restrict__ wy_g_cum,           // [N_chunks, nh_kv, 64]
    const float* __restrict__ gdn_scale,          // [nh_q, D]
    const float* __restrict__ d_eff_chunk,        // [C, nh_kv]
    float* __restrict__ o_gdn_out,                // [C, nh_q, D]
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv
) {
    const int chunk_id = blockIdx.x;
    const int hq = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3
    if (hq >= nh_q) return;

    const int hkv = hq / (nh_q / nh_kv);
    const size_t chunk_vec_base = ((size_t)chunk_id * nh_kv + hkv) * (64 * D);
    const size_t chunk_g_base = ((size_t)chunk_id * nh_kv + hkv) * 64;
    const size_t h_base = ((size_t)chunk_id * nh_kv + hkv) * (D * D);
    constexpr float INV_SQRT_D = (D == 256) ? INV_SQRT_256 : INV_SQRT_128;

    __shared__ __align__(16) __nv_bfloat16 sh_q[64][D];
    __shared__ __align__(16) __nv_bfloat16 sh_p[64][64];
    __shared__ __align__(16) __nv_bfloat16 sh_tile[64][40];
    __shared__ float sh_g_cum[64];
    __shared__ float sh_deff[64];
    __shared__ int32_t sh_any_active;

    if (tid == 0) sh_any_active = 0;
    __syncthreads();

    if (tid < 64) {
        const int r = chunk_id * 64 + tid;
        sh_g_cum[tid] = wy_g_cum[chunk_g_base + tid];
        const float d_val = (r < C) ? d_eff_chunk[(size_t)r * nh_kv + hkv] : 0.0f;
        sh_deff[tid] = d_val;
        if (d_val > 1e-6f) atomicOr(&sh_any_active, 1);
    }
    __syncthreads();
    if (sh_any_active == 0) return;

    // 1. Load & L2-normalize Q_r[64, D] -> sh_q[64][D] (* INV_SQRT_D)
    constexpr int VEC = D / 32;
    for (int ri = 0; ri < 16; ++ri) {
        const int row = warp * 16 + ri;
        const int r = chunk_id * 64 + row;
        if (r < C && sh_deff[row] > 1e-6f) {
            const __nv_bfloat16* src = q_r + ((size_t)r * nh_q + hq) * D;
            float qv[VEC];
            float sq = 0.0f;
#pragma unroll
            for (int v = 0; v < VEC; ++v) {
                const float x = __bfloat162float(src[lane + v * 32]);
                qv[v] = x;
                sq = fmaf(x, x, sq);
            }
            const float q_sum = warp_sum(sq);
            const float q_inv = (1.0f / fmaxf(sqrtf(q_sum), 1e-12f)) * INV_SQRT_D;
#pragma unroll
            for (int v = 0; v < VEC; ++v) {
                sh_q[row][lane + v * 32] = __float2bfloat16_rn(qv[v] * q_inv);
            }
        } else {
#pragma unroll
            for (int v = 0; v < VEC; ++v) {
                sh_q[row][lane + v * 32] = __float2bfloat16_rn(0.0f);
            }
        }
    }
    __syncthreads();

    // 2. Intra-chunk causal attention P = tril(Q_norm @ K_hat^T) * exp(G_i - G_m)
    float p_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) p_acc[nt][c] = 0.0f;
    }

    const int col_u4 = tid & 3;   // 0..3 -> 32 BF16
    const int row_u4 = tid >> 2;  // 0..31
    for (int k0 = 0; k0 < D; k0 += 32) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int rl = row_u4 + i * 32;
            const __nv_bfloat16* src = wy_k_hat + chunk_vec_base + (size_t)rl * D + k0 + col_u4 * 8;
            *reinterpret_cast<uint4*>(&sh_tile[rl][col_u4 * 8]) = *reinterpret_cast<const uint4*>(src);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int qa = k0 + ks * 16 + 2 * t;
            const int kb = ks * 16 + 2 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[warp * 16 + g][qa]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[warp * 16 + g + 8][qa]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[warp * 16 + g][qa + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[warp * 16 + g + 8][qa + 8]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_tile[nt * 8 + g][kb]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_tile[nt * 8 + g][kb + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(p_acc[nt][0]), "+f"(p_acc[nt][1]), "+f"(p_acc[nt][2]), "+f"(p_acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    {
        const int r0 = warp * 16 + g;
        const int r1 = r0 + 8;
        const float g_r0 = sh_g_cum[r0];
        const float g_r1 = sh_g_cum[r1];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            sh_p[r0][c0] = __float2bfloat16_rn((r0 >= c0) ? (p_acc[nt][0] * expf(fmaxf(g_r0 - sh_g_cum[c0], -80.0f))) : 0.0f);
            sh_p[r0][c1] = __float2bfloat16_rn((r0 >= c1) ? (p_acc[nt][1] * expf(fmaxf(g_r0 - sh_g_cum[c1], -80.0f))) : 0.0f);
            sh_p[r1][c0] = __float2bfloat16_rn((r1 >= c0) ? (p_acc[nt][2] * expf(fmaxf(g_r1 - sh_g_cum[c0], -80.0f))) : 0.0f);
            sh_p[r1][c1] = __float2bfloat16_rn((r1 >= c1) ? (p_acc[nt][3] * expf(fmaxf(g_r1 - sh_g_cum[c1], -80.0f))) : 0.0f);
        }
    }
    __syncthreads();

    // 3. Inter-chunk + intra-chunk readout in 32-col V tiles: O = (exp(G)*Q)@H_c + P@U_c
    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;
    const float dec_r0 = expf(fmaxf(sh_g_cum[r0], -80.0f));
    const float dec_r1 = expf(fmaxf(sh_g_cum[r1], -80.0f));
    const int gr0 = chunk_id * 64 + r0;
    const int gr1 = chunk_id * 64 + r1;
    const bool act0 = (gr0 < C && sh_deff[r0] > 1e-6f);
    const bool act1 = (gr1 < C && sh_deff[r1] > 1e-6f);

    for (int v0 = 0; v0 < D; v0 += 32) {
        float o_acc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) o_acc[nt][c] = 0.0f;
        }

        // 3a. Inter-chunk: Q_norm @ H_c[:, v0..v0+31]
        for (int k0 = 0; k0 < D; k0 += 64) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int rl = row_u4 + i * 32;
                const __nv_bfloat16* src = wy_h_chunks + h_base + (size_t)(k0 + rl) * D + v0 + col_u4 * 8;
                *reinterpret_cast<uint4*>(&sh_tile[rl][col_u4 * 8]) = *reinterpret_cast<const uint4*>(src);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int qa = k0 + ks * 16 + 2 * t;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[r0][qa]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[r1][qa]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[r0][qa + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[r1][qa + 8]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int vc = nt * 8 + g;
                    const uint32_t b0 = pack_bf16_u32(sh_tile[ks * 16 + 2 * t][vc], sh_tile[ks * 16 + 2 * t + 1][vc]);
                    const uint32_t b1 = pack_bf16_u32(sh_tile[ks * 16 + 8 + 2 * t][vc], sh_tile[ks * 16 + 8 + 2 * t + 1][vc]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_acc[nt][0] *= dec_r0;
            o_acc[nt][1] *= dec_r0;
            o_acc[nt][2] *= dec_r1;
            o_acc[nt][3] *= dec_r1;
        }

        // 3b. Intra-chunk: += P @ U_c[:, v0..v0+31]
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int rl = row_u4 + i * 32;
            const __nv_bfloat16* src = wy_u + chunk_vec_base + (size_t)rl * D + v0 + col_u4 * 8;
            *reinterpret_cast<uint4*>(&sh_tile[rl][col_u4 * 8]) = *reinterpret_cast<const uint4*>(src);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int pa = ks * 16 + 2 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_p[r0][pa]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_p[r1][pa]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_p[r0][pa + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_p[r1][pa + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int vc = nt * 8 + g;
                const uint32_t b0 = pack_bf16_u32(sh_tile[ks * 16 + 2 * t][vc], sh_tile[ks * 16 + 2 * t + 1][vc]);
                const uint32_t b1 = pack_bf16_u32(sh_tile[ks * 16 + 8 + 2 * t][vc], sh_tile[ks * 16 + 8 + 2 * t + 1][vc]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();

        // 3c. Scale by gdn_scale[hq, vc] and write o_gdn_out
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int vc0 = v0 + nt * 8 + 2 * t;
            const float sc0 = gdn_scale[(size_t)hq * D + vc0];
            const float sc1 = gdn_scale[(size_t)hq * D + vc0 + 1];
            if (act0) {
                o_gdn_out[((size_t)gr0 * nh_q + hq) * D + vc0]     = o_acc[nt][0] * sc0;
                o_gdn_out[((size_t)gr0 * nh_q + hq) * D + vc0 + 1] = o_acc[nt][1] * sc1;
            }
            if (act1) {
                o_gdn_out[((size_t)gr1 * nh_q + hq) * D + vc0]     = o_acc[nt][2] * sc0;
                o_gdn_out[((size_t)gr1 * nh_q + hq) * D + vc0 + 1] = o_acc[nt][3] * sc1;
            }
        }
    }
}

} // namespace m3tis_ark

extern "C" {

__global__ void __launch_bounds__(128) m3tis_ark_gdn_wy_prep_d128(
    const __nv_bfloat16* __restrict__ k_r,
    const __nv_bfloat16* __restrict__ v_r,
    const float* __restrict__ chunk_g,
    const __nv_bfloat16* __restrict__ chunk_beta,
    const uint8_t* __restrict__ ev_keep_chunk,
    const __nv_bfloat16* __restrict__ ring_k_r,
    const __nv_bfloat16* __restrict__ ring_v_r,
    const float* __restrict__ ring_g,
    const __nv_bfloat16* __restrict__ ring_beta,
    __nv_bfloat16* __restrict__ wy_k_hat,
    __nv_bfloat16* __restrict__ wy_k_dec,
    __nv_bfloat16* __restrict__ wy_w,
    __nv_bfloat16* __restrict__ wy_u0,
    float* __restrict__ wy_g_cum,
    int32_t C,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t allow_neg_eigval
) {
    m3tis_ark::ark_gdn_wy_prep_impl<128>(
        k_r, v_r, chunk_g, chunk_beta, ev_keep_chunk, ring_k_r, ring_v_r, ring_g, ring_beta,
        wy_k_hat, wy_k_dec, wy_w, wy_u0, wy_g_cum, C, nh_kv, S, W, pos0, allow_neg_eigval
    );
}

__global__ void __launch_bounds__(128) m3tis_ark_gdn_wy_prep_d256(
    const __nv_bfloat16* __restrict__ k_r,
    const __nv_bfloat16* __restrict__ v_r,
    const float* __restrict__ chunk_g,
    const __nv_bfloat16* __restrict__ chunk_beta,
    const uint8_t* __restrict__ ev_keep_chunk,
    const __nv_bfloat16* __restrict__ ring_k_r,
    const __nv_bfloat16* __restrict__ ring_v_r,
    const float* __restrict__ ring_g,
    const __nv_bfloat16* __restrict__ ring_beta,
    __nv_bfloat16* __restrict__ wy_k_hat,
    __nv_bfloat16* __restrict__ wy_k_dec,
    __nv_bfloat16* __restrict__ wy_w,
    __nv_bfloat16* __restrict__ wy_u0,
    float* __restrict__ wy_g_cum,
    int32_t C,
    int32_t nh_kv,
    int32_t S,
    int32_t W,
    int32_t pos0,
    int32_t allow_neg_eigval
) {
    m3tis_ark::ark_gdn_wy_prep_impl<256>(
        k_r, v_r, chunk_g, chunk_beta, ev_keep_chunk, ring_k_r, ring_v_r, ring_g, ring_beta,
        wy_k_hat, wy_k_dec, wy_w, wy_u0, wy_g_cum, C, nh_kv, S, W, pos0, allow_neg_eigval
    );
}

__global__ void __launch_bounds__(128) m3tis_ark_gdn_wy_state_d128(
    const __nv_bfloat16* __restrict__ wy_k_dec,
    const __nv_bfloat16* __restrict__ wy_w,
    const __nv_bfloat16* __restrict__ wy_u0,
    const float* __restrict__ wy_g_cum,
    const float* __restrict__ gdn_state_in,
    float* __restrict__ gdn_state_out,
    __nv_bfloat16* __restrict__ wy_h_chunks,
    __nv_bfloat16* __restrict__ wy_u,
    int32_t n_chunks,
    int32_t nh_kv
) {
    m3tis_ark::ark_gdn_wy_state_impl<128>(
        wy_k_dec, wy_w, wy_u0, wy_g_cum, gdn_state_in, gdn_state_out, wy_h_chunks, wy_u, n_chunks, nh_kv
    );
}

__global__ void __launch_bounds__(128) m3tis_ark_gdn_wy_state_d256(
    const __nv_bfloat16* __restrict__ wy_k_dec,
    const __nv_bfloat16* __restrict__ wy_w,
    const __nv_bfloat16* __restrict__ wy_u0,
    const float* __restrict__ wy_g_cum,
    const float* __restrict__ gdn_state_in,
    float* __restrict__ gdn_state_out,
    __nv_bfloat16* __restrict__ wy_h_chunks,
    __nv_bfloat16* __restrict__ wy_u,
    int32_t n_chunks,
    int32_t nh_kv
) {
    m3tis_ark::ark_gdn_wy_state_impl<256>(
        wy_k_dec, wy_w, wy_u0, wy_g_cum, gdn_state_in, gdn_state_out, wy_h_chunks, wy_u, n_chunks, nh_kv
    );
}

__global__ void __launch_bounds__(128) m3tis_ark_gdn_wy_readout_d128(
    const __nv_bfloat16* __restrict__ q_r,
    const __nv_bfloat16* __restrict__ wy_k_hat,
    const __nv_bfloat16* __restrict__ wy_h_chunks,
    const __nv_bfloat16* __restrict__ wy_u,
    const float* __restrict__ wy_g_cum,
    const float* __restrict__ gdn_scale,
    const float* __restrict__ d_eff_chunk,
    float* __restrict__ o_gdn_out,
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv
) {
    m3tis_ark::ark_gdn_wy_readout_impl<128>(
        q_r, wy_k_hat, wy_h_chunks, wy_u, wy_g_cum, gdn_scale, d_eff_chunk, o_gdn_out, C, nh_q, nh_kv
    );
}

__global__ void __launch_bounds__(128) m3tis_ark_gdn_wy_readout_d256(
    const __nv_bfloat16* __restrict__ q_r,
    const __nv_bfloat16* __restrict__ wy_k_hat,
    const __nv_bfloat16* __restrict__ wy_h_chunks,
    const __nv_bfloat16* __restrict__ wy_u,
    const float* __restrict__ wy_g_cum,
    const float* __restrict__ gdn_scale,
    const float* __restrict__ d_eff_chunk,
    float* __restrict__ o_gdn_out,
    int32_t C,
    int32_t nh_q,
    int32_t nh_kv
) {
    m3tis_ark::ark_gdn_wy_readout_impl<256>(
        q_r, wy_k_hat, wy_h_chunks, wy_u, wy_g_cum, gdn_scale, d_eff_chunk, o_gdn_out, C, nh_q, nh_kv
    );
}

} // extern "C"
