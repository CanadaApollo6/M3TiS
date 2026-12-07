// Clean-room Apache-2.0 NVIDIA Ampere (sm_86) core operators for Inkling-2-Mini (`inkling2_loop`).
//
// Operators:
// 1. Standard T5-style RMSNorm (BF16 -> BF16 and F32 -> BF16).
// 2. Block Attention Residual (`AttnRes`) with `normalize_values=true`, optional addend, and optional fused RMSNorm.
// 3. Looped Message Controller (`pair_rmsnorm` and `blend_rmsnorm`).
// 4. Q / R Scaled L2-Clip + optional full-layer logarithmic position scaling (`tau`).
// 5. Static (W=4, /sqrt(5)) and Dynamic (W=4, /sqrt(9)) causal depthwise short convolutions with rolling 3-slot state.
// 6. K L2-Clip + V Unweighted RMSNorm + circular/linear KV cache write.
// 7. Relative-position-biased GQA with per-token per-head attention sinks and fused sigmoid output gate
//    (both single-pass shared-KV prefill/SWA kernel AND split-K FlashDecoding for long-context global decode).
// 8. Residual BF16 add, logit softcapping (`cap * tanh(x / cap)`), and `rel_proj` transpose.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum_f32(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        tot = warp_sum_f32(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

extern "C" {

__global__ void m3tis_inkling2_f32_to_bf16(const float* src, __nv_bfloat16* dst, int32_t count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __float2bfloat16_rn(src[i]);
}

// ============================================================================
// 1. Standard RMSNorm (BF16 -> BF16): y = (x / sqrt(mean(x^2) + eps)) * weight
// ============================================================================
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_inkling2_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t D,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)r * (size_t)D;
    __nv_bfloat16* yr = out + (size_t)r * (size_t)D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = __bfloat162float(xr[d]);
        sq = fmaf(v, v, sq);
    }
    const float rstd = rsqrtf(block_sum_256(sq) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = __bfloat162float(xr[d]) * rstd * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16_rn(v);
    }
}

// ============================================================================
// 2. Block Attention Residual (AttnRes, normalize_values=true)
// ============================================================================
// Mixes `N_STACK` completed blocks in `stack [N_STACK, T, D]` (BF16, stride_s = stack_row_stride * D)
// plus `last [T, D]` (BF16) + optional `addend [T, D]` (BF16).
// `queries`: [num_q, D] F32 (already pre-scaled by D^-0.5!).
// If `norm_w != nullptr`: applies per-query RMSNorm `norm_w [num_q, D]` (BF16) and writes BF16 `out [num_q, T, D]`.
// If `norm_w == nullptr`: writes unnormalized FP32 `out [num_q, T, D]`.
// Supports 16 sources. Inkling-2-Small uses at most 48 / 6 completed blocks plus the current block.
// Launch: grid(num_q, rows, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_inkling2_attn_res(
    const __nv_bfloat16* __restrict__ stack,
    int64_t stack_stride_elems, // stride between block n and n+1 in elements
    const __nv_bfloat16* __restrict__ last,
    const __nv_bfloat16* __restrict__ addend, // nullable
    const float* __restrict__ queries,        // [num_q, D] F32 (pre-scaled by D^-0.5)
    const __nv_bfloat16* __restrict__ norm_w, // nullable [num_q, D] BF16
    void* __restrict__ out,                   // [num_q, T, D] BF16 if norm_w!=null else F32
    int32_t rows,
    int32_t D,
    int32_t n_stack,
    float eps,
    float norm_eps
) {
    const int q_idx = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= rows) return;

    const int n_src = n_stack + 1; // <= 16
    const size_t row_off = (size_t)t * (size_t)D;
    const float* q_ptr = queries + (size_t)q_idx * (size_t)D;

    float logits[16];
    float inv_rms[16];
    for (int n = 0; n < n_src; ++n) {
        float sum_sq = 0.0f;
        float dot = 0.0f;
        const __nv_bfloat16* s_ptr = (n < n_stack)
            ? (stack + (int64_t)n * stack_stride_elems + row_off)
            : (last + row_off);
        const bool do_add = (n == n_stack) && (addend != nullptr);
        for (int d = threadIdx.x; d < D; d += 256) {
            float x = __bfloat162float(s_ptr[d]);
            if (do_add) x += __bfloat162float(addend[row_off + d]);
            sum_sq = fmaf(x, x, sum_sq);
            dot = fmaf(q_ptr[d], x, dot);
        }
        const float tot_sq = block_sum_256(sum_sq);
        const float tot_dot = block_sum_256(dot);
        const float rstd = rsqrtf(tot_sq / (float)D + eps);
        inv_rms[n] = rstd;
        logits[n] = tot_dot * rstd;
    }

    // Softmax over n = 0..n_src-1 (replicated identically on all 256 threads)
    float max_l = logits[0];
    for (int n = 1; n < n_src; ++n) {
        if (logits[n] > max_l) max_l = logits[n];
    }
    float probs[16];
    float sum_p = 0.0f;
    for (int n = 0; n < n_src; ++n) {
        probs[n] = expf(logits[n] - max_l);
        sum_p += probs[n];
    }
    const float inv_sum = 1.0f / sum_p;
    // normalize_values = true -> effective weight for source n is (probs[n] / sum_p) * inv_rms[n]
    float eff_w[16];
    for (int n = 0; n < n_src; ++n) {
        eff_w[n] = probs[n] * inv_sum * inv_rms[n];
    }

    // D <= 256 * 24 = 6144. Inkling-2-Small uses 18 elements per thread at D = 4608.
    float acc[24];
    int n_regs = 0;
    float mix_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        float v = 0.0f;
        for (int n = 0; n < n_src; ++n) {
            float x;
            if (n < n_stack) {
                x = __bfloat162float(stack[(int64_t)n * stack_stride_elems + row_off + d]);
            } else {
                x = __bfloat162float(last[row_off + d]);
                if (addend != nullptr) x += __bfloat162float(addend[row_off + d]);
            }
            v = fmaf(eff_w[n], x, v);
        }
        acc[n_regs++] = v;
        mix_sq = fmaf(v, v, mix_sq);
    }

    const size_t out_base = ((size_t)q_idx * (size_t)rows + (size_t)t) * (size_t)D;
    if (norm_w != nullptr) {
        const float out_rstd = rsqrtf(block_sum_256(mix_sq) / (float)D + norm_eps);
        const __nv_bfloat16* nw = norm_w + (size_t)q_idx * (size_t)D;
        __nv_bfloat16* y = static_cast<__nv_bfloat16*>(out) + out_base;
        int idx = 0;
        for (int d = threadIdx.x; d < D; d += 256) {
            y[d] = __float2bfloat16_rn(acc[idx++] * out_rstd * __bfloat162float(nw[d]));
        }
    } else {
        float* y = static_cast<float*>(out) + out_base;
        int idx = 0;
        for (int d = threadIdx.x; d < D; d += 256) {
            y[d] = acc[idx++];
        }
    }
}

// ============================================================================
// 3. Looped Message Controller: pair_rmsnorm & blend_rmsnorm
// ============================================================================
// `dest`: [S_dest, T, D] F32 (if broadcast_dest != 0, S_dest == 1 broadcast to all S streams)
// `msg`:  [S, T, D] F32
// `pair`: [S, T, 2*D] BF16  (`pair[s, t, 0..D) = UnweightedRMSNorm(dest)`, `pair[s, t, D..2D) = UnweightedRMSNorm(msg)`)
// Launch: grid(S, rows, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_inkling2_pair_rmsnorm_bf16(
    const float* __restrict__ dest,
    const float* __restrict__ msg,
    __nv_bfloat16* __restrict__ pair,
    int32_t S,
    int32_t rows,
    int32_t D,
    int32_t broadcast_dest,
    float eps
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (s >= S || t >= rows) return;

    const int ds = broadcast_dest ? 0 : s;
    const float* d_ptr = dest + ((size_t)ds * (size_t)rows + (size_t)t) * (size_t)D;
    const float* m_ptr = msg + ((size_t)s * (size_t)rows + (size_t)t) * (size_t)D;
    __nv_bfloat16* p_ptr = pair + ((size_t)s * (size_t)rows + (size_t)t) * (size_t)(2 * D);

    float sq_d = 0.0f;
    float sq_m = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float vd = d_ptr[d];
        const float vm = m_ptr[d];
        sq_d = fmaf(vd, vd, sq_d);
        sq_m = fmaf(vm, vm, sq_m);
    }
    const float rstd_d = rsqrtf(block_sum_256(sq_d) / (float)D + eps);
    const float rstd_m = rsqrtf(block_sum_256(sq_m) / (float)D + eps);

    for (int d = threadIdx.x; d < D; d += 256) {
        p_ptr[d] = __float2bfloat16_rn(d_ptr[d] * rstd_d);
        p_ptr[D + d] = __float2bfloat16_rn(m_ptr[d] * rstd_m);
    }
}

// `dest`: [S_dest, T, D] F32 (broadcast if broadcast_dest != 0)
// `msg`:  [S, T, D] F32
// `gf`:   [S, T, 2*D] F32 (`[0..D)` = gain, `[D..2*D)` = forget)
// `norm_w`: [S_norm, D] BF16 (broadcast if broadcast_norm != 0)
// `out`:  [S, T, D] BF16 (`RMSNorm((1 - tanh(forget)) * dest + tanh(gain) * msg, norm_w)`)
// Launch: grid(S, rows, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_inkling2_blend_rmsnorm_bf16(
    const float* __restrict__ dest,
    const float* __restrict__ msg,
    const float* __restrict__ gf,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int32_t S,
    int32_t rows,
    int32_t D,
    int32_t broadcast_dest,
    int32_t broadcast_norm,
    float norm_eps
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (s >= S || t >= rows) return;

    const int ds = broadcast_dest ? 0 : s;
    const int ns = broadcast_norm ? 0 : s;
    const float* d_ptr = dest + ((size_t)ds * (size_t)rows + (size_t)t) * (size_t)D;
    const float* m_ptr = msg + ((size_t)s * (size_t)rows + (size_t)t) * (size_t)D;
    const float* g_ptr = gf + ((size_t)s * (size_t)rows + (size_t)t) * (size_t)(2 * D);
    const float* f_ptr = g_ptr + D;
    const __nv_bfloat16* nw = norm_w + (size_t)ns * (size_t)D;
    __nv_bfloat16* y_ptr = out + ((size_t)s * (size_t)rows + (size_t)t) * (size_t)D;

    float blended[24];
    int n_regs = 0;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float g = tanhf(g_ptr[d]);
        const float f = tanhf(f_ptr[d]);
        const float b = (1.0f - f) * d_ptr[d] + g * m_ptr[d];
        blended[n_regs++] = b;
        sq = fmaf(b, b, sq);
    }
    const float rstd = rsqrtf(block_sum_256(sq) / (float)D + norm_eps);
    int idx = 0;
    for (int d = threadIdx.x; d < D; d += 256) {
        y_ptr[d] = __float2bfloat16_rn(blended[idx++] * rstd * __bfloat162float(nw[d]));
    }
}

// ============================================================================
// 4. Q / R Scaled L2-Clip + Optional Logarithmic Position Scaling (tau)
// ============================================================================
// q:       [rows, nh_q, head_dim] BF16 (updated in place)
// r:       [rows, nh_q, d_rel]    BF16 (updated in place)
// q_scale: [nh_q, head_dim] BF16
// r_scale: [nh_q, d_rel]    BF16
// Launch: grid(rows, nh_q, 1), block(32, 1, 1)  (1 warp per (row, head))
__global__ void __launch_bounds__(32) m3tis_inkling2_q_r_clip_logscale(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ r_scale,
    int32_t rows,
    int32_t nh_q,
    int32_t head_dim,
    int32_t d_rel,
    int32_t pos0,
    float qk_clip,
    float rel_clip,
    int32_t apply_log_scale,
    float log_n_floor,
    float log_alpha,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= rows || h >= nh_q) return;
    const int lane = threadIdx.x;
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];

    float tau = 1.0f;
    if (apply_log_scale) {
        const float ratio = fmaxf((float)(pos0 + t + 1) / log_n_floor, 1.0f);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    // Q: head_dim = 128 -> 4 elements/lane
    __nv_bfloat16* qh = q + ((size_t)t * (size_t)nh_q + (size_t)h) * (size_t)head_dim;
    const __nv_bfloat16* qsh = q_scale + (size_t)h * (size_t)head_dim;
    float qv[4];
    float q_sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            const float v = __bfloat162float(qh[d]) * __bfloat162float(qsh[d]);
            qv[i] = v;
            q_sq = fmaf(v, v, q_sq);
        } else {
            qv[i] = 0.0f;
        }
    }
    const float q_norm = sqrtf(warp_sum_f32(q_sq));
    const float q_clip_f = fminf(1.0f, qk_clip / (q_norm + 1e-6f));
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            // Round after L2Clip then apply log scale (matching modeling_inkling2_loop.py Inkling2LoopLogScaledL2Clip)
            float clipped = __bfloat162float(__float2bfloat16_rn(qv[i] * q_clip_f));
            qh[d] = __float2bfloat16_rn(clipped * tau);
        }
    }

    // R: d_rel = 16 -> lanes 0..15 hold 1 element each
    __nv_bfloat16* rh = r + ((size_t)t * (size_t)nh_q + (size_t)h) * (size_t)d_rel;
    const __nv_bfloat16* rsh = r_scale + (size_t)h * (size_t)d_rel;
    float rv = 0.0f;
    if (lane < d_rel) {
        rv = __bfloat162float(rh[lane]) * __bfloat162float(rsh[lane]);
    }
    const float r_norm = sqrtf(warp_sum_f32(rv * rv));
    const float r_clip_f = fminf(1.0f, rel_clip / (r_norm + 1e-6f));
    if (lane < d_rel) {
        float clipped = __bfloat162float(__float2bfloat16_rn(rv * r_clip_f));
        rh[lane] = __float2bfloat16_rn(clipped * tau);
    }
}

// ============================================================================
// 5. Static Causal Depthwise ShortConv (W = 4, oldest tap w[c, 0] = t-3, /sqrt(5))
// ============================================================================
// x:          [rows, C] BF16
// weight:     [C, 4]    BF16 (oldest tap first: w[0]=t-3, w[1]=t-2, w[2]=t-1, w[3]=t)
// conv_state: [3, C]    BF16 (row 0 = pos-3, row 1 = pos-2, row 2 = pos-1; updated in place if update_state != 0)
// out:        [rows, C] BF16 (may NOT alias x when rows > 1; safe when out != x)
// Launch: grid((C + 255) / 256, 1, 1), block(256, 1, 1)
// Note: each thread processes one channel `c` sequentially over `t = 0..rows-1` in registers (0 sync, 100% coalesced across channels!).
__global__ void __launch_bounds__(256) m3tis_inkling2_sconv_static_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t C,
    int32_t update_state
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = __bfloat162float(weight[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(weight[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(weight[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(weight[(size_t)c * 4 + 3]);
    const float scale = 0.4472135954999579f; // 1 / sqrt(5)

    float s0 = __bfloat162float(conv_state[0 * (size_t)C + (size_t)c]);
    float s1 = __bfloat162float(conv_state[1 * (size_t)C + (size_t)c]);
    float s2 = __bfloat162float(conv_state[2 * (size_t)C + (size_t)c]);

    for (int t = 0; t < rows; ++t) {
        const float cur = __bfloat162float(x[(size_t)t * (size_t)C + (size_t)c]);
        float y = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, cur, cur))));
        out[(size_t)t * (size_t)C + (size_t)c] = __float2bfloat16_rn(y * scale);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    if (update_state) {
        conv_state[0 * (size_t)C + (size_t)c] = __float2bfloat16_rn(s0);
        conv_state[1 * (size_t)C + (size_t)c] = __float2bfloat16_rn(s1);
        conv_state[2 * (size_t)C + (size_t)c] = __float2bfloat16_rn(s2);
    }
}

// ============================================================================
// 6. Dynamic Causal Depthwise ShortConv (W = 4, newest tap lag=0 = t, /sqrt(9))
// ============================================================================
// x:          [rows, C]       BF16 (`C = nh_kv * head_dim`)
// static_w:   [4, C]          BF16 (`static_w[lag, c]`, lag 0 = t, lag 3 = t-3)
// dyn_w:      [rows, nh_kv, 4] BF16 (`dyn_w[t, h, lag]`)
// conv_state: [3, C]          BF16 (row 0 = pos-3, row 1 = pos-2, row 2 = pos-1)
// out:        [rows, C]       BF16
// Launch: grid((C + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_inkling2_sconv_dynamic_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dyn_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t C,
    int32_t nh_kv,
    int32_t head_dim,
    int32_t update_state
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int h = c / head_dim;

    const float sw0 = __bfloat162float(static_w[0 * (size_t)C + (size_t)c]); // lag 0 (cur)
    const float sw1 = __bfloat162float(static_w[1 * (size_t)C + (size_t)c]); // lag 1 (t-1)
    const float sw2 = __bfloat162float(static_w[2 * (size_t)C + (size_t)c]); // lag 2 (t-2)
    const float sw3 = __bfloat162float(static_w[3 * (size_t)C + (size_t)c]); // lag 3 (t-3)
    const float scale = 1.0f / 3.0f; // 1 / sqrt(2 * 4 + 1) = 1 / 3

    float s0 = __bfloat162float(conv_state[0 * (size_t)C + (size_t)c]); // t-3
    float s1 = __bfloat162float(conv_state[1 * (size_t)C + (size_t)c]); // t-2
    float s2 = __bfloat162float(conv_state[2 * (size_t)C + (size_t)c]); // t-1

    for (int t = 0; t < rows; ++t) {
        const float cur = __bfloat162float(x[(size_t)t * (size_t)C + (size_t)c]);
        const __nv_bfloat16* dw = dyn_w + ((size_t)t * (size_t)nh_kv + (size_t)h) * 4;
        const float w0 = sw0 + __bfloat162float(dw[0]);
        const float w1 = sw1 + __bfloat162float(dw[1]);
        const float w2 = sw2 + __bfloat162float(dw[2]);
        const float w3 = sw3 + __bfloat162float(dw[3]);
        float y = fmaf(w0, cur, fmaf(w1, s2, fmaf(w2, s1, fmaf(w3, s0, cur))));
        out[(size_t)t * (size_t)C + (size_t)c] = __float2bfloat16_rn(y * scale);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    if (update_state) {
        conv_state[0 * (size_t)C + (size_t)c] = __float2bfloat16_rn(s0);
        conv_state[1 * (size_t)C + (size_t)c] = __float2bfloat16_rn(s1);
        conv_state[2 * (size_t)C + (size_t)c] = __float2bfloat16_rn(s2);
    }
}

// ============================================================================
// 7. K L2-Clip + V Unweighted RMSNorm + KV Cache Store (circular for SWA!)
// ============================================================================
// k_in, v_in:       [rows, nh_kv, head_dim] BF16
// k_cache, v_cache: [kv_cap, nh_kv, head_dim] BF16 (stored at slot `(pos0 + t) % kv_cap`)
// Launch: grid(rows, nh_kv, 1), block(32, 1, 1)
__global__ void __launch_bounds__(32) m3tis_inkling2_kv_norm_store(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int32_t rows,
    int32_t nh_kv,
    int32_t head_dim,
    int32_t pos0,
    int32_t kv_cap,
    float qk_clip,
    float eps,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= rows || h >= nh_kv) return;
    const int lane = threadIdx.x;
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];

    const size_t src_off = ((size_t)t * (size_t)nh_kv + (size_t)h) * (size_t)head_dim;
    const int slot = (pos0 + t) % kv_cap;
    const size_t dst_off = ((size_t)slot * (size_t)nh_kv + (size_t)h) * (size_t)head_dim;

    float kv[4], vv[4];
    float k_sq = 0.0f, v_sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            kv[i] = __bfloat162float(k_in[src_off + d]);
            vv[i] = __bfloat162float(v_in[src_off + d]);
            k_sq = fmaf(kv[i], kv[i], k_sq);
            v_sq = fmaf(vv[i], vv[i], v_sq);
        } else {
            kv[i] = 0.0f;
            vv[i] = 0.0f;
        }
    }
    const float k_norm = sqrtf(warp_sum_f32(k_sq));
    const float k_f = fminf(1.0f, qk_clip / (k_norm + 1e-6f));
    const float v_f = rsqrtf(warp_sum_f32(v_sq) / (float)head_dim + eps);

    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            k_cache[dst_off + d] = __float2bfloat16_rn(kv[i] * k_f);
            v_cache[dst_off + d] = __float2bfloat16_rn(vv[i] * v_f);
        }
    }
}

// ============================================================================
// 8. Relative-Biased GQA with Per-Token Per-Head Sinks + Fused Sigmoid Output Gate
// ============================================================================
// Shared-KV 8-warp Flash kernel (`head_dim = 128`, `d_rel = 16`):
// - Each block (256 threads = 8 warps) processes 8 query tokens `r0..r0+7` for 1 Q head `h`.
// - Cooperatively loads 16 KV vectors into shared memory (`sh_k[16][128]`, `sh_v[16][128]` = 8 KB) -> 8x K/V reuse!
// - Computes exact relative position bias `dot16(r[t, h], rel_proj_T[dist])` for `0 <= dist < rel_extent`
//   across lanes 0..15 in parallel with ZERO `[T, H, 1024]` scratch buffer!
// - Online softmax initialized with `(m = sink[t, h], l = 1.0f, acc = 0)` -> algebraically exact sink!
// - Applies fused output gate `* sigmoid(gate[t, h, d])` before storing BF16 `out[t, h, d]`.
// Launch: grid((rows + 7) / 8, nh_q, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_inkling2_attn_rel_sink(
    const __nv_bfloat16* __restrict__ q,          // [rows, nh_q, 128]
    const __nv_bfloat16* __restrict__ r_in,       // [rows, nh_q, 16]
    const __nv_bfloat16* __restrict__ gate,       // [rows, nh_q, 128]
    const __nv_bfloat16* __restrict__ sinks,      // [rows, nh_q]
    const __nv_bfloat16* __restrict__ k_cache,    // [kv_cap, nh_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache,    // [kv_cap, nh_kv, 128]
    const __nv_bfloat16* __restrict__ rel_proj_T, // [rel_extent, 16] BF16 (transposed from [16, rel_extent])
    __nv_bfloat16* __restrict__ out,              // [rows, nh_q, 128]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t pos0,
    int32_t kv_cap,
    int32_t window_size, // 1024 for local SWA, <= 0 for full global attention
    int32_t rel_extent,  // 1024
    float scale,         // 1 / sqrt(128)
    int32_t kv_start_override,        // 0 normally; hot_start when tiered cold KV active
    const float* __restrict__ init_m, // nullptr normally; [rows, nh_q] from cold+sink prefill
    const float* __restrict__ init_l, // nullptr normally; [rows, nh_q]
    const float* __restrict__ init_o, // nullptr normally; [rows, nh_q, 128]
    const int32_t* __restrict__ ctrl_ptr
) {
    if (ctrl_ptr != nullptr) {
        pos0 = ctrl_ptr[0];
        if (kv_start_override < 0) kv_start_override = ctrl_ptr[2];
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    const int h_kv = h / (nh_q / nh_kv);
    const bool valid_t = (t < rows);
    const int q_pos = pos0 + t;

    __shared__ __nv_bfloat16 sh_k[16][128];
    __shared__ __nv_bfloat16 sh_v[16][128];
    __shared__ float sh_r[8][16];

    // Load per-warp Q (4 floats/lane) and R (into sh_r[warp][0..15]) and sink.
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -1e30f;
    float l_val = 1.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (valid_t) {
        const __nv_bfloat16* qh = q + ((size_t)t * (size_t)nh_q + (size_t)h) * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_reg[i] = __bfloat162float(qh[lane * 4 + i]) * scale;
        }
        if (lane < 16) {
            const __nv_bfloat16* rh = r_in + ((size_t)t * (size_t)nh_q + (size_t)h) * 16;
            sh_r[warp][lane] = __bfloat162float(rh[lane]);
        }
        m_val = __bfloat162float(sinks[(size_t)t * (size_t)nh_q + (size_t)h]);
        if (init_m != nullptr && init_l != nullptr && init_o != nullptr) {
            const size_t rh = (size_t)t * (size_t)nh_q + (size_t)h;
            const float cm = init_m[rh];
            const float cl = init_l[rh];
            if (cl > 0.0f) {
                const float m_new = fmaxf(m_val, cm);
                const float ws = expf(m_val - m_new);
                const float wc = expf(cm - m_new);
                m_val = m_new;
                l_val = ws + wc * cl;
                const float* co = init_o + rh * 128;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i] = wc * co[lane * 4 + i];
                }
            }
        }
    } else if (lane < 16) {
        sh_r[warp][lane] = 0.0f;
    }
    __syncthreads();

    // Block KV range covers union of all active queries in [r0, r_end]:
    const int r0_pos = pos0 + blockIdx.x * 8;
    const int r_last = min(rows - 1, (int)(blockIdx.x * 8 + 7));
    const int r_last_pos = pos0 + r_last;
    const int kv_start = max(kv_start_override, (window_size > 0) ? max(0, r0_pos - window_size + 1) : 0);
    const int kv_end = r_last_pos + 1;

    const size_t kv_stride = (size_t)nh_kv * 128;
    const size_t head_kv_off = (size_t)h_kv * 128;

    // Cooperative load indexing: 256 threads load 16 x 128 bf16 = 2048 bf16 = 256 uint4s (1 uint4 = 8 bf16 per thread!)
    const int load_j = threadIdx.x >> 4;        // 0..15
    const int load_c = (threadIdx.x & 15) << 3; // 0, 8, ..., 120

    for (int k0 = kv_start; k0 < kv_end; k0 += 16) {
        const int kp = k0 + load_j;
        if (kp < kv_end) {
            const int slot = kp % kv_cap;
            const size_t off = (size_t)slot * kv_stride + head_kv_off + load_c;
            *reinterpret_cast<uint4*>(&sh_k[load_j][load_c]) = *reinterpret_cast<const uint4*>(k_cache + off);
            *reinterpret_cast<uint4*>(&sh_v[load_j][load_c]) = *reinterpret_cast<const uint4*>(v_cache + off);
        } else {
            *reinterpret_cast<uint4*>(&sh_k[load_j][load_c]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh_v[load_j][load_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if (valid_t) {
            // Compute all 16 relative biases for this tile IN PARALLEL across lanes 0..15!
            float rel_lane = 0.0f;
            if (lane < 16) {
                const int kp_l = k0 + lane;
                const int dist = q_pos - kp_l;
                if (dist >= 0 && dist < rel_extent) {
                    const __nv_bfloat16* rp = rel_proj_T + (size_t)dist * 16;
                    float rb = 0.0f;
#pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        rb = fmaf(sh_r[warp][u], __bfloat162float(rp[u]), rb);
                    }
                    rel_lane = rb;
                }
            }

            const int j_lim = min(16, kv_end - k0);
            for (int j = 0; j < j_lim; ++j) {
                const int kp_j = k0 + j;
                const int dist = q_pos - kp_j;
                if (dist < 0) continue;
                if (window_size > 0 && dist >= window_size) continue;

                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dot = fmaf(q_reg[i], __bfloat162float(sh_k[j][lane * 4 + i]), dot);
                }
                const float rb = __shfl_sync(0xffffffffu, rel_lane, j);
                const float score = warp_sum_f32(dot) + rb;

                const float m_new = fmaxf(m_val, score);
                const float alpha = expf(m_val - m_new);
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
        const float inv_l = 1.0f / l_val;
        const size_t out_off = ((size_t)t * (size_t)nh_q + (size_t)h) * 128;
        const __nv_bfloat16* gh = gate + out_off;
        __nv_bfloat16* oh = out + out_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            const float g_val = __bfloat162float(gh[d]);
            const float sig = 1.0f / (1.0f + expf(-g_val));
            oh[d] = __float2bfloat16_rn((acc[i] * inv_l) * sig);
        }
    }
}

// ============================================================================
// 8B. Split-K FlashDecoding for Long-Context Global Decode (rows <= 8, kv_len > 256)
// ============================================================================
// Stage 1: Each block (1 warp = 32 threads) processes 1 split of KV for (row, head).
// Writes partial `(part_m [rows, nh_q, n_splits], part_l [rows, nh_q, n_splits], part_o [rows, nh_q, n_splits, 128])`.
// Launch: grid(n_splits, nh_q, rows), block(32, 1, 1)
__global__ void __launch_bounds__(32) m3tis_inkling2_attn_splitk_part(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ rel_proj_T,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t pos0,
    int32_t kv_cap,
    int32_t window_size,
    int32_t rel_extent,
    int32_t n_splits,
    float scale,
    int32_t kv_start_override,
    int32_t split_offset,
    int32_t total_splits,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int sp = blockIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= rows || h >= nh_q || sp >= n_splits) return;
    if (ctrl_ptr != nullptr) {
        pos0 = ctrl_ptr[0];
        if (kv_start_override < 0) kv_start_override = ctrl_ptr[2];
    }
    const int lane = threadIdx.x;
    const int h_kv = h / (nh_q / nh_kv);
    const int q_pos = pos0 + t;

    const int kv_start = max(kv_start_override, (window_size > 0) ? max(0, q_pos - window_size + 1) : 0);
    const int kv_end = q_pos + 1;
    const int kv_len = kv_end - kv_start;
    const int chunk = (kv_len + n_splits - 1) / n_splits;
    const int s_beg = kv_start + sp * chunk;
    const int s_end = min(kv_end, s_beg + chunk);

    const size_t p_idx = ((size_t)t * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)(split_offset + sp);
    if (s_beg >= s_end) {
        if (lane == 0) {
            part_m[p_idx] = -1e30f;
            part_l[p_idx] = 0.0f;
        }
        for (int i = 0; i < 4; ++i) part_o[p_idx * 128 + lane * 4 + i] = 0.0f;
        return;
    }

    const __nv_bfloat16* qh = q + ((size_t)t * (size_t)nh_q + (size_t)h) * 128;
    float q_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q_reg[i] = __bfloat162float(qh[lane * 4 + i]) * scale;

    __shared__ float sh_r[16];
    if (lane < 16) {
        const __nv_bfloat16* rh = r_in + ((size_t)t * (size_t)nh_q + (size_t)h) * 16;
        sh_r[lane] = __bfloat162float(rh[lane]);
    }
    __syncwarp();

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t kv_stride = (size_t)nh_kv * 128;
    const size_t head_kv_off = (size_t)h_kv * 128;

    for (int kp = s_beg; kp < s_end; ++kp) {
        const int slot = kp % kv_cap;
        const size_t off = (size_t)slot * kv_stride + head_kv_off;
        const __nv_bfloat16* kh = k_cache + off;
        const __nv_bfloat16* vh = v_cache + off;

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(q_reg[i], __bfloat162float(kh[lane * 4 + i]), dot);
        }
        float score = warp_sum_f32(dot);

        const int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
            float rb = 0.0f;
            if (lane < 16) {
                rb = sh_r[lane] * __bfloat162float(rel_proj_T[(size_t)dist * 16 + lane]);
            }
            score += warp_sum_f32(rb);
        }

        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        l_val = l_val * alpha + beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = fmaf(beta, __bfloat162float(vh[lane * 4 + i]), acc[i] * alpha);
        }
        m_val = m_new;
    }

    if (lane == 0) {
        part_m[p_idx] = m_val;
        part_l[p_idx] = l_val;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        part_o[p_idx * 128 + lane * 4 + i] = acc[i];
    }
}

// Stage 2: Combine splits + include per-token per-head sink + apply sigmoid gate -> BF16 `out[rows, nh_q, 128]`.
// Launch: grid(rows, nh_q, 1), block(32, 1, 1)
__global__ void __launch_bounds__(32) m3tis_inkling2_attn_splitk_reduce(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t nh_q,
    int32_t n_splits
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= rows || h >= nh_q) return;
    const int lane = threadIdx.x;

    const size_t base_p = ((size_t)t * (size_t)nh_q + (size_t)h) * (size_t)n_splits;
    const float sink = __bfloat162float(sinks[(size_t)t * (size_t)nh_q + (size_t)h]);

    float m_max = sink;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (part_l[base_p + sp] > 0.0f) {
            m_max = fmaxf(m_max, part_m[base_p + sp]);
        }
    }

    float l_tot = expf(sink - m_max);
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

    const float inv_l = 1.0f / l_tot;
    const size_t out_off = ((size_t)t * (size_t)nh_q + (size_t)h) * 128;
    const __nv_bfloat16* gh = gate + out_off;
    __nv_bfloat16* oh = out + out_off;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        const float g_val = __bfloat162float(gh[d]);
        const float sig = 1.0f / (1.0f + expf(-g_val));
        oh[d] = __float2bfloat16_rn((acc[i] * inv_l) * sig);
    }
}

// ============================================================================
// 9. Small Utilities: BF16 residual add, F32 logit softcap, transpose BF16
// ============================================================================
// dst[i] = bf16(f32(a[i]) + f32(b[i]))
__global__ void __launch_bounds__(256) m3tis_inkling2_add_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ dst,
    int32_t count
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = __float2bfloat16_rn(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
    }
}

// dst[i] = bf16(f32(a[i]) + f32(b[i]) + f32(c[i]))
__global__ void __launch_bounds__(256) m3tis_inkling2_add3_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    __nv_bfloat16* __restrict__ dst,
    int32_t count
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = __float2bfloat16_rn(
            __bfloat162float(a[idx]) + __bfloat162float(b[idx]) + __bfloat162float(c[idx])
        );
    }
}

// In-place F32 softcap: x[i] = cap * tanh(x[i] / cap)
__global__ void __launch_bounds__(256) m3tis_inkling2_softcap_f32(
    float* __restrict__ x,
    int32_t count,
    float cap
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        x[idx] = cap * tanhf(x[idx] / cap);
    }
}

// Transpose BF16 [R, C] -> [C, R] (used at load time for rel_logits_proj [16, 1024] -> [1024, 16]).
__global__ void __launch_bounds__(256) m3tis_inkling2_transpose_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t R,
    int32_t C
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * C) return;
    const int r = idx / C;
    const int c = idx - r * C;
    dst[(size_t)c * (size_t)R + (size_t)r] = src[idx];
}

// Two-stage FP32 greedy argmax with strict lowest-index tie-break (matching CPU `argmax_logits`).
// Stage 1: grid(32, rows, 1), block(256, 1, 1) -> part_val[rows, 32], part_idx[rows, 32]
__global__ void __launch_bounds__(256) m3tis_inkling2_argmax_part_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int32_t rows,
    int32_t vocab
) {
    const int blk = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = logits + (size_t)r * (size_t)vocab;

    const int stride = gridDim.x * 256;
    float bv = -INFINITY;
    int32_t bi = 0;
    bool has = false;
    for (int i = blk * 256 + tid; i < vocab; i += stride) {
        const float v = row[i];
        if (!has || v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
            has = true;
        }
    }
    if (!has) {
        bv = -INFINITY;
        bi = 0x7fffffff;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sv[lane] : -INFINITY;
        int32_t wi = (lane < 8) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            part_val[(size_t)r * (size_t)gridDim.x + (size_t)blk] = wv;
            part_idx[(size_t)r * (size_t)gridDim.x + (size_t)blk] = wi;
        }
    }
}

// Stage 2: grid(rows, 1, 1), block(32, 1, 1) -> out_ids[rows]
__global__ void __launch_bounds__(32) m3tis_inkling2_argmax_reduce_f32(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ out_ids,
    int32_t rows,
    int32_t n_parts
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    float bv = (lane < n_parts) ? part_val[(size_t)r * (size_t)n_parts + (size_t)lane] : -INFINITY;
    int32_t bi = (lane < n_parts) ? part_idx[(size_t)r * (size_t)n_parts + (size_t)lane] : 0x7fffffff;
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
        out_ids[r] = (bi == 0x7fffffff) ? 0 : bi;
    }
}

// ============================================================================
// 10. Shared-Prefix Batched Decode Kernels (`batch = 1..8`, indirect `slot_map`)
// ============================================================================

// 10a. Batched Q/R L2-clip + optional logarithmic position scaling using per-row `row_pos[r]`.
// Launch: grid(batch, nh_q, 1), block(32, 1, 1)
__global__ void __launch_bounds__(32) m3tis_inkling2_q_r_clip_logscale_batched(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ r_scale,
    const int32_t* __restrict__ row_pos,
    int32_t batch,
    int32_t nh_q,
    int32_t head_dim,
    int32_t d_rel,
    float qk_clip,
    float rel_clip,
    int32_t apply_log_scale,
    float log_n_floor,
    float log_alpha
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= batch || h >= nh_q) return;
    const int lane = threadIdx.x;

    float tau = 1.0f;
    if (apply_log_scale) {
        const float ratio = fmaxf((float)(row_pos[t] + 1) / log_n_floor, 1.0f);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    __nv_bfloat16* qh = q + ((size_t)t * (size_t)nh_q + (size_t)h) * (size_t)head_dim;
    const __nv_bfloat16* qsh = q_scale + (size_t)h * (size_t)head_dim;
    float qv[4];
    float q_sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            const float v = __bfloat162float(qh[d]) * __bfloat162float(qsh[d]);
            qv[i] = v;
            q_sq = fmaf(v, v, q_sq);
        } else {
            qv[i] = 0.0f;
        }
    }
    const float q_norm = sqrtf(warp_sum_f32(q_sq));
    const float q_clip_f = fminf(1.0f, qk_clip / (q_norm + 1e-6f));
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            float clipped = __bfloat162float(__float2bfloat16_rn(qv[i] * q_clip_f));
            qh[d] = __float2bfloat16_rn(clipped * tau);
        }
    }

    __nv_bfloat16* rh = r + ((size_t)t * (size_t)nh_q + (size_t)h) * (size_t)d_rel;
    const __nv_bfloat16* rsh = r_scale + (size_t)h * (size_t)d_rel;
    float rv = 0.0f;
    if (lane < d_rel) {
        rv = __bfloat162float(rh[lane]) * __bfloat162float(rsh[lane]);
    }
    const float r_norm = sqrtf(warp_sum_f32(rv * rv));
    const float r_clip_f = fminf(1.0f, rel_clip / (r_norm + 1e-6f));
    if (lane < d_rel) {
        float clipped = __bfloat162float(__float2bfloat16_rn(rv * r_clip_f));
        rh[lane] = __float2bfloat16_rn(clipped * tau);
    }
}

// 10b. Batched 1-token Static Causal Depthwise ShortConv across `batch` independent slots.
// conv_states: [max_slots, 3, C] BF16; slot_map: [batch] i32.
// Launch: grid((C + 255) / 256, batch, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_inkling2_sconv_static_batched(
    const __nv_bfloat16* __restrict__ x,          // [batch, C]
    const __nv_bfloat16* __restrict__ weight,     // [C, 4]
    __nv_bfloat16* __restrict__ conv_states,      // [max_slots, 3, C]
    __nv_bfloat16* __restrict__ out,              // [batch, C]
    const int32_t* __restrict__ slot_map,         // [batch]
    int32_t batch,
    int32_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= C || r >= batch) return;
    const int slot = slot_map[r];
    __nv_bfloat16* cs = conv_states + (size_t)slot * 3 * (size_t)C;

    const float w0 = __bfloat162float(weight[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(weight[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(weight[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(weight[(size_t)c * 4 + 3]);
    const float scale = 0.4472135954999579f; // 1 / sqrt(5)

    const __nv_bfloat16 b0 = cs[0 * (size_t)C + (size_t)c];
    const __nv_bfloat16 b1 = cs[1 * (size_t)C + (size_t)c];
    const __nv_bfloat16 b2 = cs[2 * (size_t)C + (size_t)c];
    const __nv_bfloat16 cur_b = x[(size_t)r * (size_t)C + (size_t)c];
    const float cur = __bfloat162float(cur_b);

    const float y = fmaf(
        w0, __bfloat162float(b0),
        fmaf(w1, __bfloat162float(b1), fmaf(w2, __bfloat162float(b2), fmaf(w3, cur, cur)))
    );
    out[(size_t)r * (size_t)C + (size_t)c] = __float2bfloat16_rn(y * scale);
    cs[0 * (size_t)C + (size_t)c] = b1;
    cs[1 * (size_t)C + (size_t)c] = b2;
    cs[2 * (size_t)C + (size_t)c] = cur_b;
}

// 10c. Batched 1-token Dynamic Causal Depthwise ShortConv across `batch` independent slots.
// Launch: grid((C + 255) / 256, batch, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_inkling2_sconv_dynamic_batched(
    const __nv_bfloat16* __restrict__ x,          // [batch, C]
    const __nv_bfloat16* __restrict__ static_w,   // [4, C]
    const __nv_bfloat16* __restrict__ dyn_w,      // [batch, nh_kv, 4]
    __nv_bfloat16* __restrict__ conv_states,      // [max_slots, 3, C]
    __nv_bfloat16* __restrict__ out,              // [batch, C]
    const int32_t* __restrict__ slot_map,         // [batch]
    int32_t batch,
    int32_t C,
    int32_t nh_kv,
    int32_t head_dim
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= C || r >= batch) return;
    const int h = c / head_dim;
    const int slot = slot_map[r];
    __nv_bfloat16* cs = conv_states + (size_t)slot * 3 * (size_t)C;

    const float sw0 = __bfloat162float(static_w[0 * (size_t)C + (size_t)c]);
    const float sw1 = __bfloat162float(static_w[1 * (size_t)C + (size_t)c]);
    const float sw2 = __bfloat162float(static_w[2 * (size_t)C + (size_t)c]);
    const float sw3 = __bfloat162float(static_w[3 * (size_t)C + (size_t)c]);
    const float scale = 1.0f / 3.0f;

    const __nv_bfloat16 b0 = cs[0 * (size_t)C + (size_t)c];
    const __nv_bfloat16 b1 = cs[1 * (size_t)C + (size_t)c];
    const __nv_bfloat16 b2 = cs[2 * (size_t)C + (size_t)c];
    const __nv_bfloat16 cur_b = x[(size_t)r * (size_t)C + (size_t)c];
    const float cur = __bfloat162float(cur_b);

    const __nv_bfloat16* dw = dyn_w + ((size_t)r * (size_t)nh_kv + (size_t)h) * 4;
    const float w0 = sw0 + __bfloat162float(dw[0]);
    const float w1 = sw1 + __bfloat162float(dw[1]);
    const float w2 = sw2 + __bfloat162float(dw[2]);
    const float w3 = sw3 + __bfloat162float(dw[3]);

    const float y = fmaf(
        w0, cur,
        fmaf(w1, __bfloat162float(b2), fmaf(w2, __bfloat162float(b1), fmaf(w3, __bfloat162float(b0), cur)))
    );
    out[(size_t)r * (size_t)C + (size_t)c] = __float2bfloat16_rn(y * scale);
    cs[0 * (size_t)C + (size_t)c] = b1;
    cs[1 * (size_t)C + (size_t)c] = b2;
    cs[2 * (size_t)C + (size_t)c] = cur_b;
}

// 10d. Batched K L2-Clip + V Unweighted RMSNorm + Per-Branch Suffix KV Store.
// branch_k, branch_v: [max_slots, suffix_cap, nh_kv, head_dim] BF16.
// Launch: grid(batch, nh_kv, 1), block(32, 1, 1)
__global__ void __launch_bounds__(32) m3tis_inkling2_kv_norm_store_batched(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ branch_k,
    __nv_bfloat16* __restrict__ branch_v,
    const int32_t* __restrict__ slot_map,
    const int32_t* __restrict__ row_suffix_idx,
    int32_t batch,
    int32_t nh_kv,
    int32_t head_dim,
    int32_t suffix_cap,
    float qk_clip,
    float eps
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    if (r >= batch || h >= nh_kv) return;
    const int lane = threadIdx.x;

    const size_t src_off = ((size_t)r * (size_t)nh_kv + (size_t)h) * (size_t)head_dim;
    const int b_slot = slot_map[r];
    const int s_slot = row_suffix_idx[r] % suffix_cap;
    const size_t dst_off = (((size_t)b_slot * (size_t)suffix_cap + (size_t)s_slot) * (size_t)nh_kv + (size_t)h) * (size_t)head_dim;

    float kv[4], vv[4];
    float k_sq = 0.0f, v_sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            kv[i] = __bfloat162float(k_in[src_off + d]);
            vv[i] = __bfloat162float(v_in[src_off + d]);
            k_sq = fmaf(kv[i], kv[i], k_sq);
            v_sq = fmaf(vv[i], vv[i], v_sq);
        } else {
            kv[i] = 0.0f;
            vv[i] = 0.0f;
        }
    }
    const float k_norm = sqrtf(warp_sum_f32(k_sq));
    const float k_f = fminf(1.0f, qk_clip / (k_norm + 1e-6f));
    const float v_f = rsqrtf(warp_sum_f32(v_sq) / (float)head_dim + eps);

    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            branch_k[dst_off + d] = __float2bfloat16_rn(kv[i] * k_f);
            branch_v[dst_off + d] = __float2bfloat16_rn(vv[i] * v_f);
        }
    }
}

// 10e. Split-K Shared-Prefix Relative-Biased Attention over read-only BF16 prefix KV `[kv_start..prefix_len)`.
// Works uniformly for BOTH global layers (`window_size == 0`) AND local SWA layers (`window_size == 1024`).
// Launch: grid(n_splits, nh_q, batch), block(32, 1, 1)
__global__ void __launch_bounds__(32) m3tis_inkling2_attn_splitk_shared_prefix(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ rel_proj_T,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const int32_t* __restrict__ row_pos,
    int32_t batch,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t prefix_len,
    int32_t kv_cap,
    int32_t window_size,
    int32_t rel_extent,
    int32_t n_splits,
    float scale,
    int32_t kv_start_override,
    int32_t split_offset,
    int32_t total_splits
) {
    const int sp = blockIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= batch || h >= nh_q || sp >= n_splits) return;
    const int lane = threadIdx.x;
    const int h_kv = h / (nh_q / nh_kv);
    const int q_pos = row_pos[t];

    const int kv_start = max(kv_start_override, (window_size > 0) ? max(0, q_pos - window_size + 1) : 0);
    const int kv_end = min(prefix_len, q_pos + 1);
    const int kv_len = kv_end - kv_start;
    const int chunk = (kv_len > 0) ? ((kv_len + n_splits - 1) / n_splits) : 0;
    const int s_beg = kv_start + sp * chunk;
    const int s_end = min(kv_end, s_beg + chunk);

    const size_t p_idx = ((size_t)t * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)(split_offset + sp);
    if (s_beg >= s_end) {
        if (lane == 0) {
            part_m[p_idx] = -1e30f;
            part_l[p_idx] = 0.0f;
        }
        for (int i = 0; i < 4; ++i) part_o[p_idx * 128 + lane * 4 + i] = 0.0f;
        return;
    }

    const __nv_bfloat16* qh = q + ((size_t)t * (size_t)nh_q + (size_t)h) * 128;
    float q_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q_reg[i] = __bfloat162float(qh[lane * 4 + i]) * scale;

    __shared__ float sh_r[16];
    if (lane < 16) {
        const __nv_bfloat16* rh = r_in + ((size_t)t * (size_t)nh_q + (size_t)h) * 16;
        sh_r[lane] = __bfloat162float(rh[lane]);
    }
    __syncwarp();

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t kv_stride = (size_t)nh_kv * 128;
    const size_t head_kv_off = (size_t)h_kv * 128;

    for (int kp = s_beg; kp < s_end; ++kp) {
        const int slot = kp % kv_cap;
        const size_t off = (size_t)slot * kv_stride + head_kv_off;
        const __nv_bfloat16* kh = k_cache + off;
        const __nv_bfloat16* vh = v_cache + off;

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(q_reg[i], __bfloat162float(kh[lane * 4 + i]), dot);
        }
        float score = warp_sum_f32(dot);

        const int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
            float rb = 0.0f;
            if (lane < 16) {
                rb = sh_r[lane] * __bfloat162float(rel_proj_T[(size_t)dist * 16 + lane]);
            }
            score += warp_sum_f32(rb);
        }

        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        l_val = l_val * alpha + beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = fmaf(beta, __bfloat162float(vh[lane * 4 + i]), acc[i] * alpha);
        }
        m_val = m_new;
    }

    if (lane == 0) {
        part_m[p_idx] = m_val;
        part_l[p_idx] = l_val;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        part_o[p_idx * 128 + lane * 4 + i] = acc[i];
    }
}

// 10f. Split-K Per-Branch Private Suffix Relative-Biased Attention over `branch_k/v[slot, 0..row_suffix_len[t])`.
// Launch: grid(n_splits, nh_q, batch), block(32, 1, 1)
__global__ void __launch_bounds__(32) m3tis_inkling2_attn_splitk_branch_suffix(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ branch_k,
    const __nv_bfloat16* __restrict__ branch_v,
    const __nv_bfloat16* __restrict__ rel_proj_T,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const int32_t* __restrict__ slot_map,
    const int32_t* __restrict__ row_pos,
    const int32_t* __restrict__ row_suffix_len,
    int32_t batch,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t prefix_len,
    int32_t suffix_cap,
    int32_t window_size,
    int32_t rel_extent,
    int32_t n_splits,
    float scale,
    int32_t split_offset,
    int32_t total_splits
) {
    const int sp = blockIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= batch || h >= nh_q || sp >= n_splits) return;
    const int lane = threadIdx.x;
    const int h_kv = h / (nh_q / nh_kv);
    const int q_pos = row_pos[t];
    const int s_len = row_suffix_len[t];

    const int kv_start = max(prefix_len, (window_size > 0) ? max(0, q_pos - window_size + 1) : prefix_len);
    const int kv_end = min(prefix_len + s_len, q_pos + 1);
    const int kv_len = kv_end - kv_start;
    const int chunk = (kv_len > 0) ? ((kv_len + n_splits - 1) / n_splits) : 0;
    const int s_beg = kv_start + sp * chunk;
    const int s_end = min(kv_end, s_beg + chunk);

    const size_t p_idx = ((size_t)t * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)(split_offset + sp);
    if (s_beg >= s_end) {
        if (lane == 0) {
            part_m[p_idx] = -1e30f;
            part_l[p_idx] = 0.0f;
        }
        for (int i = 0; i < 4; ++i) part_o[p_idx * 128 + lane * 4 + i] = 0.0f;
        return;
    }

    const __nv_bfloat16* qh = q + ((size_t)t * (size_t)nh_q + (size_t)h) * 128;
    float q_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q_reg[i] = __bfloat162float(qh[lane * 4 + i]) * scale;

    __shared__ float sh_r[16];
    if (lane < 16) {
        const __nv_bfloat16* rh = r_in + ((size_t)t * (size_t)nh_q + (size_t)h) * 16;
        sh_r[lane] = __bfloat162float(rh[lane]);
    }
    __syncwarp();

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int b_slot = slot_map[t];
    const size_t branch_base = (size_t)b_slot * (size_t)suffix_cap;
    const size_t kv_stride = (size_t)nh_kv * 128;
    const size_t head_kv_off = (size_t)h_kv * 128;

    for (int kp = s_beg; kp < s_end; ++kp) {
        const int s_slot = (kp - prefix_len) % suffix_cap;
        const size_t off = (branch_base + (size_t)s_slot) * kv_stride + head_kv_off;
        const __nv_bfloat16* kh = branch_k + off;
        const __nv_bfloat16* vh = branch_v + off;

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(q_reg[i], __bfloat162float(kh[lane * 4 + i]), dot);
        }
        float score = warp_sum_f32(dot);

        const int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
            float rb = 0.0f;
            if (lane < 16) {
                rb = sh_r[lane] * __bfloat162float(rel_proj_T[(size_t)dist * 16 + lane]);
            }
            score += warp_sum_f32(rb);
        }

        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        l_val = l_val * alpha + beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = fmaf(beta, __bfloat162float(vh[lane * 4 + i]), acc[i] * alpha);
        }
        m_val = m_new;
    }

    if (lane == 0) {
        part_m[p_idx] = m_val;
        part_l[p_idx] = l_val;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        part_o[p_idx * 128 + lane * 4 + i] = acc[i];
    }
}

} // extern "C"
