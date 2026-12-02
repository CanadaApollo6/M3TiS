// Clean-room CUDA kernels for M3TiS native multimodal vision encoders (sm_86).
//
// Supports both:
// - Qwen3.5 / Qwen3.8 Vision Tower (`hd=72`, LayerNorm eps=1e-6, (H,W) rotate_half 2D RoPE,
//   gelu_pytorch_tanh MLP + exact GELU patch merger, bidirectional attention)
// - Inkling-2 Vision Tower (`hd=64`, LayerNorm eps=1e-5, 1-indexed (W,H) rotate_pairwise 2D RoPE,
//   LayerScale residual, exact GELU MLP & projector, bidirectional attention)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

namespace m3tis_vis {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float gelu_pytorch_tanh(float x) {
    const float k = 0.79788456080286535588f; // sqrt(2 / pi)
    float inner = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

} // namespace m3tis_vis

extern "C" {

// 1. Standard LayerNorm with weight + bias in FP32, BF16 I/O.
// x, out: [rows, D] BF16; weight, bias: [D] BF16.
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void m3tis_vision_layernorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t d,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* xr = x + (size_t)r * (size_t)d;
    __nv_bfloat16* yr = out + (size_t)r * (size_t)d;

    float sum = 0.0f;
    for (int i = tid; i < d; i += 256) {
        sum += __bfloat162float(xr[i]);
    }
    sum = m3tis_vis::warp_sum(sum);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_vis::warp_sum(tot);
        if (lane == 0) smem[0] = tot / (float)d;
    }
    __syncthreads();
    const float mean = smem[0];

    float var = 0.0f;
    for (int i = tid; i < d; i += 256) {
        float dv = __bfloat162float(xr[i]) - mean;
        var += dv * dv;
    }
    var = m3tis_vis::warp_sum(var);
    __shared__ float smem_var[8];
    if (lane == 0) smem_var[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem_var[lane] : 0.0f;
        tot = m3tis_vis::warp_sum(tot);
        if (lane == 0) smem_var[0] = rsqrtf(tot / (float)d + eps);
    }
    __syncthreads();
    const float inv_std = smem_var[0];

    for (int i = tid; i < d; i += 256) {
        float v = (__bfloat162float(xr[i]) - mean) * inv_std;
        v = v * __bfloat162float(weight[i]) + __bfloat162float(bias[i]);
        yr[i] = __float2bfloat16_rn(v);
    }
}

// 2. In-place optional bias add + optional activation + optional zero-padding on cols [valid_n..stride_n].
// y: [rows, stride_n] BF16; bias: [valid_n] BF16 (nullable).
// act_mode: 0 = none, 1 = gelu_exact, 2 = gelu_pytorch_tanh.
// Launch: grid((rows * stride_n + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_vision_bias_act_pad_bf16(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int32_t rows,
    int32_t valid_n,
    int32_t stride_n,
    int32_t act_mode
) {
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t total = (size_t)rows * (size_t)stride_n;
    if (idx >= total) return;
    const int col = (int)(idx % (size_t)stride_n);
    if (col >= valid_n) {
        y[idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    float v = __bfloat162float(y[idx]);
    if (bias != nullptr) {
        v += __bfloat162float(bias[col]);
    }
    if (act_mode == 1) {
        v = m3tis_vis::gelu_exact(v);
    } else if (act_mode == 2) {
        v = m3tis_vis::gelu_pytorch_tanh(v);
    }
    y[idx] = __float2bfloat16_rn(v);
}

// 3. Residual add in-place: x[i] = bf16(f32(x[i]) + f32(sub[i])).
__global__ void m3tis_vision_residual_add_bf16(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ sub,
    int32_t count
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(sub[i]));
}

// 4. LayerScale residual add in-place: x[r, c] = bf16(f32(x[r, c]) + f32(gamma[c]) * f32(sub[r, c])).
__global__ void m3tis_vision_layerscale_add_bf16(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ gamma,
    int32_t rows,
    int32_t d
) {
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t total = (size_t)rows * (size_t)d;
    if (idx >= total) return;
    const int c = (int)(idx % (size_t)d);
    const float xv = __bfloat162float(x[idx]);
    const float sv = __bfloat162float(sub[idx]);
    const float gv = __bfloat162float(gamma[c]);
    x[idx] = __float2bfloat16_rn(xv + gv * sv);
}

// 5. 4-tap bilinear learned position embedding gather + add to `hidden` in-place.
// hidden: [rows, D] BF16; pos_table: [num_pos, D] BF16; idx4: [rows, 4] i32; wt4: [rows, 4] f32.
// Rows with idx4[r * 4] < 0 are skipped (e.g. CLS token rows).
// Launch: grid((rows * D + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_vision_pos_embed_bilinear_add_bf16(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ pos_table,
    const int32_t* __restrict__ idx4,
    const float* __restrict__ wt4,
    int32_t rows,
    int32_t d
) {
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t total = (size_t)rows * (size_t)d;
    if (idx >= total) return;
    const int r = (int)(idx / (size_t)d);
    const int c = (int)(idx % (size_t)d);
    const int i0 = idx4[r * 4 + 0];
    if (i0 < 0) return;
    const int i1 = idx4[r * 4 + 1];
    const int i2 = idx4[r * 4 + 2];
    const int i3 = idx4[r * 4 + 3];
    const float w0 = wt4[r * 4 + 0];
    const float w1 = wt4[r * 4 + 1];
    const float w2 = wt4[r * 4 + 2];
    const float w3 = wt4[r * 4 + 3];
    float pe = w0 * __bfloat162float(pos_table[(size_t)i0 * d + c])
             + w1 * __bfloat162float(pos_table[(size_t)i1 * d + c])
             + w2 * __bfloat162float(pos_table[(size_t)i2 * d + c])
             + w3 * __bfloat162float(pos_table[(size_t)i3 * d + c]);
    // Match PyTorch `hidden + pos_embeds.to(hidden.dtype)`: round `pe` to BF16 before add!
    float pe_bf16 = __bfloat162float(__float2bfloat16_rn(pe));
    hidden[idx] = __float2bfloat16_rn(__bfloat162float(hidden[idx]) + pe_bf16);
}

// 6. Qwen3.5 / Qwen3.8 fused QKV bias + unpack + 2D axial Vision RoPE (`(H, W)` order, `rotate_half`).
// qkv: [rows, 3 * D] BF16 (row layout: Q[0..D], K[D..2D], V[2D..3D] where D = nh * hd).
// qkv_bias: [3 * D] BF16 (nullable).
// pos_hw: [rows, 2] i32 = (h, w) 0-indexed coordinates.
// q_out, k_out, v_out: [rows, nh, hd] BF16.
// Requires hd <= 128 and hd % 4 == 0 (Qwen3.5 uses hd = 72).
// Launch: grid(rows, nh, 1), block(hd, 1, 1)
__global__ void m3tis_vision_qkv_rope_qwen_bf16(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qkv_bias,
    const int32_t* __restrict__ pos_hw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int32_t rows,
    int32_t nh,
    int32_t hd,
    float theta
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (r >= rows || h >= nh || d >= hd) return;

    const int dim = nh * hd;
    const int head_col = h * hd + d;
    const size_t row_qkv = (size_t)r * (size_t)(3 * dim);
    const size_t dst = ((size_t)r * nh + h) * hd + d;

    float qv = __bfloat162float(qkv[row_qkv + head_col]);
    float kv = __bfloat162float(qkv[row_qkv + dim + head_col]);
    float vv = __bfloat162float(qkv[row_qkv + 2 * dim + head_col]);
    if (qkv_bias != nullptr) {
        qv = __bfloat162float(__float2bfloat16_rn(qv + __bfloat162float(qkv_bias[head_col])));
        kv = __bfloat162float(__float2bfloat16_rn(kv + __bfloat162float(qkv_bias[dim + head_col])));
        vv = __bfloat162float(__float2bfloat16_rn(vv + __bfloat162float(qkv_bias[2 * dim + head_col])));
    }
    v_out[dst] = __float2bfloat16_rn(vv);

    __shared__ float q_sh[128];
    __shared__ float k_sh[128];
    q_sh[d] = qv;
    k_sh[d] = kv;
    __syncthreads();

    const int half = hd >> 1;    // 36 for hd=72
    const int qtr = hd >> 2;     // 18 for hd=72
    const int idx_half = (d < half) ? d : (d - half);
    const int axis = (idx_half < qtr) ? 0 : 1; // 0 = H, 1 = W
    const int k_freq = (idx_half < qtr) ? idx_half : (idx_half - qtr);
    const float inv_freq = exp2f(-2.0f * (float)k_freq * (1.0f / (float)half) * log2f(theta));
    const float coord = (float)pos_hw[r * 2 + axis];
    float s, c;
    sincosf(coord * inv_freq, &s, &c);

    float q_rot, k_rot;
    if (d < half) {
        q_rot = q_sh[d] * c - q_sh[d + half] * s;
        k_rot = k_sh[d] * c - k_sh[d + half] * s;
    } else {
        q_rot = q_sh[d] * c + q_sh[d - half] * s;
        k_rot = k_sh[d] * c + k_sh[d - half] * s;
    }
    q_out[dst] = __float2bfloat16_rn(q_rot);
    k_out[dst] = __float2bfloat16_rn(k_rot);
}

// 7. Inkling-2 in-place 2D axial Vision RoPE on Q & K (`(W, H)` axis order, `rotate_pairwise`).
// q, k: [rows, nh, hd] BF16 (in-place).
// pos_hw: [rows, 2] i32 = (row, col), where CLS = (0, 0) and patches are 1-indexed.
// Requires hd <= 128 and hd % 4 == 0 (Inkling-2 uses hd = 64).
// Launch: grid(rows, nh, 1), block(hd / 2, 1, 1) (each thread rotates one adjacent pair (2p, 2p+1)).
__global__ void m3tis_vision_rope_inkling2_bf16(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const int32_t* __restrict__ pos_hw,
    int32_t rows,
    int32_t nh,
    int32_t hd,
    float theta
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int p = threadIdx.x; // pair index 0 .. hd/2 - 1
    const int half = hd >> 1;  // 32 for hd=64
    const int qtr = hd >> 2;   // 16 for hd=64
    if (r >= rows || h >= nh || p >= half) return;

    // Pairs 0..qtr use W (pos_hw[r*2 + 1]); pairs qtr..half use H (pos_hw[r*2 + 0])!
    const int axis = (p < qtr) ? 1 : 0;
    const int k_freq = (p < qtr) ? p : (p - qtr);
    const float inv_freq = exp2f(-2.0f * (float)k_freq * (1.0f / (float)half) * log2f(theta));
    const float coord = (float)pos_hw[r * 2 + axis];
    float s, c;
    sincosf(coord * inv_freq, &s, &c);

    const size_t base = ((size_t)r * nh + h) * hd + (size_t)(2 * p);
    const float q0 = __bfloat162float(q[base]);
    const float q1 = __bfloat162float(q[base + 1]);
    q[base]     = __float2bfloat16_rn(q0 * c - q1 * s);
    q[base + 1] = __float2bfloat16_rn(q0 * s + q1 * c);

    const float k0 = __bfloat162float(k[base]);
    const float k1 = __bfloat162float(k[base + 1]);
    k[base]     = __float2bfloat16_rn(k0 * c - k1 * s);
    k[base + 1] = __float2bfloat16_rn(k0 * s + k1 * c);
}

// 8. Tiled Flash-style Online-Softmax Bidirectional Multi-Head Attention (head_dim <= 128).
// q, k, v, out: [N_total, nh, hd] BF16; operates over segment [seg_start .. seg_start + seg_len).
// 4 warps/CTA = 4 query rows per CTA; tiles KV in blocks of 32 in 16 KiB shared memory.
// Launch: grid((seg_len + 3) / 4, nh, 1), block(32, 4, 1)
__global__ void __launch_bounds__(128) m3tis_vision_attn_bidir_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int32_t seg_start,
    int32_t seg_len,
    int32_t nh,
    int32_t hd,
    float scale
) {
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..3
    const int tid = warp * 32 + lane;
    const int h = blockIdx.y;
    const int qr_rel = blockIdx.x * 4 + warp;
    const bool active_q = (qr_rel < seg_len) && (h < nh);

    const size_t row_stride = (size_t)nh * (size_t)hd;
    const size_t head_off = (size_t)h * (size_t)hd;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_q) {
        const __nv_bfloat16* qp = q + (size_t)(seg_start + qr_rel) * row_stride + head_off;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            if (d < hd) {
                q_reg[i] = __bfloat162float(qp[d]) * scale;
            }
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ __nv_bfloat16 k_sh[32][128];
    __shared__ __nv_bfloat16 v_sh[32][128];

    for (int tile_k = 0; tile_k < seg_len; tile_k += 32) {
        const int tile_end = (tile_k + 32 < seg_len) ? 32 : (seg_len - tile_k);

        // Cooperatively load up to 32 K and V rows into shared memory (4 threads per KV row).
        const int kv_row = tid >> 2; // 0..31
        const int kv_sub = tid & 3;  // 0..3
        if (kv_row < tile_end) {
            const size_t src = (size_t)(seg_start + tile_k + kv_row) * row_stride + head_off;
            for (int d = kv_sub; d < hd; d += 4) {
                k_sh[kv_row][d] = k[src + d];
                v_sh[kv_row][d] = v[src + d];
            }
        }
        __syncthreads();

        if (active_q) {
            for (int t = 0; t < tile_end; ++t) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d = lane + i * 32;
                    if (d < hd) {
                        dot += q_reg[i] * __bfloat162float(k_sh[t][d]);
                    }
                }
                const float score = m3tis_vis::warp_allreduce_sum(dot);
                const float m_new = fmaxf(m_max, score);
                const float alpha = expf(m_max - m_new);
                const float p = expf(score - m_new);
                l_sum = l_sum * alpha + p;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d = lane + i * 32;
                    if (d < hd) {
                        o_acc[i] = o_acc[i] * alpha + p * __bfloat162float(v_sh[t][d]);
                    }
                }
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (active_q) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* op = out + (size_t)(seg_start + qr_rel) * row_stride + head_off;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            if (d < hd) {
                op[d] = __float2bfloat16_rn(o_acc[i] * inv_l);
            }
        }
    }
}

// 9. Convert FP16 array -> BF16 array (for F16 vision weights/biases on mixed EXL3 checkpoints).
__global__ void m3tis_vision_f16_to_bf16(
    const __half* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t count
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    dst[i] = __float2bfloat16_rn(__half2float(src[i]));
}

// 10. Copy [rows, src_k] BF16 -> [rows, dst_k] BF16 with zero-padding on [src_k..dst_k].
__global__ void m3tis_vision_pad_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t rows,
    int32_t src_k,
    int32_t dst_k
) {
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t total = (size_t)rows * (size_t)dst_k;
    if (idx >= total) return;
    const int r = (int)(idx / (size_t)dst_k);
    const int c = (int)(idx % (size_t)dst_k);
    if (c < src_k) {
        dst[idx] = src[(size_t)r * (size_t)src_k + c];
    } else {
        dst[idx] = __float2bfloat16_rn(0.0f);
    }
}

} // extern "C"
