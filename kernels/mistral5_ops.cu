// Mistral 5 (NemoChonk Nano 95B & Flash 422B) Ampere/SM86 CUDA kernels.
// Compiled with --ftz=false to preserve exact IEEE FP32 subnormals, UE8M0 FP8 scaling,
// GDP softplus/exp log-decay, and clamped squared-ReLU rounding.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cub/block/block_radix_sort.cuh>
#include <math_constants.h>
#include <stdint.h>

using bf = __nv_bfloat16;
using byte = uint8_t;
#define KERNEL extern "C" __global__ void
namespace wmma = nvcuda::wmma;

// =================================================================================================
// Common math & warp/block reductions
// =================================================================================================

static __device__ __forceinline__ float warp_sum(float x) {
    for (int bit = 16; bit; bit >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, bit);
    return x;
}

static __device__ __forceinline__ float warp_max(float x) {
    for (int bit = 16; bit; bit >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, bit));
    return x;
}

static __device__ __forceinline__ float block_sum(float x) {
    __shared__ float partial[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    x = warp_sum(x);
    if (lane == 0)
        partial[warp] = x;
    __syncthreads();
    int nwarps = blockDim.x >> 5;
    float sum = warp_sum(lane < nwarps ? partial[lane] : 0.0f);
    __syncthreads();
    return sum;
}

static __device__ __forceinline__ float block_max(float x) {
    __shared__ float partial[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    x = warp_max(x);
    if (lane == 0)
        partial[warp] = x;
    __syncthreads();
    int nwarps = blockDim.x >> 5;
    float mx = warp_max(lane < nwarps ? partial[lane] : -CUDART_INF_F);
    __syncthreads();
    return mx;
}

static __device__ __forceinline__ float sigmoidf_exact(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

static __device__ __forceinline__ float siluf(float x) {
    return x * sigmoidf_exact(x);
}

static __device__ __forceinline__ float softplusf_exact(float x) {
    return x <= 20.0f ? logf(1.0f + expf(x)) : x;
}

static __device__ __forceinline__ bf clamped_relu2_bf16_val(float x, float clamp_scale) {
    float c = clamp_scale * tanhf(x / clamp_scale);
    float cb = float(bf(c));
    float r = fmaxf(0.0f, cb);
    return bf(r * r);
}

// =================================================================================================
// IEEE FP8 E4M3FN (exact RTNE on SM86) & UE8M0 upward power-of-two scaling
// =================================================================================================

static __device__ __forceinline__ float fp8_e4m3_to_float(unsigned b) {
    unsigned mag = b & 127u;
    if (mag == 127u)
        return 0.0f;
    float x = mag < 8u ? float(mag) * (1.0f / 512.0f) : __uint_as_float((mag << 20) + (120u << 23));
    return (b & 128u) ? -x : x;
}

static __device__ __forceinline__ byte float_to_fp8_e4m3(float x) {
    if (isnan(x))
        return byte(0x7Fu);
    unsigned bits = __float_as_uint(x);
    unsigned sign = (bits >> 24) & 0x80u;
    float ax = fminf(fabsf(x), 448.0f);
    if (ax < 0.015625f) { // < 2^-6: subnormal (step 2^-9 = 1/512)
        int m = __float2int_rn(ax * 512.0f);
        if (m >= 8)
            return byte(sign | 0x08u);
        return byte(sign | unsigned(m));
    }
    unsigned u = __float_as_uint(ax);
    int exp_unbiased = int((u >> 23) & 0xFFu) - 127; // [-6..8]
    unsigned mant23 = u & 0x7FFFFFu;
    unsigned m3 = mant23 >> 20;
    unsigned rem = mant23 & 0xFFFFFu;
    unsigned round_up = (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) ? 1u : 0u;
    unsigned e4 = unsigned(exp_unbiased + 7);
    m3 += round_up;
    if (m3 == 8u) {
        m3 = 0u;
        e4 += 1u;
    }
    unsigned mag = (e4 << 3) | m3;
    if (mag > 0x7Eu)
        mag = 0x7Eu;
    return byte(sign | mag);
}

static __device__ __forceinline__ float ue8m0_scale_from_amax(float amax, float amax_floor) {
    amax = fmaxf(amax, amax_floor);
    float scale = amax * (1.0f / 448.0f);
    unsigned bits = (__float_as_uint(scale) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// =================================================================================================
// 1. Wide Residual Streams (S = 3, BF16) + Norms + Elementwise
// =================================================================================================

KERNEL m3tis_m5_wide_init(const bf *emb, bf *streams, int t_count, int d, int num_streams) {
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    int t = blockIdx.x;
    if (t >= t_count || i >= d)
        return;
    bf v = emb[size_t(t) * d + i];
    bf *dst = streams + size_t(t) * num_streams * d + i;
    for (int s = 0; s < num_streams; ++s)
        dst[size_t(s) * d] = v;
}

KERNEL m3tis_m5_wide_read_norm(const bf *streams, const float *read_logit, const bf *norm_w,
                               bf *out, int d, int num_streams, float eps) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const bf *row = streams + size_t(t) * num_streams * d;
    bf *dst = out + size_t(t) * d;

    float factors[4];
    for (int s = 0; s < num_streams; ++s)
        factors[s] = float(bf(sigmoidf_exact(read_logit[s])));

    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < num_streams; ++s)
            mix = fmaf(factors[s], float(row[size_t(s) * d + i]), mix);
        bf mb = bf(mix);
        dst[i] = mb;
        float mf = float(mb);
        ss += mf * mf;
    }
    float inv = rsqrtf(__fdiv_rn(block_sum(ss), float(d)) + eps);
    for (int i = tid; i < d; i += blockDim.x)
        dst[i] = bf(float(dst[i]) * inv * float(norm_w[i]));
}

KERNEL m3tis_m5_wide_read2_norm(const bf *streams, const float *read_logit1, const bf *norm_w1,
                                bf *out1, const float *read_logit2, const bf *norm_w2, bf *out2,
                                int d, int num_streams, float eps) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const bf *row = streams + size_t(t) * num_streams * d;
    bf *dst1 = out1 + size_t(t) * d;
    bf *dst2 = out2 + size_t(t) * d;

    float f1[4], f2[4];
    for (int s = 0; s < num_streams; ++s) {
        f1[s] = float(bf(sigmoidf_exact(read_logit1[s])));
        f2[s] = float(bf(sigmoidf_exact(read_logit2[s])));
    }

    float ss1 = 0.0f, ss2 = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        float m1 = 0.0f, m2 = 0.0f;
        for (int s = 0; s < num_streams; ++s) {
            float x = float(row[size_t(s) * d + i]);
            m1 = fmaf(f1[s], x, m1);
            m2 = fmaf(f2[s], x, m2);
        }
        bf b1 = bf(m1), b2 = bf(m2);
        dst1[i] = b1;
        dst2[i] = b2;
        float v1 = float(b1), v2 = float(b2);
        ss1 += v1 * v1;
        ss2 += v2 * v2;
    }
    float inv1 = rsqrtf(__fdiv_rn(block_sum(ss1), float(d)) + eps);
    float inv2 = rsqrtf(__fdiv_rn(block_sum(ss2), float(d)) + eps);
    for (int i = tid; i < d; i += blockDim.x) {
        dst1[i] = bf(float(dst1[i]) * inv1 * float(norm_w1[i]));
        dst2[i] = bf(float(dst2[i]) * inv2 * float(norm_w2[i]));
    }
}

KERNEL m3tis_m5_wide_write(bf *streams, const bf *update, const bf *extra_update,
                           const float *write_logit, const float *retention_logit, int t_count,
                           int d, int num_streams, float max_forget) {
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    int t = blockIdx.x;
    if (t >= t_count || i >= d)
        return;
    float u = float(update[size_t(t) * d + i]);
    if (extra_update)
        u += float(extra_update[size_t(t) * d + i]);
    bf *row = streams + size_t(t) * num_streams * d + i;
    for (int s = 0; s < num_streams; ++s) {
        float w = sigmoidf_exact(write_logit[s]) * 2.0f;
        float ret = fmaf(sigmoidf_exact(-retention_logit[s]), -max_forget, 1.0f);
        float x = float(row[size_t(s) * d]);
        row[size_t(s) * d] = bf(fmaf(u, w, x * ret));
    }
}

KERNEL m3tis_m5_clamped_relu2_bf16(const bf *in, bf *out, int n, float clamp_scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = clamped_relu2_bf16_val(float(in[i]), clamp_scale);
}

KERNEL m3tis_m5_add_bf16(const bf *a, const bf *b, bf *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = bf(float(a[i]) + float(b[i]));
}

KERNEL m3tis_m5_layernorm_bf16(const bf *x, const bf *w, const bf *b, bf *out, int d, float eps) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const bf *src = x + size_t(t) * d;
    bf *dst = out + size_t(t) * d;

    float sum = 0.0f;
    for (int i = tid; i < d; i += blockDim.x)
        sum += float(src[i]);
    float mean = __fdiv_rn(block_sum(sum), float(d));

    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        float diff = float(src[i]) - mean;
        ss += diff * diff;
    }
    float inv = rsqrtf(__fdiv_rn(block_sum(ss), float(d)) + eps);
    for (int i = tid; i < d; i += blockDim.x) {
        float v = (float(src[i]) - mean) * inv * float(w[i]) + float(b[i]);
        dst[i] = bf(v);
    }
}

KERNEL m3tis_m5_mtp_concat_norm(const bf *emb, const bf *h, const bf *norm_e, const bf *norm_h,
                                bf *out_2d, int d, float eps) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const bf *se = emb + size_t(t) * d;
    const bf *sh = h + size_t(t) * d;
    bf *dst = out_2d + size_t(t) * 2 * d;

    float sse = 0.0f, ssh = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        float ve = float(se[i]);
        float vh = float(sh[i]);
        sse += ve * ve;
        ssh += vh * vh;
    }
    float inve = rsqrtf(__fdiv_rn(block_sum(sse), float(d)) + eps);
    float invh = rsqrtf(__fdiv_rn(block_sum(ssh), float(d)) + eps);
    for (int i = tid; i < d; i += blockDim.x) {
        dst[i] = bf(float(se[i]) * inve * float(norm_e[i]));
        dst[d + i] = bf(float(sh[i]) * invh * float(norm_h[i]));
    }
}

KERNEL m3tis_m5_add_rmsnorm_bf16(bf *residual, const bf *delta, const bf *norm_w, bf *out, int d,
                                 float eps) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    bf *res = residual + size_t(t) * d;
    const bf *del = delta + size_t(t) * d;
    bf *dst = out + size_t(t) * d;

    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        bf v = bf(float(res[i]) + float(del[i]));
        res[i] = v;
        float vf = float(v);
        ss += vf * vf;
    }
    float inv = rsqrtf(__fdiv_rn(block_sum(ss), float(d)) + eps);
    for (int i = tid; i < d; i += blockDim.x)
        dst[i] = bf(float(res[i]) * inv * float(norm_w[i]));
}

// =================================================================================================
// 2. Mistral 5 Router (NORMALIZED_SIGMOID, score OR logit bias space) & 2-Matrix MXFP4 MoE
// =================================================================================================

static __device__ __forceinline__ int64_t router_rank_key(float val, int e, int num_experts) {
    if (isnan(val))
        val = CUDART_INF_F;
    int bits = __float_as_int(val);
    int ordered = bits < 0 ? (bits ^ 0x7FFFFFFF) : bits;
    return (int64_t(ordered) << 32) | int64_t(num_experts - 1 - e);
}

KERNEL m3tis_m5_router_topk(const float *logits, const float *bias, int *topk_ids,
                            float *topk_weights, int num_experts, int topk, float routed_scale,
                            int bias_on_logits) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const float *row = logits + size_t(t) * num_experts;

    __shared__ int64_t keys[1024];
    __shared__ float scores[1024];
    for (int e = tid; e < num_experts; e += blockDim.x) {
        float b = bias ? bias[e] : 0.0f;
        if (b == -CUDART_INF_F) {
            scores[e] = 0.0f;
            keys[e] = INT64_MIN + 1;
        } else {
            float l = row[e];
            float s = sigmoidf_exact(l);
            float k = bias_on_logits ? (l + b) : (s + b);
            scores[e] = s;
            keys[e] = router_rank_key(k, e, num_experts);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int *out_ids = topk_ids + size_t(t) * topk;
        float *out_w = topk_weights + size_t(t) * topk;
        float sum_s = 0.0f;
        for (int k = 0; k < topk; ++k) {
            int best_e = 0;
            int64_t best_k = keys[0];
            for (int e = 1; e < num_experts; ++e) {
                if (keys[e] > best_k) {
                    best_k = keys[e];
                    best_e = e;
                }
            }
            keys[best_e] = INT64_MIN;
            out_ids[k] = best_e;
            float s = scores[best_e];
            out_w[k] = s;
            sum_s += s;
        }
        float inv = sum_s > 0.0f ? (routed_scale / sum_s) : 0.0f;
        for (int k = 0; k < topk; ++k)
            out_w[k] *= inv;
    }
}

// `m3tis_m5_router_topk` with every thread scanning, for `num_experts <= 1024` and
// `topk <= min(32, num_experts)`. Picks, order and weight bits match the serial kernel.
// A masked expert keeps a unique key below every live key, so when fewer than `topk` experts are
// live, the masked picks still go to one thread each, lowest index first.
// grid = (T, 1, 1), block = 256.
KERNEL m3tis_m5_router_topk_par(const float *logits, const float *bias, int *topk_ids,
                                float *topk_weights, int num_experts, int topk, float routed_scale,
                                int bias_on_logits) {
    constexpr int M = 4;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const float *row = logits + size_t(t) * num_experts;
    int *out_ids = topk_ids + size_t(t) * topk;
    float *out_w = topk_weights + size_t(t) * topk;

    int64_t key[M];
    float score[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int e = tid + m * 256;
        key[m] = INT64_MIN;
        score[m] = 0.0f;
        if (e >= num_experts)
            continue;
        const float b = bias ? bias[e] : 0.0f;
        if (b == -CUDART_INF_F) {
            key[m] = INT64_MIN + (num_experts - e);
        } else {
            const float l = row[e];
            const float s = sigmoidf_exact(l);
            score[m] = s;
            key[m] = router_rank_key(bias_on_logits ? (l + b) : (s + b), e, num_experts);
        }
    }

    __shared__ int64_t warp_best[8];
    __shared__ int64_t block_best;
    __shared__ float picked[32];
    for (int k = 0; k < topk; ++k) {
        int64_t best = key[0];
#pragma unroll
        for (int m = 1; m < M; ++m)
            best = key[m] > best ? key[m] : best;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const int64_t other = __shfl_xor_sync(~0u, best, o);
            best = other > best ? other : best;
        }
        if (lane == 0)
            warp_best[tid >> 5] = best;
        __syncthreads();
        if (tid < 32) {
            best = tid < 8 ? warp_best[tid] : INT64_MIN;
#pragma unroll
            for (int o = 4; o; o >>= 1) {
                const int64_t other = __shfl_xor_sync(~0u, best, o);
                best = other > best ? other : best;
            }
            if (tid == 0)
                block_best = best;
        }
        __syncthreads();
        best = block_best;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            // Keys are unique, so exactly one thread owns the pick.
            if (key[m] == best && tid + m * 256 < num_experts) {
                out_ids[k] = tid + m * 256;
                picked[k] = score[m];
                key[m] = INT64_MIN;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_s = 0.0f;
        for (int k = 0; k < topk; ++k)
            sum_s += picked[k];
        const float inv = sum_s > 0.0f ? (routed_scale / sum_s) : 0.0f;
        for (int k = 0; k < topk; ++k)
            out_w[k] = picked[k] * inv;
    }
}

static __device__ __forceinline__ uint32_t m5_lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Pure-register FP4 E2M1 -> 2 x half2 (4 values) via PRMT + LOP3.LUT (0 SMEM, 0 __constant__).
// High bytes of exact FP16 E2M1 magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
static __device__ __forceinline__ void m5_e2m1_unpack4_half2(uint32_t nib4, __half2 &h01,
                                                             __half2 &h23) {
    const uint32_t mag4 = __byte_perm(0x3E3C3800u, 0x46444240u, nib4 & 0x7777u);
    uint32_t u01 = __byte_perm(mag4, 0u, 0x1404u);
    uint32_t u23 = __byte_perm(mag4, 0u, 0x3424u);
    u01 = m5_lop3_ea(nib4 << 12, 0x00008000u, u01);
    u01 = m5_lop3_ea(nib4 << 24, 0x80000000u, u01);
    u23 = m5_lop3_ea(nib4 << 4, 0x00008000u, u23);
    u23 = m5_lop3_ea(nib4 << 16, 0x80000000u, u23);
    h01 = *reinterpret_cast<const __half2 *>(&u01);
    h23 = *reinterpret_cast<const __half2 *>(&u23);
}

static __device__ __forceinline__ uint4 m5_e2m1_unpack8_bf16x8(uint32_t packed, float sc) {
    __half2 h0, h1, h2, h3;
    m5_e2m1_unpack4_half2(packed, h0, h1);
    m5_e2m1_unpack4_half2(packed >> 16, h2, h3);
    float2 p0 = __half22float2(h0);
    float2 p1 = __half22float2(h1);
    float2 p2 = __half22float2(h2);
    float2 p3 = __half22float2(h3);
    __nv_bfloat162 b0 = __floats2bfloat162_rn(p0.x * sc, p0.y * sc);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(p1.x * sc, p1.y * sc);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(p2.x * sc, p2.y * sc);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(p3.x * sc, p3.y * sc);
    return make_uint4(
        *reinterpret_cast<const uint32_t *>(&b0),
        *reinterpret_cast<const uint32_t *>(&b1),
        *reinterpret_cast<const uint32_t *>(&b2),
        *reinterpret_cast<const uint32_t *>(&b3)
    );
}

// FP32 dot of 8 BF16 inputs with 8 packed E2M1 weights, before the block scale.
static __device__ __forceinline__ float m5_mx_chunk(uint4 v, uint32_t packed) {
    __half2 h0, h1, h2, h3;
    m5_e2m1_unpack4_half2(packed, h0, h1);
    m5_e2m1_unpack4_half2(packed >> 16, h2, h3);
    float2 p0 = __half22float2(h0);
    float2 p1 = __half22float2(h1);
    float2 p2 = __half22float2(h2);
    float2 p3 = __half22float2(h3);
    float chunk = __uint_as_float(v.x << 16) * p0.x;
    chunk = fmaf(__uint_as_float(v.x & 0xffff0000u), p0.y, chunk);
    chunk = fmaf(__uint_as_float(v.y << 16), p1.x, chunk);
    chunk = fmaf(__uint_as_float(v.y & 0xffff0000u), p1.y, chunk);
    chunk = fmaf(__uint_as_float(v.z << 16), p2.x, chunk);
    chunk = fmaf(__uint_as_float(v.z & 0xffff0000u), p2.y, chunk);
    chunk = fmaf(__uint_as_float(v.w << 16), p3.x, chunk);
    return fmaf(__uint_as_float(v.w & 0xffff0000u), p3.y, chunk);
}

static __device__ __forceinline__ float m5_mx_dot(const bf *x, const byte *w, int n, int k, int row) {
    float sum = 0.0f;
    const byte *w_row = w + (size_t(row) * k >> 1);
    const byte *s_row = w + size_t(n) * (k >> 1) + size_t(row) * (k >> 5);
    for (int col = (threadIdx.x & 31) * 8; col < k; col += 256) {
        uint4 v = *reinterpret_cast<const uint4 *>(x + col);
        uint32_t packed = *reinterpret_cast<const uint32_t *>(w_row + (col >> 1));
        sum = fmaf(m5_mx_chunk(v, packed), __uint_as_float(unsigned(s_row[col >> 5]) << 23), sum);
    }
    return warp_sum(sum);
}

// Same per-lane FP32 order as `m5_mx_dot`, so the same bits. Loads for two strides are issued
// before the first is used, which hides one of the two load latencies.
static __device__ __forceinline__ float m5_mx_dot_x2(const bf *x, const byte *w, int n, int k,
                                                     int row) {
    float sum = 0.0f;
    const byte *w_row = w + (size_t(row) * k >> 1);
    const byte *s_row = w + size_t(n) * (k >> 1) + size_t(row) * (k >> 5);
    int col = (threadIdx.x & 31) * 8;
    for (const int paired = k & ~511; col < paired; col += 512) {
        uint4 v0 = *reinterpret_cast<const uint4 *>(x + col);
        uint32_t w0 = *reinterpret_cast<const uint32_t *>(w_row + (col >> 1));
        unsigned s0 = s_row[col >> 5];
        uint4 v1 = *reinterpret_cast<const uint4 *>(x + col + 256);
        uint32_t w1 = *reinterpret_cast<const uint32_t *>(w_row + ((col + 256) >> 1));
        unsigned s1 = s_row[(col + 256) >> 5];
        sum = fmaf(m5_mx_chunk(v0, w0), __uint_as_float(s0 << 23), sum);
        sum = fmaf(m5_mx_chunk(v1, w1), __uint_as_float(s1 << 23), sum);
    }
    for (; col < k; col += 256) {
        uint4 v = *reinterpret_cast<const uint4 *>(x + col);
        uint32_t packed = *reinterpret_cast<const uint32_t *>(w_row + (col >> 1));
        sum = fmaf(m5_mx_chunk(v, packed), __uint_as_float(unsigned(s_row[col >> 5]) << 23), sum);
    }
    return warp_sum(sum);
}

static __device__ __forceinline__ size_t m5_slot_offset(int slot, int hot_slots, size_t hot_stride,
                                                        size_t cold_stride) {
    if (slot < hot_slots)
        return size_t(slot) * hot_stride;
    return size_t(hot_slots) * hot_stride + size_t(slot - hot_slots) * cold_stride;
}

// Decode / small-batch W1 (split into [w1_lo, w1_hi] in M3TISPK4 slots) + fused clamped_relu2.
// Supports per-route variable pruned `half_ns[route]` (multiple of 16, `<= max_half_n`) and split
// hot/cold VRAM slabs (`hot_slots`, `hot_stride`, `cold_stride`).
// grid = (max_half_n / 4, routes, 2), block = 128.
KERNEL m3tis_m5_mxfp4_w1_act(const bf *x, const byte *w1_lo, const byte *w1_hi, const int *slots,
                             const int *route_half_ns, bf *mid, int max_half_n, int k, int topk,
                             int capacity, int hot_slots, size_t hot_stride, size_t cold_stride,
                             float clamp_scale) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int route = blockIdx.y;
    int half = blockIdx.z;
    int e_half_n = route_half_ns[route];
    if (e_half_n <= 0 || e_half_n > max_half_n || row >= e_half_n)
        return;
    int slot = slots[route];
    bf y = bf(0.0f);
    if (unsigned(slot) < unsigned(capacity)) {
        const byte *slab = (half == 0 ? w1_lo : w1_hi) +
                           m5_slot_offset(slot, hot_slots, hot_stride, cold_stride);
        const bf *xin = x + size_t(route / topk) * k;
        float dot = m5_mx_dot(xin, slab, e_half_n, k, row);
        y = clamped_relu2_bf16_val(dot, clamp_scale);
    }
    if ((threadIdx.x & 31) == 0)
        mid[size_t(route) * (2 * max_half_n) + half * e_half_n + row] = y;
}

// Decode / small-batch W2 weighted reduce across topk experts.
// Supports per-route variable pruned `2 * route_half_ns[route]` (multiple of 32, `<= max_k`)
// and split hot/cold VRAM slabs.
// grid = (n / 4, T, 1), block = 128.
KERNEL m3tis_m5_mxfp4_w2_reduce(const bf *mid, const byte *w2, const int *slots,
                                const int *route_half_ns, const float *weights, bf *out, int n,
                                int max_k, int topk, int capacity, int hot_slots,
                                size_t hot_stride, size_t cold_stride) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int token = blockIdx.y;
    if (row >= n)
        return;
    float sum = 0.0f;
    for (int j = 0; j < topk; ++j) {
        size_t route = size_t(token) * topk + j;
        int slot = slots[route];
        int e_k = 2 * route_half_ns[route];
        if (unsigned(slot) < unsigned(capacity) && e_k > 0 && e_k <= max_k) {
            const byte *slab = w2 + m5_slot_offset(slot, hot_slots, hot_stride, cold_stride);
            sum += weights[route] *
                   m5_mx_dot(mid + size_t(route) * max_k, slab, n, e_k, row);
        }
    }
    if ((threadIdx.x & 31) == 0)
        out[size_t(token) * n + row] = bf(sum);
}

// Masked W1 + Clamped-ReLU^2 for multi-wave exclusive decode: skips routes where
// `slot` is outside `[0, capacity)` so previously computed waves in `mid` stay intact.
// grid = (max_half_n / 4, routes, 2), block = 128.
KERNEL m3tis_m5_mxfp4_w1_act_masked(const bf *x, const byte *w1_lo, const byte *w1_hi,
                                    const int *slots, const int *route_half_ns, bf *mid,
                                    int max_half_n, int k, int topk, int capacity, int hot_slots,
                                    size_t hot_stride, size_t cold_stride, float clamp_scale) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int route = blockIdx.y;
    int half = blockIdx.z;
    int e_half_n = route_half_ns[route];
    if (e_half_n <= 0 || e_half_n > max_half_n || row >= e_half_n)
        return;
    int slot = slots[route];
    if (unsigned(slot) >= unsigned(capacity))
        return;
    const byte *slab = (half == 0 ? w1_lo : w1_hi) +
                       m5_slot_offset(slot, hot_slots, hot_stride, cold_stride);
    const bf *xin = x + size_t(route / topk) * k;
    float dot = m5_mx_dot(xin, slab, e_half_n, k, row);
    bf y = clamped_relu2_bf16_val(dot, clamp_scale);
    if ((threadIdx.x & 31) == 0)
        mid[size_t(route) * (2 * max_half_n) + half * e_half_n + row] = y;
}

// Per-route FP32 W2 dot product for multi-wave exclusive decode: preserves the exact
// `m5_mx_dot` value per active route without intermediate BF16 rounding.
// grid = (n / 4, routes, 1), block = 128.
KERNEL m3tis_m5_mxfp4_w2_route_dots(const bf *mid, const byte *w2, const int *slots,
                                    const int *route_half_ns, float *route_dots, int n, int max_k,
                                    int capacity, int hot_slots, size_t hot_stride,
                                    size_t cold_stride) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int route = blockIdx.y;
    if (row >= n)
        return;
    int slot = slots[route];
    int e_k = 2 * route_half_ns[route];
    if (unsigned(slot) >= unsigned(capacity) || e_k <= 0 || e_k > max_k)
        return;
    const byte *slab = w2 + m5_slot_offset(slot, hot_slots, hot_stride, cold_stride);
    float dot = m5_mx_dot(mid + size_t(route) * max_k, slab, n, e_k, row);
    if ((threadIdx.x & 31) == 0)
        route_dots[size_t(route) * n + row] = dot;
}

// `m3tis_m5_mxfp4_w1_act_masked` over live tiles only: no block launches for an idle route or past
// an expert's pruned width. `act[0..nact]` lists the routes in this wave (each with a valid slot
// and `16 <= half_n <= max_half_n`), and `tile0[i]` counts the 4-row tiles before `act[i]`, where a
// route has `half_n / 2` tiles: `half_n / 4` for w1_lo, then as many for w1_hi.
// grid = (total tiles, 1, 1), block = 128.
KERNEL m3tis_m5_mxfp4_w1_act_compact(const bf *x, const byte *w1_lo, const byte *w1_hi,
                                     const int *slots, const int *route_half_ns, const int *act,
                                     const int *tile0, int nact, bf *mid, int max_half_n, int k,
                                     int topk, int hot_slots, size_t hot_stride, size_t cold_stride,
                                     float clamp_scale) {
    const int tile = blockIdx.x;
    int lo = 0, hi = nact;
    while (hi - lo > 1) {
        const int m = (lo + hi) >> 1;
        if (tile0[m] <= tile)
            lo = m;
        else
            hi = m;
    }
    const int route = act[lo];
    const int e_half_n = route_half_ns[route];
    const int full_row = (tile - tile0[lo]) * 4 + (threadIdx.x >> 5);
    const bool upper = full_row >= e_half_n;
    const int row = upper ? full_row - e_half_n : full_row;
    if (row >= e_half_n)
        return;
    const byte *slab = (upper ? w1_hi : w1_lo) +
                       m5_slot_offset(slots[route], hot_slots, hot_stride, cold_stride);
    const float dot = m5_mx_dot_x2(x + size_t(route / topk) * k, slab, e_half_n, k, row);
    const bf y = clamped_relu2_bf16_val(dot, clamp_scale);
    if ((threadIdx.x & 31) == 0)
        mid[size_t(route) * (2 * max_half_n) + full_row] = y;
}

// `m3tis_m5_mxfp4_w2_route_dots` for the routes in `act` only.
// grid = (n / 4, nact, 1), block = 128.
KERNEL m3tis_m5_mxfp4_w2_route_dots_compact(const bf *mid, const byte *w2, const int *slots,
                                            const int *route_half_ns, const int *act,
                                            float *route_dots, int n, int max_k, int hot_slots,
                                            size_t hot_stride, size_t cold_stride) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n)
        return;
    const int route = act[blockIdx.y];
    const byte *slab = w2 + m5_slot_offset(slots[route], hot_slots, hot_stride, cold_stride);
    const float dot =
        m5_mx_dot_x2(mid + size_t(route) * max_k, slab, n, 2 * route_half_ns[route], row);
    if ((threadIdx.x & 31) == 0)
        route_dots[size_t(route) * n + row] = dot;
}

// Exact FP32 route-order reduction matching `m3tis_m5_mxfp4_w2_reduce` bit-for-bit (`0 ULP`).
// grid = ((n + 255) / 256, T, 1), block = 256.
KERNEL m3tis_m5_mxfp4_reduce_route_dots(const float *route_dots, const float *weights, bf *out,
                                        int n, int topk) {
    int row = blockIdx.x * 256 + threadIdx.x;
    int token = blockIdx.y;
    if (row >= n)
        return;
    float sum = 0.0f;
    for (int j = 0; j < topk; ++j) {
        size_t route = size_t(token) * topk + j;
        sum += weights[route] * route_dots[size_t(route) * n + row];
    }
    out[size_t(token) * n + row] = bf(sum);
}

// Grouped WMMA Tensor-Core prefill W1 (handles w1_lo via blockIdx.z==0, w1_hi via blockIdx.z==1).
// Supports per-group variable pruned `group_half_ns[group]` and split hot/cold VRAM slabs.
// grid = (max_half_n / 16, active_groups, 2), block = 32.
KERNEL m3tis_m5_mxfp4_pf_w1_act(const bf *x, const byte *w1_lo, const byte *w1_hi, const int *slots,
                                const int *group_half_ns, const int *offsets, const int *active,
                                const int *tokens, bf *mid, int t_count, int routes,
                                int max_half_n, int k, int capacity, int hot_slots,
                                size_t hot_stride, size_t cold_stride, float clamp_scale) {
    int group = blockIdx.y;
    if (group >= *active)
        return;
    int e_half_n = group_half_ns[group];
    if (e_half_n <= 0 || e_half_n > max_half_n || (e_half_n & 15) != 0 || blockIdx.x * 16 >= e_half_n)
        return;
    int slot = slots[group];
    int beg = offsets[group], end = offsets[group + 1];
    if (beg < 0 || end > routes || beg >= end)
        return;
    int half = blockIdx.z;
    bool hit = unsigned(slot) < unsigned(capacity);
    const byte *w = hit ? ((half == 0 ? w1_lo : w1_hi) +
                           m5_slot_offset(slot, hot_slots, hot_stride, cold_stride))
                        : nullptr;

    __shared__ __align__(32) bf a[256], b[256];
    __shared__ __align__(32) float y[256];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf, wmma::col_major> bf_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;

    const int lane = threadIdx.x;
    const int row = lane >> 1;
    const int col_half = (lane & 1) << 3;
    const int wr = blockIdx.x * 16 + row;
    const byte *w_row = hit ? (w + (size_t(wr) * k >> 1)) : nullptr;
    const byte *s_row = hit ? (w + size_t(e_half_n) * (k >> 1) + size_t(wr) * (k >> 5)) : nullptr;

    int max_full_n = 2 * max_half_n;
    for (size_t m = beg; m < size_t(end); m += 16) {
        wmma::fill_fragment(acc, 0.0f);
        const int tok = (m + row < size_t(end)) ? tokens[m + row] : -1;
        const bool tok_ok = unsigned(tok) < unsigned(t_count);
        const bf *x_row = tok_ok ? (x + size_t(tok) * k) : nullptr;
        for (int kk = 0; hit && kk < k; kk += 16) {
            *reinterpret_cast<uint4 *>(a + row * 16 + col_half) =
                tok_ok ? *reinterpret_cast<const uint4 *>(x_row + kk + col_half)
                       : make_uint4(0u, 0u, 0u, 0u);
            uint32_t packed = *reinterpret_cast<const uint32_t *>(w_row + ((kk + col_half) >> 1));
            float sc = __uint_as_float(unsigned(s_row[kk >> 5]) << 23);
            *reinterpret_cast<uint4 *>(b + row * 16 + col_half) = m5_e2m1_unpack8_bf16x8(packed, sc);
            __syncwarp();
            wmma::load_matrix_sync(af, a, 16);
            wmma::load_matrix_sync(bf_frag, b, 16);
            wmma::mma_sync(acc, af, bf_frag, acc);
            __syncwarp();
        }
        wmma::store_matrix_sync(y, acc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            size_t route = m + (i >> 4);
            if (route < size_t(end)) {
                mid[size_t(route) * max_full_n + half * e_half_n + blockIdx.x * 16 + (i & 15)] =
                    hit ? clamped_relu2_bf16_val(y[i], clamp_scale) : bf(0.0f);
            }
        }
        __syncwarp();
    }
}

// Grouped WMMA Tensor-Core prefill W2 (multiplies each route row by its routing weight).
// Supports per-group variable pruned `2 * group_half_ns[group]` and split hot/cold VRAM slabs.
// When `Reap == true`, accumulates exact unweighted FP32 `||f_e(t)||_2^2` and order-preserving
// `max_d f_e(t)_d` per route BEFORE gate weighting and BF16 rounding.
// grid = (n / 16, active_groups, 1), block = 32.
template <bool Reap>
static __device__ void m5_mxfp4_pf_w2_impl(const bf *mid, const byte *w2, const int *slots,
                                           const int *group_half_ns, const int *offsets,
                                           const int *active, const float *weights, bf *out_sorted,
                                           float *reap_partials, unsigned int *reap_max_ord, int routes,
                                           int n, int max_k, int capacity, int hot_slots,
                                           size_t hot_stride, size_t cold_stride) {
    int group = blockIdx.y;
    if (group >= *active)
        return;
    int slot = slots[group];
    int beg = offsets[group], end = offsets[group + 1];
    if (beg < 0 || end > routes || beg >= end)
        return;
    int e_half_n = group_half_ns[group];
    int e_k = (e_half_n > 0 && 2 * e_half_n <= max_k && (e_half_n & 15) == 0) ? (2 * e_half_n) : 0;
    bool hit = unsigned(slot) < unsigned(capacity) && e_k > 0;
    const byte *w = hit ? (w2 + m5_slot_offset(slot, hot_slots, hot_stride, cold_stride)) : nullptr;

    __shared__ __align__(32) bf a[256], b[256];
    __shared__ __align__(32) float y[256];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf, wmma::col_major> bf_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;

    const int lane = threadIdx.x;
    const int row = lane >> 1;
    const int col_half = (lane & 1) << 3;
    const int wr = blockIdx.x * 16 + row;
    const byte *w_row = hit ? (w + (size_t(wr) * e_k >> 1)) : nullptr;
    const byte *s_row = hit ? (w + size_t(n) * (e_k >> 1) + size_t(wr) * (e_k >> 5)) : nullptr;

    for (size_t m = beg; m < size_t(end); m += 16) {
        wmma::fill_fragment(acc, 0.0f);
        const size_t r_idx = m + row;
        const bool r_ok = (r_idx < size_t(end));
        const bf *mid_row = r_ok ? (mid + size_t(r_idx) * max_k) : nullptr;
        for (int kk = 0; hit && kk < e_k; kk += 16) {
            *reinterpret_cast<uint4 *>(a + row * 16 + col_half) =
                r_ok ? *reinterpret_cast<const uint4 *>(mid_row + kk + col_half)
                     : make_uint4(0u, 0u, 0u, 0u);
            uint32_t packed = *reinterpret_cast<const uint32_t *>(w_row + ((kk + col_half) >> 1));
            float sc = __uint_as_float(unsigned(s_row[kk >> 5]) << 23);
            *reinterpret_cast<uint4 *>(b + row * 16 + col_half) = m5_e2m1_unpack8_bf16x8(packed, sc);
            __syncwarp();
            wmma::load_matrix_sync(af, a, 16);
            wmma::load_matrix_sync(bf_frag, b, 16);
            wmma::mma_sync(acc, af, bf_frag, acc);
            __syncwarp();
        }
        wmma::store_matrix_sync(y, acc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            size_t route = m + (i >> 4);
            if (route < size_t(end)) {
                out_sorted[size_t(route) * n + blockIdx.x * 16 + (i & 15)] =
                    hit ? bf(y[i] * weights[route]) : bf(0.0f);
            }
        }
        if constexpr (Reap) {
            if (lane < 16) {
                size_t route = m + lane;
                if (route < size_t(end)) {
                    float sq = 0.0f;
                    float mx = -__int_as_float(0x7f800000);
                    for (int c = 0; c < 16; ++c) {
                        float v = hit ? y[lane * 16 + c] : 0.0f;
                        sq = fmaf(v, v, sq);
                        mx = fmaxf(mx, v);
                    }
                    reap_partials[route * (n / 16) + blockIdx.x] = sq;
                    unsigned int bits = __float_as_uint(mx);
                    unsigned int ord = (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
                    atomicMax(reap_max_ord + route, ord);
                }
            }
        }
        __syncwarp();
    }
}

KERNEL m3tis_m5_mxfp4_pf_w2(const bf *mid, const byte *w2, const int *slots,
                            const int *group_half_ns, const int *offsets, const int *active,
                            const float *weights, bf *out_sorted, int routes, int n, int max_k,
                            int capacity, int hot_slots, size_t hot_stride, size_t cold_stride) {
    m5_mxfp4_pf_w2_impl<false>(mid, w2, slots, group_half_ns, offsets, active, weights, out_sorted,
                               nullptr, nullptr, routes, n, max_k, capacity, hot_slots, hot_stride,
                               cold_stride);
}

KERNEL m3tis_m5_mxfp4_pf_w2_reap(const bf *mid, const byte *w2, const int *slots,
                                 const int *group_half_ns, const int *offsets, const int *active,
                                 const float *weights, bf *out_sorted, float *reap_partials,
                                 unsigned int *reap_max_ord, int routes, int n, int max_k,
                                 int capacity, int hot_slots, size_t hot_stride,
                                 size_t cold_stride) {
    m5_mxfp4_pf_w2_impl<true>(mid, w2, slots, group_half_ns, offsets, active, weights, out_sorted,
                              reap_partials, reap_max_ord, routes, n, max_k, capacity, hot_slots,
                              hot_stride, cold_stride);
}

// Sum column tiles in a fixed order. Floating-point atomicAdd made a route's norm
// depend on which other experts and episodes happened to share the launch.
KERNEL m3tis_m5_reap_sum_sq(const float *partials, float *squares, int routes, int tiles) {
    size_t route = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (route >= size_t(routes))
        return;
    float sum = 0.0f;
    for (int col = 0; col < tiles; ++col)
        sum += partials[route * tiles + col];
    squares[route] = sum;
}

// Scatter-reduce sorted prefill W2 outputs back to token order [T, n].
// `inv_perm[token * topk + j]` holds the sorted route index for (token, j).
KERNEL m3tis_m5_moe_scatter_reduce(const bf *sorted_out, const int *inv_perm, bf *out, int t_count,
                                   int n, int topk) {
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    int t = blockIdx.x;
    if (t >= t_count || col >= n)
        return;
    float sum = 0.0f;
    for (int j = 0; j < topk; ++j) {
        int r = inv_perm[size_t(t) * topk + j];
        if (r >= 0)
            sum += float(sorted_out[size_t(r) * n + col]);
    }
    out[size_t(t) * n + col] = bf(sum);
}

// =================================================================================================
// 3. Gated Delta Product (GDP, num_householder = 3, conv_kernel_size = 4, qk=128, v=64)
// =================================================================================================

// Depthwise causal conv1d (width=4, no bias) + SiLU on concatenated [q | k | v] of width `c`.
// `conv_state` is [c, 3] BF16 holding [x[-3], x[-2], x[-1]]; updated in-place to last 3 inputs.
// If `state_snaps` is non-null ([T, c, 3] BF16), records post-token-t conv state for MTP rollback.
KERNEL m3tis_m5_gdp_conv1d_silu(const bf *x, const bf *w, bf *conv_state, bf *state_snaps, bf *out,
                                int t_count, int c) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c)
        return;
    float w0 = float(w[size_t(ch) * 4 + 0]);
    float w1 = float(w[size_t(ch) * 4 + 1]);
    float w2 = float(w[size_t(ch) * 4 + 2]);
    float w3 = float(w[size_t(ch) * 4 + 3]);

    bf *st = conv_state + size_t(ch) * 3;
    float s0 = float(st[0]);
    float s1 = float(st[1]);
    float s2 = float(st[2]);

    for (int t = 0; t < t_count; ++t) {
        float cur = float(x[size_t(t) * c + ch]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[size_t(t) * c + ch] = bf(siluf(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (state_snaps) {
            bf *snap = state_snaps + (size_t(t) * c + ch) * 3;
            snap[0] = bf(s0);
            snap[1] = bf(s1);
            snap[2] = bf(s2);
        }
    }
    st[0] = bf(s0);
    st[1] = bf(s1);
    st[2] = bf(s2);
}

// Register-resident 3-Householder Gated Delta Product recurrence (QK=128, V=64, H_qk == H_v).
// Grid: (n_heads, 8, 1), Block: 256 (8 warps; each warp owns 1 V-row, 4 FP32 state elems/lane).
// Identical kernel handles T=1 decode, T=4 MTP verify (with optional state_snaps), and long prefill.
KERNEL m3tis_m5_gdp_recurrence(const bf *qkv, const bf *decay_raw, const bf *beta_raw,
                               const float *a_log, const float *dt_bias, float *ssm_state,
                               float *state_snaps, bf *out, int t_count, int n_heads,
                               int num_householder, int has_lower_bound, float lower_bound) {
    int h = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v_row = blockIdx.y * 8 + warp; // 0..63
    if (h >= n_heads || v_row >= 64)
        return;

    const int q_dim = n_heads * 128;
    const int k_dim = n_heads * num_householder * 128;
    const int v_dim = n_heads * num_householder * 64;
    const int qkv_stride = q_dim + k_dim + v_dim;
    const float q_scale = 0.08838834764831844f; // 1 / sqrt(128)
    const float a_neg_exp = -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    size_t state_base = (size_t(h) * 64 + v_row) * 128;
    float s0 = ssm_state[state_base + lane];
    float s1 = ssm_state[state_base + lane + 32];
    float s2 = ssm_state[state_base + lane + 64];
    float s3 = ssm_state[state_base + lane + 96];

    for (int t = 0; t < t_count; ++t) {
        const bf *tok_qkv = qkv + size_t(t) * qkv_stride;
        float d_in = float(decay_raw[size_t(t) * n_heads + h]) + dt_b;
        float g = a_neg_exp * softplusf_exact(d_in);
        if (has_lower_bound)
            g = fmaxf(g, lower_bound);
        float decay = expf(g);
        s0 *= decay;
        s1 *= decay;
        s2 *= decay;
        s3 *= decay;

        const bf *k_head = tok_qkv + q_dim + size_t(h) * num_householder * 128;
        const bf *v_head = tok_qkv + q_dim + k_dim + size_t(h) * num_householder * 64;
        const bf *b_head = beta_raw + (size_t(t) * n_heads + h) * num_householder;

        for (int u = 0; u < num_householder; ++u) {
            const bf *ku = k_head + size_t(u) * 128;
            float k0 = float(ku[lane]);
            float k1 = float(ku[lane + 32]);
            float k2 = float(ku[lane + 64]);
            float k3 = float(ku[lane + 96]);
            float knorm = rsqrtf(warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + 1e-6f);
            k0 *= knorm;
            k1 *= knorm;
            k2 *= knorm;
            k3 *= knorm;

            float pred = warp_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
            float v_val = float(v_head[size_t(u) * 64 + v_row]);
            float beta = sigmoidf_exact(float(b_head[u]));
            float delta = beta * (v_val - pred);
            s0 = fmaf(delta, k0, s0);
            s1 = fmaf(delta, k1, s1);
            s2 = fmaf(delta, k2, s2);
            s3 = fmaf(delta, k3, s3);
        }

        const bf *qh = tok_qkv + size_t(h) * 128;
        float q0 = float(qh[lane]);
        float q1 = float(qh[lane + 32]);
        float q2 = float(qh[lane + 64]);
        float q3 = float(qh[lane + 96]);
        float qnorm = rsqrtf(warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-6f) * q_scale;
        float o_val = warp_sum((s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3) * qnorm);
        if (lane == 0)
            out[(size_t(t) * n_heads + h) * 64 + v_row] = bf(o_val);

        if (state_snaps) {
            size_t snap_base = ((size_t(t) * n_heads + h) * 64 + v_row) * 128;
            state_snaps[snap_base + lane] = s0;
            state_snaps[snap_base + lane + 32] = s1;
            state_snaps[snap_base + lane + 64] = s2;
            state_snaps[snap_base + lane + 96] = s3;
        }
    }

    ssm_state[state_base + lane] = s0;
    ssm_state[state_base + lane + 32] = s1;
    ssm_state[state_base + lane + 64] = s2;
    ssm_state[state_base + lane + 96] = s3;
}

// RMSNormGated with norm_before_gate=False, group_size=64, activation=silu:
// out[t, h, d] = bf16(RMSNorm_64(float(o[t, h, d]) * silu(float(gate[t, h, d]))) * float(w[h*64+d])).
// Grid: (T, n_heads, 1), Block: 64.
KERNEL m3tis_m5_rmsnorm_gated_bf16(const bf *o, const bf *gate, const bf *w, bf *out, int n_heads,
                                   float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..63
    size_t idx = (size_t(t) * n_heads + h) * 64 + d;
    float y = float(o[idx]) * siluf(float(gate[idx]));
    float ss = block_sum(y * y);
    float inv = rsqrtf(__fdiv_rn(ss, 64.0f) + eps);
    out[idx] = bf(y * inv * float(w[size_t(h) * 64 + d]));
}

// =================================================================================================
// 4. DSA Lightning Indexer (FP8 E4M3FN + UE8M0) & Sparse MQA (NoPE, H_kv=1, D=256)
// =================================================================================================

// Fused K LayerNorm (128, eps=1e-6) -> BF16 round -> FP8 E4M3FN + UE8M0 scale -> 132B cache row.
// Grid: (T, 1, 1), Block: 128.
KERNEL m3tis_m5_indexer_k_write(const bf *k_raw, const bf *ln_w, const bf *ln_b,
                                const int *positions, byte *idx_k_cache, int capacity, float eps,
                                float amax_floor) {
    int t = blockIdx.x;
    int d = threadIdx.x; // 0..127
    int pos = positions[t];
    if (unsigned(pos) >= unsigned(capacity))
        return;

    float v = float(k_raw[size_t(t) * 128 + d]);
    float mean = __fdiv_rn(block_sum(v), 128.0f);
    float diff = v - mean;
    float inv = rsqrtf(__fdiv_rn(block_sum(diff * diff), 128.0f) + eps);
    float normed = float(bf(diff * inv * float(ln_w[d]) + float(ln_b[d])));

    float amax = block_max(fabsf(normed));
    float scale = ue8m0_scale_from_amax(amax, amax_floor);
    float qscale = scale == 0.0f ? 0.0f : __fdiv_rn(1.0f, scale);
    byte q = float_to_fp8_e4m3(normed * qscale);

    byte *row = idx_k_cache + size_t(pos) * 132;
    row[d] = q;
    if (d == 0)
        *reinterpret_cast<float *>(row + 128) = scale;
}

// Fused Q FP8 E4M3FN quant + UE8M0 weight scaling (`w_eff = w * q_scale * (128^-0.5 * H^-0.5)`).
// Grid: (T, H_idx, 1), Block: 128.
KERNEL m3tis_m5_indexer_q_prep(const bf *q_raw, const bf *weights_raw, byte *q_fp8,
                               float *weights_eff, int n_heads, float amax_floor) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..127
    float v = float(q_raw[(size_t(t) * n_heads + h) * 128 + d]);
    float amax = block_max(fabsf(v));
    float scale = ue8m0_scale_from_amax(amax, amax_floor);
    float qscale = scale == 0.0f ? 0.0f : __fdiv_rn(1.0f, scale);
    q_fp8[(size_t(t) * n_heads + h) * 128 + d] = float_to_fp8_e4m3(v * qscale);
    if (d == 0) {
        float w_scale = 0.08838834764831844f * rsqrtf(float(n_heads));
        weights_eff[size_t(t) * n_heads + h] = float(weights_raw[size_t(t) * n_heads + h]) * scale * w_scale;
    }
}

// FP8 Indexer score computation:
// score(t, j) = k_scale[j] * sum_h w_eff[t, h] * ReLU(dot(q_fp8[t, h], k_fp8[j])) for j <= pos[t].
// Skips tokens with pos[t] + 1 <= topk (dense shortcut).
// Grid: (T, ceil_div(max_len, 8), 1), Block: 256 (8 warps, 1 key/warp).
KERNEL m3tis_m5_indexer_score_fp8(const byte *q_fp8, const float *weights_eff,
                                  const byte *idx_k_cache, const int *positions, float *scores,
                                  int n_heads, int capacity, int topk) {
    __shared__ float fp8_lut[256];
    fp8_lut[threadIdx.x] = fp8_e4m3_to_float(threadIdx.x);
    __syncthreads();

    int t = blockIdx.x;
    int pos = positions[t];
    int history = min(max(pos, -1), capacity - 1) + 1;
    if (history <= topk)
        return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = int(blockIdx.y) * 8 + warp;
    if (j >= history)
        return;

    const byte *k_row = idx_k_cache + size_t(j) * 132;
    float k0 = fp8_lut[k_row[lane]];
    float k1 = fp8_lut[k_row[lane + 32]];
    float k2 = fp8_lut[k_row[lane + 64]];
    float k3 = fp8_lut[k_row[lane + 96]];
    float k_scale = *reinterpret_cast<const float *>(k_row + 128);

    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const byte *qh = q_fp8 + (size_t(t) * n_heads + h) * 128;
        float dot = fp8_lut[qh[lane]] * k0 + fp8_lut[qh[lane + 32]] * k1 +
                    fp8_lut[qh[lane + 64]] * k2 + fp8_lut[qh[lane + 96]] * k3;
        float s = warp_sum(dot);
        if (lane == 0)
            total += weights_eff[size_t(t) * n_heads + h] * fmaxf(s, 0.0f);
    }
    if (lane == 0)
        scores[size_t(t) * capacity + j] = total * k_scale;
}

// Low 32 bits make smaller positions win equal scores (including signed zero).
static __device__ __forceinline__ uint64_t idx_rank_key(float value, int j) {
    unsigned b = value == 0.0f ? 0u : __float_as_uint(value);
    unsigned ordered = b ^ ((b >> 31) ? 0xffffffffu : 0x80000000u);
    return (uint64_t(ordered) << 32) | ~unsigned(j);
}

// Exact radix selection of top-`topk` (<= 2048) causal positions per token.
// Grid: (T, 1, 1), Block: 256.
KERNEL m3tis_m5_indexer_topk(const float *scores, const int *positions, int *indices, int *lens,
                             int capacity, int topk) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int length = min(max(positions[t], -1), capacity - 1) + 1;
    indices += size_t(t) * topk;
    int count = min(topk, length);
    if (tid == 0)
        lens[t] = count;
    if (length <= topk) {
        for (int j = tid; j < topk; j += 256)
            indices[j] = j < length ? j : -1;
        return;
    }

    scores += size_t(t) * capacity;
    __shared__ unsigned bins[256];
    __shared__ uint64_t cutoff, chosen[2048];
    __shared__ int rank, filled;
    if (tid == 0) {
        cutoff = 0;
        rank = topk;
        filled = 0;
    }
    __syncthreads();

    uint64_t mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        bins[tid] = 0;
        __syncthreads();
        for (int j = tid; j < length; j += 256) {
            uint64_t key = idx_rank_key(scores[j], j);
            if ((key & mask) == cutoff)
                atomicAdd(&bins[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            for (int digit = 255; digit >= 0; --digit) {
                if (rank <= int(bins[digit])) {
                    cutoff |= uint64_t(digit) << shift;
                    break;
                }
                rank -= int(bins[digit]);
            }
        }
        mask |= uint64_t(255u) << shift;
        __syncthreads();
    }

    for (int j = tid; j < length; j += 256) {
        uint64_t key = idx_rank_key(scores[j], j);
        if (key >= cutoff) {
            int dst = atomicAdd(&filled, 1);
            if (dst < 2048)
                chosen[dst] = key;
        }
    }
    __syncthreads();

    uint64_t keys[8];
    for (int i = 0; i < 8; ++i)
        keys[i] = (8 * tid + i < topk) ? chosen[8 * tid + i] : 0;
    using Sort = cub::BlockRadixSort<uint64_t, 256, 8>;
    __shared__ typename Sort::TempStorage temp;
    Sort(temp).SortDescending(keys);
    for (int i = 0; i < 8 && 8 * tid + i < topk; ++i)
        indices[8 * tid + i] = int(~unsigned(keys[i]));
}

// Write 528-byte FP8 KV cache rows: [K_fp8(256) | V_fp8(256) | 4 x f32 UE8M0 scales (K0,K1,V0,V1)].
// Grid: (T, 4, 1) (group 0=K0, 1=K1, 2=V0, 3=V1), Block: 128.
KERNEL m3tis_m5_kv_write_fp8(const bf *k, const bf *v, const int *positions, byte *kv_cache,
                             int capacity, float amax_floor) {
    int t = blockIdx.x;
    int g = blockIdx.y; // 0: K[0..127], 1: K[128..255], 2: V[0..127], 3: V[128..255]
    int d = threadIdx.x; // 0..127
    int pos = positions[t];
    if (unsigned(pos) >= unsigned(capacity))
        return;

    const bf *src = (g < 2 ? k : v) + size_t(t) * 256 + (g & 1) * 128;
    float x = float(src[d]);
    float amax = block_max(fabsf(x));
    float scale = ue8m0_scale_from_amax(amax, amax_floor);
    float qscale = scale == 0.0f ? 0.0f : __fdiv_rn(1.0f, scale);
    byte q = float_to_fp8_e4m3(x * qscale);

    byte *row = kv_cache + size_t(pos) * 528;
    row[g * 128 + d] = q;
    if (d == 0)
        reinterpret_cast<float *>(row + 512)[g] = scale;
}

// Write 512-element BF16 KV cache rows: [K_bf16(256) | V_bf16(256)] (used by MTP).
// Grid: (T, 1, 1), Block: 256.
KERNEL m3tis_m5_kv_write_bf16(const bf *k, const bf *v, const int *positions, bf *kv_cache,
                              int capacity) {
    int t = blockIdx.x;
    int d = threadIdx.x; // 0..255
    int pos = positions[t];
    if (unsigned(pos) >= unsigned(capacity))
        return;
    bf *row = kv_cache + size_t(pos) * 512;
    row[d] = k[size_t(t) * 256 + d];
    row[256 + d] = v[size_t(t) * 256 + d];
}

// Sparse/Dense NoPE MQA Attention over 528-byte FP8 KV cache (head_dim=256, scale=0.0625).
// Grid: (T, n_q_heads, 1), Block: 256 (8 warps).
KERNEL m3tis_m5_mqa_attend_fp8(const bf *q, const byte *kv_cache, const int *positions,
                               const int *indices, const int *lens, bf *out, int n_q_heads,
                               int topk, int capacity) {
    __shared__ float fp8_lut[256];
    fp8_lut[threadIdx.x] = fp8_e4m3_to_float(threadIdx.x);
    __syncthreads();

    int t = blockIdx.x;
    int h = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int pos = positions[t];
    if (pos < 0)
        return;

    int count = indices ? min(max(lens[t], 0), topk) : min(pos + 1, capacity);
    const bf *qh = q + (size_t(t) * n_q_heads + h) * 256;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        qv[i] = float(qh[i * 32 + lane]);

    float acc[8] = {};
    float mx = -CUDART_INF_F, denom = 0.0f;

    for (int j = warp; j < count; j += 8) {
        int p = indices ? indices[size_t(t) * topk + j] : j;
        if (unsigned(p) >= unsigned(capacity) || p > pos)
            continue;
        const byte *row = kv_cache + size_t(p) * 528;
        const float *sc = reinterpret_cast<const float *>(row + 512);
        float ks0 = sc[0], ks1 = sc[1], vs0 = sc[2], vs1 = sc[3];

        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            d0 = fmaf(qv[i], fp8_lut[row[i * 32 + lane]], d0);
#pragma unroll
        for (int i = 4; i < 8; ++i)
            d1 = fmaf(qv[i], fp8_lut[row[i * 32 + lane]], d1);
        float score = warp_sum(d0 * ks0 + d1 * ks1) * 0.0625f;

        float next = fmaxf(mx, score);
        float old_scale = denom > 0.0f ? expf(mx - next) : 0.0f;
        float w = expf(score - next);
        float wv0 = w * vs0, wv1 = w * vs1;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            acc[i] = fmaf(wv0, fp8_lut[row[256 + i * 32 + lane]], acc[i] * old_scale);
#pragma unroll
        for (int i = 4; i < 8; ++i)
            acc[i] = fmaf(wv1, fp8_lut[row[256 + i * 32 + lane]], acc[i] * old_scale);
        denom = denom * old_scale + w;
        mx = next;
    }

    __shared__ float maxima[8], sums[8], values[8][256];
    if (lane == 0) {
        maxima[warp] = mx;
        sums[warp] = denom;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        values[warp][i * 32 + lane] = acc[i];
    __syncthreads();

    float global_mx = -CUDART_INF_F;
    for (int w = 0; w < 8; ++w)
        global_mx = fmaxf(global_mx, maxima[w]);

    float total = 0.0f, val = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (sums[w] > 0.0f) {
            float f = expf(maxima[w] - global_mx);
            total += sums[w] * f;
            val = fmaf(values[w][threadIdx.x], f, val);
        }
    }
    out[(size_t(t) * n_q_heads + h) * 256 + threadIdx.x] =
        total > 0.0f ? bf(val / total) : bf(0.0f);
}

// Sparse/Dense NoPE MQA Attention over BF16 [K(256) | V(256)] KV cache (used by MTP).
// Grid: (T, n_q_heads, 1), Block: 256 (8 warps).
KERNEL m3tis_m5_mqa_attend_bf16(const bf *q, const bf *kv_cache, const int *positions,
                                const int *indices, const int *lens, bf *out, int n_q_heads,
                                int topk, int capacity) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int pos = positions[t];
    if (pos < 0)
        return;

    int count = indices ? min(max(lens[t], 0), topk) : min(pos + 1, capacity);
    const bf *qh = q + (size_t(t) * n_q_heads + h) * 256;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        qv[i] = float(qh[i * 32 + lane]);

    float acc[8] = {};
    float mx = -CUDART_INF_F, denom = 0.0f;

    for (int j = warp; j < count; j += 8) {
        int p = indices ? indices[size_t(t) * topk + j] : j;
        if (unsigned(p) >= unsigned(capacity) || p > pos)
            continue;
        const bf *row = kv_cache + size_t(p) * 512;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            dot = fmaf(qv[i], float(row[i * 32 + lane]), dot);
        float score = warp_sum(dot) * 0.0625f;

        float next = fmaxf(mx, score);
        float old_scale = denom > 0.0f ? expf(mx - next) : 0.0f;
        float w = expf(score - next);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            acc[i] = fmaf(w, float(row[256 + i * 32 + lane]), acc[i] * old_scale);
        denom = denom * old_scale + w;
        mx = next;
    }

    __shared__ float maxima[8], sums[8], values[8][256];
    if (lane == 0) {
        maxima[warp] = mx;
        sums[warp] = denom;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        values[warp][i * 32 + lane] = acc[i];
    __syncthreads();

    float global_mx = -CUDART_INF_F;
    for (int w = 0; w < 8; ++w)
        global_mx = fmaxf(global_mx, maxima[w]);

    float total = 0.0f, val = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (sums[w] > 0.0f) {
            float f = expf(maxima[w] - global_mx);
            total += sums[w] * f;
            val = fmaf(values[w][threadIdx.x], f, val);
        }
    }
    out[(size_t(t) * n_q_heads + h) * 256 + threadIdx.x] =
        total > 0.0f ? bf(val / total) : bf(0.0f);
}

// =================================================================================================
// 5. Pixtral Vision Encoder Kernels (14x14 conv, 2D RoPE, ViT attend, channel-major patch_merge, GELU)
// =================================================================================================

// Direct patch convolution: [3, H, W] f32 * [D, 3, P, P] bf16 -> [H_p * W_p, D] bf16.
// Grid: (H_p * W_p, ceil_div(D, 128), 1), Block: 128.
KERNEL m3tis_m5_pixtral_patch_conv(const float *img_chw, const bf *weight, bf *out, int h_p,
                                   int w_p, int patch_size, int d_out) {
    int patch_idx = blockIdx.x;
    int oc = blockIdx.y * blockDim.x + threadIdx.x;
    if (patch_idx >= h_p * w_p || oc >= d_out)
        return;

    int py = patch_idx / w_p;
    int px = patch_idx % w_p;
    int img_w = w_p * patch_size;
    int img_h = h_p * patch_size;
    int hw = img_h * img_w;
    int pp = patch_size * patch_size;
    const bf *w_oc = weight + size_t(oc) * 3 * pp;

    float sum = 0.0f;
    for (int c = 0; c < 3; ++c) {
        const float *ch = img_chw + size_t(c) * hw;
        const bf *wc = w_oc + size_t(c) * pp;
        for (int ky = 0; ky < patch_size; ++ky) {
            const float *src_row = ch + size_t(py * patch_size + ky) * img_w + px * patch_size;
            const bf *w_row = wc + size_t(ky) * patch_size;
            for (int kx = 0; kx < patch_size; ++kx)
                sum = fmaf(src_row[kx], float(w_row[kx]), sum);
        }
    }
    out[size_t(patch_idx) * d_out + oc] = bf(sum);
}

// Exact Pixtral 2D interleaved RoPE on Q and K ([N_patches, n_heads, head_dim], head_dim=128).
// First half of pairs (j=0..head_dim/4-1) rotate by row * theta^(-4j/head_dim),
// second half (j=head_dim/4..head_dim/2-1, k=j-head_dim/4) by col * theta^(-(4k+2)/head_dim).
// Grid: (N_patches, n_heads, 1), Block: head_dim / 2 (64).
KERNEL m3tis_m5_pixtral_rope_2d(bf *q, bf *k, int h_p, int w_p, int n_heads, int head_dim,
                                float theta) {
    int p = blockIdx.x;
    int h = blockIdx.y;
    int j = threadIdx.x; // 0..head_dim/2 - 1
    int half = head_dim >> 1;
    int quarter = half >> 1;
    if (p >= h_p * w_p || h >= n_heads || j >= half)
        return;

    int row = p / w_p;
    int col = p % w_p;
    float angle;
    if (j < quarter) {
        float freq = powf(theta, -float(4 * j) / float(head_dim));
        angle = float(row) * freq;
    } else {
        int jj = j - quarter;
        float freq = powf(theta, -float(4 * jj + 2) / float(head_dim));
        angle = float(col) * freq;
    }
    float c = cosf(angle), s = sinf(angle);
    size_t off = (size_t(p) * n_heads + h) * head_dim + 2 * j;

    float q0 = float(q[off]), q1 = float(q[off + 1]);
    q[off] = bf(q0 * c - q1 * s);
    q[off + 1] = bf(q0 * s + q1 * c);

    float k0 = float(k[off]), k1 = float(k[off + 1]);
    k[off] = bf(k0 * c - k1 * s);
    k[off + 1] = bf(k0 * s + k1 * c);
}

// Bidirectional multi-head attention for Pixtral ViT (head_dim=128, n_heads=16).
// Grid: (N_patches, n_heads, 1), Block: 128 (4 warps).
KERNEL m3tis_m5_pixtral_attend(const bf *q, const bf *k, const bf *v, bf *out, int n_patches,
                               int n_heads) {
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (qi >= n_patches || h >= n_heads)
        return;

    const bf *qh = q + (size_t(qi) * n_heads + h) * 128;
    float q0 = float(qh[lane]);
    float q1 = float(qh[lane + 32]);
    float q2 = float(qh[lane + 64]);
    float q3 = float(qh[lane + 96]);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float mx = -CUDART_INF_F, denom = 0.0f;
    const float scale = 0.08838834764831844f; // 1 / sqrt(128)

    for (int ki = warp; ki < n_patches; ki += 4) {
        const bf *kh = k + (size_t(ki) * n_heads + h) * 128;
        const bf *vh = v + (size_t(ki) * n_heads + h) * 128;
        float dot = q0 * float(kh[lane]) + q1 * float(kh[lane + 32]) + q2 * float(kh[lane + 64]) +
                    q3 * float(kh[lane + 96]);
        float score = warp_sum(dot) * scale;
        float next = fmaxf(mx, score);
        float old_scale = denom > 0.0f ? expf(mx - next) : 0.0f;
        float w = expf(score - next);
        a0 = fmaf(w, float(vh[lane]), a0 * old_scale);
        a1 = fmaf(w, float(vh[lane + 32]), a1 * old_scale);
        a2 = fmaf(w, float(vh[lane + 64]), a2 * old_scale);
        a3 = fmaf(w, float(vh[lane + 96]), a3 * old_scale);
        denom = denom * old_scale + w;
        mx = next;
    }

    __shared__ float maxima[4], sums[4], vals[4][128];
    if (lane == 0) {
        maxima[warp] = mx;
        sums[warp] = denom;
    }
    vals[warp][lane] = a0;
    vals[warp][lane + 32] = a1;
    vals[warp][lane + 64] = a2;
    vals[warp][lane + 96] = a3;
    __syncthreads();

    float gmx = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
    float total = 0.0f, val = 0.0f;
    for (int w = 0; w < 4; ++w) {
        if (sums[w] > 0.0f) {
            float f = expf(maxima[w] - gmx);
            total += sums[w] * f;
            val = fmaf(vals[w][threadIdx.x], f, val);
        }
    }
    out[(size_t(qi) * n_heads + h) * 128 + threadIdx.x] =
        total > 0.0f ? bf(val / total) : bf(0.0f);
}

// Channel-major spatial 2x2 patch merge matching `pixtral.PatchMerger.permute` (`F.unfold`):
// out[mh * w_m + mw, c * (s*s) + dr * s + dc] = in[(mh * s + dr) * w_p + (mw * s + dc), c].
// Grid: (h_m * w_m, ceil_div(d, 256), 1), Block: 256.
KERNEL m3tis_m5_pixtral_patch_merge(const bf *in, bf *out, int h_p, int w_p, int d, int merge) {
    int h_m = h_p / merge;
    int w_m = w_p / merge;
    int m_idx = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (m_idx >= h_m * w_m || c >= d)
        return;
    int mh = m_idx / w_m;
    int mw = m_idx % w_m;
    int mm = merge * merge;
    bf *dst = out + size_t(m_idx) * (d * mm) + size_t(c) * mm;
    for (int dr = 0; dr < merge; ++dr) {
        for (int dc = 0; dc < merge; ++dc) {
            int p_idx = (mh * merge + dr) * w_p + (mw * merge + dc);
            dst[dr * merge + dc] = in[size_t(p_idx) * d + c];
        }
    }
}

// GELU(approximate="tanh") for Pixtral vision_language_adapter.
KERNEL m3tis_m5_gelu_tanh_bf16(const bf *in, bf *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = float(in[i]);
        float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        out[i] = bf(0.5f * x * (1.0f + tanhf(inner)));
    }
}

// Scatter encoded vision embeddings into prompt embeddings at `img_positions[k]`.
// Grid: (n_img_tokens, ceil_div(d, 256), 1), Block: 256.
KERNEL m3tis_m5_scatter_vision_embeds(bf *tok_embeds, const bf *vis_embeds, const int *img_positions,
                                      int n_img_tokens, int d) {
    int k = blockIdx.x;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= n_img_tokens || i >= d)
        return;
    int dst_tok = img_positions[k];
    if (dst_tok >= 0)
        tok_embeds[size_t(dst_tok) * d + i] = vis_embeds[size_t(k) * d + i];
}

// =================================================================================================
// 6. Sampling helper: min_p logit filter (`logits[v] < max_logit + T * ln(min_p)` -> -INF)
// =================================================================================================

// Grid: (rows, 1, 1), Block: 256. Operates in-place on FP32 logits [rows, vocab].
KERNEL m3tis_m5_apply_min_p_f32(float *logits, int vocab, float temperature, float min_p) {
    if (min_p <= 0.0f || temperature <= 0.0f)
        return;
    int r = blockIdx.x;
    int tid = threadIdx.x;
    float *row = logits + size_t(r) * vocab;

    float local_max = -CUDART_INF_F;
    for (int i = tid; i < vocab; i += blockDim.x)
        local_max = fmaxf(local_max, row[i]);
    float mx = block_max(local_max);
    if (!isfinite(mx))
        return;

    float cutoff = mx + temperature * logf(min_p);
    for (int i = tid; i < vocab; i += blockDim.x) {
        if (row[i] < cutoff)
            row[i] = -CUDART_INF_F;
    }
}

// =================================================================================================
// 7. Fused greedy argmax + exact top-1 softmax probability `p_max` (`{int32 id, float p_max}` packed)
// =================================================================================================

// Compiled with --ftz=false for exact IEEE FP32. Skips non-finite logits and breaks ties by lowest
// token ID, matching `m3tis_dice_sample_f32` greedy path (`dice_ops.cu`).
// Grid: (rows, 1, 1), Block: 256. Output word: `id` in low 32 bits, `p_max` bits in high 32 bits.
KERNEL m3tis_m5_argmax_prob_f32(const float *logits, uint64_t *out_pair, int rows, int vocab) {
    int r = blockIdx.x;
    if (r >= rows)
        return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float *row = logits + size_t(r) * size_t(vocab);

    float best_v = -CUDART_INF_F;
    int32_t best_i = vocab;
    for (int i = tid; i < vocab; i += 256) {
        float v = row[i];
        if (isfinite(v) && (v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (oi < vocab && (best_i >= vocab || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ float s_max;
    __shared__ int32_t s_idx;
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sm_v[0];
        int32_t bi = sm_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_i[w] < vocab &&
                (bi >= vocab || sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi))) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        s_max = bv;
        s_idx = bi;
    }
    __syncthreads();

    int32_t win_i = s_idx;
    if (win_i >= vocab) {
        if (tid == 0)
            out_pair[r] = 0ULL;
        return;
    }
    float mx = s_max;
    float sum_exp = 0.0f;
    for (int i = tid; i < vocab; i += 256) {
        float v = row[i];
        if (isfinite(v)) {
            float diff = v - mx;
            if (diff > -104.0f)
                sum_exp += expf(diff);
        }
    }
    float total = block_sum(sum_exp);
    if (tid == 0) {
        float denom = fmaxf(total, 1.0f);
        float p_max = (isfinite(denom) && denom > 0.0f) ? (1.0f / denom) : 0.0f;
        if (!(p_max > 0.0f && p_max <= 1.0f))
            p_max = 0.0f;
        out_pair[r] = uint64_t(uint32_t(win_i)) | (uint64_t(__float_as_uint(p_max)) << 32);
    }
}
