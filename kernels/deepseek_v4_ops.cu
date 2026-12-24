// DeepSeek V4 and V4.1, sm_86. Positions and routing metadata stay on device.
// Warp reductions, slot unpack and launch layouts follow ernie55_ops.cu.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include "dsa_tc.cuh"

using bf = __nv_bfloat16;
using byte = uint8_t;
#define KERNEL extern "C" __global__ void

static __device__ float warp_sum(float x) {
    for (int bit = 16; bit; bit /= 2)
        x += __shfl_xor_sync(0xffffffff, x, bit);
    return x;
}

static __device__ float block_sum(float x) {
    __shared__ float partial[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = warp_sum(x);
    if (lane == 0)
        partial[warp] = x;
    __syncthreads();
    float sum = warp_sum(lane < blockDim.x / 32 ? partial[lane] : 0.f);
    __syncthreads();
    return sum;
}

static __device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
// Exact E4M3. The two NaN encodings become zero.
static __device__ float e4m3(unsigned b) {
    unsigned mag = b & 127;
    if (mag == 127)
        return 0.f;
    float x = mag < 8 ? mag / 512.f : __uint_as_float((mag << 20) + (120u << 23));
    return b & 128 ? -x : x;
}

static __device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Pure-register FP4 E2M1 -> 2 x half2 (4 values) via PRMT + LOP3.LUT (0 SMEM, 0 __constant__).
static __device__ __forceinline__ void e2m1_unpack4_half2(uint32_t nib4, __half2 &h01,
                                                          __half2 &h23) {
    const uint32_t mag4 = __byte_perm(0x3E3C3800u, 0x46444240u, nib4 & 0x7777u);
    uint32_t u01 = __byte_perm(mag4, 0u, 0x1404u);
    uint32_t u23 = __byte_perm(mag4, 0u, 0x3424u);
    u01 = lop3_ea(nib4 << 12, 0x00008000u, u01);
    u01 = lop3_ea(nib4 << 24, 0x80000000u, u01);
    u23 = lop3_ea(nib4 << 4, 0x00008000u, u23);
    u23 = lop3_ea(nib4 << 16, 0x80000000u, u23);
    h01 = *reinterpret_cast<const __half2 *>(&u01);
    h23 = *reinterpret_cast<const __half2 *>(&u23);
}

static __device__ float ue8(unsigned b) {
    return b == 0 ? 0x1p-127f : b == 255 ? 0.f : __uint_as_float(b << 23);
}
static __device__ float scale_at(const void *s, size_t i, int fp32) {
    return fp32 ? static_cast<const float *>(s)[i] : ue8(static_cast<const byte *>(s)[i]);
}
static __device__ unsigned pair(float a, float b) {
    return __float_as_uint(a) >> 16 | (__float_as_uint(b) & 0xffff0000u);
}

KERNEL ds4_dequant_fp8_to_bf16(const byte *w, const void *s, bf *y, int n, int k, int bn, int bk,
                               int fp32) {
    size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    size_t count = size_t(n) * k;
    if (i >= count)
        return;
    int stride = (k - 1) / bk + 1;
    if (((size_t(w) | size_t(y) | k) & 15) == 0) {
        float sc = scale_at(s, (i / k / bn) * stride + (i % k) / bk, fp32);
        uint2 v = *reinterpret_cast<const uint2 *>(w + i);
        unsigned p[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned a = (j < 2 ? v.x : v.y) >> ((j & 1) * 16);
            auto b = __floats2bfloat162_rn(e4m3(a & 255) * sc, e4m3((a >> 8) & 255) * sc);
            p[j] = *reinterpret_cast<unsigned *>(&b);
        }
        *reinterpret_cast<uint4 *>(y + i) = make_uint4(p[0], p[1], p[2], p[3]);
    } else {
        for (size_t end = min(count, i + 8); i < end; i++)
            y[i] = e4m3(w[i]) * scale_at(s, (i / k / bn) * stride + (i % k) / bk, fp32);
    }
}

KERNEL ds4_linear_scalar(const bf *x, const byte *w, const void *s, bf *y, int rows, int n, int k,
                         int bn, int bk, int fp32) {
    int r = blockIdx.y, j = blockIdx.x * 4 + threadIdx.x / 32;
    if (j >= n)
        return;
    float dot = 0;
    for (size_t i = threadIdx.x % 32; i < k; i += 32)
        dot = fmaf(float(x[size_t(r) * k + i]) * e4m3(w[size_t(j) * k + i]),
                   scale_at(s, size_t(j / bn) * ((k - 1) / bk + 1) + i / bk, fp32), dot);
    dot = warp_sum(dot);
    if (threadIdx.x % 32 == 0)
        y[size_t(r) * n + j] = dot;
}

// A warp computes 16 outputs by 8 tokens. Lane (g,t) holds eight consecutive
// K values, with the same K permutation applied on both sides of each MMA.
using dsa_tc::mma;
using dsa_tc::mma32;
static __device__ uint4 load8(const bf *x) { return *reinterpret_cast<const uint4 *>(x); }
// Every E4M3 value is exact in BF16.
static __device__ __forceinline__ uint4 decode8(uint2 v) {
    unsigned b[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned p = (j < 2 ? v.x : v.y) >> ((j % 2) * 16);
        b[j] = pair(e4m3(p & 255), e4m3((p >> 8) & 255));
    }
    return make_uint4(b[0], b[1], b[2], b[3]);
}
// decode8 times a power-of-two scale, rounded as in ds4_dequant_fp8_to_bf16.
static __device__ __forceinline__ uint4 decode8(uint2 v, float scale) {
    unsigned b[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned p = (j < 2 ? v.x : v.y) >> ((j % 2) * 16);
        auto h = __floats2bfloat162_rn(e4m3(p & 255) * scale, e4m3((p >> 8) & 255) * scale);
        b[j] = *reinterpret_cast<unsigned *>(&h);
    }
    return make_uint4(b[0], b[1], b[2], b[3]);
}
template <bool FP4> static __device__ __forceinline__ uint4 unpack(const byte *w, size_t i) {
    if constexpr (FP4) {
        unsigned v = *reinterpret_cast<const unsigned *>(w + i / 2);
        __half2 h[4];
        e2m1_unpack4_half2(v, h[0], h[1]);
        e2m1_unpack4_half2(v >> 16, h[2], h[3]);
        unsigned b[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 p = __half22float2(h[j]);
            b[j] = pair(p.x, p.y);
        }
        return make_uint4(b[0], b[1], b[2], b[3]);
    } else {
        return decode8(*reinterpret_cast<const uint2 *>(w + i));
    }
}
KERNEL ds4_linear_fp8(const bf *x, const byte *w, const void *s, bf *y, int rows, int n, int k,
                      int bn, int bk, int fp32) {
    __shared__ float partial[8][16][8];
    int tid = threadIdx.x, warp = tid / 32, g = tid % 32 / 4, t = tid % 4, j0 = blockIdx.x * 16;
    float sum[4] = {};
    for (int b = warp; b < k / 32; b += 8) {
        int i = b * 32 + 8 * t;
        uint4 a[2] = {};
        float sc[2] = {}, acc[4] = {};
#pragma unroll
        for (int p = 0; p < 2; p++) {
            int j = j0 + g + 8 * p;
            if (j < n) {
                a[p] = unpack<false>(w, size_t(j) * k + i);
                sc[p] = scale_at(s, size_t(j / bn) * ((k - 1) / bk + 1) + i / bk, fp32);
            }
        }
        uint4 in = {};
        if (g < rows)
            in = load8(x + size_t(g) * k + i);
        mma32(acc, a[0], a[1], in);
#pragma unroll
        for (int p = 0; p < 4; p++)
            sum[p] = fmaf(acc[p], sc[p / 2], sum[p]);
    }
#pragma unroll
    for (int p = 0; p < 4; p++)
        partial[warp][g + p / 2 * 8][t * 2 + p % 2] = sum[p];
    __syncthreads();
    int r = tid / 16, j = tid % 16;
    if (r < rows && j0 + j < n) {
        float v = 0;
#pragma unroll
        for (int p = 0; p < 8; p++)
            v += partial[p][j][r];
        y[size_t(r) * n + j0 + j] = v;
    }
}
// ds4_linear_fp8 for UE8M0 1x32 blocks, k % 1024 == 0 and n % 16 == 0. Four iterations of
// loads are in flight before any of them is consumed. The MMA chain and fmaf order are the
// same, so the output is bit-identical.
KERNEL ds4_linear_fp8_x4(const bf *x, const byte *w, const byte *s, bf *y, int rows, int n,
                         int k) {
    constexpr int U = 4;
    __shared__ float partial[8][16][8];
    int tid = threadIdx.x, warp = tid / 32, g = tid % 32 / 4, t = tid % 4, j0 = blockIdx.x * 16;
    float sum[4] = {};
    for (int b0 = warp; b0 < k / 32; b0 += 8 * U) {
        uint2 a[U][2];
        uint4 in[U];
        byte sc[U][2];
#pragma unroll
        for (int u = 0; u < U; u++) {
            int b = b0 + 8 * u, i = b * 32 + 8 * t;
#pragma unroll
            for (int p = 0; p < 2; p++) {
                size_t j = j0 + g + 8 * p;
                a[u][p] = *reinterpret_cast<const uint2 *>(w + j * k + i);
                sc[u][p] = s[j * (k / 32) + b];
            }
            in[u] = make_uint4(0, 0, 0, 0);
            if (g < rows)
                in[u] = load8(x + size_t(g) * k + i);
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            float acc[4] = {};
            mma32(acc, decode8(a[u][0]), decode8(a[u][1]), in[u]);
#pragma unroll
            for (int p = 0; p < 4; p++)
                sum[p] = fmaf(acc[p], ue8(sc[u][p / 2]), sum[p]);
        }
    }
#pragma unroll
    for (int p = 0; p < 4; p++)
        partial[warp][g + p / 2 * 8][t * 2 + p % 2] = sum[p];
    __syncthreads();
    int r = tid / 16, j = tid % 16;
    if (r < rows) {
        float v = 0;
#pragma unroll
        for (int p = 0; p < 8; p++)
            v += partial[p][j][r];
        y[size_t(r) * n + j0 + j] = v;
    }
}
KERNEL ds4_grouped_wo_a_bf16(const bf *x, const bf *w, bf *out, int rows, int groups, int n,
                             int k) {
    int r0 = blockIdx.x * 8, j0 = blockIdx.y * 16, group = blockIdx.z;
    int g = threadIdx.x / 4, t = threadIdx.x % 4;
    float acc[4] = {};
    for (size_t i = t * 8; i < k; i += 32) {
        uint4 a[2] = {}, v = {};
#pragma unroll
        for (int p = 0; p < 2; p++) {
            int j = j0 + g + 8 * p;
            if (j < n)
                a[p] = load8(w + (size_t(group) * n + j) * k + i);
        }
        if (r0 + g < rows)
            v = load8(x + ((size_t(r0) + g) * groups + group) * k + i);
        mma32(acc, a[0], a[1], v);
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
        int j = j0 + g + 8 * (p / 2), r = r0 + 2 * t + p % 2;
        if (r < rows && j < n)
            out[(size_t(r) * groups + group) * n + j] = acc[p];
    }
}
// ds4_grouped_wo_a_bf16 with U iterations of loads in flight, for n % 16 == 0 and
// k % (32 * U) == 0. FP8 weights are rebuilt as the BF16 values that
// ds4_dequant_fp8_to_bf16 stores, so both forms are bit-identical to the plain kernel.
// Scale rows cover 1 << bn_shift weight rows.
template <int U, bool FP8>
static __device__ __forceinline__ void grouped_wo_a(const bf *x, const void *w, const byte *s,
                                                    bf *out, int rows, int groups, int n, int k,
                                                    int bn_shift) {
    int r0 = blockIdx.x * 8, j0 = blockIdx.y * 16, group = blockIdx.z;
    int g = threadIdx.x / 4, t = threadIdx.x % 4;
    float acc[4] = {};
    for (int i0 = t * 8; i0 < k; i0 += 32 * U) {
        uint4 a[U][2], v[U];
        uint2 q[U][2];
        byte sc[U][2];
#pragma unroll
        for (int u = 0; u < U; u++) {
            int i = i0 + 32 * u;
#pragma unroll
            for (int p = 0; p < 2; p++) {
                size_t row = size_t(group) * n + j0 + g + 8 * p;
                if constexpr (FP8) {
                    q[u][p] = *reinterpret_cast<const uint2 *>(static_cast<const byte *>(w) +
                                                               row * k + i);
                    sc[u][p] = s[(row >> bn_shift) * (k / 32) + i / 32];
                } else {
                    a[u][p] = load8(static_cast<const bf *>(w) + row * k + i);
                }
            }
            v[u] = make_uint4(0, 0, 0, 0);
            if (r0 + g < rows)
                v[u] = load8(x + ((size_t(r0) + g) * groups + group) * k + i);
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            if constexpr (FP8) {
#pragma unroll
                for (int p = 0; p < 2; p++)
                    a[u][p] = decode8(q[u][p], ue8(sc[u][p]));
            }
            mma32(acc, a[u][0], a[u][1], v[u]);
        }
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
        int j = j0 + g + 8 * (p / 2), r = r0 + 2 * t + p % 2;
        if (r < rows)
            out[(size_t(r) * groups + group) * n + j] = acc[p];
    }
}
KERNEL ds4_grouped_wo_a_bf16_x4(const bf *x, const bf *w, bf *out, int rows, int groups, int n,
                                int k) {
    grouped_wo_a<4, false>(x, w, nullptr, out, rows, groups, n, k, 0);
}
KERNEL ds4_grouped_wo_a_fp8_x8(const bf *x, const byte *w, const byte *s, bf *out, int rows,
                               int groups, int n, int k, int bn_shift) {
    grouped_wo_a<8, true>(x, w, s, out, rows, groups, n, k, bn_shift);
}
KERNEL ds4_grouped_scalar(const bf *x, const bf *w, bf *out, int rows, int groups, int n, int k) {
    int r = blockIdx.x, j = blockIdx.y, group = blockIdx.z;
    float acc = 0;
    for (size_t i = threadIdx.x; i < k; i += 32)
        acc += float(x[(size_t(r) * groups + group) * k + i]) *
               float(w[(size_t(group) * n + j) * k + i]);
    acc = warp_sum(acc);
    if (!threadIdx.x)
        out[(size_t(r) * groups + group) * n + j] = acc;
}

static __device__ void contract(const bf *res, const float *pre, const float *norm, bf *out, int d,
                                float eps) {
    float ss = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
            v += pre[j] * float(res[j * d + i]);
        bf y(v);
        out[i] = y;
        ss += float(y) * float(y);
    }
    if (norm) {
        float inv = rsqrtf(block_sum(ss) / d + eps);
        for (int i = threadIdx.x; i < d; i += blockDim.x)
            out[i] = float(out[i]) * inv * norm[i];
    }
}
KERNEL ds4_mhc_pre_norm(const bf *res, const float *pre, const float *norm, bf *out, int d,
                        float eps) {
    size_t r = blockIdx.x;
    contract(res + r * 4 * d, pre + r * 4, norm, out + r * d, d, eps);
}
static __device__ float sum4(float v, int step) {
    v += __shfl_xor_sync(0xffffffff, v, step);
    return v + __shfl_xor_sync(0xffffffff, v, 2 * step);
}
// Distribute the 24 long projection rows across SMs even for single-token
// decode. The combination output doubles as scratch until the next launch.
KERNEL ds4_mhc_mixes(const bf *res, const float *fn, const float *scale, const float *base,
                     float *pre, float *post, float *comb, int d, float eps, float hc_eps) {
    size_t r = blockIdx.x;
    int j = blockIdx.y;
    res += r * 4 * d;
    fn += size_t(j) * 4 * d;
    float ss = 0, dot = 0;
    for (int i = threadIdx.x; i < 4 * d; i += blockDim.x) {
        float v = res[i];
        ss += v * v;
        dot += fn[i] * v;
    }
    float inv = rsqrtf(block_sum(ss) / (4 * d) + eps);
    float m = block_sum(dot) * inv * scale[j < 4 ? 0 : j < 8 ? 1 : 2] + base[j];
    if (!threadIdx.x) {
        if (j < 4)
            pre[r * 4 + j] = sigmoid(m) + hc_eps;
        else if (j < 8)
            post[r * 4 + j - 4] = 2 * sigmoid(m);
        else
            comb[r * 16 + j - 8] = m;
    }
}
KERNEL ds4_sinkhorn(float *comb, float hc_eps, int iters) {
    int tid = threadIdx.x;
    comb += size_t(blockIdx.x) * 16;
    float a = comb[tid % 16];
    __syncwarp();
    float mx = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    a = expf(a - mx);
    a = a / sum4(a, 1) + hc_eps;
    a /= sum4(a, 4) + hc_eps;
    for (int i = 1; i < iters; i++) {
        a /= sum4(a, 1) + hc_eps;
        a /= sum4(a, 4) + hc_eps;
    }
    if (tid < 16)
        comb[tid] = a;
}
KERNEL ds4_hc_head_norm(const bf *res, const float *fn, const float *scale, const float *base,
                        const float *norm, bf *out, int d, float eps, float hc_eps) {
    size_t r = blockIdx.x;
    res += r * 4 * d;
    float ss = 0, dots[4] = {};
    for (int i = threadIdx.x; i < 4 * d; i += blockDim.x) {
        float v = res[i];
        ss += v * v;
#pragma unroll
        for (int j = 0; j < 4; j++)
            dots[j] += fn[size_t(j) * 4 * d + i] * v;
    }
    float inv = rsqrtf(block_sum(ss) / (4 * d) + eps);
    __shared__ float pre[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float m = block_sum(dots[j]) * inv * scale[0] + base[j];
        if (!threadIdx.x)
            pre[j] = sigmoid(m) + hc_eps;
    }
    __syncthreads();
    contract(res, pre, norm, out + r * d, d, eps);
}

KERNEL ds4_stream_mean_bf16(const bf *res, bf *out, int d) {
    int i = blockIdx.y * blockDim.x + threadIdx.x, t = blockIdx.x;
    if (i >= d)
        return;
    float sum = 0;
    for (int s = 0; s < 4; ++s)
        sum += float(res[(size_t(t) * 4 + s) * d + i]);
    out[size_t(t) * d + i] = sum * .25f;
}

KERNEL ds4_stream_mean_tap(const bf *h, bf *taps, int d, int n_taps, int slot) {
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= d)
        return;
    size_t row = blockIdx.x;
    float sum = 0;
    for (int s = 0; s < 4; ++s)
        sum += float(h[(row * 4 + s) * d + c]);
    taps[(row * n_taps + slot) * d + c] = __float2bfloat16_rn(sum * .25f);
}

KERNEL ds4_mhc_post(const bf *res, const bf *x, const float *post, const float *comb, bf *out,
                    int d) {
    int i = blockIdx.y * blockDim.x + threadIdx.x, t = blockIdx.x;
    if (i >= d)
        return;
    float v[4];
    for (int s = 0; s < 4; ++s)
        v[s] = res[(size_t(t) * 4 + s) * d + i];
    for (int j = 0; j < 4; ++j) {
        float y = 0;
        for (int s = 0; s < 4; ++s)
            y += comb[size_t(t) * 16 + s * 4 + j] * v[s];
        out[(size_t(t) * 4 + j) * d + i] =
            y + post[size_t(t) * 4 + j] * float(x[size_t(t) * d + i]);
    }
}

// RNE in the normal range by discarding low mantissa bits. E4M3 subnormals
// have a fixed step of 2^-9. E2M1 midpoints alternate ties down and up.
static __device__ float round8(float x) {
    float a = fminf(fabsf(x), 448.f);
    unsigned u = __float_as_uint(a);
    float v = a < 0x1p-6f ? __float2int_rn(a * 512.f) / 512.f
                          : __uint_as_float((u + 0x7ffffu + ((u >> 20) & 1)) & 0xfff00000u);
    return copysignf(v, x);
}
static __device__ float round4(float x) {
    float a = fabsf(x);
    float v = a <= .25f    ? 0.f
              : a < .75f   ? .5f
              : a <= 1.25f ? 1.f
              : a < 1.75f  ? 1.5f
              : a <= 2.5f  ? 2.f
              : a < 3.5f   ? 3.f
              : a <= 5.f   ? 4.f
                           : 6.f;
    return copysignf(v, x);
}
static __device__ float pow2ceil(float x) {
    return __uint_as_float((__float_as_uint(x) + 0x7fffff) & 0x7f800000);
}
static __device__ float qat(float x, int block, bool fp4) {
    __shared__ float maxima[32];
    float a = fabsf(x);
    for (int b = block == 16 ? 8 : 16; b; b /= 2)
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, b));
    if (block >= 64) {
        if (threadIdx.x % 32 == 0)
            maxima[threadIdx.x / 32] = a;
        __syncthreads();
        int warp = threadIdx.x / 32;
        a = fmaxf(a, maxima[warp ^ 1]);
        if (block == 128)
            a = fmaxf(a, fmaxf(maxima[warp ^ 2], maxima[warp ^ 3]));
    }
    if (!fp4) {
        float s = pow2ceil(fmaxf(a, 1e-4f) / 448.f);
        return round8(x / s) * s;
    }
    float s = block == 16 ? round8(fmaxf(a, 6.f / 512.f) / 6.f)
                          : pow2ceil(fmaxf(a, 6.f * 0x1p-126f) / 6.f);
    return round4(x / s) * s;
}
KERNEL ds4_quant(bf *x, int stride, int active, int block, int fp4) {
    int i = blockIdx.y * 256 + threadIdx.x;
    x += size_t(blockIdx.x) * stride;
    float y = qat(i < active ? float(x[i]) : 0.f, block, fp4);
    if (i < active)
        x[i] = y;
}

static __device__ float rotate(float x, int d, const float *cs, bool inverse) {
    int i = threadIdx.x;
    if (i < d - 64)
        return x;
    int j = (i - d + 64) / 2;
    float v = __shfl_xor_sync(0xffffffff, x, 1);
    float s = inverse ? -cs[j + 32] : cs[j + 32];
    return float(bf(x * cs[j] + (i & 1 ? v : -v) * s));
}
static __device__ float hadamard(float x) {
    __shared__ float tile[128];
    int i = threadIdx.x;
#pragma unroll
    for (int b = 1; b < 32; b *= 2) {
        float other = __shfl_xor_sync(0xffffffff, x, b);
        x = (i & b) ? other - x : x + other;
    }
    tile[i] = x;
    __syncthreads();
    float a = tile[i % 32], b = tile[i % 32 + 32], c = tile[i % 32 + 64], d = tile[i % 32 + 96];
    float lo = (i & 32) ? a - b : a + b, hi = (i & 32) ? c - d : c + d;
    return float(bf(((i & 64) ? lo - hi : lo + hi) * 0.08838834764831844f));
}
KERNEL ds4_prep(bf *x, const int *pos, const float *cs, int cap, float eps, int norm, int inverse,
                int quant, int rotate_idx) {
    int t = blockIdx.x, p = pos[t], i = threadIdx.x, d = blockDim.x;
    if (unsigned(p) >= unsigned(cap))
        return;
    x += (size_t(t) * gridDim.y + blockIdx.y) * d;
    float v = x[i];
    if (norm)
        v = float(bf(v * rsqrtf(block_sum(v * v) / d + eps)));
    v = rotate(v, d, cs + size_t(p) * 64, inverse);
    if (rotate_idx)
        v = hadamard(v);
    if (quant)
        v = qat(v, 32, d == 128);
    x[i] = v;
}

KERNEL ds4_snapshot(const bf *ring, bf *history) {
    size_t i = size_t(blockIdx.x) * 512 + threadIdx.x;
    history[i] = ring[i];
}
KERNEL ds4_win_kv_insert(const bf *kv, const float *norm, const int *pos, const float *cs, bf *ring,
                         bf *linear, int cap, int window, float eps, int v41) {
    int t = blockIdx.x, i = threadIdx.x, p = pos[t];
    if (unsigned(p) >= unsigned(cap))
        return;
    size_t off = size_t(t) * 512 + i;
    float v = kv[off];
    v = float(bf(v * rsqrtf(block_sum(v * v) / 512 + eps) * norm[i]));
    v = rotate(v, 512, cs + size_t(p) * 64, false);
    float q = qat(v, v41 ? 32 : 64, false);
    bf y(v41 || i < 448 ? q : v);
    if (linear)
        linear[off] = y;
    if (gridDim.x - t <= window)
        ring[size_t(p % window) * 512 + i] = y;
}

// Draft rows stay private to the block and never enter the main KV ring.
KERNEL ds4_dspark_kv_prep(bf *kv, const float *norm, const int *pos, const float *cs, int cap,
                          float eps) {
    int p = pos[blockIdx.x], i = threadIdx.x;
    if (unsigned(p) >= unsigned(cap))
        return;
    kv += size_t(blockIdx.x) * 512;
    float v = kv[i];
    v = float(bf(v * rsqrtf(block_sum(v * v) / 512 + eps) * norm[i]));
    v = rotate(v, 512, cs + size_t(p) * 64, false);
    kv[i] = qat(v, 32, false);
}

// Pool before publishing state. A negative chunk-relative row refers to either
// the partial current group or (CSA) the complete preceding group.
struct Pool {
    const float *kv, *score, *ape, *old_kv, *old_score;
    int start, ratio, width;
    __device__ float read(int p, int col, bool gate) const {
        int slot = p % ratio;
        if (p < start) {
            if (ratio == 4 && p / ratio == start / ratio)
                slot += ratio;
            return (gate ? old_score : old_kv)[slot * width + col];
        }
        size_t i = size_t(p - start) * width + col;
        return gate ? score[i] + (ape ? ape[slot * width + col] : 0.f) : kv[i];
    }
};
KERNEL ds4_compress_pool(const float *kv, const float *score, const float *ape, const int *pos,
                         const float *old_kv, const float *old_score, const float *norm, bf *out,
                         int rows, int ratio, float eps) {
    int start = pos[0], d = blockDim.x, i = threadIdx.x;
    if (start < 0 || start > INT_MAX - rows)
        return;
    int group = start / ratio + blockIdx.x;
    if (group >= (start + rows) / ratio)
        return;
    bool overlap = ratio == 4;
    Pool src{kv, score, ape, old_kv, old_score, start, ratio, overlap ? 2 * d : d};
    int first = group * ratio, begin = overlap && group ? first - ratio : first,
        end = first + ratio;
    float mx = -CUDART_INF_F, num = 0, den = 0;
    for (int p = begin; p < end; p++)
        mx = fmaxf(mx, src.read(p, i + (overlap && p >= first ? d : 0), true));
    for (int p = begin; p < end; p++) {
        int col = i + (overlap && p >= first ? d : 0);
        float e = expf(src.read(p, col, true) - mx);
        num += e * src.read(p, col, false);
        den += e;
    }
    float v = float(bf(num / den));
    out[size_t(blockIdx.x) * d + i] = v * rsqrtf(block_sum(v * v) / d + eps) * norm[i];
}
KERNEL ds4_compress_state(const float *kv, const float *score, const float *ape, const int *pos,
                          float *state, float *scores, int rows, int ratio, int width) {
    int start = pos[0], slot = blockIdx.x, col = blockIdx.y * 256 + threadIdx.x;
    if (start < 0 || start > INT_MAX - rows || col >= width)
        return;
    int end = start + rows;
    int i = slot * width + col, cur = i + (ratio == 4 ? ratio * width : 0);
    // One owner per (slot,column) handles both halves. Publish the last full
    // group before overwriting any partial slots still needed to assemble it.
    if (ratio == 4 && end / ratio > start / ratio) {
        int p = (end / ratio - 1) * ratio + slot;
        if (p < start) {
            state[i] = state[cur];
            scores[i] = scores[cur];
        } else {
            size_t src = size_t(p - start) * width + col;
            state[i] = kv[src];
            scores[i] = score[src] + ape[i];
        }
    }
    int last = end - 1 - ((end - 1) % ratio - slot + ratio) % ratio;
    if (last >= start) {
        size_t src = size_t(last - start) * width + col;
        state[cur] = kv[src];
        scores[cur] = score[src] + (ape ? ape[i] : 0.f);
    }
}
KERNEL ds4_direct_norm(const bf *kv, const float *norm, bf *out, float eps) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    float x = kv[i];
    out[i] = x * rsqrtf(block_sum(x * x) / blockDim.x + eps) * norm[threadIdx.x];
}
KERNEL ds4_compress_store_kv(const bf *x, const int *pos, const float *cs, bf *cache, int rows,
                             int ratio, int cap, int capacity, int v41) {
    int start = pos[0], i = threadIdx.x, d = blockDim.x;
    if (start < 0 || start > INT_MAX - rows)
        return;
    int group = start / ratio + blockIdx.x;
    if (group >= (start + rows) / ratio || group >= capacity || group * ratio >= cap)
        return;
    float v = x[size_t(blockIdx.x) * d + i];
    v = rotate(v, d, cs + size_t(group) * ratio * 64, false);
    if (d == 128) {
        if (!v41)
            v = hadamard(v);
        v = qat(v, 32, true);
    } else if (v41)
        v = qat(v, 16, true);
    else {
        float q = qat(v, 64, false);
        if (i < 448)
            v = q;
    }
    cache[size_t(group) * d + i] = v;
}

static __device__ int reachable(int pos, int ratio, int capacity) {
    return pos < 0 ? 0 : min((unsigned(pos) + 1) / unsigned(ratio), unsigned(capacity));
}
// Sixteen keys per warp, eight heads per MMA tile. Reduce four lane pairs
// of rectified dot products into the two position scores owned by each quad.
KERNEL ds4_idx_score(const bf *q, const bf *keys, const bf *weight, const int *pos,
                     const byte *mask, float *scores, int heads, int width, int ratio, int rows) {
    dsa_tc::index<false>(q, keys, weight, nullptr, pos, mask, scores, heads, width, ratio,
                         rows, 0, 0, nullptr, 0, nullptr, width);
}
static __device__ unsigned ordered(float x) {
    unsigned u = __float_as_uint(x);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}
struct Ranking {
    const float *s;
    int len;
    bool blocks;
    __device__ uint64_t key(int j) const {
        float x = -CUDART_INF_F;
        if (blocks) {
            if (len && j == (len - 1) / 8)
                return UINT64_MAX;
#pragma unroll
            for (int i = 0; i < 8; i++)
                if (8 * j + i < len)
                    x = fmaxf(x, s[8 * j + i]);
        } else if (j < len)
            x = s[j];
        if (isnan(x) || x == -CUDART_INF_F)
            return 0;
        return (uint64_t(ordered(x == 0 ? 0.f : x)) << 32) | ~unsigned(j);
    }
};
// Unique rank keys let both selectors use the same bounded-memory cutoff.
// A second, stable ballot scan emits positions in increasing order.
KERNEL ds4_select(const float *scores, const int *pos, byte *mask, int *idx, int width, int ratio,
                  int k, int offset) {
    int t = blockIdx.x, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int len = reachable(pos[t], ratio, width);
    Ranking rank{scores + size_t(t) * width, len, mask != nullptr};
    int n = mask ? (len + 7) / 8 : len;
    __shared__ unsigned bins[256];
    __shared__ uint64_t cut;
    __shared__ int need, count, base[8];
    if (!tid) {
        cut = 0;
        need = k;
        count = 0;
    }
    __syncthreads();
    uint64_t prefix = 0;
    if (n > k)
        for (int shift = 56; shift >= 0; shift -= 8) {
            bins[tid] = 0;
            __syncthreads();
            for (int j = tid; j < n; j += 256) {
                uint64_t key = rank.key(j);
                if ((key & prefix) == cut)
                    atomicAdd(bins + ((key >> shift) & 255), 1u);
            }
            __syncthreads();
            if (!tid) {
                for (int b = 255; b >= 0; b--) {
                    if (need <= int(bins[b])) {
                        cut |= uint64_t(b) << shift;
                        break;
                    }
                    need -= bins[b];
                }
            }
            prefix |= uint64_t(255) << shift;
            __syncthreads();
        }
    if (mask) {
        mask += size_t(t) * width;
        for (int j = tid; j < (width + 7) / 8; j += 256) {
            uint64_t key = rank.key(j);
            bool keep = key && key >= cut;
#pragma unroll
            for (int p = 0; p < 8; p++)
                if (j * 8 + p < width)
                    mask[j * 8 + p] = keep;
        }
    } else {
        idx += size_t(t) * k;
        for (int i = 0; i < n; i += 256) {
            int j = i + tid;
            uint64_t key = j < n ? rank.key(j) : 0;
            bool keep = key && key >= cut;
            unsigned vote = __ballot_sync(0xffffffff, keep);
            if (!lane)
                base[warp] = __popc(vote);
            __syncthreads();
            if (!tid)
                for (int w = 0; w < 8; w++) {
                    int num = base[w];
                    base[w] = count;
                    count += num;
                }
            __syncthreads();
            if (keep)
                idx[base[warp] + __popc(vote & ((1u << lane) - 1))] = j + offset;
            __syncthreads();
        }
        for (int j = count + tid; j < k; j += 256)
            idx[j] = -1;
    }
}

static __device__ __forceinline__ void attend_key(const float *query, const bf *v, float *acc,
                                                   float &mx, float &den) {
    int lane = threadIdx.x % 32;
    float vals[16], dot = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        vals[i] = v[32 * i + lane];
        dot += query[i] * vals[i];
    }
    float score = warp_sum(dot) * 0.04419417382415922f;
    float next = fmaxf(mx, score), old = expf(mx - next), weight = expf(score - next);
#pragma unroll
    for (int i = 0; i < 16; i++)
        acc[i] = acc[i] * old + weight * vals[i];
    mx = next;
    den = den * old + weight;
}

// Each warp owns a disjoint subsequence. Merge in a common max frame and
// include the sink exactly once, including rows with no valid cache entries.
static __device__ __forceinline__ void finish_attention(const float *acc, float mx, float den,
                                                        const float *sink, bf *out, size_t row) {
    int h = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float maxes[8], sums[8], values[8][512];
    if (!lane) {
        maxes[warp] = mx;
        sums[warp] = den;
    }
#pragma unroll
    for (int i = 0; i < 16; i++)
        values[warp][32 * i + lane] = acc[i];
    __syncthreads();
    float global = fmaxf(sink[h], -1e30f);
    for (int i = 0; i < 8; i++)
        global = fmaxf(global, maxes[i]);
    float total = expf(sink[h] - global), a = 0, b = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float f = sums[i] ? expf(maxes[i] - global) : 0;
        total += sums[i] * f;
        a += values[i][threadIdx.x] * f;
        b += values[i][threadIdx.x + 256] * f;
    }
    out[row + threadIdx.x] = total ? a / total : 0.f;
    out[row + threadIdx.x + 256] = total ? b / total : 0.f;
}

KERNEL ds4_sparse_attend(const bf *q, const bf *ring, const bf *linear, const bf *comp,
                         const int *idx, const float *sink, const int *pos, bf *out, int window,
                         int capacity, int ratio, int topk, int offset, int linear_rows) {
    int t = blockIdx.x, h = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int p = pos[t], first = pos[0];
    size_t row = (size_t(t) * gridDim.y + h) * 512;
    float query[16], acc[16] = {};
#pragma unroll
    for (int i = 0; i < 16; i++)
        query[i] = q[row + 32 * i + lane];
    int len = reachable(p, ratio, capacity);
    int nc = idx ? topk : len, nw = p < 0 ? 0 : min(unsigned(p) + 1, unsigned(window));
    float mx = -CUDART_INF_F, den = 0;
    for (int j = warp; j < nw + nc; j += 8) {
        const bf *v;
        if (j < nw) {
            int key = p - (nw - 1 - j);
            if (linear && (!ring || key >= first)) {
                unsigned r = ring ? unsigned(key) - unsigned(first) : unsigned(key);
                if (r >= unsigned(linear_rows))
                    continue;
                v = linear + size_t(r) * 512;
            } else
                v = ring + size_t(key % window) * 512;
        } else {
            int key = j - nw;
            if (idx) {
                int raw = idx[size_t(t) * topk + key];
                if (raw < offset)
                    continue;
                key = raw - offset;
            }
            if (key >= len)
                continue;
            v = comp + size_t(key) * 512;
        }
        attend_key(query, v, acc, mx, den);
    }
    finish_attention(acc, mx, den, sink, out, row);
}

// Every draft query sees the same physical ring prefix and the entire draft, in that order.
KERNEL ds4_dspark_attend(const bf *q, const bf *ring, const bf *draft_kv, const float *sink,
                         bf *out, int valid_ring) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    size_t row = (size_t(blockIdx.x) * gridDim.y + blockIdx.y) * 512;
    float query[16], acc[16] = {};
#pragma unroll
    for (int i = 0; i < 16; i++)
        query[i] = q[row + 32 * i + lane];
    float mx = -CUDART_INF_F, den = 0;
    for (int j = warp; j < valid_ring + int(gridDim.x); j += 8) {
        const bf *v = j < valid_ring ? ring + size_t(j) * 512
                                     : draft_kv + size_t(j - valid_ring) * 512;
        attend_key(query, v, acc, mx, den);
    }
    finish_attention(acc, mx, den, sink, out, row);
}

KERNEL ds4_engram_gate_add(bf *h, const bf *kv, const float *qk, const byte *mask, int d,
                           float eps) {
    int r = blockIdx.x, s = blockIdx.y;
    if (mask && !mask[r])
        return;
    h += (size_t(r) * 4 + s) * d;
    const bf *k = kv + (size_t(r) * 5 + s) * d, *v = kv + (size_t(r) * 5 + 4) * d;
    float a = 0, b = 0, dot = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float x = h[i], y = k[i];
        a += x * x;
        b += y * y;
        dot += x * qk[s * d + i] * y;
    }
    float inv = rsqrtf(block_sum(a) / d + eps);
    inv *= rsqrtf(block_sum(b) / d + eps);
    dot = block_sum(dot) * inv * rsqrtf(float(d));
    float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
    for (int i = threadIdx.x; i < d; i += blockDim.x)
        h[i] = float(h[i]) + gate * float(v[i]);
}

KERNEL ds4_router_sqrtsoftplus(const float *logits, const float *bias, const float *vl,
                               const byte *image, const int *table, const int *tokens, int *ids,
                               float *weights, int experts, int k, int vocab, float temp,
                               float scale, float eps, int norm) {
    int r = blockIdx.x, tid = threadIdx.x;
    if (vl && image[r])
        bias = vl;
    __shared__ float scores[512];
    __shared__ uint64_t best[16];
    __shared__ int selected[32];
    uint64_t key = 0;
    if (tid < experts) {
        float x = logits[size_t(r) * experts + tid] / temp;
        float v = isfinite(x) ? sqrtf(fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)))) : 0.f;
        scores[tid] = v;
        float b = bias ? bias[tid] : 0.f;
        if (!isnan(x) && x != CUDART_INF_F && isfinite(b))
            key = (uint64_t(ordered(v + b)) << 32) | ~unsigned(tid);
    }
    __syncthreads();
    if (table) {
        if (tid < k) {
            int token = tokens[r];
            int e = unsigned(token) < unsigned(vocab) ? table[size_t(token) * k + tid] : -1;
            selected[tid] = unsigned(e) < unsigned(experts) ? e : -1;
        }
        __syncthreads();
    } else {
        for (int j = 0; j < k; j++) {
            uint64_t m = key;
            for (int b = 16; b; b /= 2)
                m = max(m, __shfl_xor_sync(0xffffffff, m, b));
            if (tid % 32 == 0)
                best[tid / 32] = m;
            __syncthreads();
            if (tid < 32) {
                m = tid < blockDim.x / 32 ? best[tid] : 0;
                for (int b = 16; b; b /= 2)
                    m = max(m, __shfl_xor_sync(0xffffffff, m, b));
                if (!tid)
                    selected[j] = m ? int(~unsigned(m)) : -1;
            }
            __syncthreads();
            if (tid == selected[j])
                key = 0;
        }
    }
    if (tid < 32) {
        int e = tid < k ? selected[tid] : -1;
        float w = e >= 0 ? scores[e] : 0.f;
        float total = warp_sum(w);
        if (norm && k > 1)
            w = total > 0 ? w / (total + eps) : 0.f;
        if (tid < k) {
            ids[size_t(r) * k + tid] = e;
            weights[size_t(r) * k + tid] = w * scale;
        }
    }
}
static __device__ float swiglu(float g, float u, float limit, float w) {
    if (limit > 0) {
        g = fminf(g, limit);
        u = fmaxf(-limit, fminf(u, limit));
    }
    return (g * sigmoid(g)) * u * w;
}
KERNEL ds4_swiglu_clamped_bf16(const bf *g, const bf *u, const float *w, bf *out, int d,
                               float limit) {
    int j = blockIdx.y * 256 + threadIdx.x;
    size_t i = size_t(blockIdx.x) * d + j;
    if (j < d)
        out[i] = swiglu(g[i], u[i], limit, w ? w[blockIdx.x] : 1.f);
}

KERNEL ds4_bf16_swiglu_split(const bf *gate_up, bf *out, unsigned inter) {
    size_t row = size_t(blockIdx.x) * inter;
    for (unsigned j = blockIdx.y * blockDim.x + threadIdx.x; j < inter;
         j += gridDim.y * blockDim.x) {
        float g = gate_up[2 * row + j], u = gate_up[2 * row + inter + j];
        float silu = float(__float2bfloat16_rn(g / (1.f + expf(-g))));
        out[row + j] = __float2bfloat16_rn(silu * u);
    }
}

// F.unfold orders each patch by (channel, dy, dx), including right/bottom padding.
KERNEL ds4_aligner_unfold_bf16(const bf *x, bf *out, unsigned nh, unsigned nw, unsigned d,
                               unsigned r, unsigned tiles_w, unsigned width) {
    unsigned y0 = blockIdx.x / tiles_w * r, x0 = blockIdx.x % tiles_w * r;
    for (unsigned col = blockIdx.y * blockDim.x + threadIdx.x; col < width;
         col += gridDim.y * blockDim.x) {
        unsigned y = y0 + col / r % r, xcol = x0 + col % r, c = col / (r * r);
        out[size_t(blockIdx.x) * width + col] =
            y < nh && xcol < nw ? x[(size_t(y) * nw + xcol) * d + c] : bf(0.f);
    }
}

KERNEL ds4_map_expert_slots(const int *ids, const int *map, int *slots, const int *layer_inters,
                            int *inters, int routes, int experts) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < routes) {
        int id = ids[i];
        bool valid = unsigned(id) < unsigned(experts);
        slots[i] = valid ? map[id] : -1;
        if (inters)
            inters[i] = valid ? layer_inters[id] : 0;
    }
}

template <bool FP4>
static __device__ float mx_dot(const bf *x, const byte *w, int n, int k, int j) {
    const byte *sc = w + size_t(n) * (FP4 ? k / 2 : k) + size_t(j) * (k / 32);
    float acc = 0;
    for (int i = threadIdx.x % 32 * 8; i < k; i += 256) {
        uint4 a = load8(x + i), b = unpack<FP4>(w, size_t(j) * k + i);
        unsigned aa[] = {a.x, a.y, a.z, a.w}, bb[] = {b.x, b.y, b.z, b.w};
        float dot = 0;
#pragma unroll
        for (int p = 0; p < 4; p++) {
            dot += __uint_as_float(aa[p] << 16) * __uint_as_float(bb[p] << 16);
            dot += __uint_as_float(aa[p] & 0xffff0000) * __uint_as_float(bb[p] & 0xffff0000);
        }
        acc += dot * ue8(sc[i / 32]);
    }
    return warp_sum(acc);
}
// Resident slabs contain hot slots followed by potentially smaller cold slots.
// Staged slabs use just the first region. Check device-supplied widths before reading.
template <bool FP4>
static __device__ __forceinline__ const byte *mx_slot(const byte *w, int slot, int capacity, int hot,
                                                      size_t stride, size_t cold, int n, int k) {
    size_t bytes = size_t(n) * (k / 32) * (FP4 ? 17 : 33);
    if (hot == 0 && cold == 128 ? size_t(slot) * 128 + bytes > size_t(capacity) * 128
                                 : bytes > (slot < hot ? stride : cold))
        return nullptr;
    return w + size_t(min(slot, hot)) * stride + size_t(max(slot - hot, 0)) * cold;
}

template <bool FP4, bool Gate>
static __device__ void decode(const bf *x, const byte *w, const byte *up, const int *slots,
                              const int *inters, const float *weights, bf *out, int n, int k,
                              int topk, int capacity, int hot, size_t stride, size_t cold,
                              size_t up_stride, size_t up_cold, float limit) {
    int j = blockIdx.x * 4 + threadIdx.x / 32, r = blockIdx.y;
    if (j >= n)
        return;
    float y = 0;
    for (int i = 0; i < (Gate ? 1 : topk); i++) {
        int route = Gate ? r : r * topk + i, slot = slots[route];
        int en = Gate && inters ? inters[route] : n;
        int ek = !Gate && inters ? inters[route] : k;
        if (unsigned(slot) >= unsigned(capacity) || j >= en || en > n || ek <= 0 || ek > k ||
            (inters && (Gate ? en : ek) % 32))
            continue;
        const byte *mat = mx_slot<FP4>(w, slot, capacity, hot, stride, cold, en, ek);
        if (!mat)
            continue;
        const bf *a = x + size_t(Gate ? r / topk : route) * k;
        float v = mx_dot<FP4>(a, mat, en, ek, j);
        float weight = weights ? weights[route] : 1.f;
        if constexpr (Gate) {
            const byte *u = mx_slot<FP4>(up, slot, capacity, hot, up_stride, up_cold, en, ek);
            if (u)
                y = swiglu(float(bf(v)), float(bf(mx_dot<FP4>(a, u, en, ek, j))), limit, weight);
        } else
            y += v * weight;
    }
    // The following QAT pass reads every column, including a skipped gate tail.
    if (threadIdx.x % 32 == 0)
        out[size_t(r) * n + j] = y;
}

template <bool FP4>
static __device__ __forceinline__ void mx_tile(const byte *w, uint4 x, int n, int k, int j, int col,
                                               float *sum) {
    float acc[4] = {};
    mma32(acc, unpack<FP4>(w, size_t(j) * k + col), unpack<FP4>(w, size_t(j + 8) * k + col), x);
    const byte *sc = w + size_t(n) * (FP4 ? k / 2 : k);
#pragma unroll
    for (int i = 0; i < 4; i++)
        sum[i] += acc[i] * ue8(sc[size_t(j + i / 2 * 8) * (k / 32) + col / 32]);
}
template <bool FP4, bool Gate>
static __device__ void grouped(const bf *x, const byte *w, const byte *up, const int *slots,
                               const int *inters, const int *offsets, const int *active,
                               const int *tokens,
                               const float *weights, bf *out, float *sq, unsigned *max_ord,
                               int rows, int routes, int n, int k, int capacity, int hot,
                               size_t stride, size_t cold, size_t up_stride, size_t up_cold,
                               float limit) {
    int group = blockIdx.y;
    if (group >= *active)
        return;
    int slot = slots[group], beg = offsets[group], end = offsets[group + 1];
    if (beg < 0 || end > routes || beg >= end)
        return;
    int en = Gate && inters ? inters[group] : n;
    int ek = !Gate && inters ? inters[group] : k;
    // A 32-aligned width always covers the entire 16-row MMA tile or none of it.
    bool hit = unsigned(slot) < unsigned(capacity) && int(blockIdx.x) * 16 < en && en <= n &&
               ek > 0 && ek <= k && (!inters || (Gate ? en : ek) % 32 == 0);
    if (hit) {
        w = mx_slot<FP4>(w, slot, capacity, hot, stride, cold, en, ek);
        if (Gate)
            up = mx_slot<FP4>(up, slot, capacity, hot, up_stride, up_cold, en, ek);
        hit = w && (!Gate || up);
    }
    int g = threadIdx.x / 4, t = threadIdx.x % 4, j = blockIdx.x * 16 + g;
    for (int m = beg + 8 * blockIdx.z; m < end; m += 8 * gridDim.z) {
        int token = m + g < end ? (Gate ? tokens[m + g] : m + g) : -1;
        bool valid = unsigned(token) < unsigned(Gate ? rows : routes);
        float a[4] = {}, b[4] = {};
        for (int col = t * 8; hit && col < ek; col += 32) {
            uint4 v = {};
            if (valid)
                v = load8(x + size_t(token) * k + col);
            mx_tile<FP4>(w, v, en, ek, j, col, a);
            if (Gate)
                mx_tile<FP4>(up, v, en, ek, j, col, b);
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int route = m + 2 * t + r;
            if (route < end) {
                float weight = weights ? weights[route] : 1.f;
#pragma unroll
                for (int p = r; p < 4; p += 2) {
                    float y = Gate ? swiglu(float(bf(a[p])), float(bf(b[p])), limit, weight)
                                   : a[p] * weight;
                    out[size_t(route) * n + j + p / 2 * 8] = hit ? y : 0.f;
                }
            }
            if (!Gate && sq) {
                float norm = a[r] * a[r] + a[r + 2] * a[r + 2], mx = fmaxf(a[r], a[r + 2]);
                for (int bit = 16; bit >= 4; bit /= 2) {
                    norm += __shfl_xor_sync(0xffffffff, norm, bit);
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, bit));
                }
                if (!g && route < end) {
                    atomicAdd(sq + route, norm);
                    atomicMax(max_ord + route, ordered(mx));
                }
            }
        }
    }
}

#define EXPERTS(prefix, fp4)                                                                       \
    KERNEL prefix##_gate_up_swiglu(                                                                \
        const bf *x, const byte *w, const byte *up, const int *slots, const int *inters,           \
        const float *weights, bf *out, int n, int k, int topk, int cap, int hot, size_t stride,    \
        size_t cold, size_t up_stride, size_t up_cold, float limit) {                              \
        decode<fp4, true>(x, w, up, slots, inters, weights, out, n, k, topk, cap, hot, stride,     \
                          cold, up_stride, up_cold, limit);                                        \
    }                                                                                              \
    KERNEL prefix##_down_reduce(                                                                   \
        const bf *x, const byte *w, const int *slots, const int *inters, const float *weights,     \
        bf *out, int n, int k, int topk, int cap, int hot, size_t stride, size_t cold) {           \
        decode<fp4, false>(x, w, nullptr, slots, inters, weights, out, n, k, topk, cap, hot,       \
                           stride, cold, 0, 0, 0);                                                 \
    }                                                                                              \
    KERNEL prefix##_pf_gate_up_swiglu(                                                             \
        const bf *x, const byte *w, const byte *up, const int *slots, const int *inters,           \
        const int *offsets, const int *active, const int *tokens, const float *weights, bf *out,   \
        int rows, int routes, int n, int k, int cap, int hot, size_t stride, size_t cold,          \
        size_t up_stride, size_t up_cold, float limit) {                                           \
        grouped<fp4, true>(x, w, up, slots, inters, offsets, active, tokens, weights, out, nullptr,\
                           nullptr, rows, routes, n, k, cap, hot, stride, cold, up_stride,         \
                           up_cold, limit);                                                        \
    }                                                                                              \
    KERNEL prefix##_pf_down(                                                                       \
        const bf *x, const byte *w, const int *slots, const int *inters, const int *offsets,       \
        const int *active, const float *weights, bf *out, float *sq, unsigned *mx, int routes,     \
        int n, int k, int cap, int hot, size_t stride, size_t cold) {                              \
        grouped<fp4, false>(x, w, nullptr, slots, inters, offsets, active, nullptr, weights, out,  \
                            sq, mx, 0, routes, n, k, cap, hot, stride, cold, 0, 0, 0);             \
    }
EXPERTS(ds4_mxfp4_moe, true)
EXPERTS(ds4_mxfp8_moe, false)
