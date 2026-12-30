#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include "qwen4_rotary.cuh"
#include "tiered_kv_common.cuh"
#include "qwen4_routes.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

namespace {
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ float warp_sum(float x) {
    for (int s = 16; s; s >>= 1)
        x += __shfl_down_sync(0xffffffff, x, s);
    return x;
}

// Lane i owns dot product i at the end. At each stage send the half our
// partner keeps and add in the same lower-lane-first order as warp_sum.
template<int Span>
__device__ __forceinline__ void q4_reduce_outputs(float (&sums)[32], unsigned lane) {
    constexpr int half_span = Span / 2;
    const bool upper = (lane & half_span) != 0;
    #pragma unroll
    for (int i = 0; i < half_span; ++i) {
        float lo = sums[i], hi = sums[i + half_span];
        float other = __shfl_xor_sync(0xffffffff, upper ? lo : hi, half_span);
        sums[i] = upper ? other + hi : lo + other;
    }
    if constexpr (half_span > 1) q4_reduce_outputs<half_span>(sums, lane);
}

__device__ float linear_output(float v, int mode) {
    if (mode == 1) {
        v *= .25f;
        v *= sigmoid(v);
    }
    if (mode == 2)
        v = 2.f * sigmoid(.25f * v);
    return mode == 3 ? __half2float(__float2half_rn(v)) : v;
}

// All 256 threads participate. Broadcast the sum to every lane.
__device__ float block_sum(float x) {
    __shared__ float sums[8];
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0)
        sums[threadIdx.x >> 5] = x;
    __syncthreads();
    if (threadIdx.x < 32) {
        x = warp_sum(threadIdx.x < 8 ? sums[threadIdx.x] : 0.f);
        if (!threadIdx.x)
            sums[0] = x;
    }
    __syncthreads();
    return sums[0];
}
} // namespace

// A warp computes four rows and several consecutive output features. Each input
// value serves multiple features and each weight serves four rows. A single dot
// keeps the original lane-local FP32 FMA order and final warp reduction.
template<int Outputs, class Input>
__device__ __forceinline__ void q4_linear_tile(const Input* x, const half* w, float* y,
                                                int inputs, int outputs, int mode) {
    const int o = (blockIdx.x * 4 + threadIdx.x / 32) * Outputs;
    if (o >= outputs) return;
    const int row = blockIdx.y * 4, lane = threadIdx.x % 32;
    float sums[4][Outputs] = {};
    for (int i = lane; i < inputs; i += 32) {
        float weights[Outputs];
        #pragma unroll
        for (int j = 0; j < Outputs; ++j)
            weights[j] = __half2float(w[(o + j) * inputs + i]);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float value = x[(row + r) * inputs + i];
            #pragma unroll
            for (int j = 0; j < Outputs; ++j)
                sums[r][j] = fmaf(value, weights[j], sums[r][j]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < Outputs; ++j) {
            float value = warp_sum(sums[r][j]);
            if (!lane) y[(row + r) * outputs + o + j] = linear_output(value, mode);
        }
    }
}

extern "C" {
__global__ void q4_expand(const float* x, float* streams, int dim, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        streams[i] = x[(i / (4 * dim)) * dim + i % dim];
}
// MTP input combine: streams[row, s] = h[row, s] + e[row] (mean == 0), or the stream mean of
// h plus e broadcast into all four streams (mean != 0). h is [rows, 4, dim], e is [rows, dim].
__global__ void q4_mtp_combine(const float* h, const float* e, float* streams, int dim, int count, int mean) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int row = i / (4 * dim), d = i % dim;
    float v = h[i];
    if (mean) {
        const float* r = h + (size_t)row * 4 * dim + d;
        v = (r[0] + r[dim] + r[2 * dim] + r[3 * dim]) * 0.25f;
    }
    streams[i] = v + e[(size_t)row * dim + d];
}

__global__ void q4_norm(const float* x, const float* w, float* y, int dim) {
    int group = blockIdx.x;
    int base = group * dim;
    float sq = 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        sq += x[base + d] * x[base + d];
    float inv = rsqrtf(block_sum(sq) / dim + 1e-6f);
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        y[base + d] = x[base + d] * inv * (1.f + w[(group % 4) * dim + d]);
}

// A warp computes one output. The caller can fold the two low-rank activations into the epilogue.
__global__ void q4_linear(const void* x, const half* w, float* y, int inputs, int outputs, int mode) {
    int o = blockIdx.x * 8 + threadIdx.x / 32;
    if (o >= outputs)
        return;
    int row = blockIdx.y;
    float v = 0;
    for (int i = threadIdx.x % 32; i < inputs; i += 32) {
        int j = row * inputs + i;
        float a = mode == 3 ? __half2float(static_cast<const half*>(x)[j]) : static_cast<const float*>(x)[j];
        v = fmaf(a, __half2float(w[o * inputs + i]), v);
    }
    v = warp_sum(v);
    if ((threadIdx.x % 32) == 0)
        y[row * outputs + o] = linear_output(v, mode);
}

// Singleton K-wide q4_linear (router): four warps per block, each lane issues all K/32 of its
// strided weight loads before the same fmaf chain and warp_sum, so outputs are bit-identical.
extern "C++" {
template<int K>
__device__ __forceinline__ void q4_linear_k_impl(const void* x, const half* w, float* y, int outputs, int mode) {
    const int o = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (o >= outputs)
        return;
    const half* row = w + size_t(o) * K;
    half weights[K / 32];
    #pragma unroll
    for (int j = 0; j < K / 32; ++j)
        weights[j] = __ldcs(row + lane + 32 * j);
    float v = 0;
    #pragma unroll
    for (int j = 0; j < K / 32; ++j) {
        const int i = lane + 32 * j;
        float a = mode == 3 ? __half2float(static_cast<const half*>(x)[i]) : static_cast<const float*>(x)[i];
        v = fmaf(a, __half2float(weights[j]), v);
    }
    v = warp_sum(v);
    if (!lane)
        y[o] = linear_output(v, mode);
}

template<int K>
__device__ __forceinline__ void q4_linear_k_rows_impl(const float* x, const half* w, float* y, int outputs, int rows) {
    const int o = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (o >= outputs)
        return;
    const half* row = w + size_t(o) * K;
    half weights[K / 32];
    #pragma unroll
    for (int j = 0; j < K / 32; ++j)
        weights[j] = __ldcs(row + lane + 32 * j);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + size_t(r) * K;
        float v = 0;
        #pragma unroll
        for (int j = 0; j < K / 32; ++j)
            v = fmaf(xr[lane + 32 * j], __half2float(weights[j]), v);
        v = warp_sum(v);
        if (!lane)
            y[size_t(r) * outputs + o] = v;
    }
}
}

__global__ void __launch_bounds__(128) q4_linear_k2560(const void* x, const half* w, float* y, int inputs,
                                                       int outputs, int mode) {
    (void)inputs;
    q4_linear_k_impl<2560>(x, w, y, outputs, mode);
}

__global__ void __launch_bounds__(128) q4_linear_k2048(const void* x, const half* w, float* y, int inputs,
                                                       int outputs, int mode) {
    (void)inputs;
    q4_linear_k_impl<2048>(x, w, y, outputs, mode);
}

__global__ void __launch_bounds__(128) q4_linear_k2560_rows(const float* x, const half* w, float* y, int outputs,
                                                            int rows) {
    q4_linear_k_rows_impl<2560>(x, w, y, outputs, rows);
}

__global__ void __launch_bounds__(128) q4_linear_k2048_rows(const float* x, const half* w, float* y, int outputs,
                                                            int rows) {
    q4_linear_k_rows_impl<2048>(x, w, y, outputs, rows);
}

__global__ void q4_linear_tile2(const float* x, const half* w, float* y, int k, int n, int mode) {
    q4_linear_tile<2>(x, w, y, k, n, mode);
}
__global__ void q4_linear_tile8(const float* x, const half* w, float* y, int k, int n, int mode) {
    q4_linear_tile<8>(x, w, y, k, n, mode);
}
__global__ void q4_linear_tile8_half(const half* x, const half* w, float* y, int k, int n, int mode) {
    q4_linear_tile<8>(x, w, y, k, n, mode);
}


// Within each 256-weight segment, a warp reads eight consecutive halves per
// lane. Its dot products still accumulate in the checkpoint's feature order.
__global__ void q4_pack_hc(half* weights) {
    __shared__ half tile[256];
    weights += blockIdx.x * 256;
    int t = threadIdx.x;
    tile[t] = weights[t];
    __syncthreads();
    weights[t] = tile[(t % 8) * 32 + t / 8];
}

// GDN A/B and the shared sigmoid gate use the same unrounded FP32 dot
// product. A warp owns one output. Both GDN matrices share its launch.
extern "C++" {
template<int K>
__device__ __forceinline__ void q4_small_projections_impl(
    const float* inputs, const half* first, const half* second,
    float* out_first, float* out_second, int channels) {
    const int lane = threadIdx.x % 32;
    const int output = blockIdx.x * 4 + threadIdx.x / 32;
    if (output >= channels * (second ? 2 : 1)) return;
    const int row = blockIdx.y;
    const bool other = output >= channels;
    const int col = other ? output - channels : output;
    const half* weights = (other ? second : first) + col * K;
    const float* x = inputs + row * K;
    float sum = 0;
    for (int start = 0; start < K; start += 256) {
        uint4 packed = *reinterpret_cast<const uint4*>(weights + start + lane * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum = fmaf(x[start + i * 32 + lane], __half2float(reinterpret_cast<const half*>(&packed)[i]), sum);
        }
    }
    sum = warp_sum(sum);
    if (!lane) (other ? out_second : out_first)[row * channels + col] = sum;
}

template<int HD>
__device__ __forceinline__ float hc_dot_impl(const float* x, const half* weights) {
    int lane = threadIdx.x % 32;
    float sum = 0;
    for (int start = 0; start < HD; start += 256) {
        uint4 packed = *reinterpret_cast<const uint4*>(weights + start + lane * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum = fmaf(x[start + i * 32 + lane], __half2float(reinterpret_cast<const half*>(&packed)[i]), sum);
        }
    }
    return warp_sum(sum);
}

template<int D, int R>
__device__ __forceinline__ void q4_hc_vec_impl(const float* x, const half* down, const half* inject,
                                               float* low, float* post, int rows) {
    constexpr int HD = 4 * D;
    (void)rows;
    int output = blockIdx.x * 8 + threadIdx.x / 32;
    bool side = output >= R;
    if (side && (!inject || output >= R + 4)) return;
    int col = side ? output - R : output;
    int row = blockIdx.y;
    float sum = hc_dot_impl<HD>(x + row * HD, (side ? inject : down) + col * HD);
    if (threadIdx.x % 32 == 0) {
        (side ? post : low)[row * (side ? 4 : R) + col] = linear_output(sum, side ? 2 : 1);
    }
}

template<int D, int R>
__device__ __forceinline__ void q4_hc_tile_impl(const float* __restrict__ x, const half* __restrict__ down,
                                                const half* inject, float* low, float* post, int rows) {
    constexpr int width = 4 * D;
    __shared__ __align__(16) float inputs[2][8][256];
    __shared__ __align__(16) half weights[2][16][256];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int band = linear / (gridDim.x * 8);
    const int height = min(8, int(gridDim.y) - band * 8);
    const int index = linear - band * gridDim.x * 8;
    const int row = (band * 8 + index % height) * 8;
    const int col = index / height * 16;
    int first_row = 4 * (warp / 2), first_col = 8 * (warp % 2);
    if (col >= R) {
        int side_row = row + col / 16 - (R / 16);
        if (side_row < rows) {
            float sum = hc_dot_impl<width>(x + side_row * width, inject + warp * width);
            if (!lane) post[4 * side_row + warp] = linear_output(sum, 2);
        }
        return;
    }
    auto load = [&](int stage, int start) {
        for (int i = 4 * tid; i < 8 * 256; i += 4 * 128) {
            int r = row + i / 256;
            unsigned dst = __cvta_generic_to_shared(&inputs[stage][i / 256][i % 256]);
            const float* src = x + min(r, rows - 1) * width + start + i % 256;
            int bytes = r < rows ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                         "r"(dst), "l"(src), "r"(bytes) : "memory");
        }
        for (int i = 8 * tid; i < 16 * 256; i += 8 * 128) {
            unsigned dst = __cvta_generic_to_shared(&weights[stage][i / 256][i % 256]);
            const half* src = down + (col + i / 256) * width + start + i % 256;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float sums[32] = {};
    load(0, 0);
    for (int start = 0; start < width; start += 256) {
        const int stage = start / 256 % 2;
        if (start + 256 < width) {
            load(1 - stage, start + 256);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        uint4 packed[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            packed[j] = *reinterpret_cast<const uint4*>(&weights[stage][first_col + j][lane * 8]);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            float w[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                w[j] = __half2float(reinterpret_cast<const half*>(&packed[j])[t]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float value = inputs[stage][first_row + i][t * 32 + lane];
                #pragma unroll
                for (int j = 0; j < 8; ++j) sums[8 * i + j] = fmaf(value, w[j], sums[8 * i + j]);
            }
        }
        __syncthreads();
    }
    q4_reduce_outputs<32>(sums, lane);
    const int output_row = row + first_row + lane / 8;
    if (output_row < rows)
        low[output_row * R + col + first_col + lane % 8] = linear_output(sums[0], 1);
}

template<int R>
__device__ __forceinline__ void q4_up_mix_impl(const float* low, const half* up, const float* norm, float* mixed, int dim) {
    const int warp = threadIdx.x / 32;
    const int d = blockIdx.x * 2 + warp / 4;
    const int head = warp % 4;
    __shared__ float gates[2][4];
    float sum = 0.f;
    if (d < dim) {
        const half* row = up + (head * dim + d) * R;
        for (int i = threadIdx.x % 32; i < R; i += 32)
            sum = fmaf(low[i], __half2float(row[i]), sum);
        sum = warp_sum(sum);
        if (threadIdx.x % 32 == 0) gates[warp / 4][head] = sigmoid(sum);
    }
    __syncthreads();
    if (threadIdx.x < 2 && blockIdx.x * 2 + threadIdx.x < dim) {
        int out = blockIdx.x * 2 + threadIdx.x;
        float value = 0.f;
        #pragma unroll
        for (int h = 0; h < 4; ++h)
            value += norm[h * dim + out] * gates[threadIdx.x][h];
        mixed[out] = __half2float(__float2half_rn(value * .25f));
    }
}
}

extern "C" __global__ void q4_small_projections(
    const float* inputs, const half* first, const half* second,
    float* out_first, float* out_second, int channels) {
    q4_small_projections_impl<2560>(inputs, first, second, out_first, out_second, channels);
}
extern "C" __global__ void q4_small_projections_k2048(
    const float* inputs, const half* first, const half* second,
    float* out_first, float* out_second, int channels) {
    q4_small_projections_impl<2048>(inputs, first, second, out_first, out_second, channels);
}

__global__ void q4_hc_vec(const float* x, const half* down, const half* inject,
                          float* low, float* post, int rows) {
    q4_hc_vec_impl<2560, 320>(x, down, inject, low, post, rows);
}
__global__ void q4_hc_vec_d2048(const float* x, const half* down, const half* inject,
                                float* low, float* post, int rows) {
    q4_hc_vec_impl<2048, 256>(x, down, inject, low, post, rows);
}

__global__ void q4_hc_tile(const float* __restrict__ x, const half* __restrict__ down,
                           const half* inject, float* low, float* post, int rows) {
    q4_hc_tile_impl<2560, 320>(x, down, inject, low, post, rows);
}
__global__ void q4_hc_tile_d2048(const float* __restrict__ x, const half* __restrict__ down,
                                 const half* inject, float* low, float* post, int rows) {
    q4_hc_tile_impl<2048, 256>(x, down, inject, low, post, rows);
}

__global__ void q4_up_mix(const float* low, const half* up, const float* norm, float* mixed, int dim) {
    q4_up_mix_impl<320>(low, up, norm, mixed, dim);
}
__global__ void q4_up_mix_r256(const float* low, const half* up, const float* norm, float* mixed, int dim) {
    q4_up_mix_impl<256>(low, up, norm, mixed, dim);
}

__global__ void q4_mix(const float* norm, const float* logits, float* mixed, int dim, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int base = (i / dim) * 4 * dim + i % dim;
    float v = 0;
    for (int h = 0; h < 4; ++h)
        v += norm[base + h * dim] * sigmoid(logits[base + h * dim]);
    mixed[i] = __half2float(__float2half_rn(v * .25f));
}

__global__ void q4_apply(float* streams, const float* post, const float* sub, int dim, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        streams[i] += post[i / dim] * sub[(i / (4 * dim)) * dim + i % dim];
}

__global__ void q4_ple_gate(const float* q, const float* k, const float* value, float* gated, int dim) {
    int base = blockIdx.x * dim;
    float dot = 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        dot += q[base + d] * k[base + d];
    float g = block_sum(dot) * rsqrtf(float(dim));
    float a = sigmoid(copysignf(sqrtf(fabsf(g)), g));
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        gated[base + d] = a * value[(blockIdx.x / 4) * dim + d];
}

// One thread owns a channel across the chunk, including its causal history.
__global__ void q4_ple_conv(float* streams, const float* gated, const float* norm, const half* w, half* state,
                            int channels, int rows) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    half hist[9];
    for (int j = 0; j < 9; ++j)
        hist[j] = state[c * 9 + j];
    for (int r = 0; r < rows; ++r) {
        int i = r * channels + c;
        half cur = __float2half_rn(norm[i]);
        float v = __half2float(cur) * __half2float(w[c * 4 + 3]);
        for (int j = 0; j < 3; ++j)
            v += __half2float(hist[j * 3]) * __half2float(w[c * 4 + j]);
        v = __half2float(__float2half_rn(v));
        streams[i] += gated[i] + __half2float(__float2half_rn(v * sigmoid(v)));
        for (int j = 0; j < 8; ++j)
            hist[j] = hist[j + 1];
        hist[8] = cur;
    }
    for (int j = 0; j < 9; ++j)
        state[c * 9 + j] = hist[j];
}

// Packed rows arrive in token/head order. A 16-bit state is the current and preceding K=8 symbol.
extern "C++" {
template<int Dim>
__device__ __forceinline__ void q4_ngram_impl(const unsigned short* packed, const half* bias, half* emb) {
    constexpr int Words = Dim / 2 + 1;
    int d = threadIdx.x;
    if (d >= Dim)
        return;
    int row = blockIdx.x;
    const unsigned short* words = packed + row * Words;
    const unsigned char* symbols = reinterpret_cast<const unsigned char*>(words + 1);
    unsigned int state = symbols[d] | (unsigned(symbols[(d + Dim - 1) % Dim]) << 8);
    unsigned int p = state * 0x83dcd12du;
    int bsum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
    float code = __half2float(__float2half_rn((1024 + bsum) * __half2float(__ushort_as_half(0x1eee)) +
                                              __half2float(__ushort_as_half(0xc931))));
    float v = code * __half2float(__ushort_as_half(words[0])) + __half2float(bias[(row % 16) * Dim + d]);
    emb[row * Dim + d] = __float2half_rn(v);
}
}
__global__ void q4_ngram(const unsigned short* packed, const half* bias, half* emb) {
    q4_ngram_impl<160>(packed, bias, emb);
}
__global__ void q4_ngram_128(const unsigned short* packed, const half* bias, half* emb) {
    q4_ngram_impl<128>(packed, bias, emb);
}
}

// Each of the 32 lanes owns four consecutive channels of one index head.
__device__ void index_norm_rope(float x[4], const float* weight, half* out, int position) {
    const int d = 4 * threadIdx.x;
    float square = 0;
    for (int i = 0; i < 4; ++i)
        square = fmaf(x[i], x[i], square);
    const float sum = warp_sum(square);
    const float inv = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / 128.f + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        half v = __float2half_rn(x[i] * (1.f + weight[d + i]) * inv);
        const half partner = __shfl_xor_sync(0xffffffff, v, 8);
        if (d < 64) {
            float sn, cs;
            qwen4_rotary_sincos(position, (d + i) % 32, 32, 1e7f, &sn, &cs);
            v = __float2half_rn(fmaf(float(v), cs, float(partner) * (d < 32 ? -sn : sn)));
        }
        out[d + i] = v;
    }
}

extern "C" __global__ void q4_index_stage(const half* qk, const float* weight, half* q,
                                            half* raw, int pos, const int* position) {
    if (position) pos = *position;
    const int row = blockIdx.x, head = blockIdx.y;
    const int d = 4 * threadIdx.x;
    const half* source = qk + (row * 5 + head) * 128 + d;
    if (head == 4) {
        for (int i = 0; i < 4; ++i)
            raw[size_t(pos + row) * 128 + d + i] = source[i];
    } else {
        float x[4];
        for (int i = 0; i < 4; ++i) x[i] = float(source[i]);
        index_norm_rope(x, weight, q + (row * 4 + head) * 128, pos + row);
    }
}

extern "C" __global__ void q4_index_pool(const half* raw, const float* weight, half* pooled,
                                          int first_block, const int* position) {
    if (position) {
        if ((*position & 3) != 3) return;
        first_block = *position / 4;
    }
    const int block = first_block + blockIdx.x;
    float x[4] = {};
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i)
            x[i] += float(raw[size_t(block * 4 + j) * 128 + 4 * threadIdx.x + i]);
    for (int i = 0; i < 4; ++i) x[i] = float(__float2half_rn(x[i] * .25f));
    index_norm_rope(x, weight, pooled + size_t(block) * 128, block * 4);
}

// Decode-path variants of q4_index_stage and q4_index_pool. The 32 rotary frequencies come
// from a table q4_index_freqs fills once with qwen4_rotary_sincos's own expression for
// (32 pairs, theta 1e7), instead of an FP64 pow per channel per launch. The angle and sincosf
// are unchanged, so the outputs match the table-free kernels bit for bit.
extern "C" __global__ void q4_index_freqs(float* freq) {
    const int i = threadIdx.x;
    freq[i] = float(1.0 / double(float(pow(double(1e7f), double(i) / double(32)))));
}

__device__ void index_norm_rope_tab(float x[4], const float* weight, half* out, int position,
                                    const float* __restrict__ freq) {
    const int d = 4 * threadIdx.x;
    float square = 0;
    for (int i = 0; i < 4; ++i)
        square = fmaf(x[i], x[i], square);
    const float sum = warp_sum(square);
    const float inv = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / 128.f + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        half v = __float2half_rn(x[i] * (1.f + weight[d + i]) * inv);
        const half partner = __shfl_xor_sync(0xffffffff, v, 8);
        if (d < 64) {
            float sn, cs;
            const double angle = remainder(double(position * freq[(d + i) % 32]), 6.2831853071795864769);
            sincosf(float(angle), &sn, &cs);
            v = __float2half_rn(fmaf(float(v), cs, float(partner) * (d < 32 ? -sn : sn)));
        }
        out[d + i] = v;
    }
}

extern "C" __global__ void q4_index_stage_tab(const half* qk, const float* weight, half* q,
                                                half* raw, int pos, const int* position, const float* freq) {
    if (position) pos = *position;
    const int row = blockIdx.x, head = blockIdx.y;
    const int d = 4 * threadIdx.x;
    const half* source = qk + (row * 5 + head) * 128 + d;
    if (head == 4) {
        for (int i = 0; i < 4; ++i)
            raw[size_t(pos + row) * 128 + d + i] = source[i];
    } else {
        float x[4];
        for (int i = 0; i < 4; ++i) x[i] = float(source[i]);
        index_norm_rope_tab(x, weight, q + (row * 4 + head) * 128, pos + row, freq);
    }
}

extern "C" __global__ void q4_index_pool_tab(const half* raw, const float* weight, half* pooled,
                                               int first_block, const int* position, const float* freq) {
    if (position) {
        if ((*position & 3) != 3) return;
        first_block = *position / 4;
    }
    const int block = first_block + blockIdx.x;
    float x[4] = {};
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i)
            x[i] += float(raw[size_t(block * 4 + j) * 128 + 4 * threadIdx.x + i]);
    for (int i = 0; i < 4; ++i) x[i] = float(__float2half_rn(x[i] * .25f));
    index_norm_rope_tab(x, weight, pooled + size_t(block) * 128, block * 4, freq);
}

// Verify-graph variant of q4_index_pool_tab for `rows` rows from the device position: pools
// every block one of the rows completes (block b at row position 4b + 3). The grid covers
// the most blocks `rows` rows can complete; the rest return. The decode kernels take one row.
extern "C" __global__ void q4_index_pool_rows_tab(const half* raw, const float* weight, half* pooled,
                                                    int rows, const int* position, const float* freq) {
    const int pos = *position, first = pos / 4;
    if (int(blockIdx.x) >= (pos + rows) / 4 - first) return;
    const int block = first + blockIdx.x;
    float x[4] = {};
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i)
            x[i] += float(raw[size_t(block * 4 + j) * 128 + 4 * threadIdx.x + i]);
    for (int i = 0; i < 4; ++i) x[i] = float(__float2half_rn(x[i] * .25f));
    index_norm_rope_tab(x, weight, pooled + size_t(block) * 128, block * 4, freq);
}

// Batched shared-prefix QSA indexer stage + pool across B=1..8 independent branches.
// `branch_raw` holds `[max_slots, raw_cap, 128]` starting at logical token `raw_base_pos`
// (aligned to a 4-token block boundary); `branch_pooled` holds `[max_slots, pooled_cap, 128]`.
extern "C" __global__ void q4_index_stage_batched(
    const half* qk, const float* q_weight, half* q_out,
    half* branch_raw, const int* slot_map, const int* row_pos,
    int raw_base_pos, int raw_cap, const float* freq) {
    const int row = blockIdx.x, head = blockIdx.y;
    const int pos = row_pos[row];
    const int d = 4 * threadIdx.x;
    const half* source = qk + (row * 5 + head) * 128 + d;
    if (head == 4) {
        const int slot = slot_map[row];
        const int ridx = pos - raw_base_pos;
        if (ridx < 0 || ridx >= raw_cap) return;
        const size_t dst = ((size_t)slot * (size_t)raw_cap + (size_t)ridx) * 128 + d;
        for (int i = 0; i < 4; ++i) branch_raw[dst + i] = source[i];
    } else {
        float x[4];
        for (int i = 0; i < 4; ++i) x[i] = float(source[i]);
        index_norm_rope_tab(x, q_weight, q_out + (row * 4 + head) * 128, pos, freq);
    }
}

extern "C" __global__ void q4_index_pool_batched(
    const half* branch_raw, const float* k_weight, half* branch_pooled,
    const int* slot_map, const int* row_pos,
    int raw_base_pos, int raw_cap, int pooled_cap, const float* freq) {
    const int row = blockIdx.x;
    const int pos = row_pos[row];
    if ((pos & 3) != 3) return;
    const int slot = slot_map[row];
    const int block = pos / 4;
    if (block < 0 || block >= pooled_cap) return;
    const int r0 = block * 4 - raw_base_pos;
    if (r0 < 0 || r0 + 3 >= raw_cap) return;
    float x[4] = {};
    const size_t raw_base = (size_t)slot * (size_t)raw_cap + (size_t)r0;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i)
            x[i] += float(branch_raw[(raw_base + (size_t)j) * 128 + 4 * threadIdx.x + i]);
    for (int i = 0; i < 4; ++i) x[i] = float(__float2half_rn(x[i] * .25f));
    index_norm_rope_tab(
        x, k_weight, branch_pooled + ((size_t)slot * (size_t)pooled_cap + (size_t)block) * 128,
        block * 4, freq);
}

__device__ __forceinline__ void q4_score_block(const half* q, const half* pooled, float* scores,
                                               int row, int block, int stride) {
    float score = 0.f;
    for (int h = 0; h < 4; ++h) {
        float dot = 0.f;
        for (int d = threadIdx.x; d < 128; d += 32)
            dot = fmaf(float(q[(row * 4 + h) * 128 + d]), float(pooled[size_t(block) * 128 + d]), dot);
        score += fmaxf(warp_sum(dot), 0.f);
    }
    if (!threadIdx.x) scores[size_t(row) * stride + block] = score * rsqrtf(128.f);
}

extern "C" __global__ void q4_index_scores(const half* q, const half* pooled, float* scores,
                                            int pos, int stride, const int* position) {
    if (position) pos = *position;
    const int row = blockIdx.y, block = blockIdx.x * 8 + threadIdx.y;
    if (block < (pos + row + 1) / 4) q4_score_block(q, pooled, scores, row, block, stride);
}

// A bounded grid keeps short replays cheap without changing a warp's dot product.
extern "C" __global__ void q4_index_scores_live(const half* q, const half* pooled, float* scores,
                                                int, int stride, const int* position) {
    const int row = blockIdx.y, visible = (*position + row + 1) / 4;
    for (int i = blockIdx.x * 8 + threadIdx.y; i < visible; i += gridDim.x * 8)
        q4_score_block(q, pooled, scores, row, i, stride);
}

template<int Threads, int Items>
__device__ void select_compact_index(const float* scores,int* ids,int pos,int stride){
    using Sort=cub::BlockRadixSort<unsigned,Threads,Items,int>;
    __shared__ typename Sort::TempStorage temp;
    __shared__ unsigned bitmap[Threads*Items/32];
    __shared__ int base[Threads*Items/32];
    int row=blockIdx.x,tid=threadIdx.x,visible=(pos+row+1)/4;
    ids+=row*512;
    if(visible<=512){
        for(int i=tid;i<512;i+=Threads)ids[i]=i<visible?i:-1;
        return;
    }
    unsigned keys[Items];
    int indices[Items];
    #pragma unroll
    for(int j=0;j<Items;++j){
        int i=tid*Items+j;
        keys[j]=i<visible?__float_as_uint(scores[row*stride+i]):0;
        indices[j]=i;
    }
    // Stable order awards tied scores to the lower visible ID. Padding follows
    // all real IDs, including those with score zero.
    Sort(temp).SortDescending(keys,indices);
    if(tid<Threads*Items/32) bitmap[tid]=0;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<Items;++j) if(tid*Items+j<512) atomicOr(&bitmap[indices[j]/32],1u<<(indices[j]%32));
    __syncthreads();
    if(tid<32) {
        int total=0;
        for(int start=0;start<Threads*Items/32;start+=32){
            int count=(start+tid<Threads*Items/32)?__popc(bitmap[start+tid]):0;
            int prefix=count;
            for(int delta=1;delta<32;delta*=2){
                int x=__shfl_up_sync(0xffffffff,prefix,delta);
                if(tid>=delta)prefix+=x;
            }
            if(start+tid<Threads*Items/32)base[start+tid]=total+prefix-count;
            total+=__shfl_sync(0xffffffff,prefix,31);
        }
    }
    __syncthreads();
    for(int i=tid;i<visible;i+=Threads){
        unsigned word=bitmap[i/32],bit=1u<<(i%32);
        if(word&bit) ids[base[i/32]+__popc(word&(bit-1))]=i;
    }
}

#define Q4_INDEX_COMPACT(Name, Items) \
extern "C" __global__ void Name(const float* scores, int* ids, int pos, int stride, const int* position) { \
    select_compact_index<256, Items>(scores, ids, position ? *position : pos, stride); \
}
Q4_INDEX_COMPACT(q4_index_1024, 4)
Q4_INDEX_COMPACT(q4_index_2048, 8)
Q4_INDEX_COMPACT(q4_index_4096, 16)
#undef Q4_INDEX_COMPACT

// Decode and verify select: the same IDs as select_compact_index (the 512 highest scores,
// ties to the lower ID, in ascending ID order), found by a radix select on the score
// bits instead of a full block sort. Scores are non-negative, so their bits order like
// the floats. Four 8-bit passes find the 512th key T and how many IDs scoring exactly
// T to keep; one scan then places every ID above T and the lowest such tied IDs.
// Launch: one block of Threads threads per row (512 for capacity 1024 and 2048, 1024 for
// 4096 and 8192), Items = capacity / Threads. The kernels offset `scores`, `ids` and `pos`
// to the block's row, so row r sees (pos + r + 1) / 4 blocks as the sorting selects do.
template<int Threads, int Items>
__device__ void select_radix_one(const float* scores, int* ids, int pos) {
    constexpr int Keep = 512;
    using Scan = cub::BlockScan<int, Threads>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ unsigned hist[2][256];
    __shared__ unsigned chosen, above, whole;
    const int tid = threadIdx.x, visible = (pos + 1) / 4;
    if (visible <= Keep) {
        for (int i = tid; i < Keep; i += Threads) ids[i] = i < visible ? i : -1;
        return;
    }
    unsigned keys[Items];
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = tid * Items + j;
        keys[j] = i < visible ? __float_as_uint(scores[i]) : 0;
    }
    const unsigned lane = tid & 31;
    unsigned prefix = 0, mask = 0;
    int need = Keep;
    if (tid < 256) hist[0][tid] = 0;
    __syncthreads();
    #pragma unroll 1
    for (int shift = 24, b = 0; shift >= 0; shift -= 8, b ^= 1) {
        // The other buffer was last read before the previous pass's final barrier.
        if (tid < 256) hist[b ^ 1][tid] = 0;
        #pragma unroll
        for (int j = 0; j < Items; ++j) {
            const bool live = tid * Items + j < visible && (keys[j] & mask) == prefix;
            const unsigned digit = (keys[j] >> shift) & 255u;
            const unsigned active = __ballot_sync(0xffffffffu, live);
            if (live) {
                const unsigned peers = __match_any_sync(active, digit);
                if (lane == __ffs(peers) - 1) atomicAdd(&hist[b][digit], __popc(peers));
            }
        }
        __syncthreads();
        if (tid < 32) {
            // Lane l holds bins 255-8l down to 248-8l; find the bin where the count of
            // larger digits first reaches `need`.
            unsigned bins[8], sum = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum += bins[k] = hist[b][255 - 8 * tid - k];
            unsigned cum = sum;
            #pragma unroll
            for (int delta = 1; delta < 32; delta *= 2) {
                const unsigned x = __shfl_up_sync(0xffffffffu, cum, delta);
                if (lane >= delta) cum += x;
            }
            unsigned acc = cum - sum;
            if (acc < unsigned(need) && unsigned(need) <= cum) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (acc + bins[k] >= unsigned(need)) {
                        chosen = 255 - 8 * tid - k; above = acc; whole = acc + bins[k] == unsigned(need);
                        break;
                    }
                    acc += bins[k];
                }
            }
        }
        __syncthreads();
        prefix |= chosen << shift;
        mask |= 255u << shift;
        need -= int(above);
        // Every key left in the chosen bin is kept: the masked prefix already splits them.
        if (whole) break;
    }
    // Keep every key whose masked bits exceed the prefix and the `need` lowest IDs that
    // match it (all of them when the passes stopped early, else those scoring exactly T).
    int counts = 0;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const bool real = tid * Items + j < visible;
        const unsigned top = keys[j] & mask;
        counts += real && top > prefix ? 1 : real && top == prefix ? 1 << 16 : 0;
    }
    Scan(temp).ExclusiveSum(counts, counts);
    int greater = counts & 0xffff, tied = counts >> 16;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = tid * Items + j;
        if (i >= visible) break;
        const unsigned top = keys[j] & mask;
        if (top > prefix) ids[greater++ + min(tied, need)] = i;
        else if (top == prefix && tied < need) ids[greater + tied++] = i;
        else if (top == prefix) ++tied;
    }
}

#define Q4_INDEX_ONE(Name, Threads, Items) \
extern "C" __global__ void __launch_bounds__(Threads) Name(const float* scores, int* ids, int pos, int stride, const int* position) { \
    const int row = blockIdx.x; \
    select_radix_one<Threads, Items>(scores + row * stride, ids + row * 512, (position ? *position : pos) + row); \
}
Q4_INDEX_ONE(q4_index1_1024, 512, 2)
Q4_INDEX_ONE(q4_index1_2048, 512, 4)
Q4_INDEX_ONE(q4_index1_4096, 1024, 4)
Q4_INDEX_ONE(q4_index1_8192, 1024, 8)
#undef Q4_INDEX_ONE

// One CTA per row. Re-read coalesced stripes instead of keeping one register
// per key. Each pass narrows the prefix containing the 512th largest key;
// need is its rank within that prefix, then the number of cutoff ties to keep.
template<int Threads>
__device__ void select_radix_stream(const float* scores, int* ids, int visible) {
    using Scan = cub::BlockScan<unsigned, Threads>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ unsigned hist[256], chosen, above;
    const int tid = threadIdx.x, lane = tid & 31;
    unsigned prefix = 0, mask = 0, need = 512;
    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int base = 0; base < visible; base += Threads) {
            const int i = base + tid;
            const unsigned key = i < visible ? __float_as_uint(scores[i]) : 0;
            const bool live = i < visible && (key & mask) == prefix;
            const unsigned active = __ballot_sync(0xffffffffu, live);
            if (live) {
                const unsigned digit = (key >> shift) & 255u;
                const unsigned peers = __match_any_sync(active, digit);
                if (lane == __ffs(peers) - 1) atomicAdd(&hist[digit], __popc(peers));
            }
        }
        __syncthreads();
        const unsigned count = tid < 256 ? hist[255 - tid] : 0;
        unsigned before;
        Scan(temp).ExclusiveSum(count, before);
        if (before < need && need <= before + count) {
            chosen = 255 - tid;
            above = before;
        }
        __syncthreads();
        prefix |= chosen << shift;
        mask |= 255u << shift;
        need -= above;
    }

    // Only pack counts within a stripe (<=1024). Across stripes, tie counts
    // can exceed 65535. Scan in ID order, including ties before later winners.
    unsigned greater = 0, tied = 0;
    for (int base = 0; base < visible; base += Threads) {
        const int i = base + tid;
        const unsigned key = i < visible ? __float_as_uint(scores[i]) : 0;
        const unsigned count = i >= visible ? 0 : key > prefix ? 1 : key == prefix ? 65536 : 0;
        unsigned before, total;
        Scan(temp).ExclusiveSum(count, before, total);
        const unsigned ties_before = tied + (before >> 16);
        if (count == 1 || (count == 65536 && ties_before < need))
            ids[greater + (before & 65535u) + min(ties_before, need)] = i;
        greater += total & 65535u;
        tied += total >> 16;
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(1024) q4_index_stream(
    const float* scores, int* ids, int, int stride, const int* position) {
    const int row = blockIdx.x, pos = *position + row;
    const int visible = (pos + 1) / 4;
    scores += size_t(row) * stride;
    ids += row * 512;
    if (visible <= 2048) select_radix_one<1024, 2>(scores, ids, pos);
    else if (visible <= 4096) select_radix_one<1024, 4>(scores, ids, pos);
    else if (visible <= 8192) select_radix_one<1024, 8>(scores, ids, pos);
    else select_radix_stream<1024>(scores, ids, visible);
}

extern "C" __global__ void q4_index_select(const float* scores, int* ids, int pos, int stride, const int* position) {
    if (position) pos = *position;
    using Key = unsigned long long;
    using Sort = cub::BlockRadixSort<Key, 128, 8>;
    __shared__ typename Sort::TempStorage sort_space;
    const int row = blockIdx.x, visible = (pos + row + 1) / 4;
    ids += row * 512;
    if (visible <= 512) {
        for (int j = threadIdx.x; j < 512; j += 128) ids[j] = j < visible ? j : -1;
        return;
    }

    // Keep 512 winners in registers. For equal nonnegative scores a lower ID ranks first.
    Key keys[8] = {};
    for (int start = 0; start < visible; start += 512) {
        for (int i = 0; i < 8; ++i) {
            const int slot = threadIdx.x * 8 + i;
            if (slot >= 512) {
                const int id = start + slot - 512;
                keys[i] = id < visible ? (Key(__float_as_uint(scores[size_t(row) * stride + id])) << 32)
                                         | unsigned(~id) : 0;
            }
        }
        Sort(sort_space).SortDescending(keys);
        __syncthreads();
    }
    // Traverse the winning blocks in token order for a stable softmax reduction.
    for (int i = 0; i < 8; ++i)
        keys[i] = threadIdx.x * 8 + i < 512 ? ~unsigned(keys[i]) : 0xffffffffu;
    Sort(sort_space).Sort(keys, 0, 32);
    for (int i = 0; i < 8 && threadIdx.x * 8 + i < 512; ++i)
        ids[threadIdx.x * 8 + i] = int(keys[i]);
}

// Offsets of each expert's `tile`-pair work items (16 or 32 pairs per item).
extern "C" __global__ void q4_compact_counts(
    const int* picks, const int* map, int* mapped, int* offsets, int* tile_count, int pairs, int tile, int num_experts) {
    __shared__ int counts[512];
    int t = threadIdx.x;
    counts[t] = counts[t + 256] = 0;
    __syncthreads();
    for (int i = t; i < pairs; i += 256) {
        int expert = picks[i];
        mapped[i] = map[expert];
        atomicAdd(&counts[expert], 1);
    }
    __syncthreads();
    if (!t) {
        int tiles = 0;
        for (int e = 0; e < num_experts; ++e) {
            offsets[e] = tiles;
            tiles += (counts[e] + tile - 1) / tile;
        }
        offsets[num_experts] = tiles;
        *tile_count = tiles;
    }
}

// A block enumerates one expert's members in the original row and top-k order. `pos`
// (nullable) receives each pair's compact position, item * tile + member.
extern "C" __global__ void q4_compact_members(
    const int* picks, const int* map, const int* offsets, int* uids, int* members, int pairs,
    int tile, int* pos, int top_k) {
    int expert = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
    int begin = offsets[expert], end = offsets[expert + 1];
    if (begin == end) return;
    for (int item = begin + t; item < end; item += 256) uids[item] = map[expert];
    if (t < tile) members[(end - 1) * tile + t] = -1;
    __shared__ int warp_counts[8];
    __syncthreads();
    int consumed = 0;
    for (int first = 0; first < pairs; first += 256) {
        int i = first + t;
        bool match = i < pairs && picks[i] == expert;
        unsigned mask = __ballot_sync(0xffffffffu, match);
        if (!lane) warp_counts[warp] = __popc(mask);
        __syncthreads();
        int prefix = consumed, total = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int count = warp_counts[w];
            if (w < warp) prefix += count;
            total += count;
        }
        if (match) {
            int offset = prefix + __popc(mask & ((1u << lane) - 1));
            members[begin * tile + offset] = (i / top_k) * 32 + i % top_k;
            if (pos) pos[i] = begin * tile + offset;
        }
        consumed += total;
        __syncthreads();
    }
}

// Each warp owns one hyper-connection head. The four heads of each feature
// share a block so prefill can mix their outputs without writing full logits.
template<int R>
__device__ __forceinline__ void q4_hc_up_rows_impl(const float* low, const half* up, const float* norm, float* mixed, int dim) {
    constexpr int Rows = 8, Outputs = 4;
    int id = blockIdx.y * gridDim.x + blockIdx.x;
    int row = (id % gridDim.y) * Rows;
    int col = (id / gridDim.y) * Outputs;
    int head = threadIdx.x / 32, lane = threadIdx.x % 32;
    float sums[Rows * Outputs] = {};
    #pragma unroll 2
    for (int i = lane; i < R; i += 32) {
        float weights[Outputs];
        #pragma unroll
        for (int j = 0; j < Outputs; ++j)
            weights[j] = __half2float(up[((head * dim + col + j) * R) + i]);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float value = low[(row + r) * R + i];
            #pragma unroll
            for (int j = 0; j < Outputs; ++j) sums[r * Outputs + j] = fmaf(value, weights[j], sums[r * Outputs + j]);
        }
    }
    __shared__ float gates[4][Rows * Outputs];
    static_assert(Rows * Outputs == 32);
    q4_reduce_outputs<32>(sums, lane);
    gates[head][lane] = sigmoid(sums[0]);
    __syncthreads();
    for (int i = threadIdx.x; i < Rows * Outputs; i += blockDim.x) {
        int r = row + i / Outputs, d = col + i % Outputs;
        float mixed_value = 0;
        #pragma unroll
        for (int h = 0; h < 4; ++h)
            mixed_value += norm[(r * 4 + h) * dim + d] * gates[h][i];
        mixed[r * dim + d] = __half2float(__float2half_rn(mixed_value * .25f));
    }
}

extern "C" __global__ void q4_hc_up_rows(const float* low, const half* up, const float* norm, float* mixed, int dim) {
    q4_hc_up_rows_impl<320>(low, up, norm, mixed, dim);
}
extern "C" __global__ void q4_hc_up_rows_r256(const float* low, const half* up, const float* norm, float* mixed, int dim) {
    q4_hc_up_rows_impl<256>(low, up, norm, mixed, dim);
}


// The mapped row is cache-line aligned and private to this layer for one replay.
// Host and device use aligned system-scope release/acquire stores and loads.
template<int E, int TopK>
__device__ __forceinline__ void q4_publish_routes_impl(const int* picks, const int* map, unsigned* row,
                                                       unsigned* missing, int* mapped, int* uids,
                                                       int* count, int* members) {
    const unsigned lane = threadIdx.x;
    const unsigned expert = lane < TopK ? unsigned(picks[lane]) : 0;
    const int slot = lane < TopK && expert < E ? map[expert] : -1;
    const unsigned misses = __ballot_sync(0xffffffffu, lane < TopK && slot < 0);
    if (mapped) q4_record_singleton_groups<TopK>(lane, slot, slot >= 0, mapped, uids, count, members);
    if (!lane) {
        if (missing) *missing = misses;
        const uint2 hi = TopK == 10 ? reinterpret_cast<const uint2*>(picks)[4] : make_uint2(0, 0);
        q4_release_routes(row, reinterpret_cast<const uint4*>(picks)[0], reinterpret_cast<const uint4*>(picks)[1],
                          hi, misses);
    }
}

template<int E, int TopK>
__device__ __forceinline__ void q4_wait_routes_impl(const unsigned* row, const unsigned* missing,
        const int* picks, const int* map, int slots, int* mapped, int* uids, int* count, int* members, int miss_only,
        unsigned* fault, unsigned long long timeout_ns) {
    const unsigned lane = threadIdx.x;
    if (!lane && *missing) {
        unsigned value;
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(fault) : "memory");
        unsigned long long start, now;
        asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(start));
        while (!value) {
            asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(row + Q4_ROUTE_GRANT) : "memory");
            if (value) break;
            asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(now));
            if (now - start > timeout_ns) {
                asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(fault), "r"(1u) : "memory");
                break;
            }
            __nanosleep(128);
        }
    }
    __syncwarp();
    const unsigned expert = lane < TopK ? unsigned(picks[lane]) : E;
    const int slot = expert < E ? map[expert] : -1;
    const bool valid = slot >= 0 && slot < slots;
    q4_record_singleton_groups<TopK>(lane, slot, valid && (!miss_only || (*missing & (1u << lane))),
                                     mapped, uids, count, members);
}

extern "C" __global__ void q4_publish_routes(const int* picks, const int* map, unsigned* row,
                                             unsigned* missing, int* mapped, int* uids,
                                             int* count, int* members) {
    q4_publish_routes_impl<512, 10>(picks, map, row, missing, mapped, uids, count, members);
}
extern "C" __global__ void q4_publish_routes_e256(const int* picks, const int* map, unsigned* row,
                                                  unsigned* missing, int* mapped, int* uids,
                                                  int* count, int* members) {
    q4_publish_routes_impl<256, 8>(picks, map, row, missing, mapped, uids, count, members);
}

extern "C" __global__ void q4_wait_routes(const unsigned* row, const unsigned* missing,
        const int* picks, const int* map, int slots, int* mapped, int* uids, int* count, int* members, int miss_only,
        unsigned* fault, unsigned long long timeout_ns) {
    q4_wait_routes_impl<512, 10>(row, missing, picks, map, slots, mapped, uids, count, members, miss_only, fault, timeout_ns);
}
extern "C" __global__ void q4_wait_routes_e256(const unsigned* row, const unsigned* missing,
        const int* picks, const int* map, int slots, int* mapped, int* uids, int* count, int* members, int miss_only,
        unsigned* fault, unsigned long long timeout_ns) {
    q4_wait_routes_impl<256, 8>(row, missing, picks, map, slots, mapped, uids, count, members, miss_only, fault, timeout_ns);
}

extern "C" __global__ void q4_publish_routes_topk(
        const int* picks, const int* map, unsigned* row, unsigned* missing,
        int* mapped, int* uids, int* count, int* members, int num_experts, int top_k) {
    const unsigned lane = threadIdx.x;
    const bool active = lane < unsigned(top_k);
    const unsigned expert = active ? unsigned(picks[lane]) : 0u;
    const int slot = (active && expert < unsigned(num_experts)) ? map[expert] : -1;
    const unsigned misses = __ballot_sync(0xffffffffu, active && slot < 0);
    if (mapped) q4_record_singleton_groups_dyn(lane, top_k, slot, slot >= 0, mapped, uids, count, members);
    if (active) row[lane] = expert;
    __threadfence_system();
    __syncwarp();
    if (!lane) {
        if (missing) *missing = misses;
        const unsigned status = misses ? 2u : 1u;
        asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(row + Q4_ROUTE_STATUS), "r"(status) : "memory");
    }
}

extern "C" __global__ void q4_wait_routes_topk(
        const unsigned* row, const unsigned* missing, const int* picks, const int* map,
        int slots, int* mapped, int* uids, int* count, int* members, int miss_only,
        unsigned* fault, unsigned long long timeout_ns, int num_experts, int top_k) {
    const unsigned lane = threadIdx.x;
    if (!lane && *missing) {
        unsigned value;
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(fault) : "memory");
        unsigned long long start, now;
        asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(start));
        while (!value) {
            asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(row + Q4_ROUTE_GRANT) : "memory");
            if (value) break;
            asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(now));
            if (now - start > timeout_ns) {
                asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(fault), "r"(1u) : "memory");
                break;
            }
            __nanosleep(128);
        }
    }
    __syncwarp();
    const unsigned expert = lane < unsigned(top_k) ? unsigned(picks[lane]) : unsigned(num_experts);
    const int slot = expert < unsigned(num_experts) ? map[expert] : -1;
    const bool valid = slot >= 0 && slot < slots;
    q4_record_singleton_groups_dyn(lane, top_k, slot, valid && (!miss_only || (*missing & (1u << lane))),
                                   mapped, uids, count, members);
}

// Pre-gating: before a layer routes, wait until the host has finished prefetching
// that layer's predicted experts and flushed the slot map. Bounded like q4_wait_routes.
extern "C" __global__ void q4_wait_flag(const unsigned* flag, unsigned* fault,
                                        unsigned long long timeout_ns) {
    unsigned value;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(fault) : "memory");
    unsigned long long start, now;
    asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(start));
    while (!value) {
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(flag) : "memory");
        if (value) break;
        asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(now));
        if (now - start > timeout_ns) {
            asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(fault), "r"(1u) : "memory");
            break;
        }
        __nanosleep(128);
    }
}

// Verify graph route rows: a layer's mapped row holds `count` (at most 128) expert IDs, then
// the status word at Q4_VERIFY_STATUS (1, or 2 when an expert has no VRAM slot) and the host's
// grant at Q4_VERIFY_GRANT. One block of 128 threads.
#define Q4_VERIFY_STATUS 128
extern "C" __global__ void q4_publish_rows(const int* picks, const int* map, unsigned* row,
                                           unsigned* missing, int count, int num_experts) {
    const int i = threadIdx.x;
    bool miss = false;
    if (i < count) {
        const unsigned expert = unsigned(picks[i]);
        miss = expert >= unsigned(num_experts) || map[expert] < 0;
        row[i] = expert;
        __threadfence_system();
    }
    miss = __syncthreads_or(miss);
    if (!i) {
        *missing = miss;
        asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(row + Q4_VERIFY_STATUS), "r"(miss ? 2u : 1u) : "memory");
    }
}
#undef Q4_VERIFY_STATUS

// Verify graph: when q4_publish_rows found a missing expert, wait for the host's grant.
// Bounded and fault-reporting like q4_wait_routes.
extern "C" __global__ void q4_wait_rows(const unsigned* grant, const unsigned* missing, unsigned* fault,
                                        unsigned long long timeout_ns) {
    if (!*missing) return;
    unsigned value;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(fault) : "memory");
    unsigned long long start, now;
    asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(start));
    while (!value) {
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(grant) : "memory");
        if (value) break;
        asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(now));
        if (now - start > timeout_ns) {
            asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(fault), "r"(1u) : "memory");
            break;
        }
        __nanosleep(128);
    }
}

// Verify graph split-wave route rows: publish expert IDs to host, record resident slots
// into `hit_slots` (-1 on miss) and per-pick miss flags so the hit wave can run beside
// host RAM->VRAM demand transfers while `q4_wait_rows_split` resolves only the misses.
#define Q4_VERIFY_STATUS 128
extern "C" __global__ void q4_publish_rows_split(
    const int* picks, const int* map, unsigned* row, unsigned* missing,
    int* hit_slots, unsigned char* miss_flags, int vram_slots, int count, int num_experts) {
    const int i = threadIdx.x;
    bool miss = false;
    if (i < count) {
        const unsigned expert = unsigned(picks[i]);
        const int slot = expert < unsigned(num_experts) ? map[expert] : -1;
        miss = slot < 0 || slot >= vram_slots;
        hit_slots[i] = miss ? -1 : slot;
        miss_flags[i] = miss ? 1u : 0u;
        row[i] = expert;
        __threadfence_system();
    }
    miss = __syncthreads_or(miss);
    if (!i) {
        *missing = miss ? 1u : 0u;
        asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(row + Q4_VERIFY_STATUS), "r"(miss ? 2u : 1u) : "memory");
    }
}
#undef Q4_VERIFY_STATUS

extern "C" __global__ void q4_wait_rows_split(
    const unsigned* grant, const unsigned* missing, const int* picks, const int* map,
    const unsigned char* miss_flags, int* miss_slots, int vram_slots, int count, int num_experts,
    unsigned* fault, unsigned long long timeout_ns) {
    const int i = threadIdx.x;
    const bool any = (*missing != 0u);
    __shared__ unsigned granted_ok;
    if (!i) {
        granted_ok = 0u;
        if (any) {
            unsigned f = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(f) : "l"(fault) : "memory");
            if (!f) {
                unsigned long long start, now;
                asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(start));
                for (;;) {
                    unsigned g = 0u;
                    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(g) : "l"(grant) : "memory");
                    if (g == 1u) {
                        granted_ok = 1u;
                        break;
                    }
                    if (g != 0u) {
                        // Host signaled abort (e.g. g == 2u): suppress all unresolved miss-wave reads.
                        asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(fault), "r"(1u) : "memory");
                        break;
                    }
                    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(f) : "l"(fault) : "memory");
                    if (f) break;
                    asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(now));
                    if (now - start > timeout_ns) {
                        asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(fault), "r"(1u) : "memory");
                        break;
                    }
                    __nanosleep(128);
                }
            }
        }
    }
    __syncthreads();
    if (i < count) {
        int slot = -1;
        if (any && granted_ok && miss_flags[i]) {
            const unsigned expert = unsigned(picks[i]);
            const int s = expert < unsigned(num_experts) ? map[expert] : -1;
            if (s >= 0 && s < vram_slots) slot = s;
        }
        miss_slots[i] = slot;
    }
}

// Reuse a Width-wide projection across a small row/output tile. Scheduling
// consecutive row tiles from the same columns keeps the FP16 weights in cache.
template<int Width, int Rows, int Outputs, class Input>
__device__ __forceinline__ void q4_project_scattered(const Input* x, const half* weights,
        float* y, int features, int mode) {
    static_assert(Rows * Outputs == 32);
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int row = linear % gridDim.y * Rows;
    const int col = (linear / gridDim.y * 4 + threadIdx.x / 32) * Outputs;
    const unsigned lane = threadIdx.x % 32;
    float sums[32] = {};
    #pragma unroll 2
    for (int i = lane; i < Width; i += 32) {
        float w[Outputs];
        #pragma unroll
        for (int c = 0; c < Outputs; ++c)
            w[c] = __half2float(weights[(col + c) * Width + i]);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float value = float(x[(row + r) * Width + i]);
            #pragma unroll
            for (int c = 0; c < Outputs; ++c)
                sums[r * Outputs + c] = fmaf(value, w[c], sums[r * Outputs + c]);
        }
    }
    q4_reduce_outputs<32>(sums, lane);
    y[(row + lane / Outputs) * features + col + lane % Outputs] = linear_output(sums[0], mode);
}

extern "C" __global__ void q4_project_rows8(const void* x, const half* weights, float* y,
                                             int inputs, int outputs, int mode) {
    (void)inputs;
    if (mode == 3) q4_project_scattered<2560, 8, 4>(static_cast<const half*>(x), weights, y, outputs, mode);
    else q4_project_scattered<2560, 8, 4>(static_cast<const float*>(x), weights, y, outputs, mode);
}
extern "C" __global__ void q4_project_rows8_k2048(const void* x, const half* weights, float* y,
                                                   int inputs, int outputs, int mode) {
    (void)inputs;
    if (mode == 3) q4_project_scattered<2048, 8, 4>(static_cast<const half*>(x), weights, y, outputs, mode);
    else q4_project_scattered<2048, 8, 4>(static_cast<const float*>(x), weights, y, outputs, mode);
}

extern "C" __global__ void q4_project_ple_rows4(const half* x, const half* weights, float* y,
                                                 int inputs, int outputs, int mode) {
    (void)inputs;
    q4_project_scattered<2560, 4, 8>(x, weights, y, outputs, mode);
}
extern "C" __global__ void q4_project_ple_rows4_k2048(const half* x, const half* weights, float* y,
                                                       int inputs, int outputs, int mode) {
    (void)inputs;
    q4_project_scattered<2048, 4, 8>(x, weights, y, outputs, mode);
}

// ---- INT8 hyper-connection weights: symmetric, one FP16 scale per 64 inputs ----
// Down [R, 4*D] and inject stay row-major. Up [4*D, R] is tiled so a
// lane owns one feature: [tile D/32][head 4][16-input chunk R/16][lane 32][16 bytes],
// scales [tile][head][group R/64][lane]. Feature d of head h is up row h * D + d.
namespace {
__device__ __forceinline__ size_t hc8_up_index(int row, int e, int dim, int k) {
    const int h = row / dim, d = row % dim, chunks = k / 16;
    return ((size_t((d / 32) * 4 + h) * chunks + e / 16) * 32 + d % 32) * 16 + e % 16;
}
__device__ __forceinline__ int hc8_up_scale(int row, int g, int dim, int k) {
    const int h = row / dim, d = row % dim, groups = k / 64;
    return (((d / 32) * 4 + h) * groups + g) * 32 + d % 32;
}
__device__ __forceinline__ float hc8_dot16(int4 q, const float* x) {
    const int words[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            s = fmaf(float((words[w] << (24 - 8 * b)) >> 24), x[w * 4 + b], s);
    }
    return s;
}
} // namespace

// One warp per (row, group of 64 inputs).
extern "C" __global__ void q4_hc8_quantize(const half* w, signed char* q, half* scales, int rows, int k, int tiled) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    const int groups = k / 64;
    if (warp >= rows * groups) return;
    const int row = warp / groups, g = warp % groups;
    const half* src = w + size_t(row) * k + g * 64;
    const float a = __half2float(src[lane]), b = __half2float(src[lane + 32]);
    float m = fmaxf(fabsf(a), fabsf(b));
    for (int s = 16; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
    const half scale = __float2half_rn(m / 127.f);
    const float sc = __half2float(scale);
    const int qa = sc > 0.f ? max(-127, min(127, __float2int_rn(a / sc))) : 0;
    const int qb = sc > 0.f ? max(-127, min(127, __float2int_rn(b / sc))) : 0;
    if (tiled) {
        const int dim = rows / 4;
        q[hc8_up_index(row, g * 64 + lane, dim, k)] = qa;
        q[hc8_up_index(row, g * 64 + lane + 32, dim, k)] = qb;
        if (!lane) scales[hc8_up_scale(row, g, dim, k)] = scale;
    } else {
        q[size_t(row) * k + g * 64 + lane] = qa;
        q[size_t(row) * k + g * 64 + lane + 32] = qb;
        if (!lane) scales[row * groups + g] = scale;
    }
}

// FP16 copy for the multi-row prefill kernels. layout 0: row-major source and output;
// 1: tiled up-projection source, row-major output; 2: row-major source, output in the
// q4_pack_hc order that q4_hc_vec and q4_hc_tile read.
extern "C" __global__ void q4_hc8_dequant(const signed char* q, const half* scales, half* w, int rows, int k, int layout) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * k) return;
    const int row = i / k, e = i % k;
    const int dim = rows / 4;
    const float value = layout == 1 ? float(q[hc8_up_index(row, e, dim, k)]) * __half2float(scales[hc8_up_scale(row, e / 64, dim, k)])
                                    : float(q[i]) * __half2float(scales[row * (k / 64) + e / 64]);
    const int j = e % 256;
    w[layout == 2 ? i - j + (j % 32) * 8 + j / 32 : i] = __float2half_rn(value);
}

// Singleton INT8 down projection with the hyper-connection RMS norm folded in.
// Block b (0..79) takes sixteen rows of stream h = b % 4's 2,560 inputs and writes
// per-stream partial sums [4][320]; blocks 0..3 also write the four inverse RMS values
// that q4_hc8_norm_up_mix reads.
// With an inject row, warp 7 of each block in groups 0..7 also runs one warp chain of the
// FP16 inject dot product (packed layout, as q4_hc_vec): group g of stream h computes
// output g / 2 over inputs [c * 1280, c * 1280 + 1280), c = 2 h + g % 2, lane-local over
// five segments of eight and then warp_sum, and stores it to isum[g / 2][c]. That is chain
// c of the former inject blocks; q4_hc8_norm_up_mix adds the eight chains in order.
// Every load a block waits on issues before the norm, so the norm is done while the
// weights stream in. The sums keep q4_norm's order (thread t adds x[t + 256 i] for
// i = 0..9, then block_sum), so inv and nf match the separate norm kernel bit for bit.
// Apply folds in the previous site's q4_apply: x reads become fmaf(pre_post[h], pre_sub[d], x),
// the FFMA q4_apply stores, and q4_hc8_norm_up_mix_apply writes the updated streams back.
// Apply == 2 also folds in the shared expert's residual add before that: sub[d] becomes
// fmaf(sigmoid(pre_gate[0]), pre_shared[d], pre_sub[d]), the FFMA shared_residual_add stores.
template<int D, int R, int Apply, bool Rows = false>
__device__ __forceinline__ void hc8_norm_down(
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q,
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out,
    const float* __restrict__ pre_post, const float* __restrict__ pre_sub,
    const float* __restrict__ pre_shared = nullptr, const float* __restrict__ pre_gate = nullptr) {
    constexpr int HD = 4 * D;
    constexpr int PER = D / 256;
    constexpr int IT = D / 512;
    constexpr int K_GROUPS = HD / 64;
    // Rows: row blockIdx.y of a verify forward runs the one-row arithmetic on its own buffers.
    if (const int row = Rows ? blockIdx.y : 0) {
        x += row * HD;
        partial += row * (4 * R);
        inv_out += row * 4;
        if (isum) isum += row * 32;
        if (Apply) {
            pre_post += row * 4;
            pre_sub += row * D;
        }
        if (Apply == 2) {
            pre_shared += row * D;
            pre_gate += row;
        }
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // Normalized stream h. Lane l of step it reads 16-float chunk c = 32 it + l as four
    // float4 slots, swizzled by (c >> 1) & 3 so each 8-lane phase hits distinct banks.
    __shared__ float4 nfs[D / 4];
    const int group = blockIdx.x / 4, h = blockIdx.x % 4;
    const int base = h * D;
    float xv[PER], gv[PER], sv[PER], pp = 0.f;
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        xv[i] = x[base + threadIdx.x + i * 256];
        gv[i] = nw[base + threadIdx.x + i * 256];
    }
    if (Apply) {
        pp = pre_post[h];
        if (Apply == 2) {
            const float g = sigmoid(pre_gate[0]);
            #pragma unroll
            for (int i = 0; i < PER; ++i)
                sv[i] = fmaf(g, pre_shared[threadIdx.x + i * 256], pre_sub[threadIdx.x + i * 256]);
        } else {
            #pragma unroll
            for (int i = 0; i < PER; ++i) sv[i] = pre_sub[threadIdx.x + i * 256];
        }
    }
    int4 w[2][IT];
    half sc[2][IT];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = group * 16 + warp * 2 + r;
        #pragma unroll
        for (int it = 0; it < IT; ++it)
            w[r][it] = __ldg(reinterpret_cast<const int4*>(q + size_t(row) * HD + base + it * 512 + lane * 16));
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = group * 16 + warp * 2 + r;
        #pragma unroll
        for (int it = 0; it < IT; ++it) sc[r][it] = scales[row * K_GROUPS + (base + it * 512 + lane * 16) / 64];
    }
    const bool chain = inject && group < 8 && warp == 7;
    const int out = group / 2, c = 2 * h + group % 2;
    uint4 ipk[IT];
    if (chain) {
        #pragma unroll
        for (int seg = 0; seg < IT; ++seg)
            ipk[seg] = *reinterpret_cast<const uint4*>(inject + out * HD + (c * IT + seg) * 256 + lane * 8);
    }
    if (Apply) {
        #pragma unroll
        for (int i = 0; i < PER; ++i) xv[i] = fmaf(pp, sv[i], xv[i]);
    }
    float sq = 0;
    #pragma unroll
    for (int i = 0; i < PER; ++i) sq += xv[i] * xv[i];
    const float inv = rsqrtf(block_sum(sq) / D + 1e-6f);
    if (blockIdx.x < 4 && !threadIdx.x) inv_out[h] = inv;
    float* nfl = reinterpret_cast<float*>(nfs);
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = threadIdx.x + i * 256, k = d / 16, j = (d / 4) % 4;
        nfl[(k * 4 + (j ^ ((k >> 1) & 3))) * 4 + d % 4] = xv[i] * inv * (1.f + gv[i]);
    }
    __syncthreads();
    float acc[2] = {0.f, 0.f};
    #pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int k = it * 32 + lane;
        float n[16];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 v = nfs[k * 4 + (j ^ ((k >> 1) & 3))];
            n[4 * j] = v.x;
            n[4 * j + 1] = v.y;
            n[4 * j + 2] = v.z;
            n[4 * j + 3] = v.w;
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) acc[r] = fmaf(hc8_dot16(w[r][it], n), __half2float(sc[r][it]), acc[r]);
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float a = warp_sum(acc[r]);
        if (!lane) partial[h * R + group * 16 + warp * 2 + r] = a;
    }
    if (chain) {
        float sum = 0.f;
        #pragma unroll
        for (int seg = 0; seg < IT; ++seg) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = (c * IT + seg) * 256 + i * 32 + lane - base, k = d / 16, j = (d / 4) % 4;
                sum = fmaf(nfl[(k * 4 + (j ^ ((k >> 1) & 3))) * 4 + d % 4],
                           __half2float(reinterpret_cast<const half*>(&ipk[seg])[i]), sum);
            }
        }
        sum = warp_sum(sum);
        if (!lane) isum[out * 8 + c] = sum;
    }
}

#define DEFINE_HC8_DOWN_FAMILY(SUFFIX, D_VAL, R_VAL) \
extern "C" __global__ void __launch_bounds__(256, 2) q4_hc8_norm_down##SUFFIX( \
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q, \
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out) { \
    hc8_norm_down<D_VAL, R_VAL, 0>(x, nw, q, scales, inject, partial, isum, inv_out, nullptr, nullptr); \
} \
extern "C" __global__ void __launch_bounds__(256, 2) q4_hc8_norm_down_apply##SUFFIX( \
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q, \
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out, \
    const float* __restrict__ pre_post, const float* __restrict__ pre_sub) { \
    hc8_norm_down<D_VAL, R_VAL, 1>(x, nw, q, scales, inject, partial, isum, inv_out, pre_post, pre_sub); \
} \
extern "C" __global__ void __launch_bounds__(256, 2) q4_hc8_norm_down_apply_sr##SUFFIX( \
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q, \
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out, \
    const float* __restrict__ pre_post, const float* __restrict__ pre_sub, \
    const float* __restrict__ pre_shared, const float* __restrict__ pre_gate) { \
    hc8_norm_down<D_VAL, R_VAL, 2>(x, nw, q, scales, inject, partial, isum, inv_out, pre_post, pre_sub, pre_shared, pre_gate); \
} \
extern "C" __global__ void __launch_bounds__(256, 2) q4_hc8_norm_down_rows##SUFFIX( \
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q, \
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out) { \
    hc8_norm_down<D_VAL, R_VAL, 0, true>(x, nw, q, scales, inject, partial, isum, inv_out, nullptr, nullptr); \
} \
extern "C" __global__ void __launch_bounds__(256, 2) q4_hc8_norm_down_apply_rows##SUFFIX( \
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q, \
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out, \
    const float* __restrict__ pre_post, const float* __restrict__ pre_sub) { \
    hc8_norm_down<D_VAL, R_VAL, 1, true>(x, nw, q, scales, inject, partial, isum, inv_out, pre_post, pre_sub); \
} \
extern "C" __global__ void __launch_bounds__(256, 2) q4_hc8_norm_down_apply_sr_rows##SUFFIX( \
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q, \
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out, \
    const float* __restrict__ pre_post, const float* __restrict__ pre_sub, \
    const float* __restrict__ pre_shared, const float* __restrict__ pre_gate) { \
    hc8_norm_down<D_VAL, R_VAL, 2, true>(x, nw, q, scales, inject, partial, isum, inv_out, pre_post, pre_sub, pre_shared, pre_gate); \
}

DEFINE_HC8_DOWN_FAMILY(, 2560, 320)
DEFINE_HC8_DOWN_FAMILY(_d2048, 2048, 256)
#undef DEFINE_HC8_DOWN_FAMILY

// Singleton INT8 up projection and four-stream mix. A block owns 32 features; warp h
// computes head h for the lane's feature, then one warp mixes the four heads, rebuilding
// the normalized streams from x, the norm weight and the inverse RMS.
template<int D, int R, int Apply, bool Rows = false>
__device__ __forceinline__ void hc8_norm_up_mix(const float* __restrict__ partial, const signed char* __restrict__ q,
                                                const half* __restrict__ scales, float* x,
                                                const float* __restrict__ nw, const float* __restrict__ inv,
                                                float* mixed, const float* __restrict__ isum, float* post,
                                                const float* __restrict__ pre_post, const float* __restrict__ pre_sub,
                                                const float* __restrict__ pre_shared = nullptr,
                                                const float* __restrict__ pre_gate = nullptr) {
    constexpr int HD = 4 * D;
    constexpr int GROUPS = R / 64;
    constexpr int CHUNKS = R / 16;
    constexpr int PART_ITERS = (R + 127) / 128;
    // Rows: row blockIdx.y of a verify forward, as in hc8_norm_down.
    if (const int row = Rows ? blockIdx.y : 0) {
        partial += row * (4 * R);
        x += row * HD;
        inv += row * 4;
        mixed += row * D;
        if (isum) {
            isum += row * 32;
            post += row * 4;
        }
        if (Apply) {
            pre_post += row * 4;
            pre_sub += row * D;
        }
        if (Apply == 2) {
            pre_shared += row * D;
            pre_gate += row;
        }
    }
    __shared__ float low[R];
    __shared__ float gates[4][32];
    const int head = threadIdx.x / 32, lane = threadIdx.x % 32, tile = blockIdx.x;
    float p[PART_ITERS][4];
    #pragma unroll
    for (int j = 0; j < PART_ITERS; ++j) {
        const int i = threadIdx.x + j * 128;
        #pragma unroll
        for (int h = 0; h < 4; ++h) p[j][h] = i < R ? partial[h * R + i] : 0.f;
    }
    float xm[4], gm[4], im[4], pm[4], sv = 0.f;
    if (threadIdx.x < 32) {
        const int d = tile * 32 + lane;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            xm[h] = x[h * D + d];
            gm[h] = nw[h * D + d];
            im[h] = inv[h];
        }
        if (Apply) {
            sv = Apply == 2 ? fmaf(sigmoid(pre_gate[0]), pre_shared[d], pre_sub[d]) : pre_sub[d];
            #pragma unroll
            for (int h = 0; h < 4; ++h) pm[h] = pre_post[h];
        }
    }
    float chains[8];
    const bool gate = isum && !tile && threadIdx.x < 4;
    if (gate) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) chains[c] = isum[threadIdx.x * 8 + c];
    }
    const half* ws = scales + (tile * 4 + head) * GROUPS * 32 + lane;
    half sc[GROUPS];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) sc[g] = ws[g * 32];
    const int4* wq = reinterpret_cast<const int4*>(q) + size_t(tile * 4 + head) * CHUNKS * 32 + lane;
    int4 w[CHUNKS];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) w[c] = __ldg(wq + c * 32);
    if (gate) {
        float v = 0.f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) v += chains[c];
        post[threadIdx.x] = linear_output(v, 2);
    }
    #pragma unroll
    for (int j = 0; j < PART_ITERS; ++j) {
        const int i = threadIdx.x + j * 128;
        if (i < R) low[i] = linear_output(p[j][0] + p[j][1] + p[j][2] + p[j][3], 1);
    }
    __syncthreads();
    float acc = 0.f;
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        float s = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) s += hc8_dot16(w[g * 4 + c], low + (g * 4 + c) * 16);
        acc = fmaf(s, __half2float(sc[g]), acc);
    }
    gates[head][lane] = sigmoid(acc);
    __syncthreads();
    if (threadIdx.x < 32) {
        if (Apply) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) xm[h] = fmaf(pm[h], sv, xm[h]);
        }
        float v = 0.f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) v += xm[h] * im[h] * (1.f + gm[h]) * gates[h][lane];
        mixed[tile * 32 + lane] = __half2float(__float2half_rn(v * .25f));
        if (Apply) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) x[h * D + tile * 32 + lane] = xm[h];
        }
    }
}

#define DEFINE_HC8_UP_FAMILY(SUFFIX, D_VAL, R_VAL) \
extern "C" __global__ void q4_hc8_norm_up_mix##SUFFIX(const float* __restrict__ partial, const signed char* __restrict__ q, \
                                                      const half* __restrict__ scales, float* x, \
                                                      const float* __restrict__ nw, const float* __restrict__ inv, \
                                                      float* mixed, const float* __restrict__ isum, float* post) { \
    hc8_norm_up_mix<D_VAL, R_VAL, 0>(partial, q, scales, x, nw, inv, mixed, isum, post, nullptr, nullptr); \
} \
extern "C" __global__ void q4_hc8_norm_up_mix_apply##SUFFIX(const float* __restrict__ partial, const signed char* __restrict__ q, \
                                                            const half* __restrict__ scales, float* x, \
                                                            const float* __restrict__ nw, const float* __restrict__ inv, \
                                                            float* mixed, const float* __restrict__ isum, float* post, \
                                                            const float* __restrict__ pre_post, const float* __restrict__ pre_sub) { \
    hc8_norm_up_mix<D_VAL, R_VAL, 1>(partial, q, scales, x, nw, inv, mixed, isum, post, pre_post, pre_sub); \
} \
extern "C" __global__ void q4_hc8_norm_up_mix_apply_sr##SUFFIX(const float* __restrict__ partial, const signed char* __restrict__ q, \
                                                               const half* __restrict__ scales, float* x, \
                                                               const float* __restrict__ nw, const float* __restrict__ inv, \
                                                               float* mixed, const float* __restrict__ isum, float* post, \
                                                               const float* __restrict__ pre_post, const float* __restrict__ pre_sub, \
                                                               const float* __restrict__ pre_shared, const float* __restrict__ pre_gate) { \
    hc8_norm_up_mix<D_VAL, R_VAL, 2>(partial, q, scales, x, nw, inv, mixed, isum, post, pre_post, pre_sub, pre_shared, pre_gate); \
} \
extern "C" __global__ void q4_hc8_norm_up_mix_rows##SUFFIX(const float* __restrict__ partial, const signed char* __restrict__ q, \
                                                           const half* __restrict__ scales, float* x, \
                                                           const float* __restrict__ nw, const float* __restrict__ inv, \
                                                           float* mixed, const float* __restrict__ isum, float* post) { \
    hc8_norm_up_mix<D_VAL, R_VAL, 0, true>(partial, q, scales, x, nw, inv, mixed, isum, post, nullptr, nullptr); \
} \
extern "C" __global__ void q4_hc8_norm_up_mix_apply_rows##SUFFIX(const float* __restrict__ partial, const signed char* __restrict__ q, \
                                                                 const half* __restrict__ scales, float* x, \
                                                                 const float* __restrict__ nw, const float* __restrict__ inv, \
                                                                 float* mixed, const float* __restrict__ isum, float* post, \
                                                                 const float* __restrict__ pre_post, const float* __restrict__ pre_sub) { \
    hc8_norm_up_mix<D_VAL, R_VAL, 1, true>(partial, q, scales, x, nw, inv, mixed, isum, post, pre_post, pre_sub); \
} \
extern "C" __global__ void q4_hc8_norm_up_mix_apply_sr_rows##SUFFIX(const float* __restrict__ partial, const signed char* __restrict__ q, \
                                                                    const half* __restrict__ scales, float* x, \
                                                                    const float* __restrict__ nw, const float* __restrict__ inv, \
                                                                    float* mixed, const float* __restrict__ isum, float* post, \
                                                                    const float* __restrict__ pre_post, const float* __restrict__ pre_sub, \
                                                                    const float* __restrict__ pre_shared, const float* __restrict__ pre_gate) { \
    hc8_norm_up_mix<D_VAL, R_VAL, 2, true>(partial, q, scales, x, nw, inv, mixed, isum, post, pre_post, pre_sub, pre_shared, pre_gate); \
}

DEFINE_HC8_UP_FAMILY(, 2560, 320)
DEFINE_HC8_UP_FAMILY(_d2048, 2048, 256)
#undef DEFINE_HC8_UP_FAMILY

// Single-row GatedDeltaNet step with the causal conv folded in: m3tis_qwen35_conv1d_silu
// (rows 1, update_state) then m3tis_qwen35_gdn_step (rows 1, nh_k 16, nh_v 48), in one
// launch of the same grid(48, 4) x block(32, 4). Each block computes the conv outputs it
// reads with the conv kernel's expressions and bf16 store, and otherwise runs gdn_step's
// code (its helpers copied below), so outputs and state match bit for bit.
// The conv state shift waits for every reader of a channel. A v channel has one reader
// block, which shifts it after its last sync. The 12 blocks of key head hk read its q and
// k channels; each counts in on done[hk] and the last one shifts them and resets done[hk].
namespace q4gdn {
constexpr float INV_SQRT_128 = 0.08838834764831845f;
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f32(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }
__device__ __forceinline__ float conv_one(const __nv_bfloat16* __restrict__ raw, const __nv_bfloat16* __restrict__ w,
                                          const __nv_bfloat16* st, int c, int C) {
    const float w0 = __bfloat162float(w[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(w[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(w[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(w[(size_t)c * 4 + 3]);
    const float s0 = __bfloat162float(st[(size_t)0 * C + c]);
    const float s1 = __bfloat162float(st[(size_t)1 * C + c]);
    const float s2 = __bfloat162float(st[(size_t)2 * C + c]);
    const float x = __bfloat162float(raw[c]);
    const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
    return __bfloat162float(__float2bfloat16_rn(silu_f32(acc)));
}
__device__ __forceinline__ void conv_shift(const __nv_bfloat16* __restrict__ raw, __nv_bfloat16* st, int c, int C) {
    const __nv_bfloat16 b1 = st[(size_t)1 * C + c], b2 = st[(size_t)2 * C + c];
    st[(size_t)0 * C + c] = b1;
    st[(size_t)1 * C + c] = b2;
    st[(size_t)2 * C + c] = raw[c];
}
} // namespace q4gdn

template<int NH_V>
__device__ __forceinline__ void q4_gdn_conv_step_impl(
    const __nv_bfloat16* __restrict__ raw, const __nv_bfloat16* __restrict__ cw, __nv_bfloat16* conv_state,
    const float* __restrict__ a_f32, const float* __restrict__ b_f32, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* s, float* __restrict__ out_f32, unsigned* done) {
    constexpr int groups = NH_V / 16, key_dim = 16 * 128, C = 2 * key_dim + NH_V * 128;
    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 32 + tx;
    const int v_col = v_blk * 32 + tx;
    const int hk = hv / groups;

    const size_t s_base = (size_t)hv * (128 * 128);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) s_reg[j] = s[s_base + (size_t)(ty * 32 + j) * 128 + v_col];

    __shared__ float q_sh[128];
    __shared__ float k_sh[128];
    __shared__ float red[4][32];
    __shared__ float red_o[4][32];
    __shared__ float scalars[2];
    __shared__ bool last;

    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    const float qv = q4gdn::conv_one(raw, cw, conv_state, hk * 128 + tid, C);
    const float kv = q4gdn::conv_one(raw, cw, conv_state, key_dim + hk * 128 + tid, C);
    const float v_val = q4gdn::conv_one(raw, cw, conv_state, 2 * key_dim + hv * 128 + v_col, C);

    const float q2 = q4gdn::warp_sum(qv * qv);
    const float k2 = q4gdn::warp_sum(kv * kv);
    if (tx == 0) {
        red[ty][0] = q2;
        red[ty][1] = k2;
    }
    if (tid == 0) {
        const float a_val = a_f32[hv];
        const float b_val = b_f32[hv];
        const float g = neg_exp_a * q4gdn::softplus_f32(a_val + dt_b);
        scalars[0] = expf(g);
        scalars[1] = q4gdn::sigmoid_f32(b_val);
    }
    __syncthreads();

    const float q_norm = rsqrtf(red[0][0] + red[1][0] + red[2][0] + red[3][0] + 1e-6f) * q4gdn::INV_SQRT_128;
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

    if (ty == 0) out_f32[(size_t)hv * 128 + v_col] = red_o[0][tx] + red_o[1][tx] + red_o[2][tx] + red_o[3][tx];
#pragma unroll
    for (int j = 0; j < 32; ++j) s[s_base + (size_t)(ty * 32 + j) * 128 + v_col] = s_reg[j];

    // Every thread's conv reads were consumed before the syncs above.
    if (ty == 0) q4gdn::conv_shift(raw, conv_state, 2 * key_dim + hv * 128 + v_col, C);
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(done + hk, 1u) == groups * 4 - 1;
    }
    __syncthreads();
    if (last) {
        __threadfence();
        q4gdn::conv_shift(raw, conv_state, hk * 128 + tid, C);
        q4gdn::conv_shift(raw, conv_state, key_dim + hk * 128 + tid, C);
        if (tid == 0) done[hk] = 0;
    }
}

extern "C" __global__ void __launch_bounds__(128) q4_gdn_conv_step(
    const __nv_bfloat16* __restrict__ raw, const __nv_bfloat16* __restrict__ cw, __nv_bfloat16* conv_state,
    const float* __restrict__ a_f32, const float* __restrict__ b_f32, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* s, float* __restrict__ out_f32, unsigned* done) {
    q4_gdn_conv_step_impl<48>(raw, cw, conv_state, a_f32, b_f32, a_log, dt_bias, s, out_f32, done);
}

extern "C" __global__ void __launch_bounds__(128) q4_gdn_conv_step_v32(
    const __nv_bfloat16* __restrict__ raw, const __nv_bfloat16* __restrict__ cw, __nv_bfloat16* conv_state,
    const float* __restrict__ a_f32, const float* __restrict__ b_f32, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* s, float* __restrict__ out_f32, unsigned* done) {
    q4_gdn_conv_step_impl<32>(raw, cw, conv_state, a_f32, b_f32, a_log, dt_bias, s, out_f32, done);
}

// ---- Tensor-core prefill hyper-connection projections (FP16 MMA, FP32 accumulate) ----
// FP32 activations enter as an FP16 pair x = hi + lo (about 22 significant bits) and the FP16
// weights are exact, so each product keeps near-FP32 precision. The summation order differs from
// q4_hc_tile and q4_hc_up_rows, which stay the exact path (M3TIS_QWEN4_EXACT selects them).
namespace {
using namespace nvcuda;

__device__ __forceinline__ void hc_split4(float4 v, half* hi, half* lo) {
    const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half h = __float2half_rn(f[i]);
        hi[i] = h;
        lo[i] = __float2half_rn(f[i] - __half2float(h));
    }
}

constexpr int HCD_BM = 64, HCD_BN = 64, HCD_BK = 32, HCD_LD = HCD_BK + 8;
constexpr int HCU_BM = 32, HCU_BF = 64, HCU_BK = 32, HCU_LD = HCU_BK + 8;
struct HcUpStage {
    half ahi[HCU_BM][HCU_LD], alo[HCU_BM][HCU_LD], b[4 * HCU_BF][HCU_LD];
};
union HcUpSmem {
    HcUpStage st;
    float logit[HCU_BM][4 * HCU_BF + 4];
};
} // namespace

// part[z][r][R] = nf[r][4*D] . down[R][4*D]^T over K slice z (row-major FP16 down).
template<int D, int R>
__device__ __forceinline__ void q4_hc_down_tc_impl(
        const float* __restrict__ nf, const half* __restrict__ down, float* __restrict__ part,
        int rows, int padded, int kslice) {
    constexpr int width = 4 * D;
    __shared__ __align__(32) half ahi[HCD_BM][HCD_LD], alo[HCD_BM][HCD_LD], bs[HCD_BN][HCD_LD];
    const int tid = threadIdx.x, warp = tid / 32;
    const int col0 = blockIdx.x * HCD_BN, row0 = blockIdx.y * HCD_BM, k0 = blockIdx.z * kslice;
    const int wm = warp / 2, wn = warp % 2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    float4 ra[4];
    uint4 rb[2];
    auto gload = [&](int k) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128, r = idx / 8, c = (idx % 8) * 4;
            const int gr = min(row0 + r, rows - 1);
            ra[i] = *reinterpret_cast<const float4*>(nf + (size_t)gr * width + k + c);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128, n = idx / 4, c = (idx % 4) * 8;
            rb[i] = *reinterpret_cast<const uint4*>(down + (size_t)(col0 + n) * width + k + c);
        }
    };
    gload(k0);
    for (int k = k0; k < k0 + kslice; k += HCD_BK) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128, r = idx / 8, c = (idx % 8) * 4;
            hc_split4(ra[i], &ahi[r][c], &alo[r][c]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128, n = idx / 4, c = (idx % 4) * 8;
            *reinterpret_cast<uint4*>(&bs[n][c]) = rb[i];
        }
        __syncthreads();
        if (k + HCD_BK < k0 + kslice) gload(k + HCD_BK);
#pragma unroll
        for (int kk = 0; kk < HCD_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fh[2], fl[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(fh[i], &ahi[wm * 32 + i * 16][kk], HCD_LD);
                wmma::load_matrix_sync(fl[i], &alo[wm * 32 + i * 16][kk], HCD_LD);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &bs[wn * 32 + j * 16][kk], HCD_LD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(acc[i][j], fl[i], fb[j], acc[i][j]);
                    wmma::mma_sync(acc[i][j], fh[i], fb[j], acc[i][j]);
                }
        }
    }
    float* out = part + (size_t)blockIdx.z * padded * R;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(out + (size_t)(row0 + wm * 32 + i * 16) * R + col0 + wn * 32 + j * 16,
                                    acc[i][j], R, wmma::mem_row_major);
}

extern "C" __global__ void __launch_bounds__(128) q4_hc_down_tc(
        const float* __restrict__ nf, const half* __restrict__ down, float* __restrict__ part,
        int rows, int padded, int kslice) {
    q4_hc_down_tc_impl<2560, 320>(nf, down, part, rows, padded, kslice);
}
extern "C" __global__ void __launch_bounds__(128) q4_hc_down_tc_d2048(
        const float* __restrict__ nf, const half* __restrict__ down, float* __restrict__ part,
        int rows, int padded, int kslice) {
    q4_hc_down_tc_impl<2048, 256>(nf, down, part, rows, padded, kslice);
}

namespace {
__device__ __forceinline__ void hc_cp16(void* dst, const void* src, int bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                 "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(bytes) : "memory");
}
constexpr int HCH_BM = 128, HCH_STAGES = 3;
}

template<int D, int R>
__device__ __forceinline__ void q4_hc_down_tc_h_impl(
        const half* __restrict__ nf, const half* __restrict__ down, float* __restrict__ part,
        int rows, int padded, int kslice) {
    constexpr int width = 4 * D;
    __shared__ __align__(128) half as[HCH_STAGES][HCH_BM][HCD_LD], bs[HCH_STAGES][HCD_BN][HCD_LD];
    const int tid = threadIdx.x, warp = tid / 32;
    const int col0 = blockIdx.x * HCD_BN, row0 = blockIdx.y * HCH_BM, k0 = blockIdx.z * kslice;
    const int wm = warp / 2, wn = warp % 2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    const int steps = kslice / HCD_BK;
    auto issue = [&](int step) {
        if (step < steps) {
            const int k = k0 + step * HCD_BK, s = step % HCH_STAGES;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * 256, r = idx / 4, c = (idx % 4) * 8;
                hc_cp16(&as[s][r][c], nf + (size_t)min(row0 + r, rows - 1) * width + k + c, row0 + r < rows ? 16 : 0);
            }
            const int r = tid / 4, c = (tid % 4) * 8;
            hc_cp16(&bs[s][r][c], down + (size_t)(col0 + r) * width + k + c);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int stage = 0; stage < HCH_STAGES - 1; ++stage) issue(stage);
    for (int step = 0; step < steps; ++step) {
        asm volatile("cp.async.wait_group %0;" :: "n"(HCH_STAGES - 2) : "memory");
        __syncthreads();
        const int s = step % HCH_STAGES;
#pragma unroll
        for (int kk = 0; kk < HCD_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &as[s][wm * 32 + i * 16][kk], HCD_LD);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &bs[s][wn * 32 + j * 16][kk], HCD_LD);
#pragma unroll
                for (int i = 0; i < 2; ++i) wmma::mma_sync(acc[i][j], fa[i], fb, acc[i][j]);
            }
        }
        issue(step + HCH_STAGES - 1);
    }
    float* out = part + (size_t)blockIdx.z * padded * R;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(out + (size_t)(row0 + wm * 32 + i * 16) * R + col0 + wn * 32 + j * 16,
                                    acc[i][j], R, wmma::mem_row_major);
}

extern "C" __global__ void __launch_bounds__(256) q4_hc_down_tc_h(
        const half* __restrict__ nf, const half* __restrict__ down, float* __restrict__ part,
        int rows, int padded, int kslice) {
    q4_hc_down_tc_h_impl<2560, 320>(nf, down, part, rows, padded, kslice);
}
extern "C" __global__ void __launch_bounds__(256) q4_hc_down_tc_h_d2048(
        const half* __restrict__ nf, const half* __restrict__ down, float* __restrict__ part,
        int rows, int padded, int kslice) {
    q4_hc_down_tc_h_impl<2048, 256>(nf, down, part, rows, padded, kslice);
}

// low = linear_output(sum of the K slices in order, 1).
extern "C" __global__ void q4_hc_down_reduce(const float* __restrict__ part, float* __restrict__ low,
                                             int rows, int padded, int splits, int lowrank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * lowrank) return;
    float s = part[i];
    for (int z = 1; z < splits; ++z) s += part[(size_t)z * padded * lowrank + i];
    low[i] = linear_output(s, 1);
}

// The inject side of q4_hc_tile alone: warp w of block r writes post[4r + w], bit for bit.
extern "C" __global__ void q4_hc_inject_rows(const float* __restrict__ x, const half* __restrict__ inject,
                                             float* post) {
    const int row = blockIdx.x, warp = threadIdx.x / 32;
    const float sum = hc_dot_impl<10240>(x + (size_t)row * 10240, inject + warp * 10240);
    if (threadIdx.x % 32 == 0) post[4 * row + warp] = linear_output(sum, 2);
}
extern "C" __global__ void q4_hc_inject_rows_d2048(const float* __restrict__ x, const half* __restrict__ inject,
                                                   float* post) {
    const int row = blockIdx.x, warp = threadIdx.x / 32;
    const float sum = hc_dot_impl<8192>(x + (size_t)row * 8192, inject + warp * 8192);
    if (threadIdx.x % 32 == 0) post[4 * row + warp] = linear_output(sum, 2);
}

// Up projection, sigmoid gates and head mix for 32 rows x 64 features x 4 heads per block.
template<int R>
__device__ __forceinline__ void q4_hc_up_tc_impl(
        const float* __restrict__ low, const half* __restrict__ up, const float* __restrict__ norm,
        float* __restrict__ mixed, int dim, int rows) {
    __shared__ __align__(32) HcUpSmem sm;
    const int tid = threadIdx.x, warp = tid / 32;
    const int d0 = blockIdx.x * HCU_BF, row0 = blockIdx.y * HCU_BM;
    const int wm = warp / 4, h = warp % 4;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.f);
    for (int k = 0; k < R; k += HCU_BK) {
        __syncthreads();
        {
            const int r = tid / 8, c = (tid % 8) * 4;
            const int gr = min(row0 + r, rows - 1);
            const float4 v = *reinterpret_cast<const float4*>(low + (size_t)gr * R + k + c);
            hc_split4(v, &sm.st.ahi[r][c], &sm.st.alo[r][c]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256, n = idx / 4, c = (idx % 4) * 8;
            const int head = n / HCU_BF, f = n % HCU_BF;
            *reinterpret_cast<uint4*>(&sm.st.b[n][c]) =
                *reinterpret_cast<const uint4*>(up + (size_t)(head * dim + d0 + f) * R + k + c);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < HCU_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fh, fl;
            wmma::load_matrix_sync(fh, &sm.st.ahi[wm * 16][kk], HCU_LD);
            wmma::load_matrix_sync(fl, &sm.st.alo[wm * 16][kk], HCU_LD);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sm.st.b[h * HCU_BF + j * 16][kk], HCU_LD);
                wmma::mma_sync(acc[j], fl, fb, acc[j]);
                wmma::mma_sync(acc[j], fh, fb, acc[j]);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wmma::store_matrix_sync(&sm.logit[wm * 16][h * HCU_BF + j * 16], acc[j], 4 * HCU_BF + 4,
                                wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < HCU_BM * HCU_BF; i += 256) {
        const int r = i / HCU_BF, f = i % HCU_BF, row = row0 + r, d = d0 + f;
        if (row >= rows) continue;
        float value = 0;
#pragma unroll
        for (int hh = 0; hh < 4; ++hh)
            value += norm[((size_t)row * 4 + hh) * dim + d] * sigmoid(sm.logit[r][hh * HCU_BF + f]);
        mixed[(size_t)row * dim + d] = __half2float(__float2half_rn(value * .25f));
    }
}

extern "C" __global__ void __launch_bounds__(256) q4_hc_up_tc(
        const float* __restrict__ low, const half* __restrict__ up, const float* __restrict__ norm,
        float* __restrict__ mixed, int dim, int rows) {
    q4_hc_up_tc_impl<320>(low, up, norm, mixed, dim, rows);
}
extern "C" __global__ void __launch_bounds__(256) q4_hc_up_tc_r256(
        const float* __restrict__ low, const half* __restrict__ up, const float* __restrict__ norm,
        float* __restrict__ mixed, int dim, int rows) {
    q4_hc_up_tc_impl<256>(low, up, norm, mixed, dim, rows);
}

namespace {
constexpr int HCU2_BM = 64;
struct HcUpStageH {
    half a[HCU2_BM][HCU_LD];
    half b[2][4 * HCU_BF][HCU_LD];
};
union HcUpSmemH {
    HcUpStageH st;
    float logit[32][4 * HCU_BF + 4];
};
}

template<int R>
__device__ __forceinline__ void q4_hc_up_tc_h_impl(
        const float* __restrict__ low, const half* __restrict__ up, const half* __restrict__ norm,
        float* __restrict__ mixed, int dim, int rows) {
    __shared__ __align__(128) HcUpSmemH sm;
    const int tid = threadIdx.x, warp = tid / 32;
    const int d0 = blockIdx.x * HCU_BF, row0 = blockIdx.y * HCU2_BM;
    const int wm = warp / 4, h = warp % 4;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    float4 va[2];
    auto load_a = [&](int k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256, r = idx / 8, c = (idx % 8) * 4;
            va[i] = *reinterpret_cast<const float4*>(low + (size_t)min(row0 + r, rows - 1) * R + k + c);
        }
    };
    auto store_a = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256, r = idx / 8, c = (idx % 8) * 4;
            sm.st.a[r][c] = __float2half_rn(va[i].x);
            sm.st.a[r][c + 1] = __float2half_rn(va[i].y);
            sm.st.a[r][c + 2] = __float2half_rn(va[i].z);
            sm.st.a[r][c + 3] = __float2half_rn(va[i].w);
        }
    };
    auto load_b = [&](int k, int s) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256, n = idx / 4, c = (idx % 4) * 8;
            const int head = n / HCU_BF, f = n % HCU_BF;
            hc_cp16(&sm.st.b[s][n][c], up + (size_t)(head * dim + d0 + f) * R + k + c);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load_b(0, 0);
    load_a(0);
    store_a();
    constexpr int steps = R / HCU_BK;
    for (int step = 0; step < steps; ++step) {
        const int s = step & 1;
        if (step + 1 < steps) {
            load_b((step + 1) * HCU_BK, s ^ 1);
            load_a((step + 1) * HCU_BK);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < HCU_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &sm.st.a[wm * 32 + i * 16][kk], HCU_LD);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sm.st.b[s][h * HCU_BF + j * 16][kk], HCU_LD);
#pragma unroll
                for (int i = 0; i < 2; ++i) wmma::mma_sync(acc[i][j], fa[i], fb, acc[i][j]);
            }
        }
        __syncthreads();
        if (step + 1 < steps) store_a();
    }
    for (int pass = 0; pass < 2; ++pass) {
        if (wm == pass) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    wmma::store_matrix_sync(&sm.logit[i * 16][h * HCU_BF + j * 16], acc[i][j], 4 * HCU_BF + 4,
                                            wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < 32 * HCU_BF; i += 256) {
            const int r = i / HCU_BF, f = i % HCU_BF, row = row0 + pass * 32 + r, d = d0 + f;
            if (row >= rows) continue;
            float value = 0;
#pragma unroll
            for (int hh = 0; hh < 4; ++hh)
                value += __half2float(norm[((size_t)row * 4 + hh) * dim + d]) * sigmoid(sm.logit[r][hh * HCU_BF + f]);
            mixed[(size_t)row * dim + d] = __half2float(__float2half_rn(value * .25f));
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256) q4_hc_up_tc_h(
        const float* __restrict__ low, const half* __restrict__ up, const half* __restrict__ norm,
        float* __restrict__ mixed, int dim, int rows) {
    q4_hc_up_tc_h_impl<320>(low, up, norm, mixed, dim, rows);
}
extern "C" __global__ void __launch_bounds__(256) q4_hc_up_tc_h_r256(
        const float* __restrict__ low, const half* __restrict__ up, const half* __restrict__ norm,
        float* __restrict__ mixed, int dim, int rows) {
    q4_hc_up_tc_h_impl<256>(low, up, norm, mixed, dim, rows);
}

// Tensor-core prefill attention for sparse-index layers (rows >= 16). One CTA per (row, KV head)
// runs the head's twelve query heads as one 16-row MMA tile over the row's visible tokens
// (q4_cache_token order: the selected blocks, then the partial final block), 32 keys per step
// with an online softmax. Scores use FP16 inputs with FP32 accumulation; P enters the value
// MMA as an FP16 hi/lo pair. Matches m3tis_qwen4_sparse_prefill to rounding, not bit for bit.
// The token mapping and output gate repeat q4_visible_count, q4_cache_token and the half
// gate_attention from qwen4_sparse_decode.cuh and qwen35_ops.cu.
namespace q4attn {
constexpr int KEYS = 32, LD = 264, SLD = KEYS + 4, PLD = KEYS + 8;
struct Smem {
    half q[16][LD];
    half k[KEYS][LD];
    half v[KEYS][LD];
    float s[16][SLD];
    half phi[16][PLD], plo[16][PLD];
    float alpha[16], l[16];
};
__device__ __forceinline__ int visible_count(int length) { return min(length, 2048 + length % 4); }
__device__ __forceinline__ int cache_token(const int* blocks, int index, int length, int capacity) {
    int token = index;
    if (length / 4 > 512)
        token = index < 2048 ? blocks[index / 4] * 4 + index % 4 : length / 4 * 4 + index - 2048;
    return token < capacity ? token : token % capacity;
}
__device__ __forceinline__ half2 gate(float x, float y, half2 g, bool sparse) {
    if (!sparse) {
        const float2 f = __half22float2(g);
        return __floats2half2_rn(float(half(x)) * (1.f / (1.f + __expf(-f.x))),
                                 float(half(y)) * (1.f / (1.f + __expf(-f.y))));
    }
    const half2 sig = h2rcp(__hadd2(__float2half2_rn(1.f), h2exp(__hneg2(g))));
    return __hmul2(__floats2half2_rn(x, y), sig);
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void* p) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ uint32_t u32(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }
}  // namespace q4attn

template<int NH_Q, int MODE = 0>
__device__ __forceinline__ void q4_sparse_prefill_tc_impl(
    const half* __restrict__ q, const half* __restrict__ gate, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ out, const int* __restrict__ blocks, int pos, int capacity,
    m3tis_tkv::F16View view = {}) {
    using namespace q4attn;
    constexpr int H_PER_KV = NH_Q / 2;
    constexpr int WARP_H = H_PER_KV / 4;
    __shared__ __align__(16) Smem sm;
    const int row = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, t = lane % 4;
    const int length = pos + row + 1, count = visible_count(length);
    const int* sel = blocks + row * 512;
    for (int i = tid; i < 16 * 32; i += 128) {
        const int h = i / 32, c = (i % 32) * 8;
        *reinterpret_cast<uint4*>(&sm.q[h][c]) = h < H_PER_KV
            ? *reinterpret_cast<const uint4*>(q + (size_t(row) * NH_Q + kh * H_PER_KV + h) * 256 + c) : make_uint4(0, 0, 0, 0);
    }
    for (int i = tid; i < (16 - H_PER_KV) * PLD; i += 128) {
        sm.phi[H_PER_KV + i / PLD][i % PLD] = __float2half(0.f);
        sm.plo[H_PER_KV + i / PLD][i % PLD] = __float2half(0.f);
    }
    if (tid < 16) sm.alpha[tid] = 1.f;
    __syncthreads();
    uint32_t qa[16][4];
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int c = ks * 16 + 2 * t;
        qa[ks][0] = u32(&sm.q[g][c]);
        qa[ks][1] = u32(&sm.q[g + 8][c]);
        qa[ks][2] = u32(&sm.q[g][c + 8]);
        qa[ks][3] = u32(&sm.q[g + 8][c + 8]);
    }
    float o[8][4] = {};
    float m_run[WARP_H], l_run[WARP_H];
    #pragma unroll
    for (int j = 0; j < WARP_H; ++j) {
        m_run[j] = -1e30f;
        l_run[j] = 0.f;
    }
    for (int start = 0; start < count; start += KEYS) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = tid + j * 128, key = i / 32, c = (i % 32) * 8, idx = start + key;
            if (idx < count) {
                if constexpr (MODE) {
                    const int token = m3tis_tkv::q4_cache_token_abs(sel, idx, length);
                    *reinterpret_cast<uint4*>(&sm.k[key][c]) =
                        m3tis_tkv::load_tiered_kv_token_f16<256, MODE, false>(view, token, kh, lane);
                    *reinterpret_cast<uint4*>(&sm.v[key][c]) =
                        m3tis_tkv::load_tiered_kv_token_f16<256, MODE, true>(view, token, kh, lane);
                } else {
                    const size_t off = (size_t(cache_token(sel, idx, length, capacity)) * 2 + kh) * 256 + c;
                    cp16(&sm.k[key][c], k + off);
                    cp16(&sm.v[key][c], v + off);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.k[key][c]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm.v[key][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        if constexpr (!MODE) asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();
        {
            float s[4] = {};
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int c = ks * 16 + 2 * t;
                mma(s, qa[ks], u32(&sm.k[warp * 8 + g][c]), u32(&sm.k[warp * 8 + g][c + 8]));
            }
            sm.s[g][warp * 8 + 2 * t] = s[0] * (1.f / 16);
            sm.s[g][warp * 8 + 2 * t + 1] = s[1] * (1.f / 16);
            sm.s[g + 8][warp * 8 + 2 * t] = s[2] * (1.f / 16);
            sm.s[g + 8][warp * 8 + 2 * t + 1] = s[3] * (1.f / 16);
        }
        __syncthreads();
        const bool valid = start + lane < count;
        #pragma unroll
        for (int j = 0; j < WARP_H; ++j) {
            const int h = warp * WARP_H + j;
            const float sc = valid ? sm.s[h][lane] : -1e30f;
            float mb = sc;
            #pragma unroll
            for (int off = 16; off; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
            const float mn = fmaxf(m_run[j], mb), al = __expf(m_run[j] - mn);
            const float p = valid ? __expf(sc - mn) : 0.f;
            float ps = p;
            #pragma unroll
            for (int off = 16; off; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off);
            l_run[j] = l_run[j] * al + ps;
            m_run[j] = mn;
            const half hi = __float2half_rn(p);
            sm.phi[h][lane] = hi;
            sm.plo[h][lane] = __float2half_rn(p - __half2float(hi));
            if (!lane) sm.alpha[h] = al;
        }
        __syncthreads();
        const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o[nt][0] *= a0; o[nt][1] *= a0; o[nt][2] *= a1; o[nt][3] *= a1;
        }
        #pragma unroll
        for (int ks = 0; ks < KEYS / 16; ++ks) {
            const int c = ks * 16 + 2 * t;
            const uint32_t ph[4] = {u32(&sm.phi[g][c]), u32(&sm.phi[g + 8][c]), u32(&sm.phi[g][c + 8]), u32(&sm.phi[g + 8][c + 8])};
            const uint32_t pl[4] = {u32(&sm.plo[g][c]), u32(&sm.plo[g + 8][c]), u32(&sm.plo[g][c + 8]), u32(&sm.plo[g + 8][c + 8])};
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int d0 = warp * 64 + np * 16, mi = lane / 8;
                uint32_t b[4];
                ldsm_x4_trans(b, &sm.v[ks * 16 + (mi & 1) * 8 + lane % 8][d0 + (mi >> 1) * 8]);
                mma(o[2 * np], pl, b[0], b[1]);
                mma(o[2 * np], ph, b[0], b[1]);
                mma(o[2 * np + 1], pl, b[2], b[3]);
                mma(o[2 * np + 1], ph, b[2], b[3]);
            }
        }
    }
    if (!lane) {
        #pragma unroll
        for (int j = 0; j < WARP_H; ++j) sm.l[warp * WARP_H + j] = l_run[j];
    }
    __syncthreads();
    const bool sparse = length / 4 > 512;
    #pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
        const int h = g + half_row * 8;
        if (h >= H_PER_KV) continue;
        const float l = sm.l[h], inv = l > 0.f ? 1.f / l : 0.f;
        const size_t base = size_t(row) * NH_Q + kh * H_PER_KV + h;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d = warp * 64 + nt * 8 + 2 * t;
            const half2 gt = *reinterpret_cast<const half2*>(gate + base * 512 + 256 + d);
            *reinterpret_cast<half2*>(out + base * 256 + d) =
                q4attn::gate(o[nt][half_row * 2] * inv, o[nt][half_row * 2 + 1] * inv, gt, sparse);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) q4_sparse_prefill_tc(
    const half* __restrict__ q, const half* __restrict__ gate, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ out, const int* __restrict__ blocks, int pos, int capacity) {
    q4_sparse_prefill_tc_impl<24>(q, gate, k, v, out, blocks, pos, capacity);
}
extern "C" __global__ void __launch_bounds__(128, 2) q4_sparse_prefill_tc_h16(
    const half* __restrict__ q, const half* __restrict__ gate, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ out, const int* __restrict__ blocks, int pos, int capacity) {
    q4_sparse_prefill_tc_impl<16>(q, gate, k, v, out, blocks, pos, capacity);
}


#define Q4_TC_TIERED(FMT, MODE, SUFFIX, NH) extern "C" __global__ __launch_bounds__(128, 2) void q4_sparse_prefill_tc_tiered_##FMT##SUFFIX( \
        const half* q, const half* gate, half* out, const int* blocks, int pos, \
        m3tis_tkv::F16View view, const int* position) { \
    if (position) pos = position[0]; \
    view.control(position); \
    q4_sparse_prefill_tc_impl<NH, MODE>(q, gate, nullptr, nullptr, out, blocks, pos, view.hot_cap, view); \
}
Q4_TC_TIERED(q4, 1, , 24)
Q4_TC_TIERED(q4, 1, _h16, 16)
Q4_TC_TIERED(int8, 2, , 24)
Q4_TC_TIERED(int8, 2, _h16, 16)
Q4_TC_TIERED(kvarn2, 4, , 24)
Q4_TC_TIERED(kvarn2, 4, _h16, 16)
#undef Q4_TC_TIERED

// Prefill-only GatedDeltaNet recurrence, bit-identical to m3tis_qwen35_gdn_step (qwen35_ops.cu,
// left untouched for decode). The step kernel spends most of each token waiting: it loads q/k,
// reduces their norms and evaluates the gates inside the sequential loop, and syncs five times.
// q4_gdn_prep moves everything that does not depend on the state into a parallel pass, using
// the same expressions in the same order; q4_gdn_prefill then streams those values in with
// cp.async and reduces within warps, so it needs one barrier per four tokens.
// Helpers: namespace q4gdn above (copies of m3tis_q35's warp_sum, sigmoid_f32, softplus_f32).

// qk[t, hk] = [q * q_norm (128) | k * k_norm (128)] f32; gates[t, hv] = {decay, beta}.
// Launch: grid(rows, nh_k), block(128).
extern "C" __global__ void __launch_bounds__(128) q4_gdn_prep(
    const __nv_bfloat16* __restrict__ qkv_conv, const float* __restrict__ a_f32,
    const float* __restrict__ b_f32, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ qk, float* __restrict__ gates, int32_t nh_k, int32_t nh_v, int32_t ab_stride
) {
    const int t = blockIdx.x, hk = blockIdx.y, tid = threadIdx.x, ty = tid >> 5, tx = tid & 31;
    const int key_dim = nh_k * 128;
    const size_t row_off = (size_t)t * (2 * key_dim + nh_v * 128);
    const float qv = __bfloat162float(qkv_conv[row_off + (size_t)hk * 128 + tid]);
    const float kv = __bfloat162float(qkv_conv[row_off + (size_t)key_dim + (size_t)hk * 128 + tid]);
    const float q2 = q4gdn::warp_sum(qv * qv);
    const float k2 = q4gdn::warp_sum(kv * kv);
    __shared__ float red[4][2];
    if (tx == 0) {
        red[ty][0] = q2;
        red[ty][1] = k2;
    }
    const int groups = nh_v / nh_k;
    if (tid < groups) {
        const int hv = hk * groups + tid;
        const float neg_exp_a = -expf(a_log[hv]);
        const float dt_b = dt_bias[hv];
        const float a_val = a_f32[(size_t)t * ab_stride + hv];
        const float b_val = b_f32[(size_t)t * ab_stride + hv];
        const float g = neg_exp_a * q4gdn::softplus_f32(a_val + dt_b);
        gates[((size_t)t * nh_v + hv) * 2] = expf(g);
        gates[((size_t)t * nh_v + hv) * 2 + 1] = q4gdn::sigmoid_f32(b_val);
    }
    __syncthreads();
    const float q_norm = rsqrtf(red[0][0] + red[1][0] + red[2][0] + red[3][0] + 1e-6f) * q4gdn::INV_SQRT_128;
    const float k_norm = rsqrtf(red[0][1] + red[1][1] + red[2][1] + red[3][1] + 1e-6f);
    float* o = qk + ((size_t)t * nh_k + hk) * 256;
    o[tid] = qv * q_norm;
    o[128 + tid] = kv * k_norm;
}

// Same arithmetic as m3tis_qwen35_gdn_step: each thread owns one V column and 32 K rows of
// one head's state, so its FMA chains keep their order. Warp w of the CTA owns columns
// 8w..8w+7 and all 128 K rows of them (lane = 8 * row_block + column), so the four row-block
// partial sums meet through shuffles in the step kernel's red[0] + red[1] + red[2] + red[3]
// order. Warps share only the staged inputs, which cp.async brings in a window of WIN tokens
// at a time, one window ahead: one barrier per window instead of five per token, and the
// warps run unsynchronized within a window.
// Launch: grid(nh_v, 4), block(32, 4). out_f32 is required; s_out may alias s_in.
extern "C" __global__ void __launch_bounds__(128) q4_gdn_prefill(
    const __nv_bfloat16* __restrict__ qkv_conv, const float* __restrict__ qk,
    const float* __restrict__ gates, const float* s_in, float* s_out, float* __restrict__ out_f32,
    int32_t rows, int32_t nh_k, int32_t nh_v
) {
    constexpr int WIN = 4, V = 288, G = 304, STAGE = 308;
    if (rows <= 0) return;
    const int hv = blockIdx.x, lane = threadIdx.x, w = threadIdx.y, tid = w * 32 + lane;
    const int ty = lane >> 3, c = lane & 7, col = w * 8 + c;   // col: 0..31 within the CTA
    const int v_col = blockIdx.y * 32 + col;
    const int hk = hv / (nh_v / nh_k);
    const int key_dim = nh_k * 128;

    // Per token: [q | k] with a 36-float stride per 32-row block, 32 bf16 v values, the gates.
    __shared__ __align__(16) float stage[2 * WIN][STAGE];
    // Threads 0..63 copy the 1 KiB [q | k] row in 16-byte chunks, 64..67 the v values, 68 the
    // gates.
    const char* src = nullptr;
    size_t src_stride = 0;
    int dst = 0, bytes = 0;
    if (tid < 64) {
        src = (const char*)(qk + (size_t)hk * 256 + (tid >> 5) * 128 + (tid & 31) * 4);
        src_stride = (size_t)nh_k * 256 * 4;
        dst = (tid >> 5) * 144 + ((tid & 31) >> 3) * 36 + (tid & 7) * 4;
        bytes = 16;
    } else if (tid < 68) {
        src = (const char*)(qkv_conv + (size_t)(2 * key_dim) + (size_t)hv * 128 + blockIdx.y * 32 + (tid - 64) * 8);
        src_stride = (size_t)(2 * key_dim + nh_v * 128) * 2;
        dst = V + (tid - 64) * 4;
        bytes = 16;
    } else if (tid == 68) {
        src = (const char*)(gates + (size_t)hv * 2);
        src_stride = (size_t)nh_v * 2 * 4;
        dst = G;
        bytes = 8;
    }
    auto fetch = [&](int t0, int half) {
#pragma unroll
        for (int u = 0; u < WIN; ++u) {
            if (t0 + u < rows && bytes) {
                const unsigned d = (unsigned)__cvta_generic_to_shared(&stage[half * WIN + u][dst]);
                const char* g = src + (size_t)(t0 + u) * src_stride;
                if (bytes == 16)
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(g));
                else
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(d), "l"(g));
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const size_t s_base = (size_t)hv * (128 * 128);
    float s_reg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) s_reg[j] = s_in[s_base + (size_t)(ty * 32 + j) * 128 + v_col];

    float* out_col = out_f32 + (size_t)hv * 128 + v_col;
    const size_t out_stride = (size_t)nh_v * 128;
    auto token = [&](const float* st, int t) {
        const float* q_sh = st + ty * 36;
        const float* k_sh = q_sh + 144;
        const float decay = st[G], beta = st[G + 1];
        const float v_val = __bfloat162float(((const __nv_bfloat16*)(st + V))[col]);
        float kv_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            s_reg[j] *= decay;
            kv_part = fmaf(s_reg[j], k_sh[j], kv_part);
        }
        const float r0 = __shfl_sync(0xffffffffu, kv_part, c);
        const float r1 = __shfl_sync(0xffffffffu, kv_part, 8 + c);
        const float r2 = __shfl_sync(0xffffffffu, kv_part, 16 + c);
        const float r3 = __shfl_sync(0xffffffffu, kv_part, 24 + c);
        const float kv_mem = r0 + r1 + r2 + r3;
        const float delta = (v_val - kv_mem) * beta;
        float o_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            s_reg[j] = fmaf(k_sh[j], delta, s_reg[j]);
            o_part = fmaf(s_reg[j], q_sh[j], o_part);
        }
        const float o0 = __shfl_sync(0xffffffffu, o_part, c);
        const float o1 = __shfl_sync(0xffffffffu, o_part, 8 + c);
        const float o2 = __shfl_sync(0xffffffffu, o_part, 16 + c);
        const float o3 = __shfl_sync(0xffffffffu, o_part, 24 + c);
        if (ty == 0) out_col[(size_t)t * out_stride] = o0 + o1 + o2 + o3;
    };

    fetch(0, 0);
    for (int t0 = 0; t0 < rows; t0 += 2 * WIN) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int tw = t0 + half * WIN;
            if (tw >= rows) break;
            // This window's copies were issued a window ago. After the barrier every warp is
            // done with the previous window, whose buffers take the next window's copies.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            fetch(tw + WIN, half ^ 1);
            if (tw + WIN <= rows) {
#pragma unroll
                for (int u = 0; u < WIN; ++u) token(stage[half * WIN + u], tw + u);
            } else {
#pragma unroll
                for (int u = 0; u < WIN; ++u)
                    if (tw + u < rows) token(stage[half * WIN + u], tw + u);
            }
        }
    }
    if (s_out != nullptr) {
#pragma unroll
        for (int j = 0; j < 32; ++j) s_out[s_base + (size_t)(ty * 32 + j) * 128 + v_col] = s_reg[j];
    }
}

// Prefill PLE key/value and GDN a/b projections over 2,560 inputs, bit-identical to
// q4_project_scattered and q4_small_projections: lane L of a warp still sums k = L, L + 32, ...
// in one FMA chain per output, and the 32 chains still meet in the lower-lane-first tree of
// q4_reduce_outputs (the same tree as warp_sum). The old kernels keep one (GDN) or 32 (PLE)
// chains in flight per warp and reload x and the weights for every step. Here a block stages a
// 16-row x 256-input slice of x and of 16 weight rows in shared memory (double buffered), and
// each lane runs 64 chains (8 rows x 8 outputs) from registers. The router (512 outputs) stays
// on q4_project_rows8: at 16 x 16 tiles its x and weight reads from L2 cost as much as the old
// kernel's.
namespace q4proj {
constexpr int CH = 256, BR = 16, BC = 16;
template <class In> struct Smem {
    In x[2][BR][CH];
    half w[2][BC][CH];   // lane-major: w[c][lane * 8 + i] = weight[c][chunk + 32 * i + lane]
};
}  // namespace q4proj

template <int K, class In, bool Packed>
__device__ __forceinline__ void q4_project_exact(const In* __restrict__ x, const half* __restrict__ w0,
        const half* __restrict__ w1, float* __restrict__ y0, float* __restrict__ y1, int rows, int n, int mode) {
    using namespace q4proj;
    __shared__ __align__(16) Smem<In> sm;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row0 = blockIdx.x * BR, col0 = blockIdx.y * BC;
    const bool second = w1 != nullptr && col0 >= n;
    const half* __restrict__ w = second ? w1 : w0;
    float* __restrict__ y = second ? y1 : y0;
    const int c0 = second ? col0 - n : col0;
    constexpr int XV = 16 / sizeof(In);
    auto stage_x = [&](int ch, int buf) {
        for (int i = tid; i < BR * CH / XV; i += 128) {
            const int r = i / (CH / XV), q = i % (CH / XV);
            In* dst = &sm.x[buf][r][q * XV];
            if (row0 + r < rows) q4attn::cp16(dst, x + size_t(row0 + r) * K + ch * CH + q * XV);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    };
    uint4 wr[Packed ? 1 : BC * 32 / 128];
    auto load_w = [&](int ch, int buf) {
        #pragma unroll
        for (int j = 0; j < BC * 32 / 128; ++j) {
            const int c = warp + 4 * j;
            if constexpr (Packed) {
                half* dst = &sm.w[buf][c][lane * 8];
                if (c0 + c < n) q4attn::cp16(dst, w + size_t(c0 + c) * K + ch * CH + lane * 8);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            } else {
                half h[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    h[i] = c0 + c < n ? w[size_t(c0 + c) * K + ch * CH + 32 * i + lane] : __float2half(0.f);
                wr[j] = *reinterpret_cast<const uint4*>(h);
            }
        }
    };
    auto store_w = [&](int buf) {
        if constexpr (!Packed) {
            #pragma unroll
            for (int j = 0; j < BC * 32 / 128; ++j)
                *reinterpret_cast<uint4*>(&sm.w[buf][warp + 4 * j][lane * 8]) = wr[j];
        }
    };
    stage_x(0, 0);
    load_w(0, 0);
    store_w(0);
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
    const int wr0 = (warp & 1) * 8, wc0 = (warp >> 1) * 8;
    float acc[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) acc[j] = 0.f;
    for (int ch = 0; ch < K / CH; ++ch) {
        const int buf = ch & 1;
        if (ch + 1 < K / CH) {
            stage_x(ch + 1, buf ^ 1);
            load_w(ch + 1, buf ^ 1);
        }
        uint4 wv[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) wv[c] = *reinterpret_cast<const uint4*>(&sm.w[buf][wc0 + c][lane * 8]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float xv[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) xv[r] = float(sm.x[buf][wr0 + r][32 * i + lane]);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float wf = __half2float(reinterpret_cast<const half*>(&wv[c])[i]);
                #pragma unroll
                for (int r = 0; r < 8; ++r) acc[r * 8 + c] = fmaf(xv[r], wf, acc[r * 8 + c]);
            }
        }
        if (ch + 1 < K / CH) store_w(buf ^ 1);
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();
    }
    #pragma unroll
    for (int half_ = 0; half_ < 2; ++half_) {
        float s[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) s[j] = acc[half_ * 32 + j];
        q4_reduce_outputs<32>(s, lane);
        const int row = row0 + wr0 + half_ * 4 + lane / 8, col = c0 + wc0 + lane % 8;
        if (row < rows && col < n) y[size_t(row) * n + col] = linear_output(s[0], mode);
    }
}

// PLE key/value: FP16 x, row-major weights, mode 3.
extern "C" __global__ void __launch_bounds__(128) q4_project_exact_f16(
    const half* x, const half* w, float* y, int rows, int n, int mode) {
    q4_project_exact<2560, half, false>(x, w, nullptr, y, nullptr, rows, n, mode);
}
extern "C" __global__ void __launch_bounds__(128) q4_project_exact_f16_k2048(
    const half* x, const half* w, float* y, int rows, int n, int mode) {
    q4_project_exact<2048, half, false>(x, w, nullptr, y, nullptr, rows, n, mode);
}
// GDN a/b: FP32 x, packed weights, raw sums.
extern "C" __global__ void __launch_bounds__(128) q4_project_exact_packed(
    const float* x, const half* w0, const half* w1, float* y0, float* y1, int rows, int n) {
    q4_project_exact<2560, float, true>(x, w0, w1, y0, y1, rows, n, 0);
}
extern "C" __global__ void __launch_bounds__(128) q4_project_exact_packed_k2048(
    const float* x, const half* w0, const half* w1, float* y0, float* y1, int rows, int n) {
    q4_project_exact<2048, float, true>(x, w0, w1, y0, y1, rows, n, 0);
}

namespace {
__device__ __forceinline__ void hc_put(float* p, float v) { *p = v; }
__device__ __forceinline__ void hc_put(half* p, float v) { *p = __float2half_rn(v); }

template <typename Y, int D>
__device__ __forceinline__ void hc_norm_inject_row(
    float* __restrict__ x, const float* __restrict__ pending_post, const float* __restrict__ pending_sub,
    const float* __restrict__ w, Y* __restrict__ y, const half* __restrict__ inject, float* __restrict__ post) {
    constexpr int per = D / 256;
    constexpr int HD = 4 * D;
    __shared__ __align__(16) float row_nf[HD];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int h = 0; h < 4; ++h) {
        float* xs = x + ((size_t)row * 4 + h) * D;
        float v[per];
        #pragma unroll
        for (int j = 0; j < per; ++j) v[j] = xs[tid + 256 * j];
        if (pending_post) {
            const float p = pending_post[row * 4 + h];
            const float* sub = pending_sub + (size_t)row * D;
            #pragma unroll
            for (int j = 0; j < per; ++j) {
                v[j] += p * sub[tid + 256 * j];
                xs[tid + 256 * j] = v[j];
            }
        }
        float sq = 0;
        #pragma unroll
        for (int j = 0; j < per; ++j) sq += v[j] * v[j];
        const float inv = rsqrtf(block_sum(sq) / D + 1e-6f);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < per; ++j) {
            const int d = tid + 256 * j;
            const float o = v[j] * inv * (1.f + w[h * D + d]);
            hc_put(&y[((size_t)row * 4 + h) * D + d], o);
            row_nf[h * D + d] = o;
        }
    }
    if (inject == nullptr) return;
    __syncthreads();
    const int warp = tid / 32, lane = tid % 32;
    if (warp >= 4) return;
    const half* weights = inject + warp * HD;
    float sum = 0;
    for (int start = 0; start < HD; start += 256) {
        uint4 packed = *reinterpret_cast<const uint4*>(weights + start + lane * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            sum = fmaf(row_nf[start + i * 32 + lane], __half2float(reinterpret_cast<const half*>(&packed)[i]), sum);
    }
    sum = warp_sum(sum);
    if (!lane) post[4 * row + warp] = linear_output(sum, 2);
}
} // namespace

extern "C" __global__ void __launch_bounds__(256) q4_hc_norm_inject(
    float* __restrict__ x, const float* __restrict__ pending_post, const float* __restrict__ pending_sub,
    const float* __restrict__ w, float* __restrict__ y, const half* __restrict__ inject, float* __restrict__ post) {
    hc_norm_inject_row<float, 2560>(x, pending_post, pending_sub, w, y, inject, post);
}
extern "C" __global__ void __launch_bounds__(256) q4_hc_norm_inject_d2048(
    float* __restrict__ x, const float* __restrict__ pending_post, const float* __restrict__ pending_sub,
    const float* __restrict__ w, float* __restrict__ y, const half* __restrict__ inject, float* __restrict__ post) {
    hc_norm_inject_row<float, 2048>(x, pending_post, pending_sub, w, y, inject, post);
}

extern "C" __global__ void __launch_bounds__(256) q4_hc_norm_inject_h(
    float* __restrict__ x, const float* __restrict__ pending_post, const float* __restrict__ pending_sub,
    const float* __restrict__ w, half* __restrict__ y, const half* __restrict__ inject, float* __restrict__ post) {
    hc_norm_inject_row<half, 2560>(x, pending_post, pending_sub, w, y, inject, post);
}
extern "C" __global__ void __launch_bounds__(256) q4_hc_norm_inject_h_d2048(
    float* __restrict__ x, const float* __restrict__ pending_post, const float* __restrict__ pending_sub,
    const float* __restrict__ w, half* __restrict__ y, const half* __restrict__ inject, float* __restrict__ post) {
    hc_norm_inject_row<half, 2048>(x, pending_post, pending_sub, w, y, inject, post);
}

namespace q4router {
constexpr int BM = 32, BN = 64, KC = 64, LD = KC + 8;
struct Smem {
    half hi[2][BM][LD], lo[2][BM][LD], w[2][BN][LD];
};
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const half* p) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
}  // namespace q4router

template<int K, int N>
__device__ __forceinline__ void q4_router_tc_impl(
    const float* __restrict__ x, const half* __restrict__ w, float* __restrict__ y, int rows) {
    using namespace q4router;
    __shared__ __align__(16) Smem sm;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const int n0 = blockIdx.x * BN, r0 = blockIdx.y * BM;
    const int wm = (warp & 1) * 16, wn = (warp >> 1) * 32;
    float4 xr[4];
    auto load_x = [&](int chunk) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + j * 128, r = i / 16, c = (i % 16) * 4;
            xr[j] = r0 + r < rows ? *reinterpret_cast<const float4*>(x + size_t(r0 + r) * K + chunk * KC + c)
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store_x = [&](int buf) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + j * 128, r = i / 16, c = (i % 16) * 4;
            const float v[4] = {xr[j].x, xr[j].y, xr[j].z, xr[j].w};
            half h[4], l[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                h[e] = __float2half_rn(v[e]);
                l[e] = __float2half_rn(v[e] - __half2float(h[e]));
            }
            *reinterpret_cast<uint2*>(&sm.hi[buf][r][c]) = *reinterpret_cast<const uint2*>(h);
            *reinterpret_cast<uint2*>(&sm.lo[buf][r][c]) = *reinterpret_cast<const uint2*>(l);
        }
    };
    auto load_w = [&](int chunk, int buf) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + j * 128, n = i / 8, c = (i % 8) * 8;
            q4attn::cp16(&sm.w[buf][n][c], w + size_t(n0 + n) * K + chunk * KC + c);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[4][4] = {};
    load_w(0, 0);
    load_x(0);
    store_x(0);
    constexpr int CHUNKS = K / KC;
    for (int chunk = 0; chunk < CHUNKS; ++chunk) {
        const int cur = chunk & 1;
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();
        if (chunk + 1 < CHUNKS) {
            load_w(chunk + 1, cur ^ 1);
            load_x(chunk + 1);
        }
        #pragma unroll
        for (int ks = 0; ks < KC / 16; ++ks) {
            uint32_t ah[4], al[4];
            ldsm_x4(ah, &sm.hi[cur][wm + lane % 16][ks * 16 + (lane / 16) * 8]);
            ldsm_x4(al, &sm.lo[cur][wm + lane % 16][ks * 16 + (lane / 16) * 8]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const half* b = &sm.w[cur][wn + nt * 8 + g][ks * 16 + 2 * t];
                const uint32_t b0 = q4attn::u32(b), b1 = q4attn::u32(b + 8);
                float part[4] = {};
                q4attn::mma(part, al, b0, b1);
                q4attn::mma(part, ah, b0, b1);
                #pragma unroll
                for (int e = 0; e < 4; ++e) acc[nt][e] += part[e];
            }
        }
        if (chunk + 1 < CHUNKS) store_x(cur ^ 1);
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = n0 + wn + nt * 8 + 2 * t, row = r0 + wm + g;
        if (row < rows) *reinterpret_cast<float2*>(y + size_t(row) * N + col) = make_float2(acc[nt][0], acc[nt][1]);
        if (row + 8 < rows) *reinterpret_cast<float2*>(y + size_t(row + 8) * N + col) = make_float2(acc[nt][2], acc[nt][3]);
    }
}

extern "C" __global__ void __launch_bounds__(128) q4_router_tc(
    const float* __restrict__ x, const half* __restrict__ w, float* __restrict__ y, int rows) {
    q4_router_tc_impl<2560, 512>(x, w, y, rows);
}
extern "C" __global__ void __launch_bounds__(128) q4_router_tc_k2048_n256(
    const float* __restrict__ x, const half* __restrict__ w, float* __restrict__ y, int rows) {
    q4_router_tc_impl<2048, 256>(x, w, y, rows);
}

// Extract one DFlash2 target hidden-state tap slot (`[rows, d]` BF16) into the concatenated
// tap tensor `dst[row * n_taps * d + slot * d + col]`.
// `mode`:
//   0 = direct copy from single-stream `[rows, d]` f32
//   1 = mean of 4 HC streams `[rows, 4, d]` f32 (`0.25 * sum`)
//   2 = stream 0 of `[rows, 4, d]` f32
//   3 = sum of 4 HC streams `[rows, 4, d]` f32
extern "C" __global__ void q4_tap_copy_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int rows,
    int d,
    int n_taps,
    int slot,
    int mode) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * d;
    if (idx >= total) return;
    const size_t r = idx / d;
    const size_t c = idx - r * d;
    float v;
    if (mode == 0) {
        v = src[idx];
    } else {
        const size_t base = r * 4 * (size_t)d + c;
        if (mode == 2) {
            v = src[base];
        } else {
            const float s = src[base] + src[base + d] + src[base + 2 * (size_t)d] + src[base + 3 * (size_t)d];
            v = (mode == 1) ? (0.25f * s) : s;
        }
    }
    dst[(r * (size_t)n_taps + (size_t)slot) * (size_t)d + c] = __float2bfloat16_rn(v);
}
