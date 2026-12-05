#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include "qwen4_rotary.cuh"
#include "qwen4_routes.cuh"
#include <cub/block/block_radix_sort.cuh>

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

// Singleton 2,560-wide q4_linear (router): four warps per block, each lane issues all 80 of its
// strided weight loads before the same fmaf chain and warp_sum, so outputs are bit-identical.
__global__ void __launch_bounds__(128) q4_linear_k2560(const void* x, const half* w, float* y, int inputs,
                                                       int outputs, int mode) {
    constexpr int K = 2560;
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
extern "C" __global__ void q4_small_projections(
    const float* inputs, const half* first, const half* second,
    float* out_first, float* out_second, int channels) {
    const int lane = threadIdx.x % 32;
    const int output = blockIdx.x * 4 + threadIdx.x / 32;
    if (output >= channels * (second ? 2 : 1)) return;
    const int row = blockIdx.y;
    const bool other = output >= channels;
    const int col = other ? output - channels : output;
    const half* weights = (other ? second : first) + col * 2560;
    const float* x = inputs + row * 2560;
    float sum = 0;
    for (int start = 0; start < 2560; start += 256) {
        uint4 packed = *reinterpret_cast<const uint4*>(weights + start + lane * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum = fmaf(x[start + i * 32 + lane], __half2float(reinterpret_cast<const half*>(&packed)[i]), sum);
        }
    }
    sum = warp_sum(sum);
    if (!lane) (other ? out_second : out_first)[row * channels + col] = sum;
}

__device__ __forceinline__ float hc_dot(const float* x, const half* weights) {
    int lane = threadIdx.x % 32;
    float sum = 0;
    for (int start = 0; start < 10240; start += 256) {
        uint4 packed = *reinterpret_cast<const uint4*>(weights + start + lane * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum = fmaf(x[start + i * 32 + lane], __half2float(reinterpret_cast<const half*>(&packed)[i]), sum);
        }
    }
    return warp_sum(sum);
}

__global__ void q4_hc_vec(const float* x, const half* down, const half* inject,
                          float* low, float* post, int rows) {
    int output = blockIdx.x * 8 + threadIdx.x / 32;
    bool side = output >= 320;
    if (side && (!inject || output >= 324)) return;
    int col = side ? output - 320 : output;
    int row = blockIdx.y;
    float sum = hc_dot(x + row * 10240, (side ? inject : down) + col * 10240);
    if (threadIdx.x % 32 == 0) {
        (side ? post : low)[row * (side ? 4 : 320) + col] = linear_output(sum, side ? 2 : 1);
    }
}

// Four warps cover eight prompt rows and sixteen output channels. A warp owns
// four rows by eight channels. Only the short final row tile needs padding.
__global__ void q4_hc_tile(const float* __restrict__ x, const half* __restrict__ down,
                           const half* inject, float* low, float* post, int rows) {
    constexpr int width = 10240;
    __shared__ __align__(16) float inputs[2][8][256];
    __shared__ __align__(16) half weights[2][16][256];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    // Neighboring CTAs reuse one output-weight tile across up to eight row tiles.
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int band = linear / (gridDim.x * 8);
    const int height = min(8, int(gridDim.y) - band * 8);
    const int index = linear - band * gridDim.x * 8;
    const int row = (band * 8 + index % height) * 8;
    const int col = index / height * 16;
    int first_row = 4 * (warp / 2), first_col = 8 * (warp % 2);
    if (col >= 320) {
        int side_row = row + col / 16 - 20;
        if (side_row < rows) {
            float sum = hc_dot(x + side_row * width, inject + warp * width);
            if (!lane) post[4 * side_row + warp] = linear_output(sum, 2);
        }
        return;
    }
    // Queue the following 256-feature slice while the current slice feeds FMAs.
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
        low[output_row * 320 + col + first_col + lane % 8] = linear_output(sums[0], 1);
}

__global__ void q4_up_mix(const float* low, const half* up, const float* norm, float* mixed, int dim) {
    const int warp = threadIdx.x / 32;
    const int d = blockIdx.x * 2 + warp / 4;
    const int head = warp % 4;
    __shared__ float gates[2][4];
    float sum = 0.f;
    if (d < dim) {
        const half* row = up + (head * dim + d) * 320;
        for (int i = threadIdx.x % 32; i < 320; i += 32)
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
__global__ void q4_ngram(const unsigned short* packed, const half* bias, half* emb) {
    int d = threadIdx.x;
    if (d >= 160)
        return;
    int row = blockIdx.x;
    const unsigned short* words = packed + row * 81;
    const unsigned char* symbols = reinterpret_cast<const unsigned char*>(words + 1);
    unsigned int state = symbols[d] | (unsigned(symbols[(d + 159) % 160]) << 8);
    unsigned int p = state * 0x83dcd12du;
    int bsum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
    float code = __half2float(__float2half_rn((1024 + bsum) * __half2float(__ushort_as_half(0x1eee)) +
                                              __half2float(__ushort_as_half(0xc931))));
    float v = code * __half2float(__ushort_as_half(words[0])) + __half2float(bias[(row % 16) * 160 + d]);
    emb[row * 160 + d] = __float2half_rn(v);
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
            raw[(pos + row) * 128 + d + i] = source[i];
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
            x[i] += float(raw[(block * 4 + j) * 128 + 4 * threadIdx.x + i]);
    for (int i = 0; i < 4; ++i) x[i] = float(__float2half_rn(x[i] * .25f));
    index_norm_rope(x, weight, pooled + block * 128, block * 4);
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
            raw[(pos + row) * 128 + d + i] = source[i];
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
            x[i] += float(raw[(block * 4 + j) * 128 + 4 * threadIdx.x + i]);
    for (int i = 0; i < 4; ++i) x[i] = float(__float2half_rn(x[i] * .25f));
    index_norm_rope_tab(x, weight, pooled + block * 128, block * 4, freq);
}

extern "C" __global__ void q4_index_scores(const half* q, const half* pooled, float* scores,
                                            int pos, int stride, const int* position) {
    if (position) pos = *position;
    const int row = blockIdx.y, block = blockIdx.x * 8 + threadIdx.y;
    if (block >= (pos + row + 1) / 4) return;
    float score = 0.f;
    for (int h = 0; h < 4; ++h) {
        float dot = 0.f;
        for (int d = threadIdx.x; d < 128; d += 32)
            dot = fmaf(float(q[(row * 4 + h) * 128 + d]), float(pooled[block * 128 + d]), dot);
        score += fmaxf(warp_sum(dot), 0.f);
    }
    if (!threadIdx.x) scores[row * stride + block] = score * rsqrtf(128.f);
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
                keys[i] = id < visible ? (Key(__float_as_uint(scores[row * stride + id])) << 32)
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

extern "C" __global__ void q4_compact_counts(
    const int* picks, const int* map, int* mapped, int* offsets, int* tile_count, int pairs) {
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
        for (int e = 0; e < 512; ++e) {
            offsets[e] = tiles;
            tiles += (counts[e] + 15) / 16;
        }
        offsets[512] = tiles;
        *tile_count = tiles;
    }
}

// A block enumerates one expert's members in the original row and top-k order.
extern "C" __global__ void q4_compact_members(
    const int* picks, const int* map, const int* offsets, int* uids, int* members, int pairs) {
    int expert = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
    int begin = offsets[expert], end = offsets[expert + 1];
    if (begin == end) return;
    for (int tile = begin + t; tile < end; tile += 256) uids[tile] = map[expert];
    if (t < 16) members[(end - 1) * 16 + t] = -1;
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
            members[begin * 16 + offset] = (i / 10) * 32 + i % 10;
        }
        consumed += total;
        __syncthreads();
    }
}

// Each warp owns one hyper-connection head. The four heads of each feature
// share a block so prefill can mix their outputs without writing full logits.
extern "C" __global__ void q4_hc_up_rows(const float* low, const half* up, const float* norm, float* mixed, int dim) {
    constexpr int Rows = 8, Outputs = 4;
    int id = blockIdx.y * gridDim.x + blockIdx.x;
    int row = (id % gridDim.y) * Rows;
    int col = (id / gridDim.y) * Outputs;
    int head = threadIdx.x / 32, lane = threadIdx.x % 32;
    float sums[Rows * Outputs] = {};
    #pragma unroll 2
    for (int i = lane; i < 320; i += 32) {
        float weights[Outputs];
        #pragma unroll
        for (int j = 0; j < Outputs; ++j)
            weights[j] = __half2float(up[((head * dim + col + j) * 320) + i]);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float value = low[(row + r) * 320 + i];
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


// The mapped row is cache-line aligned and private to this layer for one replay.
// Host and device use aligned system-scope release/acquire stores and loads.
extern "C" __global__ void q4_publish_routes(const int* picks, const int* map, unsigned* row,
                                             unsigned* missing, int* mapped, int* uids,
                                             int* count, int* members) {
    const unsigned lane = threadIdx.x;
    const unsigned expert = lane < 10 ? unsigned(picks[lane]) : 0;
    const int slot = lane < 10 && expert < 512 ? map[expert] : -1;
    const unsigned misses = __ballot_sync(0xffffffffu, lane < 10 && slot < 0);
    if (mapped) q4_record_singleton_groups(lane, slot, slot >= 0, mapped, uids, count, members);
    if (!lane) {
        if (missing) *missing = misses;
        q4_release_routes(row, reinterpret_cast<const uint4*>(picks)[0], reinterpret_cast<const uint4*>(picks)[1],
                          reinterpret_cast<const uint2*>(picks)[4], misses);
    }
}

// The wait is bounded because this GPU may also drive the display. On timeout, lane 0
// sets the mapped fault word and continues with the slots the map holds. Later waits in
// the same replay see the fault and return at once. The host reads the fault word after
// the replay and rejects the step.
extern "C" __global__ void q4_wait_routes(const unsigned* row, const unsigned* missing,
        const int* picks, const int* map, int slots, int* mapped, int* uids, int* count, int* members, int miss_only,
        unsigned* fault, unsigned long long timeout_ns) {
    const unsigned lane = threadIdx.x;
    if (!lane && *missing) {
        unsigned value;
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(fault) : "memory");
        unsigned long long start, now;
        asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(start));
        while (!value) {
            asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(row + 11) : "memory");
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
    const unsigned expert = lane < 10 ? unsigned(picks[lane]) : 512;
    const int slot = expert < 512 ? map[expert] : -1;
    const bool valid = slot >= 0 && slot < slots;
    q4_record_singleton_groups(lane, slot, valid && (!miss_only || (*missing & (1u << lane))),
                               mapped, uids, count, members);
}

// Reuse a 2,560-wide projection across a small row/output tile. Scheduling
// consecutive row tiles from the same columns keeps the FP16 weights in cache.
template<int Rows, int Outputs, class Input>
__device__ __forceinline__ void q4_project_scattered(const Input* x, const half* weights,
        float* y, int features, int mode) {
    static_assert(Rows * Outputs == 32);
    constexpr int width = 2560;
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int row = linear % gridDim.y * Rows;
    const int col = (linear / gridDim.y * 4 + threadIdx.x / 32) * Outputs;
    const unsigned lane = threadIdx.x % 32;
    float sums[32] = {};
    #pragma unroll 2
    for (int i = lane; i < width; i += 32) {
        float w[Outputs];
        #pragma unroll
        for (int c = 0; c < Outputs; ++c)
            w[c] = __half2float(weights[(col + c) * width + i]);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float value = float(x[(row + r) * width + i]);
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
    if (mode == 3) q4_project_scattered<8, 4>(static_cast<const half*>(x), weights, y, outputs, mode);
    else q4_project_scattered<8, 4>(static_cast<const float*>(x), weights, y, outputs, mode);
}

extern "C" __global__ void q4_project_ple_rows4(const half* x, const half* weights, float* y,
                                                 int inputs, int outputs, int mode) {
    q4_project_scattered<4, 8>(x, weights, y, outputs, mode);
}

// ---- INT8 hyper-connection weights: symmetric, one FP16 scale per 64 inputs ----
// Down [320, 10240] and inject stay row-major. Up [4 x 2560, 320] is tiled so a
// lane owns one feature: [tile 80][head 4][16-input chunk 20][lane 32][16 bytes],
// scales [tile][head][group 5][lane]. Feature d of head h is up row h * 2560 + d.
namespace {
__device__ __forceinline__ size_t hc8_up_index(int row, int e) {
    const int h = row / 2560, d = row % 2560;
    return ((size_t((d / 32) * 4 + h) * 20 + e / 16) * 32 + d % 32) * 16 + e % 16;
}
__device__ __forceinline__ int hc8_up_scale(int row, int g) {
    const int h = row / 2560, d = row % 2560;
    return (((d / 32) * 4 + h) * 5 + g) * 32 + d % 32;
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
        q[hc8_up_index(row, g * 64 + lane)] = qa;
        q[hc8_up_index(row, g * 64 + lane + 32)] = qb;
        if (!lane) scales[hc8_up_scale(row, g)] = scale;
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
    const float value = layout == 1 ? float(q[hc8_up_index(row, e)]) * __half2float(scales[hc8_up_scale(row, e / 64)])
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
template<int Apply>
__device__ __forceinline__ void hc8_norm_down(
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q,
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out,
    const float* __restrict__ pre_post, const float* __restrict__ pre_sub,
    const float* __restrict__ pre_shared = nullptr, const float* __restrict__ pre_gate = nullptr) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // Normalized stream h. Lane l of step it reads 16-float chunk c = 32 it + l as four
    // float4 slots, swizzled by (c >> 1) & 3 so each 8-lane phase hits distinct banks.
    __shared__ float4 nfs[640];
    const int group = blockIdx.x / 4, h = blockIdx.x % 4;
    const int base = h * 2560;
    float xv[10], gv[10], sv[10], pp = 0.f;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        xv[i] = x[base + threadIdx.x + i * 256];
        gv[i] = nw[base + threadIdx.x + i * 256];
    }
    if (Apply) {
        pp = pre_post[h];
        if (Apply == 2) {
            const float g = sigmoid(pre_gate[0]);
            #pragma unroll
            for (int i = 0; i < 10; ++i)
                sv[i] = fmaf(g, pre_shared[threadIdx.x + i * 256], pre_sub[threadIdx.x + i * 256]);
        } else {
            #pragma unroll
            for (int i = 0; i < 10; ++i) sv[i] = pre_sub[threadIdx.x + i * 256];
        }
    }
    int4 w[2][5];
    half sc[2][5];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = group * 16 + warp * 2 + r;
        #pragma unroll
        for (int it = 0; it < 5; ++it)
            w[r][it] = __ldg(reinterpret_cast<const int4*>(q + size_t(row) * 10240 + base + it * 512 + lane * 16));
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = group * 16 + warp * 2 + r;
        #pragma unroll
        for (int it = 0; it < 5; ++it) sc[r][it] = scales[row * 160 + (base + it * 512 + lane * 16) / 64];
    }
    const bool chain = inject && group < 8 && warp == 7;
    const int out = group / 2, c = 2 * h + group % 2;
    uint4 ipk[5];
    if (chain) {
        #pragma unroll
        for (int seg = 0; seg < 5; ++seg)
            ipk[seg] = *reinterpret_cast<const uint4*>(inject + out * 10240 + (c * 5 + seg) * 256 + lane * 8);
    }
    if (Apply) {
        #pragma unroll
        for (int i = 0; i < 10; ++i) xv[i] = fmaf(pp, sv[i], xv[i]);
    }
    float sq = 0;
    #pragma unroll
    for (int i = 0; i < 10; ++i) sq += xv[i] * xv[i];
    const float inv = rsqrtf(block_sum(sq) / 2560 + 1e-6f);
    if (blockIdx.x < 4 && !threadIdx.x) inv_out[h] = inv;
    float* nfl = reinterpret_cast<float*>(nfs);
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int d = threadIdx.x + i * 256, k = d / 16, j = (d / 4) % 4;
        nfl[(k * 4 + (j ^ ((k >> 1) & 3))) * 4 + d % 4] = xv[i] * inv * (1.f + gv[i]);
    }
    __syncthreads();
    float acc[2] = {0.f, 0.f};
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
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
        if (!lane) partial[h * 320 + group * 16 + warp * 2 + r] = a;
    }
    if (chain) {
        float sum = 0.f;
        #pragma unroll
        for (int seg = 0; seg < 5; ++seg) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = (c * 5 + seg) * 256 + i * 32 + lane - base, k = d / 16, j = (d / 4) % 4;
                sum = fmaf(nfl[(k * 4 + (j ^ ((k >> 1) & 3))) * 4 + d % 4],
                           __half2float(reinterpret_cast<const half*>(&ipk[seg])[i]), sum);
            }
        }
        sum = warp_sum(sum);
        if (!lane) isum[out * 8 + c] = sum;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_hc8_norm_down(
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q,
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out) {
    hc8_norm_down<0>(x, nw, q, scales, inject, partial, isum, inv_out, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_hc8_norm_down_apply(
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q,
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out,
    const float* __restrict__ pre_post, const float* __restrict__ pre_sub) {
    hc8_norm_down<1>(x, nw, q, scales, inject, partial, isum, inv_out, pre_post, pre_sub);
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_hc8_norm_down_apply_sr(
    const float* __restrict__ x, const float* __restrict__ nw, const signed char* __restrict__ q,
    const half* __restrict__ scales, const half* __restrict__ inject, float* partial, float* isum, float* inv_out,
    const float* __restrict__ pre_post, const float* __restrict__ pre_sub,
    const float* __restrict__ pre_shared, const float* __restrict__ pre_gate) {
    hc8_norm_down<2>(x, nw, q, scales, inject, partial, isum, inv_out, pre_post, pre_sub, pre_shared, pre_gate);
}

// Singleton INT8 up projection and four-stream mix. A block owns 32 features; warp h
// computes head h for the lane's feature, then one warp mixes the four heads, rebuilding
// the normalized streams from x, the norm weight and the inverse RMS. The partial sums,
// scales and mix inputs load before the weights. With isum, block 0 also writes the inject
// gates post[o] = 2 sigmoid(v / 4), v the eight chains of q4_hc8_norm_down added in order.
// Apply (see q4_hc8_norm_down) rebuilds the block's own 4 x 32 updated stream values and
// stores them; no other block reads them.
template<int Apply>
__device__ __forceinline__ void hc8_norm_up_mix(const float* __restrict__ partial, const signed char* __restrict__ q,
                                                const half* __restrict__ scales, float* x,
                                                const float* __restrict__ nw, const float* __restrict__ inv,
                                                float* mixed, const float* __restrict__ isum, float* post,
                                                const float* __restrict__ pre_post, const float* __restrict__ pre_sub,
                                                const float* __restrict__ pre_shared = nullptr,
                                                const float* __restrict__ pre_gate = nullptr) {
    __shared__ float low[320];
    __shared__ float gates[4][32];
    const int head = threadIdx.x / 32, lane = threadIdx.x % 32, tile = blockIdx.x;
    float p[3][4];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 128;
        #pragma unroll
        for (int h = 0; h < 4; ++h) p[j][h] = i < 320 ? partial[h * 320 + i] : 0.f;
    }
    float xm[4], gm[4], im[4], pm[4], sv = 0.f;
    if (threadIdx.x < 32) {
        const int d = tile * 32 + lane;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            xm[h] = x[h * 2560 + d];
            gm[h] = nw[h * 2560 + d];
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
    const half* ws = scales + (tile * 4 + head) * 5 * 32 + lane;
    half sc[5];
    #pragma unroll
    for (int g = 0; g < 5; ++g) sc[g] = ws[g * 32];
    const int4* wq = reinterpret_cast<const int4*>(q) + size_t(tile * 4 + head) * 20 * 32 + lane;
    int4 w[20];
    #pragma unroll
    for (int c = 0; c < 20; ++c) w[c] = __ldg(wq + c * 32);
    if (gate) {
        float v = 0.f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) v += chains[c];
        post[threadIdx.x] = linear_output(v, 2);
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 128;
        if (i < 320) low[i] = linear_output(p[j][0] + p[j][1] + p[j][2] + p[j][3], 1);
    }
    __syncthreads();
    float acc = 0.f;
    #pragma unroll
    for (int g = 0; g < 5; ++g) {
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
            for (int h = 0; h < 4; ++h) x[h * 2560 + tile * 32 + lane] = xm[h];
        }
    }
}

extern "C" __global__ void q4_hc8_norm_up_mix(const float* __restrict__ partial, const signed char* __restrict__ q,
                                              const half* __restrict__ scales, float* x,
                                              const float* __restrict__ nw, const float* __restrict__ inv,
                                              float* mixed, const float* __restrict__ isum, float* post) {
    hc8_norm_up_mix<0>(partial, q, scales, x, nw, inv, mixed, isum, post, nullptr, nullptr);
}

extern "C" __global__ void q4_hc8_norm_up_mix_apply(const float* __restrict__ partial, const signed char* __restrict__ q,
                                                    const half* __restrict__ scales, float* x,
                                                    const float* __restrict__ nw, const float* __restrict__ inv,
                                                    float* mixed, const float* __restrict__ isum, float* post,
                                                    const float* __restrict__ pre_post, const float* __restrict__ pre_sub) {
    hc8_norm_up_mix<1>(partial, q, scales, x, nw, inv, mixed, isum, post, pre_post, pre_sub);
}

extern "C" __global__ void q4_hc8_norm_up_mix_apply_sr(const float* __restrict__ partial, const signed char* __restrict__ q,
                                                       const half* __restrict__ scales, float* x,
                                                       const float* __restrict__ nw, const float* __restrict__ inv,
                                                       float* mixed, const float* __restrict__ isum, float* post,
                                                       const float* __restrict__ pre_post, const float* __restrict__ pre_sub,
                                                       const float* __restrict__ pre_shared, const float* __restrict__ pre_gate) {
    hc8_norm_up_mix<2>(partial, q, scales, x, nw, inv, mixed, isum, post, pre_post, pre_sub, pre_shared, pre_gate);
}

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

extern "C" __global__ void __launch_bounds__(128) q4_gdn_conv_step(
    const __nv_bfloat16* __restrict__ raw, const __nv_bfloat16* __restrict__ cw, __nv_bfloat16* conv_state,
    const float* __restrict__ a_f32, const float* __restrict__ b_f32, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* s, float* __restrict__ out_f32, unsigned* done) {
    constexpr int nh_v = 48, groups = 3, key_dim = 16 * 128, C = 2 * key_dim + nh_v * 128;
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
