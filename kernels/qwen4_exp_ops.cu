#include <cuda_fp16.h>
#include <math.h>
#include "qwen4_rotary.cuh"
#include <cub/block/block_radix_sort.cuh>

namespace {
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ float warp_sum(float x) {
    for (int s = 16; s; s >>= 1)
        x += __shfl_down_sync(0xffffffff, x, s);
    return x;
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

__global__ void q4_linear_tile2(const float* x, const half* w, float* y, int k, int n, int mode) {
    q4_linear_tile<2>(x, w, y, k, n, mode);
}
__global__ void q4_linear_tile8(const float* x, const half* w, float* y, int k, int n, int mode) {
    q4_linear_tile<8>(x, w, y, k, n, mode);
}
__global__ void q4_linear_tile8_half(const half* x, const half* w, float* y, int k, int n, int mode) {
    q4_linear_tile<8>(x, w, y, k, n, mode);
}


// Two projections of the same row, with independent output rows and epilogues.
__global__ void q4_pair(const float* x, const half* w, const half* extra,
                        float* y, float* side, int inputs, int outputs,
                        int extra_outputs, int mode, int extra_mode) {
    int o = blockIdx.x * 8 + threadIdx.x / 32;
    if (o >= outputs + extra_outputs) return;
    bool second = o >= outputs;
    if (second) o -= outputs;
    const half* matrix = second ? extra : w;
    float sum = 0.f;
    for (int k = threadIdx.x % 32; k < inputs; k += 32)
        sum = fmaf(x[k], __half2float(matrix[o * inputs + k]), sum);
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0)
        (second ? side : y)[o] = linear_output(sum, second ? extra_mode : mode);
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
                                            half* raw, int pos) {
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
                                          int first_block) {
    const int block = first_block + blockIdx.x;
    float x[4] = {};
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i)
            x[i] += float(raw[(block * 4 + j) * 128 + 4 * threadIdx.x + i]);
    for (int i = 0; i < 4; ++i) x[i] = float(__float2half_rn(x[i] * .25f));
    index_norm_rope(x, weight, pooled + block * 128, block * 4);
}

extern "C" __global__ void q4_index_scores(const half* q, const half* pooled, float* scores,
                                            int pos, int stride) {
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

extern "C" __global__ void q4_index_select(const float* scores, int* ids, int pos, int stride) {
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
