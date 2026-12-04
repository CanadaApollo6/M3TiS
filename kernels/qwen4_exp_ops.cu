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

__device__ __forceinline__ void q4_record_singleton_groups(unsigned lane, int slot, bool valid,
        int* mapped, int* uids, int* count, int* members) {
    const unsigned mask = __ballot_sync(0xffffffffu, valid);
    if (lane < 10) mapped[lane] = valid ? slot : -1;
    if (valid) {
        // One row selects ten distinct experts. Each resident expert has one
        // member and its combine weight retains its original router position.
        const unsigned index = __popc(mask & ((1u << lane) - 1u));
        uids[index] = slot;
        members[index] = lane;
    }
    if (!lane) *count = __popc(mask);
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
        // A single producer writes the three aligned payloads and releases
        // the flag. The host's acquire orders all ten mapped IDs.
        reinterpret_cast<uint4*>(row)[0] = reinterpret_cast<const uint4*>(picks)[0];
        reinterpret_cast<uint4*>(row)[1] = reinterpret_cast<const uint4*>(picks)[1];
        reinterpret_cast<uint2*>(row)[4] = reinterpret_cast<const uint2*>(picks)[4];
        *missing = misses;
        const unsigned status = misses ? 2 : 1;
        asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(row + 10), "r"(status) : "memory");
    }
}

extern "C" __global__ void q4_wait_routes(const unsigned* row, const unsigned* missing,
        const int* picks, const int* map, int slots, int* mapped, int* uids, int* count, int* members, int miss_only) {
    const unsigned lane = threadIdx.x;
    if (!lane && *missing) {
        unsigned ready;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(ready) : "l"(row + 11) : "memory");
            if (!ready) __nanosleep(128);
        } while (!ready);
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
