#include <cuda_fp16.h>
#include <math.h>

namespace {
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ float warp_sum(float x) {
    for (int s = 16; s; s >>= 1)
        x += __shfl_down_sync(0xffffffff, x, s);
    return x;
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
    if ((threadIdx.x % 32) == 0) {
        if (mode == 1) {
            v *= .25f;
            v *= sigmoid(v);
        }
        if (mode == 2)
            v = 2.f * sigmoid(.25f * v);
        y[row * outputs + o] = mode == 3 ? __half2float(__float2half_rn(v)) : v;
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
