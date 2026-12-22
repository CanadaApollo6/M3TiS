// Clean-room Nemotron-H Cascade 3 kernels for sm_86. All recurrent math is FP32.
#include <cuda_bf16.h>
#include <math_constants.h>

namespace {
using bf16 = __nv_bfloat16;
constexpr int H = 64, P = 64, N = 128, G = 8;
constexpr int X = H * P, XBC = X + 2 * G * N;
constexpr int QH = 32, KVH = 2, DIM = 128;
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ float silu(float x) {
    return x / (1.f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(FULL, x, i);
    return x;
}

// Each thread owns a channel, including its entire three-sample history.
// Keep the raw inputs, never the convolution or activation, across launches.
__device__ __forceinline__ void conv(const float* proj, const float* weight,
        const float* bias, float* state, float* out, int rows, int stride) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    float a = state[c], b = state[XBC+c], d = state[2*XBC+c];
    const float4 w = reinterpret_cast<const float4*>(weight)[c];
    const float base = bias[c];
#pragma unroll 4
    for (int t = 0; t < rows; ++t) {
        float x = proj[(size_t)t * stride + X + c];
        float y = fmaf(a, w.x, base);
        y = fmaf(b, w.y, y);
        y = fmaf(d, w.z, y);
        out[(size_t)t * XBC + c] = silu(fmaf(x, w.w, y));
        a = b; b = d; d = x;
    }
    state[c] = a;
    state[XBC+c] = b;
    state[2*XBC+c] = d;
}

// One warp per (head, channel), four consecutive state values per lane.
// The 4096 independent recurrences keep state in registers for the full scan.
__device__ __forceinline__ void ssd(const float* proj, const float* xbc,
        const float* a_log, const float* d, const float* dt_bias,
        float* state, float* out, int rows, int stride, float dt_min, float dt_max) {
    const int lane = threadIdx.x & 31;
    const int hp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int h = hp / P, group = h / (H / G);
    const float a = -expf(a_log[h]), skip = d[h], bias = dt_bias[h];
    float4* cell = reinterpret_cast<float4*>(state + hp * N) + lane;
    float4 s = *cell;
#pragma unroll 4
    for (int t = 0; t < rows; ++t) {
        const float* row = xbc + (size_t)t * XBC;
        const float x = row[hp];
        const float* bc = row + X + group * N;
        float4 b = reinterpret_cast<const float4*>(bc)[lane];
        float4 c = reinterpret_cast<const float4*>(bc + G * N)[lane];
        float u = proj[(size_t)t * stride + X + XBC + h] + bias;
        float dt = fminf(dt_max, fmaxf(dt_min, u > 20.f ? u : log1pf(expf(u))));
        float decay = expf(dt * a);
        s.x = fmaf(decay, s.x, (dt * b.x) * x);
        s.y = fmaf(decay, s.y, (dt * b.y) * x);
        s.z = fmaf(decay, s.z, (dt * b.z) * x);
        s.w = fmaf(decay, s.w, (dt * b.w) * x);
        float v = warp_sum(s.x*c.x + s.y*c.y + s.z*c.z + s.w*c.w);
        if (!lane) out[(size_t)t * X + hp] = fmaf(skip, x, v);
    }
    *cell = s;
}
} // namespace

extern "C" __global__ void m3tis_nh_conv1d_silu_step(const float* proj, const float* w,
        const float* bias, float* state, float* out, int stride) {
    conv(proj, w, bias, state, out, 1, stride);
}

extern "C" __global__ void m3tis_nh_conv1d_silu_prefill(const float* proj, const float* w,
        const float* bias, float* state, float* out, int stride, int rows) {
    conv(proj, w, bias, state, out, rows, stride);
}

extern "C" __global__ void m3tis_nh_ssd_step(const float* proj, const float* xbc,
        const float* a_log, const float* d, const float* dt_bias,
        float* state, float* out, int stride, float dt_min, float dt_max) {
    ssd(proj, xbc, a_log, d, dt_bias, state, out, 1, stride, dt_min, dt_max);
}

extern "C" __global__ void m3tis_nh_ssd_prefill(const float* proj, const float* xbc,
        const float* a_log, const float* d, const float* dt_bias,
        float* state, float* out, int stride, float dt_min, float dt_max, int rows) {
    ssd(proj, xbc, a_log, d, dt_bias, state, out, rows, stride, dt_min, dt_max);
}

extern "C" __global__ void m3tis_nh_rmsnorm_gated(const float* y, const float* proj,
        const float* weight, bf16* out, int stride, float eps) {
    constexpr int width = X / G;
    const int t = blockIdx.x / G;
    const int col = (blockIdx.x % G) * width + threadIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float sums[4];
    float u[4], sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = col + j * 128;
        u[j] = y[(size_t)t * X + c] * silu(proj[(size_t)t * stride + c]);
        sum = fmaf(u[j], u[j], sum);
    }
    sum = warp_sum(sum);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / width + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = col + j * 128;
        out[(size_t)t * X + c] = __float2bfloat16(u[j] * inv * weight[c]);
    }
}

// One warp per row. Rank the corrected scores, but keep the original
// probabilities for normalization. Sentinel ids lose even a -infinity tie.
extern "C" __global__ void m3tis_nh_sigmoid_router_topk(const float* logits,
        const float* bias, int* picks, float* weights, int experts, int k, float scale) {
    const int lane = threadIdx.x, row = blockIdx.x;
    float score[16], prob[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = lane + 32*i;
        float p_raw = e < experts ? 1.f / (1.f + expf(-logits[(size_t)row*experts + e])) : 0.f;
        float s_raw = e < experts ? p_raw + bias[e] : -CUDART_INF_F;
        prob[i] = isnan(p_raw) ? 0.f : p_raw;
        score[i] = (e < experts && isnan(s_raw)) ? -CUDART_INF_F : s_raw;
    }
    float total = 0.f, mine = 0.f;
    for (int j = 0; j < k; ++j) {
        float best = -CUDART_INF_F;
        int id = experts;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            int e = lane + 32*i;
            if (score[i] > best || (score[i] == best && e < id)) {
                best = score[i]; id = e;
            }
        }
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            float v = __shfl_xor_sync(FULL, best, off);
            int e = __shfl_xor_sync(FULL, id, off);
            if (v > best || (v == best && e < id)) { best = v; id = e; }
        }
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (lane + 32*i == id) {
                p = prob[i];
                score[i] = CUDART_NAN_F; // Exclude even when all remaining scores are -inf.
            }
        }
        p = __shfl_sync(FULL, p, id & 31);
        total += p;
        if (lane == j) { picks[(size_t)row*k + j] = id; mine = p; }
    }
    if (lane < k) weights[(size_t)row*k + lane] = mine / (total + 1e-20f) * scale;
}

extern "C" __global__ void m3tis_nh_relu2_bf16(const bf16* x, bf16* out,
        int count, int logical, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = i % stride < logical ? fmaxf(0.f, __bfloat162float(x[i])) : 0.f;
    out[i] = __float2bfloat16(v * v);
}

extern "C" __global__ void m3tis_nh_residual_add_bf16(bf16* x, const bf16* a,
        const bf16* b, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float delta = __bfloat162float(a[i]) + (b ? __bfloat162float(b[i]) : 0.f);
    x[i] = __float2bfloat16(__bfloat162float(x[i]) + delta);
}

extern "C" __global__ void m3tis_nh_kv_write(const bf16* k, const bf16* v,
        bf16* kc, bf16* vc, int rows, int pos0, int capacity, const int* ctrl) {
    int pos = ctrl ? ctrl[0] : pos0;
    if (pos < 0 || pos > capacity - rows) return;
    size_t i = (size_t)blockIdx.x * KVH * DIM + threadIdx.x;
    size_t dst = (size_t)pos * KVH * DIM + i;
    kc[dst] = k[i];
    vc[dst] = v[i];
}

namespace {
// Scratch is [row, q_head, split, 128 numerators + max + denominator].
// Use the replayed position for partitioning so short prefixes need few splits.
constexpr int PART = DIM + 2;

__device__ __forceinline__ int active_splits(int length, int limit) {
    return min(limit, 1 + (length - 1) / 16);
}

// One warp per causal query (or split). Keep softmax in the log-max frame
// and rescale the weighted sum only when a new maximum arrives.
template<bool Split>
__device__ __forceinline__ void attention(const bf16* q, const bf16* kc, const bf16* vc,
        float* partial, bf16* out, int query, int length, int part, int count) {
    const int lane = threadIdx.x & 31;
    const int kv = (query % QH) / (QH / KVH);
    if (part >= count) return;
    const int start = (int)((long long)length * part / count);
    const int end = (int)((long long)length * (part+1) / count);
    const size_t base = (size_t)query * DIM + lane;
    float x[4], acc[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(q[base + j*32]);
    float m = -CUDART_INF_F, sum = 0.f;
#pragma unroll 4
    for (int i = start; i < end; ++i) {
        const size_t offset = ((size_t)i * KVH + kv) * DIM + lane;
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(x[j], __bfloat162float(kc[offset + j*32]), dot);
        float score = warp_sum(dot) * 0.08838834764831845f;
        float next = fmaxf(m, score);
        float keep = expf(m - next), w = expf(score - next);
        sum = fmaf(sum, keep, w);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[j] = fmaf(w, __bfloat162float(vc[offset + j*32]), acc[j] * keep);
        m = next;
    }
    if constexpr (Split) {
        float* dst = partial + part * PART;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane + j*32] = acc[j];
        if (!lane) { dst[DIM] = m; dst[DIM+1] = sum; }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) out[base + j*32] = __float2bfloat16(acc[j] / sum);
    }
}
} // namespace

extern "C" __global__ void m3tis_nh_gqa_prefill(const bf16* q, const bf16* kc,
        const bf16* vc, bf16* out, int pos0) {
    if (blockDim.x == 128) {
        const int query = blockIdx.x * 4 + threadIdx.x / 32;
        attention<false>(q, kc, vc, nullptr, out, query, pos0 + query / QH + 1, 0, 1);
        return;
    }

    // On long prefixes, split a query across sixteen warps. Merge on chip
    // so prefill needs no per-query global scratch or second launch.
    constexpr int WARPS = 16;
    __shared__ float tmp[WARPS * PART];
    const int query = blockIdx.x;
    const int length = pos0 + query / QH + 1;
    const int n = active_splits(length, WARPS);
    const int tid = threadIdx.x, lane = tid & 31;
    attention<true>(q, kc, vc, tmp, nullptr, query, length, tid / 32, n);
    __syncthreads();
    if (tid >= DIM) return;
    float m = lane < n ? tmp[lane * PART + DIM] : -CUDART_INF_F;
    float mx = m;
#pragma unroll
    for (int i = 16; i; i >>= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, i));
    float w = expf(m - mx);
    float sum = warp_sum(lane < n ? w * tmp[lane * PART + DIM + 1] : 0.f);
    float acc = 0.f;
#pragma unroll 4
    for (int i = 0; i < n; ++i)
        acc = fmaf(__shfl_sync(FULL, w, i), tmp[i * PART + tid], acc);
    out[(size_t)query * DIM + tid] = __float2bfloat16(acc / sum);
}

extern "C" __global__ void m3tis_nh_gqa_decode(const bf16* q, const bf16* kc,
        const bf16* vc, float* partial, int rows, int pos0, int capacity,
        const int* ctrl, int limit) {
    int pos = ctrl ? ctrl[0] : pos0;
    if (pos < 0 || pos > capacity - rows) return;
    const int query = blockIdx.y;
    const int length = pos + query / QH + 1;
    const int part = blockIdx.x * 4 + threadIdx.x / 32;
    attention<true>(q, kc, vc, partial + query * limit * PART, nullptr,
                    query, length, part, active_splits(length, limit));
}

extern "C" __global__ void m3tis_nh_gqa_merge(const float* partial, bf16* out,
        int rows, int pos0, int capacity, const int* ctrl, int limit) {
    int pos = ctrl ? ctrl[0] : pos0;
    if (pos < 0 || pos > capacity - rows) return;
    const int query = blockIdx.x, tid = threadIdx.x;
    const int n = active_splits(pos + query / QH + 1, limit);
    const float* src = partial + query * limit * PART;
    __shared__ float maxima[4], sums[4], weights[128];
    float m = tid < n ? src[tid * PART + DIM] : -CUDART_INF_F;
    float mx = m;
#pragma unroll
    for (int i = 16; i; i >>= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, i));
    if (!(tid & 31)) maxima[tid >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
    float w = expf(m - mx);
    weights[tid] = w;
    float sum = warp_sum(tid < n ? w * src[tid * PART + DIM + 1] : 0.f);
    if (!(tid & 31)) sums[tid >> 5] = sum;
    __syncthreads();
    float acc = 0.f;
#pragma unroll 4
    for (int i = 0; i < n; ++i) acc = fmaf(weights[i], src[i * PART + tid], acc);
    out[query * DIM + tid] = __float2bfloat16(acc / (sums[0]+sums[1]+sums[2]+sums[3]));
}
