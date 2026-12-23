// Ampere ERNIE-5.5 kernels. All dynamic routing, positions and cache state stay on device.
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
static __device__ float situ(float g, float u, float beta, float linear_beta) {
    return beta * tanhf(g / beta) * sigmoid(g) * (linear_beta * tanhf(u / linear_beta));
}

KERNEL m3tis_ernie55_situ_mul_bf16(const bf *gate, const bf *up, bf *out, int n, float beta,
                                   float linear_beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = situ(gate[i], up[i], beta, linear_beta);
}

KERNEL m3tis_ernie55_sigmoid_mul_bf16(const bf *x, const bf *gate, bf *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = float(x[i]) * float(bf(sigmoid(gate[i])));
}

// Exact E4M3. The two NaN encodings become zero.
static __device__ float fp8_e4m3_to_float(unsigned b) {
    unsigned mag = b & 127;
    if (mag == 127)
        return 0.f;
    float x = mag < 8 ? mag / 512.f : __uint_as_float((mag << 20) + (120u << 23));
    return b & 128 ? -x : x;
}

// Each thread converts 16 consecutive weights.
KERNEL m3tis_dequant_fp8_block128_to_bf16(const byte *w, const float *scale, bf *out, int rows,
                                          int cols, int block_n, int block_k) {
    size_t total = size_t(rows) * cols, i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 16;
    if (i >= total)
        return;
    int blocks = 1 + (cols - 1) / block_k;
    if (((size_t(w) | size_t(out) | cols | block_k) & 15) == 0) {
        int row = i / cols, col = i % cols;
        float inv = scale[size_t(row / block_n) * blocks + col / block_k];
        uint4 v = *reinterpret_cast<const uint4 *>(w + i);
        unsigned packed[4] = {v.x, v.y, v.z, v.w}, y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned pair = packed[j / 2] >> (j % 2 * 16);
            y[j] = __bfloat16_as_ushort(bf(fp8_e4m3_to_float(pair & 255) * inv)) |
                   unsigned(__bfloat16_as_ushort(bf(fp8_e4m3_to_float((pair >> 8) & 255) * inv)))
                       << 16;
        }
        uint4 *dst = reinterpret_cast<uint4 *>(out + i);
        dst[0] = make_uint4(y[0], y[1], y[2], y[3]);
        dst[1] = make_uint4(y[4], y[5], y[6], y[7]);
        return;
    }
    for (size_t end = min(i + 16, total); i < end; ++i) {
        int row = i / cols, col = i % cols;
        out[i] = fp8_e4m3_to_float(w[i]) * scale[size_t(row / block_n) * blocks + col / block_k];
    }
}

// Decode projection on native FP8 weights: out[rows, n] = x[rows, k] * (w * scale)[n, k]^T for up
// to eight rows. E4M3 is exact in BF16, so each tensor-core MMA multiplies 16 weight rows by eight
// input rows, and every 128-column sum is scaled once in FP32. Warps split k. A lane's 16 adjacent
// columns need not match the MMA column order because weights and inputs share the permutation.
// Results for one input row do not depend on the other rows or on their count.
KERNEL __launch_bounds__(256)
m3tis_linear_fp8_block128(const bf *x, const byte *w, const float *scale, bf *out, int rows, int n,
                          int k, int x_stride, int out_stride, int block_n, int block_k) {
    __shared__ unsigned lut[256];
    __shared__ float partial[8][16][8];
    int tid = threadIdx.x, warp = tid / 32, g = tid % 32 / 4, t = tid % 4, n0 = blockIdx.x * 16;
    lut[tid] = __float_as_uint(fp8_e4m3_to_float(tid)) >> 16;
    __syncthreads();
    scale += size_t(n0 / block_n) * (k / block_k);
    bool live[2] = {n0 + g < n, n0 + g + 8 < n};
    float sum[4] = {};
    for (int block = warp; block < k / 128; block += 8) {
        float acc[4] = {};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int col = block * 128 + half * 64 + t * 16;
            uint4 v[2] = {}, in[2] = {};
#pragma unroll
            for (int i = 0; i < 2; ++i)
                if (live[i])
                    v[i] = *reinterpret_cast<const uint4 *>(w + size_t(n0 + g + i * 8) * k + col);
            if (g < rows) {
                const uint4 *src = reinterpret_cast<const uint4 *>(x + size_t(g) * x_stride + col);
                in[0] = src[0];
                in[1] = src[1];
            }
            unsigned packed[2][4] = {{v[0].x, v[0].y, v[0].z, v[0].w},
                                     {v[1].x, v[1].y, v[1].z, v[1].w}};
            unsigned pairs[8] = {in[0].x, in[0].y, in[0].z, in[0].w,
                                 in[1].x, in[1].y, in[1].z, in[1].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned a[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned bytes = packed[j % 2][i] >> (j / 2 * 16);
                    a[j] = lut[bytes & 255] | lut[(bytes >> 8) & 255] << 16;
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(pairs[2 * i]),
                               "r"(pairs[2 * i + 1]));
            }
        }
        float inv = scale[block];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            sum[i] = fmaf(acc[i], inv, sum[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        partial[warp][g + i / 2 * 8][2 * t + i % 2] = sum[i];
    __syncthreads();
    int row = tid / 16, col = tid % 16;
    if (row < rows && n0 + col < n) {
        float y = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            y += partial[i][col][row];
        out[size_t(row) * out_stride + n0 + col] = y;
    }
}

// Any alignment, width and scale block.
KERNEL m3tis_linear_fp8_scalar(const bf *x, const byte *w, const float *scale, bf *out, int rows,
                               int n, int k, int x_stride, int out_stride, int block_n, int block_k) {
    int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= n)
        return;
    w += size_t(row) * k;
    scale += size_t(row / block_n) * (1 + (k - 1) / block_k);
    for (int r = 0; r < rows; ++r) {
        const bf *in = x + size_t(r) * x_stride;
        float sum = 0;
        for (int col = lane; col < k; col += 32)
            sum = fmaf(float(in[col]) * fp8_e4m3_to_float(w[col]), scale[col / block_k], sum);
        sum = warp_sum(sum);
        if (lane == 0)
            out[size_t(r) * out_stride + row] = sum;
    }
}

static __device__ __forceinline__ uint32_t e55_lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Pure-register FP4 E2M1 -> 2 x half2 (4 values) via PRMT + LOP3.LUT (0 SMEM, 0 __constant__).
static __device__ __forceinline__ void e55_e2m1_unpack4_half2(uint32_t nib4, __half2 &h01,
                                                              __half2 &h23) {
    const uint32_t mag4 = __byte_perm(0x3E3C3800u, 0x46444240u, nib4 & 0x7777u);
    uint32_t u01 = __byte_perm(mag4, 0u, 0x1404u);
    uint32_t u23 = __byte_perm(mag4, 0u, 0x3424u);
    u01 = e55_lop3_ea(nib4 << 12, 0x00008000u, u01);
    u01 = e55_lop3_ea(nib4 << 24, 0x80000000u, u01);
    u23 = e55_lop3_ea(nib4 << 4, 0x00008000u, u23);
    u23 = e55_lop3_ea(nib4 << 16, 0x80000000u, u23);
    h01 = *reinterpret_cast<const __half2 *>(&u01);
    h23 = *reinterpret_cast<const __half2 *>(&u23);
}

static __device__ __forceinline__ uint4 e55_e2m1_unpack8_bf16x8(uint32_t packed, float sc) {
    __half2 h0, h1, h2, h3;
    e55_e2m1_unpack4_half2(packed, h0, h1);
    e55_e2m1_unpack4_half2(packed >> 16, h2, h3);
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

// Each lane reads a uint4 of activations and four bytes (eight weights) from a row.
static __device__ __forceinline__ float mx_dot(const bf *x, const byte *w, int n, int k, int row) {
    float sum = 0;
    const byte *w_row = w + (size_t(row) * k >> 1);
    const byte *s_row = w + size_t(n) * (k >> 1) + size_t(row) * (k >> 5);
    for (int col = (threadIdx.x % 32) * 8; col < k; col += 256) {
        uint4 v = *reinterpret_cast<const uint4 *>(x + col);
        uint32_t packed = *reinterpret_cast<const uint32_t *>(w_row + (col >> 1));
        __half2 h0, h1, h2, h3;
        e55_e2m1_unpack4_half2(packed, h0, h1);
        e55_e2m1_unpack4_half2(packed >> 16, h2, h3);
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
        chunk = fmaf(__uint_as_float(v.w & 0xffff0000u), p3.y, chunk);
        sum = fmaf(chunk, __uint_as_float(unsigned(s_row[col >> 5]) << 23), sum);
    }
    return warp_sum(sum);
}

// Resident slabs pack the smaller slots after the hot slots. Staging uses only hot slots.
static __device__ __forceinline__ size_t slot_offset(int slot, int hot_slots,
                                                     size_t stride, size_t cold_stride) {
    return slot < hot_slots ? size_t(slot) * stride
                            : size_t(hot_slots) * stride + size_t(slot - hot_slots) * cold_stride;
}

static __device__ void gate_up(const bf *x, const byte *gate, const byte *up, const int *slots,
                               const int *inters, bf *mid, int n, int k, int topk, int capacity,
                               int hot_slots, size_t stride, size_t cold_stride, size_t up_stride) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, route = blockIdx.y, slot = slots[route];
    if (row >= n)
        return;
    int e_n = inters[route];
    float y = 0;
    if (unsigned(slot) < unsigned(capacity) && row < e_n && e_n <= n &&
        size_t(e_n) * (k / 32) * 17 <= (slot < hot_slots ? min(stride, up_stride) : cold_stride)) {
        size_t offset = slot_offset(slot, hot_slots, stride, cold_stride);
        x += size_t(route / topk) * k;
        float g = mx_dot(x, gate + offset, e_n, k, row);
        float u = mx_dot(x, up + slot_offset(slot, hot_slots, up_stride, cold_stride), e_n, k, row);
        y = situ(g, u, 4, 25);
    }
    if (threadIdx.x % 32 == 0)
        mid[size_t(route) * n + row] = y;
}

static __device__ void down_reduce(const bf *mid, const byte *down, const int *slots,
                                   const int *inters, const float *weights, bf *out, int n, int k,
                                   int topk, int capacity, int hot_slots, size_t stride,
                                   size_t cold_stride) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, token = blockIdx.y;
    if (row >= n)
        return;
    float sum = 0;
    for (int j = 0; j < topk; ++j) {
        int route = token * topk + j, slot = slots[route], e_k = inters[route];
        if (unsigned(slot) >= unsigned(capacity) || e_k <= 0 || e_k > k || e_k % 32 ||
            size_t(n) * (e_k / 32) * 17 > (slot < hot_slots ? stride : cold_stride))
            continue;
        size_t offset = slot_offset(slot, hot_slots, stride, cold_stride);
        sum += weights[route] * mx_dot(mid + size_t(route) * k, down + offset, n, e_k, row);
    }
    if (threadIdx.x % 32 == 0)
        out[size_t(token) * n + row] = sum;
}

#define GATE_KERNEL(name)                                                                          \
    KERNEL name(const bf *x, const byte *gate, const byte *up, const int *slots, const int *inters, \
                bf *mid, int n, int k, int topk, int capacity, int hot_slots, size_t stride,       \
                size_t cold_stride, size_t up_stride) {                                            \
        gate_up(x, gate, up, slots, inters, mid, n, k, topk, capacity, hot_slots, stride,           \
                cold_stride, up_stride);                                                           \
    }
#define DOWN_KERNEL(name)                                                                          \
    KERNEL name(const bf *mid, const byte *down, const int *slots, const int *inters,               \
                const float *weights, bf *out, int n, int k, int topk, int capacity, int hot_slots, \
                size_t stride, size_t cold_stride) {                                               \
        down_reduce(mid, down, slots, inters, weights, out, n, k, topk, capacity, hot_slots,        \
                    stride, cold_stride);                                                          \
    }

GATE_KERNEL(m3tis_mxfp4_moe_gate_up_situ)
GATE_KERNEL(m3tis_mxfp4_moe_gate_up_situ_batched)
DOWN_KERNEL(m3tis_mxfp4_moe_down_reduce)
DOWN_KERNEL(m3tis_mxfp4_moe_down_reduce_batched)

KERNEL m3tis_ernie55_map_expert_slots(const int *ids, const int *map, const int *layer_inters,
                                     int *slots, int *inters, int routes, int experts) {
    int route = blockIdx.x * blockDim.x + threadIdx.x;
    if (route < routes) {
        int id = ids[route];
        bool valid = unsigned(id) < unsigned(experts);
        slots[route] = valid ? map[id] : -1;
        inters[route] = valid ? layer_inters[id] : 0;
    }
}

// Warp-level BF16 tensor core GEMM. Weights are [N,K], i.e. column-major for B.
// Route weights multiply the down projection before the engine's sorted-slot reduction.
template <bool Gate, bool Reap = false>
static __device__ void grouped(const bf *x, const byte *w, const byte *up, const int *slots,
                               const int *inters, const int *offsets, const int *active, const int *tokens,
                               const float *weights, bf *out, int t, int routes, int n, int k,
                               int capacity, int hot_slots, size_t stride, size_t cold_stride,
                               size_t up_stride = 0, float *reap_sq = nullptr,
                               uint32_t *reap_max_ord = nullptr) {
    int group = blockIdx.y;
    if (group >= *active)
        return;
    int slot = slots[group], beg = offsets[group], end = offsets[group + 1];
    if (beg < 0 || end > routes || beg >= end)
        return;
    const int e_n = Gate ? inters[group] : n;
    const int e_k = Gate ? k : inters[group];
    // The entire warp must take the same branch before the 16-row WMMA tile.
    if (Gate && (e_n <= 0 || e_n > n || int(blockIdx.x) * 16 + 16 > e_n))
        return;
    const size_t hot_limit = Gate ? min(stride, up_stride) : stride;
    bool hit = unsigned(slot) < unsigned(capacity) && e_k > 0 && e_k <= k && e_k % 32 == 0 &&
               size_t(e_n) * (e_k / 32) * 17 <= (slot < hot_slots ? hot_limit : cold_stride);
    if (hit) {
        size_t offset = slot_offset(slot, hot_slots, stride, cold_stride);
        w += offset;
        if (Gate)
            up += slot_offset(slot, hot_slots, up_stride, cold_stride);
    }
    __shared__ __align__(32) bf a[256], b[256], b_up[256];
    __shared__ __align__(32) float y[256], y_up[256];
    using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf, wmma::col_major> bf_frag;
    const int lane = threadIdx.x;
    const int row = lane >> 1;
    const int col_half = (lane & 1) << 3;
    const int wr = blockIdx.x * 16 + row;
    const byte *w_row = hit ? (w + (size_t(wr) * e_k >> 1)) : nullptr;
    const byte *s_row = hit ? (w + size_t(e_n) * (e_k >> 1) + size_t(wr) * (e_k >> 5)) : nullptr;
    const byte *up_row = (hit && Gate) ? (up + (size_t(wr) * e_k >> 1)) : nullptr;
    const byte *sup_row = (hit && Gate) ? (up + size_t(e_n) * (e_k >> 1) + size_t(wr) * (e_k >> 5)) : nullptr;
    for (int m = beg + 16 * blockIdx.z; m < end; m += 16 * gridDim.z) {
        Acc g, u;
        wmma::fill_fragment(g, 0.f);
        wmma::fill_fragment(u, 0.f);
        const int token = m + row < end ? (Gate ? tokens[m + row] : m + row) : -1;
        const bool tok_ok = unsigned(token) < unsigned(Gate ? t : routes);
        const bf *x_row = tok_ok ? (x + size_t(token) * k) : nullptr;
        for (int kk = 0; hit && kk < e_k; kk += 16) {
            *reinterpret_cast<uint4 *>(a + row * 16 + col_half) =
                tok_ok ? *reinterpret_cast<const uint4 *>(x_row + kk + col_half)
                       : make_uint4(0u, 0u, 0u, 0u);
            uint32_t packed = *reinterpret_cast<const uint32_t *>(w_row + ((kk + col_half) >> 1));
            float sc = __uint_as_float(unsigned(s_row[kk >> 5]) << 23);
            *reinterpret_cast<uint4 *>(b + row * 16 + col_half) = e55_e2m1_unpack8_bf16x8(packed, sc);
            if (Gate) {
                uint32_t up_packed =
                    *reinterpret_cast<const uint32_t *>(up_row + ((kk + col_half) >> 1));
                float up_sc = __uint_as_float(unsigned(sup_row[kk >> 5]) << 23);
                *reinterpret_cast<uint4 *>(b_up + row * 16 + col_half) =
                    e55_e2m1_unpack8_bf16x8(up_packed, up_sc);
            }
            __syncwarp();
            wmma::load_matrix_sync(af, a, 16);
            wmma::load_matrix_sync(bf_frag, b, 16);
            wmma::mma_sync(g, af, bf_frag, g);
            if (Gate) {
                wmma::load_matrix_sync(bf_frag, b_up, 16);
                wmma::mma_sync(u, af, bf_frag, u);
            }
            __syncwarp();
        }
        wmma::store_matrix_sync(y, g, 16, wmma::mem_row_major);
        if (Gate)
            wmma::store_matrix_sync(y_up, u, 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = threadIdx.x; i < 256; i += 32) {
            int route = m + i / 16;
            if (route < end)
                out[size_t(route) * n + blockIdx.x * 16 + i % 16] =
                    Gate ? situ(y[i], y_up[i], 4, 25) : (hit ? y[i] * weights[route] : 0.f);
        }
        if constexpr (!Gate && Reap) {
            if (lane < 16) {
                int route = m + lane;
                if (route < end) {
                    float sq = 0.0f;
                    float mx = -CUDART_INF_F;
                    for (int c = 0; c < 16; ++c) {
                        float v = hit ? y[lane * 16 + c] : 0.0f;
                        sq = fmaf(v, v, sq);
                        mx = fmaxf(mx, v);
                    }
                    atomicAdd(reap_sq + route, sq);
                    uint32_t bits = __float_as_uint(mx);
                    uint32_t ord = (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
                    atomicMax(reap_max_ord + route, ord);
                }
            }
        }
        __syncwarp();
    }
}

KERNEL m3tis_mxfp4_moe_pf_gate_up_situ(const bf *x, const byte *gate, const byte *up,
                                       const int *slots, const int *inters, const int *offsets,
                                       const int *active, const int *tokens, bf *mid, int t,
                                       int routes, int n, int k, int capacity, int hot_slots,
                                       size_t stride, size_t cold_stride, size_t up_stride) {
    grouped<true>(x, gate, up, slots, inters, offsets, active, tokens, nullptr, mid, t, routes,
                  n, k, capacity, hot_slots, stride, cold_stride, up_stride);
}
KERNEL m3tis_mxfp4_moe_pf_down(const bf *mid, const byte *down, const int *slots, const int *inters,
                               const int *offsets, const int *active, const float *weights, bf *out,
                               int routes, int n, int k, int capacity, int hot_slots, size_t stride,
                               size_t cold_stride) {
    grouped<false>(mid, down, nullptr, slots, inters, offsets, active, nullptr, weights, out, 0,
                   routes, n, k, capacity, hot_slots, stride, cold_stride);
}
KERNEL m3tis_mxfp4_moe_pf_down_reap(const bf *mid, const byte *down, const int *slots,
                                    const int *inters, const int *offsets, const int *active,
                                    const float *weights, bf *out, float *reap_sq,
                                    uint32_t *reap_max_ord, int routes, int n, int k, int capacity,
                                    int hot_slots, size_t stride, size_t cold_stride) {
    grouped<false, true>(mid, down, nullptr, slots, inters, offsets, active, nullptr, weights, out,
                         0, routes, n, k, capacity, hot_slots, stride, cold_stride, 0, reap_sq,
                         reap_max_ord);
}

static __device__ void sinkhorn(float *c, float eps, int iterations) {
    for (int i = 0; i < 4; ++i) {
        float *r = c + 4 * i;
        float mx = fmaxf(fmaxf(r[0], r[1]), fmaxf(r[2], r[3]));
        float sum = 0;
        for (int j = 0; j < 4; ++j)
            sum += (r[j] = expf(r[j] - mx));
        for (int j = 0; j < 4; ++j)
            r[j] = r[j] / sum + eps;
    }
    for (int it = 0; it < iterations; ++it) {
        if (it)
            for (int i = 0; i < 4; ++i) {
                float *r = c + 4 * i;
                float sum = r[0] + r[1] + r[2] + r[3] + eps;
                for (int j = 0; j < 4; ++j)
                    r[j] /= sum;
            }
        for (int j = 0; j < 4; ++j) {
            float sum = c[j] + c[4 + j] + c[8 + j] + c[12 + j] + eps;
            for (int i = 0; i < 4; ++i)
                c[4 * i + j] /= sum;
        }
    }
}

template <bool Head>
static __device__ void contract(const bf *res, const float *fn, const float *scale, const float *bias,
                                const bf *norm, float *post, float *comb, bf *out, int d,
                                float rms_eps, float hc_eps, float norm_eps, int iters) {
    int t = blockIdx.x, tid = threadIdx.x;
    res += size_t(t) * 4 * d;
    out += size_t(t) * d;
    float ss = 0;
    for (int i = tid; i < 4 * d; i += blockDim.x) {
        float v = res[i];
        ss += v * v;
    }
    float mean = block_sum(ss) / (4 * d);
    float inv = Head ? rsqrtf(mean + rms_eps) : 1.f / (sqrtf(mean) + rms_eps);
    __shared__ float m[24];
    for (int j = tid / 32; j < (Head ? 4 : 24); j += blockDim.x / 32) {
        float dot = 0;
        for (int i = tid % 32; i < 4 * d; i += 32)
            dot += fn[size_t(j) * 4 * d + i] * float(res[i]);
        dot = warp_sum(dot);
        if (tid % 32 == 0)
            m[j] = dot * inv * scale[j < 4 ? 0 : j < 8 ? 1 : 2] + bias[j];
    }
    __syncthreads();
    if (tid < 4) {
        m[tid] = sigmoid(m[tid]) + hc_eps;
        if (!Head)
            post[size_t(t) * 4 + tid] = 2 * sigmoid(m[tid + 4]);
    }
    if (!Head && tid == 0)
        sinkhorn(m + 8, hc_eps, iters);
    __syncthreads();
    if (!Head && tid < 16)
        comb[size_t(t) * 16 + tid] = m[tid + 8];
    ss = 0;
    for (int i = tid; i < d; i += blockDim.x) {
        float v = 0;
        for (int s = 0; s < 4; ++s)
            v += m[s] * float(res[s * d + i]);
        bf rounded(v);
        out[i] = rounded;
        ss += float(rounded) * float(rounded);
    }
    if (norm) {
        inv = rsqrtf(block_sum(ss) / d + norm_eps);
        for (int i = tid; i < d; i += blockDim.x)
            out[i] = float(out[i]) * inv * float(norm[i]);
    }
}

KERNEL m3tis_ernie55_mhc_pre(const bf *res, const float *fn, const float *scale, const float *bias,
                             const bf *norm, float *post, float *comb, bf *out, int d, float rms_eps,
                             float hc_eps, float norm_eps, int iters) {
    contract<false>(res, fn, scale, bias, norm, post, comb, out, d, rms_eps, hc_eps, norm_eps, iters);
}
KERNEL m3tis_ernie55_hc_head(const bf *res, const float *fn, const float *scale, const float *bias,
                             const bf *norm, bf *out, int d, float rms_eps, float hc_eps,
                             float norm_eps) {
    contract<true>(res, fn, scale, bias, norm, nullptr, nullptr, out, d, rms_eps, hc_eps, norm_eps,
                   0);
}
KERNEL m3tis_ernie55_mhc_post(const bf *res, const bf *x, const float *post, const float *comb,
                              bf *out, int d) {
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
        out[(size_t(t) * 4 + j) * d + i] = y + post[size_t(t) * 4 + j] * float(x[size_t(t) * d + i]);
    }
}
KERNEL m3tis_ernie55_stream_mean_bf16(const bf *res, bf *out, int d) {
    int i = blockIdx.y * blockDim.x + threadIdx.x, t = blockIdx.x;
    if (i >= d)
        return;
    float sum = 0;
    for (int s = 0; s < 4; ++s)
        sum += float(res[(size_t(t) * 4 + s) * d + i]);
    out[size_t(t) * d + i] = sum * .25f;
}

static __device__ float2 rotate(float a, float b, const float *cs, int pair, bool inverse = false) {
    float c = cs[pair], s = inverse ? -cs[32 + pair] : cs[32 + pair];
    return make_float2(a * c - b * s, a * s + b * c);
}

KERNEL m3tis_ernie55_hca_qnorm_rope_kv_insert(bf *q, const bf *kv, const int *positions,
                                              const float *cs, bf *cache, int ring, int capacity,
                                              int max_pos, float eps) {
    int t = blockIdx.x, h = q ? int(blockIdx.y) : 64, pos = positions[t], i = 2 * threadIdx.x;
    if (unsigned(pos) >= unsigned(max_pos))
        return;
    int slot = ring ? pos % ring : pos;
    if (slot >= capacity)
        return;
    bool is_q = h < 64;
    const bf *src = is_q ? q + (size_t(t) * 64 + h) * 512 : kv + size_t(t) * 512;
    bf *dst = is_q ? q + (size_t(t) * 64 + h) * 512 : cache + size_t(slot) * 512;
    float a = src[i], b = src[i + 1];
    if (is_q) {
        float inv = rsqrtf(block_sum(a * a + b * b) / 512 + eps);
        a *= inv;
        b *= inv;
    }
    float2 v = i >= 448 ? rotate(a, b, cs + size_t(pos) * 64, (i - 448) / 2) : make_float2(a, b);
    dst[i] = v.x;
    dst[i + 1] = v.y;
}

// Positions are a contiguous append to a single sequence. All completed blocks read
// the previous partial state before the following launch publishes this batch's tail.
KERNEL m3tis_ernie55_hca_compress_save_and_flush(const float *kv, const float *score,
                                                 const float *ape, const int *positions,
                                                 const float *partial_kv, const float *partial_score,
                                                 const bf *norm, const float *cs, bf *cache,
                                                 int blocks, int max_pos, float eps,
                                                 const float *odd_kv, const float *odd_score) {
    int t = blockIdx.x, pos = positions[t], d = threadIdx.x;
    if (unsigned(pos) >= unsigned(max_pos) || pos % 128 != 127 || pos / 128 >= blocks)
        return;
    if (odd_kv && ((pos / 128) & 1)) {
        partial_kv = odd_kv;
        partial_score = odd_score;
    }
    int first = t - 127;
    float mx = -CUDART_INF_F, denom = 0, sum = 0;
    for (int j = 0; j < 128; ++j) {
        int src = first + j;
        float s =
            src < 0 ? partial_score[j * 512 + d] : score[size_t(src) * 512 + d] + ape[j * 512 + d];
        mx = fmaxf(mx, s);
    }
    for (int j = 0; j < 128; ++j) {
        int src = first + j;
        float s =
            src < 0 ? partial_score[j * 512 + d] : score[size_t(src) * 512 + d] + ape[j * 512 + d];
        float v = src < 0 ? partial_kv[j * 512 + d] : kv[size_t(src) * 512 + d];
        float e = expf(s - mx);
        denom += e;
        sum += e * v;
    }
    float y = sum / denom;
    y *= rsqrtf(block_sum(y * y) / 512 + eps) * float(norm[d]);
    float partner = __shfl_xor_sync(0xffffffff, y, 1);
    if (d >= 448) {
        float2 p = rotate(d % 2 ? partner : y, d % 2 ? y : partner, cs + size_t(pos - 127) * 64,
                          (d - 448) / 2);
        y = d % 2 ? p.y : p.x;
    }
    cache[size_t(pos / 128) * 512 + d] = y;
}
KERNEL m3tis_ernie55_hca_save_partial(const float *kv, const float *score, const float *ape,
                                      const int *positions, float *partial_kv, float *partial_score,
                                      int t_count, float *odd_kv, float *odd_score) {
    int t = t_count - 1 - blockIdx.x, d = threadIdx.x, pos = positions[t];
    if (pos < 0)
        return;
    if (odd_kv && ((pos / 128) & 1)) {
        partial_kv = odd_kv;
        partial_score = odd_score;
    }
    int dst = (pos % 128) * 512 + d;
    partial_kv[dst] = kv[size_t(t) * 512 + d];
    partial_score[dst] = score[size_t(t) * 512 + d] + ape[dst];
}

// Eight warps scan disjoint keys, maintaining independent online softmax states.
// Merge their numerators and denominators in FP32, adding the sink exactly once.
template <int WIDTH>
static __device__ const bf *cache_row(const bf *prefix, const bf *suffix, int prefix_rows, int p) {
    return p < prefix_rows ? prefix + size_t(p) * WIDTH : suffix + size_t(p - prefix_rows) * WIDTH;
}

template <bool MLA>
static __device__ void attend(const bf *q, const bf *qpe, const bf *cache, const bf *comp,
                              const float *sink, const int *positions, const int *indices,
                              const int *lens, const int *prefix, bf *out, int rows, int width,
                              int ring, int window, int capacity, int comp_capacity, int pe_stride,
                              const bf *mla_prefix, int prefix_rows) {
    int t = blockIdx.x, h = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int pos = positions[t];
    if (pos < 0 || pos >= INT_MAX - rows)
        return;
    int end = pos + 1, start = 0, compressed = 0, count;
    if (MLA) {
        count = indices ? min(max(lens[t], 0), width) : min(end, capacity);
    } else {
        if (prefix) {
            if (*prefix < 0 || *prefix >= INT_MAX - rows)
                return;
            end = *prefix + rows;
            start = max(0, *prefix - window);
        } else
            start = max(0, end - window);
        compressed = comp ? min((pos + 1) / 128, comp_capacity) : 0;
        if (!ring)
            end = min(end, capacity);
        count = compressed + max(end - start, 0);
    }
    q += (size_t(t) * 64 + h) * 512;
    float query[16], acc[16] = {}, pe0 = 0, pe1 = 0;
    for (int i = 0; i < 16; ++i)
        query[i] = q[32 * i + lane];
    if (MLA) {
        qpe += (size_t(t) * 64 + h) * pe_stride;
        pe0 = qpe[lane];
        pe1 = qpe[lane + 32];
    }
    float mx = -CUDART_INF_F, denom = 0;
    for (int j = warp; j < count; j += 8) {
        const bf *v;
        if (MLA) {
            int p = indices ? indices[size_t(t) * width + j] : j;
            if (unsigned(p) >= unsigned(capacity) || p > pos)
                continue;
            v = cache_row<576>(mla_prefix, cache, prefix_rows, p);
        } else if (j < compressed)
            v = comp + size_t(j) * 512;
        else {
            int p = start + (j - compressed);
            v = cache + size_t(ring ? p % ring : p) * 512;
        }
        float vals[16], dot = 0;
        for (int i = 0; i < 16; ++i) {
            vals[i] = v[i * 32 + lane];
            dot += query[i] * vals[i];
        }
        if (MLA)
            dot += pe0 * float(v[512 + lane]) + pe1 * float(v[544 + lane]);
        float score = warp_sum(dot) * (MLA ? 0.0625f : 0.04419417382415922f);
        float next = fmaxf(mx, score), old = expf(mx - next), weight = expf(score - next);
        for (int i = 0; i < 16; ++i)
            acc[i] = acc[i] * old + weight * vals[i];
        denom = denom * old + weight;
        mx = next;
    }
    __shared__ float maxima[8], sums[8], values[8][512];
    if (!lane) {
        maxima[warp] = mx;
        sums[warp] = denom;
    }
    for (int i = 0; i < 16; ++i)
        values[warp][32 * i + lane] = acc[i];
    __syncthreads();
    float global = sink[h];
    for (int w = 0; w < 8; ++w)
        global = fmaxf(global, maxima[w]);
    float total = expf(sink[h] - global), a = 0, b = 0;
    for (int w = 0; w < 8; ++w) {
        float factor = sums[w] ? expf(maxima[w] - global) : 0.f;
        total += sums[w] * factor;
        a += values[w][threadIdx.x] * factor;
        b += values[w][threadIdx.x + 256] * factor;
    }
    out += (size_t(t) * 64 + h) * 512 + threadIdx.x;
    out[0] = a / total;
    out[256] = b / total;
}
KERNEL m3tis_ernie55_hca_attend(const bf *q, const bf *swa, const bf *comp, const float *sink,
                                const int *pos, const int *prefix, bf *out, int t, int ring,
                                int window, int capacity, int comp_capacity) {
    attend<false>(q, nullptr, swa, comp, sink, pos, nullptr, nullptr, prefix, out, t, 0, ring, window,
                  capacity, comp_capacity, 0, nullptr, 0);
}
KERNEL m3tis_ernie55_mla_attend_sink(const bf *q, const bf *qpe, const bf *cache, const float *sink,
                                     const int *pos, const int *indices, const int *lens, bf *out,
                                     int t, int width, int capacity, int pe_stride,
                                     const bf *prefix, int prefix_rows) {
    attend<true>(q, qpe, cache, nullptr, sink, pos, indices, lens, nullptr, out, t, width, 0, 0,
                 capacity, 0, pe_stride, prefix, prefix_rows);
}

KERNEL m3tis_ernie55_vha_postmix_inv_rope(const bf *o, const float *m, const int *pos,
                                          const float *cs, bf *out, int d, int max_pos) {
    int t = blockIdx.x, h = blockIdx.y;
    for (int i = 2 * threadIdx.x; i < d; i += 2 * blockDim.x) {
        float a = 0, b = 0;
        for (int g = 0; g < 64; ++g) {
            const bf *src = o + (size_t(t) * 64 + g) * d + i;
            a += m[h * 64 + g] * float(src[0]);
            b += m[h * 64 + g] * float(src[1]);
        }
        if (cs && i >= d - 64 && unsigned(pos[t]) < unsigned(max_pos)) {
            float2 p = rotate(a, b, cs + size_t(pos[t]) * 64, (i - d + 64) / 2, true);
            a = p.x;
            b = p.y;
        }
        bf *dst = out + (size_t(t) * 64 + h) * d + i;
        dst[0] = a;
        dst[1] = b;
    }
}

KERNEL m3tis_ernie55_dsa_rope_store(bf *qpe, const bf *kpe, const bf *kv, const int *pos,
                                    const float *cs, bf *cache, int capacity, int max_pos,
                                    int stride, int prefix_rows) {
    int t = blockIdx.x, h = blockIdx.y, p = pos[t], lane = threadIdx.x;
    if (p < prefix_rows || p >= min(capacity, max_pos))
        return;
    if (h == 64) {
        bf *dst = cache + size_t(p - prefix_rows) * 576;
        for (int i = lane; i < 512; i += 32)
            dst[i] = kv[size_t(t) * 512 + i];
        float2 r = rotate(kpe[size_t(t) * 64 + 2 * lane], kpe[size_t(t) * 64 + 2 * lane + 1],
                          cs + size_t(p) * 64, lane);
        dst[512 + 2 * lane] = r.x;
        dst[513 + 2 * lane] = r.y;
    } else {
        bf *row = qpe + (size_t(t) * 64 + h) * stride + 2 * lane;
        float2 r = rotate(row[0], row[1], cs + size_t(p) * 64, lane);
        row[0] = r.x;
        row[1] = r.y;
    }
}

KERNEL m3tis_ernie55_indexer_prep(bf *q, const bf *k, const bf *w, const bf *b, const int *pos,
                                  const float *cs, bf *cache, int capacity, int max_pos, int prefix_rows) {
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, p = pos[t];
    if (p < prefix_rows || p >= min(capacity, max_pos))
        return;
    float v = h == 64 ? float(k[size_t(t) * 128 + d]) : float(q[(size_t(t) * 64 + h) * 128 + d]);
    if (h == 64) {
        float mean = block_sum(v) / 128;
        float delta = v - mean;
        float inv = rsqrtf(block_sum(delta * delta) / 128 + 1e-6f);
        v = float(bf(delta * inv * float(w[d]) + float(b[d])));
    }
    __shared__ float a[128];
    a[d] = v;
    __syncthreads();
    if (d < 64) {
        int j = d % 32;
        float2 r = rotate(a[j], a[j + 32], cs + size_t(p) * 64, j);
        v = float(bf(d < 32 ? r.x : r.y));
    }
    for (int bit = 1; bit < 128; bit *= 2) {
        float other;
        if (bit < 32)
            other = __shfl_xor_sync(0xffffffff, v, bit);
        else {
            __syncthreads();
            a[d] = v;
            __syncthreads();
            other = a[d ^ bit];
        }
        v = other + ((d & bit) ? -v : v);
    }
    bf *dst = h == 64 ? cache + size_t(p - prefix_rows) * 128 : q + (size_t(t) * 64 + h) * 128;
    dst[d] = v * 0.08838834764831844f;
}

KERNEL m3tis_ernie55_flashindexer_select(const bf *hidden, const bf *gate, const float *bias,
                                         const float *weights, int *ids, float *selected, int d) {
    int t = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float logits[64];
    for (int h = warp; h < 64; h += 8) {
        float v = 0;
        for (int i = lane; i < d; i += 32)
            v += float(hidden[size_t(t) * d + i]) * float(gate[size_t(h) * d + i]);
        v = warp_sum(v);
        if (!lane)
            logits[h] = v;
    }
    __syncthreads();
    if (threadIdx.x)
        return;
    uint64_t used = 0;
    for (int j = 0; j < 8; ++j) {
        int best = -1;
        for (int h = 0; h < 64; ++h) {
            if (!(used & (uint64_t(1) << h)) &&
                (best < 0 || logits[h] + bias[h] > logits[best] + bias[best]))
                best = h;
        }
        ids[size_t(t) * 8 + j] = best;
        selected[size_t(t) * 8 + j] = logits[best] * weights[size_t(t) * 64 + best];
        used |= uint64_t(1) << best;
    }
}

KERNEL m3tis_ernie55_indexer_score(const bf *q, const bf *cache, const float *weights,
                                   const int *head_ids, const int *pos, float *scores, int capacity,
                                   int topk, int window, const bf *prefix, int prefix_rows) {
    int t = blockIdx.x, lane = threadIdx.x % 32;
    size_t j = (size_t(blockIdx.z) * gridDim.y + blockIdx.y) * 8 + threadIdx.x / 32;
    int history = min(max(pos[t], -1), capacity - 1) + 1 - window;
    if (history <= topk || j >= size_t(history))
        return;
    float key[4];
    for (int i = 0; i < 4; ++i)
        key[i] = cache_row<128>(prefix, cache, prefix_rows, int(j))[32 * i + lane];
    int heads = head_ids ? 8 : 64;
    float score = 0;
    for (int i = 0; i < heads; ++i) {
        int h = head_ids ? head_ids[size_t(t) * heads + i] : i;
        if (unsigned(h) >= 64)
            continue;
        const bf *query = q + (size_t(t) * 64 + h) * 128 + lane;
        float dot = 0;
        for (int k = 0; k < 4; ++k)
            dot += float(query[k * 32]) * key[k];
        score += weights[size_t(t) * heads + i] * fmaxf(warp_sum(dot), 0.f);
    }
    if (!lane)
        scores[size_t(t) * capacity + j] = score * (0.08838834764831844f / 8);
}

// The low 32 bits make smaller positions win equal scores, including signed zero.
static __device__ uint64_t rank_key(float value, int j) {
    unsigned b = value == 0 ? 0 : __float_as_uint(value);
    unsigned ordered = b ^ ((b >> 31) ? 0xffffffffu : 0x80000000u);
    return (uint64_t(ordered) << 32) | ~unsigned(j);
}

KERNEL m3tis_ernie55_indexer_score_topk(const float *scores, const int *pos, int *indices, int *lens,
                                        int capacity, int topk, int window) {
    int t = blockIdx.x, tid = threadIdx.x;
    int length = min(max(pos[t], -1), capacity - 1) + 1, history = max(length - window, 0);
    indices += size_t(t) * (topk + window);
    int count = min(topk, history) + length - history;
    if (!tid)
        lens[t] = count;
    if (history <= topk) {
        for (int j = tid; j < topk + window; j += 256)
            indices[j] = j < length ? j : -1;
        return;
    }
    scores += size_t(t) * capacity;
    __shared__ unsigned bins[256];
    __shared__ uint64_t cutoff, chosen[2048];
    __shared__ int rank, filled;
    if (!tid) {
        cutoff = 0;
        rank = topk;
        filled = 0;
    }
    __syncthreads();
    uint64_t mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        bins[tid] = 0;
        __syncthreads();
        for (int j = tid; j < history; j += 256) {
            uint64_t key = rank_key(scores[j], j);
            if ((key & mask) == cutoff)
                atomicAdd(&bins[(key >> shift) & 255], 1u);
        }
        __syncthreads();
        if (!tid)
            for (int digit = 255; digit >= 0; --digit) {
                if (rank <= int(bins[digit])) {
                    cutoff |= uint64_t(digit) << shift;
                    break;
                }
                rank -= bins[digit];
            }
        mask |= uint64_t(255) << shift;
        __syncthreads();
    }
    for (int j = tid; j < history; j += 256) {
        uint64_t key = rank_key(scores[j], j);
        if (key >= cutoff)
            chosen[atomicAdd(&filled, 1)] = key;
    }
    __syncthreads();
    uint64_t keys[8];
    for (int i = 0; i < 8; ++i)
        keys[i] = 8 * tid + i < topk ? chosen[8 * tid + i] : 0;
    using Sort = cub::BlockRadixSort<uint64_t, 256, 8>;
    __shared__ typename Sort::TempStorage temp;
    Sort(temp).SortDescending(keys);
    for (int i = 0; i < 8 && 8 * tid + i < topk; ++i)
        indices[8 * tid + i] = int(~unsigned(keys[i]));
    for (int i = tid; i < window; i += 256)
        indices[topk + i] = history + i;
}

KERNEL m3tis_ernie55_split_router(const float *logits, const float *bias, const float *scale,
                                  int *ids, float *weights, int *ranks, int experts, int topk) {
    int t = blockIdx.x;
    __shared__ float scores[512], keys[512];
    __shared__ bool live[512], selected[512];
    __shared__ int order[512];
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        const float *row = logits + size_t(t) * 2 * experts;
        float b = bias[e];
        live[e] = isfinite(b);
        scores[e] = live[e] ? (sigmoid(row[e]) + sigmoid(row[experts + e])) : 0.f;
        keys[e] = live[e] ? (scores[e] + b) : -CUDART_INF_F;
        selected[e] = false;
    }
    __syncthreads();
    // Match the upstream unsorted routing slots: above-cutoff ids, then tied ids.
    if (!threadIdx.x) {
        ids += size_t(t) * topk;
        weights += size_t(t) * topk;
        float total = 0, cutoff = 0;
        for (int j = 0; j < topk; ++j) {
            int best = -1;
            for (int e = 0; e < experts; ++e)
                if (live[e] && !selected[e] && (best < 0 || keys[e] > keys[best]))
                    best = e;
            cutoff = keys[best];
            selected[best] = true;
            if (ranks) order[best] = j;
            total += scores[best];
        }
        int j = 0;
        for (int group = 0; group < 2; ++group)
            for (int e = 0; e < experts; ++e) {
                if (selected[e] && ((keys[e] == cutoff) == bool(group))) {
                    if (ranks) ranks[size_t(t) * topk + j] = order[e];
                    ids[j] = e;
                    weights[j++] = scores[e] / fmaxf(total, 1e-20f) * scale[e];
                }
            }
    }
}

KERNEL m3tis_ernie55_multimax_f32(float *x, const float *r, const float *coeff, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || x[i] == -CUDART_INF_F)
        return;
    float v = x[i], a = fmaxf(0, r[0] - v), b = fmaxf(0, v - r[1]);
    float c = fmaxf(0, r[2] - v), d = fmaxf(0, v - r[3]);
    // model.py explicitly disables contraction to preserve eager PyTorch FP32 rounding.
    float y = __fadd_rn(v, __fmul_rn(coeff[0], a));
    y = __fadd_rn(y, __fmul_rn(coeff[1], b));
    y = __fadd_rn(y, __fmul_rn(coeff[2], __fmul_rn(c, c)));
    x[i] = __fadd_rn(y, __fmul_rn(coeff[3], __fmul_rn(d, d)));
}

// wo_a BF16 grouped projection, bgr,gdr -> bgd.
KERNEL m3tis_ernie55_grouped_o_proj(const bf *x, const bf *w, bf *out, int groups, int width,
                                    int rank) {
    int token = blockIdx.x, group = blockIdx.z, row = blockIdx.y * 4 + threadIdx.x / 32;
    if (row >= rank)
        return;
    float dot = 0;
    for (int i = threadIdx.x % 32; i < width; i += 32)
        dot += float(x[(size_t(token) * groups + group) * width + i]) *
               float(w[(size_t(group) * rank + row) * width + i]);
    dot = warp_sum(dot);
    if (threadIdx.x % 32 == 0)
        out[(size_t(token) * groups + group) * rank + row] = dot;
}
