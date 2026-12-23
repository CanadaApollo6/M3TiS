#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace dsa_tc {
using bf = __nv_bfloat16;

// ERNIE tensor slices allow arbitrary element offsets.
static __device__ __forceinline__ uint4 load8(const bf *p) {
    if (!(uintptr_t(p) & 15))
        return *reinterpret_cast<const uint4 *>(p);
    uint4 out;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        reinterpret_cast<bf *>(&out)[i] = p[i];
    return out;
}

static __device__ __forceinline__ void mma(float *c, unsigned a, unsigned b, unsigned d, unsigned e,
                                           unsigned x, unsigned y) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a), "r"(b), "r"(d), "r"(e), "r"(x), "r"(y));
}
static __device__ __forceinline__ void mma32(float *c, uint4 a, uint4 b, uint4 x) {
    mma(c, a.x, b.x, a.y, b.y, x.x, x.y);
    mma(c, a.z, b.z, a.w, b.w, x.z, x.w);
}

static __device__ const bf *key(const bf *prefix, const bf *suffix, int split, int j) {
    return j < split ? prefix + size_t(j) * 128 : suffix + size_t(j - split) * 128;
}

// Each quad holds two keys. A bit in live[b] identifies an active query.
// ids maps compact slots back to absolute positions for sparse reranking.
template <bool Ernie>
static __device__ __forceinline__ void
index(const bf *q, const bf *keys, const void *weight, const int *head_ids, const int *pos,
      const uint8_t *mask, float *scores, int heads, int width, int ratio, int rows, int topk,
      int window, const bf *prefix, int split, const int *ids, int limit) {
    const int r0 = blockIdx.x * 4, nr = min(4, rows - r0);
    const unsigned tile = (blockIdx.z * gridDim.y + blockIdx.y) * 64 + threadIdx.x / 32 * 16;
    if (tile >= unsigned(limit))
        return;
    const int base = int(tile);
    const int g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
    unsigned live[2] = {};
    uint4 k[2][4] = {};
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        int slot = base + g + 8 * b;
        if (slot >= limit)
            continue;
        int j = ids ? ids[slot] : slot;
#pragma unroll
        for (int dr = 0; dr < 4; ++dr) {
            if (dr >= nr)
                break;
            int r = r0 + dr, p = pos[r];
            int len = Ernie
                          ? min(max(p, -1), width - 1) + 1 - window
                          : int(p < 0 ? 0u : min((unsigned(p) + 1) / unsigned(ratio), unsigned(width)));
            if ((!Ernie || len > topk) && j < len && (!mask || mask[size_t(r) * width + j]))
                live[b] |= 1u << dr;
        }
        if (live[b]) {
            const bf *src = key(prefix, keys, split, j);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                k[b][i] = load8(src + 32 * i + 8 * t);
        }
    }
#pragma unroll 1
    for (int dr = 0; dr < nr; ++dr) {
        int r = r0 + dr;
        unsigned bit = 1u << dr;
        float sum[2] = {};
        if (__any_sync(0xffffffff, (live[0] | live[1]) & bit)) {
            for (int h = 0; h < heads; h += 8) {
                size_t w = size_t(r) * heads + h;
                int head = head_ids ? head_ids[w + g] : h + g;
                float acc[4] = {};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint4 x = {};
                    if (unsigned(head) < 64)
                        x = load8(q + (size_t(r) * (Ernie ? 64 : heads) + head) * 128 + 32 * i + 8 * t);
                    mma32(acc, k[0][i], k[1][i], x);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    size_t wi = w + 2 * t + i % 2;
                    if (!head_ids || unsigned(head_ids[wi]) < 64) {
                        float a = Ernie ? static_cast<const float *>(weight)[wi]
                                        : float(static_cast<const bf *>(weight)[wi]);
                        sum[i / 2] += fmaxf(acc[i], 0.f) * a;
                    }
                }
            }
        } else if (Ernie && !ids) {
            continue;
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int slot = base + g + 8 * b;
            float v = sum[b];
            v += __shfl_xor_sync(0xffffffff, v, 1);
            v += __shfl_xor_sync(0xffffffff, v, 2);
            v *= Ernie ? (0.08838834764831844f / 8) : rsqrtf(128.f * heads);
            if (!t && slot < limit && (!Ernie || ids || (live[b] & bit)))
                scores[size_t(r) * width + slot] = (live[b] & bit) ? v : -CUDART_INF_F;
        }
    }
}

// Keep the original GLM operand order and reduction tree. All four warps
// participate in staging each row, including warps beyond a partial tile.
static __device__ __forceinline__ void glm(const bf *qi, const bf *w_raw, const bf *pk_cache,
                                           float *scores, int pos, int np_stride, int pk_cap,
                                           float qscale, float wscale, int rows, const int *ids,
                                           int limit) {
    const int r0 = blockIdx.x * 4, nr = min(4, rows - r0);
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const unsigned tile = (blockIdx.z * gridDim.y + blockIdx.y) * 32;
    if (tile >= unsigned(limit))
        return;
    const int p_blk = int(tile);
    const int p0 = p_blk + (tid >> 5) * 8;
    const int slot = p0 + g;
    const int j = ids && slot < limit ? ids[slot] : slot;
    uint2 key_words[8] = {};
    if (slot < limit && j < (pos + r0 + nr) / 4) {
        const bf *pk = pk_cache + size_t(j % pk_cap) * 128;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t *p = reinterpret_cast<const uint32_t *>(pk + ks * 16 + 2 * t);
            key_words[ks] = make_uint2(__ldg(p), __ldg(p + 4));
        }
    }
    __shared__ __align__(16) bf sh_q[32][136];
    __shared__ float sh_w[32];
#pragma unroll 1
    for (int dr = 0; dr < nr; ++dr) {
        const int r = r0 + dr, npool = (pos + r + 1) / 4;
        if (p_blk >= npool && !ids) {
            if (tid < 32 && p_blk + tid < limit)
                scores[size_t(r) * np_stride + p_blk + tid] = -CUDART_INF_F;
            continue;
        }
        __syncthreads();
        const int lq_c = (tid & 15) * 8; // 0, 8, ..., 120
        const int lq_h0 = tid >> 4;      // 0..7
        const __nv_bfloat16 *qrow = qi + (size_t)r * 32 * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int hh = i * 8 + lq_h0;
            *reinterpret_cast<uint4 *>(&sh_q[hh][lq_c]) =
                *reinterpret_cast<const uint4 *>(qrow + (size_t)hh * 128 + lq_c);
        }
        if (tid < 32) {
            sh_w[tid] = float(w_raw[(size_t)r * 32 + tid]) * wscale;
        }
        __syncthreads();

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // heads 0..15
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // heads 16..31

#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k0 = ks * 16 + 2 * t;
            const uint32_t b0 = key_words[ks].x, b1 = key_words[ks].y;
            const uint32_t a00 = *reinterpret_cast<const uint32_t *>(&sh_q[g][k0]);
            const uint32_t a01 = *reinterpret_cast<const uint32_t *>(&sh_q[g + 8][k0]);
            const uint32_t a02 = *reinterpret_cast<const uint32_t *>(&sh_q[g][k0 + 8]);
            const uint32_t a03 = *reinterpret_cast<const uint32_t *>(&sh_q[g + 8][k0 + 8]);
            mma(acc0, a00, a01, a02, a03, b0, b1);

            const uint32_t a10 = *reinterpret_cast<const uint32_t *>(&sh_q[16 + g][k0]);
            const uint32_t a11 = *reinterpret_cast<const uint32_t *>(&sh_q[24 + g][k0]);
            const uint32_t a12 = *reinterpret_cast<const uint32_t *>(&sh_q[16 + g][k0 + 8]);
            const uint32_t a13 = *reinterpret_cast<const uint32_t *>(&sh_q[24 + g][k0 + 8]);
            mma(acc1, a10, a11, a12, a13, b0, b1);
        }

        const float w0 = sh_w[g];
        const float w1 = sh_w[g + 8];
        const float w2 = sh_w[16 + g];
        const float w3 = sh_w[24 + g];
        float s_even =
            fmaf(w0, fmaxf(acc0[0] * qscale, 0.0f),
                 fmaf(w1, fmaxf(acc0[2] * qscale, 0.0f),
                      fmaf(w2, fmaxf(acc1[0] * qscale, 0.0f), w3 * fmaxf(acc1[2] * qscale, 0.0f))));
        float s_odd =
            fmaf(w0, fmaxf(acc0[1] * qscale, 0.0f),
                 fmaf(w1, fmaxf(acc0[3] * qscale, 0.0f),
                      fmaf(w2, fmaxf(acc1[1] * qscale, 0.0f), w3 * fmaxf(acc1[3] * qscale, 0.0f))));

        s_even += __shfl_xor_sync(0xffffffffu, s_even, 16);
        s_even += __shfl_xor_sync(0xffffffffu, s_even, 8);
        s_even += __shfl_xor_sync(0xffffffffu, s_even, 4);
        s_odd += __shfl_xor_sync(0xffffffffu, s_odd, 16);
        s_odd += __shfl_xor_sync(0xffffffffu, s_odd, 8);
        s_odd += __shfl_xor_sync(0xffffffffu, s_odd, 4);

        if (!g) {
            for (int i = 0; i < 2; ++i) {
                int p = p0 + 2 * t + i;
                if (p < limit)
                    scores[size_t(r) * np_stride + p] =
                        (ids ? ids[p] : p) < npool ? (i ? s_odd : s_even) : -CUDART_INF_F;
            }
        }
    }
}
} // namespace dsa_tc
