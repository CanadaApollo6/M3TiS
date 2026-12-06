// Clean-room M3TiS sm_86 Runtime-Parameterized DFlash v1 & DFlash2 Drafter Kernels
// (algorithm after z-lab/dflash, MIT).
// Supports arbitrary hidden_size D (2048 / 3072 / 4096), QH=32, KVH=8, HD=128,
// block_size M (8 / 16), per-layer sliding or full window, double-precision RoPE (theta=1e7),
// optional DFlash2 dynamic 2-tap grouped conv, and top-16 extraction up to 262,144 vocab.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace m3tis_dfg {

constexpr int HD = 128;
constexpr int CH = 16;
constexpr int CHUNK_COLS = 4096;
constexpr int TOP = 16;

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 tobf(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Qwen3 per-head RMSNorm (NO +1.0) + rotate-half RoPE (double-precision angle for theta=1e7).
__device__ __forceinline__ void norm_rope_hd128(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float eps,
    int64_t pos,
    float theta,
    __nv_bfloat16* out,
    float* red
) {
    const int d = threadIdx.x; // 0..63
    const float a = bf(x[d]);
    const float b = bf(x[d + 64]);
    float s = warp_sum(a * a + b * b);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    const float rinv = rsqrtf((red[0] + red[1]) * (1.0f / 128.0f) + eps);
    __syncthreads();

    const float na = bf(tobf(bf(w[d]) * bf(tobf(a * rinv))));
    const float nb = bf(tobf(bf(w[d + 64]) * bf(tobf(b * rinv))));
    const float inv_freq = exp2f(-2.0f * (float)d * (1.0f / 128.0f) * log2f(theta));
    double ang = (double)pos * (double)inv_freq;
    ang -= floor(ang * 0.15915494309189533577) * 6.2831853071795864769;
    float sn, c;
    sincosf((float)ang, &sn, &c);
    out[d] = tobf(na * c - nb * sn);
    out[d + 64] = tobf(nb * c + na * sn);
}

__device__ __forceinline__ bool better(float a, int32_t ia, float b, int32_t ib) {
    return a > b || (a == b && ia < ib);
}

__device__ void take_best(
    float* sv,
    int32_t* si,
    int n,
    float* rv,
    int32_t* ri,
    float* outv,
    int32_t* outi
) {
    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;
    int32_t bs = -1;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        if (better(sv[j], si[j], bv, bi)) {
            bv = sv[j];
            bi = si[j];
            bs = j;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        const int32_t os = __shfl_xor_sync(0xffffffffu, bs, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
            bs = os;
        }
    }
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        rv[w] = bv;
        ri[w] = bi;
        ri[8 + w] = bs;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = 0;
        for (int k = 1; k < (int)(blockDim.x >> 5); ++k) {
            if (better(rv[k], ri[k], rv[best], ri[best])) best = k;
        }
        *outv = rv[best];
        *outi = ri[best];
        if (ri[8 + best] >= 0) sv[ri[8 + best]] = -INFINITY;
    }
    __syncthreads();
}

} // namespace m3tis_dfg

extern "C" {

// Standard Qwen3 RMSNorm (NO +1.0!): out[r, i] = bf16(bf16(x[r, i] * rinv) * w[i]).
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void m3tis_dfg_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t dim,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[8];

    const __nv_bfloat16* xr = x + (size_t)r * dim;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = m3tis_dfg::bf(xr[i]);
        sq = fmaf(v, v, sq);
    }
    sq = m3tis_dfg::warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_dfg::warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    __nv_bfloat16* dst = out + (size_t)r * dim;
    for (int i = tid; i < dim; i += 256) {
        const float n = m3tis_dfg::bf(m3tis_dfg::tobf(m3tis_dfg::bf(xr[i]) * inv));
        dst[i] = m3tis_dfg::tobf(n * m3tis_dfg::bf(w[i]));
    }
}

// Elementwise BF16 residual add: dst[i] = bf16(dst[i] + src[i]).
__global__ void m3tis_dfg_add_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int64_t n
) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        dst[i] = m3tis_dfg::tobf(m3tis_dfg::bf(dst[i]) + m3tis_dfg::bf(src[i]));
    }
}

// Ingest N context rows' K and V into layer's ring buffer at slots `(pos0 + r) % ring_cap`.
// Launch: grid(N, kvh, 1), block(64, 1, 1)
__global__ void m3tis_dfg_ctx_kv(
    const __nv_bfloat16* __restrict__ k_in, // [N, kv_stride] (first kvh*128 = K)
    const __nv_bfloat16* __restrict__ v_in, // [N, kv_stride] (first kvh*128 = V)
    const __nv_bfloat16* __restrict__ kn,   // [128]
    __nv_bfloat16* __restrict__ ring_k,     // [ring_cap, kvh * 128]
    __nv_bfloat16* __restrict__ ring_v,     // [ring_cap, kvh * 128]
    int32_t kvh,
    int32_t ring_cap,
    int64_t pos0,
    float eps,
    float theta,
    int32_t kv_stride,
    const int64_t* __restrict__ ctrl_ptr
) {
    __shared__ float red[2];
    const int r = blockIdx.x;
    const int kh = blockIdx.y;
    const int kvw = kvh * 128;
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];
    const int64_t p = pos0 + r;
    const int slot = (int)(p % ring_cap);

    m3tis_dfg::norm_rope_hd128(
        k_in + (size_t)r * (size_t)kv_stride + kh * 128,
        kn,
        eps,
        p,
        theta,
        ring_k + (size_t)slot * kvw + kh * 128,
        red
    );
    const __nv_bfloat16* vi = v_in + (size_t)r * (size_t)kv_stride + kh * 128;
    __nv_bfloat16* vo = ring_v + (size_t)slot * kvw + kh * 128;
    vo[threadIdx.x] = vi[threadIdx.x];
    vo[threadIdx.x + 64] = vi[threadIdx.x + 64];
}

// Per-head Q/K norm + RoPE for block rows [0..M) at positions pos0 + r.
// Launch: grid(M, qh + kvh, 1), block(64, 1, 1)
__global__ void m3tis_dfg_block_qk_rope(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    int32_t qh,
    int32_t kvh,
    int64_t pos0,
    float eps,
    float theta,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    int32_t q_in_stride,
    int32_t k_in_stride,
    const int64_t* __restrict__ ctrl_ptr
) {
    __shared__ float red[2];
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];
    const int64_t p = pos0 + r;
    const int qw = qh * 128;
    const int kvw = kvh * 128;
    if (h < qh) {
        m3tis_dfg::norm_rope_hd128(
            q_in + (size_t)r * (size_t)q_in_stride + h * 128,
            qn,
            eps,
            p,
            theta,
            q_out + (size_t)r * qw + h * 128,
            red
        );
    } else {
        const int kh = h - qh;
        m3tis_dfg::norm_rope_hd128(
            k_in + (size_t)r * (size_t)k_in_stride + kh * 128,
            kn,
            eps,
            p,
            theta,
            k_out + (size_t)r * kvw + kh * 128,
            red
        );
    }
}

// DFlash2 runtime-parameterized 2-tap dynamic causal grouped conv:
//   y[t, c] = (base[0, c] + dyn[t, which, 0, c/group]) * z[t, c]
//           + (t > 0 ? (base[1, c] + dyn[t, which, 1, c/group]) * z[t-1, c] : 0)
// Launch: grid(M, (D + 255) / 256, 1), block(256, 1, 1)
__global__ void m3tis_dfg_conv(
    const __nv_bfloat16* __restrict__ z,    // [M, D]
    const __nv_bfloat16* __restrict__ dyn,  // [M, 4 * groups]
    int32_t which,                          // 0 = pre, 1 = post
    const __nv_bfloat16* __restrict__ base, // [2, D]
    __nv_bfloat16* __restrict__ out,        // [M, D]
    int32_t D,
    int32_t group_size,
    int32_t block_size,
    int32_t add
) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (c >= D) return;
    const int groups = D / group_size;
    const int t = r % block_size;
    const int g = c / group_size;
    const __nv_bfloat16* dr = dyn + (size_t)r * (4 * groups) + (size_t)which * (2 * groups);
    float y = (m3tis_dfg::bf(base[c]) + m3tis_dfg::bf(dr[g])) * m3tis_dfg::bf(z[(size_t)r * D + c]);
    if (t > 0) {
        y += (m3tis_dfg::bf(base[D + c]) + m3tis_dfg::bf(dr[groups + g]))
           * m3tis_dfg::bf(z[(size_t)(r - 1) * D + c]);
    }
    __nv_bfloat16* o = out + (size_t)r * D + c;
    *o = add ? m3tis_dfg::tobf(m3tis_dfg::bf(*o) + m3tis_dfg::bf(m3tis_dfg::tobf(y))) : m3tis_dfg::tobf(y);
}

// Chunked GQA sliding/full-window + causal/bidirectional block attention (Part 1).
// Supports arbitrary M (block_size <= 16), arbitrary QH/KVH (any GQA ratio via 4-head tiles), HD=128, CH=16.
// If `sliding_win > 0`, clamps context lookback to `p - (sliding_win - 1)`; if `0`, attends full cached range `[from_pos..start_pos)`.
// Launch: grid(kvh * ceil((qh/kvh)/4), CH=16, (M + 7) / 8), block(256, 1, 1)  (8 warps handle 8 block rows)
__global__ void __launch_bounds__(256) m3tis_dfg_attn_part(
    const __nv_bfloat16* __restrict__ q,      // [M, qh, 128]
    const __nv_bfloat16* __restrict__ kb,     // [M, kvh, 128]
    const __nv_bfloat16* __restrict__ vb,     // [M, kvh, 128]
    const __nv_bfloat16* __restrict__ ring_k, // [ring_cap, kvh, 128]
    const __nv_bfloat16* __restrict__ ring_v, // [ring_cap, kvh, 128]
    int32_t M,
    int32_t qh,
    int32_t kvh,
    int32_t ring_cap,
    int32_t sliding_win,
    int32_t is_causal,
    int64_t start_pos,
    int64_t from_pos,
    float scale,
    float* __restrict__ pm,                   // [M, qh, CH]
    float* __restrict__ pl,                   // [M, qh, CH]
    float* __restrict__ pacc,                 // [M, qh, CH, 128]
    int32_t vb_stride,
    const int64_t* __restrict__ ctrl_ptr
) {
    const int gqa = qh / kvh;
    const int gqa_tiles = (gqa + 3) / 4;
    const int kh = blockIdx.x / gqa_tiles;
    const int h0 = (blockIdx.x % gqa_tiles) * 4;
    const int c = blockIdx.y;
    const int j = blockIdx.z * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (j >= M) return;
    if (ctrl_ptr != nullptr) {
        start_pos = ctrl_ptr[0];
        from_pos = ctrl_ptr[1];
    }

    const int qw = qh * 128;
    const int kvw = kvh * 128;

    const int64_t p = start_pos + j;
    int64_t lo = from_pos;
    if (sliding_win > 0) {
        const int64_t wlo = p - (int64_t)(sliding_win - 1);
        if (wlo > lo) lo = wlo;
    }
    // Never read past ring_cap slots behind start_pos
    const int64_t rlo = start_pos - (int64_t)ring_cap;
    if (rlo > lo) lo = rlo;
    if (lo < 0) lo = 0;

    const int64_t n_ctx = (start_pos > lo) ? (start_pos - lo) : 0;
    const int64_t n_blk = is_causal ? (int64_t)(j + 1) : (int64_t)M;
    const int64_t T = n_ctx + n_blk;
    const int64_t L = (T + m3tis_dfg::CH - 1) / m3tis_dfg::CH;
    const int64_t n0 = (int64_t)c * L;
    const int64_t n1 = (n0 + L < T) ? (n0 + L) : T;

    float qv[4][4], m[4], l[4], acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h0 + h < gqa) {
            const __nv_bfloat16* qh_ptr = q + (size_t)j * qw + (kh * gqa + h0 + h) * 128 + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) qv[h][i] = m3tis_dfg::bf(qh_ptr[i]) * scale;
        }
        m[h] = -INFINITY;
        l[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;
    }

    for (int64_t n = n0; n < n1; ++n) {
        const __nv_bfloat16 *kr, *vr;
        if (n < n_ctx) {
            const int slot = (int)((lo + n) % ring_cap);
            kr = ring_k + (size_t)slot * kvw + kh * 128 + lane * 4;
            vr = ring_v + (size_t)slot * kvw + kh * 128 + lane * 4;
        } else {
            const int64_t rb = n - n_ctx;
            kr = kb + (size_t)rb * kvw + kh * 128 + lane * 4;
            vr = vb + (size_t)rb * (size_t)vb_stride + kh * 128 + lane * 4;
        }
        const uint2 k_u2 = *reinterpret_cast<const uint2*>(kr);
        const uint2 v_u2 = *reinterpret_cast<const uint2*>(vr);
        const __nv_bfloat162* k_b2 = reinterpret_cast<const __nv_bfloat162*>(&k_u2);
        const __nv_bfloat162* v_b2 = reinterpret_cast<const __nv_bfloat162*>(&v_u2);
        const float2 kf0 = __bfloat1622float2(k_b2[0]);
        const float2 kf1 = __bfloat1622float2(k_b2[1]);
        const float2 vf0 = __bfloat1622float2(v_b2[0]);
        const float2 vf1 = __bfloat1622float2(v_b2[1]);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h0 + h >= gqa) break;
            float d = fmaf(qv[h][0], kf0.x, fmaf(qv[h][1], kf0.y, fmaf(qv[h][2], kf1.x, qv[h][3] * kf1.y)));
            d = m3tis_dfg::warp_sum(d);
            const float mn = fmaxf(m[h], d);
            const float corr = __expf(m[h] - mn);
            const float pe = __expf(d - mn);
            l[h] = l[h] * corr + pe;
            acc[h][0] = fmaf(pe, vf0.x, acc[h][0] * corr);
            acc[h][1] = fmaf(pe, vf0.y, acc[h][1] * corr);
            acc[h][2] = fmaf(pe, vf1.x, acc[h][2] * corr);
            acc[h][3] = fmaf(pe, vf1.y, acc[h][3] * corr);
            m[h] = mn;
        }
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h0 + h >= gqa) break;
        const size_t at = ((size_t)j * qh + kh * gqa + h0 + h) * m3tis_dfg::CH + c;
        float* pa = pacc + at * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) pa[i] = acc[h][i];
        if (lane == 0) {
            pm[at] = m[h];
            pl[at] = l[h];
        }
    }
}

// Merge CH=16 chunks into BF16 attention output [M, qh, 128].
// Launch: grid(M, qh, 1), block(128, 1, 1)
__global__ void m3tis_dfg_attn_merge(
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    const float* __restrict__ pacc,
    __nv_bfloat16* __restrict__ out,
    int32_t qh
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const size_t base = ((size_t)r * qh + h) * m3tis_dfg::CH;
    float m = -INFINITY;
    for (int c = 0; c < m3tis_dfg::CH; ++c) m = fmaxf(m, pm[base + c]);
    float l = 0.0f;
    float a = 0.0f;
    for (int c = 0; c < m3tis_dfg::CH; ++c) {
        const float ls = pl[base + c];
        if (ls > 0.0f) {
            const float w = __expf(pm[base + c] - m);
            l += ls * w;
            a += pacc[(base + c) * 128 + d] * w;
        }
    }
    const float val = (l > 0.0f) ? (a / l) : 0.0f;
    out[((size_t)r * qh + h) * 128 + d] = m3tis_dfg::tobf(val);
}

// Top-16 FP32 logits per chunk of 4096 vocab columns (supports vocab up to 262,144!).
// Launch: grid(rows, ceil(cols / 4096), 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dfg_top16_part_f32(
    const float* __restrict__ logits,
    int32_t cols,
    float* __restrict__ pv,
    int32_t* __restrict__ pi
) {
    __shared__ float sv[m3tis_dfg::CHUNK_COLS];
    __shared__ int32_t si[m3tis_dfg::CHUNK_COLS];
    __shared__ float rv[8];
    __shared__ int32_t ri[16];
    const int r = blockIdx.x;
    const int c0 = blockIdx.y * m3tis_dfg::CHUNK_COLS;
    const int n = min(m3tis_dfg::CHUNK_COLS, cols - c0);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = logits[(size_t)r * cols + c0 + j];
        si[j] = c0 + j;
    }
    __syncthreads();
    const size_t base = ((size_t)r * gridDim.y + blockIdx.y) * m3tis_dfg::TOP;
    for (int t = 0; t < m3tis_dfg::TOP; ++t) {
        m3tis_dfg::take_best(sv, si, n, rv, ri, pv + base + t, pi + base + t);
    }
}

// Merge per-chunk top-16 candidates into final top-16 (ids[rows, 16], vals[rows, 16]).
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dfg_top16_merge_f32(
    const float* __restrict__ pv,
    const int32_t* __restrict__ pi,
    int32_t chunks,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    __shared__ float sv[64 * m3tis_dfg::TOP];
    __shared__ int32_t si[64 * m3tis_dfg::TOP];
    __shared__ float rv[8];
    __shared__ int32_t ri[16];
    __shared__ float ov[m3tis_dfg::TOP];
    __shared__ int32_t oi[m3tis_dfg::TOP];
    const int r = blockIdx.x;
    const int n = chunks * m3tis_dfg::TOP;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = pv[(size_t)r * n + j];
        si[j] = pi[(size_t)r * n + j];
    }
    __syncthreads();
    for (int t = 0; t < m3tis_dfg::TOP; ++t) {
        m3tis_dfg::take_best(sv, si, n, rv, ri, ov + t, oi + t);
    }
    if (threadIdx.x < m3tis_dfg::TOP) {
        out_ids[(size_t)r * m3tis_dfg::TOP + threadIdx.x] = oi[threadIdx.x];
        out_vals[(size_t)r * m3tis_dfg::TOP + threadIdx.x] = ov[threadIdx.x];
    }
}

} // extern "C"
