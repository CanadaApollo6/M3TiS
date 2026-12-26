// Clean-room M3TiS sm_86 Dense Linear Kernels:
// - On-GPU BF16 -> Affine Q4 (group_size = 64) packer (4.5 bits/weight -> 4.4x VRAM savings!)
// - Warp-vectorized Q4 and BF16 GEMV/GEMM (supports rows = 1..2048, BF16 or FP32 output)
// - Clamped BF16 GLM-5.3 SwiGLU (limit = 10.0) and FP32/BF16 residual/slot helpers

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace m3tis_lin {

constexpr int Q4_GS = 64; // 64 weights = 8 uint32 words + (half scale, half zero)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float bf16r(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Element types of the typed runtime LoRA kernels. The codes match `LoraDtype` in m3tis-cuda.
template <int DT> struct LoraElem;
template <> struct LoraElem<0> {
    using T = float;
    static __device__ __forceinline__ float load(T v) { return v; }
    static __device__ __forceinline__ T store(float v) { return v; }
};
template <> struct LoraElem<1> {
    using T = __half;
    static __device__ __forceinline__ float load(T v) { return __half2float(v); }
    static __device__ __forceinline__ T store(float v) { return __float2half_rn(v); }
};
template <> struct LoraElem<2> {
    using T = __nv_bfloat16;
    static __device__ __forceinline__ float load(T v) { return __bfloat162float(v); }
    static __device__ __forceinline__ T store(float v) { return __float2bfloat16_rn(v); }
};

// One thread's share of `sum_k x[row, k] * A[r, k]` for up to four rows. Each row accumulates on
// its own in ascending k, so its result does not depend on how many rows are launched.
template <int XD, int FD>
__device__ __forceinline__ void lora_project_rows(
    const void* x, size_t x_stride, const void* A, int r, int K, int row0, int n_rows, int tid, float (&acc)[4]
) {
    using X = LoraElem<XD>;
    using F = LoraElem<FD>;
    const typename X::T* x0 = reinterpret_cast<const typename X::T*>(x) + (size_t)row0 * x_stride;
    const typename F::T* a_row = reinterpret_cast<const typename F::T*>(A) + (size_t)r * (size_t)K;
    for (int k = tid; k < K; k += 128) {
        const float av = F::load(a_row[k]);
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            if (ri < n_rows) {
                acc[ri] = fmaf(X::load(x0[(size_t)ri * x_stride + (size_t)k]), av, acc[ri]);
            }
        }
    }
}

template <int XD>
__device__ __forceinline__ void lora_project_rows_any(
    int factor_dtype, const void* x, size_t x_stride, const void* A, int r, int K, int row0, int n_rows, int tid,
    float (&acc)[4]
) {
    if (factor_dtype == 2) lora_project_rows<XD, 2>(x, x_stride, A, r, K, row0, n_rows, tid, acc);
    else if (factor_dtype == 1) lora_project_rows<XD, 1>(x, x_stride, A, r, K, row0, n_rows, tid, acc);
    else lora_project_rows<XD, 0>(x, x_stride, A, r, K, row0, n_rows, tid, acc);
}

// Adds column n of one 128-rank tile of `mid * B_t` for four rows, in ascending rank.
template <int FD>
__device__ __forceinline__ void lora_accum_tile(
    const float (&sh_mid)[4][128], const void* B_t, int r0, int r_lim, int N, int n, float (&acc)[4]
) {
    using F = LoraElem<FD>;
    const typename F::T* b = reinterpret_cast<const typename F::T*>(B_t) + (size_t)r0 * (size_t)N + (size_t)n;
    for (int dr = 0; dr < r_lim; ++dr) {
        const float bv = F::load(b[(size_t)dr * (size_t)N]);
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            acc[ri] = fmaf(sh_mid[ri][dr], bv, acc[ri]);
        }
    }
}

template <int YD>
__device__ __forceinline__ void lora_add_rows(
    void* y, size_t y_stride, int row0, int n_rows, int n, const float (&acc)[4]
) {
    using Y = LoraElem<YD>;
    typename Y::T* y0 = reinterpret_cast<typename Y::T*>(y) + (size_t)row0 * y_stride + (size_t)n;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        if (ri < n_rows) {
            typename Y::T* cell = y0 + (size_t)ri * y_stride;
            *cell = Y::store(Y::load(*cell) + acc[ri]);
        }
    }
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

// Single-instruction Ampere LOP3 `(a & b) | c` (truth table 0xEA).
__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// 0-ULP bit-exact PRMT + LOP3 4-nibble decode (`qlo[byte t]` & `qhi[byte t]` -> BF16x2 `b0, b1`).
// Avoids SHR + AND + XU-pipe I2FP.F32.U32 completely; `sel_b10 = 0x4400u | (t << 4) | (t + 4)`.
__device__ __forceinline__ void decode_q4_pair_to_bf16x2(
    uint32_t qlo,
    uint32_t qhi,
    uint32_t sel_b10,
    float sc,
    float zr,
    uint32_t& b0,
    uint32_t& b1
) {
    const uint32_t p = __byte_perm(qlo, qhi, sel_b10); // byte 1 = qlo[t], byte 0 = qhi[t]
    const float f0 = __uint_as_float(lop3_ea(p, 0x00000F00u, 0x47000000u)) - 32768.0f;
    const float f1 = __uint_as_float(lop3_ea(p, 0x0000F000u, 0x45000000u)) - 2048.0f;
    const float f2 = __uint_as_float(lop3_ea(p, 0x0000000Fu, 0x4B000000u)) - 8388608.0f;
    const float f3 = __uint_as_float(lop3_ea(p, 0x000000F0u, 0x49000000u)) - 524288.0f;
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(fmaf(f0, sc, zr), fmaf(f1, sc, zr));
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(fmaf(f2, sc, zr), fmaf(f3, sc, zr));
    b0 = *reinterpret_cast<const uint32_t*>(&h0);
    b1 = *reinterpret_cast<const uint32_t*>(&h1);
}

// 0-ULP bit-exact LOP3 8-nibble decode (only 1 shift for all 8 weights, zero I2FP.F32.U32).
__device__ __forceinline__ void decode_q4_x8(uint32_t q, float sc, float zr, float w[8]) {
    w[0] = fmaf(__uint_as_float(lop3_ea(q, 0x0000000Fu, 0x4B000000u)) - 8388608.0f, sc, zr);
    w[1] = fmaf(__uint_as_float(lop3_ea(q, 0x000000F0u, 0x49000000u)) - 524288.0f,  sc, zr);
    w[2] = fmaf(__uint_as_float(lop3_ea(q, 0x00000F00u, 0x47000000u)) - 32768.0f,   sc, zr);
    w[3] = fmaf(__uint_as_float(lop3_ea(q, 0x0000F000u, 0x45000000u)) - 2048.0f,    sc, zr);
    w[4] = fmaf(__uint_as_float(lop3_ea(q, 0x000F0000u, 0x43000000u)) - 128.0f,     sc, zr);
    const uint32_t qhi = q >> 20;
    w[5] = fmaf(__uint_as_float(lop3_ea(qhi, 0x0000000Fu, 0x4B000000u)) - 8388608.0f, sc, zr);
    w[6] = fmaf(__uint_as_float(lop3_ea(qhi, 0x000000F0u, 0x49000000u)) - 524288.0f,  sc, zr);
    w[7] = fmaf(__uint_as_float(lop3_ea(qhi, 0x00000F00u, 0x47000000u)) - 32768.0f,   sc, zr);
}

// 0-ULP bit-exact LOP3 3-bit pair decode from bits [2:0] and [5:3] (zero I2FP.F32.U32).
__device__ __forceinline__ __nv_bfloat162 decode_q3_pair_bf162(uint32_t w, float sc, float zr) {
    const float f0 = __uint_as_float(lop3_ea(w, 0x00000007u, 0x4B000000u)) - 8388608.0f;
    const float f1 = __uint_as_float(lop3_ea(w, 0x00000038u, 0x49800000u)) - 1048576.0f;
    return __floats2bfloat162_rn(fmaf(f0, sc, zr), fmaf(f1, sc, zr));
}

// 0-ULP bit-exact LOP3 10-weight Q3 word decode (1 shift for all 10 3-bit weights, zero I2FP).
__device__ __forceinline__ void decode_q3_word10(uint32_t w, float sc, float zr, float out[10]) {
    out[0] = fmaf(__uint_as_float(lop3_ea(w, 0x00000007u, 0x4B000000u)) - 8388608.0f, sc, zr);
    out[1] = fmaf(__uint_as_float(lop3_ea(w, 0x00000038u, 0x49800000u)) - 1048576.0f, sc, zr);
    out[2] = fmaf(__uint_as_float(lop3_ea(w, 0x000001C0u, 0x48000000u)) - 131072.0f,  sc, zr);
    out[3] = fmaf(__uint_as_float(lop3_ea(w, 0x00000E00u, 0x46800000u)) - 16384.0f,   sc, zr);
    out[4] = fmaf(__uint_as_float(lop3_ea(w, 0x00007000u, 0x45000000u)) - 2048.0f,    sc, zr);
    out[5] = fmaf(__uint_as_float(lop3_ea(w, 0x00038000u, 0x43800000u)) - 256.0f,     sc, zr);
    out[6] = fmaf(__uint_as_float(lop3_ea(w, 0x001C0000u, 0x42000000u)) - 32.0f,      sc, zr);
    const uint32_t whi = w >> 21;
    out[7] = fmaf(__uint_as_float(lop3_ea(whi, 0x00000007u, 0x4B000000u)) - 8388608.0f, sc, zr);
    out[8] = fmaf(__uint_as_float(lop3_ea(whi, 0x00000038u, 0x49800000u)) - 1048576.0f, sc, zr);
    out[9] = fmaf(__uint_as_float(lop3_ea(whi, 0x000001C0u, 0x48000000u)) - 131072.0f,  sc, zr);
}

// Branchless 0-ULP LOP3 decode of one 16-weight sub-half (sub=0: 0..15, sub=1: 16..31) of a 32-weight Q3 half.
__device__ __forceinline__ void decode_q3_sub16_to_bf16x2(
    uint32_t u0,
    uint32_t u1,
    uint32_t u2,
    int sub,
    int t,
    float sc,
    float zr,
    uint32_t& b0,
    uint32_t& b1
) {
    uint32_t wa, wc;
    if (sub == 0) {
        wa = u0 >> (t * 6);
        wc = (t == 0) ? (u0 >> 24) : (u1 >> ((t - 1) * 6));
    } else {
        const int sh_a1 = (t < 2) ? (18 + t * 6) : ((t - 2) * 6);
        wa = ((t < 2) ? u1 : u2) >> sh_a1;
        if (t < 3) {
            wc = u2 >> (12 + t * 6);
        } else {
            const uint32_t q30 = (u0 >> 30) | ((u1 >> 28) & 4u);
            const uint32_t q31 = (u1 >> 31) | ((u2 >> 29) & 6u);
            wc = q30 | (q31 << 3);
        }
    }
    const __nv_bfloat162 h0 = decode_q3_pair_bf162(wa, sc, zr);
    const __nv_bfloat162 h1 = decode_q3_pair_bf162(wc, sc, zr);
    b0 = *reinterpret_cast<const uint32_t*>(&h0);
    b1 = *reinterpret_cast<const uint32_t*>(&h1);
}

} // namespace m3tis_lin

extern "C" {

// Pack row-major BF16 weight matrix W[N, K] (K % 64 == 0) into affine 4-bit groups (gs = 64):
//   qdata : uint32_t [N, K / 8]  (each u32 holds 8 consecutive 4-bit unsigned codes [0..15])
//   scales: half2    [N, K / 64] (.x = scale = (max - min) / 15, .y = zero = min)
// Launch: grid(N, K / 64, 1), block(32, 1, 1) — 1 warp packs 1 group of 64 weights!
__global__ void m3tis_pack_bf16_to_q4(
    const __nv_bfloat16* __restrict__ w,
    uint32_t* __restrict__ qdata,
    half2* __restrict__ scales,
    int32_t N,
    int32_t K
) {
    const int row = blockIdx.x;
    const int grp = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= N) return;

    const int k_base = grp * 64 + lane * 2;
    const __nv_bfloat16* wp = w + (size_t)row * (size_t)K + k_base;
    float v0 = __bfloat162float(wp[0]);
    float v1 = __bfloat162float(wp[1]);

    float mn = fminf(v0, v1);
    float mx = fmaxf(v0, v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    float span = mx - mn;
    float scale = (span > 1e-12f) ? (span / 15.0f) : 0.0f;
    float inv_scale = (scale > 0.0f) ? (15.0f / span) : 0.0f;

    // Use rounded fp16 scale/zero when quantizing so dequant matches exact stored values!
    half h_scale = __float2half_rn(scale);
    half h_zero  = __float2half_rn(mn);
    float f_zero = __half2float(h_zero);
    float f_scale = __half2float(h_scale);
    float inv_q = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;

    int q0 = __float2int_rn(fminf(15.0f, fmaxf(0.0f, (v0 - f_zero) * inv_q)));
    int q1 = __float2int_rn(fminf(15.0f, fmaxf(0.0f, (v1 - f_zero) * inv_q)));
    if (inv_scale == 0.0f) { q0 = 0; q1 = 0; }
    uint32_t pair = (uint32_t)(q0 & 0xF) | ((uint32_t)(q1 & 0xF) << 4);

    // Pack 4 consecutive lanes (4 * 2 = 8 nibbles) into one uint32 word
    uint32_t p0 = __shfl_sync(0xffffffffu, pair, (lane & ~3) + 0);
    uint32_t p1 = __shfl_sync(0xffffffffu, pair, (lane & ~3) + 1);
    uint32_t p2 = __shfl_sync(0xffffffffu, pair, (lane & ~3) + 2);
    uint32_t p3 = __shfl_sync(0xffffffffu, pair, (lane & ~3) + 3);

    if ((lane & 3) == 0) {
        int word_idx = lane >> 2; // 0..7
        qdata[(size_t)row * (K / 8) + grp * 8 + word_idx] =
            p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
    if (lane == 0) {
        scales[(size_t)row * (K / 64) + grp] = __halves2half2(h_scale, h_zero);
    }
}

// One warp per 64-weight group. Match the affine FMA in GEMV before BF16 rounding.
__global__ void m3tis_dequant_q4_to_bf16(
    const uint32_t* qdata, const half2* scales, __nv_bfloat16* out, int32_t N, int32_t K
) {
    if (blockIdx.x >= N) return;
    const size_t g = (size_t)blockIdx.x * (K / 64) + blockIdx.y;
    const int lane = threadIdx.x;
    const half2 sz = scales[g];
    const uint32_t pair = qdata[g * 8 + lane / 4] >> ((lane % 4) * 8);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float code = (float)((pair >> (4 * i)) & 15u);
        out[g * 64 + lane * 2 + i] = __float2bfloat16_rn(fmaf(code, __low2float(sz), __high2float(sz)));
    }
}

__global__ void m3tis_dequant_q3_to_bf16(
    const uint32_t* qdata, const half2* scales, __nv_bfloat16* out, int32_t N, int32_t K
) {
    if (blockIdx.x >= N) return;
    const size_t g = (size_t)blockIdx.x * (K / 64) + blockIdx.y;
    const int lane = threadIdx.x;
    const half2 sz = scales[g];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t* w = qdata + g * 6 + i * 3;
        // The last two codes straddle the high bits of three words.
        uint32_t code;
        if (lane == 30) code = (w[0] >> 30) | ((w[1] >> 28) & 4u);
        else if (lane == 31) code = (w[1] >> 31) | ((w[2] >> 29) & 6u);
        else code = (w[lane / 10] >> (3 * (lane % 10))) & 7u;
        out[g * 64 + i * 32 + lane] = __float2bfloat16_rn(fmaf((float)code, __low2float(sz), __high2float(sz)));
    }
}

// Vectorized 128-bit Q4 GEMV/GEMM: Y[rows, N] = X[rows, K] @ W_q4[N, K]^T.
// Uses 128-bit uint4 loads (32 4-bit weights per lane = 1,024 weights/warp/iter) for near-peak HBM bandwidth!
// Launch: grid((N + 3) / 4, (rows + 3) / 4, 1), block(128, 1, 1) — 4 warps = 4 output rows/block.
// out_f32: 0 = write BF16, 1 = write FP32.
__global__ void __launch_bounds__(128) m3tis_linear_q4(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int r0 = blockIdx.y * 4;
    const int nr = min(4, rows - r0);
    if (nr <= 0) return;

    const int n_groups = K / 64;
    const uint32_t* qrow = qdata + (size_t)n * (size_t)(K / 8);
    const half2* srow = scales + (size_t)n * (size_t)n_groups;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Fast path for nr == 1 (serial decode): 16 groups (1,024 weights/warp/iter) via 128-bit uint4 loads!
    // Guard against unaligned activation pointers so misaligned callers fall cleanly to the scalar tail.
    const bool x_aligned16 = ((((uintptr_t)x) & 15u) == 0u) && ((x_stride & 7) == 0);
    int g0 = 0;
    if (nr == 1 && x_aligned16) {
        const __nv_bfloat16* xrow = x + (size_t)r0 * x_stride;
        float d = 0.0f;
        for (; g0 + 16 <= n_groups; g0 += 16) {
            const int g = g0 + (lane >> 1);
            const int half_g = lane & 1; // 0 -> weights 0..31, 1 -> weights 32..63
            const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(qrow + g * 8 + half_g * 4));
            const half2 sz = __ldg(srow + g);
            const float sc = __low2float(sz);
            const float zr = __high2float(sz);
            const int k_base = g * 64 + half_g * 32;
            const uint32_t qw[4] = {q4.x, q4.y, q4.z, q4.w};

#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float wv[8];
                m3tis_lin::decode_q4_x8(qw[w], sc, zr, wv);
                const uint4 xu = *reinterpret_cast<const uint4*>(xrow + k_base + w * 8);
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    d = fmaf(__bfloat162float(xh[j]), wv[j], d);
                }
            }
        }
        acc[0] = d;
    }
    // 4-group tail (256 weights/iter) — requires 16-byte aligned X rows for uint4 loads
    if (x_aligned16) {
        for (; g0 + 4 <= n_groups; g0 += 4) {
            const int g = g0 + (lane >> 3);
            const int w_in_g = lane & 7;
            const uint32_t q = __ldg(qrow + g * 8 + w_in_g);
            const half2 sz = __ldg(srow + g);
            const float sc = __low2float(sz);
            const float zr = __high2float(sz);
            const int k_off = g * 64 + w_in_g * 8;
            float wv[8];
            m3tis_lin::decode_q4_x8(q, sc, zr, wv);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < nr) {
                    const uint4 xu = *reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * x_stride + k_off);
                    const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
                    float d = acc[r];
#pragma unroll
                    for (int j = 0; j < 8; ++j) d = fmaf(__bfloat162float(xh[j]), wv[j], d);
                    acc[r] = d;
                }
            }
        }
    }
    // Single-group tail if (K / 64) % 4 != 0
    for (int g = g0; g < n_groups; ++g) {
        const half2 sz = __ldg(srow + g);
        const float sc = __low2float(sz);
        const float zr = __high2float(sz);
        const int w_in_g = lane >> 2;
        const int shift = (lane & 3) * 8;
        const uint32_t q = __ldg(qrow + g * 8 + w_in_g);
        const float w0 = fmaf((float)((q >> shift) & 0xFu), sc, zr);
        const float w1 = fmaf((float)((q >> (shift + 4)) & 0xFu), sc, zr);
        const int k_off = g * 64 + lane * 2;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < nr) {
                const __nv_bfloat16* xp = x + (size_t)(r0 + r) * x_stride + k_off;
                acc[r] = fmaf(__bfloat162float(xp[0]), w0, acc[r]);
                acc[r] = fmaf(__bfloat162float(xp[1]), w1, acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nr) {
            float s = m3tis_lin::warp_sum(acc[r]);
            if (lane == 0) {
                const size_t idx = (size_t)(r0 + r) * (size_t)out_stride + (size_t)n;
                if (out_f32) {
                    static_cast<float*>(out)[idx] = s;
                } else {
                    static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

// Milestone 8: Double-Buffered Register-Pipelined 4-Warp 16x64 Native BF16 Ampere sm_86 TC Q4 GEMM (`rows = 2..31`)!
// - K_STEP = 128 (2 groups/iter) + double-buffered sh_x[2][16][136] (8.5 KiB -> full occupancy, 1 __syncthreads()/iter!)
// - Software-pipelined q0/q1 + scale prefetch overlaps 300-cycle HBM latency directly behind 16 Tensor Core MMAs!
// - Zero-redundant coalesced 128-bit uint4 loads across t=0..3 + __shfl_sync broadcast; skips upper-half LDS when rows <= 8!
// Launch: grid((N + 63) / 64, (rows + 15) / 16, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_linear_q4_tc(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int n0 = blockIdx.x * 64 + warp * 16;
    const int r0 = blockIdx.y * 16;
    if (r0 >= rows) return;

    __shared__ __align__(16) __nv_bfloat16 sh_x[2][16][136]; // 8.5 KiB, stride 272B -> 0 bank conflicts!
    float acc[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };

    const int n_groups = K / 64;
    const int n_pairs = n_groups >> 1;
    const int n_row0 = n0 + g;
    const int n_row1 = n0 + 8 + g;
    const uint32_t* qrow0 = (n_row0 < N) ? (qdata + (size_t)n_row0 * (size_t)(K / 8)) : nullptr;
    const uint32_t* qrow1 = (n_row1 < N) ? (qdata + (size_t)n_row1 * (size_t)(K / 8)) : nullptr;
    const half2* srow0 = (n_row0 < N) ? (scales + (size_t)n_row0 * (size_t)n_groups) : nullptr;
    const half2* srow1 = (n_row1 < N) ? (scales + (size_t)n_row1 * (size_t)n_groups) : nullptr;

    const int lx_r = threadIdx.x >> 3;        // 0..15
    const int lx_c = (threadIdx.x & 7) << 3;  // 0, 8, ..., 56
    const uint32_t sel_b10 = 0x4400u | ((uint32_t)t << 4) | (uint32_t)(t + 4);
    const bool valid_x = (r0 + lx_r < rows);
    const bool has_hi = (r0 + 8 < rows);

    if (!valid_x) {
        *reinterpret_cast<uint4*>(&sh_x[0][lx_r][lx_c])      = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_x[0][lx_r][64 + lx_c]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_x[1][lx_r][lx_c])      = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_x[1][lx_r][64 + lx_c]) = make_uint4(0u, 0u, 0u, 0u);
    }

    if (n_pairs > 0) {
        // Prologue: stage 0 cp.async X + prefetch Q4 weights/scales; single __syncthreads() per gp iter!
        if (valid_x) {
            const __nv_bfloat16* xp = x + (size_t)(r0 + lx_r) * x_stride + lx_c;
            m3tis_lin::cp_async_ca_16(&sh_x[0][lx_r][lx_c], xp);
            m3tis_lin::cp_async_ca_16(&sh_x[0][lx_r][64 + lx_c], xp + 64);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        uint4 q0_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1_cur = make_uint4(0u, 0u, 0u, 0u);
        half2 s0a_cur = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        half2 s0b_cur = s0a_cur, s1a_cur = s0a_cur, s1b_cur = s0a_cur;
        if (qrow0) {
            q0_cur  = __ldg(reinterpret_cast<const uint4*>(qrow0 + t * 4));
            s0a_cur = __ldg(srow0);
            s0b_cur = __ldg(srow0 + 1);
        }
        if (qrow1) {
            q1_cur  = __ldg(reinterpret_cast<const uint4*>(qrow1 + t * 4));
            s1a_cur = __ldg(srow1);
            s1b_cur = __ldg(srow1 + 1);
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        for (int gp = 0; gp < n_pairs; ++gp) {
            const int cur = gp & 1;
            const int nxt = cur ^ 1;
            const uint4 q0 = q0_cur;
            const uint4 q1 = q1_cur;
            const half2 s0a = s0a_cur, s0b = s0b_cur;
            const half2 s1a = s1a_cur, s1b = s1b_cur;

            // Software-pipeline stage gp+1 cp.async X + global Q4 loads to overlap all 16 Tensor Core MMAs!
            if (gp + 1 < n_pairs) {
                const int gp1 = gp + 1;
                if (valid_x) {
                    const __nv_bfloat16* xp = x + (size_t)(r0 + lx_r) * x_stride + gp1 * 128 + lx_c;
                    m3tis_lin::cp_async_ca_16(&sh_x[nxt][lx_r][lx_c], xp);
                    m3tis_lin::cp_async_ca_16(&sh_x[nxt][lx_r][64 + lx_c], xp + 64);
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                if (qrow0) {
                    q0_cur  = __ldg(reinterpret_cast<const uint4*>(qrow0 + gp1 * 16 + t * 4));
                    s0a_cur = __ldg(srow0 + gp1 * 2);
                    s0b_cur = __ldg(srow0 + gp1 * 2 + 1);
                }
                if (qrow1) {
                    q1_cur  = __ldg(reinterpret_cast<const uint4*>(qrow1 + gp1 * 16 + t * 4));
                    s1a_cur = __ldg(srow1 + gp1 * 2);
                    s1b_cur = __ldg(srow1 + gp1 * 2 + 1);
                }
            }

#pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const float sc0 = __low2float(half_idx == 0 ? s0a : s0b);
                const float zr0 = __high2float(half_idx == 0 ? s0a : s0b);
                const float sc1 = __low2float(half_idx == 0 ? s1a : s1b);
                const float zr1 = __high2float(half_idx == 0 ? s1a : s1b);
#pragma unroll
                for (int ksub = 0; ksub < 4; ++ksub) {
                    const int ks = half_idx * 4 + ksub;
                    const int src_lane = (g << 2) | (ks >> 1);
                    const uint32_t q0lo = __shfl_sync(0xffffffffu, (ks & 1) ? q0.z : q0.x, src_lane);
                    const uint32_t q0hi = __shfl_sync(0xffffffffu, (ks & 1) ? q0.w : q0.y, src_lane);
                    const uint32_t q1lo = __shfl_sync(0xffffffffu, (ks & 1) ? q1.z : q1.x, src_lane);
                    const uint32_t q1hi = __shfl_sync(0xffffffffu, (ks & 1) ? q1.w : q1.y, src_lane);

                    const int k0 = ks * 16 + 2 * t;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur][g][k0]);
                    const uint32_t a1 = has_hi ? *reinterpret_cast<const uint32_t*>(&sh_x[cur][g + 8][k0]) : 0u;
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_x[cur][g][k0 + 8]);
                    const uint32_t a3 = has_hi ? *reinterpret_cast<const uint32_t*>(&sh_x[cur][g + 8][k0 + 8]) : 0u;
                    {
                        uint32_t b0, b1;
                        m3tis_lin::decode_q4_pair_to_bf16x2(q0lo, q0hi, sel_b10, sc0, zr0, b0, b1);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                    {
                        uint32_t b0, b1;
                        m3tis_lin::decode_q4_pair_to_bf16x2(q1lo, q1hi, sel_b10, sc1, zr1, b0, b1);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                }
            }
            if (gp + 1 < n_pairs) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        }
    }

    // Odd 64-element tail group if (K / 64) % 2 == 1
    if (n_groups & 1) {
        __syncthreads();
        const int grp = n_groups - 1;
        if (valid_x) {
            *reinterpret_cast<uint4*>(&sh_x[0][lx_r][lx_c]) = *reinterpret_cast<const uint4*>(
                x + (size_t)(r0 + lx_r) * x_stride + grp * 64 + lx_c
            );
        }
        __syncthreads();

        uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
        float sc0 = 0.0f, zr0 = 0.0f, sc1 = 0.0f, zr1 = 0.0f;
        if (qrow0) {
            if (t < 2) q0 = __ldg(reinterpret_cast<const uint4*>(qrow0 + grp * 8 + t * 4));
            const half2 sz0 = __ldg(srow0 + grp);
            sc0 = __low2float(sz0); zr0 = __high2float(sz0);
        }
        if (qrow1) {
            if (t < 2) q1 = __ldg(reinterpret_cast<const uint4*>(qrow1 + grp * 8 + t * 4));
            const half2 sz1 = __ldg(srow1 + grp);
            sc1 = __low2float(sz1); zr1 = __high2float(sz1);
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int src_lane = (g << 2) | (ks >> 1);
            const uint32_t q0lo = __shfl_sync(0xffffffffu, (ks & 1) ? q0.z : q0.x, src_lane);
            const uint32_t q0hi = __shfl_sync(0xffffffffu, (ks & 1) ? q0.w : q0.y, src_lane);
            const uint32_t q1lo = __shfl_sync(0xffffffffu, (ks & 1) ? q1.z : q1.x, src_lane);
            const uint32_t q1hi = __shfl_sync(0xffffffffu, (ks & 1) ? q1.w : q1.y, src_lane);
            const int k0 = ks * 16 + 2 * t;
            const uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(&sh_x[0][g][k0]),
                has_hi ? *reinterpret_cast<const uint32_t*>(&sh_x[0][g + 8][k0]) : 0u,
                *reinterpret_cast<const uint32_t*>(&sh_x[0][g][k0 + 8]),
                has_hi ? *reinterpret_cast<const uint32_t*>(&sh_x[0][g + 8][k0 + 8]) : 0u,
            };
            {
                uint32_t b0, b1;
                m3tis_lin::decode_q4_pair_to_bf16x2(q0lo, q0hi, sel_b10, sc0, zr0, b0, b1);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
                );
            }
            {
                uint32_t b0, b1;
                m3tis_lin::decode_q4_pair_to_bf16x2(q1lo, q1hi, sel_b10, sc1, zr1, b0, b1);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n0 + nt * 8 + 2 * t;
        const int col1 = col0 + 1;
        const int row0 = r0 + g;
        const int row1 = r0 + g + 8;
        if (row0 < rows) {
            if (col0 < N) {
                const size_t idx = (size_t)row0 * out_stride + col0;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][0];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][0]);
            }
            if (col1 < N) {
                const size_t idx = (size_t)row0 * out_stride + col1;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][1];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][1]);
            }
        }
        if (row1 < rows) {
            if (col0 < N) {
                const size_t idx = (size_t)row1 * out_stride + col0;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][2];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][2]);
            }
            if (col1 < N) {
                const size_t idx = (size_t)row1 * out_stride + col1;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][3];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][3]);
            }
        }
    }
}

// Coalesced Double-Buffered cp.async Swapped-Operand Ampere sm_86 BF16 Tensor Core Q4 GEMM (`rows = 1..8`, `K % 256 == 0`):
// - Cooperative 128-byte gap-free `cp.async.cg` weight loads (256B/row = 512 weights/chunk, L1-bypassed so streaming weights
//   never evict activations) + 32-byte coalesced scale loads (`cp.async.ca`) + L1-cached `X` staging (`cp.async.ca`).
// - 4 warps split each 512-K chunk into 4 disjoint 128-K slices (zero `__shfl_sync`!) and reduce in aliased SMEM at epilogue.
// - Handles `K % 512 == 256` (e.g. `K = 2304`, `6912`) via one coalesced 256-K tail stage across warps 0..1.
// - Swapped MMA operands: W[16, 16] on A, X[8, 16] on B -> 1 MMA per 16 output rows x 8 tokens, 550-750 GB/s on RTX 3090!
// Launch: grid((N + 15) / 16, 1, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_linear_q4_tc_m8(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int n0 = blockIdx.x * 16;

    __shared__ __align__(16) union {
        struct {
            uint32_t sh_q[2][16][64];        // 8 KiB: 2 stages x 16 rows x 256B (512 weights)
            half2    sh_s[2][16][8];         // 1 KiB: 2 stages x 16 rows x 8 groups
            __nv_bfloat16 sh_x[2][8][520];   // 16.64 KiB: 2 stages x 8 rows x 512 bf16 (+8 pad)
        } pipe;
        float sh_red[4][8][17];              // 2.18 KiB epilogue warp reduction
    } smem;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_chunks = K >> 9;     // K / 512
    const int n_groups = K >> 6;     // K / 64
    const int q_row_stride = K >> 3; // u32s per weight row

    // 16 rows x 8 threads/row: 8 consecutive lanes load 128 contiguous bytes (0..31 then 32..63) per row!
    const int qr = tid >> 3;       // 0..15
    const int qc = (tid & 7) << 2; // 0, 4, ..., 28 (u32 offset)
    const int q_n = n0 + qr;
    const uint32_t* q_ptr_row = (q_n < N) ? (qdata + (size_t)q_n * (size_t)q_row_stride) : nullptr;
    const half2*    s_ptr_row = (q_n < N) ? (scales + (size_t)q_n * (size_t)n_groups) : nullptr;

    // 8 rows x 16 threads/row: 4 iterations x 16 lanes x 16B = 1024B (512 bf16) per row
    const int xr_base = tid >> 4;        // 0..7
    const int xc_base = (tid & 15) << 3; // 0, 8, ..., 120
    const int w_u0 = warp * 16;
    const int w_g0 = warp * 2;
    const int w_k0 = warp * 128;
    const uint32_t sel_b10 = 0x4400u | ((uint32_t)t << 4) | (uint32_t)(t + 4);

    auto issue_stage = [&](int stg, int ch) {
        if (q_ptr_row) {
            const uint32_t* qp = q_ptr_row + (size_t)ch * 64 + qc;
            m3tis_lin::cp_async_cg_16(&smem.pipe.sh_q[stg][qr][qc], qp);
            m3tis_lin::cp_async_cg_16(&smem.pipe.sh_q[stg][qr][qc + 32], qp + 32);
            m3tis_lin::cp_async_ca_4(&smem.pipe.sh_s[stg][qr][tid & 7], s_ptr_row + (size_t)ch * 8 + (tid & 7));
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.sh_q[stg][qr][qc]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.pipe.sh_q[stg][qr][qc + 32]) = make_uint4(0u, 0u, 0u, 0u);
            smem.pipe.sh_s[stg][qr][tid & 7] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
        if (xr_base < rows) {
            const __nv_bfloat16* xp = x + (size_t)xr_base * (size_t)x_stride + (size_t)ch * 512 + xc_base;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                m3tis_lin::cp_async_ca_16(&smem.pipe.sh_x[stg][xr_base][p * 128 + xc_base], xp + p * 128);
            }
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                *reinterpret_cast<uint4*>(&smem.pipe.sh_x[stg][xr_base][p * 128 + xc_base]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (n_chunks > 0) {
        issue_stage(0, 0);
        for (int ch = 0; ch < n_chunks; ++ch) {
            const int cur = ch & 1;
            const int nxt = cur ^ 1;
            if (ch + 1 < n_chunks) {
                issue_stage(nxt, ch + 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            const half2 s0a = smem.pipe.sh_s[cur][g][w_g0];
            const half2 s0b = smem.pipe.sh_s[cur][g][w_g0 + 1];
            const half2 s1a = smem.pipe.sh_s[cur][g + 8][w_g0];
            const half2 s1b = smem.pipe.sh_s[cur][g + 8][w_g0 + 1];
            const float sc0_a = __low2float(s0a), zr0_a = __high2float(s0a);
            const float sc0_b = __low2float(s0b), zr0_b = __high2float(s0b);
            const float sc1_a = __low2float(s1a), zr1_a = __high2float(s1a);
            const float sc1_b = __low2float(s1b), zr1_b = __high2float(s1b);

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t q0lo = smem.pipe.sh_q[cur][g][w_u0 + ks * 2];
                const uint32_t q0hi = smem.pipe.sh_q[cur][g][w_u0 + ks * 2 + 1];
                const uint32_t q1lo = smem.pipe.sh_q[cur][g + 8][w_u0 + ks * 2];
                const uint32_t q1hi = smem.pipe.sh_q[cur][g + 8][w_u0 + ks * 2 + 1];
                const float sc0 = (ks < 4) ? sc0_a : sc0_b;
                const float zr0 = (ks < 4) ? zr0_a : zr0_b;
                const float sc1 = (ks < 4) ? sc1_a : sc1_b;
                const float zr1 = (ks < 4) ? zr1_a : zr1_b;

                uint32_t a0, a1, a2, a3;
                m3tis_lin::decode_q4_pair_to_bf16x2(q0lo, q0hi, sel_b10, sc0, zr0, a0, a2);
                m3tis_lin::decode_q4_pair_to_bf16x2(q1lo, q1hi, sel_b10, sc1, zr1, a1, a3);

                const int xk = w_k0 + ks * 16 + 2 * t;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][g][xk]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][g][xk + 8]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
            __syncthreads();
        }
    }

    // Optional 256-K tail when `K % 512 == 256` (e.g., Inkling-2-Mini `K = 2304`, DFlash2 `K = 6912`).
    if ((K & 256) != 0) {
        if (q_ptr_row) {
            const uint32_t* qp = q_ptr_row + (size_t)n_chunks * 64 + qc;
            m3tis_lin::cp_async_cg_16(&smem.pipe.sh_q[0][qr][qc], qp);
            if ((tid & 7) < 4) {
                m3tis_lin::cp_async_ca_4(
                    &smem.pipe.sh_s[0][qr][tid & 7],
                    s_ptr_row + (size_t)n_chunks * 8 + (tid & 7)
                );
            }
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.sh_q[0][qr][qc]) = make_uint4(0u, 0u, 0u, 0u);
            if ((tid & 7) < 4) {
                smem.pipe.sh_s[0][qr][tid & 7] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            }
        }
        if (xr_base < rows) {
            const __nv_bfloat16* xp = x + (size_t)xr_base * (size_t)x_stride + (size_t)n_chunks * 512 + xc_base;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                m3tis_lin::cp_async_ca_16(&smem.pipe.sh_x[0][xr_base][p * 128 + xc_base], xp + p * 128);
            }
        } else {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                *reinterpret_cast<uint4*>(&smem.pipe.sh_x[0][xr_base][p * 128 + xc_base]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        if (warp < 2) {
            const half2 s0a = smem.pipe.sh_s[0][g][w_g0];
            const half2 s0b = smem.pipe.sh_s[0][g][w_g0 + 1];
            const half2 s1a = smem.pipe.sh_s[0][g + 8][w_g0];
            const half2 s1b = smem.pipe.sh_s[0][g + 8][w_g0 + 1];
            const float sc0_a = __low2float(s0a), zr0_a = __high2float(s0a);
            const float sc0_b = __low2float(s0b), zr0_b = __high2float(s0b);
            const float sc1_a = __low2float(s1a), zr1_a = __high2float(s1a);
            const float sc1_b = __low2float(s1b), zr1_b = __high2float(s1b);

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t q0lo = smem.pipe.sh_q[0][g][w_u0 + ks * 2];
                const uint32_t q0hi = smem.pipe.sh_q[0][g][w_u0 + ks * 2 + 1];
                const uint32_t q1lo = smem.pipe.sh_q[0][g + 8][w_u0 + ks * 2];
                const uint32_t q1hi = smem.pipe.sh_q[0][g + 8][w_u0 + ks * 2 + 1];
                const float sc0 = (ks < 4) ? sc0_a : sc0_b;
                const float zr0 = (ks < 4) ? zr0_a : zr0_b;
                const float sc1 = (ks < 4) ? sc1_a : sc1_b;
                const float zr1 = (ks < 4) ? zr1_a : zr1_b;

                uint32_t a0, a1, a2, a3;
                m3tis_lin::decode_q4_pair_to_bf16x2(q0lo, q0hi, sel_b10, sc0, zr0, a0, a2);
                m3tis_lin::decode_q4_pair_to_bf16x2(q1lo, q1hi, sel_b10, sc1, zr1, a1, a3);

                const int xk = w_k0 + ks * 16 + 2 * t;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[0][g][xk]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[0][g][xk + 8]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    smem.sh_red[warp][2 * t][g]         = acc[0];
    smem.sh_red[warp][2 * t + 1][g]     = acc[1];
    smem.sh_red[warp][2 * t][g + 8]     = acc[2];
    smem.sh_red[warp][2 * t + 1][g + 8] = acc[3];
    __syncthreads();

    const int ni = tid & 15; // 16 contiguous output cols per half-warp -> 100% coalesced global store!
    const int r = tid >> 4;  // 0..7
    const int n_out = n0 + ni;
    if (r < rows && n_out < N) {
        const float s = smem.sh_red[0][r][ni] + smem.sh_red[1][r][ni] + smem.sh_red[2][r][ni] + smem.sh_red[3][r][ni];
        const size_t idx = (size_t)r * (size_t)out_stride + (size_t)n_out;
        if (out_f32) static_cast<float*>(out)[idx] = s;
        else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(s);
    }
}

// Milestone 6: 64x128 8-Warp Native BF16 Ampere sm_86 Tensor Core Q4 Prefill GEMM (`rows >= 32`)!
// - Zero-conversion 128-bit `uint4` copy of BF16 `X` into padded `sh_x[64][72]` (0 smem bank conflicts!)
// - 8 warps compute [64 x 128] output tile (2x less X traffic, 67% occupancy, native `.f32.bf16.bf16.f32` MMA)
// - Each dequantized Q4 weight tile is reused across 4 consecutive 16-row M-tiles (4x less W traffic & dequant ALU!)
// Launch: grid((N + 127) / 128, (rows + 63) / 64, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_linear_q4_tc64(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int n0 = blockIdx.x * 128 + warp * 16;
    const int r0 = blockIdx.y * 64;
    if (r0 >= rows) return;

    __shared__ __align__(16) __nv_bfloat16 sh_x[2][64][72]; // 18 KiB double-buffered cp.async, 0 bank conflicts!
    float acc[4][2][4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][nt][c] = 0.0f;

    const int n_groups = K / 64;
    const int n_row0 = n0 + g;
    const int n_row1 = n0 + 8 + g;
    const uint32_t* qrow0 = (n_row0 < N) ? (qdata + (size_t)n_row0 * (size_t)(K / 8)) : nullptr;
    const uint32_t* qrow1 = (n_row1 < N) ? (qdata + (size_t)n_row1 * (size_t)(K / 8)) : nullptr;
    const half2* srow0 = (n_row0 < N) ? (scales + (size_t)n_row0 * (size_t)n_groups) : nullptr;
    const half2* srow1 = (n_row1 < N) ? (scales + (size_t)n_row1 * (size_t)n_groups) : nullptr;

    const int lx_r = threadIdx.x >> 3;        // 0..31
    const int lx_c = (threadIdx.x & 7) << 3;  // 0, 8, ..., 56
    const uint32_t sel_b10 = 0x4400u | ((uint32_t)t << 4) | (uint32_t)(t + 4);

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int rr = m * 32 + lx_r;
        if (r0 + rr >= rows) {
            *reinterpret_cast<uint4*>(&sh_x[0][rr][lx_c]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh_x[1][rr][lx_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue_x = [&](int stg, int grp) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int rr = m * 32 + lx_r;
            if (r0 + rr < rows) {
                m3tis_lin::cp_async_ca_16(
                    &sh_x[stg][rr][lx_c],
                    x + (size_t)(r0 + rr) * x_stride + grp * 64 + lx_c
                );
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (n_groups > 0) {
        issue_x(0, 0);
        uint4 q0_cur = make_uint4(0u, 0u, 0u, 0u), q1_cur = make_uint4(0u, 0u, 0u, 0u);
        half2 s0_cur = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        half2 s1_cur = s0_cur;
        if (qrow0) {
            if (t < 2) q0_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + t * 4));
            s0_cur = __ldg(srow0);
        }
        if (qrow1) {
            if (t < 2) q1_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + t * 4));
            s1_cur = __ldg(srow1);
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        for (int grp = 0; grp < n_groups; ++grp) {
            const int cur = grp & 1;
            const int nxt = cur ^ 1;
            const uint4 q0 = q0_cur;
            const uint4 q1 = q1_cur;
            const float sc0 = __low2float(s0_cur), zr0 = __high2float(s0_cur);
            const float sc1 = __low2float(s1_cur), zr1 = __high2float(s1_cur);

            if (grp + 1 < n_groups) {
                const int g1 = grp + 1;
                issue_x(nxt, g1);
                if (qrow0) {
                    if (t < 2) q0_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + g1 * 8 + t * 4));
                    s0_cur = __ldg(srow0 + g1);
                }
                if (qrow1) {
                    if (t < 2) q1_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + g1 * 8 + t * 4));
                    s1_cur = __ldg(srow1 + g1);
                }
            }

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = ks * 16 + 2 * t;
                const int src_lane = (g << 2) | (ks >> 1);
                const uint32_t q0lo = __shfl_sync(0xffffffffu, (ks & 1) ? q0.z : q0.x, src_lane);
                const uint32_t q0hi = __shfl_sync(0xffffffffu, (ks & 1) ? q0.w : q0.y, src_lane);
                const uint32_t q1lo = __shfl_sync(0xffffffffu, (ks & 1) ? q1.z : q1.x, src_lane);
                const uint32_t q1hi = __shfl_sync(0xffffffffu, (ks & 1) ? q1.w : q1.y, src_lane);
                uint32_t b00, b01, b10, b11;
                m3tis_lin::decode_q4_pair_to_bf16x2(q0lo, q0hi, sel_b10, sc0, zr0, b00, b01);
                m3tis_lin::decode_q4_pair_to_bf16x2(q1lo, q1hi, sel_b10, sc1, zr1, b10, b11);

#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int rm = m * 16;
                    const uint32_t a[4] = {
                        *reinterpret_cast<const uint32_t*>(&sh_x[cur][rm + g][k0]),
                        *reinterpret_cast<const uint32_t*>(&sh_x[cur][rm + g + 8][k0]),
                        *reinterpret_cast<const uint32_t*>(&sh_x[cur][rm + g][k0 + 8]),
                        *reinterpret_cast<const uint32_t*>(&sh_x[cur][rm + g + 8][k0 + 8]),
                    };
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[m][0][0]), "+f"(acc[m][0][1]), "+f"(acc[m][0][2]), "+f"(acc[m][0][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b00), "r"(b01)
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[m][1][0]), "+f"(acc[m][1][1]), "+f"(acc[m][1][2]), "+f"(acc[m][1][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b10), "r"(b11)
                    );
                }
            }
            if (grp + 1 < n_groups) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int row0 = r0 + m * 16 + g;
        const int row1 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (row0 < rows) {
                if (col0 < N) {
                    const size_t idx = (size_t)row0 * out_stride + col0;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][0];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][0]);
                }
                if (col1 < N) {
                    const size_t idx = (size_t)row0 * out_stride + col1;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][1];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][1]);
                }
            }
            if (row1 < rows) {
                if (col0 < N) {
                    const size_t idx = (size_t)row1 * out_stride + col0;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][2];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][2]);
                }
                if (col1 < N) {
                    const size_t idx = (size_t)row1 * out_stride + col1;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][3];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][3]);
                }
            }
        }
    }
}

// Milestone 8: 4-Warp 16x64 Native BF16 Ampere sm_86 Tensor Core Exact BF16 GEMM (`rows = 5..15, N >= 1024, K % 64 == 0`)!
// Accelerates KDA f_b_proj / g_b_proj [8192, 128] (68 calls/round!) on every DFlash2/tree verify pass!
// Launch: grid((N + 63) / 64, (rows + 15) / 16, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_linear_bf16_tc16(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 64 + warp * 16;
    const int r0 = blockIdx.y * 16;
    if (r0 >= rows) return;

    __shared__ __align__(16) __nv_bfloat16 sh_x[16][72];
    float acc[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };

    const int n_groups = K / 64;
    const int n_row0 = n0 + g;
    const int n_row1 = n0 + 8 + g;
    const __nv_bfloat16* wrow0 = (n_row0 < N) ? (w + (size_t)n_row0 * (size_t)K) : nullptr;
    const __nv_bfloat16* wrow1 = (n_row1 < N) ? (w + (size_t)n_row1 * (size_t)K) : nullptr;

    const int lx_r = threadIdx.x >> 3;
    const int lx_c = (threadIdx.x & 7) << 3;

    for (int grp = 0; grp < n_groups; ++grp) {
        if (r0 + lx_r < rows) {
            *reinterpret_cast<uint4*>(&sh_x[lx_r][lx_c]) = *reinterpret_cast<const uint4*>(
                x + (size_t)(r0 + lx_r) * x_stride + grp * 64 + lx_c
            );
        } else {
            *reinterpret_cast<uint4*>(&sh_x[lx_r][lx_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + 2 * t;
            const int gk = grp * 64 + k0;
            const uint32_t b00 = wrow0 ? __ldg(reinterpret_cast<const uint32_t*>(wrow0 + gk)) : 0u;
            const uint32_t b01 = wrow0 ? __ldg(reinterpret_cast<const uint32_t*>(wrow0 + gk + 8)) : 0u;
            const uint32_t b10 = wrow1 ? __ldg(reinterpret_cast<const uint32_t*>(wrow1 + gk)) : 0u;
            const uint32_t b11 = wrow1 ? __ldg(reinterpret_cast<const uint32_t*>(wrow1 + gk + 8)) : 0u;
            const uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(&sh_x[g][k0]),
                *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][k0]),
                *reinterpret_cast<const uint32_t*>(&sh_x[g][k0 + 8]),
                *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][k0 + 8]),
            };
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b00), "r"(b01)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b10), "r"(b11)
            );
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n0 + nt * 8 + 2 * t;
        const int col1 = col0 + 1;
        const int row0 = r0 + g;
        const int row1 = r0 + g + 8;
        if (row0 < rows) {
            if (col0 < N) {
                const size_t idx = (size_t)row0 * out_stride + col0;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][0];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][0]);
            }
            if (col1 < N) {
                const size_t idx = (size_t)row0 * out_stride + col1;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][1];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][1]);
            }
        }
        if (row1 < rows) {
            if (col0 < N) {
                const size_t idx = (size_t)row1 * out_stride + col0;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][2];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][2]);
            }
            if (col1 < N) {
                const size_t idx = (size_t)row1 * out_stride + col1;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][3];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][3]);
            }
        }
    }
}

// Milestone 6: 64x128 8-Warp Native BF16 Ampere sm_86 Tensor Core Exact BF16 GEMM (`rows >= 16, K % 64 == 0`)!
// Accelerates KDA fgb/f_b/g_b, MoE routers, and DSA indexer projections by ~8-10x over scalar 4x4 GEMV!
// Launch: grid((N + 127) / 128, (rows + 63) / 64, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_linear_bf16_tc64(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 128 + warp * 16;
    const int r0 = blockIdx.y * 64;
    if (r0 >= rows) return;

    __shared__ __align__(16) __nv_bfloat16 sh_x[64][72];
    float acc[4][2][4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][nt][c] = 0.0f;

    const int n_groups = K / 64;
    const int n_row0 = n0 + g;
    const int n_row1 = n0 + 8 + g;
    const __nv_bfloat16* wrow0 = (n_row0 < N) ? (w + (size_t)n_row0 * (size_t)K) : nullptr;
    const __nv_bfloat16* wrow1 = (n_row1 < N) ? (w + (size_t)n_row1 * (size_t)K) : nullptr;

    const int lx_r = threadIdx.x >> 3;
    const int lx_c = (threadIdx.x & 7) << 3;

    for (int grp = 0; grp < n_groups; ++grp) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int rr = m * 32 + lx_r;
            if (r0 + rr < rows) {
                *reinterpret_cast<uint4*>(&sh_x[rr][lx_c]) = *reinterpret_cast<const uint4*>(
                    x + (size_t)(r0 + rr) * x_stride + grp * 64 + lx_c
                );
            } else {
                *reinterpret_cast<uint4*>(&sh_x[rr][lx_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + 2 * t;
            const int gk = grp * 64 + k0;
            const uint32_t b00 = wrow0 ? __ldg(reinterpret_cast<const uint32_t*>(wrow0 + gk)) : 0u;
            const uint32_t b01 = wrow0 ? __ldg(reinterpret_cast<const uint32_t*>(wrow0 + gk + 8)) : 0u;
            const uint32_t b10 = wrow1 ? __ldg(reinterpret_cast<const uint32_t*>(wrow1 + gk)) : 0u;
            const uint32_t b11 = wrow1 ? __ldg(reinterpret_cast<const uint32_t*>(wrow1 + gk + 8)) : 0u;

#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int rm = m * 16;
                const uint32_t a[4] = {
                    *reinterpret_cast<const uint32_t*>(&sh_x[rm + g][k0]),
                    *reinterpret_cast<const uint32_t*>(&sh_x[rm + g + 8][k0]),
                    *reinterpret_cast<const uint32_t*>(&sh_x[rm + g][k0 + 8]),
                    *reinterpret_cast<const uint32_t*>(&sh_x[rm + g + 8][k0 + 8]),
                };
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[m][0][0]), "+f"(acc[m][0][1]), "+f"(acc[m][0][2]), "+f"(acc[m][0][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b00), "r"(b01)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[m][1][0]), "+f"(acc[m][1][1]), "+f"(acc[m][1][2]), "+f"(acc[m][1][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b10), "r"(b11)
                );
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int row0 = r0 + m * 16 + g;
        const int row1 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (row0 < rows) {
                if (col0 < N) {
                    const size_t idx = (size_t)row0 * out_stride + col0;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][0];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][0]);
                }
                if (col1 < N) {
                    const size_t idx = (size_t)row0 * out_stride + col1;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][1];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][1]);
                }
            }
            if (row1 < rows) {
                if (col0 < N) {
                    const size_t idx = (size_t)row1 * out_stride + col0;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][2];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][2]);
                }
                if (col1 < N) {
                    const size_t idx = (size_t)row1 * out_stride + col1;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][3];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][3]);
                }
            }
        }
    }
}

// Warp-per-output-row exact BF16 GEMV/GEMM: Y[rows, N] = X[rows, K] @ W_bf16[N, K]^T.
// Uses 128-bit uint4 loads (8 bf16/lane = 256 weights/iter) and processes up to 4 rows/block.
// Launch: grid((N + 3) / 4, (rows + 3) / 4, 1), block(128, 1, 1).
__global__ void __launch_bounds__(128) m3tis_linear_bf16(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int r0 = blockIdx.y * 4;
    const int nr = min(4, rows - r0);
    if (nr <= 0) return;

    const __nv_bfloat16* wrow = w + (size_t)n * (size_t)K;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Fast path for K == 128 (e.g. KDA f_b_proj/g_b_proj [8192, 128]): all 32 lanes read 4 bf16 (64-bit uint2) in 1 iter!
    if (K == 128) {
        const int k = lane * 4;
        const uint2 wu = __ldg(reinterpret_cast<const uint2*>(wrow + k));
        const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wu);
        float wv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = __bfloat162float(wh[j]);
        if (nr == 1) {
            const uint2 xu = *reinterpret_cast<const uint2*>(x + (size_t)r0 * x_stride + k);
            const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) d = fmaf(__bfloat162float(xh[j]), wv[j], d);
            acc[0] = d;
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < nr) {
                    const uint2 xu = *reinterpret_cast<const uint2*>(x + (size_t)(r0 + r) * x_stride + k);
                    const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) d = fmaf(__bfloat162float(xh[j]), wv[j], d);
                    acc[r] = d;
                }
            }
        }
    } else if (nr == 1) {
        const __nv_bfloat16* xrow = x + (size_t)r0 * x_stride;
        float d = 0.0f;
        int k = lane * 8;
        for (; k + 8 <= K; k += 256) {
            const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wrow + k));
            const uint4 xu = *reinterpret_cast<const uint4*>(xrow + k);
            const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wu);
            const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
#pragma unroll
            for (int j = 0; j < 8; ++j) d = fmaf(__bfloat162float(xh[j]), __bfloat162float(wh[j]), d);
        }
        for (int kt = (K & ~7) + lane; kt < K; kt += 32) {
            d = fmaf(__bfloat162float(xrow[kt]), __bfloat162float(__ldg(wrow + kt)), d);
        }
        acc[0] = d;
    } else {
        int k = lane * 8;
        for (; k + 8 <= K; k += 256) {
            const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wrow + k));
            const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wu);
            float wv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = __bfloat162float(wh[j]);

#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < nr) {
                    const uint4 xu = *reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * x_stride + k);
                    const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
                    float d = acc[r];
#pragma unroll
                    for (int j = 0; j < 8; ++j) d = fmaf(__bfloat162float(xh[j]), wv[j], d);
                    acc[r] = d;
                }
            }
        }
        for (int kt = (K & ~7) + lane; kt < K; kt += 32) {
            float wf = __bfloat162float(__ldg(wrow + kt));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < nr) {
                    acc[r] = fmaf(__bfloat162float(x[(size_t)(r0 + r) * x_stride + kt]), wf, acc[r]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nr) {
            float s = m3tis_lin::warp_sum(acc[r]);
            if (lane == 0) {
                const size_t idx = (size_t)(r0 + r) * (size_t)out_stride + (size_t)n;
                if (out_f32) {
                    static_cast<float*>(out)[idx] = s;
                } else {
                    static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

// 4-Warp In-CTA Split-K BF16 GEMV/GEMM for small-N decode projections (`rows <= 8`, `N <= 512`, `K % 8 == 0`):
// 1 output row per CTA -> 64..257 CTAs across all 82 SMs (e.g. GDN in_proj_ab [64, 2048], router+shgate [257, 2048]).
// 128 threads x 8 BF16s = 1,024 elements per coalesced uint4 iteration (only 2 iters for K=2048!).
// Launch: grid(N, 1, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_linear_bf16_m8(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wrow = w + (size_t)n * (size_t)K;
    __shared__ float sh_red[4][8];

    if (rows == 1) {
        float d = 0.0f;
        for (int k = tid * 8; k < K; k += 1024) {
            const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wrow + k));
            const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + k));
            const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wu);
            const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
#pragma unroll
            for (int j = 0; j < 8; ++j) d = fmaf(__bfloat162float(xh[j]), __bfloat162float(wh[j]), d);
        }
        d = m3tis_lin::warp_sum(d);
        if (lane == 0) sh_red[warp][0] = d;
        __syncthreads();
        if (tid == 0) {
            const float s = sh_red[0][0] + sh_red[1][0] + sh_red[2][0] + sh_red[3][0];
            if (out_f32) static_cast<float*>(out)[n] = s;
            else static_cast<__nv_bfloat16*>(out)[n] = __float2bfloat16_rn(s);
        }
        return;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = tid * 8; k < K; k += 1024) {
        const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wrow + k));
        const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wu);
        float wv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wv[j] = __bfloat162float(wh[j]);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < rows) {
                const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + (size_t)r * x_stride + k));
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
                float d = acc[r];
#pragma unroll
                for (int j = 0; j < 8; ++j) d = fmaf(__bfloat162float(xh[j]), wv[j], d);
                acc[r] = d;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < rows) {
            float s = m3tis_lin::warp_sum(acc[r]);
            if (lane == 0) sh_red[warp][r] = s;
        }
    }
    __syncthreads();
    if (tid < rows) {
        const float s = sh_red[0][tid] + sh_red[1][tid] + sh_red[2][tid] + sh_red[3][tid];
        const size_t idx = (size_t)tid * (size_t)out_stride + (size_t)n;
        if (out_f32) static_cast<float*>(out)[idx] = s;
        else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(s);
    }
}

// Clamped GLM-5.3 SwiGLU on separate gate[rows, N] and up[rows, N] -> act[rows, N] (bf16).
__global__ void m3tis_swiglu_bf16(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t N,
    float limit
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * N;
    if (idx >= total) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        else if (u < -limit) u = -limit;
    }
    float silu = m3tis_lin::bf16r(g / (1.0f + expf(-g)));
    out[idx] = __float2bfloat16_rn(silu * u);
}

// Clamped GLM-5.3 SwiGLU on fused [gate | up] layout gu[rows, 2 * N] -> out[rows, N] (bf16).
__global__ void m3tis_swiglu_split_bf16(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t N,
    float limit
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * N;
    if (idx >= total) return;
    const int r = idx / N;
    const int c = idx % N;
    const __nv_bfloat16* row = gu + (size_t)r * (size_t)(2 * N);
    float g = __bfloat162float(row[c]);
    float u = __bfloat162float(row[N + c]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        else if (u < -limit) u = -limit;
    }
    float silu = m3tis_lin::bf16r(g / (1.0f + expf(-g)));
    out[idx] = __float2bfloat16_rn(silu * u);
}

// =================================================================================================
// On-GPU Affine Q3 (group_size = 64, 3.50 bits/weight -> -22.2% VRAM & HBM bytes vs Q4!):
//   qdata : uint32_t [N, (K / 64) * 6]  (each 32-weight half packs into 3 u32 words: 10+10+10+2 bits)
//   scales: half2    [N, K / 64]        (.x = scale = (max - min) / 7, .y = zero = min)
// =================================================================================================
__device__ __forceinline__ uint32_t m3tis_q3_get(uint32_t w0, uint32_t w1, uint32_t w2, int idx) {
    if (idx < 10) return (w0 >> (idx * 3)) & 7u;
    if (idx < 20) return (w1 >> ((idx - 10) * 3)) & 7u;
    if (idx < 30) return (w2 >> ((idx - 20) * 3)) & 7u;
    if (idx == 30) return (w0 >> 30) | ((w1 >> 28) & 4u);
    return (w1 >> 31) | ((w2 >> 29) & 6u);
}

// Pack row-major BF16 weight matrix W[N, K] (K % 64 == 0) into affine Q3 (gs = 64, 3.50 bpw).
// Launch: grid(N, K / 64, 1), block(32, 1, 1) — 1 warp packs 1 group of 64 weights!
__global__ void m3tis_pack_bf16_to_q3(
    const __nv_bfloat16* __restrict__ w,
    uint32_t* __restrict__ qdata,
    half2* __restrict__ scales,
    int32_t N,
    int32_t K
) {
    const int row = blockIdx.x;
    const int grp = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= N) return;

    __shared__ uint8_t sq[64];
    const int k_base = grp * 64 + lane * 2;
    const __nv_bfloat16* wp = w + (size_t)row * (size_t)K + k_base;
    float v0 = __bfloat162float(wp[0]);
    float v1 = __bfloat162float(wp[1]);

    float mn = fminf(v0, v1);
    float mx = fmaxf(v0, v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    float span = mx - mn;
    float scale = (span > 1e-12f) ? (span / 7.0f) : 0.0f;
    half h_scale = __float2half_rn(scale);
    half h_zero  = __float2half_rn(mn);
    float f_zero = __half2float(h_zero);
    float f_scale = __half2float(h_scale);
    float inv_q = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;

    int q0 = (span > 1e-12f) ? __float2int_rn(fminf(7.0f, fmaxf(0.0f, (v0 - f_zero) * inv_q))) : 0;
    int q1 = (span > 1e-12f) ? __float2int_rn(fminf(7.0f, fmaxf(0.0f, (v1 - f_zero) * inv_q))) : 0;
    sq[lane * 2] = (uint8_t)(q0 & 7);
    sq[lane * 2 + 1] = (uint8_t)(q1 & 7);
    __syncwarp();

    if (lane < 6) {
        const int half_g = lane / 3;
        const int widx = lane % 3;
        const int b = half_g * 32;
        uint32_t word = 0u;
        if (widx == 0) {
#pragma unroll
            for (int j = 0; j < 10; ++j) word |= ((uint32_t)sq[b + j]) << (j * 3);
            word |= ((uint32_t)(sq[b + 30] & 3u)) << 30;
        } else if (widx == 1) {
#pragma unroll
            for (int j = 0; j < 10; ++j) word |= ((uint32_t)sq[b + 10 + j]) << (j * 3);
            word |= ((uint32_t)((sq[b + 30] >> 2) & 1u)) << 30;
            word |= ((uint32_t)(sq[b + 31] & 1u)) << 31;
        } else {
#pragma unroll
            for (int j = 0; j < 10; ++j) word |= ((uint32_t)sq[b + 20 + j]) << (j * 3);
            word |= ((uint32_t)((sq[b + 31] >> 1) & 3u)) << 30;
        }
        qdata[(size_t)row * ((size_t)(K / 64) * 6) + (size_t)grp * 6 + lane] = word;
    }
    if (lane == 0) {
        scales[(size_t)row * (K / 64) + grp] = __halves2half2(h_scale, h_zero);
    }
}

// Vectorized Affine Q3 GEMV/GEMM: Y[rows, N] = X[rows, K] @ W_q3[N, K]^T (3.50 bpw, gs = 64).
// Launch: grid((N + 3) / 4, (rows + 3) / 4, 1), block(128, 1, 1) — 4 warps = 4 output rows/block.
__global__ void __launch_bounds__(128) m3tis_linear_q3(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int r0 = blockIdx.y * 4;
    const int nr = min(4, rows - r0);
    if (nr <= 0) return;

    const int n_groups = K / 64;
    const uint32_t* qrow = qdata + (size_t)n * (size_t)(n_groups * 6);
    const half2* srow = scales + (size_t)n * (size_t)n_groups;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool x_aligned16 = ((((uintptr_t)x) & 15u) == 0u) && ((x_stride & 7) == 0);
    int g0 = 0;

    // Fast path for nr == 1 (serial decode): 16 groups (1,024 weights/warp/iter), 2 lanes/group!
    if (nr == 1 && x_aligned16) {
        const __nv_bfloat16* xrow = x + (size_t)r0 * x_stride;
        float d = 0.0f;
        for (; g0 + 16 <= n_groups; g0 += 16) {
            const int g = g0 + (lane >> 1);
            const int half_g = lane & 1;
            const uint32_t* qp = qrow + g * 6 + half_g * 3;
            const uint32_t w0 = __ldg(qp + 0);
            const uint32_t w1 = __ldg(qp + 1);
            const uint32_t w2 = __ldg(qp + 2);
            const half2 sz = __ldg(srow + g);
            const float sc = __low2float(sz);
            const float zr = __high2float(sz);
            const int k_base = g * 64 + half_g * 32;

            // Process 32 weights in 4 x 128-bit uint4 chunks of x using 0-ULP LOP3 decode (zero I2FP!)
            float d0[10], d1[10], d2[10];
            m3tis_lin::decode_q3_word10(w0, sc, zr, d0);
            {
                const uint4 xu = *reinterpret_cast<const uint4*>(xrow + k_base);
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
#pragma unroll
                for (int j = 0; j < 8; ++j) d = fmaf(__bfloat162float(xh[j]), d0[j], d);
            }
            m3tis_lin::decode_q3_word10(w1, sc, zr, d1);
            {
                const uint4 xu = *reinterpret_cast<const uint4*>(xrow + k_base + 8);
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
                d = fmaf(__bfloat162float(xh[0]), d0[8], d);
                d = fmaf(__bfloat162float(xh[1]), d0[9], d);
#pragma unroll
                for (int j = 0; j < 6; ++j) d = fmaf(__bfloat162float(xh[2 + j]), d1[j], d);
            }
            m3tis_lin::decode_q3_word10(w2, sc, zr, d2);
            {
                const uint4 xu = *reinterpret_cast<const uint4*>(xrow + k_base + 16);
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
#pragma unroll
                for (int j = 0; j < 4; ++j) d = fmaf(__bfloat162float(xh[j]), d1[6 + j], d);
#pragma unroll
                for (int j = 0; j < 4; ++j) d = fmaf(__bfloat162float(xh[4 + j]), d2[j], d);
            }
            {
                const uint4 xu = *reinterpret_cast<const uint4*>(xrow + k_base + 24);
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
#pragma unroll
                for (int j = 0; j < 6; ++j) d = fmaf(__bfloat162float(xh[j]), d2[4 + j], d);
                const uint32_t q30 = (w0 >> 30) | ((w1 >> 28) & 4u);
                const uint32_t q31 = (w1 >> 31) | ((w2 >> 29) & 6u);
                const float f30 = __uint_as_float(m3tis_lin::lop3_ea(q30, 7u, 0x4B000000u)) - 8388608.0f;
                const float f31 = __uint_as_float(m3tis_lin::lop3_ea(q31, 7u, 0x4B000000u)) - 8388608.0f;
                d = fmaf(__bfloat162float(xh[6]), fmaf(f30, sc, zr), d);
                d = fmaf(__bfloat162float(xh[7]), fmaf(f31, sc, zr), d);
            }
        }
        acc[0] = d;
    }

    // Generic 1-group-per-warp tail (also handles nr = 2..4 with low register pressure!)
    for (int g = g0; g < n_groups; ++g) {
        const half2 sz = __ldg(srow + g);
        const float sc = __low2float(sz);
        const float zr = __high2float(sz);
        const int half_g = lane >> 4;        // 0 for lanes 0..15, 1 for lanes 16..31
        const int in_h = (lane & 15) * 2;    // 0, 2, ..., 30
        const uint32_t* qp = qrow + g * 6 + half_g * 3;
        const uint32_t w0 = __ldg(qp + 0);
        const uint32_t w1 = __ldg(qp + 1);
        const uint32_t w2 = __ldg(qp + 2);
        const float f0 = fmaf((float)m3tis_q3_get(w0, w1, w2, in_h), sc, zr);
        const float f1 = fmaf((float)m3tis_q3_get(w0, w1, w2, in_h + 1), sc, zr);
        const int k_off = g * 64 + lane * 2;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < nr) {
                const __nv_bfloat16* xp = x + (size_t)(r0 + r) * x_stride + k_off;
                acc[r] = fmaf(__bfloat162float(xp[0]), f0, acc[r]);
                acc[r] = fmaf(__bfloat162float(xp[1]), f1, acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nr) {
            float s = m3tis_lin::warp_sum(acc[r]);
            if (lane == 0) {
                const size_t idx = (size_t)(r0 + r) * (size_t)out_stride + (size_t)n;
                if (out_f32) {
                    static_cast<float*>(out)[idx] = s;
                } else {
                    static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

// Milestone 8: 4-Warp 16x64 Native BF16 Ampere sm_86 Tensor Core Q3 GEMM (`rows = 2..31`)!
// - K_STEP = 128 (2 groups = 4 x 32-weight halves) -> each lane t=0..3 loads ONLY its own 3 words (4x fewer loads, 2x fewer barriers!)
// Launch: grid((N + 63) / 64, (rows + 15) / 16, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_linear_q3_tc(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 64 + warp * 16;
    const int r0 = blockIdx.y * 16;
    if (r0 >= rows) return;

    __shared__ __align__(16) __nv_bfloat16 sh_x[16][136];
    float acc[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };

    const int n_groups = K / 64;
    const int n_pairs = n_groups >> 1;
    const int n_row0 = n0 + g;
    const int n_row1 = n0 + 8 + g;
    const uint32_t* qrow0 = (n_row0 < N) ? (qdata + (size_t)n_row0 * (size_t)(n_groups * 6)) : nullptr;
    const uint32_t* qrow1 = (n_row1 < N) ? (qdata + (size_t)n_row1 * (size_t)(n_groups * 6)) : nullptr;
    const half2* srow0 = (n_row0 < N) ? (scales + (size_t)n_row0 * (size_t)n_groups) : nullptr;
    const half2* srow1 = (n_row1 < N) ? (scales + (size_t)n_row1 * (size_t)n_groups) : nullptr;

    const int lx_r = threadIdx.x >> 3;
    const int lx_c = (threadIdx.x & 7) << 3;

    for (int gp = 0; gp < n_pairs; ++gp) {
        const int k_base = gp * 128;
        if (r0 + lx_r < rows) {
            const __nv_bfloat16* xp = x + (size_t)(r0 + lx_r) * x_stride + k_base + lx_c;
            *reinterpret_cast<uint4*>(&sh_x[lx_r][lx_c])      = *reinterpret_cast<const uint4*>(xp);
            *reinterpret_cast<uint4*>(&sh_x[lx_r][64 + lx_c]) = *reinterpret_cast<const uint4*>(xp + 64);
        } else {
            *reinterpret_cast<uint4*>(&sh_x[lx_r][lx_c])      = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh_x[lx_r][64 + lx_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        uint32_t m0_0 = 0u, m0_1 = 0u, m0_2 = 0u;
        uint32_t m1_0 = 0u, m1_1 = 0u, m1_2 = 0u;
        float sc0_a = 0.0f, zr0_a = 0.0f, sc0_b = 0.0f, zr0_b = 0.0f;
        float sc1_a = 0.0f, zr1_a = 0.0f, sc1_b = 0.0f, zr1_b = 0.0f;
        if (qrow0) {
            const uint32_t* qp = qrow0 + gp * 12 + t * 3;
            m0_0 = __ldg(qp); m0_1 = __ldg(qp + 1); m0_2 = __ldg(qp + 2);
            const half2 sza = __ldg(srow0 + gp * 2);
            const half2 szb = __ldg(srow0 + gp * 2 + 1);
            sc0_a = __low2float(sza); zr0_a = __high2float(sza);
            sc0_b = __low2float(szb); zr0_b = __high2float(szb);
        }
        if (qrow1) {
            const uint32_t* qp = qrow1 + gp * 12 + t * 3;
            m1_0 = __ldg(qp); m1_1 = __ldg(qp + 1); m1_2 = __ldg(qp + 2);
            const half2 sza = __ldg(srow1 + gp * 2);
            const half2 szb = __ldg(srow1 + gp * 2 + 1);
            sc1_a = __low2float(sza); zr1_a = __high2float(sza);
            sc1_b = __low2float(szb); zr1_b = __high2float(szb);
        }

#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int src_lane = (g << 2) | h;
            const uint32_t u00 = __shfl_sync(0xffffffffu, m0_0, src_lane);
            const uint32_t u01 = __shfl_sync(0xffffffffu, m0_1, src_lane);
            const uint32_t u02 = __shfl_sync(0xffffffffu, m0_2, src_lane);
            const uint32_t u10 = __shfl_sync(0xffffffffu, m1_0, src_lane);
            const uint32_t u11 = __shfl_sync(0xffffffffu, m1_1, src_lane);
            const uint32_t u12 = __shfl_sync(0xffffffffu, m1_2, src_lane);
            const float sc0 = (h < 2) ? sc0_a : sc0_b;
            const float zr0 = (h < 2) ? zr0_a : zr0_b;
            const float sc1 = (h < 2) ? sc1_a : sc1_b;
            const float zr1 = (h < 2) ? zr1_a : zr1_b;
            // sub = 0: weights 0..15 of this 32-weight half (branchless 0-ULP LOP3 3-bit unpack!)
            {
                const int k0 = (h * 2) * 16 + 2 * t;
                const uint32_t a[4] = {
                    *reinterpret_cast<const uint32_t*>(&sh_x[g][k0]),
                    *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][k0]),
                    *reinterpret_cast<const uint32_t*>(&sh_x[g][k0 + 8]),
                    *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][k0 + 8]),
                };
                {
                    uint32_t b0, b1;
                    m3tis_lin::decode_q3_sub16_to_bf16x2(u00, u01, u02, 0, t, sc0, zr0, b0, b1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
                    );
                }
                {
                    uint32_t b0, b1;
                    m3tis_lin::decode_q3_sub16_to_bf16x2(u10, u11, u12, 0, t, sc1, zr1, b0, b1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
                    );
                }
            }
            // sub = 1: weights 16..31 of this 32-weight half
            {
                const int k0 = (h * 2 + 1) * 16 + 2 * t;
                const uint32_t a[4] = {
                    *reinterpret_cast<const uint32_t*>(&sh_x[g][k0]),
                    *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][k0]),
                    *reinterpret_cast<const uint32_t*>(&sh_x[g][k0 + 8]),
                    *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][k0 + 8]),
                };
                {
                    uint32_t b0, b1;
                    m3tis_lin::decode_q3_sub16_to_bf16x2(u00, u01, u02, 1, t, sc0, zr0, b0, b1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
                    );
                }
                {
                    uint32_t b0, b1;
                    m3tis_lin::decode_q3_sub16_to_bf16x2(u10, u11, u12, 1, t, sc1, zr1, b0, b1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

    if (n_groups & 1) {
        const int grp = n_groups - 1;
        if (r0 + lx_r < rows) {
            *reinterpret_cast<uint4*>(&sh_x[lx_r][lx_c]) = *reinterpret_cast<const uint4*>(
                x + (size_t)(r0 + lx_r) * x_stride + grp * 64 + lx_c
            );
        } else {
            *reinterpret_cast<uint4*>(&sh_x[lx_r][lx_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        uint32_t m0_0 = 0u, m0_1 = 0u, m0_2 = 0u;
        uint32_t m1_0 = 0u, m1_1 = 0u, m1_2 = 0u;
        float sc0 = 0.0f, zr0 = 0.0f, sc1 = 0.0f, zr1 = 0.0f;
        if (qrow0) {
            if (t < 2) {
                const uint32_t* qp = qrow0 + grp * 6 + t * 3;
                m0_0 = __ldg(qp); m0_1 = __ldg(qp + 1); m0_2 = __ldg(qp + 2);
            }
            const half2 sz0 = __ldg(srow0 + grp);
            sc0 = __low2float(sz0); zr0 = __high2float(sz0);
        }
        if (qrow1) {
            if (t < 2) {
                const uint32_t* qp = qrow1 + grp * 6 + t * 3;
                m1_0 = __ldg(qp); m1_1 = __ldg(qp + 1); m1_2 = __ldg(qp + 2);
            }
            const half2 sz1 = __ldg(srow1 + grp);
            sc1 = __low2float(sz1); zr1 = __high2float(sz1);
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int src_lane = (g << 2) | (ks >> 1);
            const uint32_t u00 = __shfl_sync(0xffffffffu, m0_0, src_lane);
            const uint32_t u01 = __shfl_sync(0xffffffffu, m0_1, src_lane);
            const uint32_t u02 = __shfl_sync(0xffffffffu, m0_2, src_lane);
            const uint32_t u10 = __shfl_sync(0xffffffffu, m1_0, src_lane);
            const uint32_t u11 = __shfl_sync(0xffffffffu, m1_1, src_lane);
            const uint32_t u12 = __shfl_sync(0xffffffffu, m1_2, src_lane);
            const int k0 = ks * 16 + 2 * t;
            const uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(&sh_x[g][k0]),
                *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][k0]),
                *reinterpret_cast<const uint32_t*>(&sh_x[g][k0 + 8]),
                *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][k0 + 8]),
            };
            {
                uint32_t b0, b1;
                m3tis_lin::decode_q3_sub16_to_bf16x2(u00, u01, u02, ks & 1, t, sc0, zr0, b0, b1);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
                );
            }
            {
                uint32_t b0, b1;
                m3tis_lin::decode_q3_sub16_to_bf16x2(u10, u11, u12, ks & 1, t, sc1, zr1, b0, b1);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n0 + nt * 8 + 2 * t;
        const int col1 = col0 + 1;
        const int row0 = r0 + g;
        const int row1 = r0 + g + 8;
        if (row0 < rows) {
            if (col0 < N) {
                const size_t idx = (size_t)row0 * out_stride + col0;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][0];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][0]);
            }
            if (col1 < N) {
                const size_t idx = (size_t)row0 * out_stride + col1;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][1];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][1]);
            }
        }
        if (row1 < rows) {
            if (col0 < N) {
                const size_t idx = (size_t)row1 * out_stride + col0;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][2];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][2]);
            }
            if (col1 < N) {
                const size_t idx = (size_t)row1 * out_stride + col1;
                if (out_f32) static_cast<float*>(out)[idx] = acc[nt][3];
                else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[nt][3]);
            }
        }
    }
}

// Milestone 6: 64x128 8-Warp Native BF16 Ampere sm_86 Tensor Core Q3 Prefill GEMM (`rows >= 32`)!
// Launch: grid((N + 127) / 128, (rows + 63) / 64, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_linear_q3_tc64(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 128 + warp * 16;
    const int r0 = blockIdx.y * 64;
    if (r0 >= rows) return;

    __shared__ __align__(16) __nv_bfloat16 sh_x[2][64][72];
    float acc[4][2][4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][nt][c] = 0.0f;

    const int n_groups = K / 64;
    const int n_row0 = n0 + g;
    const int n_row1 = n0 + 8 + g;
    const uint32_t* qrow0 = (n_row0 < N) ? (qdata + (size_t)n_row0 * (size_t)(n_groups * 6)) : nullptr;
    const uint32_t* qrow1 = (n_row1 < N) ? (qdata + (size_t)n_row1 * (size_t)(n_groups * 6)) : nullptr;
    const half2* srow0 = (n_row0 < N) ? (scales + (size_t)n_row0 * (size_t)n_groups) : nullptr;
    const half2* srow1 = (n_row1 < N) ? (scales + (size_t)n_row1 * (size_t)n_groups) : nullptr;

    const int lx_r = threadIdx.x >> 3;
    const int lx_c = (threadIdx.x & 7) << 3;

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int rr = m * 32 + lx_r;
        if (r0 + rr >= rows) {
            *reinterpret_cast<uint4*>(&sh_x[0][rr][lx_c]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh_x[1][rr][lx_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue_x = [&](int stg, int grp) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int rr = m * 32 + lx_r;
            if (r0 + rr < rows) {
                m3tis_lin::cp_async_ca_16(
                    &sh_x[stg][rr][lx_c],
                    x + (size_t)(r0 + rr) * x_stride + grp * 64 + lx_c
                );
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (n_groups > 0) {
        issue_x(0, 0);
        uint32_t m0_0 = 0u, m0_1 = 0u, m0_2 = 0u;
        uint32_t m1_0 = 0u, m1_1 = 0u, m1_2 = 0u;
        half2 s0_cur = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        half2 s1_cur = s0_cur;
        if (qrow0) {
            if (t < 2) {
                const uint32_t* qp = qrow0 + t * 3;
                m0_0 = __ldg(qp); m0_1 = __ldg(qp + 1); m0_2 = __ldg(qp + 2);
            }
            s0_cur = __ldg(srow0);
        }
        if (qrow1) {
            if (t < 2) {
                const uint32_t* qp = qrow1 + t * 3;
                m1_0 = __ldg(qp); m1_1 = __ldg(qp + 1); m1_2 = __ldg(qp + 2);
            }
            s1_cur = __ldg(srow1);
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        for (int grp = 0; grp < n_groups; ++grp) {
            const int cur = grp & 1;
            const int nxt = cur ^ 1;
            const uint32_t c0_0 = m0_0, c0_1 = m0_1, c0_2 = m0_2;
            const uint32_t c1_0 = m1_0, c1_1 = m1_1, c1_2 = m1_2;
            const float sc0 = __low2float(s0_cur), zr0 = __high2float(s0_cur);
            const float sc1 = __low2float(s1_cur), zr1 = __high2float(s1_cur);

            if (grp + 1 < n_groups) {
                const int g1 = grp + 1;
                issue_x(nxt, g1);
                if (qrow0) {
                    if (t < 2) {
                        const uint32_t* qp = qrow0 + g1 * 6 + t * 3;
                        m0_0 = __ldg(qp); m0_1 = __ldg(qp + 1); m0_2 = __ldg(qp + 2);
                    }
                    s0_cur = __ldg(srow0 + g1);
                }
                if (qrow1) {
                    if (t < 2) {
                        const uint32_t* qp = qrow1 + g1 * 6 + t * 3;
                        m1_0 = __ldg(qp); m1_1 = __ldg(qp + 1); m1_2 = __ldg(qp + 2);
                    }
                    s1_cur = __ldg(srow1 + g1);
                }
            }

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = ks * 16 + 2 * t;
                const int src_lane = (g << 2) | (ks >> 1);
                const uint32_t u00 = __shfl_sync(0xffffffffu, c0_0, src_lane);
                const uint32_t u01 = __shfl_sync(0xffffffffu, c0_1, src_lane);
                const uint32_t u02 = __shfl_sync(0xffffffffu, c0_2, src_lane);
                const uint32_t u10 = __shfl_sync(0xffffffffu, c1_0, src_lane);
                const uint32_t u11 = __shfl_sync(0xffffffffu, c1_1, src_lane);
                const uint32_t u12 = __shfl_sync(0xffffffffu, c1_2, src_lane);
                uint32_t b00, b01, b10, b11;
                m3tis_lin::decode_q3_sub16_to_bf16x2(u00, u01, u02, ks & 1, t, sc0, zr0, b00, b01);
                m3tis_lin::decode_q3_sub16_to_bf16x2(u10, u11, u12, ks & 1, t, sc1, zr1, b10, b11);

#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int rm = m * 16;
                    const uint32_t a[4] = {
                        *reinterpret_cast<const uint32_t*>(&sh_x[cur][rm + g][k0]),
                        *reinterpret_cast<const uint32_t*>(&sh_x[cur][rm + g + 8][k0]),
                        *reinterpret_cast<const uint32_t*>(&sh_x[cur][rm + g][k0 + 8]),
                        *reinterpret_cast<const uint32_t*>(&sh_x[cur][rm + g + 8][k0 + 8]),
                    };
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[m][0][0]), "+f"(acc[m][0][1]), "+f"(acc[m][0][2]), "+f"(acc[m][0][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b00), "r"(b01)
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[m][1][0]), "+f"(acc[m][1][1]), "+f"(acc[m][1][2]), "+f"(acc[m][1][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b10), "r"(b11)
                    );
                }
            }
            if (grp + 1 < n_groups) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int row0 = r0 + m * 16 + g;
        const int row1 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (row0 < rows) {
                if (col0 < N) {
                    const size_t idx = (size_t)row0 * out_stride + col0;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][0];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][0]);
                }
                if (col1 < N) {
                    const size_t idx = (size_t)row0 * out_stride + col1;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][1];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][1]);
                }
            }
            if (row1 < rows) {
                if (col0 < N) {
                    const size_t idx = (size_t)row1 * out_stride + col0;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][2];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][2]);
                }
                if (col1 < N) {
                    const size_t idx = (size_t)row1 * out_stride + col1;
                    if (out_f32) static_cast<float*>(out)[idx] = acc[m][nt][3];
                    else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc[m][nt][3]);
                }
            }
        }
    }
}

// Copy shared expert output sy[rows, D] (fp32) into the last slot (slot = slots - 1) of slot_y[rows, slots, D].
__global__ void m3tis_put_shared_slot_f32(
    const float* __restrict__ sy,
    float* __restrict__ slot_y,
    int32_t rows,
    int32_t D,
    int32_t slots
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * D) return;
    const int r = idx / D;
    const int d = idx % D;
    slot_y[((size_t)r * slots + (slots - 1)) * D + d] = sy[idx];
}

// Elementwise FP32 add: dst[i] += src[i]
__global__ void m3tis_add_f32_inplace(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int32_t count
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) dst[idx] += src[idx];
}

// Load-time PEFT LoRA fusion directly into a BF16 dense weight matrix on GPU (zero runtime overhead):
//   W[n, k] = bf16(f32(W[n, k]) + scale * sum_{r=0..rank-1} B[n, r] * A[r, k])
// W: [N, K] row-major BF16 (updated in place)
// A: [rank, K] row-major F32
// B: [N, rank] row-major F32
// Launch: grid((K + 31) / 32, (N + 7) / 8, 1), block(32, 8, 1)
__global__ void __launch_bounds__(256) m3tis_lora_merge_bf16(
    __nv_bfloat16* __restrict__ W,
    const float* __restrict__ A,
    const float* __restrict__ B,
    int32_t N,
    int32_t K,
    int32_t rank,
    float scale
) {
    const int k = blockIdx.x * 32 + threadIdx.x;
    const int n = blockIdx.y * 8 + threadIdx.y;
    const bool valid = (n < N) && (k < K);

    __shared__ float sh_a[32][32]; // [r_tile, k_tile]
    __shared__ float sh_b[8][32];  // [n_tile, r_tile]

    float acc = 0.0f;
    for (int r0 = 0; r0 < rank; r0 += 32) {
        const int r_lim = min(32, rank - r0);
        // Load A[r0..r0+r_lim, k0..k0+31] (4 rows per threadIdx.y)
        for (int dr = threadIdx.y; dr < 32; dr += 8) {
            const int r = r0 + dr;
            sh_a[dr][threadIdx.x] = (r < rank && k < K) ? A[(size_t)r * (size_t)K + (size_t)k] : 0.0f;
        }
        // Load B[n0..n0+7, r0..r0+31] (threadIdx.y = row, threadIdx.x = r)
        const int r_b = r0 + threadIdx.x;
        sh_b[threadIdx.y][threadIdx.x] = (n < N && r_b < rank) ? B[(size_t)n * (size_t)rank + (size_t)r_b] : 0.0f;
        __syncthreads();

        if (valid) {
#pragma unroll
            for (int dr = 0; dr < 32; ++dr) {
                if (dr < r_lim) {
                    acc = fmaf(sh_b[threadIdx.y][dr], sh_a[dr][threadIdx.x], acc);
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
        const size_t idx = (size_t)n * (size_t)K + (size_t)k;
        const float w_old = __bfloat162float(W[idx]);
        W[idx] = __float2bfloat16_rn(fmaf(scale, acc, w_old));
    }
}

// Runtime LoRA low-rank projection step 1:
//   mid[row, r] = sum_{k=0..K-1} f32(x[row, k]) * A[r, k]
// x:   [rows, K] row-major F32 (`x_is_f16 == 0`) or F16 (`x_is_f16 != 0`)
// A:   [rank, K] row-major F32
// mid: [rows, rank] row-major F32
// Launch: grid(rank, (rows + 3) / 4, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_lora_project_a(
    const void* __restrict__ x,
    const float* __restrict__ A,
    float* __restrict__ mid,
    int32_t rows,
    int32_t K,
    int32_t rank,
    int32_t x_is_f16
) {
    const int r = blockIdx.x;
    const int row0 = blockIdx.y * 4;
    if (r >= rank || row0 >= rows) return;
    const int n_rows = min(4, rows - row0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* a_row = A + (size_t)r * (size_t)K;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (x_is_f16) {
        const __half* xh = reinterpret_cast<const __half*>(x);
        for (int k = tid; k < K; k += 128) {
            const float av = a_row[k];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < n_rows) {
                    acc[ri] = fmaf(__half2float(xh[(size_t)(row0 + ri) * (size_t)K + (size_t)k]), av, acc[ri]);
                }
            }
        }
    } else {
        const float* xf = reinterpret_cast<const float*>(x);
        for (int k = tid; k < K; k += 128) {
            const float av = a_row[k];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < n_rows) {
                    acc[ri] = fmaf(xf[(size_t)(row0 + ri) * (size_t)K + (size_t)k], av, acc[ri]);
                }
            }
        }
    }

    __shared__ float sh[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const float ws = m3tis_lin::warp_sum(acc[ri]);
        if (lane == 0) sh[ri][warp] = ws;
    }
    __syncthreads();

    if (tid < n_rows) {
        const float total = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3];
        mid[(size_t)(row0 + tid) * (size_t)rank + (size_t)r] = total;
    }
}

// Runtime LoRA low-rank residual add step 2:
//   y[row, n] = cast(f32(y[row, n]) + sum_{r=0..rank-1} mid[row, r] * B_t[r, n])
// mid: [rows, rank] row-major F32
// B_t: [rank, N] row-major F32 (pre-scaled by alpha / rank and transposed for coalesced reads)
// y:   [rows, N] row-major F32 (`y_is_f16 == 0`) or F16 (`y_is_f16 != 0`), updated in place
// Launch: grid((N + 127) / 128, (rows + 3) / 4, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_lora_add_b(
    const float* __restrict__ mid,
    const float* __restrict__ B_t,
    void* __restrict__ y,
    int32_t rows,
    int32_t N,
    int32_t rank,
    int32_t y_is_f16
) {
    const int n = blockIdx.x * 128 + threadIdx.x;
    const int row0 = blockIdx.y * 4;
    if (row0 >= rows) return;
    const int n_rows = min(4, rows - row0);
    const int tid = threadIdx.x;

    __shared__ float sh_mid[4][128];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int r0 = 0; r0 < rank; r0 += 128) {
        const int r_lim = min(128, rank - r0);
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            sh_mid[ri][tid] = (ri < n_rows && tid < r_lim)
                ? mid[(size_t)(row0 + ri) * (size_t)rank + (size_t)(r0 + tid)]
                : 0.0f;
        }
        __syncthreads();

        if (n < N) {
            for (int dr = 0; dr < r_lim; ++dr) {
                const float bv = B_t[(size_t)(r0 + dr) * (size_t)N + (size_t)n];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    acc[ri] = fmaf(sh_mid[ri][dr], bv, acc[ri]);
                }
            }
        }
        __syncthreads();
    }

    if (n < N) {
        if (y_is_f16) {
            __half* yh = reinterpret_cast<__half*>(y);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < n_rows) {
                    const size_t idx = (size_t)(row0 + ri) * (size_t)N + (size_t)n;
                    yh[idx] = __float2half_rn(__half2float(yh[idx]) + acc[ri]);
                }
            }
        } else {
            float* yf = reinterpret_cast<float*>(y);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < n_rows) {
                    const size_t idx = (size_t)(row0 + ri) * (size_t)N + (size_t)n;
                    yf[idx] += acc[ri];
                }
            }
        }
    }
}

// Typed, strided sibling of `m3tis_lora_project_a`: x is [rows, x_stride >= K], A is [rank, K], and
// each has its own element type (see `LoraElem`). Same reduction order, FP32 accumulation and mid.
// Launch: grid(rank, (rows + 3) / 4, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_lora_project_a_ex(
    const void* __restrict__ x,
    const void* __restrict__ A,
    float* __restrict__ mid,
    int32_t rows,
    int32_t K,
    int32_t rank,
    int32_t x_stride,
    int32_t x_dtype,
    int32_t factor_dtype
) {
    const int r = blockIdx.x;
    const int row0 = blockIdx.y * 4;
    if (r >= rank || row0 >= rows) return;
    const int n_rows = min(4, rows - row0);
    const int tid = threadIdx.x;
    const size_t xs = (size_t)x_stride;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (x_dtype == 2) m3tis_lin::lora_project_rows_any<2>(factor_dtype, x, xs, A, r, K, row0, n_rows, tid, acc);
    else if (x_dtype == 1) m3tis_lin::lora_project_rows_any<1>(factor_dtype, x, xs, A, r, K, row0, n_rows, tid, acc);
    else m3tis_lin::lora_project_rows_any<0>(factor_dtype, x, xs, A, r, K, row0, n_rows, tid, acc);

    __shared__ float sh[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const float ws = m3tis_lin::warp_sum(acc[ri]);
        if ((tid & 31) == 0) sh[ri][tid >> 5] = ws;
    }
    __syncthreads();

    if (tid < n_rows) {
        const float total = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3];
        mid[(size_t)(row0 + tid) * (size_t)rank + (size_t)r] = total;
    }
}

// Typed, strided sibling of `m3tis_lora_add_b`: y is [rows, y_stride >= N] and B_t is [rank, N].
// Only the N columns at `y` are read or written, so a caller can offset `y` into one part of a
// wider stacked row.
// Launch: grid((N + 127) / 128, (rows + 3) / 4, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_lora_add_b_ex(
    const float* __restrict__ mid,
    const void* __restrict__ B_t,
    void* __restrict__ y,
    int32_t rows,
    int32_t N,
    int32_t rank,
    int32_t y_stride,
    int32_t y_dtype,
    int32_t factor_dtype
) {
    const int n = blockIdx.x * 128 + threadIdx.x;
    const int row0 = blockIdx.y * 4;
    if (row0 >= rows) return;
    const int n_rows = min(4, rows - row0);
    const int tid = threadIdx.x;

    __shared__ float sh_mid[4][128];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int r0 = 0; r0 < rank; r0 += 128) {
        const int r_lim = min(128, rank - r0);
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            sh_mid[ri][tid] = (ri < n_rows && tid < r_lim)
                ? mid[(size_t)(row0 + ri) * (size_t)rank + (size_t)(r0 + tid)]
                : 0.0f;
        }
        __syncthreads();
        if (n < N) {
            if (factor_dtype == 2) m3tis_lin::lora_accum_tile<2>(sh_mid, B_t, r0, r_lim, N, n, acc);
            else if (factor_dtype == 1) m3tis_lin::lora_accum_tile<1>(sh_mid, B_t, r0, r_lim, N, n, acc);
            else m3tis_lin::lora_accum_tile<0>(sh_mid, B_t, r0, r_lim, N, n, acc);
        }
        __syncthreads();
    }

    if (n < N) {
        const size_t ys = (size_t)y_stride;
        if (y_dtype == 2) m3tis_lin::lora_add_rows<2>(y, ys, row0, n_rows, n, acc);
        else if (y_dtype == 1) m3tis_lin::lora_add_rows<1>(y, ys, row0, n_rows, n, acc);
        else m3tis_lin::lora_add_rows<0>(y, ys, row0, n_rows, n, acc);
    }
}

} // extern "C"
