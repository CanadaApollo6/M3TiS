// Clean-room M3TiS sm_86 CUDA kernels for Meta Muse-Glimmer-1.5 (30B QAD INT4 + Hybrid SWA/NoPE).
//
// Implements Meta's canonical `fractional_q4` (gs=256) QAD scheme (`qat_quantization_spec.json`):
// - Zero-repack `Fq4Weight`: exact HF `weight_packed` u8[N, K/2] reinterpreted as u32[N, K/8]
//   (low nibble = even col, high nibble = odd col) + zipped `half2[N, K/256]` (.x=scale, .y=offset).
// - Exact QAD W4A8 path: dynamic per-token symmetric INT8 activations (`[-127, 127]`, fp16 scale
//   with 2^-24 floor) + per-256-group activation sum, paired with:
//     * `__dp4a` 128-bit vectorized GEMV (`rows = 1..4`)
//     * `sm_86` INT8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`BM=16` verify
//       and `BM=64` prefill, 4-instruction `__byte_perm` nibble unpack, zero FP ops in inner loop!)
// - Exact W4A16 path (`BF16` activations, `m16n8k16.f32.bf16.bf16.f32` TC + GEMV) for the
//   QAT W4A16 DFlash-2 drafter (`Muse-Glimmer-1.5-30B-INT4-assistant`) and W4A16 LM ablation.
// - Muse-Glimmer transformer ops: centered `(1+w)` RMSNorm, fused post-norm residual add,
//   weightless embed/QK norm, SWA-2048 RoPE + BF16 ring attention, Global NoPE QAT `fractional_q4`
//   (gs=32) & BF16 Split-KV FlashDecoding, sigmoid attention output gate, logit softcap, argmax.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace m3tis_mg {

constexpr int HD = 128;
constexpr int SWA_SPLITS = 16;
constexpr int GLOBAL_SPLITS = 32;

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 tobf(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

// Unpack 4 consecutive uint4 nibbles from low or high 16 bits of `w8` into 4 packed int8 bytes
// `[q0, q1, q2, q3]` (little-endian), ready for `__dp4a` or `mma.m16n8k32.s8`.
__device__ __forceinline__ uint32_t unpack4_to_s8x4(uint32_t w8, int hi_half) {
    uint32_t u16 = hi_half ? (w8 >> 16) : (w8 & 0xFFFFu);
    uint32_t e = u16 & 0x0F0Fu;
    uint32_t o = (u16 >> 4) & 0x0F0Fu;
    return __byte_perm(e, o, 0x5140);
}

// Unpack all 8 nibbles of `w8` into two packed int8x4 words (`lo = q0..q3`, `hi = q4..q7`).
__device__ __forceinline__ void unpack8_to_s8x4(uint32_t w8, uint32_t& lo, uint32_t& hi) {
    uint32_t e = w8 & 0x0F0F0F0Fu;
    uint32_t o = (w8 >> 4) & 0x0F0F0F0Fu;
    lo = __byte_perm(e, o, 0x5140);
    hi = __byte_perm(e, o, 0x7362);
}

__device__ __forceinline__ int dp4a_s8(uint32_t a, uint32_t b, int c) {
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
}

__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// 0-ULP bit-exact PRMT + LOP3 4-nibble decode to BF16x2 (zero SHF, zero I2FP.F32.U32).
__device__ __forceinline__ void decode_q4_pair_to_bf16x2(
    uint32_t qlo, uint32_t qhi, uint32_t sel_b10, float sc, float zr, uint32_t& b0, uint32_t& b1
) {
    const uint32_t p = __byte_perm(qlo, qhi, sel_b10);
    const float f0 = __uint_as_float(lop3_ea(p, 0x00000F00u, 0x47000000u)) - 32768.0f;
    const float f1 = __uint_as_float(lop3_ea(p, 0x0000F000u, 0x45000000u)) - 2048.0f;
    const float f2 = __uint_as_float(lop3_ea(p, 0x0000000Fu, 0x4B000000u)) - 8388608.0f;
    const float f3 = __uint_as_float(lop3_ea(p, 0x000000F0u, 0x49000000u)) - 524288.0f;
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(fmaf(f0, sc, zr), fmaf(f1, sc, zr));
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(fmaf(f2, sc, zr), fmaf(f3, sc, zr));
    b0 = *reinterpret_cast<const uint32_t*>(&h0);
    b1 = *reinterpret_cast<const uint32_t*>(&h1);
}

// 0-ULP bit-exact LOP3 8-nibble BF16-rounded decode (1 shift for all 8 weights, zero I2FP).
__device__ __forceinline__ void decode_q4_x8_bf16r(uint32_t q, float sc, float zr, float w[8]) {
    w[0] = __bfloat162float(__float2bfloat16_rn(fmaf(__uint_as_float(lop3_ea(q, 0x0000000Fu, 0x4B000000u)) - 8388608.0f, sc, zr)));
    w[1] = __bfloat162float(__float2bfloat16_rn(fmaf(__uint_as_float(lop3_ea(q, 0x000000F0u, 0x49000000u)) - 524288.0f,  sc, zr)));
    w[2] = __bfloat162float(__float2bfloat16_rn(fmaf(__uint_as_float(lop3_ea(q, 0x00000F00u, 0x47000000u)) - 32768.0f,   sc, zr)));
    w[3] = __bfloat162float(__float2bfloat16_rn(fmaf(__uint_as_float(lop3_ea(q, 0x0000F000u, 0x45000000u)) - 2048.0f,    sc, zr)));
    w[4] = __bfloat162float(__float2bfloat16_rn(fmaf(__uint_as_float(lop3_ea(q, 0x000F0000u, 0x43000000u)) - 128.0f,     sc, zr)));
    const uint32_t qhi = q >> 20;
    w[5] = __bfloat162float(__float2bfloat16_rn(fmaf(__uint_as_float(lop3_ea(qhi, 0x0000000Fu, 0x4B000000u)) - 8388608.0f, sc, zr)));
    w[6] = __bfloat162float(__float2bfloat16_rn(fmaf(__uint_as_float(lop3_ea(qhi, 0x000000F0u, 0x49000000u)) - 524288.0f,  sc, zr)));
    w[7] = __bfloat162float(__float2bfloat16_rn(fmaf(__uint_as_float(lop3_ea(qhi, 0x00000F00u, 0x47000000u)) - 32768.0f,   sc, zr)));
}

__device__ __forceinline__ float apply_softcap(float v, float out_mult, float softcap) {
    if (out_mult != 1.0f) v *= out_mult;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    return v;
}

// Quantize 128-dim head vector (4 floats per lane, 32 lanes = 1 warp, 4 groups of 32 = 8 lanes/grp)
// using Meta's exact `fractional_q4` gs=32 KV formula (`qat_quantization_spec.json`).
__device__ __forceinline__ void quant_head_fq4_gs32(
    float v0, float v1, float v2, float v3,
    uint16_t* __restrict__ q_out,
    half2* __restrict__ s_out,
    int lane
) {
    float lo = fminf(fminf(v0, v1), fminf(v2, v3));
    float hi = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    // Reduce across the 8 lanes belonging to the same 32-element group (lane >> 3)
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    const float diff = hi - lo;
    const float span = (diff > 0.0f) ? diff : fabsf(hi);
    // Floor at 2^-24 (exact min positive fp16 subnormal) and guard fp16(lo/scale) well below 65504
    // even if `__float2half_rn(min_sc)` rounds down by 0.5 fp16 ULP.
    const float min_sc = fmaxf(ldexpf(1.0f, -24), fabsf(lo) * (1.0f / 65000.0f));
    const half h_sc = __float2half_rn(fmaxf(span * (1.0f / 15.0f), min_sc));
    const float f_sc = __half2float(h_sc);
    const float inv_sc = 1.0f / f_sc;
    const half h_off = __float2half_rn(lo * inv_sc);
    const float f_off = __half2float(h_off);

    auto q4 = [&](float v) -> uint32_t {
        float q = rintf(v * inv_sc - f_off);
        q = fminf(15.0f, fmaxf(0.0f, q));
        return static_cast<uint32_t>(static_cast<int>(q)) & 0xFu;
    };
    const uint32_t packed = q4(v0) | (q4(v1) << 4) | (q4(v2) << 8) | (q4(v3) << 12);
    q_out[lane] = static_cast<uint16_t>(packed);
    if ((lane & 7) == 0) {
        s_out[lane >> 3] = __halves2half2(h_sc, h_off);
    }
}

} // namespace m3tis_mg

extern "C" {

// -----------------------------------------------------------------------------
// 1. Load & Embedding Helpers
// -----------------------------------------------------------------------------

// Zip separate F16 `scale[total]` and `offset[total]` arrays into `half2[total]`.
__global__ void m3tis_mg_zip_fq4_scales(
    const half* __restrict__ scale,
    const half* __restrict__ offset,
    half2* __restrict__ out,
    int64_t total
) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        out[i] = __halves2half2(scale[i], offset[i]);
    }
}

// Gather `rows` token embeddings directly from GPU-resident `Fq4Weight` `[V, H]` (`H % 256 == 0`).
// If `apply_norm != 0`, applies weightless `embed_norm` (exact `MuseGlimmerTextNormedEmbedding`).
// If `apply_norm == 0`, writes raw dequantized BF16 embeddings (used by DFlash-2 drafter!).
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void m3tis_mg_embed_fq4(
    const int32_t* __restrict__ token_ids,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t vocab_size,
    int32_t H,
    float norm_eps,
    int32_t apply_norm
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[8];

    int32_t tok = token_ids[r];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const int n_groups = H / 256;
    const uint32_t* qrow = qdata + (size_t)tok * (size_t)(H / 8);
    const half2* srow = scales + (size_t)tok * (size_t)n_groups;
    __nv_bfloat16* dst = out + (size_t)r * (size_t)H;

    // Pass 1: dequantize to dst (and accumulate sum of squares of BF16-dequantized values if norming).
    float sq = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const half2 so = __ldg(srow + g);
        const float sc = __low2float(so);
        const float off = __high2float(so);
        const int u_idx = g * 32 + (tid >> 3);
        const int nib = (tid & 7) * 4;
        const uint32_t w8 = __ldg(qrow + u_idx);
        const float val = ((float)((w8 >> nib) & 0xFu) + off) * sc;
        const __nv_bfloat16 bval = m3tis_mg::tobf(val);
        dst[g * 256 + tid] = bval;
        if (apply_norm) {
            const float fv = m3tis_mg::bf(bval);
            sq = fmaf(fv, fv, sq);
        }
    }
    if (!apply_norm) return;

    sq = m3tis_mg::warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_mg::warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)H + norm_eps);
    }
    __syncthreads();
    const float inv = smem[0];

    for (int i = tid; i < H; i += 256) {
        dst[i] = m3tis_mg::tobf(m3tis_mg::bf(dst[i]) * inv);
    }
}

// -----------------------------------------------------------------------------
// 2. Dynamic Per-Token Symmetric INT8 Activation Quantization (Exact QAD Spec)
// -----------------------------------------------------------------------------

// Quantizes `x[rows, K]` (BF16, `K % 256 == 0`) into:
//   `x_i8[rows, K]`            (int8, `[-127, 127]`, RTNE)
//   `act_scale[rows]`          (float, exact fp16-rounded `max(amax / 127.0, 2^-24)`)
//   `grp_sum[rows, K / 256]`   (float, exact integer sum of `x_i8` over each 256-element group)
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void m3tis_mg_quant_act_i8(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    int8_t* __restrict__ x_i8,
    float* __restrict__ act_scale,
    float* __restrict__ grp_sum,
    int32_t rows,
    int32_t K
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[8];
    __shared__ int ismem[8];

    const __nv_bfloat16* xr = x + (size_t)r * (size_t)x_stride;
    float amax = 0.0f;
    for (int i = tid; i < K; i += 256) {
        amax = fmaxf(amax, fabsf(m3tis_mg::bf(xr[i])));
    }
    amax = m3tis_mg::warp_max(amax);
    if (lane == 0) smem[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? smem[lane] : 0.0f;
        m = m3tis_mg::warp_max(m);
        if (lane == 0) {
            const half h_sc = __float2half_rn(fmaxf(m * (1.0f / 127.0f), ldexpf(1.0f, -24)));
            smem[0] = __half2float(h_sc);
        }
    }
    __syncthreads();

    const float sc = smem[0];
    const float inv_sc = 1.0f / sc;
    if (tid == 0) act_scale[r] = sc;

    const int n_groups = K >> 8;
    int8_t* dst = x_i8 + (size_t)r * (size_t)K;
    float* gdst = grp_sum + (size_t)r * (size_t)n_groups;

    // 256 threads handle 1 group of 256 elements per iteration -> 1 thread per element!
    for (int g = 0; g < n_groups; ++g) {
        const float v = m3tis_mg::bf(xr[g * 256 + tid]);
        float qf = rintf(v * inv_sc);
        qf = fminf(127.0f, fmaxf(-127.0f, qf));
        const int qi = static_cast<int>(qf);
        dst[g * 256 + tid] = static_cast<int8_t>(qi);

        int ws = m3tis_mg::warp_sum_i32(qi);
        if (lane == 0) ismem[warp] = ws;
        __syncthreads();
        if (warp == 0) {
            int tot = (lane < 8) ? ismem[lane] : 0;
            tot = m3tis_mg::warp_sum_i32(tot);
            if (lane == 0) gdst[g] = static_cast<float>(tot);
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 3. Native `fractional_q4` (gs=256) W4A8 Linear Kernels (`__dp4a` + INT8 TC)
// -----------------------------------------------------------------------------

// Vectorized 128-bit `__dp4a` W4A8 GEMV (`rows = 1..4`, `K % 256 == 0`).
// 1 warp computes 1 output row across up to 4 input tokens!
// Each group of 256 weights = 32 u32 words (128B) -> 1 u32 word (8 weights) per lane!
// Launch: grid((N + 3) / 4, (rows + 3) / 4, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_mg_fq4_w4a8_gemv(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ act_scale,
    const float* __restrict__ grp_sum,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t n_offset,
    int32_t out_f32,
    float out_mult,
    float softcap
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int r0 = blockIdx.y * 4;
    const int nr = min(4, rows - r0);
    if (nr <= 0) return;

    const int n_groups = K >> 8;
    const size_t w_row = (size_t)(n + n_offset);
    const uint32_t* qrow = qdata + w_row * (size_t)(K >> 3);
    const half2* srow = scales + w_row * (size_t)n_groups;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Fast 4-group unroll for nr == 1 (serial decode): 128-bit uint4 weight loads (32 weights/lane)!
    int g = 0;
    if (nr == 1) {
        const int8_t* xr = x_i8 + (size_t)r0 * (size_t)K;
        const float* gr = grp_sum + (size_t)r0 * (size_t)n_groups;
        float a0 = 0.0f;
        for (; g + 4 <= n_groups; g += 4) {
            // 4 groups = 128 u32 words -> 32 lanes each load 1 uint4 (4 u32 = 32 weights = 32B of X)
            const int sub_g = lane >> 3;        // 0..3 -> group g + sub_g
            const int blk_in_g = lane & 7;      // 0..7 -> 32-weight block within group
            const uint4 qw = __ldg(reinterpret_cast<const uint4*>(qrow + (g + sub_g) * 32 + blk_in_g * 4));
            const int x_off = (g + sub_g) * 256 + blk_in_g * 32;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(xr + x_off);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(xr + x_off + 16);

            uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
            m3tis_mg::unpack8_to_s8x4(qw.x, b0, b1);
            m3tis_mg::unpack8_to_s8x4(qw.y, b2, b3);
            m3tis_mg::unpack8_to_s8x4(qw.z, b4, b5);
            m3tis_mg::unpack8_to_s8x4(qw.w, b6, b7);

            int idot = 0;
            idot = m3tis_mg::dp4a_s8(b0, xv0.x, idot);
            idot = m3tis_mg::dp4a_s8(b1, xv0.y, idot);
            idot = m3tis_mg::dp4a_s8(b2, xv0.z, idot);
            idot = m3tis_mg::dp4a_s8(b3, xv0.w, idot);
            idot = m3tis_mg::dp4a_s8(b4, xv1.x, idot);
            idot = m3tis_mg::dp4a_s8(b5, xv1.y, idot);
            idot = m3tis_mg::dp4a_s8(b6, xv1.z, idot);
            idot = m3tis_mg::dp4a_s8(b7, xv1.w, idot);

            // Reduce idot across the 8 lanes belonging to the same group `g + sub_g`
            idot += __shfl_xor_sync(0xffffffffu, idot, 4);
            idot += __shfl_xor_sync(0xffffffffu, idot, 2);
            idot += __shfl_xor_sync(0xffffffffu, idot, 1);

            float my_sw = 0.0f;
            float my_t = 0.0f;
            if (blk_in_g == 0) {
                const half2 so = __ldg(srow + g + sub_g);
                my_sw = __low2float(so);
                const float off = __high2float(so);
                my_t = fmaf(off, gr[g + sub_g], (float)idot);
            }
            // Accumulate strictly in group order (g+0, g+1, g+2, g+3) on lane 0 so
            // `rows=1` matches `tc16`/`tc64` IEEE-754 FMA order bit-for-bit!
            const float sw0 = __shfl_sync(0xffffffffu, my_sw, 0);
            const float t0  = __shfl_sync(0xffffffffu, my_t,  0);
            const float sw1 = __shfl_sync(0xffffffffu, my_sw, 8);
            const float t1  = __shfl_sync(0xffffffffu, my_t,  8);
            const float sw2 = __shfl_sync(0xffffffffu, my_sw, 16);
            const float t2  = __shfl_sync(0xffffffffu, my_t,  16);
            const float sw3 = __shfl_sync(0xffffffffu, my_sw, 24);
            const float t3  = __shfl_sync(0xffffffffu, my_t,  24);
            if (lane == 0) {
                a0 = fmaf(sw0, t0, a0);
                a0 = fmaf(sw1, t1, a0);
                a0 = fmaf(sw2, t2, a0);
                a0 = fmaf(sw3, t3, a0);
            }
        }
        acc[0] = a0;
    }

    // Remaining groups (or multi-row nr = 2..4): 1 group of 256 weights per iter -> 1 u32/lane!
    for (; g < n_groups; ++g) {
        const uint32_t w8 = __ldg(qrow + g * 32 + lane);
        uint32_t b_lo, b_hi;
        m3tis_mg::unpack8_to_s8x4(w8, b_lo, b_hi);
        const half2 so = __ldg(srow + g);
        const float sw = __low2float(so);
        const float off = __high2float(so);

#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < nr) {
                const uint2 xv = *reinterpret_cast<const uint2*>(
                    x_i8 + (size_t)(r0 + r) * (size_t)K + g * 256 + lane * 8
                );
                int idot = m3tis_mg::dp4a_s8(b_lo, xv.x, 0);
                idot = m3tis_mg::dp4a_s8(b_hi, xv.y, idot);
                idot = m3tis_mg::warp_sum_i32(idot);
                if (lane == 0) {
                    const float gs = grp_sum[(size_t)(r0 + r) * (size_t)n_groups + g];
                    acc[r] = fmaf(sw, fmaf(off, gs, (float)idot), acc[r]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nr) {
            float s = m3tis_mg::warp_sum(acc[r]);
            if (lane == 0) {
                s = m3tis_mg::apply_softcap(s * act_scale[r0 + r], out_mult, softcap);
                const size_t idx = (size_t)(r0 + r) * (size_t)out_stride + (size_t)n;
                if (out_f32) {
                    static_cast<float*>(out)[idx] = s;
                } else {
                    static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(s);
                }
            }
        }
    }
}

// Double-buffered sm_86 INT8 Tensor Core W4A8 GEMM (`rows = 2..31`, DFlash-2 verify `rows=16`!).
// Uses `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (284 TOPS!), `K_STEP = 256 = group_size`!
// Launch: grid((N + 63) / 64, (rows + 15) / 16, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_mg_fq4_w4a8_tc16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ act_scale,
    const float* __restrict__ grp_sum,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t n_offset,
    int32_t out_f32,
    float out_mult,
    float softcap
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int n0 = blockIdx.x * 64 + warp * 16;
    const int r0 = blockIdx.y * 16;
    if (r0 >= rows) return;

    __shared__ __align__(16) int8_t sh_x[2][16][272]; // 8.5 KiB, 16B pad -> 0 bank conflicts
    __shared__ float sh_gsum[2][16];

    float facc[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    };

    const int n_groups = K >> 8;
    const int n_row0 = n0 + g;
    const int n_row1 = n0 + 8 + g;
    const uint32_t* qrow0 = (n_row0 < N) ? (qdata + (size_t)(n_row0 + n_offset) * (size_t)(K >> 3)) : nullptr;
    const uint32_t* qrow1 = (n_row1 < N) ? (qdata + (size_t)(n_row1 + n_offset) * (size_t)(K >> 3)) : nullptr;
    const half2* srow0 = (n_row0 < N) ? (scales + (size_t)(n_row0 + n_offset) * (size_t)n_groups) : nullptr;
    const half2* srow1 = (n_row1 < N) ? (scales + (size_t)(n_row1 + n_offset) * (size_t)n_groups) : nullptr;

    // 128 threads cooperatively load 16 rows x 256 bytes = 256 uint4s -> 2 uint4s/thread!
    const int lx_r = tid >> 3;        // 0..15
    const int lx_c = (tid & 7) << 4;  // 0, 16, ..., 112 (bytes)
    const bool valid_x = (r0 + lx_r < rows);
    const bool has_hi = (r0 + 8 < rows);

    if (!valid_x) {
        *reinterpret_cast<uint4*>(&sh_x[0][lx_r][lx_c])       = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_x[0][lx_r][128 + lx_c]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_x[1][lx_r][lx_c])       = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_x[1][lx_r][128 + lx_c]) = make_uint4(0u, 0u, 0u, 0u);
    }

    auto issue_x = [&](int stg, int grp) {
        if (valid_x) {
            const int8_t* xp = x_i8 + (size_t)(r0 + lx_r) * (size_t)K + (size_t)grp * 256 + lx_c;
            m3tis_mg::cp_async_ca_16(&sh_x[stg][lx_r][lx_c], xp);
            m3tis_mg::cp_async_ca_16(&sh_x[stg][lx_r][128 + lx_c], xp + 128);
        }
        if (tid < 16) {
            sh_gsum[stg][tid] = (r0 + tid < rows)
                ? grp_sum[(size_t)(r0 + tid) * (size_t)n_groups + grp]
                : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (n_groups > 0) {
        issue_x(0, 0);
        uint4 q0a_cur = make_uint4(0u, 0u, 0u, 0u), q0b_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a_cur = make_uint4(0u, 0u, 0u, 0u), q1b_cur = make_uint4(0u, 0u, 0u, 0u);
        half2 s0_cur = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        half2 s1_cur = s0_cur;
        if (qrow0) {
            q0a_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + t * 4));
            q0b_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + 16 + t * 4));
            if (t == 0) s0_cur = __ldg(srow0);
        }
        if (qrow1) {
            q1a_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + t * 4));
            q1b_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + 16 + t * 4));
            if (t == 0) s1_cur = __ldg(srow1);
        }

        const int hi_half = t & 1;
        const int pair_hi = t >> 1; // 0 -> (x,z), 1 -> (y,w)

        for (int grp = 0; grp < n_groups; ++grp) {
            const int cur = grp & 1;
            const int nxt = cur ^ 1;
            if (grp + 1 < n_groups) {
                issue_x(nxt, grp + 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            const uint4 q0a = q0a_cur, q0b = q0b_cur;
            const uint4 q1a = q1a_cur, q1b = q1b_cur;
            const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&s0_cur);
            const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&s1_cur);

            if (grp + 1 < n_groups) {
                const int g1 = grp + 1;
                if (qrow0) {
                    q0a_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + g1 * 32 + t * 4));
                    q0b_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + g1 * 32 + 16 + t * 4));
                    if (t == 0) s0_cur = __ldg(srow0 + g1);
                }
                if (qrow1) {
                    q1a_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + g1 * 32 + t * 4));
                    q1b_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + g1 * 32 + 16 + t * 4));
                    if (t == 0) s1_cur = __ldg(srow1 + g1);
                }
            }

            int32_t idot0[4] = {0, 0, 0, 0};
            int32_t idot1[4] = {0, 0, 0, 0};

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int src_lane = (g << 2) | (ks & 3);
                const uint4 q0t = (ks < 4) ? q0a : q0b;
                const uint4 q1t = (ks < 4) ? q1a : q1b;
                const uint32_t w0_x = __shfl_sync(0xffffffffu, q0t.x, src_lane);
                const uint32_t w0_y = __shfl_sync(0xffffffffu, q0t.y, src_lane);
                const uint32_t w0_z = __shfl_sync(0xffffffffu, q0t.z, src_lane);
                const uint32_t w0_w = __shfl_sync(0xffffffffu, q0t.w, src_lane);
                const uint32_t w0_lo = pair_hi ? w0_y : w0_x;
                const uint32_t w0_hi = pair_hi ? w0_w : w0_z;
                const uint32_t w1_x = __shfl_sync(0xffffffffu, q1t.x, src_lane);
                const uint32_t w1_y = __shfl_sync(0xffffffffu, q1t.y, src_lane);
                const uint32_t w1_z = __shfl_sync(0xffffffffu, q1t.z, src_lane);
                const uint32_t w1_w = __shfl_sync(0xffffffffu, q1t.w, src_lane);
                const uint32_t w1_lo = pair_hi ? w1_y : w1_x;
                const uint32_t w1_hi = pair_hi ? w1_w : w1_z;

                const int k0 = ks * 32 + t * 4;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur][g][k0]);
                const uint32_t a1 = has_hi ? *reinterpret_cast<const uint32_t*>(&sh_x[cur][g + 8][k0]) : 0u;
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_x[cur][g][k0 + 16]);
                const uint32_t a3 = has_hi ? *reinterpret_cast<const uint32_t*>(&sh_x[cur][g + 8][k0 + 16]) : 0u;

                const uint32_t b0_0 = m3tis_mg::unpack4_to_s8x4(w0_lo, hi_half);
                const uint32_t b0_1 = m3tis_mg::unpack4_to_s8x4(w0_hi, hi_half);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(idot0[0]), "+r"(idot0[1]), "+r"(idot0[2]), "+r"(idot0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b0_1)
                );

                const uint32_t b1_0 = m3tis_mg::unpack4_to_s8x4(w1_lo, hi_half);
                const uint32_t b1_1 = m3tis_mg::unpack4_to_s8x4(w1_hi, hi_half);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(idot1[0]), "+r"(idot1[1]), "+r"(idot1[2]), "+r"(idot1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1)
                );
            }

            // Rescale once per 256-weight group!
            const float gs_lo = sh_gsum[cur][g];
            const float gs_hi = has_hi ? sh_gsum[cur][g + 8] : 0.0f;

            const uint32_t s0e_u = __shfl_sync(0xffffffffu, s0_raw, (2 * t) << 2);
            const uint32_t s0o_u = __shfl_sync(0xffffffffu, s0_raw, (2 * t + 1) << 2);
            const half2 s0e = *reinterpret_cast<const half2*>(&s0e_u);
            const half2 s0o = *reinterpret_cast<const half2*>(&s0o_u);
            const float sw0e = __low2float(s0e), of0e = __high2float(s0e);
            const float sw0o = __low2float(s0o), of0o = __high2float(s0o);

            facc[0][0] = fmaf(sw0e, fmaf(of0e, gs_lo, (float)idot0[0]), facc[0][0]);
            facc[0][1] = fmaf(sw0o, fmaf(of0o, gs_lo, (float)idot0[1]), facc[0][1]);
            facc[0][2] = fmaf(sw0e, fmaf(of0e, gs_hi, (float)idot0[2]), facc[0][2]);
            facc[0][3] = fmaf(sw0o, fmaf(of0o, gs_hi, (float)idot0[3]), facc[0][3]);

            const uint32_t s1e_u = __shfl_sync(0xffffffffu, s1_raw, (2 * t) << 2);
            const uint32_t s1o_u = __shfl_sync(0xffffffffu, s1_raw, (2 * t + 1) << 2);
            const half2 s1e = *reinterpret_cast<const half2*>(&s1e_u);
            const half2 s1o = *reinterpret_cast<const half2*>(&s1o_u);
            const float sw1e = __low2float(s1e), of1e = __high2float(s1e);
            const float sw1o = __low2float(s1o), of1o = __high2float(s1o);

            facc[1][0] = fmaf(sw1e, fmaf(of1e, gs_lo, (float)idot1[0]), facc[1][0]);
            facc[1][1] = fmaf(sw1o, fmaf(of1o, gs_lo, (float)idot1[1]), facc[1][1]);
            facc[1][2] = fmaf(sw1e, fmaf(of1e, gs_hi, (float)idot1[2]), facc[1][2]);
            facc[1][3] = fmaf(sw1o, fmaf(of1o, gs_hi, (float)idot1[3]), facc[1][3]);
            if (grp + 1 < n_groups) __syncthreads();
        }
    }

    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const float sc_r0 = (row0 < rows) ? act_scale[row0] : 0.0f;
    const float sc_r1 = (row1 < rows) ? act_scale[row1] : 0.0f;

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n0 + nt * 8 + 2 * t;
        const int col1 = col0 + 1;
        if (row0 < rows) {
            if (col0 < N) {
                const float v = m3tis_mg::apply_softcap(facc[nt][0] * sc_r0, out_mult, softcap);
                const size_t idx = (size_t)row0 * out_stride + col0;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
            }
            if (col1 < N) {
                const float v = m3tis_mg::apply_softcap(facc[nt][1] * sc_r0, out_mult, softcap);
                const size_t idx = (size_t)row0 * out_stride + col1;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
            }
        }
        if (row1 < rows) {
            if (col0 < N) {
                const float v = m3tis_mg::apply_softcap(facc[nt][2] * sc_r1, out_mult, softcap);
                const size_t idx = (size_t)row1 * out_stride + col0;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
            }
            if (col1 < N) {
                const float v = m3tis_mg::apply_softcap(facc[nt][3] * sc_r1, out_mult, softcap);
                const size_t idx = (size_t)row1 * out_stride + col1;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
            }
        }
    }
}

// High-throughput prefill sm_86 INT8 Tensor Core W4A8 GEMM (`BM = 64, BN = 64, K_STEP = 256`, 8 warps!).
// 2 x 4 warp tiling: each warp computes a 32x16 output tile (2 M-subtiles x 2 N-subtiles = 4 MMAs/ks)!
// Launch: grid((N + 63) / 64, (rows + 63) / 64, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_mg_fq4_w4a8_tc64(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ act_scale,
    const float* __restrict__ grp_sum,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t n_offset,
    int32_t out_f32,
    float out_mult,
    float softcap
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 2; // 0..1 (32 rows each)
    const int wn = warp & 3;  // 0..3 (16 cols each)
    const int r0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64 + wn * 16;
    if (r0 >= rows) return;

    __shared__ __align__(16) int8_t sh_x[2][64][272]; // 34.8 KiB -> 2 blocks/SM on sm_86
    __shared__ float sh_gsum[2][64];

    float facc[2][2][4] = {};

    const int n_groups = K >> 8;
    const int n_row0 = n0 + g;
    const int n_row1 = n0 + 8 + g;
    const uint32_t* qrow0 = (n_row0 < N) ? (qdata + (size_t)(n_row0 + n_offset) * (size_t)(K >> 3)) : nullptr;
    const uint32_t* qrow1 = (n_row1 < N) ? (qdata + (size_t)(n_row1 + n_offset) * (size_t)(K >> 3)) : nullptr;
    const half2* srow0 = (n_row0 < N) ? (scales + (size_t)(n_row0 + n_offset) * (size_t)n_groups) : nullptr;
    const half2* srow1 = (n_row1 < N) ? (scales + (size_t)(n_row1 + n_offset) * (size_t)n_groups) : nullptr;

    // 256 threads load 64 rows x 256 bytes = 1024 uint4s -> 4 uint4s/thread!
    const int lx_r_base = (tid >> 4) * 4; // 0, 4, ..., 60 (16 groups of 4 rows)
    const int lx_c = (tid & 15) << 4;     // 0, 16, ..., 240 (bytes)

    auto issue_x = [&](int stg, int grp) {
#pragma unroll
        for (int dr = 0; dr < 4; ++dr) {
            const int rr = lx_r_base + dr;
            if (r0 + rr < rows) {
                const int8_t* xp = x_i8 + (size_t)(r0 + rr) * (size_t)K + (size_t)grp * 256 + lx_c;
                m3tis_mg::cp_async_ca_16(&sh_x[stg][rr][lx_c], xp);
            } else {
                *reinterpret_cast<uint4*>(&sh_x[stg][rr][lx_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64) {
            sh_gsum[stg][tid] = (r0 + tid < rows)
                ? grp_sum[(size_t)(r0 + tid) * (size_t)n_groups + grp]
                : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (n_groups > 0) {
        issue_x(0, 0);
        uint4 q0a_cur = make_uint4(0u, 0u, 0u, 0u), q0b_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a_cur = make_uint4(0u, 0u, 0u, 0u), q1b_cur = make_uint4(0u, 0u, 0u, 0u);
        half2 s0_cur = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        half2 s1_cur = s0_cur;
        if (qrow0) {
            q0a_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + t * 4));
            q0b_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + 16 + t * 4));
            if (t == 0) s0_cur = __ldg(srow0);
        }
        if (qrow1) {
            q1a_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + t * 4));
            q1b_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + 16 + t * 4));
            if (t == 0) s1_cur = __ldg(srow1);
        }

        const int hi_half = t & 1;
        const int pair_hi = t >> 1;
        const int m_base = wm * 32;

        for (int grp = 0; grp < n_groups; ++grp) {
            const int cur = grp & 1;
            const int nxt = cur ^ 1;
            if (grp + 1 < n_groups) {
                issue_x(nxt, grp + 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            const uint4 q0a = q0a_cur, q0b = q0b_cur;
            const uint4 q1a = q1a_cur, q1b = q1b_cur;
            const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&s0_cur);
            const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&s1_cur);

            if (grp + 1 < n_groups) {
                const int g1 = grp + 1;
                if (qrow0) {
                    q0a_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + g1 * 32 + t * 4));
                    q0b_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + g1 * 32 + 16 + t * 4));
                    if (t == 0) s0_cur = __ldg(srow0 + g1);
                }
                if (qrow1) {
                    q1a_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + g1 * 32 + t * 4));
                    q1b_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + g1 * 32 + 16 + t * 4));
                    if (t == 0) s1_cur = __ldg(srow1 + g1);
                }
            }

            int32_t idot[2][2][4] = {};

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int src_lane = (g << 2) | (ks & 3);
                const uint4 q0t = (ks < 4) ? q0a : q0b;
                const uint4 q1t = (ks < 4) ? q1a : q1b;
                const uint32_t w0_x = __shfl_sync(0xffffffffu, q0t.x, src_lane);
                const uint32_t w0_y = __shfl_sync(0xffffffffu, q0t.y, src_lane);
                const uint32_t w0_z = __shfl_sync(0xffffffffu, q0t.z, src_lane);
                const uint32_t w0_w = __shfl_sync(0xffffffffu, q0t.w, src_lane);
                const uint32_t w0_lo = pair_hi ? w0_y : w0_x;
                const uint32_t w0_hi = pair_hi ? w0_w : w0_z;
                const uint32_t w1_x = __shfl_sync(0xffffffffu, q1t.x, src_lane);
                const uint32_t w1_y = __shfl_sync(0xffffffffu, q1t.y, src_lane);
                const uint32_t w1_z = __shfl_sync(0xffffffffu, q1t.z, src_lane);
                const uint32_t w1_w = __shfl_sync(0xffffffffu, q1t.w, src_lane);
                const uint32_t w1_lo = pair_hi ? w1_y : w1_x;
                const uint32_t w1_hi = pair_hi ? w1_w : w1_z;
                const uint32_t b0_0 = m3tis_mg::unpack4_to_s8x4(w0_lo, hi_half);
                const uint32_t b0_1 = m3tis_mg::unpack4_to_s8x4(w0_hi, hi_half);
                const uint32_t b1_0 = m3tis_mg::unpack4_to_s8x4(w1_lo, hi_half);
                const uint32_t b1_1 = m3tis_mg::unpack4_to_s8x4(w1_hi, hi_half);

                const int k0 = ks * 32 + t * 4;
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int mr = m_base + mt * 16 + g;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur][mr][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_x[cur][mr + 8][k0]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_x[cur][mr][k0 + 16]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_x[cur][mr + 8][k0 + 16]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(idot[mt][0][0]), "+r"(idot[mt][0][1]), "+r"(idot[mt][0][2]), "+r"(idot[mt][0][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b0_1)
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(idot[mt][1][0]), "+r"(idot[mt][1][1]), "+r"(idot[mt][1][2]), "+r"(idot[mt][1][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1)
                    );
                }
            }

            const uint32_t s0e_u = __shfl_sync(0xffffffffu, s0_raw, (2 * t) << 2);
            const uint32_t s0o_u = __shfl_sync(0xffffffffu, s0_raw, (2 * t + 1) << 2);
            const uint32_t s1e_u = __shfl_sync(0xffffffffu, s1_raw, (2 * t) << 2);
            const uint32_t s1o_u = __shfl_sync(0xffffffffu, s1_raw, (2 * t + 1) << 2);
            const half2 s0e = *reinterpret_cast<const half2*>(&s0e_u);
            const half2 s0o = *reinterpret_cast<const half2*>(&s0o_u);
            const half2 s1e = *reinterpret_cast<const half2*>(&s1e_u);
            const half2 s1o = *reinterpret_cast<const half2*>(&s1o_u);
            const float sw0e = __low2float(s0e), of0e = __high2float(s0e);
            const float sw0o = __low2float(s0o), of0o = __high2float(s0o);
            const float sw1e = __low2float(s1e), of1e = __high2float(s1e);
            const float sw1o = __low2float(s1o), of1o = __high2float(s1o);

#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int mr = m_base + mt * 16 + g;
                const float gs_lo = sh_gsum[cur][mr];
                const float gs_hi = sh_gsum[cur][mr + 8];
                facc[mt][0][0] = fmaf(sw0e, fmaf(of0e, gs_lo, (float)idot[mt][0][0]), facc[mt][0][0]);
                facc[mt][0][1] = fmaf(sw0o, fmaf(of0o, gs_lo, (float)idot[mt][0][1]), facc[mt][0][1]);
                facc[mt][0][2] = fmaf(sw0e, fmaf(of0e, gs_hi, (float)idot[mt][0][2]), facc[mt][0][2]);
                facc[mt][0][3] = fmaf(sw0o, fmaf(of0o, gs_hi, (float)idot[mt][0][3]), facc[mt][0][3]);
                facc[mt][1][0] = fmaf(sw1e, fmaf(of1e, gs_lo, (float)idot[mt][1][0]), facc[mt][1][0]);
                facc[mt][1][1] = fmaf(sw1o, fmaf(of1o, gs_lo, (float)idot[mt][1][1]), facc[mt][1][1]);
                facc[mt][1][2] = fmaf(sw1e, fmaf(of1e, gs_hi, (float)idot[mt][1][2]), facc[mt][1][2]);
                facc[mt][1][3] = fmaf(sw1o, fmaf(of1o, gs_hi, (float)idot[mt][1][3]), facc[mt][1][3]);
            }
            if (grp + 1 < n_groups) __syncthreads();
        }
    }

    const int m_base = wm * 32;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int row0 = r0 + m_base + mt * 16 + g;
        const int row1 = row0 + 8;
        const float sc_r0 = (row0 < rows) ? act_scale[row0] : 0.0f;
        const float sc_r1 = (row1 < rows) ? act_scale[row1] : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (row0 < rows) {
                if (col0 < N) {
                    const float v = m3tis_mg::apply_softcap(facc[mt][nt][0] * sc_r0, out_mult, softcap);
                    const size_t idx = (size_t)row0 * out_stride + col0;
                    if (out_f32) static_cast<float*>(out)[idx] = v;
                    else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
                }
                if (col1 < N) {
                    const float v = m3tis_mg::apply_softcap(facc[mt][nt][1] * sc_r0, out_mult, softcap);
                    const size_t idx = (size_t)row0 * out_stride + col1;
                    if (out_f32) static_cast<float*>(out)[idx] = v;
                    else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
                }
            }
            if (row1 < rows) {
                if (col0 < N) {
                    const float v = m3tis_mg::apply_softcap(facc[mt][nt][2] * sc_r1, out_mult, softcap);
                    const size_t idx = (size_t)row1 * out_stride + col0;
                    if (out_f32) static_cast<float*>(out)[idx] = v;
                    else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
                }
                if (col1 < N) {
                    const float v = m3tis_mg::apply_softcap(facc[mt][nt][3] * sc_r1, out_mult, softcap);
                    const size_t idx = (size_t)row1 * out_stride + col1;
                    if (out_f32) static_cast<float*>(out)[idx] = v;
                    else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Native `fractional_q4` (gs=256) W4A16 Linear Kernels (DFlash-2 & Ablation)
// -----------------------------------------------------------------------------

// Vectorized 128-bit BF16-activation GEMV on `Fq4Weight` (`rows = 1..4`, `K % 256 == 0`).
// Launch: grid((N + 3) / 4, (rows + 3) / 4, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_mg_fq4_w4a16_gemv(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t n_offset,
    int32_t out_f32,
    float out_mult,
    float softcap
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int r0 = blockIdx.y * 4;
    const int nr = min(4, rows - r0);
    if (nr <= 0) return;

    const int n_groups = K >> 8;
    const size_t w_row = (size_t)(n + n_offset);
    const uint32_t* qrow = qdata + w_row * (size_t)(K >> 3);
    const half2* srow = scales + w_row * (size_t)n_groups;
    const bool x_aligned16 = ((((uintptr_t)x) & 15u) == 0u) && ((x_stride & 7) == 0);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < n_groups; ++g) {
        const half2 so = __ldg(srow + g);
        const float sw = __low2float(so);
        const float zr = __high2float(so) * sw;
        const uint32_t w8 = __ldg(qrow + g * 32 + lane);
        float wv[8];
        // Round dequantized weights to BF16 to match `packed_quant_config.json` & `w4a16_tc16`.
        m3tis_mg::decode_q4_x8_bf16r(w8, sw, zr, wv);
        const int k_off = g * 256 + lane * 8;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < nr) {
                const __nv_bfloat16* xp = x + (size_t)(r0 + r) * (size_t)x_stride + k_off;
                float d = acc[r];
                if (x_aligned16) {
                    const uint4 xu = *reinterpret_cast<const uint4*>(xp);
                    const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
#pragma unroll
                    for (int j = 0; j < 8; ++j) d = fmaf(m3tis_mg::bf(xh[j]), wv[j], d);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) d = fmaf(m3tis_mg::bf(xp[j]), wv[j], d);
                }
                acc[r] = d;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < nr) {
            float s = m3tis_mg::warp_sum(acc[r]);
            if (lane == 0) {
                s = m3tis_mg::apply_softcap(s, out_mult, softcap);
                const size_t idx = (size_t)(r0 + r) * (size_t)out_stride + (size_t)n;
                if (out_f32) static_cast<float*>(out)[idx] = s;
                else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(s);
            }
        }
    }
}

// Double-buffered sm_86 BF16 Tensor Core W4A16 GEMM (`rows >= 2`, `K % 256 == 0`, DFlash-2 `propose`!).
// Uses `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `K_STEP = 128` (2 steps per 256-group).
// Launch: grid((N + 63) / 64, (rows + 15) / 16, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_mg_fq4_w4a16_tc16(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const uint32_t* __restrict__ qdata,
    const half2* __restrict__ scales,
    void* __restrict__ out,
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t n_offset,
    int32_t out_f32,
    float out_mult,
    float softcap
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 64 + warp * 16;
    const int r0 = blockIdx.y * 16;
    if (r0 >= rows) return;

    __shared__ __align__(16) __nv_bfloat16 sh_x[2][16][136]; // 8.5 KiB
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const int n_groups = K >> 8;
    const int n_halves = K >> 7; // K / 128
    const int n_row0 = n0 + g;
    const int n_row1 = n0 + 8 + g;
    const uint32_t* qrow0 = (n_row0 < N) ? (qdata + (size_t)(n_row0 + n_offset) * (size_t)(K >> 3)) : nullptr;
    const uint32_t* qrow1 = (n_row1 < N) ? (qdata + (size_t)(n_row1 + n_offset) * (size_t)(K >> 3)) : nullptr;
    const half2* srow0 = (n_row0 < N) ? (scales + (size_t)(n_row0 + n_offset) * (size_t)n_groups) : nullptr;
    const half2* srow1 = (n_row1 < N) ? (scales + (size_t)(n_row1 + n_offset) * (size_t)n_groups) : nullptr;

    const int lx_r = tid >> 3;       // 0..15
    const int lx_c = (tid & 7) << 3; // 0, 8, ..., 56 (bf16 elements)
    const uint32_t sel_b10 = 0x4400u | ((uint32_t)t << 4) | (uint32_t)(t + 4);
    const bool valid_x = (r0 + lx_r < rows);
    const bool has_hi = (r0 + 8 < rows);

    if (!valid_x) {
        *reinterpret_cast<uint4*>(&sh_x[0][lx_r][lx_c])      = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_x[0][lx_r][64 + lx_c]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_x[1][lx_r][lx_c])      = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_x[1][lx_r][64 + lx_c]) = make_uint4(0u, 0u, 0u, 0u);
    }

    auto load_x_stage = [&](int stg, int h) {
        if (valid_x) {
            const __nv_bfloat16* xp = x + (size_t)(r0 + lx_r) * (size_t)x_stride + (size_t)h * 128 + lx_c;
            *reinterpret_cast<uint4*>(&sh_x[stg][lx_r][lx_c])      = *reinterpret_cast<const uint4*>(xp);
            *reinterpret_cast<uint4*>(&sh_x[stg][lx_r][64 + lx_c]) = *reinterpret_cast<const uint4*>(xp + 64);
        }
    };

    if (n_halves > 0) {
        load_x_stage(0, 0);
        uint4 q0_cur = make_uint4(0u, 0u, 0u, 0u), q1_cur = make_uint4(0u, 0u, 0u, 0u);
        half2 s0_cur = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        half2 s1_cur = s0_cur;
        if (qrow0) {
            q0_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + t * 4));
            s0_cur = __ldg(srow0);
        }
        if (qrow1) {
            q1_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + t * 4));
            s1_cur = __ldg(srow1);
        }
        __syncthreads();

        for (int h = 0; h < n_halves; ++h) {
            const int cur = h & 1;
            const int nxt = cur ^ 1;
            const uint4 q0 = q0_cur, q1 = q1_cur;
            const float sc0 = __low2float(s0_cur), zr0 = __high2float(s0_cur) * sc0;
            const float sc1 = __low2float(s1_cur), zr1 = __high2float(s1_cur) * sc1;

            if (h + 1 < n_halves) {
                const int h1 = h + 1;
                load_x_stage(nxt, h1);
                if (qrow0) {
                    q0_cur = __ldg(reinterpret_cast<const uint4*>(qrow0 + h1 * 16 + t * 4));
                    if ((h1 & 1) == 0) s0_cur = __ldg(srow0 + (h1 >> 1));
                }
                if (qrow1) {
                    q1_cur = __ldg(reinterpret_cast<const uint4*>(qrow1 + h1 * 16 + t * 4));
                    if ((h1 & 1) == 0) s1_cur = __ldg(srow1 + (h1 >> 1));
                }
            }

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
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
                    m3tis_mg::decode_q4_pair_to_bf16x2(q0lo, q0hi, sel_b10, sc0, zr0, b0, b1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
                {
                    uint32_t b0, b1;
                    m3tis_mg::decode_q4_pair_to_bf16x2(q1lo, q1hi, sel_b10, sc1, zr1, b0, b1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            if (h + 1 < n_halves) __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n0 + nt * 8 + 2 * t;
        const int col1 = col0 + 1;
        const int row0 = r0 + g;
        const int row1 = r0 + g + 8;
        if (row0 < rows) {
            if (col0 < N) {
                const float v = m3tis_mg::apply_softcap(acc[nt][0], out_mult, softcap);
                const size_t idx = (size_t)row0 * out_stride + col0;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
            }
            if (col1 < N) {
                const float v = m3tis_mg::apply_softcap(acc[nt][1], out_mult, softcap);
                const size_t idx = (size_t)row0 * out_stride + col1;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
            }
        }
        if (row1 < rows) {
            if (col0 < N) {
                const float v = m3tis_mg::apply_softcap(acc[nt][2], out_mult, softcap);
                const size_t idx = (size_t)row1 * out_stride + col0;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
            }
            if (col1 < N) {
                const float v = m3tis_mg::apply_softcap(acc[nt][3], out_mult, softcap);
                const size_t idx = (size_t)row1 * out_stride + col1;
                if (out_f32) static_cast<float*>(out)[idx] = v;
                else static_cast<__nv_bfloat16*>(out)[idx] = m3tis_mg::tobf(v);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Muse-Glimmer RMSNorms, Attention Gate, QK-Norm/RoPE/KV-Write, & Attention
// -----------------------------------------------------------------------------

// MuseGlimmerTextCenteredRMSNorm (`centered != 0`: `(1.0 + w)`) or standard `MuseGlimmerRMSNorm` (`centered == 0`: `w`).
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void m3tis_mg_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t dim,
    float eps,
    int32_t centered
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[8];

    const __nv_bfloat16* xr = x + (size_t)r * (size_t)dim;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = m3tis_mg::bf(xr[i]);
        sq = fmaf(v, v, sq);
    }
    sq = m3tis_mg::warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_mg::warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    __nv_bfloat16* dst = out + (size_t)r * (size_t)dim;
    for (int i = tid; i < dim; i += 256) {
        const float wi = centered ? (1.0f + m3tis_mg::bf(w[i])) : m3tis_mg::bf(w[i]);
        dst[i] = m3tis_mg::tobf((m3tis_mg::bf(xr[i]) * inv) * wi);
    }
}

// Fused centered post-norm + in-place residual add:
//   `residual[r, i] = bf16(residual[r, i] + bf16((h[r, i] * rsqrt(mean(h^2) + post_eps)) * (1.0 + w[i])))`
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void m3tis_mg_post_norm_add(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ w,
    int32_t rows,
    int32_t dim,
    float post_eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[8];

    const __nv_bfloat16* hr = h + (size_t)r * (size_t)dim;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = m3tis_mg::bf(hr[i]);
        sq = fmaf(v, v, sq);
    }
    sq = m3tis_mg::warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_mg::warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)dim + post_eps);
    }
    __syncthreads();
    const float inv = smem[0];

    __nv_bfloat16* dst = residual + (size_t)r * (size_t)dim;
    for (int i = tid; i < dim; i += 256) {
        const float nh = m3tis_mg::bf(m3tis_mg::tobf((m3tis_mg::bf(hr[i]) * inv) * (1.0f + m3tis_mg::bf(w[i]))));
        dst[i] = m3tis_mg::tobf(m3tis_mg::bf(dst[i]) + nh);
    }
}

// Attention output gate: `out[r, i] = bf16(attn[r, i] * sigmoid(qkvg[r, gate_col_off + i]))`.
// Launch: grid(rows, (q_dim + 255) / 256, 1), block(256, 1, 1)
__global__ void m3tis_mg_sigmoid_gate_mul(
    const __nv_bfloat16* __restrict__ attn,
    const __nv_bfloat16* __restrict__ qkvg,
    int32_t qkvg_stride,
    int32_t gate_col_off,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t q_dim
) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || c >= q_dim) return;
    const float a = m3tis_mg::bf(attn[(size_t)r * (size_t)q_dim + c]);
    const float g = m3tis_mg::bf(qkvg[(size_t)r * (size_t)qkvg_stride + gate_col_off + c]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[(size_t)r * (size_t)q_dim + c] = m3tis_mg::tobf(a * sig);
}

// Local SWA layer: weightless QK-norm + rotate-half RoPE (double-precision angle, theta=500000)
// + write K & V into BF16 ring buffer `[ring_cap, kvh, 128]` at slot `(pos0 + r) % ring_cap`.
// `qkvg[M, qkvg_stride]` layout: Q `[0..q_dim)`, K `[q_dim..q_dim+kv_dim)`, V `[q_dim+kv_dim..q_dim+2*kv_dim)`.
// Launch: grid(M, qh + kvh, 1), block(64, 1, 1)
__global__ void m3tis_mg_qk_norm_rope_swa_write(
    const __nv_bfloat16* __restrict__ qkvg,
    int32_t qkvg_stride,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ ring_k,
    __nv_bfloat16* __restrict__ ring_v,
    int32_t qh,
    int32_t kvh,
    int32_t ring_cap,
    int64_t pos0,
    float eps,
    float theta,
    const int64_t* __restrict__ ctrl_ptr
) {
    __shared__ float red[2];
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..63
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];
    const int64_t p = pos0 + r;
    const int q_dim = qh * m3tis_mg::HD;
    const int kv_dim = kvh * m3tis_mg::HD;
    const __nv_bfloat16* row = qkvg + (size_t)r * (size_t)qkvg_stride;

    const bool is_q = (h < qh);
    const __nv_bfloat16* src = is_q ? (row + h * m3tis_mg::HD) : (row + q_dim + (h - qh) * m3tis_mg::HD);
    const float a = m3tis_mg::bf(src[d]);
    const float b = m3tis_mg::bf(src[d + 64]);
    float s = m3tis_mg::warp_sum(a * a + b * b);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    const float rinv = rsqrtf((red[0] + red[1]) * (1.0f / 128.0f) + eps);
    __syncthreads();

    const float na = m3tis_mg::bf(m3tis_mg::tobf(a * rinv));
    const float nb = m3tis_mg::bf(m3tis_mg::tobf(b * rinv));
    const double inv_freq = pow((double)theta, -2.0 * (double)d / 128.0);
    double ang = (double)p * inv_freq;
    ang -= floor(ang * 0.15915494309189533577) * 6.2831853071795864769;
    float sn, cs;
    sincosf((float)ang, &sn, &cs);
    const float r0 = na * cs - nb * sn;
    const float r1 = nb * cs + na * sn;

    if (is_q) {
        __nv_bfloat16* dst = q_out + (size_t)r * (size_t)q_dim + h * m3tis_mg::HD;
        dst[d] = m3tis_mg::tobf(r0);
        dst[d + 64] = m3tis_mg::tobf(r1);
    } else {
        const int kh = h - qh;
        const int slot = (int)(p % ring_cap);
        __nv_bfloat16* kd = ring_k + (size_t)slot * (size_t)kv_dim + kh * m3tis_mg::HD;
        kd[d] = m3tis_mg::tobf(r0);
        kd[d + 64] = m3tis_mg::tobf(r1);

        const __nv_bfloat16* vs = row + q_dim + kv_dim + kh * m3tis_mg::HD;
        __nv_bfloat16* vd = ring_v + (size_t)slot * (size_t)kv_dim + kh * m3tis_mg::HD;
        vd[d] = vs[d];
        vd[d + 64] = vs[d + 64];
    }
}

// Global NoPE layer: weightless QK-norm (NO RoPE!) + write K & V into global KV cache
// (either QAT `fractional_q4` gs=32 when `kv_q4 != 0` or BF16 when `kv_q4 == 0`).
// Launch: grid(M, qh + kvh, 1), block(32, 1, 1) — 1 warp per head!
__global__ void m3tis_mg_qk_norm_nope_global_write(
    const __nv_bfloat16* __restrict__ qkvg,
    int32_t qkvg_stride,
    __nv_bfloat16* __restrict__ q_out,
    void* __restrict__ k_cache,     // uint16_t[max_ctx, kvh, 32] (if kv_q4) OR bf16[max_ctx, kvh, 128]
    half2* __restrict__ k_scales,   // [max_ctx, kvh, 4] (if kv_q4, else nullptr)
    void* __restrict__ v_cache,     // uint16_t[max_ctx, kvh, 32] (if kv_q4) OR bf16[max_ctx, kvh, 128]
    half2* __restrict__ v_scales,   // [max_ctx, kvh, 4] (if kv_q4, else nullptr)
    int32_t qh,
    int32_t kvh,
    int32_t max_ctx,
    int64_t pos0,
    float eps,
    int32_t kv_q4,
    const int64_t* __restrict__ ctrl_ptr
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 4 elements [lane*4 .. lane*4+3]
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];
    const int64_t p = pos0 + r;
    const int q_dim = qh * m3tis_mg::HD;
    const int kv_dim = kvh * m3tis_mg::HD;
    const __nv_bfloat16* row = qkvg + (size_t)r * (size_t)qkvg_stride;

    const bool is_q = (h < qh);
    const __nv_bfloat16* src = is_q
        ? (row + h * m3tis_mg::HD + lane * 4)
        : (row + q_dim + (h - qh) * m3tis_mg::HD + lane * 4);
    const float x0 = m3tis_mg::bf(src[0]);
    const float x1 = m3tis_mg::bf(src[1]);
    const float x2 = m3tis_mg::bf(src[2]);
    const float x3 = m3tis_mg::bf(src[3]);
    float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    sq = m3tis_mg::warp_sum(sq);
    const float rinv = rsqrtf(sq * (1.0f / 128.0f) + eps);

    const __nv_bfloat16 b0 = m3tis_mg::tobf(x0 * rinv);
    const __nv_bfloat16 b1 = m3tis_mg::tobf(x1 * rinv);
    const __nv_bfloat16 b2 = m3tis_mg::tobf(x2 * rinv);
    const __nv_bfloat16 b3 = m3tis_mg::tobf(x3 * rinv);

    if (is_q) {
        __nv_bfloat16* dst = q_out + (size_t)r * (size_t)q_dim + h * m3tis_mg::HD + lane * 4;
        dst[0] = b0; dst[1] = b1; dst[2] = b2; dst[3] = b3;
        return;
    }

    if (p < 0 || p >= max_ctx) return;
    const int kh = h - qh;
    const __nv_bfloat16* vs = row + q_dim + kv_dim + kh * m3tis_mg::HD + lane * 4;

    if (kv_q4) {
        const size_t head_idx = (size_t)p * (size_t)kvh + (size_t)kh;
        m3tis_mg::quant_head_fq4_gs32(
            m3tis_mg::bf(b0), m3tis_mg::bf(b1), m3tis_mg::bf(b2), m3tis_mg::bf(b3),
            static_cast<uint16_t*>(k_cache) + head_idx * 32,
            k_scales + head_idx * 4,
            lane
        );
        m3tis_mg::quant_head_fq4_gs32(
            m3tis_mg::bf(vs[0]), m3tis_mg::bf(vs[1]), m3tis_mg::bf(vs[2]), m3tis_mg::bf(vs[3]),
            static_cast<uint16_t*>(v_cache) + head_idx * 32,
            v_scales + head_idx * 4,
            lane
        );
    } else {
        __nv_bfloat16* kd = static_cast<__nv_bfloat16*>(k_cache) + (size_t)p * (size_t)kv_dim + kh * m3tis_mg::HD + lane * 4;
        __nv_bfloat16* vd = static_cast<__nv_bfloat16*>(v_cache) + (size_t)p * (size_t)kv_dim + kh * m3tis_mg::HD + lane * 4;
        kd[0] = b0; kd[1] = b1; kd[2] = b2; kd[3] = b3;
        vd[0] = vs[0]; vd[1] = vs[1]; vd[2] = vs[2]; vd[3] = vs[3];
    }
}

// Split-KV FlashDecoding Part 1 for Local SWA-2048 layers (BF16 ring KV, GQA 16:1 via 4-head tiles).
// Attends `[max(0, p - (sliding_window - 1)) ..= p]` reading from `ring_k/ring_v[ring_cap, kvh, 128]`.
// Launch: grid(kvh * ceil((qh/kvh)/4), SWA_SPLITS=16, (M + 7) / 8), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_mg_swa_attn_part(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ ring_k,
    const __nv_bfloat16* __restrict__ ring_v,
    int32_t M,
    int32_t qh,
    int32_t kvh,
    int32_t ring_cap,
    int32_t sliding_win,
    int64_t pos0,
    float scale,
    float* __restrict__ pm,    // [M, qh, SWA_SPLITS]
    float* __restrict__ pl,    // [M, qh, SWA_SPLITS]
    float* __restrict__ pacc,  // [M, qh, SWA_SPLITS, 128]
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
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];

    const int qw = qh * m3tis_mg::HD;
    const int kvw = kvh * m3tis_mg::HD;
    const int64_t p = pos0 + j;
    int64_t lo = p - (int64_t)(sliding_win - 1);
    if (lo < 0) lo = 0;
    const int64_t T = p - lo + 1;
    const int64_t L = (T + m3tis_mg::SWA_SPLITS - 1) / m3tis_mg::SWA_SPLITS;
    const int64_t n0 = (int64_t)c * L;
    const int64_t n1 = (n0 + L < T) ? (n0 + L) : T;

    float qv[4][4], m[4], l[4], acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h0 + h < gqa) {
            const __nv_bfloat16* qp = q + (size_t)j * (size_t)qw + (kh * gqa + h0 + h) * m3tis_mg::HD + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) qv[h][i] = m3tis_mg::bf(qp[i]) * scale;
        }
        m[h] = -INFINITY;
        l[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;
    }

    for (int64_t n = n0; n < n1; ++n) {
        const int slot = (int)((lo + n) % ring_cap);
        const uint2 ku = *reinterpret_cast<const uint2*>(ring_k + (size_t)slot * (size_t)kvw + kh * m3tis_mg::HD + lane * 4);
        const uint2 vu = *reinterpret_cast<const uint2*>(ring_v + (size_t)slot * (size_t)kvw + kh * m3tis_mg::HD + lane * 4);
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
        const float2 kf0 = __bfloat1622float2(kb2[0]);
        const float2 kf1 = __bfloat1622float2(kb2[1]);
        const float2 vf0 = __bfloat1622float2(vb2[0]);
        const float2 vf1 = __bfloat1622float2(vb2[1]);

#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h0 + h >= gqa) break;
            float d = fmaf(qv[h][0], kf0.x, fmaf(qv[h][1], kf0.y, fmaf(qv[h][2], kf1.x, qv[h][3] * kf1.y)));
            d = m3tis_mg::warp_sum(d);
            const float mn = fmaxf(m[h], d);
            const float corr = expf(m[h] - mn);
            const float pe = expf(d - mn);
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
        const size_t at = ((size_t)j * (size_t)qh + (size_t)(kh * gqa + h0 + h)) * m3tis_mg::SWA_SPLITS + c;
        float* pa = pacc + at * m3tis_mg::HD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) pa[i] = acc[h][i];
        if (lane == 0) {
            pm[at] = m[h];
            pl[at] = l[h];
        }
    }
}

// Split-KV FlashDecoding Part 1 for Global NoPE layers (QAT `fractional_q4` gs=32 OR BF16 KV).
// Attends `[0 ..= p]` with `GLOBAL_SPLITS = 32` for high occupancy across 1K..1M contexts!
// Launch: grid(kvh * ceil((qh/kvh)/4), GLOBAL_SPLITS=32, (M + 7) / 8), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_mg_global_attn_part(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache,
    const half2* __restrict__ k_scales,
    const void* __restrict__ v_cache,
    const half2* __restrict__ v_scales,
    int32_t M,
    int32_t qh,
    int32_t kvh,
    int64_t pos0,
    float scale,
    int32_t kv_q4,
    float* __restrict__ pm,    // [M, qh, GLOBAL_SPLITS]
    float* __restrict__ pl,    // [M, qh, GLOBAL_SPLITS]
    float* __restrict__ pacc,  // [M, qh, GLOBAL_SPLITS, 128]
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
    if (ctrl_ptr != nullptr) pos0 = ctrl_ptr[0];

    const int qw = qh * m3tis_mg::HD;
    const int kvw = kvh * m3tis_mg::HD;
    const int64_t p = pos0 + j;
    const int64_t T = p + 1;
    const int64_t L = (T + m3tis_mg::GLOBAL_SPLITS - 1) / m3tis_mg::GLOBAL_SPLITS;
    const int64_t n0 = (int64_t)c * L;
    const int64_t n1 = (n0 + L < T) ? (n0 + L) : T;

    float qv[4][4], m[4], l[4], acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h0 + h < gqa) {
            const __nv_bfloat16* qp = q + (size_t)j * (size_t)qw + (kh * gqa + h0 + h) * m3tis_mg::HD + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) qv[h][i] = m3tis_mg::bf(qp[i]) * scale;
        }
        m[h] = -INFINITY;
        l[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;
    }

    const int grp = lane >> 3; // 0..3 -> 32-element group inside head_dim=128

    if (kv_q4) {
        const uint16_t* kq_base = static_cast<const uint16_t*>(k_cache);
        const uint16_t* vq_base = static_cast<const uint16_t*>(v_cache);
        for (int64_t t = n0; t < n1; ++t) {
            const size_t head_idx = (size_t)t * (size_t)kvh + (size_t)kh;
            const uint32_t kq = static_cast<uint32_t>(__ldg(kq_base + head_idx * 32 + lane));
            const uint32_t vq = static_cast<uint32_t>(__ldg(vq_base + head_idx * 32 + lane));
            const half2 ks = __ldg(k_scales + head_idx * 4 + grp);
            const half2 vs = __ldg(v_scales + head_idx * 4 + grp);
            const float ksc = __low2float(ks), kzr = __high2float(ks) * ksc;
            const float vsc = __low2float(vs), vzr = __high2float(vs) * vsc;

            const float k0 = fmaf(__uint_as_float(m3tis_mg::lop3_ea(kq, 0x0000000Fu, 0x4B000000u)) - 8388608.0f, ksc, kzr);
            const float k1 = fmaf(__uint_as_float(m3tis_mg::lop3_ea(kq, 0x000000F0u, 0x49000000u)) - 524288.0f,  ksc, kzr);
            const float k2 = fmaf(__uint_as_float(m3tis_mg::lop3_ea(kq, 0x00000F00u, 0x47000000u)) - 32768.0f,   ksc, kzr);
            const float k3 = fmaf(__uint_as_float(m3tis_mg::lop3_ea(kq, 0x0000F000u, 0x45000000u)) - 2048.0f,    ksc, kzr);

            const float v0 = fmaf(__uint_as_float(m3tis_mg::lop3_ea(vq, 0x0000000Fu, 0x4B000000u)) - 8388608.0f, vsc, vzr);
            const float v1 = fmaf(__uint_as_float(m3tis_mg::lop3_ea(vq, 0x000000F0u, 0x49000000u)) - 524288.0f,  vsc, vzr);
            const float v2 = fmaf(__uint_as_float(m3tis_mg::lop3_ea(vq, 0x00000F00u, 0x47000000u)) - 32768.0f,   vsc, vzr);
            const float v3 = fmaf(__uint_as_float(m3tis_mg::lop3_ea(vq, 0x0000F000u, 0x45000000u)) - 2048.0f,    vsc, vzr);

#pragma unroll
            for (int h = 0; h < 4; ++h) {
                if (h0 + h >= gqa) break;
                float d = fmaf(qv[h][0], k0, fmaf(qv[h][1], k1, fmaf(qv[h][2], k2, qv[h][3] * k3)));
                d = m3tis_mg::warp_sum(d);
                const float mn = fmaxf(m[h], d);
                const float corr = expf(m[h] - mn);
                const float pe = expf(d - mn);
                l[h] = l[h] * corr + pe;
                acc[h][0] = fmaf(pe, v0, acc[h][0] * corr);
                acc[h][1] = fmaf(pe, v1, acc[h][1] * corr);
                acc[h][2] = fmaf(pe, v2, acc[h][2] * corr);
                acc[h][3] = fmaf(pe, v3, acc[h][3] * corr);
                m[h] = mn;
            }
        }
    } else {
        const __nv_bfloat16* kb_base = static_cast<const __nv_bfloat16*>(k_cache);
        const __nv_bfloat16* vb_base = static_cast<const __nv_bfloat16*>(v_cache);
        for (int64_t t = n0; t < n1; ++t) {
            const uint2 ku = *reinterpret_cast<const uint2*>(kb_base + (size_t)t * (size_t)kvw + kh * m3tis_mg::HD + lane * 4);
            const uint2 vu = *reinterpret_cast<const uint2*>(vb_base + (size_t)t * (size_t)kvw + kh * m3tis_mg::HD + lane * 4);
            const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
            const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
            const float2 kf0 = __bfloat1622float2(kb2[0]);
            const float2 kf1 = __bfloat1622float2(kb2[1]);
            const float2 vf0 = __bfloat1622float2(vb2[0]);
            const float2 vf1 = __bfloat1622float2(vb2[1]);

#pragma unroll
            for (int h = 0; h < 4; ++h) {
                if (h0 + h >= gqa) break;
                float d = fmaf(qv[h][0], kf0.x, fmaf(qv[h][1], kf0.y, fmaf(qv[h][2], kf1.x, qv[h][3] * kf1.y)));
                d = m3tis_mg::warp_sum(d);
                const float mn = fmaxf(m[h], d);
                const float corr = expf(m[h] - mn);
                const float pe = expf(d - mn);
                l[h] = l[h] * corr + pe;
                acc[h][0] = fmaf(pe, vf0.x, acc[h][0] * corr);
                acc[h][1] = fmaf(pe, vf0.y, acc[h][1] * corr);
                acc[h][2] = fmaf(pe, vf1.x, acc[h][2] * corr);
                acc[h][3] = fmaf(pe, vf1.y, acc[h][3] * corr);
                m[h] = mn;
            }
        }
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h0 + h >= gqa) break;
        const size_t at = ((size_t)j * (size_t)qh + (size_t)(kh * gqa + h0 + h)) * m3tis_mg::GLOBAL_SPLITS + c;
        float* pa = pacc + at * m3tis_mg::HD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) pa[i] = acc[h][i];
        if (lane == 0) {
            pm[at] = m[h];
            pl[at] = l[h];
        }
    }
}

// Merge `n_splits` chunks (`16` for SWA, `32` for Global) into BF16 attention output `[M, qh, 128]`.
// Launch: grid(M, qh, 1), block(128, 1, 1)
__global__ void m3tis_mg_attn_merge(
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    const float* __restrict__ pacc,
    __nv_bfloat16* __restrict__ out,
    int32_t qh,
    int32_t n_splits
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const size_t base = ((size_t)r * (size_t)qh + (size_t)h) * (size_t)n_splits;
    float m = -INFINITY;
    for (int c = 0; c < n_splits; ++c) m = fmaxf(m, pm[base + c]);
    float l = 0.0f;
    float a = 0.0f;
    for (int c = 0; c < n_splits; ++c) {
        const float ls = pl[base + c];
        if (ls > 0.0f) {
            const float w = expf(pm[base + c] - m);
            l += ls * w;
            a += pacc[(base + c) * m3tis_mg::HD + d] * w;
        }
    }
    const float val = (l > 0.0f) ? (a / l) : 0.0f;
    out[((size_t)r * (size_t)qh + (size_t)h) * m3tis_mg::HD + d] = m3tis_mg::tobf(val);
}

// Copy hidden states `x[rows, D]` into DFlash-2 concatenated tap buffer `taps[rows, n_taps * D]` at `slot`.
// Launch: grid(rows, (D + 255) / 256, 1), block(256, 1, 1)
__global__ void m3tis_mg_copy_tap(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ taps,
    int32_t rows,
    int32_t D,
    int32_t n_taps,
    int32_t slot
) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || c >= D) return;
    taps[(size_t)r * (size_t)(n_taps * D) + (size_t)slot * (size_t)D + c] = x[(size_t)r * (size_t)D + c];
}

// 2-stage deterministic FP32 argmax (`rows >= 1`, `parts = 128`).
// Stage 1: grid(parts, rows, 1), block(256, 1, 1)
__global__ void m3tis_mg_argmax_part(
    const float* __restrict__ logits,
    int32_t vocab,
    int32_t parts,
    float* __restrict__ pval,
    int32_t* __restrict__ pidx
) {
    const int part = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sv[8];
    __shared__ int32_t si[8];

    const int chunk = (vocab + parts - 1) / parts;
    const int lo = part * chunk;
    const int hi = min(vocab, lo + chunk);
    const float* row = logits + (size_t)r * (size_t)vocab;

    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += 256) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float tv = (lane < 8) ? sv[lane] : -INFINITY;
        int32_t ti = (lane < 8) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, tv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ti, o);
            if (ov > tv || (ov == tv && oi < ti)) {
                tv = ov;
                ti = oi;
            }
        }
        if (lane == 0) {
            pval[(size_t)r * (size_t)parts + part] = tv;
            pidx[(size_t)r * (size_t)parts + part] = ti;
        }
    }
}

// Stage 2: grid(rows, 1, 1), block(128, 1, 1) (`parts <= 128`)
__global__ void m3tis_mg_argmax_merge(
    const float* __restrict__ pval,
    const int32_t* __restrict__ pidx,
    int32_t parts,
    int32_t* __restrict__ out_idx
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sv[4];
    __shared__ int32_t si[4];

    float bv = (tid < parts) ? pval[(size_t)r * (size_t)parts + tid] : -INFINITY;
    int32_t bi = (tid < parts) ? pidx[(size_t)r * (size_t)parts + tid] : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float tv = (lane < 4) ? sv[lane] : -INFINITY;
        int32_t ti = (lane < 4) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, tv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ti, o);
            if (ov > tv || (ov == tv && oi < ti)) {
                tv = ov;
                ti = oi;
            }
        }
        if (lane == 0) out_idx[r] = ti;
    }
}

// -----------------------------------------------------------------------------
// 6. Muse-Glimmer ViT-G/14 Vision Encoder Helpers
// -----------------------------------------------------------------------------

// Dequantize `int4_affine` (group_size = 32) packed weight `[N, K/2] u8` + `scale/min [N, K/32] f16`
// into `[N, K] bf16`. Low nibble = even col, high nibble = odd col; `w = bf16(q * scale + min)`.
// Launch: grid((N * (K / 2) + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_mg_dequant_q4_affine_gs32_bf16(
    const uint8_t* __restrict__ packed,
    const __half* __restrict__ scale,
    const __half* __restrict__ min_val,
    __nv_bfloat16* __restrict__ out,
    int32_t n,
    int32_t k
) {
    const size_t half_k = (size_t)(k >> 1);
    const size_t total = (size_t)n * half_k;
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;

    const size_t row = idx / half_k;
    const size_t byte_col = idx - row * half_k;
    const size_t col0 = byte_col << 1;
    const size_t grp = col0 >> 5; // group_size = 32; col0 & col0+1 always share the same group
    const size_t gs_idx = row * (size_t)(k >> 5) + grp;

    const uint8_t b = packed[idx];
    const float sc = __half2float(scale[gs_idx]);
    const float mn = __half2float(min_val[gs_idx]);
    const float q0 = (float)(b & 0x0Fu);
    const float q1 = (float)(b >> 4);

    const size_t out_base = row * (size_t)k + col0;
    out[out_base]     = m3tis_mg::tobf(fmaf(q0, sc, mn));
    out[out_base + 1] = m3tis_mg::tobf(fmaf(q1, sc, mn));
}

// Dequantize `int8_symmetric` (group_size = 32) weight `[N, K] i8` + `scale [N, K/32] f16`
// into `[N, K] bf16`: `w = bf16(float(q) * scale)`.
// Launch: grid((N * K + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_mg_dequant_i8_sym_gs32_bf16(
    const int8_t* __restrict__ weight,
    const __half* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int32_t n,
    int32_t k
) {
    const size_t total = (size_t)n * (size_t)k;
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;

    const size_t row = idx / (size_t)k;
    const size_t col = idx - row * (size_t)k;
    const size_t gs_idx = row * (size_t)(k >> 5) + (col >> 5);
    const float w = (float)weight[idx] * __half2float(scale[gs_idx]);
    out[idx] = m3tis_mg::tobf(w);
}

// In-place 2D axial Vision RoPE for Muse-Glimmer ViT-G/14 (`rotate_half`, `hd % 4 == 0`, `hd = 96`).
// `q, k`: `[rows, nh, hd]` BF16 (in-place).
// `pos_wh`: `[rows, 2]` i32 = `(w + 1, h + 1)` (1-indexed, width first, height second, matching
// `get_vision_position_ids(grid_thw, 1).flip(-1) + 1`, indexed into window order).
// Matches HF `MuseGlimmerVisionRotaryEmbedding` (cos/sin rounded to BF16 before `apply_rotary_pos_emb_vision`).
// Launch: grid(rows, nh, 1), block(hd / 2, 1, 1)
__global__ void m3tis_mg_vision_rope_2d_bf16(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const int32_t* __restrict__ pos_wh,
    int32_t rows,
    int32_t nh,
    int32_t hd,
    float theta
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int p = threadIdx.x; // 0 .. half-1
    const int half = hd >> 1;
    const int qtr = hd >> 2;
    if (r >= rows || h >= nh || p >= half) return;

    const int axis = (p < qtr) ? 0 : 1; // 0 = width+1, 1 = height+1
    const int k_freq = (p < qtr) ? p : (p - qtr);
    const float inv_freq = 1.0f / powf(theta, (2.0f * (float)k_freq) / (float)half);
    const float coord = (float)pos_wh[(size_t)r * 2 + axis];
    float s, c;
    sincosf(coord * inv_freq, &s, &c);
    // Match HF `rotary_emb` returning BF16 cos/sin upcast to FP32 inside `apply_rotary_pos_emb_vision`.
    c = m3tis_mg::bf(m3tis_mg::tobf(c));
    s = m3tis_mg::bf(m3tis_mg::tobf(s));

    const size_t base = ((size_t)r * (size_t)nh + (size_t)h) * (size_t)hd;
    const float q0 = m3tis_mg::bf(q[base + p]);
    const float q1 = m3tis_mg::bf(q[base + p + half]);
    q[base + p]        = m3tis_mg::tobf(q0 * c - q1 * s);
    q[base + p + half] = m3tis_mg::tobf(q1 * c + q0 * s);

    const float k0 = m3tis_mg::bf(k[base + p]);
    const float k1 = m3tis_mg::bf(k[base + p + half]);
    k[base + p]        = m3tis_mg::tobf(k0 * c - k1 * s);
    k[base + p + half] = m3tis_mg::tobf(k1 * c + k0 * s);
}

// Gather rows by `idx[out_rows]`: `out[r, c] = src[idx[r], c]`.
// Launch: grid(out_rows, 1, 1), block(256, 1, 1)
__global__ void m3tis_mg_gather_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ idx,
    __nv_bfloat16* __restrict__ out,
    int32_t src_rows,
    int32_t out_rows,
    int32_t dim
) {
    const int r = blockIdx.x;
    if (r >= out_rows) return;
    const int sr = idx[r];
    if (sr < 0 || sr >= src_rows) return;
    const __nv_bfloat16* srow = src + (size_t)sr * (size_t)dim;
    __nv_bfloat16* drow = out + (size_t)r * (size_t)dim;
    for (int c = threadIdx.x; c < dim; c += 256) {
        drow[c] = srow[c];
    }
}

// Muse-Glimmer `pixel_shuffle` (`merge_size = m`, `f2 = m * m`):
// Fuses spatial block gather + channel-outer transpose:
//   `out[tok, d * f2 + s] = x[((br * m + ir) * grid_w + (bc * m + ic)) * dim + d]`
// where `tok = br * (grid_w / m) + bc` and `s = ir * m + ic`.
// Matches `x[shuffle_index].view(-1, m*m, dim).permute(0, 2, 1).reshape(-1, dim * m*m)`.
// Launch: grid((n_tokens * dim * f2 + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void m3tis_mg_pixel_shuffle_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int32_t grid_h,
    int32_t grid_w,
    int32_t dim,
    int32_t merge_size
) {
    const int blocks_h = grid_h / merge_size;
    const int blocks_w = grid_w / merge_size;
    const int f2 = merge_size * merge_size;
    const size_t n_tokens = (size_t)blocks_h * (size_t)blocks_w;
    const size_t out_dim = (size_t)dim * (size_t)f2;
    const size_t total = n_tokens * out_dim;
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;

    const size_t tok = idx / out_dim;
    const size_t col = idx - tok * out_dim;
    const int d = (int)(col / (size_t)f2);
    const int s = (int)(col - (size_t)d * (size_t)f2);

    const int br = (int)(tok / (size_t)blocks_w);
    const int bc = (int)(tok - (size_t)br * (size_t)blocks_w);
    const int ir = s / merge_size;
    const int ic = s - ir * merge_size;

    const size_t src_row = (size_t)(br * merge_size + ir) * (size_t)grid_w + (size_t)(bc * merge_size + ic);
    out[idx] = x[src_row * (size_t)dim + (size_t)d];
}

// Weightless RMSNorm (`MuseGlimmerRMSNorm(with_scale=False)`, used for `perception_emb_norm`).
// Supports in-place (`x == out`).
// Launch: grid(rows, 1, 1), block(256, 1, 1)
__global__ void m3tis_mg_rmsnorm_weightless_bf16(
    const __nv_bfloat16* __restrict__ x,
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

    const __nv_bfloat16* xr = x + (size_t)r * (size_t)dim;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = m3tis_mg::bf(xr[i]);
        sq = fmaf(v, v, sq);
    }
    sq = m3tis_mg::warp_sum(sq);
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = m3tis_mg::warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    __nv_bfloat16* dst = out + (size_t)r * (size_t)dim;
    for (int i = tid; i < dim; i += 256) {
        dst[i] = m3tis_mg::tobf(m3tis_mg::bf(xr[i]) * inv);
    }
}

} // extern "C"
