// Clean-room Apache-2.0 NVIDIA Ampere (sm_86) native NVFP4 (E2M1 + F8_E4M3 block-16 + per-expert F32 scale)
// and MXFP8 (F8_E4M3 + UE8M0 block-32) Mixture-of-Experts CUDA kernels for M3TiS (`Inkling-2-Mini`).
//
// Design:
// - Zero-LUT register-ALU decoders for FP4 E2M1, FP8 E4M3FN, and UE8M0 scales.
// - Fused Gate+Up+Softcapped-SwiGLU (SiTU) for interleaved `[g0, u0, g1, u1, ...]` w13 weights:
//   reads `x` once per (gate, up) output pair, applies `(gate_cap * tanh(g/gate_cap)) * sigmoid(g) * (up_cap * tanh(u/up_cap)) * route_w`,
//   and writes BF16 `mid[row, slot, j]` with zero intermediate `[rows, top_k, 2*I]` buffer.
// - Fused Down + deterministic FP32 top-k slot reduction directly into BF16 `out[row, n]`.
// - Fast single-expert NVFP4/MXFP8 -> BF16 dequantizers for Tensor Core grouped-expert prefill.
// - Exact FP32 sigmoid-with-bias top-k MoE router (tie-broken by lower expert index).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// Exact branchless-ALU FP4 E2M1 nibble (bit 3 = sign, bits 2..0 = {0, 0.5, 1, 1.5, 2, 3, 4, 6}) -> FP32.
// For mag in 2..7, IEEE754 bits are linear: 0x3f000000 + (mag << 22).
__device__ __forceinline__ float fp4_e2m1_to_f32(uint32_t nib) {
    const uint32_t sign = (nib & 8u) << 28;
    const uint32_t mag = nib & 7u;
    const uint32_t bits = (mag == 0u)
        ? 0u
        : (0x3f000000u + ((mag & 6u) ? (mag << 22) : 0u));
    return __uint_as_float(sign | bits);
}

// Exact FP8 E4M3FN byte (1 sign, 4 exp bias 7, 3 mantissa) -> FP32.
__device__ __forceinline__ float fp8_e4m3_to_f32(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0u) {
        const float val = (float)mant * (1.0f / 512.0f);
        return (b & 0x80u) ? -val : val;
    }
    const uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(bits);
}

// Exact UE8M0 power-of-2 exponent byte -> FP32 (`2^(e - 127)`).
__device__ __forceinline__ float ue8m0_to_f32(uint32_t e) {
    if (e == 0u) return 5.877471754111438e-39f; // 2^-127
    if (e >= 255u) return 0.0f;
    return __uint_as_float(e << 23);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float subwarp8_sum_f32(float v, unsigned mask) {
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t nvfp4_lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Pure-register FP4 E2M1 -> 2 x half2 (4 values) via PRMT + LOP3.LUT (0 SMEM, 0 bank conflicts).
__device__ __forceinline__ void nvfp4_e2m1_unpack4_half2(uint32_t nib4, __half2& h01, __half2& h23) {
    const uint32_t mag4 = __byte_perm(0x3E3C3800u, 0x46444240u, nib4 & 0x7777u);
    uint32_t u01 = __byte_perm(mag4, 0u, 0x1404u);
    uint32_t u23 = __byte_perm(mag4, 0u, 0x3424u);
    u01 = nvfp4_lop3_ea(nib4 << 12, 0x00008000u, u01);
    u01 = nvfp4_lop3_ea(nib4 << 24, 0x80000000u, u01);
    u23 = nvfp4_lop3_ea(nib4 << 4, 0x00008000u, u23);
    u23 = nvfp4_lop3_ea(nib4 << 16, 0x80000000u, u23);
    h01 = *reinterpret_cast<const __half2*>(&u01);
    h23 = *reinterpret_cast<const __half2*>(&u23);
}

__device__ __forceinline__ void init_fp8_lut(float* __restrict__ sh_fp8, int tid) {
#pragma unroll
    for (int i = tid; i < 256; i += 128) {
        sh_fp8[i] = fp8_e4m3_to_f32((uint32_t)i);
    }
}

// Accumulate dot product of 16 BF16 inputs (2 uint4 loads) against 16 packed FP4 nibbles (2 uint32 words)
// via pure-register PRMT + LOP3.LUT decoding (zero SMEM LUT, zero bank conflicts).
__device__ __forceinline__ float dot16_bf16_fp4(
    uint4 x_lo, uint4 x_hi,
    uint32_t w_lo, uint32_t w_hi
) {
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    nvfp4_e2m1_unpack4_half2(w_lo, h0, h1);
    nvfp4_e2m1_unpack4_half2(w_lo >> 16, h2, h3);
    nvfp4_e2m1_unpack4_half2(w_hi, h4, h5);
    nvfp4_e2m1_unpack4_half2(w_hi >> 16, h6, h7);
    const float2 p0 = __half22float2(h0);
    const float2 p1 = __half22float2(h1);
    const float2 p2 = __half22float2(h2);
    const float2 p3 = __half22float2(h3);
    const float2 p4 = __half22float2(h4);
    const float2 p5 = __half22float2(h5);
    const float2 p6 = __half22float2(h6);
    const float2 p7 = __half22float2(h7);
    float acc = __uint_as_float(x_lo.x << 16) * p0.x;
    acc = fmaf(__uint_as_float(x_lo.x & 0xFFFF0000u), p0.y, acc);
    acc = fmaf(__uint_as_float(x_lo.y << 16), p1.x, acc);
    acc = fmaf(__uint_as_float(x_lo.y & 0xFFFF0000u), p1.y, acc);
    acc = fmaf(__uint_as_float(x_lo.z << 16), p2.x, acc);
    acc = fmaf(__uint_as_float(x_lo.z & 0xFFFF0000u), p2.y, acc);
    acc = fmaf(__uint_as_float(x_lo.w << 16), p3.x, acc);
    acc = fmaf(__uint_as_float(x_lo.w & 0xFFFF0000u), p3.y, acc);
    acc = fmaf(__uint_as_float(x_hi.x << 16), p4.x, acc);
    acc = fmaf(__uint_as_float(x_hi.x & 0xFFFF0000u), p4.y, acc);
    acc = fmaf(__uint_as_float(x_hi.y << 16), p5.x, acc);
    acc = fmaf(__uint_as_float(x_hi.y & 0xFFFF0000u), p5.y, acc);
    acc = fmaf(__uint_as_float(x_hi.z << 16), p6.x, acc);
    acc = fmaf(__uint_as_float(x_hi.z & 0xFFFF0000u), p6.y, acc);
    acc = fmaf(__uint_as_float(x_hi.w << 16), p7.x, acc);
    acc = fmaf(__uint_as_float(x_hi.w & 0xFFFF0000u), p7.y, acc);
    return acc;
}

// Accumulate dot product of 16 BF16 inputs (2 uint4 loads) against 16 FP8 E4M3 weights (1 uint4) via SMEM LUT.
__device__ __forceinline__ float dot16_bf16_fp8_lut(
    const float* __restrict__ sh_fp8,
    uint4 x_lo, uint4 x_hi,
    uint4 w16
) {
    float acc = 0.0f;
    const uint32_t xv[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
    const uint32_t wv[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t ww = wv[i >> 1];
        const int sh = (i & 1) * 16;
        acc = fmaf(__uint_as_float(xv[i] << 16), sh_fp8[(ww >> sh) & 0xFFu], acc);
        acc = fmaf(__uint_as_float(xv[i] & 0xFFFF0000u), sh_fp8[(ww >> (sh + 8)) & 0xFFu], acc);
    }
    return acc;
}

__device__ __forceinline__ float situ_act(float g, float u, float gate_cap, float up_cap) {
    const float sig = 1.0f / (1.0f + expf(-g));
    const float gc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
    const float uc = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
    return (gc * sig) * uc;
}

// Accumulate dot product of 8 BF16 inputs (1 uint4) against 8 FP8 E4M3 weights (1 uint2).
__device__ __forceinline__ float dot8_bf16_fp8(uint4 x8, uint2 w8) {
    float acc = 0.0f;
    const uint32_t xv[4] = {x8.x, x8.y, x8.z, x8.w};
    const uint32_t wv[2] = {w8.x, w8.y};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t wword = wv[i >> 1];
        const int shift = (i & 1) * 16;
        const float f0 = __uint_as_float(xv[i] << 16);
        const float f1 = __uint_as_float(xv[i] & 0xFFFF0000u);
        acc = fmaf(f0, fp8_e4m3_to_f32((wword >> shift) & 0xFFu), acc);
        acc = fmaf(f1, fp8_e4m3_to_f32((wword >> (shift + 8)) & 0xFFu), acc);
    }
    return acc;
}

extern "C" {

// ============================================================================
// 1. Inkling-2 Sigmoid + Bias Top-K MoE Router (exact FP32, lower-id tiebreak)
// ============================================================================
// logits: [rows, E] F32 (E <= 512)
// bias:   [E] F32
// out_ids: [rows, top_k] I32
// out_w:   [rows, top_k] F32  (renormalized sigmoid probs * route_scale)
// Launch: grid(rows, 1, 1), block(32, 1, 1)
__global__ void __launch_bounds__(32) m3tis_inkling2_moe_router(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w,
    int32_t rows,
    int32_t E,
    int32_t top_k,
    float route_scale
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const float* row = logits + (size_t)r * (size_t)E;

    // Each lane holds up to 16 experts (supports E <= 512).
    float sig[16];
    float key[16];
    int eid[16];
    int n_local = 0;
    for (int e = lane; e < E; e += 32) {
        const float l = row[e];
        const float s = 1.0f / (1.0f + expf(-l));
        sig[n_local] = s;
        key[n_local] = s + bias[e];
        eid[n_local] = e;
        n_local++;
    }

    int sel_id[16];
    float sel_s[16];
    float sum_s = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_k = -1e30f;
        int best_e = 0x7fffffff;
        float best_s = 0.0f;
        int best_idx = -1;
        for (int i = 0; i < n_local; ++i) {
            if (key[i] > best_k || (key[i] == best_k && eid[i] < best_e)) {
                best_k = key[i];
                best_e = eid[i];
                best_s = sig[i];
                best_idx = i;
            }
        }
        // Warp-wide argmax with lower-expert-id tiebreak.
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ok = __shfl_xor_sync(0xffffffffu, best_k, off);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const float os = __shfl_xor_sync(0xffffffffu, best_s, off);
            if (ok > best_k || (ok == best_k && oe < best_e)) {
                best_k = ok;
                best_e = oe;
                best_s = os;
            }
        }
        if (best_idx >= 0 && eid[best_idx] == best_e) {
            key[best_idx] = -1e35f;
        }
        sel_id[k] = best_e;
        sel_s[k] = best_s;
        sum_s += best_s;
    }

    if (lane == 0) {
        const float inv = route_scale / (sum_s + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            out_ids[r * top_k + k] = sel_id[k];
            out_w[r * top_k + k] = sel_s[k] * inv;
        }
    }
}

// ============================================================================
// 2. Native NVFP4 MoE Gate+Up+SiTU (Decode / Small-Batch, 8-lane uint4 + SMEM LUT)
// ============================================================================
// w13_u8:    [E, 2*I, K/2] U8 (rows 2*j = gate, 2*j+1 = up; low nibble = even col)
// w13_scale: [E, 2*I, K/16] U8 (FP8 E4M3FN)
// w13_gs:    [E] F32 (`amax[e] / outer_scale_denominator`)
// x_bf16:    [rows, K] BF16
// expert_ids:[rows, top_k] I32
// route_w:   [rows, top_k] F32
// mid_bf16:  [rows, top_k, I] BF16
// Launch: grid((I + 15) / 16, rows * top_k, 1), block(128, 1, 1)  (16 8-lane sub-warps = 16 output pairs j)
__global__ void __launch_bounds__(128, 6) m3tis_nvfp4_moe_gate_up_situ(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ route_w,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_gs,
    __nv_bfloat16* __restrict__ mid_bf16,
    int32_t rows,
    int32_t top_k,
    int32_t I,
    int32_t K,
    float gate_cap,
    float up_cap
) {
    const int rs = blockIdx.y;
    if (rs >= rows * top_k) return;
    __shared__ float sh_fp8[256];
    const int tid = threadIdx.x;
    init_fp8_lut(sh_fp8, tid);
    __syncthreads();

    const int sub_warp = tid >> 3;     // 0..15
    const int sl = tid & 7;            // 0..7
    const int j = blockIdx.x * 16 + sub_warp;
    if (j >= I) return;
    const unsigned sub_mask = 0xFFu << ((tid & 24));

    const int row = rs / top_k;
    const int e = expert_ids[rs];
    const float rw = route_w[rs];
    const float gs = w13_gs[e];

    const int n_blks2 = K >> 5; // K / 32 (pairs of 16-element NVFP4 blocks = 16 bytes)
    const size_t row_w_stride = (size_t)(K >> 1);
    const size_t row_s_stride = (size_t)(K >> 4);
    const size_t exp_rows = (size_t)(2 * I);
    const size_t row_g = (size_t)e * exp_rows + (size_t)(2 * j);
    const size_t row_u = row_g + 1;

    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_u8 + row_g * row_w_stride);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_u8 + row_u * row_w_stride);
    const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(w13_scale + row_g * row_s_stride);
    const uint16_t* su2 = reinterpret_cast<const uint16_t*>(w13_scale + row_u * row_s_stride);
    const uint4* xr = reinterpret_cast<const uint4*>(x_bf16 + (size_t)row * (size_t)K);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b2 = sl; b2 < n_blks2; b2 += 8) {
        const uint4 x0 = __ldg(xr + b2 * 4);
        const uint4 x1 = __ldg(xr + b2 * 4 + 1);
        const uint4 x2 = __ldg(xr + b2 * 4 + 2);
        const uint4 x3 = __ldg(xr + b2 * 4 + 3);
        const uint4 wg = __ldg(wg4 + b2);
        const uint4 wu = __ldg(wu4 + b2);
        const uint32_t sg_p = (uint32_t)__ldg(sg2 + b2);
        const uint32_t su_p = (uint32_t)__ldg(su2 + b2);
        const float sg0 = sh_fp8[sg_p & 0xFFu];
        const float sg1 = sh_fp8[sg_p >> 8];
        const float su0 = sh_fp8[su_p & 0xFFu];
        const float su1 = sh_fp8[su_p >> 8];
        acc_g = fmaf(dot16_bf16_fp4(x0, x1, wg.x, wg.y), sg0, acc_g);
        acc_g = fmaf(dot16_bf16_fp4(x2, x3, wg.z, wg.w), sg1, acc_g);
        acc_u = fmaf(dot16_bf16_fp4(x0, x1, wu.x, wu.y), su0, acc_u);
        acc_u = fmaf(dot16_bf16_fp4(x2, x3, wu.z, wu.w), su1, acc_u);
    }

    acc_g = subwarp8_sum_f32(acc_g, sub_mask) * gs;
    acc_u = subwarp8_sum_f32(acc_u, sub_mask) * gs;
    if (sl == 0) {
        const float y = situ_act(acc_g, acc_u, gate_cap, up_cap) * rw;
        mid_bf16[(size_t)rs * (size_t)I + (size_t)j] = __float2bfloat16_rn(y);
    }
}

// ============================================================================
// 3. Native NVFP4 MoE Down + Top-K Slot Reduce (Decode, 4 Experts Parallel/Warp!)
// ============================================================================
// mid_bf16:   [rows, top_k, I] BF16
// expert_ids: [rows, top_k] I32
// w2_u8:      [E, D, I/2] U8
// w2_scale:   [E, D, I/16] U8 (FP8 E4M3FN)
// w2_gs:      [E] F32
// out_bf16:   [rows, D] BF16
// Launch: grid((D + 3) / 4, rows, 1), block(128, 1, 1)  (4 warps = 4 output dims n; 4x 8-lane sub-warps parallelize top_k!)
__global__ void __launch_bounds__(128, 6) m3tis_nvfp4_moe_down_reduce(
    const __nv_bfloat16* __restrict__ mid_bf16,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_gs,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t rows,
    int32_t top_k,
    int32_t D,
    int32_t I
) {
    const int row = blockIdx.y;
    if (row >= rows) return;
    __shared__ float sh_fp8[256];
    __shared__ float sh_slot[4][16];
    const int tid = threadIdx.x;
    init_fp8_lut(sh_fp8, tid);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= D) return;

    const int sw = lane >> 3; // 0..3 (4 experts in parallel inside the warp)
    const int sl = lane & 7;  // 0..7 (128-byte coalesced uint4 line per expert)
    const unsigned sub_mask = 0xFFu << (sw * 8);

    const int n_blks2 = I >> 5;
    const size_t row_w_stride = (size_t)(I >> 1);
    const size_t row_s_stride = (size_t)(I >> 4);

    float total = 0.0f;
    for (int s0 = 0; s0 < top_k; s0 += 16) {
        const int s_end = min(s0 + 16, top_k);
        for (int s = s0 + sw; s < s_end; s += 4) {
            const int rs = row * top_k + s;
            const int e = expert_ids[rs];
            const float gs = w2_gs[e];
            const size_t w_row = (size_t)e * (size_t)D + (size_t)n;
            const uint4* wp4 = reinterpret_cast<const uint4*>(w2_u8 + w_row * row_w_stride);
            const uint16_t* sp2 = reinterpret_cast<const uint16_t*>(w2_scale + w_row * row_s_stride);
            const uint4* xr = reinterpret_cast<const uint4*>(mid_bf16 + (size_t)rs * (size_t)I);

            float acc = 0.0f;
            for (int b2 = sl; b2 < n_blks2; b2 += 8) {
                const uint4 x0 = __ldg(xr + b2 * 4);
                const uint4 x1 = __ldg(xr + b2 * 4 + 1);
                const uint4 x2 = __ldg(xr + b2 * 4 + 2);
                const uint4 x3 = __ldg(xr + b2 * 4 + 3);
                const uint4 wb = __ldg(wp4 + b2);
                const uint32_t sp = (uint32_t)__ldg(sp2 + b2);
                acc = fmaf(dot16_bf16_fp4(x0, x1, wb.x, wb.y), sh_fp8[sp & 0xFFu], acc);
                acc = fmaf(dot16_bf16_fp4(x2, x3, wb.z, wb.w), sh_fp8[sp >> 8], acc);
            }
            const float y = subwarp8_sum_f32(acc, sub_mask) * gs;
            if (sl == 0) {
                // Match batched down + reduce_sorted_slots_bf16 bit-for-bit (BF16 per-slot rounding + slot-order FP32 sum).
                sh_slot[warp][s - s0] = __bfloat162float(__float2bfloat16_rn(y));
            }
        }
        __syncwarp();
        if (lane == 0) {
            for (int s = 0; s < s_end - s0; ++s) {
                total += sh_slot[warp][s];
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        out_bf16[(size_t)row * (size_t)D + (size_t)n] = __float2bfloat16_rn(total);
    }
}

// ============================================================================
// 4. Native MXFP8 MoE Gate+Up+SiTU (Decode / Small-Batch, 8-lane uint4 + SMEM LUT)
// ============================================================================
// w13_fp8:   [E, 2*I, K] U8 (FP8 E4M3FN)
// w13_scale: [E, 2*I, K/32] U8 (UE8M0)
// Launch: grid((I + 15) / 16, rows * top_k, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128, 6) m3tis_mxfp8_moe_gate_up_situ(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ route_w,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ mid_bf16,
    int32_t rows,
    int32_t top_k,
    int32_t I,
    int32_t K,
    float gate_cap,
    float up_cap
) {
    const int rs = blockIdx.y;
    if (rs >= rows * top_k) return;
    __shared__ float sh_fp8[256];
    const int tid = threadIdx.x;
    init_fp8_lut(sh_fp8, tid);
    __syncthreads();

    const int sub_warp = tid >> 3;
    const int sl = tid & 7;
    const int j = blockIdx.x * 16 + sub_warp;
    if (j >= I) return;
    const unsigned sub_mask = 0xFFu << ((tid & 24));

    const int row = rs / top_k;
    const int e = expert_ids[rs];
    const float rw = route_w[rs];

    const int n_ch16 = K >> 4; // K / 16 (16 FP8 bytes = 1 uint4; 2 chunks share 1 UE8M0 scale)
    const size_t row_s_stride = (size_t)(K >> 5);
    const size_t exp_rows = (size_t)(2 * I);
    const size_t row_g = (size_t)e * exp_rows + (size_t)(2 * j);
    const size_t row_u = row_g + 1;

    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_fp8 + row_g * (size_t)K);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_fp8 + row_u * (size_t)K);
    const uint8_t* sg = w13_scale + row_g * row_s_stride;
    const uint8_t* su = w13_scale + row_u * row_s_stride;
    const uint4* xr = reinterpret_cast<const uint4*>(x_bf16 + (size_t)row * (size_t)K);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int ch = sl; ch < n_ch16; ch += 8) {
        const uint4 x0 = __ldg(xr + ch * 2);
        const uint4 x1 = __ldg(xr + ch * 2 + 1);
        const uint4 wg = __ldg(wg4 + ch);
        const uint4 wu = __ldg(wu4 + ch);
        const int s_idx = ch >> 1;
        const float sc_g = ue8m0_to_f32(__ldg(sg + s_idx));
        const float sc_u = ue8m0_to_f32(__ldg(su + s_idx));
        acc_g = fmaf(dot16_bf16_fp8_lut(sh_fp8, x0, x1, wg), sc_g, acc_g);
        acc_u = fmaf(dot16_bf16_fp8_lut(sh_fp8, x0, x1, wu), sc_u, acc_u);
    }

    acc_g = subwarp8_sum_f32(acc_g, sub_mask);
    acc_u = subwarp8_sum_f32(acc_u, sub_mask);
    if (sl == 0) {
        const float y = situ_act(acc_g, acc_u, gate_cap, up_cap) * rw;
        mid_bf16[(size_t)rs * (size_t)I + (size_t)j] = __float2bfloat16_rn(y);
    }
}

// ============================================================================
// 5. Native MXFP8 MoE Down + Top-K Slot Reduce (Decode, 4 Experts Parallel/Warp!)
// ============================================================================
// Launch: grid((D + 3) / 4, rows, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128, 6) m3tis_mxfp8_moe_down_reduce(
    const __nv_bfloat16* __restrict__ mid_bf16,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t rows,
    int32_t top_k,
    int32_t D,
    int32_t I
) {
    const int row = blockIdx.y;
    if (row >= rows) return;
    __shared__ float sh_fp8[256];
    __shared__ float sh_slot[4][16];
    const int tid = threadIdx.x;
    init_fp8_lut(sh_fp8, tid);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= D) return;

    const int sw = lane >> 3;
    const int sl = lane & 7;
    const unsigned sub_mask = 0xFFu << (sw * 8);

    const int n_ch16 = I >> 4;
    const size_t row_s_stride = (size_t)(I >> 5);

    float total = 0.0f;
    for (int s0 = 0; s0 < top_k; s0 += 16) {
        const int s_end = min(s0 + 16, top_k);
        for (int s = s0 + sw; s < s_end; s += 4) {
            const int rs = row * top_k + s;
            const int e = expert_ids[rs];
            const size_t w_row = (size_t)e * (size_t)D + (size_t)n;
            const uint4* wp4 = reinterpret_cast<const uint4*>(w2_fp8 + w_row * (size_t)I);
            const uint8_t* sp = w2_scale + w_row * row_s_stride;
            const uint4* xr = reinterpret_cast<const uint4*>(mid_bf16 + (size_t)rs * (size_t)I);

            float acc = 0.0f;
            for (int ch = sl; ch < n_ch16; ch += 8) {
                const uint4 x0 = __ldg(xr + ch * 2);
                const uint4 x1 = __ldg(xr + ch * 2 + 1);
                const uint4 w16 = __ldg(wp4 + ch);
                const float sc = ue8m0_to_f32(__ldg(sp + (ch >> 1)));
                acc = fmaf(dot16_bf16_fp8_lut(sh_fp8, x0, x1, w16), sc, acc);
            }
            const float y = subwarp8_sum_f32(acc, sub_mask);
            if (sl == 0) {
                sh_slot[warp][s - s0] = __bfloat162float(__float2bfloat16_rn(y));
            }
        }
        __syncwarp();
        if (lane == 0) {
            for (int s = 0; s < s_end - s0; ++s) {
                total += sh_slot[warp][s];
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        out_bf16[(size_t)row * (size_t)D + (size_t)n] = __float2bfloat16_rn(total);
    }
}

// ============================================================================
// 6. Fast Single-Expert Dequantizers for Tensor-Core Grouped-Expert Prefill
// ============================================================================
// Dequantize one NVFP4 expert weight [N, K] into row-major BF16 [N, K].
// Each thread unpacks 1 complete 16-element NVFP4 block (8 bytes -> 16 BF16).
// Launch: grid((N * (K / 16) + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dequant_nvfp4_to_bf16(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int32_t N,
    int32_t K
) {
    const int n_blks_per_row = K >> 4;
    const int total_blks = N * n_blks_per_row;
    const int bidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blks) return;

    const float sc = fp8_e4m3_to_f32(w_scale[bidx]) * global_scale;
    const uint2 packed = reinterpret_cast<const uint2*>(w_u8)[bidx];
    __nv_bfloat16* out = dst_bf16 + (size_t)bidx * 16;

    uint32_t words[2] = {packed.x, packed.y};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t byte = (words[w] >> (i * 8)) & 0xFFu;
            out[w * 8 + i * 2]     = __float2bfloat16_rn(fp4_e2m1_to_f32(byte & 0xFu) * sc);
            out[w * 8 + i * 2 + 1] = __float2bfloat16_rn(fp4_e2m1_to_f32((byte >> 4) & 0xFu) * sc);
        }
    }
}

// Dequantize one MXFP8 expert weight [N, K] into row-major BF16 [N, K].
// Each thread unpacks 8 FP8 weights sharing 1 UE8M0 scale (`chunk >> 2`).
// Launch: grid((N * (K / 8) + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_dequant_mxfp8_to_bf16(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int32_t N,
    int32_t K
) {
    const int total_chunks = N * (K >> 3);
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= total_chunks) return;

    const float sc = ue8m0_to_f32(w_scale[ch >> 2]);
    const uint2 packed = reinterpret_cast<const uint2*>(w_fp8)[ch];
    __nv_bfloat16* out = dst_bf16 + (size_t)ch * 8;

    uint32_t words[2] = {packed.x, packed.y};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t byte = (words[w] >> (i * 8)) & 0xFFu;
            out[w * 4 + i] = __float2bfloat16_rn(fp8_e4m3_to_f32(byte) * sc);
        }
    }
}

// Interleaved SiTU activation for grouped-expert prefill:
// gate_up: [M, 2*I] BF16 (interleaved gate[j], up[j] at cols 2*j, 2*j+1)
// gammas:  [M] F32
// out:     [M, I] BF16
// Launch: grid((M * I + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_inkling2_situ_interleaved_bf16(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ gammas,
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t I,
    float gate_cap,
    float up_cap
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * I) return;
    const int r = idx / I;
    const uint32_t pair = reinterpret_cast<const uint32_t*>(gate_up)[idx];
    const float g = __uint_as_float(pair << 16);
    const float u = __uint_as_float(pair & 0xFFFF0000u);
    const float y = situ_act(g, u, gate_cap, up_cap) * gammas[r];
    out[idx] = __float2bfloat16_rn(y);
}

// Gather token rows by sorted index map (`src_rows[m]`) into contiguous BF16 `[M, D]`.
__global__ void __launch_bounds__(256) m3tis_gather_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ src_rows,
    __nv_bfloat16* __restrict__ dst,
    int32_t M,
    int32_t D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * D;
    if (idx >= total) return;
    const int m = idx / D;
    const int d = idx - m * D;
    dst[idx] = src[(size_t)src_rows[m] * (size_t)D + (size_t)d];
}

// Scatter-accumulate expert outputs (`src [M, D]` BF16) into FP32 accumulator `acc [T, D]` using atomicAdd.
// (Wait: for deterministic accumulation without float atomic jitter, we also support direct gather-reduce!)
// Gather-reduce sorted expert outputs into `out_bf16 [T, D]`:
// `tok_slot_pos[t * top_k + s]` gives row index `m` in `sorted_y [T * top_k, D]`.
__global__ void __launch_bounds__(256) m3tis_reduce_sorted_slots_bf16(
    const __nv_bfloat16* __restrict__ sorted_y,
    const int32_t* __restrict__ tok_slot_pos,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t T,
    int32_t top_k,
    int32_t D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D;
    const int d = idx - t * D;
    float sum = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        const int m = tok_slot_pos[t * top_k + s];
        if (m >= 0) {
            sum += __bfloat162float(sorted_y[(size_t)m * (size_t)D + (size_t)d]);
        }
    }
    out_bf16[idx] = __float2bfloat16_rn(sum);
}

// ============================================================================
// 7. Zero-Sync GPU Small-Batch Expert Grouper + Batched Fused NVFP4/MXFP8 MoE
// ============================================================================
// Groups `total = rows * top_k` routed assignments by expert ID on GPU (`E <= 512`) with ZERO CPU-GPU sync!
// Launch: grid(1, 1, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_moe_group_small_batch(
    const int32_t* __restrict__ expert_ids, // [rows * top_k]
    const float* __restrict__ route_w,      // [rows * top_k]
    int32_t* __restrict__ unique_experts,   // [E]
    int32_t* __restrict__ expert_offsets,   // [E + 1]
    int32_t* __restrict__ num_active_out,   // [1]
    int32_t* __restrict__ slot_tok,         // [rows * top_k]
    float* __restrict__ slot_rw,            // [rows * top_k]
    int32_t* __restrict__ tok_slot_pos,     // [rows * top_k]
    int32_t rows,
    int32_t top_k,
    int32_t E
) {
    __shared__ int32_t counts[512];
    __shared__ int32_t cursor[512];
    const int tid = threadIdx.x;
    const int total = rows * top_k;

    for (int e = tid; e < E; e += 128) {
        counts[e] = 0;
        cursor[e] = 0;
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += 128) {
        const int e = expert_ids[idx];
        if (e >= 0 && e < E) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int na = 0;
        int off = 0;
        for (int e = 0; e < E; ++e) {
            const int c = counts[e];
            if (c > 0) {
                unique_experts[na] = e;
                expert_offsets[na] = off;
                cursor[e] = off;
                off += c;
                na++;
            }
        }
        expert_offsets[na] = off;
        num_active_out[0] = na;
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += 128) {
        const int e = expert_ids[idx];
        if (e >= 0 && e < E) {
            const int m = atomicAdd(&cursor[e], 1);
            slot_tok[m] = idx / top_k;
            slot_rw[m] = route_w[idx];
            tok_slot_pos[idx] = m;
        } else {
            tok_slot_pos[idx] = -1;
        }
    }
}

// Helper: dot 8 BF16 inputs (1 uint4) against 4 pre-decoded unscaled float2 weights!
__device__ __forceinline__ float dot8_bf16_f2(uint4 x8, const float2 w[4]) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float(x8.x << 16),          w[0].x, acc);
    acc = fmaf(__uint_as_float(x8.x & 0xFFFF0000u),  w[0].y, acc);
    acc = fmaf(__uint_as_float(x8.y << 16),          w[1].x, acc);
    acc = fmaf(__uint_as_float(x8.y & 0xFFFF0000u),  w[1].y, acc);
    acc = fmaf(__uint_as_float(x8.z << 16),          w[2].x, acc);
    acc = fmaf(__uint_as_float(x8.z & 0xFFFF0000u),  w[2].y, acc);
    acc = fmaf(__uint_as_float(x8.w << 16),          w[3].x, acc);
    acc = fmaf(__uint_as_float(x8.w & 0xFFFF0000u),  w[3].y, acc);
    return acc;
}

__device__ __forceinline__ void decode8_fp4(
    uint32_t w32, float2 out[4]
) {
    __half2 h0, h1, h2, h3;
    nvfp4_e2m1_unpack4_half2(w32, h0, h1);
    nvfp4_e2m1_unpack4_half2(w32 >> 16, h2, h3);
    out[0] = __half22float2(h0);
    out[1] = __half22float2(h1);
    out[2] = __half22float2(h2);
    out[3] = __half22float2(h3);
}

__device__ __forceinline__ void decode8_fp8(
    const float* __restrict__ sh_fp8, uint32_t w_lo, uint32_t w_hi, float2 out[4]
) {
    out[0] = make_float2(sh_fp8[w_lo & 0xFFu],         sh_fp8[(w_lo >> 8) & 0xFFu]);
    out[1] = make_float2(sh_fp8[(w_lo >> 16) & 0xFFu], sh_fp8[(w_lo >> 24) & 0xFFu]);
    out[2] = make_float2(sh_fp8[w_hi & 0xFFu],         sh_fp8[(w_hi >> 8) & 0xFFu]);
    out[3] = make_float2(sh_fp8[(w_hi >> 16) & 0xFFu], sh_fp8[(w_hi >> 24) & 0xFFu]);
}

// Batched fused NVFP4 Gate+Up+SiTU: 8-lane sub-warps, 128-bit uint4 weight loads, SMEM LUT,
// cnt==1 low-register fast path, and single-decode weight reuse across up to 4 tokens!
// Launch: grid((I + 15) / 16, max_active, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128, 6) m3tis_nvfp4_moe_gate_up_situ_batched(
    const __nv_bfloat16* __restrict__ x_bf16, // [rows, K]
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const int32_t* __restrict__ slot_tok,
    const float* __restrict__ slot_rw,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_gs,
    __nv_bfloat16* __restrict__ sorted_mid, // [rows * top_k, I]
    int32_t I,
    int32_t K,
    float gate_cap,
    float up_cap
) {
    const int act = blockIdx.y;
    if (act >= num_active_ptr[0]) return;
    __shared__ float sh_fp8[256];
    const int tid = threadIdx.x;
    init_fp8_lut(sh_fp8, tid);
    __syncthreads();

    const int sub_warp = tid >> 3;
    const int sl = tid & 7;
    const int j = blockIdx.x * 16 + sub_warp;
    if (j >= I) return;
    const unsigned sub_mask = 0xFFu << ((tid & 24));

    const int e = unique_experts[act];
    const int beg = expert_offsets[act];
    const int end = expert_offsets[act + 1];
    const int cnt = end - beg;

    const float gs = w13_gs[e];
    const int n_blks2 = K >> 5;
    const size_t row_w_stride = (size_t)(K >> 1);
    const size_t row_s_stride = (size_t)(K >> 4);
    const size_t exp_w_off = (size_t)e * (size_t)(2 * I) * row_w_stride;
    const size_t exp_s_off = (size_t)e * (size_t)(2 * I) * row_s_stride;

    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_u8 + exp_w_off + (size_t)(2 * j) * row_w_stride);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_u8 + exp_w_off + (size_t)(2 * j + 1) * row_w_stride);
    const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(w13_scale + exp_s_off + (size_t)(2 * j) * row_s_stride);
    const uint16_t* su2 = reinterpret_cast<const uint16_t*>(w13_scale + exp_s_off + (size_t)(2 * j + 1) * row_s_stride);

    if (cnt == 1) {
        const uint4* xr = reinterpret_cast<const uint4*>(x_bf16 + (size_t)slot_tok[beg] * (size_t)K);
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int b2 = sl; b2 < n_blks2; b2 += 8) {
            const uint4 x0 = __ldg(xr + b2 * 4);
            const uint4 x1 = __ldg(xr + b2 * 4 + 1);
            const uint4 x2 = __ldg(xr + b2 * 4 + 2);
            const uint4 x3 = __ldg(xr + b2 * 4 + 3);
            const uint4 wg = __ldg(wg4 + b2);
            const uint4 wu = __ldg(wu4 + b2);
            const uint32_t sg_p = (uint32_t)__ldg(sg2 + b2);
            const uint32_t su_p = (uint32_t)__ldg(su2 + b2);
            acc_g = fmaf(dot16_bf16_fp4(x0, x1, wg.x, wg.y), sh_fp8[sg_p & 0xFFu], acc_g);
            acc_g = fmaf(dot16_bf16_fp4(x2, x3, wg.z, wg.w), sh_fp8[sg_p >> 8], acc_g);
            acc_u = fmaf(dot16_bf16_fp4(x0, x1, wu.x, wu.y), sh_fp8[su_p & 0xFFu], acc_u);
            acc_u = fmaf(dot16_bf16_fp4(x2, x3, wu.z, wu.w), sh_fp8[su_p >> 8], acc_u);
        }
        const float g = subwarp8_sum_f32(acc_g, sub_mask) * gs;
        const float u = subwarp8_sum_f32(acc_u, sub_mask) * gs;
        if (sl == 0) {
            sorted_mid[(size_t)beg * (size_t)I + (size_t)j] =
                __float2bfloat16_rn(situ_act(g, u, gate_cap, up_cap) * slot_rw[beg]);
        }
        return;
    }

    for (int m0 = 0; m0 < cnt; m0 += 4) {
        const int nr = min(4, cnt - m0);
        const uint4* xptrs[4];
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int r = 0; r < nr; ++r) {
            xptrs[r] = reinterpret_cast<const uint4*>(x_bf16 + (size_t)slot_tok[beg + m0 + r] * (size_t)K);
        }

        for (int b2 = sl; b2 < n_blks2; b2 += 8) {
            const uint4 wg = __ldg(wg4 + b2);
            const uint4 wu = __ldg(wu4 + b2);
            const uint32_t sg_p = (uint32_t)__ldg(sg2 + b2);
            const uint32_t su_p = (uint32_t)__ldg(su2 + b2);
            const float sg0 = sh_fp8[sg_p & 0xFFu], sg1 = sh_fp8[sg_p >> 8];
            const float su0 = sh_fp8[su_p & 0xFFu], su1 = sh_fp8[su_p >> 8];
            const uint32_t wg_arr[4] = {wg.x, wg.y, wg.z, wg.w};
            const uint32_t wu_arr[4] = {wu.x, wu.y, wu.z, wu.w};
            const float sg_arr[2] = {sg0, sg1};
            const float su_arr[2] = {su0, su1};
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                float2 dg0[4], dg1[4], du0[4], du1[4];
                decode8_fp4(wg_arr[blk * 2], dg0);
                decode8_fp4(wg_arr[blk * 2 + 1], dg1);
                decode8_fp4(wu_arr[blk * 2], du0);
                decode8_fp4(wu_arr[blk * 2 + 1], du1);
                for (int r = 0; r < nr; ++r) {
                    const uint4 x_lo = __ldg(xptrs[r] + b2 * 4 + blk * 2);
                    const uint4 x_hi = __ldg(xptrs[r] + b2 * 4 + blk * 2 + 1);
                    float pg = dot8_bf16_f2(x_lo, dg0);
                    pg = fmaf(__uint_as_float(x_hi.x << 16),          dg1[0].x, pg);
                    pg = fmaf(__uint_as_float(x_hi.x & 0xFFFF0000u),  dg1[0].y, pg);
                    pg = fmaf(__uint_as_float(x_hi.y << 16),          dg1[1].x, pg);
                    pg = fmaf(__uint_as_float(x_hi.y & 0xFFFF0000u),  dg1[1].y, pg);
                    pg = fmaf(__uint_as_float(x_hi.z << 16),          dg1[2].x, pg);
                    pg = fmaf(__uint_as_float(x_hi.z & 0xFFFF0000u),  dg1[2].y, pg);
                    pg = fmaf(__uint_as_float(x_hi.w << 16),          dg1[3].x, pg);
                    pg = fmaf(__uint_as_float(x_hi.w & 0xFFFF0000u),  dg1[3].y, pg);
                    float pu = dot8_bf16_f2(x_lo, du0);
                    pu = fmaf(__uint_as_float(x_hi.x << 16),          du1[0].x, pu);
                    pu = fmaf(__uint_as_float(x_hi.x & 0xFFFF0000u),  du1[0].y, pu);
                    pu = fmaf(__uint_as_float(x_hi.y << 16),          du1[1].x, pu);
                    pu = fmaf(__uint_as_float(x_hi.y & 0xFFFF0000u),  du1[1].y, pu);
                    pu = fmaf(__uint_as_float(x_hi.z << 16),          du1[2].x, pu);
                    pu = fmaf(__uint_as_float(x_hi.z & 0xFFFF0000u),  du1[2].y, pu);
                    pu = fmaf(__uint_as_float(x_hi.w << 16),          du1[3].x, pu);
                    pu = fmaf(__uint_as_float(x_hi.w & 0xFFFF0000u),  du1[3].y, pu);
                    acc_g[r] = fmaf(pg, sg_arr[blk], acc_g[r]);
                    acc_u[r] = fmaf(pu, su_arr[blk], acc_u[r]);
                }
            }
        }

        for (int r = 0; r < nr; ++r) {
            const float g = subwarp8_sum_f32(acc_g[r], sub_mask) * gs;
            const float u = subwarp8_sum_f32(acc_u[r], sub_mask) * gs;
            if (sl == 0) {
                const float rw = slot_rw[beg + m0 + r];
                sorted_mid[(size_t)(beg + m0 + r) * (size_t)I + (size_t)j] =
                    __float2bfloat16_rn(situ_act(g, u, gate_cap, up_cap) * rw);
            }
        }
    }
}

// Batched fused NVFP4 Down projection: 8-lane sub-warps, 128-bit uint4 weight loads, SMEM LUT!
// Launch: grid((D + 15) / 16, max_active, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128, 6) m3tis_nvfp4_moe_down_batched(
    const __nv_bfloat16* __restrict__ sorted_mid, // [rows * top_k, I]
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_gs,
    __nv_bfloat16* __restrict__ sorted_y, // [rows * top_k, D]
    int32_t D,
    int32_t I
) {
    const int act = blockIdx.y;
    if (act >= num_active_ptr[0]) return;
    __shared__ float sh_fp8[256];
    const int tid = threadIdx.x;
    init_fp8_lut(sh_fp8, tid);
    __syncthreads();

    const int sub_warp = tid >> 3;
    const int sl = tid & 7;
    const int n = blockIdx.x * 16 + sub_warp;
    if (n >= D) return;
    const unsigned sub_mask = 0xFFu << ((tid & 24));

    const int e = unique_experts[act];
    const int beg = expert_offsets[act];
    const int end = expert_offsets[act + 1];
    const int cnt = end - beg;

    const float gs = w2_gs[e];
    const int n_blks2 = I >> 5;
    const size_t row_w_stride = (size_t)(I >> 1);
    const size_t row_s_stride = (size_t)(I >> 4);
    const uint4* wp4 = reinterpret_cast<const uint4*>(
        w2_u8 + ((size_t)e * (size_t)D + (size_t)n) * row_w_stride
    );
    const uint16_t* sp2 = reinterpret_cast<const uint16_t*>(
        w2_scale + ((size_t)e * (size_t)D + (size_t)n) * row_s_stride
    );

    if (cnt == 1) {
        const uint4* xr = reinterpret_cast<const uint4*>(sorted_mid + (size_t)beg * (size_t)I);
        float acc = 0.0f;
        for (int b2 = sl; b2 < n_blks2; b2 += 8) {
            const uint4 x0 = __ldg(xr + b2 * 4);
            const uint4 x1 = __ldg(xr + b2 * 4 + 1);
            const uint4 x2 = __ldg(xr + b2 * 4 + 2);
            const uint4 x3 = __ldg(xr + b2 * 4 + 3);
            const uint4 w = __ldg(wp4 + b2);
            const uint32_t sp = (uint32_t)__ldg(sp2 + b2);
            acc = fmaf(dot16_bf16_fp4(x0, x1, w.x, w.y), sh_fp8[sp & 0xFFu], acc);
            acc = fmaf(dot16_bf16_fp4(x2, x3, w.z, w.w), sh_fp8[sp >> 8], acc);
        }
        const float y = subwarp8_sum_f32(acc, sub_mask) * gs;
        if (sl == 0) {
            sorted_y[(size_t)beg * (size_t)D + (size_t)n] = __float2bfloat16_rn(y);
        }
        return;
    }

    for (int m0 = 0; m0 < cnt; m0 += 4) {
        const int nr = min(4, cnt - m0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b2 = sl; b2 < n_blks2; b2 += 8) {
            const uint4 w = __ldg(wp4 + b2);
            const uint32_t sp = (uint32_t)__ldg(sp2 + b2);
            const float s0 = sh_fp8[sp & 0xFFu], s1 = sh_fp8[sp >> 8];
            const uint32_t w_arr[4] = {w.x, w.y, w.z, w.w};
            const float s_arr[2] = {s0, s1};
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                float2 dw0[4], dw1[4];
                decode8_fp4(w_arr[blk * 2], dw0);
                decode8_fp4(w_arr[blk * 2 + 1], dw1);
                for (int r = 0; r < nr; ++r) {
                    const uint4* xr = reinterpret_cast<const uint4*>(
                        sorted_mid + (size_t)(beg + m0 + r) * (size_t)I
                    );
                    const uint4 x_lo = __ldg(xr + b2 * 4 + blk * 2);
                    const uint4 x_hi = __ldg(xr + b2 * 4 + blk * 2 + 1);
                    float p = dot8_bf16_f2(x_lo, dw0);
                    p = fmaf(__uint_as_float(x_hi.x << 16),          dw1[0].x, p);
                    p = fmaf(__uint_as_float(x_hi.x & 0xFFFF0000u),  dw1[0].y, p);
                    p = fmaf(__uint_as_float(x_hi.y << 16),          dw1[1].x, p);
                    p = fmaf(__uint_as_float(x_hi.y & 0xFFFF0000u),  dw1[1].y, p);
                    p = fmaf(__uint_as_float(x_hi.z << 16),          dw1[2].x, p);
                    p = fmaf(__uint_as_float(x_hi.z & 0xFFFF0000u),  dw1[2].y, p);
                    p = fmaf(__uint_as_float(x_hi.w << 16),          dw1[3].x, p);
                    p = fmaf(__uint_as_float(x_hi.w & 0xFFFF0000u),  dw1[3].y, p);
                    acc[r] = fmaf(p, s_arr[blk], acc[r]);
                }
            }
        }
        for (int r = 0; r < nr; ++r) {
            const float y = subwarp8_sum_f32(acc[r], sub_mask) * gs;
            if (sl == 0) {
                sorted_y[(size_t)(beg + m0 + r) * (size_t)D + (size_t)n] = __float2bfloat16_rn(y);
            }
        }
    }
}

// Batched fused MXFP8 Gate+Up+SiTU (8-lane sub-warps, 128-bit uint4 loads, SMEM FP8 LUT!).
// Launch: grid((I + 15) / 16, max_active, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128, 6) m3tis_mxfp8_moe_gate_up_situ_batched(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const int32_t* __restrict__ slot_tok,
    const float* __restrict__ slot_rw,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ sorted_mid,
    int32_t I,
    int32_t K,
    float gate_cap,
    float up_cap
) {
    const int act = blockIdx.y;
    if (act >= num_active_ptr[0]) return;
    __shared__ float sh_fp8[256];
    const int tid = threadIdx.x;
    init_fp8_lut(sh_fp8, tid);
    __syncthreads();

    const int sub_warp = tid >> 3;
    const int sl = tid & 7;
    const int j = blockIdx.x * 16 + sub_warp;
    if (j >= I) return;
    const unsigned sub_mask = 0xFFu << ((tid & 24));

    const int e = unique_experts[act];
    const int beg = expert_offsets[act];
    const int end = expert_offsets[act + 1];
    const int cnt = end - beg;

    const int n_ch16 = K >> 4;
    const size_t row_w_stride = (size_t)K;
    const size_t row_s_stride = (size_t)(K >> 5);
    const size_t exp_w_off = (size_t)e * (size_t)(2 * I) * row_w_stride;
    const size_t exp_s_off = (size_t)e * (size_t)(2 * I) * row_s_stride;

    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_fp8 + exp_w_off + (size_t)(2 * j) * row_w_stride);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_fp8 + exp_w_off + (size_t)(2 * j + 1) * row_w_stride);
    const uint8_t* sg_ptr = w13_scale + exp_s_off + (size_t)(2 * j) * row_s_stride;
    const uint8_t* su_ptr = w13_scale + exp_s_off + (size_t)(2 * j + 1) * row_s_stride;

    if (cnt == 1) {
        const uint4* xr = reinterpret_cast<const uint4*>(x_bf16 + (size_t)slot_tok[beg] * (size_t)K);
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int ch = sl; ch < n_ch16; ch += 8) {
            const uint4 x0 = __ldg(xr + ch * 2);
            const uint4 x1 = __ldg(xr + ch * 2 + 1);
            const uint4 wg = __ldg(wg4 + ch);
            const uint4 wu = __ldg(wu4 + ch);
            const float sg = ue8m0_to_f32(__ldg(sg_ptr + (ch >> 1)));
            const float su = ue8m0_to_f32(__ldg(su_ptr + (ch >> 1)));
            acc_g = fmaf(dot16_bf16_fp8_lut(sh_fp8, x0, x1, wg), sg, acc_g);
            acc_u = fmaf(dot16_bf16_fp8_lut(sh_fp8, x0, x1, wu), su, acc_u);
        }
        const float g = subwarp8_sum_f32(acc_g, sub_mask);
        const float u = subwarp8_sum_f32(acc_u, sub_mask);
        if (sl == 0) {
            sorted_mid[(size_t)beg * (size_t)I + (size_t)j] =
                __float2bfloat16_rn(situ_act(g, u, gate_cap, up_cap) * slot_rw[beg]);
        }
        return;
    }

    for (int m0 = 0; m0 < cnt; m0 += 4) {
        const int nr = min(4, cnt - m0);
        const uint4* xptrs[4];
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int r = 0; r < nr; ++r) {
            xptrs[r] = reinterpret_cast<const uint4*>(x_bf16 + (size_t)slot_tok[beg + m0 + r] * (size_t)K);
        }

        for (int ch = sl; ch < n_ch16; ch += 8) {
            const uint4 wg = __ldg(wg4 + ch);
            const uint4 wu = __ldg(wu4 + ch);
            const float sg = ue8m0_to_f32(__ldg(sg_ptr + (ch >> 1)));
            const float su = ue8m0_to_f32(__ldg(su_ptr + (ch >> 1)));
            float2 dg0[4], dg1[4], du0[4], du1[4];
            decode8_fp8(sh_fp8, wg.x, wg.y, dg0);
            decode8_fp8(sh_fp8, wg.z, wg.w, dg1);
            decode8_fp8(sh_fp8, wu.x, wu.y, du0);
            decode8_fp8(sh_fp8, wu.z, wu.w, du1);
            for (int r = 0; r < nr; ++r) {
                const uint4 x0 = __ldg(xptrs[r] + ch * 2);
                const uint4 x1 = __ldg(xptrs[r] + ch * 2 + 1);
                float pg = dot8_bf16_f2(x0, dg0);
                pg = fmaf(__uint_as_float(x1.x << 16),          dg1[0].x, pg);
                pg = fmaf(__uint_as_float(x1.x & 0xFFFF0000u),  dg1[0].y, pg);
                pg = fmaf(__uint_as_float(x1.y << 16),          dg1[1].x, pg);
                pg = fmaf(__uint_as_float(x1.y & 0xFFFF0000u),  dg1[1].y, pg);
                pg = fmaf(__uint_as_float(x1.z << 16),          dg1[2].x, pg);
                pg = fmaf(__uint_as_float(x1.z & 0xFFFF0000u),  dg1[2].y, pg);
                pg = fmaf(__uint_as_float(x1.w << 16),          dg1[3].x, pg);
                pg = fmaf(__uint_as_float(x1.w & 0xFFFF0000u),  dg1[3].y, pg);
                float pu = dot8_bf16_f2(x0, du0);
                pu = fmaf(__uint_as_float(x1.x << 16),          du1[0].x, pu);
                pu = fmaf(__uint_as_float(x1.x & 0xFFFF0000u),  du1[0].y, pu);
                pu = fmaf(__uint_as_float(x1.y << 16),          du1[1].x, pu);
                pu = fmaf(__uint_as_float(x1.y & 0xFFFF0000u),  du1[1].y, pu);
                pu = fmaf(__uint_as_float(x1.z << 16),          du1[2].x, pu);
                pu = fmaf(__uint_as_float(x1.z & 0xFFFF0000u),  du1[2].y, pu);
                pu = fmaf(__uint_as_float(x1.w << 16),          du1[3].x, pu);
                pu = fmaf(__uint_as_float(x1.w & 0xFFFF0000u),  du1[3].y, pu);
                acc_g[r] = fmaf(pg, sg, acc_g[r]);
                acc_u[r] = fmaf(pu, su, acc_u[r]);
            }
        }

        for (int r = 0; r < nr; ++r) {
            const float g = subwarp8_sum_f32(acc_g[r], sub_mask);
            const float u = subwarp8_sum_f32(acc_u[r], sub_mask);
            if (sl == 0) {
                const float rw = slot_rw[beg + m0 + r];
                sorted_mid[(size_t)(beg + m0 + r) * (size_t)I + (size_t)j] =
                    __float2bfloat16_rn(situ_act(g, u, gate_cap, up_cap) * rw);
            }
        }
    }
}

// Batched fused MXFP8 Down projection (8-lane sub-warps, 128-bit uint4 loads, SMEM FP8 LUT!).
// Launch: grid((D + 15) / 16, max_active, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128, 6) m3tis_mxfp8_moe_down_batched(
    const __nv_bfloat16* __restrict__ sorted_mid,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ sorted_y,
    int32_t D,
    int32_t I
) {
    const int act = blockIdx.y;
    if (act >= num_active_ptr[0]) return;
    __shared__ float sh_fp8[256];
    const int tid = threadIdx.x;
    init_fp8_lut(sh_fp8, tid);
    __syncthreads();

    const int sub_warp = tid >> 3;
    const int sl = tid & 7;
    const int n = blockIdx.x * 16 + sub_warp;
    if (n >= D) return;
    const unsigned sub_mask = 0xFFu << ((tid & 24));

    const int e = unique_experts[act];
    const int beg = expert_offsets[act];
    const int end = expert_offsets[act + 1];
    const int cnt = end - beg;

    const int n_ch16 = I >> 4;
    const size_t row_w_stride = (size_t)I;
    const size_t row_s_stride = (size_t)(I >> 5);
    const uint4* wp4 = reinterpret_cast<const uint4*>(
        w2_fp8 + ((size_t)e * (size_t)D + (size_t)n) * row_w_stride
    );
    const uint8_t* sp = w2_scale + ((size_t)e * (size_t)D + (size_t)n) * row_s_stride;

    if (cnt == 1) {
        const uint4* xr = reinterpret_cast<const uint4*>(sorted_mid + (size_t)beg * (size_t)I);
        float acc = 0.0f;
        for (int ch = sl; ch < n_ch16; ch += 8) {
            const uint4 x0 = __ldg(xr + ch * 2);
            const uint4 x1 = __ldg(xr + ch * 2 + 1);
            const uint4 w16 = __ldg(wp4 + ch);
            const float sc = ue8m0_to_f32(__ldg(sp + (ch >> 1)));
            acc = fmaf(dot16_bf16_fp8_lut(sh_fp8, x0, x1, w16), sc, acc);
        }
        const float y = subwarp8_sum_f32(acc, sub_mask);
        if (sl == 0) {
            sorted_y[(size_t)beg * (size_t)D + (size_t)n] = __float2bfloat16_rn(y);
        }
        return;
    }

    for (int m0 = 0; m0 < cnt; m0 += 4) {
        const int nr = min(4, cnt - m0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = sl; ch < n_ch16; ch += 8) {
            const uint4 w16 = __ldg(wp4 + ch);
            const float sc = ue8m0_to_f32(__ldg(sp + (ch >> 1)));
            float2 dw0[4], dw1[4];
            decode8_fp8(sh_fp8, w16.x, w16.y, dw0);
            decode8_fp8(sh_fp8, w16.z, w16.w, dw1);
            for (int r = 0; r < nr; ++r) {
                const uint4* xr = reinterpret_cast<const uint4*>(
                    sorted_mid + (size_t)(beg + m0 + r) * (size_t)I
                );
                const uint4 x0 = __ldg(xr + ch * 2);
                const uint4 x1 = __ldg(xr + ch * 2 + 1);
                float p = dot8_bf16_f2(x0, dw0);
                p = fmaf(__uint_as_float(x1.x << 16),          dw1[0].x, p);
                p = fmaf(__uint_as_float(x1.x & 0xFFFF0000u),  dw1[0].y, p);
                p = fmaf(__uint_as_float(x1.y << 16),          dw1[1].x, p);
                p = fmaf(__uint_as_float(x1.y & 0xFFFF0000u),  dw1[1].y, p);
                p = fmaf(__uint_as_float(x1.z << 16),          dw1[2].x, p);
                p = fmaf(__uint_as_float(x1.z & 0xFFFF0000u),  dw1[2].y, p);
                p = fmaf(__uint_as_float(x1.w << 16),          dw1[3].x, p);
                p = fmaf(__uint_as_float(x1.w & 0xFFFF0000u),  dw1[3].y, p);
                acc[r] = fmaf(p, sc, acc[r]);
            }
        }
        for (int r = 0; r < nr; ++r) {
            const float y = subwarp8_sum_f32(acc[r], sub_mask);
            if (sl == 0) {
                sorted_y[(size_t)(beg + m0 + r) * (size_t)D + (size_t)n] = __float2bfloat16_rn(y);
            }
        }
    }
}

// ============================================================================
// 8. On-the-fly MXFP8 -> NVFP4 Requantizer (allows 24/24 VRAM residency on 16 GiB GPUs / shared 24 GiB)
// ============================================================================
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float x) {
    if (!(x > 0.0f)) return 0u; // scales are non-negative
    if (x >= 448.0f) return 0x7Eu; // max finite E4M3FN = 448.0 (0x7F is NaN!)
    if (x < 0.0009765625f) return 0u; // < 2^-10 -> underflow to 0
    if (x < 0.015625f) {
        // Subnormal range: mant / 512, mant in 1..7
        int m = __float2int_rn(x * 512.0f);
        if (m < 1) return 0u;
        if (m >= 8) return 0x08u; // smallest normal 2^-6
        return (uint8_t)m;
    }
    // Normal range: extract IEEE754 float bits
    uint32_t bits = __float_as_uint(x);
    int exp = (int)((bits >> 23) & 0xFFu) - 127 + 7; // biased E4M3 exp in 1..15
    uint32_t mant23 = bits & 0x7FFFFFu;
    // Round mantissa to 3 bits (nearest-even)
    uint32_t round_bit = 1u << 19;
    uint32_t m3 = (mant23 + round_bit - 1u + ((mant23 >> 20) & 1u)) >> 20;
    if (m3 >= 8u) {
        m3 = 0u;
        exp += 1;
    }
    if (exp >= 15 && m3 >= 7u) return 0x7Eu; // clamp below NaN 0x7F
    if (exp >= 16) return 0x7Eu;
    if (exp <= 0) return 0x08u;
    return (uint8_t)((exp << 3) | m3);
}

__device__ __forceinline__ uint32_t f32_to_fp4_e2m1(float x) {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    // Midpoints between {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    // {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}
    uint32_t mag;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a < 5.0f) mag = 6u;
    else mag = 7u;
    return sign | mag;
}

// Compute per-expert `global_scale = amax / 2688.0f` for one MXFP8 expert matrix `[N, K]`.
// Launch: grid(1, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_mxfp8_expert_gs(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ out_gs,
    int32_t N,
    int32_t K
) {
    const int total = N * K;
    float mx = 0.0f;
    for (int idx = threadIdx.x; idx < total; idx += 256) {
        const float sc = ue8m0_to_f32(w_scale[idx >> 5]);
        const float v = fabsf(fp8_e4m3_to_f32(w_fp8[idx]) * sc);
        mx = fmaxf(mx, v);
    }
    // Warp reduce max
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) {
            out_gs[0] = fmaxf(v / 2688.0f, 1e-12f);
        }
    }
}

// Requantize one MXFP8 expert weight `[N, K]` -> native NVFP4 (`w_u8 [N, K/2]`, `w_scale [N, K/16]`).
// Each thread converts one 16-element block (half of an MXFP8 32-element block!).
// Launch: grid((N * (K / 16) + 255) / 256, 1, 1), block(256, 1, 1)
__global__ void __launch_bounds__(256) m3tis_requant_mxfp8_to_nvfp4(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_mx_scale,
    const float* __restrict__ gs_ptr,
    uint8_t* __restrict__ dst_u8,
    uint8_t* __restrict__ dst_scale,
    int32_t N,
    int32_t K
) {
    const int total_blks = N * (K >> 4);
    const int bidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blks) return;

    const float mx_sc = ue8m0_to_f32(w_mx_scale[bidx >> 1]);
    const uint8_t* src = w_fp8 + (size_t)bidx * 16;
    float vals[16];
    float blk_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = fp8_e4m3_to_f32(src[i]) * mx_sc;
        vals[i] = v;
        blk_max = fmaxf(blk_max, fabsf(v));
    }

    const float gs = gs_ptr[0];
    const float s_ideal = blk_max / (6.0f * gs);
    const uint8_t s_byte = f32_to_fp8_e4m3fn(s_ideal);
    dst_scale[bidx] = s_byte;

    const float eff_sc = fp8_e4m3_to_f32(s_byte) * gs;
    const float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    uint8_t* out = dst_u8 + (size_t)bidx * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t lo = f32_to_fp4_e2m1(vals[2 * i] * inv_sc);
        const uint32_t hi = f32_to_fp4_e2m1(vals[2 * i + 1] * inv_sc);
        out[i] = (uint8_t)(lo | (hi << 4));
    }
}

// ============================================================================
// 8. Ampere sm_86 Tensor Core Fused NVFP4 & MXFP8 Grouped-Expert Prefill
// ============================================================================
// Consumes packed NVFP4 / MXFP8 weights directly in registers via `mma.sync.m16n8k16`,
// eliminating both global BF16 weight dequantization scratch and CPU routing syncs.
// Tile: BM=16 tokens, BN=128 output cols (4 warps x 4 N-tiles of 8), BK=64 (4 K-steps of 16).
// Requires K % 64 == 0.
// Launch: grid((2 * I + 127) / 128, max_active, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128, 4) m3tis_nvfp4_moe_pf_gate_up_situ(
    const __nv_bfloat16* __restrict__ x_bf16, // [rows, K]
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const int32_t* __restrict__ slot_tok,
    const float* __restrict__ slot_rw,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_gs,
    __nv_bfloat16* __restrict__ sorted_mid, // [rows * top_k, I]
    int32_t I,
    int32_t K,
    float gate_cap,
    float up_cap
) {
    const int act = blockIdx.y;
    if (act >= num_active_ptr[0]) return;
    const int e = unique_experts[act];
    const int beg = expert_offsets[act];
    const int cnt = expert_offsets[act + 1] - beg;
    if (cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int N_out = 2 * I;
    const int n_cta = blockIdx.x * 128;
    if (n_cta >= N_out) return;

    const float gs = w13_gs[e];
    const size_t row_w_stride = (size_t)(K >> 1);
    const size_t row_s_stride = (size_t)(K >> 4);
    const size_t exp_w_base = (size_t)e * (size_t)N_out * row_w_stride;
    const size_t exp_s_base = (size_t)e * (size_t)N_out * row_s_stride;

    __shared__ __nv_bfloat16 sh_x[16][72];
    __shared__ int32_t sh_tok[16];
    __shared__ float sh_rw[16];

    const int row_l = tid >> 3;        // 0..15
    const int col_l = (tid & 7) << 3;  // 0, 8, ..., 56

    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int nr = min(16, cnt - m0);
        if (tid < nr) {
            sh_tok[tid] = slot_tok[beg + m0 + tid];
            sh_rw[tid] = slot_rw[beg + m0 + tid];
        }
        __syncthreads();

        float c[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (int kb = 0; kb < K; kb += 64) {
            if (row_l < nr) {
                *reinterpret_cast<uint4*>(&sh_x[row_l][col_l]) = *reinterpret_cast<const uint4*>(
                    x_bf16 + (size_t)sh_tok[row_l] * (size_t)K + (size_t)(kb + col_l)
                );
            } else {
                *reinterpret_cast<uint4*>(&sh_x[row_l][col_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const size_t w_kb_off = (size_t)(kb >> 1);
            const size_t s_kb_off = (size_t)(kb >> 4);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_row = n_cta + warp * 32 + nt * 8 + g;
                uint2 wq = make_uint2(0u, 0u);
                uint32_t sc4 = 0u;
                if (n_row < N_out) {
                    const uint2* wp = reinterpret_cast<const uint2*>(
                        w13_u8 + exp_w_base + (size_t)n_row * row_w_stride + w_kb_off
                    );
                    wq = __ldg(wp + t);
                    sc4 = __ldg(reinterpret_cast<const uint32_t*>(
                        w13_scale + exp_s_base + (size_t)n_row * row_s_stride + s_kb_off
                    ));
                }
#pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int kx = ks * 16 + 2 * t;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_x[g    ][kx    ]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][kx    ]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_x[g    ][kx + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][kx + 8]);

                    const int src_lane = (g << 2) | ks;
                    const uint32_t wlo = __shfl_sync(0xffffffffu, wq.x, src_lane);
                    const uint32_t whi = __shfl_sync(0xffffffffu, wq.y, src_lane);
                    const float sc = fp8_e4m3_to_f32((sc4 >> (ks * 8)) & 0xFFu) * gs;
                    const uint32_t b_lo = (wlo >> (t * 8)) & 0xFFu;
                    const uint32_t b_hi = (whi >> (t * 8)) & 0xFFu;
                    const __nv_bfloat162 h0 = __floats2bfloat162_rn(
                        fp4_e2m1_to_f32(b_lo & 0xFu) * sc,
                        fp4_e2m1_to_f32((b_lo >> 4) & 0xFu) * sc
                    );
                    const __nv_bfloat162 h1 = __floats2bfloat162_rn(
                        fp4_e2m1_to_f32(b_hi & 0xFu) * sc,
                        fp4_e2m1_to_f32((b_hi >> 4) & 0xFu) * sc
                    );
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&h0);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncthreads();
        }

        const float rw0 = (g < nr) ? sh_rw[g] : 0.0f;
        const float rw1 = (g + 8 < nr) ? sh_rw[g + 8] : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j = (n_cta >> 1) + warp * 16 + nt * 4 + t;
            if (j < I) {
                if (g < nr) {
                    sorted_mid[(size_t)(beg + m0 + g) * (size_t)I + (size_t)j] =
                        __float2bfloat16_rn(situ_act(c[nt][0], c[nt][1], gate_cap, up_cap) * rw0);
                }
                if (g + 8 < nr) {
                    sorted_mid[(size_t)(beg + m0 + g + 8) * (size_t)I + (size_t)j] =
                        __float2bfloat16_rn(situ_act(c[nt][2], c[nt][3], gate_cap, up_cap) * rw1);
                }
            }
        }
        __syncthreads();
    }
}

// Tensor Core Fused NVFP4 Down projection (`I % 64 == 0`, `D % 2 == 0`).
// Launch: grid((D + 127) / 128, max_active, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128, 4) m3tis_nvfp4_moe_pf_down(
    const __nv_bfloat16* __restrict__ sorted_mid, // [rows * top_k, I]
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_gs,
    __nv_bfloat16* __restrict__ sorted_y, // [rows * top_k, D]
    int32_t D,
    int32_t I
) {
    const int act = blockIdx.y;
    if (act >= num_active_ptr[0]) return;
    const int e = unique_experts[act];
    const int beg = expert_offsets[act];
    const int cnt = expert_offsets[act + 1] - beg;
    if (cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_cta = blockIdx.x * 128;
    if (n_cta >= D) return;

    const float gs = w2_gs[e];
    const size_t row_w_stride = (size_t)(I >> 1);
    const size_t row_s_stride = (size_t)(I >> 4);
    const size_t exp_w_base = (size_t)e * (size_t)D * row_w_stride;
    const size_t exp_s_base = (size_t)e * (size_t)D * row_s_stride;

    __shared__ __nv_bfloat16 sh_x[16][72];
    const int row_l = tid >> 3;
    const int col_l = (tid & 7) << 3;

    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int nr = min(16, cnt - m0);
        float c[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (int kb = 0; kb < I; kb += 64) {
            if (row_l < nr) {
                *reinterpret_cast<uint4*>(&sh_x[row_l][col_l]) = *reinterpret_cast<const uint4*>(
                    sorted_mid + (size_t)(beg + m0 + row_l) * (size_t)I + (size_t)(kb + col_l)
                );
            } else {
                *reinterpret_cast<uint4*>(&sh_x[row_l][col_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const size_t w_kb_off = (size_t)(kb >> 1);
            const size_t s_kb_off = (size_t)(kb >> 4);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_row = n_cta + warp * 32 + nt * 8 + g;
                uint2 wq = make_uint2(0u, 0u);
                uint32_t sc4 = 0u;
                if (n_row < D) {
                    const uint2* wp = reinterpret_cast<const uint2*>(
                        w2_u8 + exp_w_base + (size_t)n_row * row_w_stride + w_kb_off
                    );
                    wq = __ldg(wp + t);
                    sc4 = __ldg(reinterpret_cast<const uint32_t*>(
                        w2_scale + exp_s_base + (size_t)n_row * row_s_stride + s_kb_off
                    ));
                }
#pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int kx = ks * 16 + 2 * t;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_x[g    ][kx    ]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][kx    ]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_x[g    ][kx + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][kx + 8]);

                    const int src_lane = (g << 2) | ks;
                    const uint32_t wlo = __shfl_sync(0xffffffffu, wq.x, src_lane);
                    const uint32_t whi = __shfl_sync(0xffffffffu, wq.y, src_lane);
                    const float sc = fp8_e4m3_to_f32((sc4 >> (ks * 8)) & 0xFFu) * gs;
                    const uint32_t b_lo = (wlo >> (t * 8)) & 0xFFu;
                    const uint32_t b_hi = (whi >> (t * 8)) & 0xFFu;
                    const __nv_bfloat162 h0 = __floats2bfloat162_rn(
                        fp4_e2m1_to_f32(b_lo & 0xFu) * sc,
                        fp4_e2m1_to_f32((b_lo >> 4) & 0xFu) * sc
                    );
                    const __nv_bfloat162 h1 = __floats2bfloat162_rn(
                        fp4_e2m1_to_f32(b_hi & 0xFu) * sc,
                        fp4_e2m1_to_f32((b_hi >> 4) & 0xFu) * sc
                    );
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&h0);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = n_cta + warp * 32 + nt * 8 + 2 * t;
            if (col + 1 < D) {
                if (g < nr) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        sorted_y + (size_t)(beg + m0 + g) * (size_t)D + (size_t)col
                    ) = __floats2bfloat162_rn(c[nt][0], c[nt][1]);
                }
                if (g + 8 < nr) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        sorted_y + (size_t)(beg + m0 + g + 8) * (size_t)D + (size_t)col
                    ) = __floats2bfloat162_rn(c[nt][2], c[nt][3]);
                }
            }
        }
    }
}

// Tensor Core Fused MXFP8 Gate+Up+SiTU (`K % 64 == 0`, layers 20..23).
// Launch: grid((2 * I + 127) / 128, max_active, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128, 4) m3tis_mxfp8_moe_pf_gate_up_situ(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const int32_t* __restrict__ slot_tok,
    const float* __restrict__ slot_rw,
    const uint8_t* __restrict__ w13_fp8,
    const uint8_t* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ sorted_mid,
    int32_t I,
    int32_t K,
    float gate_cap,
    float up_cap
) {
    const int act = blockIdx.y;
    if (act >= num_active_ptr[0]) return;
    const int e = unique_experts[act];
    const int beg = expert_offsets[act];
    const int cnt = expert_offsets[act + 1] - beg;
    if (cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int N_out = 2 * I;
    const int n_cta = blockIdx.x * 128;
    if (n_cta >= N_out) return;

    const size_t row_w_stride = (size_t)K;
    const size_t row_s_stride = (size_t)(K >> 5);
    const size_t exp_w_base = (size_t)e * (size_t)N_out * row_w_stride;
    const size_t exp_s_base = (size_t)e * (size_t)N_out * row_s_stride;

    __shared__ __nv_bfloat16 sh_x[16][72];
    __shared__ int32_t sh_tok[16];
    __shared__ float sh_rw[16];
    const int row_l = tid >> 3;
    const int col_l = (tid & 7) << 3;

    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int nr = min(16, cnt - m0);
        if (tid < nr) {
            sh_tok[tid] = slot_tok[beg + m0 + tid];
            sh_rw[tid] = slot_rw[beg + m0 + tid];
        }
        __syncthreads();

        float c[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (int kb = 0; kb < K; kb += 64) {
            if (row_l < nr) {
                *reinterpret_cast<uint4*>(&sh_x[row_l][col_l]) = *reinterpret_cast<const uint4*>(
                    x_bf16 + (size_t)sh_tok[row_l] * (size_t)K + (size_t)(kb + col_l)
                );
            } else {
                *reinterpret_cast<uint4*>(&sh_x[row_l][col_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const size_t s_kb_off = (size_t)(kb >> 5);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_row = n_cta + warp * 32 + nt * 8 + g;
                uint4 wq = make_uint4(0u, 0u, 0u, 0u);
                uint16_t sc2 = 0u;
                if (n_row < N_out) {
                    const uint4* wp = reinterpret_cast<const uint4*>(
                        w13_fp8 + exp_w_base + (size_t)n_row * row_w_stride + (size_t)kb
                    );
                    wq = __ldg(wp + t);
                    sc2 = __ldg(reinterpret_cast<const uint16_t*>(
                        w13_scale + exp_s_base + (size_t)n_row * row_s_stride + s_kb_off
                    ));
                }
                const float sc0 = (n_row < N_out) ? ue8m0_to_f32(sc2 & 0xFFu) : 0.0f;
                const float sc1 = (n_row < N_out) ? ue8m0_to_f32((sc2 >> 8) & 0xFFu) : 0.0f;
#pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int kx = ks * 16 + 2 * t;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_x[g    ][kx    ]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][kx    ]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_x[g    ][kx + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][kx + 8]);

                    const int src_lane = (g << 2) | ks;
                    const uint32_t w0 = __shfl_sync(0xffffffffu, wq.x, src_lane);
                    const uint32_t w1 = __shfl_sync(0xffffffffu, wq.y, src_lane);
                    const uint32_t w2 = __shfl_sync(0xffffffffu, wq.z, src_lane);
                    const uint32_t w3 = __shfl_sync(0xffffffffu, wq.w, src_lane);
                    const uint32_t p0 = ((t < 2) ? w0 : w1) >> ((t & 1) * 16);
                    const uint32_t p1 = ((t < 2) ? w2 : w3) >> ((t & 1) * 16);
                    const float sc = (ks < 2) ? sc0 : sc1;
                    const __nv_bfloat162 h0 = __floats2bfloat162_rn(
                        fp8_e4m3_to_f32(p0 & 0xFFu) * sc,
                        fp8_e4m3_to_f32((p0 >> 8) & 0xFFu) * sc
                    );
                    const __nv_bfloat162 h1 = __floats2bfloat162_rn(
                        fp8_e4m3_to_f32(p1 & 0xFFu) * sc,
                        fp8_e4m3_to_f32((p1 >> 8) & 0xFFu) * sc
                    );
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&h0);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncthreads();
        }

        const float rw0 = (g < nr) ? sh_rw[g] : 0.0f;
        const float rw1 = (g + 8 < nr) ? sh_rw[g + 8] : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j = (n_cta >> 1) + warp * 16 + nt * 4 + t;
            if (j < I) {
                if (g < nr) {
                    sorted_mid[(size_t)(beg + m0 + g) * (size_t)I + (size_t)j] =
                        __float2bfloat16_rn(situ_act(c[nt][0], c[nt][1], gate_cap, up_cap) * rw0);
                }
                if (g + 8 < nr) {
                    sorted_mid[(size_t)(beg + m0 + g + 8) * (size_t)I + (size_t)j] =
                        __float2bfloat16_rn(situ_act(c[nt][2], c[nt][3], gate_cap, up_cap) * rw1);
                }
            }
        }
        __syncthreads();
    }
}

// Tensor Core Fused MXFP8 Down projection (`I % 64 == 0`, `D % 2 == 0`).
// Launch: grid((D + 127) / 128, max_active, 1), block(128, 1, 1)
__global__ void __launch_bounds__(128, 4) m3tis_mxfp8_moe_pf_down(
    const __nv_bfloat16* __restrict__ sorted_mid,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ sorted_y,
    int32_t D,
    int32_t I
) {
    const int act = blockIdx.y;
    if (act >= num_active_ptr[0]) return;
    const int e = unique_experts[act];
    const int beg = expert_offsets[act];
    const int cnt = expert_offsets[act + 1] - beg;
    if (cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_cta = blockIdx.x * 128;
    if (n_cta >= D) return;

    const size_t row_w_stride = (size_t)I;
    const size_t row_s_stride = (size_t)(I >> 5);
    const size_t exp_w_base = (size_t)e * (size_t)D * row_w_stride;
    const size_t exp_s_base = (size_t)e * (size_t)D * row_s_stride;

    __shared__ __nv_bfloat16 sh_x[16][72];
    const int row_l = tid >> 3;
    const int col_l = (tid & 7) << 3;

    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int nr = min(16, cnt - m0);
        float c[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (int kb = 0; kb < I; kb += 64) {
            if (row_l < nr) {
                *reinterpret_cast<uint4*>(&sh_x[row_l][col_l]) = *reinterpret_cast<const uint4*>(
                    sorted_mid + (size_t)(beg + m0 + row_l) * (size_t)I + (size_t)(kb + col_l)
                );
            } else {
                *reinterpret_cast<uint4*>(&sh_x[row_l][col_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const size_t s_kb_off = (size_t)(kb >> 5);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_row = n_cta + warp * 32 + nt * 8 + g;
                uint4 wq = make_uint4(0u, 0u, 0u, 0u);
                uint16_t sc2 = 0u;
                if (n_row < D) {
                    const uint4* wp = reinterpret_cast<const uint4*>(
                        w2_fp8 + exp_w_base + (size_t)n_row * row_w_stride + (size_t)kb
                    );
                    wq = __ldg(wp + t);
                    sc2 = __ldg(reinterpret_cast<const uint16_t*>(
                        w2_scale + exp_s_base + (size_t)n_row * row_s_stride + s_kb_off
                    ));
                }
                const float sc0 = (n_row < D) ? ue8m0_to_f32(sc2 & 0xFFu) : 0.0f;
                const float sc1 = (n_row < D) ? ue8m0_to_f32((sc2 >> 8) & 0xFFu) : 0.0f;
#pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int kx = ks * 16 + 2 * t;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_x[g    ][kx    ]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][kx    ]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_x[g    ][kx + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_x[g + 8][kx + 8]);

                    const int src_lane = (g << 2) | ks;
                    const uint32_t w0 = __shfl_sync(0xffffffffu, wq.x, src_lane);
                    const uint32_t w1 = __shfl_sync(0xffffffffu, wq.y, src_lane);
                    const uint32_t w2 = __shfl_sync(0xffffffffu, wq.z, src_lane);
                    const uint32_t w3 = __shfl_sync(0xffffffffu, wq.w, src_lane);
                    const uint32_t p0 = ((t < 2) ? w0 : w1) >> ((t & 1) * 16);
                    const uint32_t p1 = ((t < 2) ? w2 : w3) >> ((t & 1) * 16);
                    const float sc = (ks < 2) ? sc0 : sc1;
                    const __nv_bfloat162 h0 = __floats2bfloat162_rn(
                        fp8_e4m3_to_f32(p0 & 0xFFu) * sc,
                        fp8_e4m3_to_f32((p0 >> 8) & 0xFFu) * sc
                    );
                    const __nv_bfloat162 h1 = __floats2bfloat162_rn(
                        fp8_e4m3_to_f32(p1 & 0xFFu) * sc,
                        fp8_e4m3_to_f32((p1 >> 8) & 0xFFu) * sc
                    );
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&h0);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = n_cta + warp * 32 + nt * 8 + 2 * t;
            if (col + 1 < D) {
                if (g < nr) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        sorted_y + (size_t)(beg + m0 + g) * (size_t)D + (size_t)col
                    ) = __floats2bfloat162_rn(c[nt][0], c[nt][1]);
                }
                if (g + 8 < nr) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        sorted_y + (size_t)(beg + m0 + g + 8) * (size_t)D + (size_t)col
                    ) = __floats2bfloat162_rn(c[nt][2], c[nt][3]);
                }
            }
        }
    }
}

} // extern "C"
