// Clean-room M3TiS sm_86 Direct cp.async EXL3 Dense Linear Kernels (MCG + MUL1, 1b..8b).
// EXL3 trellis bit-packing & MCG/MUL1 codebook math follows ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp).
//
// Executes Y[rows, N] = X[rows, K] @ W_exl3^T directly on native EXL3 trellis weights in VRAM
// without dequantizing to BF16 or repacking to affine Q4:
//   1. `m3tis_exl3_dense_rot_in`:      X_hat[rows, K] = FWHT128(X * suh) * HAD_SCALE (fp16)
//   2. `m3tis_exl3_dense_m8_k*_cb*`:   rows=1..=8 double-buffered cp.async.cg 4-warp swapped-MMA
//                                      with zero __syncthreads() in the K-loop, fused FWHT128*svh
//                                      epilogue when sk==1, and deterministic split-K write when sk>1
//   3. `m3tis_exl3_dense_reduce_svh`:  deterministic 0..sk reduction + FWHT128*svh -> BF16/FP32
//   4. `m3tis_exl3_dense_pf_k*_cb*`:   rows>8 double-buffered cp.async.cg 32x128 4-warp TC GEMM
//                                      with fused FWHT128*svh epilogue (zero intermediate Z scratch)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace m3tis_exl3_dense {

constexpr float HAD_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

__device__ __forceinline__ void store_dense(void* out, size_t index, float value, int dtype) {
    if (dtype == 2) static_cast<float*>(out)[index] = value;
    else if (dtype == 1) static_cast<__nv_bfloat16*>(out)[index] = __float2bfloat16_rn(value);
    else static_cast<half*>(out)[index] = __float2half_rn(value);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* glob_src) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_src) : "memory");
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* glob_src) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_src) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
}

// Unscaled 128-point Walsh-Hadamard transform (32 lanes x 4 floats/lane).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1];
    const float c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
        }
    }
}

template <int K2>
__host__ __device__ constexpr int tile_words() {
    return 4 * K2; // 16x16 = 256 vals * (K2/2) bits / 32 bits
}

template <int K2>
__host__ __device__ constexpr int stream_end(int p) {
    return ((p + 1) * K2) / 2;
}

template <int K2>
__host__ __device__ constexpr int lane_words() {
    int most = 0;
    for (int l = 0; l < 32; ++l) {
        const int first = (stream_end<K2>(8 * l) - 16 + 128 * K2) % 32;
        const int need = first + stream_end<K2>(8 * l + 7) - stream_end<K2>(8 * l) + 16;
        if (need > most) most = need;
    }
    return (most + 31) / 32;
}

template <int K2>
__device__ __forceinline__ void lane_start(int lane, int& word, int& offset) {
    const int first = 4 * lane * K2 + K2 / 2 - 16 + 128 * K2;
    word = (first >> 5) % tile_words<K2>();
    offset = first & 31;
}

__device__ __forceinline__ uint32_t window16(uint32_t hi, uint32_t mid, uint32_t lo, int d) {
    if (d <= 16) return (hi >> (16 - d)) & 0xffffu;
    if (d < 32) return __funnelshift_l(mid, hi, d) >> 16;
    if (d <= 48) return (mid >> (48 - d)) & 0xffffu;
    return __funnelshift_l(lo, mid, d - 32) >> 16;
}

// MCG codebook (CB = 1)
__device__ __forceinline__ uint32_t decode2_mcg(uint32_t s0, uint32_t s1) {
    uint32_t x0 = (s0 * 0xCBAC1FEDu & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint32_t x1 = (s1 * 0xCBAC1FEDu & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint32_t lo = __byte_perm(x0, x1, 0x5410);
    const uint32_t hi = __byte_perm(x0, x1, 0x7632);
    const half2 r = __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// MUL1 codebook (CB = 2)
__device__ __forceinline__ uint32_t decode2_mul1(uint32_t s0, uint32_t s1) {
    const uint32_t x0 = s0 * 0x83DCD12Du;
    const uint32_t x1 = s1 * 0x83DCD12Du;
    const uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const uint32_t packed = __byte_perm(sum0, sum1, 0x5410);
    const half2 h = *reinterpret_cast<const half2*>(&packed);
    const half2 k_inv = __half2half2(__ushort_as_half(0x1EEEu));
    const half2 k_bias = __half2half2(__ushort_as_half(0xC931u));
    const half2 r = __hfma2(h, k_inv, k_bias);
    return *reinterpret_cast<const uint32_t*>(&r);
}

template <int CB>
__device__ __forceinline__ uint32_t decode2_cb(uint32_t s0, uint32_t s1) {
    if constexpr (CB == 1) {
        return decode2_mcg(s0, s1);
    } else {
        return decode2_mul1(s0, s1);
    }
}

template <int K2, int CB>
__device__ __forceinline__ void decode_tile_smem(
    const uint32_t* tile,
    int lane,
    uint32_t (&b0)[2],
    uint32_t (&b1)[2]
) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    int word, offset;
    lane_start<K2>(lane, word, offset);
    uint32_t w[LW];
#pragma unroll
    for (int i = 0; i < LW; ++i) {
        w[i] = tile[(word + i) % TW];
    }
    const uint32_t c = LW > 2 ? w[LW > 2 ? 2 : 0] : 0u;
    const uint32_t hi = __funnelshift_l(w[1], w[0], offset);
    const uint32_t mid = __funnelshift_l(c, w[1], offset);
    // At k2=15 the last state can straddle the third and fourth words.
    uint32_t lo = c << offset;
    if constexpr (LW == 4) lo = __funnelshift_l(w[3], c, offset);
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j] = window16(hi, mid, lo, stream_end<K2>(j) - stream_end<K2>(0));
    }
    b0[0] = decode2_cb<CB>(s[0], s[1]);
    b0[1] = decode2_cb<CB>(s[2], s[3]);
    b1[0] = decode2_cb<CB>(s[4], s[5]);
    b1[1] = decode2_cb<CB>(s[6], s[7]);
}

// =================================================================================================
// Decode & Speculative Verify (`rows in 1..=8`):
// 4 warps x 128 output cols (`NT = 8`), per-warp independent 2-stage cp.async.cg pipeline (ZERO
// __syncthreads() in K-loop!), swapped-operand mma.sync.m16n8k16.f16 (bit-exact rows=1 vs rows=2..8).
// When sk == 1, runs fused FWHT128 * HAD_SCALE * svh in epilogue and writes directly to `out`.
// When sk > 1, writes partial sums to `z_part[split, rows, N]` for deterministic reduction.
// Launch: grid(N / 128, sk, 1), block(128, 1, 1)
// =================================================================================================
template <int K2, int CB, bool OneRow = false>
__device__ __forceinline__ void dense_m8_impl(
    const half* __restrict__ x_hat,       // [rows, K] fp16 (contiguous stride K)
    const uint32_t* __restrict__ trellis, // [K/16, N/16, 4*K2] u32
    const half* __restrict__ svh,         // [N] fp16
    float* __restrict__ z_part,           // [sk, rows, N] fp32 (only used when sk > 1)
    void* __restrict__ out,               // [rows, out_stride] bf16 or f32 (only used when sk == 1)
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t sk,
    int32_t out_dtype
) {
    constexpr int NT = OneRow ? 2 : 8;
    constexpr int COLS = 16 * NT;
    constexpr int TW = tile_words<K2>();
    constexpr int VEC16_PER_WARP = NT * TW / 4; // (8 * TW * 4B) / 16B

    const int nblock = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int ntiles = N >> 4;
    const int nt0 = nblock * NT;
    const int n0 = nblock * COLS;

    const int total_groups = K >> 6; // K / 64 (each group = 4 kt slices, 1 per warp)
    const int n_iters = total_groups / sk;
    const int kt_base = split * (n_iters * 4) + warp;
    const size_t kstride_u32 = (size_t)ntiles * (size_t)TW;

    union Smem {
        struct {
            uint32_t sh_t[2][4][NT * TW];
            half sh_x[2][4][OneRow ? 1 : 8][16];
        } pipe;
        float sh_red[4][OneRow ? 1 : 8][COLS];
    };
    __shared__ __align__(16) Smem smem;

    auto issue_stage = [&](int stage, int iter) {
        const int kt = kt_base + iter * 4;
        const uint32_t* src_t = trellis + (size_t)kt * kstride_u32 + (size_t)nt0 * (size_t)TW;
        uint32_t* dst_t = smem.pipe.sh_t[stage][warp];
#pragma unroll
        for (int idx = lane; idx < VEC16_PER_WARP; idx += 32) {
            cp_async_cg_16(dst_t + idx * 4, src_t + idx * 4);
        }
        if (!OneRow && lane < 16) {
            const int xr = lane >> 1;       // 0..7
            const int xc = (lane & 1) << 3; // 0 or 8
            if (xr < rows) {
                cp_async_ca_16(
                    &smem.pipe.sh_x[stage][warp][xr][xc],
                    x_hat + (size_t)xr * (size_t)K + (size_t)kt * 16 + xc
                );
            } else {
                *reinterpret_cast<uint4*>(&smem.pipe.sh_x[stage][warp][xr][xc]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.0f;

    if (n_iters > 0) {
        issue_stage(0, 0);
        if (n_iters > 1) {
            issue_stage(1, 1);
        }
    }

    for (int iter = 0; iter < n_iters; ++iter) {
        const int cur = iter & 1;
        if (iter + 1 < n_iters) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncwarp();

        uint32_t bx[2];
        if constexpr (OneRow) {
            const int xi = (kt_base + iter * 4) * 16 + 2 * t;
            const half* row = x_hat + xi;
            bx[0] = g ? 0u : *reinterpret_cast<const uint32_t*>(row);
            bx[1] = g ? 0u : *reinterpret_cast<const uint32_t*>(row + 8);
        } else {
            bx[0] = *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][warp][g][2 * t]);
            bx[1] = *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][warp][g][2 * t + 8]);
        }
        const uint32_t* base_t = smem.pipe.sh_t[cur][warp];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t b0[2], b1[2];
            decode_tile_smem<K2, CB>(base_t + j * TW, lane, b0, b1);
            const uint32_t aw[4] = {b0[0], b1[0], b0[1], b1[1]};
            mma_m16n8k16_f16(acc[j], aw, bx);
        }

        if (iter + 2 < n_iters) {
            __syncwarp();
            issue_stage(cur, iter + 2);
        }
    }

    // Ensure every warp finished reading smem.pipe before writing unioned smem.sh_red.
    __syncthreads();

#pragma unroll
    for (int j = 0; j < NT; ++j) {
        if constexpr (OneRow) {
            if (t == 0) {
                smem.sh_red[warp][0][j * 16 + g] = acc[j][0];
                smem.sh_red[warp][0][j * 16 + g + 8] = acc[j][2];
            }
        } else {
            smem.sh_red[warp][2 * t][j * 16 + g]         = acc[j][0];
            smem.sh_red[warp][2 * t + 1][j * 16 + g]     = acc[j][1];
            smem.sh_red[warp][2 * t][j * 16 + g + 8]     = acc[j][2];
            smem.sh_red[warp][2 * t + 1][j * 16 + g + 8] = acc[j][3];
        }
    }
    __syncthreads();

    const int col = 4 * lane;
    // OneRow writes partial sums for a 32-column tile. The existing 128-column
    // reduction completes its split-K and Hadamard transform in the original order.
    if (OneRow && col >= COLS) return;
    for (int r = warp; r < rows; r += 4) {
        const float4 s0 = *reinterpret_cast<const float4*>(&smem.sh_red[0][r][col]);
        const float4 s1 = *reinterpret_cast<const float4*>(&smem.sh_red[1][r][col]);
        const float4 s2 = *reinterpret_cast<const float4*>(&smem.sh_red[2][r][col]);
        const float4 s3 = *reinterpret_cast<const float4*>(&smem.sh_red[3][r][col]);
        float v[4] = {
            s0.x + s1.x + s2.x + s3.x,
            s0.y + s1.y + s2.y + s3.y,
            s0.z + s1.z + s2.z + s3.z,
            s0.w + s1.w + s2.w + s3.w,
        };
        if (sk == 1) {
            fwht128(v, lane);
            const half* sv = svh + n0 + col;
            const size_t base_idx = (size_t)r * (size_t)out_stride + (size_t)(n0 + col);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                m3tis_exl3_dense::store_dense(out, base_idx + j, v[j] * HAD_SCALE * __half2float(sv[j]), out_dtype);
        } else {
            float* dst = z_part + ((size_t)split * (size_t)rows + (size_t)r) * (size_t)N + (size_t)(n0 + col);
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

// Fused singleton inputs (see dense_m1f_impl).
struct FusedIo {
    const void* x;      // [K] raw input row
    int x_dtype;        // 0 fp16, 1 bf16, 2 fp32 (as rotate_input)
    const half* suh;    // [K] fp16
    unsigned* counters; // [N / 128] zero; each segment's last block resets its counter
};
constexpr int FUSED_X = 1408; // largest chunk-aligned split range: 1280 + 128

// Fused singleton (rows == 1): one launch replaces rot_in + m1 + reduce_svh with the same
// arithmetic in the same order. Block (nblock, split) covers 32 columns and one K split:
//   1. load the split's 128-input chunks (x * suh) into registers, then start STAGES - 1 weight
//      stages, then FWHT128 the chunks into shared memory while the weights stream in;
//   2. each warp walks every 4th 16-row k-tile through a STAGES-deep cp.async ring;
//   3. the block's partial goes to z_part; the last block of each 128-column segment (counter)
//      sums the sk partials in split order, runs FWHT128 * HAD_SCALE * svh and resets the counter.
// `io.x` must be 16-byte aligned for fp32 and 8-byte aligned for fp16/bf16.
template <int K2, int CB, int STAGES>
__device__ __forceinline__ void dense_m1f_impl(
    const uint32_t* __restrict__ trellis, // [K/16, N/16, 4*K2] u32
    const half* __restrict__ svh,         // [N] fp16
    float* __restrict__ z_part,           // [sk, N] fp32
    void* __restrict__ out,               // [N] bf16, f32 or f16
    int32_t N,
    int32_t K,
    int32_t sk,
    int32_t out_dtype,
    FusedIo io,
    int nblock,
    int split
) {
    constexpr int NT = 2;
    constexpr int COLS = 16 * NT;
    constexpr int TW = tile_words<K2>();
    constexpr int VEC16_PER_WARP = NT * TW / 4;
    constexpr int RR = (FUSED_X / 128 + 3) / 4; // input chunks per warp

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int ntiles = N >> 4;
    const int nt0 = nblock * NT;
    const int n0 = nblock * COLS;
    const int n_iters = (K >> 6) / sk;
    const int kt_base = split * (n_iters * 4) + warp;
    const size_t kstride_u32 = (size_t)ntiles * (size_t)TW;

    union Smem {
        uint32_t sh_t[STAGES][4][NT * TW];
        float sh_red[4][COLS];
    };
    __shared__ __align__(16) Smem smem;
    __shared__ __align__(16) half sh_xr[FUSED_X];

    auto issue_stage = [&](int stage, int iter) {
        const int kt = kt_base + iter * 4;
        const uint32_t* src_t = trellis + (size_t)kt * kstride_u32 + (size_t)nt0 * (size_t)TW;
        uint32_t* dst_t = smem.sh_t[stage][warp];
#pragma unroll
        for (int idx = lane; idx < VEC16_PER_WARP; idx += 32) cp_async_cg_16(dst_t + idx * 4, src_t + idx * 4);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int k_lo = split * n_iters * 64;
    const int c0 = k_lo / 128, c1 = (k_lo + n_iters * 64 + 127) / 128;
    const int xr0 = c0 * 128;
    float v[RR][4];
#pragma unroll
    for (int r = 0; r < RR; ++r) {
        const int c = c0 + warp + 4 * r;
        if (c < c1) {
            const int col = c * 128 + 4 * lane;
            if (io.x_dtype == 2) {
                const float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(io.x) + col);
                v[r][0] = f.x;
                v[r][1] = f.y;
                v[r][2] = f.z;
                v[r][3] = f.w;
            } else {
                const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(io.x) + col);
                const uint32_t w[2] = {u.x, u.y};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint16_t b = (w[j >> 1] >> (16 * (j & 1))) & 0xffffu;
                    v[r][j] = io.x_dtype == 1 ? __bfloat162float(__ushort_as_bfloat16(b))
                                              : __half2float(__ushort_as_half(b));
                }
            }
            const uint2 su = *reinterpret_cast<const uint2*>(io.suh + col);
            const half2 s01 = *reinterpret_cast<const half2*>(&su.x);
            const half2 s23 = *reinterpret_cast<const half2*>(&su.y);
            v[r][0] *= __low2float(s01);
            v[r][1] *= __high2float(s01);
            v[r][2] *= __low2float(s23);
            v[r][3] *= __high2float(s23);
        }
    }
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < n_iters) issue_stage(s, s);
        else asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
#pragma unroll
    for (int r = 0; r < RR; ++r) {
        const int c = c0 + warp + 4 * r;
        if (c < c1) { // warp-uniform
            fwht128(v[r], lane);
            const int col = c * 128 + 4 * lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) sh_xr[col - xr0 + j] = __float2half_rn(v[r][j] * HAD_SCALE);
        }
    }
    __syncthreads();

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.0f;

    for (int iter = 0; iter < n_iters; ++iter) {
        const int cur = iter % STAGES;
        if (iter + STAGES - 1 < n_iters) {
            // The slot refilled here was consumed by this warp in iteration iter - 1.
            __syncwarp();
            issue_stage((iter + STAGES - 1) % STAGES, iter + STAGES - 1);
        } else {
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 1) : "memory");
        __syncwarp();

        const half* row = sh_xr + (kt_base + iter * 4) * 16 + 2 * t - xr0;
        uint32_t bx[2];
        bx[0] = g ? 0u : *reinterpret_cast<const uint32_t*>(row);
        bx[1] = g ? 0u : *reinterpret_cast<const uint32_t*>(row + 8);
        const uint32_t* base_t = smem.sh_t[cur][warp];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t b0[2], b1[2];
            decode_tile_smem<K2, CB>(base_t + j * TW, lane, b0, b1);
            const uint32_t aw[4] = {b0[0], b1[0], b0[1], b1[1]};
            mma_m16n8k16_f16(acc[j], aw, bx);
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    // Every warp finished reading smem.sh_t before the unioned smem.sh_red is written.
    __syncthreads();

#pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (t == 0) {
            smem.sh_red[warp][j * 16 + g] = acc[j][0];
            smem.sh_red[warp][j * 16 + g + 8] = acc[j][2];
        }
    }
    __syncthreads();

    const int col = 4 * lane;
    if (warp == 0 && col < COLS) {
        const float4 s0 = *reinterpret_cast<const float4*>(&smem.sh_red[0][col]);
        const float4 s1 = *reinterpret_cast<const float4*>(&smem.sh_red[1][col]);
        const float4 s2 = *reinterpret_cast<const float4*>(&smem.sh_red[2][col]);
        const float4 s3 = *reinterpret_cast<const float4*>(&smem.sh_red[3][col]);
        float* dst = z_part + (size_t)split * (size_t)N + (size_t)(n0 + col);
        *reinterpret_cast<float4*>(dst) = make_float4(
            s0.x + s1.x + s2.x + s3.x, s0.y + s1.y + s2.y + s3.y,
            s0.z + s1.z + s2.z + s3.z, s0.w + s1.w + s2.w + s3.w);
    }
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    const int seg = n0 / 128;
    if (threadIdx.x == 0) last = atomicAdd(io.counters + seg, 1u) == unsigned(128 / COLS * sk - 1);
    __syncthreads();
    if (!last || warp) return;
    const int scol = seg * 128 + col;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < sk; ++s) {
        const float4 p = __ldcg(reinterpret_cast<const float4*>(z_part + (size_t)s * (size_t)N + scol));
        sum[0] += p.x;
        sum[1] += p.y;
        sum[2] += p.z;
        sum[3] += p.w;
    }
    fwht128(sum, lane);
    const half* sv = svh + scol;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        store_dense(out, (size_t)scol + j, sum[j] * HAD_SCALE * __half2float(sv[j]), out_dtype);
    if (lane == 0) io.counters[seg] = 0;
}

// Up to four singleton projections of one input in one launch (GDN qkv + z, attention q + k + v).
// Projection i owns `blocks = n / 32 * sk` consecutive blocks laid out as its own (n / 32, sk) grid,
// its own partial range and its own n / 128 counters.
struct M1fProj {
    const uint32_t* trellis;
    const half* suh;
    const half* svh;
    float* partial;
    void* out;
    unsigned* counters;
    int n, sk, out_dtype, blocks;
};
constexpr int M1F_MAX_PROJ = 4;
// Optional FP16 dot products of the same F32 input run as the launch's first `blocks` blocks
// (GDN a + b). Bit-identical to q4_small_projections: weights pre-permuted so lane l of chunk
// `start` holds inputs start + i * 32 + l in its eight packed halves; one warp per output.
struct M1fSmall {
    const half* first;
    const half* second;
    float* out_first;
    float* out_second;
    int channels, blocks;
};
struct M1fMulti {
    M1fProj p[M1F_MAX_PROJ];
    int count;
    M1fSmall small;
};

__device__ __forceinline__ void m1f_small(const float* x, const M1fSmall& s, int block, int k) {
    const int lane = threadIdx.x % 32;
    const int output = block * 4 + threadIdx.x / 32;
    if (output >= s.channels * (s.second ? 2 : 1)) return;
    const bool other = output >= s.channels;
    const int col = other ? output - s.channels : output;
    const half* weights = (other ? s.second : s.first) + (size_t)col * (size_t)k;
    float sum = 0;
    for (int start = 0; start < k; start += 256) {
        uint4 packed = *reinterpret_cast<const uint4*>(weights + start + lane * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sum = fmaf(x[start + i * 32 + lane], __half2float(reinterpret_cast<const half*>(&packed)[i]), sum);
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (!lane) (other ? s.out_second : s.out_first)[col] = sum;
}

// =================================================================================================
// Prefill & Wide Verify (`rows > 8`):
// 4 warps x 32x128 output tile (`M_TILE = 32`, `N_TILE = 128`, 2 N-tiles per warp), 4-stage
// single-barrier cooperative cp.async.cg pipeline, 2x weight reuse across M-tiles.
// When sk == 1, runs fused FWHT128 * HAD_SCALE * svh epilogue directly into `out`.
// When sk > 1, writes partial sums to `z_part[split, rows, N]` for deterministic reduction.
// Launch: grid(N / 128, (rows + 31) / 32, sk), block(128, 1, 1)
// =================================================================================================
template <int K2, int CB>
__device__ __forceinline__ void dense_pf_impl(
    const half* __restrict__ x_hat,       // [rows, K] fp16 (contiguous stride K)
    const uint32_t* __restrict__ trellis, // [K/16, N/16, 4*K2] u32
    const half* __restrict__ svh,         // [N] fp16
    float* __restrict__ z_part,           // [sk, rows, N] fp32 (only used when sk > 1)
    void* __restrict__ out,               // [rows, out_stride] bf16 or f32 (only used when sk == 1)
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t sk,
    int32_t split,
    int32_t out_dtype
) {
    constexpr int NT_CTA = 8;
    constexpr int TW = tile_words<K2>();
    constexpr int VEC16_CTA = 2 * TW; // (8 * TW * 4B) / 16B

    const int nblock = blockIdx.x;
    const int r0 = blockIdx.y * 32;
    if (r0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int t = lane & 3;    // 0..3

    const int ntiles = N >> 4;
    const int nt0 = nblock * NT_CTA;
    const int n0 = nblock * 128;
    const int n_kt = K >> 4;
    const int kt_count = n_kt / sk;
    const int kt_start = split * kt_count;
    const size_t kstride_u32 = (size_t)ntiles * (size_t)TW;

    // 4 stages max 12,288 B at K2=16, strictly <= sh_out (16,384 B) -> 0 extra SMEM.
    union Smem {
        struct {
            uint32_t sh_t[4][NT_CTA * TW];
            half sh_x[4][32][16];
        } pipe;
        float sh_out[32][128];
    };
    __shared__ __align__(16) Smem smem;

    auto issue_stage = [&](int stage, int kt) {
        const uint32_t* src_t = trellis + (size_t)kt * kstride_u32 + (size_t)nt0 * (size_t)TW;
        uint32_t* dst_t = smem.pipe.sh_t[stage];
#pragma unroll
        for (int idx = tid; idx < VEC16_CTA; idx += 128) {
            cp_async_cg_16(dst_t + idx * 4, src_t + idx * 4);
        }
        if (tid >= 64) {
            const int xid = tid - 64;        // 0..63
            const int xr = xid >> 1;         // 0..31
            const int xc = (xid & 1) << 3;   // 0 or 8
            if (r0 + xr < rows) {
                cp_async_ca_16(
                    &smem.pipe.sh_x[stage][xr][xc],
                    x_hat + (size_t)(r0 + xr) * (size_t)K + (size_t)kt * 16 + xc
                );
            } else {
                *reinterpret_cast<uint4*>(&smem.pipe.sh_x[stage][xr][xc]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[2][2][2][4]; // [m_tile 0..1][n_local 0..1][n_half 0..1][4]
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][j][h][c] = 0.0f;

    if (kt_count > 0) issue_stage(0, kt_start);
    if (kt_count > 1) issue_stage(1, kt_start + 1);
    if (kt_count > 2) issue_stage(2, kt_start + 2);

    for (int idx = 0; idx < kt_count; ++idx) {
        const int cur = idx & 3;
        if (idx + 2 < kt_count) {
            asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        } else if (idx + 1 < kt_count) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        // Single barrier per tile: makes `cur` visible across warps AND guarantees all
        // warps finished reading `(idx - 1) & 3 == (idx + 3) & 3` before refilling it.
        __syncthreads();

        if (idx + 3 < kt_count) {
            issue_stage((idx + 3) & 3, kt_start + idx + 3);
        }

        const uint32_t a0[4] = {
            *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][g][2 * t]),
            *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][g + 8][2 * t]),
            *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][g][2 * t + 8]),
            *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][g + 8][2 * t + 8]),
        };
        const uint32_t a1[4] = {
            *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][16 + g][2 * t]),
            *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][24 + g][2 * t]),
            *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][16 + g][2 * t + 8]),
            *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][24 + g][2 * t + 8]),
        };

        const uint32_t* base_t = smem.pipe.sh_t[cur] + (warp * 2) * TW;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t b0[2], b1[2];
            decode_tile_smem<K2, CB>(base_t + j * TW, lane, b0, b1);
            mma_m16n8k16_f16(acc[0][j][0], a0, b0);
            mma_m16n8k16_f16(acc[0][j][1], a0, b1);
            mma_m16n8k16_f16(acc[1][j][0], a1, b0);
            mma_m16n8k16_f16(acc[1][j][1], a1, b1);
        }
    }

    __syncthreads();

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int rm0 = m * 16 + g;
        const int rm1 = rm0 + 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = (warp * 2 + j) * 16 + h * 8 + 2 * t;
                smem.sh_out[rm0][col]     = acc[m][j][h][0];
                smem.sh_out[rm0][col + 1] = acc[m][j][h][1];
                smem.sh_out[rm1][col]     = acc[m][j][h][2];
                smem.sh_out[rm1][col + 1] = acc[m][j][h][3];
            }
        }
    }
    __syncthreads();

    const int col = 4 * lane;
    if (sk == 1) {
        const half* sv = svh + n0 + col;
        float sv_f[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sv_f[j] = HAD_SCALE * __half2float(sv[j]);

        for (int r = warp; r < 32; r += 4) {
            if (r0 + r >= rows) break;
            const float4 u = *reinterpret_cast<const float4*>(&smem.sh_out[r][col]);
            float v[4] = {u.x, u.y, u.z, u.w};
            fwht128(v, lane);
            const size_t base_idx = (size_t)(r0 + r) * (size_t)out_stride + (size_t)(n0 + col);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                m3tis_exl3_dense::store_dense(out, base_idx + j, v[j] * sv_f[j], out_dtype);
        }
    } else {
        for (int r = warp; r < 32; r += 4) {
            if (r0 + r >= rows) break;
            const float4 u = *reinterpret_cast<const float4*>(&smem.sh_out[r][col]);
            float* dst = z_part
                + ((size_t)split * (size_t)rows + (size_t)(r0 + r)) * (size_t)N
                + (size_t)(n0 + col);
            *reinterpret_cast<float4*>(dst) = u;
        }
    }
}

// =================================================================================================
// Wide Prefill & One-Pass 64-Row Verify+Redraft (`rows > 32`):
// 4 warps x 64x128 output tile (`M_TILE = 64`, `N_TILE = 128`, 4 M16 tiles x 2 N16 tiles/warp),
// 4-stage single-barrier cooperative cp.async.cg pipeline, 4x weight & trellis-dequant reuse!
// `pipe` SMEM is `<= 8,192 + 8,192 = 16,384 B` (identical to `sh_out[32][128]`), flushed in two
// 32-row halves so SMEM stays at 16 KiB (high sm_86 occupancy).
// Launch: grid(N / 128, (rows + 63) / 64, sk), block(128, 1, 1)
// =================================================================================================
template <int K2, int CB>
__device__ __forceinline__ void dense_pf64_impl(
    const half* __restrict__ x_hat,       // [rows, K] fp16 (contiguous stride K)
    const uint32_t* __restrict__ trellis, // [K/16, N/16, 4*K2] u32
    const half* __restrict__ svh,         // [N] fp16
    float* __restrict__ z_part,           // [sk, rows, N] fp32 (only used when sk > 1)
    void* __restrict__ out,               // [rows, out_stride] bf16 or f32 (only used when sk == 1)
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t K,
    int32_t sk,
    int32_t split,
    int32_t out_dtype
) {
    constexpr int NT_CTA = 8;
    constexpr int TW = tile_words<K2>();
    constexpr int VEC16_CTA = 2 * TW; // (8 * TW * 4B) / 16B

    const int nblock = blockIdx.x;
    const int r0 = blockIdx.y * 64;
    if (r0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int t = lane & 3;    // 0..3

    const int ntiles = N >> 4;
    const int nt0 = nblock * NT_CTA;
    const int n0 = nblock * 128;
    const int n_kt = K >> 4;
    const int kt_count = n_kt / sk;
    const int kt_start = split * kt_count;
    const size_t kstride_u32 = (size_t)ntiles * (size_t)TW;

    // 4 stages: sh_t <= 8,192 B (at K2=16) + sh_x = 8,192 B = 16,384 B == sh_out[32][128].
    union Smem {
        struct {
            uint32_t sh_t[4][NT_CTA * TW];
            half sh_x[4][64][16];
        } pipe;
        float sh_out[32][128];
    };
    __shared__ __align__(16) Smem smem;

    auto issue_stage = [&](int stage, int kt) {
        const uint32_t* src_t = trellis + (size_t)kt * kstride_u32 + (size_t)nt0 * (size_t)TW;
        uint32_t* dst_t = smem.pipe.sh_t[stage];
#pragma unroll
        for (int idx = tid; idx < VEC16_CTA; idx += 128) {
            cp_async_cg_16(dst_t + idx * 4, src_t + idx * 4);
        }
        const int xr = tid >> 1;       // 0..63
        const int xc = (tid & 1) << 3; // 0 or 8
        if (r0 + xr < rows) {
            cp_async_ca_16(
                &smem.pipe.sh_x[stage][xr][xc],
                x_hat + (size_t)(r0 + xr) * (size_t)K + (size_t)kt * 16 + xc
            );
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.sh_x[stage][xr][xc]) =
                make_uint4(0u, 0u, 0u, 0u);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[4][2][2][4]; // [m_tile 0..3][n_local 0..1][n_half 0..1][4]
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][j][h][c] = 0.0f;

    if (kt_count > 0) issue_stage(0, kt_start);
    if (kt_count > 1) issue_stage(1, kt_start + 1);
    if (kt_count > 2) issue_stage(2, kt_start + 2);

    for (int idx = 0; idx < kt_count; ++idx) {
        const int cur = idx & 3;
        if (idx + 2 < kt_count) {
            asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        } else if (idx + 1 < kt_count) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        if (idx + 3 < kt_count) {
            issue_stage((idx + 3) & 3, kt_start + idx + 3);
        }

        const uint32_t* base_t = smem.pipe.sh_t[cur] + (warp * 2) * TW;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t b0[2], b1[2];
            decode_tile_smem<K2, CB>(base_t + j * TW, lane, b0, b1);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int rb = m * 16 + g;
                const uint32_t am[4] = {
                    *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][rb][2 * t]),
                    *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][rb + 8][2 * t]),
                    *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][rb][2 * t + 8]),
                    *reinterpret_cast<const uint32_t*>(&smem.pipe.sh_x[cur][rb + 8][2 * t + 8]),
                };
                mma_m16n8k16_f16(acc[m][j][0], am, b0);
                mma_m16n8k16_f16(acc[m][j][1], am, b1);
            }
        }
    }

    const int col = 4 * lane;
    float sv_f[4];
    if (sk == 1) {
        const half* sv = svh + n0 + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) sv_f[j] = HAD_SCALE * __half2float(sv[j]);
    }

#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
        const int r_half = r0 + half_m * 32;
        if (r_half >= rows) break;
        // Wait for K-loop readers of `smem.pipe` (half 0) or prior epilogue readers of `smem.sh_out` (half 1).
        __syncthreads();
#pragma unroll
        for (int lm = 0; lm < 2; ++lm) {
            const int m = half_m * 2 + lm;
            const int rm0 = lm * 16 + g;
            const int rm1 = rm0 + 8;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int c = (warp * 2 + j) * 16 + h * 8 + 2 * t;
                    smem.sh_out[rm0][c]     = acc[m][j][h][0];
                    smem.sh_out[rm0][c + 1] = acc[m][j][h][1];
                    smem.sh_out[rm1][c]     = acc[m][j][h][2];
                    smem.sh_out[rm1][c + 1] = acc[m][j][h][3];
                }
            }
        }
        __syncthreads();

        if (sk == 1) {
            for (int r = warp; r < 32; r += 4) {
                if (r_half + r >= rows) break;
                const float4 u = *reinterpret_cast<const float4*>(&smem.sh_out[r][col]);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
                const size_t base_idx = (size_t)(r_half + r) * (size_t)out_stride + (size_t)(n0 + col);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    m3tis_exl3_dense::store_dense(out, base_idx + j, v[j] * sv_f[j], out_dtype);
            }
        } else {
            for (int r = warp; r < 32; r += 4) {
                if (r_half + r >= rows) break;
                const float4 u = *reinterpret_cast<const float4*>(&smem.sh_out[r][col]);
                float* dst = z_part
                    + ((size_t)split * (size_t)rows + (size_t)(r_half + r)) * (size_t)N
                    + (size_t)(n0 + col);
                *reinterpret_cast<float4*>(dst) = u;
            }
        }
    }
}

} // namespace m3tis_exl3_dense

extern "C" {

__global__ void __launch_bounds__(128) m3tis_exl3_dense_m1_k12_cb2(
    const half* x, const uint32_t* trellis, const half* svh, float* partial, void* out,
    int out_stride, int rows, int n, int k, int sk, int dtype) {
    m3tis_exl3_dense::dense_m8_impl<12, 2, true>(
        x, trellis, svh, partial, out, out_stride, rows, n, k, sk, dtype);
}

__global__ void __launch_bounds__(128) m3tis_exl3_dense_m1_k14_cb2(
    const half* x, const uint32_t* trellis, const half* svh, float* partial, void* out,
    int out_stride, int rows, int n, int k, int sk, int dtype) {
    m3tis_exl3_dense::dense_m8_impl<14, 2, true>(
        x, trellis, svh, partial, out, out_stride, rows, n, k, sk, dtype);
}

// One-launch singleton projection: rotation, split-K product and reduction (see dense_m1f_impl).
// Launch: grid(N / 32, sk, 1), block(128, 1, 1); `counters` holds N / 128 zeros.
__global__ void __launch_bounds__(128) m3tis_exl3_dense_m1f_k12_cb2(
    const void* x, int x_dtype, const half* suh, const uint32_t* trellis, const half* svh,
    float* partial, void* out, unsigned* counters, int n, int k, int sk, int dtype) {
    m3tis_exl3_dense::dense_m1f_impl<12, 2, 3>(
        trellis, svh, partial, out, n, k, sk, dtype,
        m3tis_exl3_dense::FusedIo{x, x_dtype, suh, counters}, blockIdx.x, blockIdx.y);
}

__global__ void __launch_bounds__(128) m3tis_exl3_dense_m1f_k14_cb2(
    const void* x, int x_dtype, const half* suh, const uint32_t* trellis, const half* svh,
    float* partial, void* out, unsigned* counters, int n, int k, int sk, int dtype) {
    m3tis_exl3_dense::dense_m1f_impl<14, 2, 3>(
        trellis, svh, partial, out, n, k, sk, dtype,
        m3tis_exl3_dense::FusedIo{x, x_dtype, suh, counters}, blockIdx.x, blockIdx.y);
}

// Several singleton projections of one input (see M1fMulti).
// Launch: grid(sum of blocks, 1, 1), block(128, 1, 1).
__global__ void __launch_bounds__(128) m3tis_exl3_multi_m1f(
    const void* x, int x_dtype, int k, m3tis_exl3_dense::M1fMulti m) {
    int b = blockIdx.x, i = 0;
    if (b < m.small.blocks) {
        m3tis_exl3_dense::m1f_small(static_cast<const float*>(x), m.small, b, k);
        return;
    }
    b -= m.small.blocks;
    while (i + 1 < m.count && b >= m.p[i].blocks) {
        b -= m.p[i].blocks;
        ++i;
    }
    const m3tis_exl3_dense::M1fProj& p = m.p[i];
    const int nb = p.n / 32;
    m3tis_exl3_dense::dense_m1f_impl<12, 2, 3>(
        p.trellis, p.svh, p.partial, p.out, p.n, k, p.sk, p.out_dtype,
        m3tis_exl3_dense::FusedIo{x, x_dtype, p.suh, p.counters}, b % nb, b / nb);
}

__global__ void __launch_bounds__(128) m3tis_exl3_multi_m1f_k14(
    const void* x, int x_dtype, int k, m3tis_exl3_dense::M1fMulti m) {
    int b = blockIdx.x, i = 0;
    if (b < m.small.blocks) {
        m3tis_exl3_dense::m1f_small(static_cast<const float*>(x), m.small, b, k);
        return;
    }
    b -= m.small.blocks;
    while (i + 1 < m.count && b >= m.p[i].blocks) {
        b -= m.p[i].blocks;
        ++i;
    }
    const m3tis_exl3_dense::M1fProj& p = m.p[i];
    const int nb = p.n / 32;
    m3tis_exl3_dense::dense_m1f_impl<14, 2, 3>(
        p.trellis, p.svh, p.partial, p.out, p.n, k, p.sk, p.out_dtype,
        m3tis_exl3_dense::FusedIo{x, x_dtype, p.suh, p.counters}, b % nb, b / nb);
}


// Input Hadamard rotation: `x_hat[r, k] = FWHT128(x[r, blk] * suh[blk]) * HAD_SCALE` (fp16).
// Launch: grid(K / 128, rows, 1), block(32, 1, 1)
__device__ __forceinline__ void rotate_input(
    const void* __restrict__ x,
    int32_t x_stride,
    const half* __restrict__ suh,
    half* __restrict__ x_hat,
    int32_t rows,
    int32_t K,
    int32_t input_dtype
) {
    const int blk = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const int col = blk * 128 + 4 * lane;

    const size_t base = (size_t)r * x_stride + col;
    const half* su = suh + col;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float value;
        if (input_dtype == 2) value = static_cast<const float*>(x)[base + j];
        else if (input_dtype == 1) value = __bfloat162float(static_cast<const __nv_bfloat16*>(x)[base + j]);
        else value = __half2float(static_cast<const half*>(x)[base + j]);
        v[j] = value * __half2float(su[j]);
    }
    m3tis_exl3_dense::fwht128(v, lane);
    half* dst = x_hat + (size_t)r * (size_t)K + col;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[j] = __float2half_rn(v[j] * m3tis_exl3_dense::HAD_SCALE);
    }
}

__global__ void m3tis_exl3_dense_rot_in(
    const void* __restrict__ x,
    int32_t x_stride,
    const half* __restrict__ suh,
    half* __restrict__ x_hat,
    int32_t rows,
    int32_t K,
    int32_t input_dtype
) {
    rotate_input(x, x_stride, suh, x_hat, rows, K, input_dtype);
}

// Deterministic split-K reduction + FWHT128 * HAD_SCALE * svh -> BF16 or FP32 output.
// Launch: grid(N / 128, rows, 1), block(32, 1, 1)
__device__ __forceinline__ void reduce_output(
    const float* __restrict__ z_part, // [sk, rows, N] fp32
    const half* __restrict__ svh,     // [N] fp16
    void* __restrict__ out,           // [rows, out_stride] bf16 or f32
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t sk,
    int32_t out_dtype
) {
    const int blk = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const int col = blk * 128 + 4 * lane;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t split_stride = (size_t)rows * (size_t)N;
    const size_t row_off = (size_t)r * (size_t)N + (size_t)col;
    for (int s = 0; s < sk; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(z_part + (size_t)s * split_stride + row_off);
        v[0] += p.x;
        v[1] += p.y;
        v[2] += p.z;
        v[3] += p.w;
    }
    m3tis_exl3_dense::fwht128(v, lane);
    const half* sv = svh + col;
    const size_t base_idx = (size_t)r * (size_t)out_stride + (size_t)col;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        m3tis_exl3_dense::store_dense(out, base_idx + j, v[j] * m3tis_exl3_dense::HAD_SCALE * __half2float(sv[j]), out_dtype);
}

__global__ void m3tis_exl3_dense_reduce_svh(
    const float* __restrict__ z_part, // [sk, rows, N] fp32
    const half* __restrict__ svh,     // [N] fp16
    void* __restrict__ out,           // [rows, out_stride] bf16 or f32
    int32_t out_stride,
    int32_t rows,
    int32_t N,
    int32_t sk,
    int32_t out_dtype
) {
    reduce_output(z_part, svh, out, out_stride, rows, N, sk, out_dtype);
}

// Independent projections share the input and the launch. The two Z planes
// have disjoint rotated inputs, partials and outputs even when their scales differ.
__global__ void m3tis_exl3_pair_rotate(
    const void* input, const half* su_a, const half* su_b, half* rotated,
    int rows, int k, int input_dtype) {
    const int plane = blockIdx.z;
    rotate_input(input, k, plane ? su_b : su_a, rotated + plane * rows * k,
                 rows, k, input_dtype);
}

__global__ __launch_bounds__(128) void m3tis_exl3_pair_mul1(
    const half* rotated, const uint32_t* tr_a, const uint32_t* tr_b,
    const half* sv_a, const half* sv_b, float* partial, void* out_a, void* out_b,
    int rows, int n, int k, int splits, int out_dtype) {
    const int plane = blockIdx.z;
    const half* x = rotated + plane * rows * k;
    const uint32_t* tr = plane ? tr_b : tr_a;
    const half* sv = plane ? sv_b : sv_a;
    void* out = plane ? out_b : out_a;
    if (rows > 8) {
        m3tis_exl3_dense::dense_pf_impl<12, 2>(x, tr, sv, nullptr, out, n, rows, n, k, 1, 0, out_dtype);
    } else {
        float* z = partial + plane * rows * n * splits;
        if (rows == 1) {
            m3tis_exl3_dense::dense_m8_impl<12, 2, true>(x, tr, sv, z, out, n, rows, n, k, splits, out_dtype);
        } else {
            m3tis_exl3_dense::dense_m8_impl<12, 2>(x, tr, sv, z, out, n, rows, n, k, splits, out_dtype);
        }
    }
}

__global__ __launch_bounds__(128) void m3tis_exl3_pair_mul1_k14(
    const half* rotated, const uint32_t* tr_a, const uint32_t* tr_b,
    const half* sv_a, const half* sv_b, float* partial, void* out_a, void* out_b,
    int rows, int n, int k, int splits, int out_dtype) {
    const int plane = blockIdx.z;
    const half* x = rotated + plane * rows * k;
    const uint32_t* tr = plane ? tr_b : tr_a;
    const half* sv = plane ? sv_b : sv_a;
    void* out = plane ? out_b : out_a;
    if (rows > 8) {
        m3tis_exl3_dense::dense_pf_impl<14, 2>(x, tr, sv, nullptr, out, n, rows, n, k, 1, 0, out_dtype);
    } else {
        float* z = partial + plane * rows * n * splits;
        if (rows == 1) {
            m3tis_exl3_dense::dense_m8_impl<14, 2, true>(x, tr, sv, z, out, n, rows, n, k, splits, out_dtype);
        } else {
            m3tis_exl3_dense::dense_m8_impl<14, 2>(x, tr, sv, z, out, n, rows, n, k, splits, out_dtype);
        }
    }
}

// Fused singleton pair: plane z rotates the shared input with its own suh and reduces
// into its own output. `counters` holds 2 * N / 128 zeros.
__global__ __launch_bounds__(128) void m3tis_exl3_pair_m1f(
    const void* input, int x_dtype, const half* su_a, const half* su_b, const uint32_t* tr_a,
    const uint32_t* tr_b, const half* sv_a, const half* sv_b, float* partial, void* out_a,
    void* out_b, unsigned* counters, int n, int k, int splits, int out_dtype) {
    const int plane = blockIdx.z;
    m3tis_exl3_dense::dense_m1f_impl<12, 2, 3>(
        plane ? tr_b : tr_a, plane ? sv_b : sv_a, partial + plane * n * splits,
        plane ? out_b : out_a, n, k, splits, out_dtype,
        m3tis_exl3_dense::FusedIo{input, x_dtype, plane ? su_b : su_a, counters + plane * (n / 128)},
        blockIdx.x, blockIdx.y);
}

__global__ __launch_bounds__(128) void m3tis_exl3_pair_m1f_k14(
    const void* input, int x_dtype, const half* su_a, const half* su_b, const uint32_t* tr_a,
    const uint32_t* tr_b, const half* sv_a, const half* sv_b, float* partial, void* out_a,
    void* out_b, unsigned* counters, int n, int k, int splits, int out_dtype) {
    const int plane = blockIdx.z;
    m3tis_exl3_dense::dense_m1f_impl<14, 2, 3>(
        plane ? tr_b : tr_a, plane ? sv_b : sv_a, partial + plane * n * splits,
        plane ? out_b : out_a, n, k, splits, out_dtype,
        m3tis_exl3_dense::FusedIo{input, x_dtype, plane ? su_b : su_a, counters + plane * (n / 128)},
        blockIdx.x, blockIdx.y);
}

__global__ void m3tis_exl3_pair_reduce(
    const float* partial, const half* sv_a, const half* sv_b, void* out_a,
    void* out_b, int rows, int n, int splits, int out_dtype) {
    const int plane = blockIdx.z;
    reduce_output(partial + plane * rows * n * splits, plane ? sv_b : sv_a,
                  plane ? out_b : out_a, n, rows, n, splits, out_dtype);
}

#define M3TIS_EXL3_DENSE_INST(K2_, CB_) \
__global__ void __launch_bounds__(128) m3tis_exl3_dense_m8_k##K2_##_cb##CB_( \
    const half* __restrict__ x_hat, \
    const uint32_t* __restrict__ trellis, \
    const half* __restrict__ svh, \
    float* __restrict__ z_part, \
    void* __restrict__ out, \
    int32_t out_stride, \
    int32_t rows, \
    int32_t N, \
    int32_t K, \
    int32_t sk, \
    int32_t out_dtype \
) { \
    m3tis_exl3_dense::dense_m8_impl<K2_, CB_>( \
        x_hat, trellis, svh, z_part, out, out_stride, rows, N, K, sk, out_dtype \
    ); \
} \
__global__ void __launch_bounds__(128) m3tis_exl3_dense_pf_k##K2_##_cb##CB_( \
    const half* __restrict__ x_hat, \
    const uint32_t* __restrict__ trellis, \
    const half* __restrict__ svh, \
    float* __restrict__ z_part, \
    void* __restrict__ out, \
    int32_t out_stride, \
    int32_t rows, \
    int32_t N, \
    int32_t K, \
    int32_t sk, \
    int32_t out_dtype \
) { \
    m3tis_exl3_dense::dense_pf_impl<K2_, CB_>( \
        x_hat, trellis, svh, z_part, out, out_stride, rows, N, K, sk, \
        sk > 1 ? static_cast<int32_t>(blockIdx.z) : 0, out_dtype \
    ); \
} \
__global__ void __launch_bounds__(128) m3tis_exl3_dense_pf64_k##K2_##_cb##CB_( \
    const half* __restrict__ x_hat, \
    const uint32_t* __restrict__ trellis, \
    const half* __restrict__ svh, \
    float* __restrict__ z_part, \
    void* __restrict__ out, \
    int32_t out_stride, \
    int32_t rows, \
    int32_t N, \
    int32_t K, \
    int32_t sk, \
    int32_t out_dtype \
) { \
    m3tis_exl3_dense::dense_pf64_impl<K2_, CB_>( \
        x_hat, trellis, svh, z_part, out, out_stride, rows, N, K, sk, \
        sk > 1 ? static_cast<int32_t>(blockIdx.z) : 0, out_dtype \
    ); \
}

#define M3TIS_DENSE_CODEBOOKS(K2_) M3TIS_EXL3_DENSE_INST(K2_, 1) M3TIS_EXL3_DENSE_INST(K2_, 2)
M3TIS_DENSE_CODEBOOKS(2)
M3TIS_DENSE_CODEBOOKS(3)
M3TIS_DENSE_CODEBOOKS(4)
M3TIS_DENSE_CODEBOOKS(5)
M3TIS_DENSE_CODEBOOKS(6)
M3TIS_DENSE_CODEBOOKS(7)
M3TIS_DENSE_CODEBOOKS(8)
M3TIS_DENSE_CODEBOOKS(9)
M3TIS_DENSE_CODEBOOKS(10)
M3TIS_DENSE_CODEBOOKS(11)
M3TIS_DENSE_CODEBOOKS(12)
M3TIS_DENSE_CODEBOOKS(13)
M3TIS_DENSE_CODEBOOKS(14)
M3TIS_DENSE_CODEBOOKS(15)
M3TIS_DENSE_CODEBOOKS(16)

#undef M3TIS_DENSE_CODEBOOKS
#undef M3TIS_EXL3_DENSE_INST

} // extern "C"
