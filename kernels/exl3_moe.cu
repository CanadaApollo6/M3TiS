// Clean-room M3TiS sm_86 EXL3 (MCG + MUL1 codebooks) Grouped MoE & Dequant Kernels.
// EXL3 trellis bit-packing & MCG/MUL1 codebook math follows ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp).
// Native Ampere sm_86 Tensor Core (mma.sync.aligned.m16n8k16 f16->f32) with per-expert mixed bitwidth
// (1b..8b in a single launch), register-pipelined tile-ahead streaming loads, fused FWHT128, and
// chunked GPU EXL3->BF16 weight reconstruction for dense/attention/lm_head projections.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace m3tis_exl3 {

constexpr float HAD_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

__device__ __forceinline__ uint32_t ld_nc32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_nc32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

#if __CUDA_ARCH__ == 860
constexpr bool SM86 = true;
#else
constexpr bool SM86 = false;
#endif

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

__device__ __forceinline__ float bf16r(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float situ_act(float g, float u, float gate_limit, float up_limit) {
    const float sig = 1.0f / (1.0f + expf(-g));
    const float gc = gate_limit > 0.0f ? gate_limit * tanhf(g / gate_limit) : g;
    const float uc = up_limit > 0.0f ? up_limit * tanhf(u / up_limit) : u;
    return (gc * sig) * uc;
}

__device__ __forceinline__ float clamp_upper(float x, float lim) {
    return x > lim ? lim : x;
}

__device__ __forceinline__ float clamp_sym(float x, float lim) {
    return x > lim ? lim : (x < -lim ? -lim : x);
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

#define M3TIS_EACH_K2(F) \
    F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15) F(16)

// Widths the grouped expert kernels compile: every whole-bit width plus 2.5 bpw (k2 = 5, Qwen3.8-Flash-Next)
// and 3.5 bpw (k2 = 7, Qwen4-35B-A3B). Each extra odd width can affect decode registers; re-check
// `cuobjdump --dump-resource-usage` whenever adding one. Other widths trap.
#define M3TIS_EACH_GROUPED_K2(F) \
    F(2) F(4) F(5) F(6) F(7) F(8) F(10) F(12) F(14) F(16)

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

template <int K2, bool CS = false>
__device__ __forceinline__ void ldg_lane_words(
    const uint32_t* tile,
    int lane,
    uint32_t (&w)[lane_words<K2>()]
) {
    int word, offset;
    lane_start<K2>(lane, word, offset);
#pragma unroll
    for (int i = 0; i < lane_words<K2>(); ++i) {
        const uint32_t* p = tile + (word + i) % tile_words<K2>();
        w[i] = CS ? ld_cs_nc32(p) : ld_nc32(p);
    }
}

__device__ __forceinline__ uint32_t window16(uint32_t hi, uint32_t mid, uint32_t lo, int d) {
    if (d <= 16) return (hi >> (16 - d)) & 0xffffu;
    if (d < 32) return __funnelshift_l(mid, hi, d) >> 16;
    if (d <= 48) return (mid >> (48 - d)) & 0xffffu;
    return __funnelshift_l(lo, mid, d - 32) >> 16;
}

// MCG codebook (CB = 1): 2 16-bit states -> packed half2 in 4 integer/fp16 instructions.
__device__ __forceinline__ uint32_t decode2_mcg(uint32_t s0, uint32_t s1) {
    uint32_t x0 = (s0 * 0xCBAC1FEDu & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint32_t x1 = (s1 * 0xCBAC1FEDu & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint32_t lo = __byte_perm(x0, x1, 0x5410);
    const uint32_t hi = __byte_perm(x0, x1, 0x7632);
    const half2 r = __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// MUL1 codebook (CB = 2): 2 16-bit states -> packed half2 via dp4a byte-sum + fp16 FMA.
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
__device__ __forceinline__ void decode_lane(
    const uint32_t (&w)[lane_words<K2>()],
    int lane,
    uint32_t (&b0)[2],
    uint32_t (&b1)[2]
) {
    int word, offset;
    lane_start<K2>(lane, word, offset);
    constexpr int LW = lane_words<K2>();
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

template <int K2, int NT, bool AHEAD, int CB>
__device__ __forceinline__ void warp_tiles(
    const uint32_t* __restrict__ T,
    int ntiles,
    int kt0,
    int nkt,
    int nt0,
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    bool ok0,
    bool ok1,
    int lane,
    float (&acc)[NT][2][4]
) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const size_t kstride = (size_t)ntiles * (size_t)TW;
    const uint32_t* tb = T + (size_t)kt0 * kstride + (size_t)nt0 * TW;

    uint32_t nx[NT][LW];
    if constexpr (AHEAD) {
        if (nkt > 0) {
#pragma unroll
            for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(tb + j * TW, lane, nx[j]);
        }
    }

    for (int i = 0; i < nkt; ++i) {
        uint32_t w[NT][LW];
        if constexpr (AHEAD) {
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int l = 0; l < LW; ++l) w[j][l] = nx[j][l];
            if (i + 1 < nkt) {
                const uint32_t* tn = tb + (size_t)(i + 1) * kstride;
#pragma unroll
                for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(tn + j * TW, lane, nx[j]);
            }
        } else {
            const uint32_t* tc = tb + (size_t)i * kstride;
#pragma unroll
            for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(tc + j * TW, lane, w[j]);
        }

        const int k = (kt0 + i) * 16;
        const uint32_t a[4] = {
            ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u,
            ok1 ? *reinterpret_cast<const uint32_t*>(x1 + k) : 0u,
            ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u,
            ok1 ? *reinterpret_cast<const uint32_t*>(x1 + k + 8) : 0u,
        };
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w[j], lane, b0, b1);
            mma_m16n8k16_f16(acc[j][0], a, b0);
            mma_m16n8k16_f16(acc[j][1], a, b1);
        }
    }
}

// Swapped-operand Ampere sm_86 Tensor Core EXL3 tile loop for `MAX_M <= 8` (`m1` & `m8` decode/verify):
// Places decoded `W^T[16, 16]` directly on MMA operand A (`{b0[0], b1[0], b0[1], b1[1]}`) with ZERO shuffles
// and `X[<=8, 16]` on operand B (`{x0_lo, x0_hi}`) -> 1 MMA per 16-col tile (2x fewer MMAs, half accum regs!).
template <int K2, int NT, bool AHEAD, int CB>
__device__ __forceinline__ void warp_tiles_swapped(
    const uint32_t* __restrict__ T,
    int ntiles,
    int kt0,
    int nkt,
    int nt0,
    const half* __restrict__ x0,
    bool ok0,
    int lane,
    float (&acc)[NT][4]
) {
    // Evict-first streaming loads win consistently on sm_86 MUL1 m1/m8 decode/verify (64/65 m1, 65/65 m8).
    constexpr bool STREAM = SM86 && CB == 2;
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const size_t kstride = (size_t)ntiles * (size_t)TW;
    const uint32_t* tb = T + (size_t)kt0 * kstride + (size_t)nt0 * TW;

    uint32_t nx[NT][LW];
    if constexpr (AHEAD) {
        if (nkt > 0) {
#pragma unroll
            for (int j = 0; j < NT; ++j) ldg_lane_words<K2, STREAM>(tb + j * TW, lane, nx[j]);
        }
    }

    for (int i = 0; i < nkt; ++i) {
        uint32_t w[NT][LW];
        if constexpr (AHEAD) {
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int l = 0; l < LW; ++l) w[j][l] = nx[j][l];
            if (i + 1 < nkt) {
                const uint32_t* tn = tb + (size_t)(i + 1) * kstride;
#pragma unroll
                for (int j = 0; j < NT; ++j) ldg_lane_words<K2, STREAM>(tn + j * TW, lane, nx[j]);
            }
        } else {
            const uint32_t* tc = tb + (size_t)i * kstride;
#pragma unroll
            for (int j = 0; j < NT; ++j) ldg_lane_words<K2, STREAM>(tc + j * TW, lane, w[j]);
        }

        const int k = (kt0 + i) * 16;
        const uint32_t bx[2] = {
            ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u,
            ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u,
        };
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w[j], lane, b0, b1);
            const uint32_t aw[4] = {b0[0], b1[0], b0[1], b1[1]};
            mma_m16n8k16_f16(acc[j], aw, bx);
        }
    }
}

// Ragged experts (`n_of` / `k_of`): an expert slot may keep only the first `n_of[slot]` output columns
// of gate and up, and so only the first `k_of[slot]` input columns of down. Widths are multiples of
// 256, up to the nominal `N` / `K`. The packed weights have no padding, so the stride between weight
// rows and the K loop follow the slot's width; X and z rows keep their nominal strides. Null means
// that every slot is nominal. Blocks past the last column return whole, before any barrier: the
// epilogue skips the same columns of z, and the down GEMM never reads their X.
__device__ __forceinline__ int slot_width(const int32_t* __restrict__ widths, int slot, int nominal) {
    return widths ? widths[slot] : nominal;
}

template <int NT, int W, bool AHEAD, int MAX_M, int CB, bool COLUMN_FIRST = false>
__device__ __forceinline__ void grouped_impl(
    const half* __restrict__ x0_all,
    const half* __restrict__ x1_all,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t sk,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    // Consecutive compact prefill blocks reuse the same expert's weights and inputs.
    const int u = COLUMN_FIRST ? blockIdx.y : blockIdx.x;
    if (u >= ucount[0]) return;
    const int nblock = COLUMN_FIRST ? blockIdx.x : blockIdx.y;
    const int zz = blockIdx.z;

    const int MT = (maxm + 15) / 16;
    const int mtile = zz % MT;
    const int split = (zz / MT) % sk;
    const int mat = zz / MT / sk;

    const half* X = mat ? x1_all : x0_all;
    const int e = uids[u];
    const int nt0 = nblock * NT;
    int ntiles = N >> 4;
    if (n_of) { // `slot_width` spelled out: this form keeps the one-row MUL1 kernel at 72 registers, not 80
        ntiles = n_of[e] >> 4;
        if (nt0 >= ntiles) return;
    }
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? tp1[e] : tp0[e]);
    const int k2 = mat ? k2_1[e] : k2_0[e];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ int rows_sh[16];
    if (threadIdx.x < 16) {
        const int m = mtile * 16 + threadIdx.x;
        const int code = (m < maxm) ? members[u * maxm + m] : -1;
        rows_sh[threadIdx.x] = (code >= 0) ? ((code >> 5) * slots + (code & 31)) : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;

    const int r0 = (g < MAX_M) ? rows_sh[g] : -1;
    const int r1 = (MAX_M > 8) ? rows_sh[g + 8] : -1;
    const half* x0 = X + (size_t)(r0 < 0 ? 0 : r0) * (size_t)K + 2 * t;
    const half* x1 = X + (size_t)(r1 < 0 ? 0 : r1) * (size_t)K + 2 * t;

    const int per_warp = (slot_width(k_of, e, K) >> 4) / sk / W;
    const int kt0 = split * (per_warp * W) + warp * per_warp;

    __shared__ __align__(16) float red[W][MAX_M][NT * 16];
    if constexpr (MAX_M <= 8) {
        float acc[NT][4];
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][c] = 0.0f;

        switch (k2) {
#define M3TIS_EXL3_K2_SW_CASE(K2_) \
        case K2_: warp_tiles_swapped<K2_, NT, AHEAD, CB>(T, ntiles, kt0, per_warp, nt0, x0, r0 >= 0, lane, acc); break;
            M3TIS_EACH_GROUPED_K2(M3TIS_EXL3_K2_SW_CASE)
#undef M3TIS_EXL3_K2_SW_CASE
            default:
                __trap();
        }

        if (2 * t < MAX_M) {
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                red[warp][2 * t][i * 16 + g]     = acc[i][0];
                red[warp][2 * t][i * 16 + g + 8] = acc[i][2];
            }
        }
        if (2 * t + 1 < MAX_M) {
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                red[warp][2 * t + 1][i * 16 + g]     = acc[i][1];
                red[warp][2 * t + 1][i * 16 + g + 8] = acc[i][3];
            }
        }
    } else {
        float acc[NT][2][4];
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

        switch (k2) {
#define M3TIS_EXL3_K2_CASE(K2_) \
        case K2_: warp_tiles<K2_, NT, AHEAD, CB>(T, ntiles, kt0, per_warp, nt0, x0, x1, r0 >= 0, r1 >= 0, lane, acc); break;
            M3TIS_EACH_GROUPED_K2(M3TIS_EXL3_K2_CASE)
#undef M3TIS_EXL3_K2_CASE
            default:
                __trap();
        }

        if (g < MAX_M) {
#pragma unroll
            for (int i = 0; i < NT; ++i) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    red[warp][g][col]         = acc[i][h][0];
                    red[warp][g][col + 1]     = acc[i][h][1];
                    red[warp][g + 8][col]     = acc[i][h][2];
                    red[warp][g + 8][col + 1] = acc[i][h][3];
                }
            }
        }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < MAX_M * NT * 16; idx += W * 32) {
        const int row = idx / (NT * 16);
        const int col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        z[(((size_t)mat * (size_t)sk + (size_t)split) * (size_t)P + (size_t)r) * (size_t)N + (size_t)nt0 * 16 + col] = s;
    }
}

// Tile loop of one K-split of the folded `down` GEMM: the four `per`-tile partials that four warps
// of `grouped_impl` compute with `warp_tiles_swapped`, one after the other, added up in the same order.
template <int K2, int NT>
__device__ __forceinline__ void warp_split_tiles(
    const uint32_t* __restrict__ T,
    int ntiles,
    int kt0,
    int per,
    int nt0,
    const half* __restrict__ x0,
    bool ok0,
    int lane,
    float (&sum)[NT][4]
) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const size_t kstride = (size_t)ntiles * (size_t)TW;
    const uint32_t* tb = T + (size_t)kt0 * kstride + (size_t)nt0 * TW;
    const int nkt = 4 * per;

    uint32_t nx[NT][LW];
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (nkt > 0) ldg_lane_words<K2, SM86>(tb + j * TW, lane, nx[j]);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[j][c] = 0.0f;
            sum[j][c] = 0.0f;
        }
    }

    int left = per;
    for (int i = 0; i < nkt; ++i) {
        uint32_t w[NT][LW];
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int l = 0; l < LW; ++l) w[j][l] = nx[j][l];
        if (i + 1 < nkt) {
            const uint32_t* tn = tb + (size_t)(i + 1) * kstride;
#pragma unroll
            for (int j = 0; j < NT; ++j) ldg_lane_words<K2, SM86>(tn + j * TW, lane, nx[j]);
        }

        const int k = (kt0 + i) * 16;
        const uint32_t bx[2] = {
            ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u,
            ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u,
        };
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t b0[2], b1[2];
            decode_lane<K2, 2>(w[j], lane, b0, b1);
            const uint32_t aw[4] = {b0[0], b1[0], b0[1], b1[1]};
            mma_m16n8k16_f16(acc[j], aw, bx);
        }

        if (--left == 0) {
            left = per;
            const bool first = i < per;
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sum[j][c] = first ? acc[j][c] : sum[j][c] + acc[j][c];
                    acc[j][c] = 0.0f;
                }
        }
    }
}

template <int CB>
__device__ __forceinline__ void pf_gemm_impl(
    const half* __restrict__ x0_all,
    const half* __restrict__ x1_all,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ tile_slot,
    const int32_t* __restrict__ tile_off,
    const int32_t* __restrict__ tile_cnt,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    constexpr int NT = 8;
    constexpr int W = 4;
    constexpr int MAX_M = 16;

    const int ti = blockIdx.x;
    const int nblock = blockIdx.y;
    const int mat = blockIdx.z;

    const int e = tile_slot[ti];
    const int base_p = tile_off[ti];
    const int cnt = tile_cnt[ti];
    if (cnt <= 0) return;
    const int width = slot_width(n_of, e, N);
    const int nt0 = nblock * NT;
    if (nt0 * 16 >= width) return;

    const half* X = mat ? x1_all : x0_all;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? tp1[e] : tp0[e]);
    const int k2 = mat ? k2_1[e] : k2_0[e];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ntiles = width >> 4;

    const bool ok0 = g < cnt;
    const bool ok1 = (g + 8) < cnt;
    const half* x0 = X + (size_t)(ok0 ? (base_p + g) : 0) * (size_t)K + 2 * t;
    const half* x1 = X + (size_t)(ok1 ? (base_p + g + 8) : 0) * (size_t)K + 2 * t;

    const int per_warp = (slot_width(k_of, e, K) >> 4) / W;
    const int kt0 = warp * per_warp;

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

    switch (k2) {
#define M3TIS_EXL3_PF_K2_CASE(K2_) \
    case K2_: warp_tiles<K2_, NT, true, CB>(T, ntiles, kt0, per_warp, nt0, x0, x1, ok0, ok1, lane, acc); break;
        M3TIS_EACH_GROUPED_K2(M3TIS_EXL3_PF_K2_CASE)
#undef M3TIS_EXL3_PF_K2_CASE
        default:
            __trap();
    }

    __shared__ __align__(16) float red[W][MAX_M][NT * 16];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col]         = acc[i][h][0];
            red[warp][g][col + 1]     = acc[i][h][1];
            red[warp][g + 8][col]     = acc[i][h][2];
            red[warp][g + 8][col + 1] = acc[i][h][3];
        }
    }
    __syncthreads();

    const int total_out = cnt * NT * 16;
    for (int idx = threadIdx.x; idx < total_out; idx += W * 32) {
        const int row = idx / (NT * 16);
        const int col = idx % (NT * 16);
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        z[((size_t)mat * (size_t)P + (size_t)(base_p + row)) * (size_t)N + (size_t)nt0 * 16 + col] = s;
    }
}

template <int K2, int CB>
__device__ __forceinline__ void dequant_tile_16x16(
    const uint32_t* __restrict__ tile,
    int lane,
    float* __restrict__ dst_row_major,
    int dst_stride
) {
    constexpr int LW = lane_words<K2>();
    uint32_t w[LW];
    ldg_lane_words<K2>(tile, lane, w);
    uint32_t b0[2], b1[2];
    decode_lane<K2, CB>(w, lane, b0, b1);

    const half2 h00 = *reinterpret_cast<const half2*>(&b0[0]);
    const half2 h01 = *reinterpret_cast<const half2*>(&b0[1]);
    const half2 h10 = *reinterpret_cast<const half2*>(&b1[0]);
    const half2 h11 = *reinterpret_cast<const half2*>(&b1[1]);

    const float2 f00 = __half22float2(h00);
    const float2 f01 = __half22float2(h01);
    const float2 f10 = __half22float2(h10);
    const float2 f11 = __half22float2(h11);

    const int r0 = 2 * (lane & 3);
    const int c0 = lane >> 2;
    dst_row_major[(size_t)(r0 + 0) * dst_stride + (c0 + 0)] = f00.x;
    dst_row_major[(size_t)(r0 + 1) * dst_stride + (c0 + 0)] = f00.y;
    dst_row_major[(size_t)(r0 + 8) * dst_stride + (c0 + 0)] = f01.x;
    dst_row_major[(size_t)(r0 + 9) * dst_stride + (c0 + 0)] = f01.y;
    dst_row_major[(size_t)(r0 + 0) * dst_stride + (c0 + 8)] = f10.x;
    dst_row_major[(size_t)(r0 + 1) * dst_stride + (c0 + 8)] = f10.y;
    dst_row_major[(size_t)(r0 + 8) * dst_stride + (c0 + 8)] = f11.x;
    dst_row_major[(size_t)(r0 + 9) * dst_stride + (c0 + 8)] = f11.y;
}

} // namespace m3tis_exl3

extern "C" {

// 1-block grouper supporting arbitrary VRAM slot counts (O(P) fast path when P <= blockDim.x,
// completely independent of `experts` = 10,240+ VRAM slots!).
__global__ void __launch_bounds__(1024) m3tis_exl3_group(
    const int32_t* __restrict__ pick,
    int32_t* __restrict__ uids,
    int32_t* __restrict__ ucount,
    int32_t* __restrict__ members,
    int32_t rows,
    int32_t slots,
    int32_t experts,
    int32_t maxm
) {
    extern __shared__ int32_t sh_pick[];
    __shared__ int32_t warp_tot[32];
    const int tid = threadIdx.x;
    const int n = rows * slots;
    for (int i = tid; i < n; i += blockDim.x) sh_pick[i] = pick[i];
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (n <= (int)blockDim.x) {
        const int nwarps = blockDim.x >> 5;
        const int32_t e = (tid < n) ? sh_pick[tid] : -1;
        int is_first = (tid < n && e >= 0 && e < experts) ? 1 : 0;
        if (is_first) {
            for (int j = 0; j < tid; ++j) {
                if (sh_pick[j] == e) {
                    is_first = 0;
                    break;
                }
            }
        }
        const unsigned mask = __ballot_sync(0xffffffffu, is_first);
        const int w_cnt = __popc(mask);
        const int l_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) warp_tot[warp] = w_cnt;
        __syncthreads();
        if (warp == 0) {
            const int v = (lane < nwarps) ? warp_tot[lane] : 0;
            int s = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int x = __shfl_up_sync(0xffffffffu, s, o);
                if (lane >= o) s += x;
            }
            if (lane < nwarps) warp_tot[lane] = s - v;
            if (lane == nwarps - 1) ucount[0] = s;
        }
        __syncthreads();
        if (is_first) {
            const int place = warp_tot[warp] + l_off;
            uids[place] = e;
            int cnt = 0;
            for (int j = tid; j < n && cnt < maxm; ++j) {
                if (sh_pick[j] == e) {
                    members[place * maxm + cnt++] = (j / slots) * 32 + (j % slots);
                }
            }
            for (; cnt < maxm; ++cnt) members[place * maxm + cnt] = -1;
        }
        return;
    }

    int used = 0;
    for (int e = tid; e < experts; e += blockDim.x) {
        for (int i = 0; i < n; ++i) {
            if (sh_pick[i] == e) {
                ++used;
                break;
            }
        }
    }
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int v = warp_tot[lane];
        int s = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v;
        if (lane == 31) ucount[0] = s;
    }
    __syncthreads();
    int place = warp_tot[warp] + inc - used;
    if (used > 0) {
        for (int e = tid; e < experts; e += blockDim.x) {
            int j = 0;
            for (int i = 0; i < n && j < maxm; ++i) {
                if (sh_pick[i] == e) members[place * maxm + j++] = (i / slots) * 32 + (i % slots);
            }
            if (j > 0) {
                uids[place] = e;
                for (; j < maxm; ++j) members[place * maxm + j] = -1;
                ++place;
            }
        }
    }
}

// `m3tis_exl3_group` for up to 256 picks and 32 slots, with the same `uids`, `ucount` and
// `members`: each thread compares its pick with all others once, four at a time, and reads
// both its rank and its member list from the 256-bit match mask.
__global__ void __launch_bounds__(256) m3tis_exl3_group_fast(
    const int32_t* __restrict__ pick,
    int32_t* __restrict__ uids,
    int32_t* __restrict__ ucount,
    int32_t* __restrict__ members,
    int32_t rows,
    int32_t slots,
    int32_t experts,
    int32_t maxm
) {
    __shared__ __align__(16) int32_t sh_pick[256];
    __shared__ int32_t warp_cnt[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n = rows * slots;
    sh_pick[tid] = tid < n ? pick[tid] : -1;
    __syncthreads();

    const int32_t e = sh_pick[tid];
    const int nwords = (n + 31) >> 5;
    unsigned match[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        unsigned bits = 0;
        if (w < nwords) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int4 a = *reinterpret_cast<const int4*>(&sh_pick[w * 32 + i * 4]);
                bits |= (unsigned)((a.x == e) | ((a.y == e) << 1) | ((a.z == e) << 2) | ((a.w == e) << 3)) << (4 * i);
            }
        }
        match[w] = bits;
    }

    bool first = e >= 0 && e < experts;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) first &= match[w] == 0;
        else if (w == warp) first &= (match[w] & ((1u << lane) - 1u)) == 0;
    }
    const unsigned firsts = __ballot_sync(0xffffffffu, first);
    if (lane == 0) warp_cnt[warp] = __popc(firsts);
    __syncthreads();

    int off = 0, total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) off += warp_cnt[w];
        total += warp_cnt[w];
    }
    if (tid == 0) ucount[0] = total;
    if (!first) return;
    const int place = off + __popc(firsts & ((1u << lane) - 1u));
    uids[place] = e;
    int cnt = 0;
    for (int w = warp; w < nwords; ++w) {
        for (unsigned bits = match[w]; bits && cnt < maxm; bits &= bits - 1u) {
            const int j = w * 32 + __ffs(bits) - 1;
            members[place * maxm + cnt++] = (j / slots) * 32 + (j % slots);
        }
    }
    for (; cnt < maxm; ++cnt) members[place * maxm + cnt] = -1;
}

// Hadamard input rotation: Xh = fp16(fwht128(x * suh) * HAD_SCALE) for gate (z=0) and up (z=1).
// x_dtype: 0 = fp16, 1 = bf16, 2 = fp32.
__global__ void m3tis_exl3_rot_in(
    const void* __restrict__ x,
    int32_t x_stride,
    int32_t x_dtype,
    const int32_t* __restrict__ pick,
    const half* __restrict__ suh0,
    const half* __restrict__ suh1,
    half* __restrict__ out0,
    half* __restrict__ out1,
    int32_t K,
    int32_t slots,
    int32_t experts
) {
    const int p = blockIdx.x;
    const int blk = blockIdx.y;
    const int mat = blockIdx.z;
    const int e = pick[p];
    if (e < 0 || e >= experts) return;
    const int lane = threadIdx.x;
    const int row = p / slots;
    const half* suh = (mat ? suh1 : suh0) + (size_t)e * (size_t)K + blk * 128 + 4 * lane;

    float v[4];
    if (x_dtype == 1) {
        const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(x) + (size_t)row * x_stride + blk * 128 + 4 * lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xv[j]) * __half2float(suh[j]);
    } else if (x_dtype == 0) {
        const half* xv = reinterpret_cast<const half*>(x) + (size_t)row * x_stride + blk * 128 + 4 * lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __half2float(xv[j]) * __half2float(suh[j]);
    } else {
        const float* xv = reinterpret_cast<const float*>(x) + (size_t)row * x_stride + blk * 128 + 4 * lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = xv[j] * __half2float(suh[j]);
    }
    m3tis_exl3::fwht128(v, lane);
    half* o = (mat ? out1 : out0) + (size_t)p * (size_t)K + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * m3tis_exl3::HAD_SCALE);
}

// Ampere sm_86 grouped EXL3 MCG GEMM with register-pipelined tile-ahead loads:
// - m1: NT=4 (64 cols/block), MAX_M=1 -> 1 KiB shmem, half regs, 2x grid blocks for rows == 1 serial decode!
// - m8: NT=4 (64 cols/block), MAX_M=8 -> 8 KiB shmem, half regs, 2x grid blocks for DFlash2/SelfSpec (rows <= 8)!
// - default: NT=8 (128 cols/block), MAX_M=16 -> prefill (rows > 8).
__global__ void __launch_bounds__(128) m3tis_exl3_grouped_mcg_ahead_m1(
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t sk,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::grouped_impl<4, 4, true, 1, 1>(
        x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, sk, maxm, slots, n_of, k_of
    );
}

__global__ void __launch_bounds__(128) m3tis_exl3_grouped_mcg_ahead_m8(
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t sk,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::grouped_impl<4, 4, true, 8, 1>(
        x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, sk, maxm, slots, n_of, k_of
    );
}

__global__ void __launch_bounds__(128) m3tis_exl3_grouped_mcg_ahead(
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t sk,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::grouped_impl<8, 4, true, 16, 1>(
        x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, sk, maxm, slots, n_of, k_of
    );
}

// Same kernel without tile-ahead pipelining (for bit-exact A/B benchmarking on sm_86).
__global__ void __launch_bounds__(128) m3tis_exl3_grouped_mcg_plain(
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t sk,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::grouped_impl<8, 4, false, 16, 1>(
        x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, sk, maxm, slots, n_of, k_of
    );
}

// MUL1 codebook (CB = 2) grouped EXL3 GEMMs (used by Qwen3.5-MoE / Ornith-1.5 checkpoints).
__global__ void __launch_bounds__(128) m3tis_exl3_grouped_mul1_ahead_m1(
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t sk,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::grouped_impl<4, 4, true, 1, 2>(
        x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, sk, maxm, slots, n_of, k_of
    );
}

__global__ void __launch_bounds__(128) m3tis_exl3_grouped_mul1_ahead_m8(
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t sk,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::grouped_impl<4, 4, true, 8, 2>(
        x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, sk, maxm, slots, n_of, k_of
    );
}

// MUL1 `down` GEMM of a wave of up to 8 rows with its four K-splits folded into one block, a warp
// each: a quarter of `m3tis_exl3_grouped_mul1_ahead_m8`'s blocks, and one z plane that already holds
// the sum the down epilogue makes of the four, bit for bit.
// Launch: grid(experts, N / 64), block(128). K and every width in `k_of` must be a multiple of 256.
__global__ void __launch_bounds__(128) m3tis_exl3_down_folded(
    const half* __restrict__ x,
    const uint64_t* __restrict__ tp,
    const int32_t* __restrict__ k2s,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ k_of
) {
    constexpr int NT = 4, M = 8;
    const int u = blockIdx.x;
    if (u >= ucount[0]) return;
    const int e = uids[u];

    const int split = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ int rows_sh[M];
    if (threadIdx.x < M) {
        const int code = (int)threadIdx.x < maxm ? members[u * maxm + threadIdx.x] : -1;
        rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;

    const int r0 = rows_sh[g];
    const half* x0 = x + (size_t)(r0 < 0 ? 0 : r0) * (size_t)K + 2 * t;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(tp[e]);
    const int per = m3tis_exl3::slot_width(k_of, e, K) >> 8;
    const int nt0 = blockIdx.y * NT;

    float sum[NT][4];
    switch (k2s[e]) {
#define M3TIS_EXL3_K2_FOLD_CASE(K2_) \
        case K2_: m3tis_exl3::warp_split_tiles<K2_, NT>(T, N >> 4, split * 4 * per, per, nt0, x0, r0 >= 0, lane, sum); break;
        M3TIS_EACH_GROUPED_K2(M3TIS_EXL3_K2_FOLD_CASE)
#undef M3TIS_EXL3_K2_FOLD_CASE
        default:
            __trap();
    }

    __shared__ __align__(16) float red[4][M][NT * 16];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        red[split][2 * t][i * 16 + g]         = sum[i][0];
        red[split][2 * t + 1][i * 16 + g]     = sum[i][1];
        red[split][2 * t][i * 16 + g + 8]     = sum[i][2];
        red[split][2 * t + 1][i * 16 + g + 8] = sum[i][3];
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < M * NT * 16; idx += 128) {
        const int row = idx / (NT * 16);
        const int col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float v = 0.0f; // the epilogue adds the splits up from zero
#pragma unroll
        for (int s = 0; s < 4; ++s) v += red[s][row][col];
        z[(size_t)r * (size_t)N + (size_t)nt0 * 16 + col] = v;
    }
}

__global__ void __launch_bounds__(128) m3tis_exl3_grouped_mul1_ahead(
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t sk,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::grouped_impl<8, 4, true, 16, 2>(
        x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, sk, maxm, slots, n_of, k_of
    );
}

__global__ void __launch_bounds__(128) m3tis_exl3_compact_mul1(
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t sk,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::grouped_impl<4, 4, true, 16, 2, true>(
        x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, sk, maxm, slots, n_of, k_of
    );
}

__global__ void __launch_bounds__(128) m3tis_exl3_grouped_mul1_plain(
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t sk,
    int32_t maxm,
    int32_t slots,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::grouped_impl<8, 4, false, 16, 2>(
        x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, sk, maxm, slots, n_of, k_of
    );
}

// Fused gate+up split-K sum -> FWHT128 -> * svh -> clamped bf16 SwiGLU -> * suh_d -> FWHT128 -> Xd (fp16).
__global__ void m3tis_exl3_gateup_epilogue(
    const float* __restrict__ z,
    const int32_t* __restrict__ pick,
    const half* __restrict__ svh_g,
    const half* __restrict__ svh_u,
    const half* __restrict__ suh_d,
    half* __restrict__ xd,
    int32_t P,
    int32_t N,
    int32_t sk,
    int32_t experts,
    float limit,
    float up_limit,
    int32_t act_mode, // 0 = bf16-rounded GLM SwiGLU, 1 = fp32 SwiGLU, 2 = Inkling-2 SiTU
    const int32_t* __restrict__ n_of // columns past a slot's width have no z and no Xd
) {
    const int p = blockIdx.x;
    const int blk = blockIdx.y;
    const int e = pick[p];
    if (e < 0 || e >= experts) return;
    if (blk * 128 >= m3tis_exl3::slot_width(n_of, e, N)) return;
    const int lane = threadIdx.x;
    const int col = blk * 128 + 4 * lane;

    float gv[4], uv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sg = 0.0f, su = 0.0f;
        for (int s = 0; s < sk; ++s) {
            sg += z[((size_t)s * P + p) * N + col + j];
            su += z[((size_t)(sk + s) * P + p) * N + col + j];
        }
        gv[j] = sg;
        uv[j] = su;
    }
    m3tis_exl3::fwht128(gv, lane);
    m3tis_exl3::fwht128(uv, lane);

    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if (act_mode == 0) {
            float gg = m3tis_exl3::bf16r(gv[j] * m3tis_exl3::HAD_SCALE * __half2float(svh_g[(size_t)e * N + col + j]));
            float uu = m3tis_exl3::bf16r(uv[j] * m3tis_exl3::HAD_SCALE * __half2float(svh_u[(size_t)e * N + col + j]));
            if (limit > 0.0f) {
                gg = m3tis_exl3::clamp_upper(gg, limit);
                uu = m3tis_exl3::clamp_sym(uu, limit);
            }
            act = m3tis_exl3::bf16r(m3tis_exl3::bf16r(gg / (1.0f + expf(-gg))) * uu);
        } else {
            float gg = gv[j] * m3tis_exl3::HAD_SCALE * __half2float(svh_g[(size_t)e * N + col + j]);
            float uu = uv[j] * m3tis_exl3::HAD_SCALE * __half2float(svh_u[(size_t)e * N + col + j]);
            if (act_mode == 2) {
                act = m3tis_exl3::situ_act(gg, uu, limit, up_limit);
            } else {
                if (limit > 0.0f) {
                    gg = m3tis_exl3::clamp_upper(gg, limit);
                    uu = m3tis_exl3::clamp_sym(uu, limit);
                }
                act = (gg / (1.0f + expf(-gg))) * uu;
            }
        }
        v[j] = act * __half2float(suh_d[(size_t)e * N + col + j]);
    }
    m3tis_exl3::fwht128(v, lane);
    half* o = xd + (size_t)p * (size_t)N + col;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * m3tis_exl3::HAD_SCALE);
}

} // extern "C"

// Fused down split-K sum -> FWHT128 -> * svh_d -> optional weighted combine across `slots` into `out[rows, D]`.
template <bool Reap>
__device__ __forceinline__ void exl3_down_combine_impl(
    const float* __restrict__ z,
    const int32_t* __restrict__ pick,
    const half* __restrict__ svh_d,
    float* __restrict__ slot_y,       // fp32 [P, D] (pre-populated with shared expert at slot = slots-1 if used)
    const float* __restrict__ wts,    // nullable fp32 [rows, slots]
    float* __restrict__ out,          // fp32 [rows, D]
    float* __restrict__ reap_sq,      // [P] f32 (pre-zeroed) when Reap == true
    uint32_t* __restrict__ reap_max_ord, // [P] u32 (pre-zeroed) when Reap == true
    int32_t P,
    int32_t D,
    int32_t sk,
    int32_t experts,
    int32_t slots,
    int32_t accum_out
) {
    __shared__ float4 part[32][32];
    const int r = blockIdx.x;
    const int blk = blockIdx.y;
    const int k = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blk * 128 + 4 * lane;
    const int p = r * slots + k;
    const int e = pick[p];

    float o[4];
    if (e >= 0 && e < experts) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
            for (int q = 0; q < sk; ++q) s += z[((size_t)q * P + p) * D + col + j];
            v[j] = s;
        }
        m3tis_exl3::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = v[j] * m3tis_exl3::HAD_SCALE * __half2float(svh_d[(size_t)e * D + col + j]);
            if (!wts) slot_y[(size_t)p * D + col + j] = o[j];
        }
        if constexpr (Reap) {
            float lsq = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3];
            float lmx = fmaxf(fmaxf(o[0], o[1]), fmaxf(o[2], o[3]));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                lsq += __shfl_xor_sync(0xffffffffu, lsq, off);
                lmx = fmaxf(lmx, __shfl_xor_sync(0xffffffffu, lmx, off));
            }
            if (lane == 0) {
                atomicAdd(reap_sq + p, lsq);
                const uint32_t bits = __float_as_uint(lmx);
                const uint32_t ord = (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
                atomicMax(reap_max_ord + p, ord);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = slot_y[(size_t)p * D + col + j];
    }

    if (!wts) return;
    part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (k != 0) return;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int q = 0; q < slots; ++q) {
        const float w = wts[r * slots + q];
        if (w != 0.0f) {
            const float4 u = part[q][lane];
            acc[0] = fmaf(w, u.x, acc[0]);
            acc[1] = fmaf(w, u.y, acc[1]);
            acc[2] = fmaf(w, u.z, acc[2]);
            acc[3] = fmaf(w, u.w, acc[3]);
        }
    }
    if (accum_out) {
#pragma unroll
        for (int j = 0; j < 4; ++j) out[(size_t)r * D + col + j] += acc[j];
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) out[(size_t)r * D + col + j] = acc[j];
    }
}

extern "C" {

__global__ void m3tis_exl3_down_combine(
    const float* __restrict__ z,
    const int32_t* __restrict__ pick,
    const half* __restrict__ svh_d,
    float* __restrict__ slot_y,
    const float* __restrict__ wts,
    float* __restrict__ out,
    int32_t P,
    int32_t D,
    int32_t sk,
    int32_t experts,
    int32_t slots,
    int32_t accum_out
) {
    exl3_down_combine_impl<false>(
        z, pick, svh_d, slot_y, wts, out, nullptr, nullptr, P, D, sk, experts, slots, accum_out
    );
}

__global__ void m3tis_exl3_down_combine_reap(
    const float* __restrict__ z,
    const int32_t* __restrict__ pick,
    const half* __restrict__ svh_d,
    float* __restrict__ slot_y,
    const float* __restrict__ wts,
    float* __restrict__ out,
    float* __restrict__ reap_sq,
    uint32_t* __restrict__ reap_max_ord,
    int32_t P,
    int32_t D,
    int32_t sk,
    int32_t experts,
    int32_t slots,
    int32_t accum_out
) {
    exl3_down_combine_impl<true>(
        z, pick, svh_d, slot_y, wts, out, reap_sq, reap_max_ord, P, D, sk, experts, slots, accum_out
    );
}

// =================================================================================================
// Milestone 5B: Expert-Major Flat-Tile Streaming Prefill Kernels (zero maxm limit, zero wasted CTAs)
// =================================================================================================

// Hadamard input rotation for flat expert-major pairs `p in 0..P`:
// reads `x[pair_row[p]]` (bf16), rotates with `suh0/suh1[pair_slot[p]]`, writes `out0/out1[p]`.
// Launch: grid(P, K / 128, 2), block(32, 1, 1)
__global__ void m3tis_exl3_pf_rot_in(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const int32_t* __restrict__ pair_row,
    const int32_t* __restrict__ pair_slot,
    const half* __restrict__ suh0,
    const half* __restrict__ suh1,
    half* __restrict__ out0,
    half* __restrict__ out1,
    int32_t K
) {
    const int p = blockIdx.x;
    const int blk = blockIdx.y;
    const int mat = blockIdx.z;
    const int row = pair_row[p];
    const int e = pair_slot[p];
    const int lane = threadIdx.x;

    const __nv_bfloat16* xv = x + (size_t)row * x_stride + blk * 128 + 4 * lane;
    const half* suh = (mat ? suh1 : suh0) + (size_t)e * (size_t)K + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __bfloat162float(xv[j]) * __half2float(suh[j]);
    }
    m3tis_exl3::fwht128(v, lane);
    half* o = (mat ? out1 : out0) + (size_t)p * (size_t)K + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * m3tis_exl3::HAD_SCALE);
}

// Flat-tile Ampere sm_86 EXL3 MCG Tensor Core GEMM (NT=8, W=4, AHEAD=true, MAX_M=16, sk=1).
// Each CTA processes one valid <=16-row contiguous slice `[tile_off[ti] .. tile_off[ti] + tile_cnt[ti])`
// of expert `tile_slot[ti]`. Zero wasted blocks and no maxm cap!
// Launch: grid(num_tiles, N / 128, mats), block(128, 1, 1)
__global__ void __launch_bounds__(128) m3tis_exl3_pf_gemm(
    const half* __restrict__ x0_all,
    const half* __restrict__ x1_all,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ tile_slot,
    const int32_t* __restrict__ tile_off,
    const int32_t* __restrict__ tile_cnt,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::pf_gemm_impl<1>(
        x0_all, x1_all, tp0, tp1, k2_0, k2_1, tile_slot, tile_off, tile_cnt, z, K, N, P, n_of, k_of
    );
}

// Flat-tile Ampere sm_86 EXL3 MUL1 Tensor Core GEMM (CB = 2).
__global__ void __launch_bounds__(128) m3tis_exl3_pf_gemm_mul1(
    const half* __restrict__ x0_all,
    const half* __restrict__ x1_all,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ tile_slot,
    const int32_t* __restrict__ tile_off,
    const int32_t* __restrict__ tile_cnt,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    m3tis_exl3::pf_gemm_impl<2>(
        x0_all, x1_all, tp0, tp1, k2_0, k2_1, tile_slot, tile_off, tile_cnt, z, K, N, P, n_of, k_of
    );
}

// =================================================================================================
// Chunked GPU EXL3 -> BF16 Weight Reconstruction (supports both MCG cb=1 and MUL1 cb=2, 1b..8b).
// Reconstructs row-major BF16 `W_out[n_chunk, K]` = diag(suh) * H_K * W_q[:, n0..n0+n_chunk] * H_N * diag(svh).
// =================================================================================================

// Stage 1: Decode 16x16 EXL3 trellis tiles for `n0 .. n0 + n_chunk` into fp32 `tmp[K, n_chunk]`.
// Launch: grid(n_chunk / 16, K / 16, 1), block(32, 1, 1)
__global__ void m3tis_exl3_dequant_tiles_chunk(
    const uint32_t* __restrict__ trellis,
    float* __restrict__ tmp,
    int32_t ntiles_total,
    int32_t nt_start,
    int32_t n_chunk,
    int32_t k2,
    int32_t cb
) {
    const int nt_local = blockIdx.x;
    const int kt = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t tw = (size_t)(4 * k2);
    const size_t tile_idx = (size_t)kt * (size_t)ntiles_total + (size_t)(nt_start + nt_local);
    const uint32_t* tile = trellis + tile_idx * tw;
    float* dst = tmp + (size_t)(kt * 16) * (size_t)n_chunk + (size_t)(nt_local * 16);

    if (cb == 1) {
        switch (k2) {
#define M3TIS_DQ_CASE(K2_) case K2_: m3tis_exl3::dequant_tile_16x16<K2_, 1>(tile, lane, dst, n_chunk); break;
            M3TIS_EACH_K2(M3TIS_DQ_CASE)
#undef M3TIS_DQ_CASE
            default: __trap();
        }
    } else {
        switch (k2) {
#define M3TIS_DQ_CASE(K2_) case K2_: m3tis_exl3::dequant_tile_16x16<K2_, 2>(tile, lane, dst, n_chunk); break;
            M3TIS_EACH_K2(M3TIS_DQ_CASE)
#undef M3TIS_DQ_CASE
            default: __trap();
        }
    }
}

// Stage 2: In-place FWHT128 along N + multiply by `svh[n0 + n]` on `tmp[K, n_chunk]`.
// Launch: grid(K, n_chunk / 128, 1), block(32, 1, 1)
__global__ void m3tis_exl3_dequant_fwht_n(
    float* __restrict__ tmp,
    const half* __restrict__ svh,
    int32_t n0,
    int32_t n_chunk
) {
    const int k = blockIdx.x;
    const int blk = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blk * 128 + 4 * lane;
    float* row = tmp + (size_t)k * (size_t)n_chunk + col;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = row[j];
    m3tis_exl3::fwht128(v, lane);
    const half* sv = svh + (size_t)n0 + col;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        row[j] = v[j] * m3tis_exl3::HAD_SCALE * __half2float(sv[j]);
    }
}

// Stage 3: FWHT128 along K + multiply by `suh[k]` + transpose `[K, n_chunk]` -> row-major BF16 `[n_chunk, K]`.
// Launch: grid(n_chunk / 32, K / 128, 1), block(32, 4, 1)
__global__ void m3tis_exl3_dequant_fwht_k_transpose_bf16(
    const float* __restrict__ tmp,
    const half* __restrict__ suh,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t K,
    int32_t n_chunk
) {
    __shared__ float sh[128][33];
    const int n_tile = blockIdx.x * 32;
    const int k_tile = blockIdx.y * 128;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    for (int kr = warp; kr < 128; kr += 4) {
        sh[kr][lane] = tmp[(size_t)(k_tile + kr) * (size_t)n_chunk + (size_t)(n_tile + lane)];
    }
    __syncthreads();

    float su_v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        su_v[j] = __half2float(suh[k_tile + 4 * lane + j]) * m3tis_exl3::HAD_SCALE;
    }
    for (int c = warp; c < 32; c += 4) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sh[4 * lane + j][c];
        m3tis_exl3::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) sh[4 * lane + j][c] = v[j] * su_v[j];
    }
    __syncthreads();

    for (int nc = warp; nc < 32; nc += 4) {
        __nv_bfloat16* dst = out_bf16 + (size_t)(n_tile + nc) * (size_t)K + (size_t)k_tile;
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int kr = chunk * 32 + lane;
            dst[kr] = __float2bfloat16_rn(sh[kr][nc]);
        }
    }
}

// Fused Down Epilogue + Weighted Scatter-Add directly into `out[pair_row[p], D]` (fp32 atomicAdd).
// Eliminates `slot_y[B*9, D]` VRAM allocation completely!
// Launch: grid(P, D / 128, 1), block(32, 1, 1)
__global__ void m3tis_exl3_pf_down_scatter(
    const float* __restrict__ z,          // [P, D] fp32
    const int32_t* __restrict__ pair_row, // [P]
    const int32_t* __restrict__ pair_slot,// [P]
    const float* __restrict__ pair_wt,    // [P]
    const half* __restrict__ svh_d,       // [experts, D]
    float* __restrict__ out,              // [B, D] fp32 (accumulated in-place!)
    int32_t D
) {
    const int p = blockIdx.x;
    const int blk = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blk * 128 + 4 * lane;
    const int row = pair_row[p];
    const int e = pair_slot[p];
    const float w = pair_wt[p];

    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = z[(size_t)p * (size_t)D + col + j];
    m3tis_exl3::fwht128(v, lane);

    const half* sv = svh_d + (size_t)e * (size_t)D + col;
    float* dst = out + (size_t)row * (size_t)D + col;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float val = v[j] * m3tis_exl3::HAD_SCALE * __half2float(sv[j]) * w;
        atomicAdd(&dst[j], val);
    }
}

// Calibration sibling of `m3tis_exl3_pf_down_scatter` for exact Cerebras REAP (`arXiv:2510.13999`)
// saliency collection: computes identical weighted scatter-add into `out[row, :]` while also
// accumulating each pair's unweighted `||f_e(t)||_2^2` into `pair_sq[p]` and order-preserving
// IEEE-754 `max_d f_e(t)_d` into `pair_max_ord[p]`. Zero impact on production prefill!
__global__ void m3tis_exl3_pf_down_scatter_reap(
    const float* __restrict__ z,          // [P, D] fp32
    const int32_t* __restrict__ pair_row, // [P]
    const int32_t* __restrict__ pair_slot,// [P]
    const float* __restrict__ pair_wt,    // [P]
    const half* __restrict__ svh_d,       // [experts, D]
    float* __restrict__ out,              // [B, D] fp32 (accumulated in-place!)
    float* __restrict__ pair_sq,          // [P] fp32 (zero-initialized by caller)
    uint32_t* __restrict__ pair_max_ord,  // [P] u32 (zero-initialized by caller)
    int32_t D
) {
    const int p = blockIdx.x;
    const int blk = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blk * 128 + 4 * lane;
    const int row = pair_row[p];
    const int e = pair_slot[p];
    const float w = pair_wt[p];

    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = z[(size_t)p * (size_t)D + col + j];
    m3tis_exl3::fwht128(v, lane);

    const half* sv = svh_d + (size_t)e * (size_t)D + col;
    float* dst = out + (size_t)row * (size_t)D + col;
    float sq = 0.0f;
    float mx = -__int_as_float(0x7f800000);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float u = v[j] * m3tis_exl3::HAD_SCALE * __half2float(sv[j]);
        sq = fmaf(u, u, sq);
        mx = fmaxf(mx, u);
        atomicAdd(&dst[j], u * w);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    if (lane == 0) {
        atomicAdd(&pair_sq[p], sq);
        if (isfinite(mx)) {
            uint32_t bits = __float_as_uint(mx);
            uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
            atomicMax(&pair_max_ord[p], ord);
        }
    }
}

} // extern "C"

// =================================================================================================
// Packed compact prefill (Qwen4 layer-major MoE). A work item is one expert and up to 32
// (row, top-k slot) pairs: two 16-row MMA tiles that share every decoded weight tile. The
// producers write X straight into MMA operand-A fragment order, so each lane loads its four
// A registers with one 16-byte load. Per-pair arithmetic, K split and reduction order match
// `m3tis_exl3_compact_mul1`, so outputs are bit-identical.
// =================================================================================================

namespace m3tis_exl3 {

// Half index of element `c` of the row at compact position `pos` in the packed layout
// [16-row tile][K / 16][lane][a0, a1, a2, a3] (each register a half2).
// Write one 16-row x 128-column fp16 tile (smem rows padded to 136) as the eight MMA
// operand-A fragment blocks it covers: uint4 q of k-tile kt holds lane ln's registers
// 0..3, i.e. rows o, o + 8 at columns c, c + 8. Called by all 128 threads.
__device__ __forceinline__ void store_tile_fragments(const half (&sh)[16][136], uint4* __restrict__ out) {
    for (int q = threadIdx.x; q < 256; q += 128) {
        const int kt = q >> 5, ln = q & 31;
        const int o = ln >> 2, c = kt * 16 + (ln & 3) * 2;
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t*>(&sh[o][c]);
        v.y = *reinterpret_cast<const uint32_t*>(&sh[o + 8][c]);
        v.z = *reinterpret_cast<const uint32_t*>(&sh[o][c + 8]);
        v.w = *reinterpret_cast<const uint32_t*>(&sh[o + 8][c + 8]);
        out[q] = v;
    }
}

__device__ __forceinline__ void store_row_half4(half* row, const float (&v)[4]) {
    __half2* d = reinterpret_cast<__half2*>(row);
    d[0] = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
    d[1] = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
}

template <int K2, int NT, int CB>
__device__ __forceinline__ void packed_tiles(
    const uint32_t* __restrict__ T,
    int ntiles,
    int kt0,
    int nkt,
    int nt0,
    const uint4* __restrict__ xa,
    const uint4* __restrict__ xb,
    bool two,
    int lane,
    float (&acc)[2][NT][2][4]
) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const size_t kstride = (size_t)ntiles * (size_t)TW;
    const uint32_t* tb = T + (size_t)kt0 * kstride + (size_t)nt0 * TW;

    uint32_t nx[NT][LW];
    if (nkt > 0) {
#pragma unroll
        for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(tb + j * TW, lane, nx[j]);
    }
    for (int i = 0; i < nkt; ++i) {
        uint32_t w[NT][LW];
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int l = 0; l < LW; ++l) w[j][l] = nx[j][l];
        if (i + 1 < nkt) {
            const uint32_t* tn = tb + (size_t)(i + 1) * kstride;
#pragma unroll
            for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(tn + j * TW, lane, nx[j]);
        }
        const uint4 va = __ldg(xa + (size_t)i * 32);
        const uint32_t a0[4] = {va.x, va.y, va.z, va.w};
        uint32_t a1[4] = {0u, 0u, 0u, 0u};
        if (two) {
            const uint4 vb = __ldg(xb + (size_t)i * 32);
            a1[0] = vb.x; a1[1] = vb.y; a1[2] = vb.z; a1[3] = vb.w;
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w[j], lane, b0, b1);
            mma_m16n8k16_f16(acc[0][j][0], a0, b0);
            mma_m16n8k16_f16(acc[0][j][1], a0, b1);
            if (two) {
                mma_m16n8k16_f16(acc[1][j][0], a1, b0);
                mma_m16n8k16_f16(acc[1][j][1], a1, b1);
            }
        }
    }
}

} // namespace m3tis_exl3

extern "C" {

// rot_in for the packed compact path: same values as `m3tis_exl3_rot_in`, written in fragment
// order. One block covers one 16-row MMA tile of an item (members[tile * 16 + m]) and 128
// columns of both matrices, so each 4 KB output block is stored whole. Empty tiles are skipped;
// padding rows get zeros. Launch: grid(items * 2, K / 128), block(128).
__global__ void __launch_bounds__(128) m3tis_exl3_rot_in_items(
    const float* __restrict__ x,
    int32_t x_stride,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ members,
    const half* __restrict__ suh0,
    const half* __restrict__ suh1,
    half* __restrict__ out0,
    half* __restrict__ out1,
    int32_t K,
    int32_t experts
) {
    const int tile = blockIdx.x;
    const int blk = blockIdx.y;
    const int32_t* mem = members + tile * 16;
    if (mem[0] < 0) return;
    const int e = uids[tile >> 1];
    if (e < 0 || e >= experts) return;
    __shared__ __align__(16) half sh[2][16][136];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = blk * 128 + 4 * lane;
    float sg[4], su[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sg[j] = __half2float(suh0[(size_t)e * (size_t)K + c0 + j]);
        su[j] = __half2float(suh1[(size_t)e * (size_t)K + c0 + j]);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int m = warp * 4 + r;
        const int member = mem[m];
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f}, b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (member >= 0) {
            const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)(member >> 5) * (size_t)x_stride + c0);
            const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) { a[j] = xs[j] * sg[j]; b[j] = xs[j] * su[j]; }
            m3tis_exl3::fwht128(a, lane);
            m3tis_exl3::fwht128(b, lane);
        }
        m3tis_exl3::store_row_half4(&sh[0][m][4 * lane], a);
        m3tis_exl3::store_row_half4(&sh[1][m][4 * lane], b);
    }
    __syncthreads();
    const size_t base = ((size_t)tile * (size_t)(K / 16) + (size_t)blk * 8) * 32;
    m3tis_exl3::store_tile_fragments(sh[0], reinterpret_cast<uint4*>(out0) + base);
    m3tis_exl3::store_tile_fragments(sh[1], reinterpret_cast<uint4*>(out1) + base);
}

// Packed MUL1 GEMM: one block = one 32-pair item x 64 columns x one matrix.
// Launch: grid(columns / 64, items, mats), block(128). `members[u * 32 + m]` as in compact_mul1.
// Rows of `z` are pair indices (P per matrix), or item positions u * 32 + m when `zpack`.
// The block covers weight columns from `col0` (a multiple of 64); `z` holds them from column
// 0 with row stride `zn`, so a column chunk of the output needs only `zn` columns of `z`.
__global__ void __launch_bounds__(128) m3tis_exl3_compact_packed_mul1(
    const uint4* __restrict__ xp0,
    const uint4* __restrict__ xp1,
    const uint64_t* __restrict__ tp0,
    const uint64_t* __restrict__ tp1,
    const int32_t* __restrict__ k2_0,
    const int32_t* __restrict__ k2_1,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ ucount,
    const int32_t* __restrict__ members,
    float* __restrict__ z,
    int32_t K,
    int32_t N,
    int32_t P,
    int32_t slots,
    int32_t zpack,
    int32_t col0,
    int32_t zn,
    const int32_t* __restrict__ n_of,
    const int32_t* __restrict__ k_of
) {
    constexpr int NT = 4, W = 4, MAXM = 32;
    const int u = blockIdx.y;
    if (u >= ucount[0]) return;
    const int nblock = blockIdx.x, mat = blockIdx.z;
    const int e = uids[u];
    const int width = m3tis_exl3::slot_width(n_of, e, N);
    const int nt0 = (col0 >> 4) + nblock * NT;
    if (nt0 * 16 >= width) return;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? tp1[e] : tp0[e]);
    const int k2 = mat ? k2_1[e] : k2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int ntiles = width >> 4;

    __shared__ int rows_sh[MAXM];
    if (threadIdx.x < MAXM) {
        const int code = members[u * MAXM + threadIdx.x];
        rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    // Members fill an item in order, so a second tile exists only when its first row does.
    const bool two = rows_sh[16] >= 0;
    const int kts = K >> 4; // k-tiles per row of X, whatever the slot's width
    const int per_warp = (m3tis_exl3::slot_width(k_of, e, K) >> 4) / W, kt0 = warp * per_warp;
    const uint4* X = mat ? xp1 : xp0;
    const uint4* xa = X + ((size_t)(2 * u) * kts + kt0) * 32 + lane;
    const uint4* xb = xa + (size_t)kts * 32;

    __shared__ __align__(16) float red[W][MAXM][NT * 16];
    float acc[2][NT][2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][i][h][c] = 0.0f;

    switch (k2) {
#define M3TIS_EXL3_PACKED_CASE(K2_) \
    case K2_: m3tis_exl3::packed_tiles<K2_, NT, 2>(T, ntiles, kt0, per_warp, nt0, xa, xb, two, lane, acc); break;
        M3TIS_EACH_GROUPED_K2(M3TIS_EXL3_PACKED_CASE)
#undef M3TIS_EXL3_PACKED_CASE
        default: __trap();
    }

    const int mts = two ? 2 : 1;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        if (m < mts) {
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    red[warp][m * 16 + g][col] = acc[m][i][h][0];
                    red[warp][m * 16 + g][col + 1] = acc[m][i][h][1];
                    red[warp][m * 16 + g + 8][col] = acc[m][i][h][2];
                    red[warp][m * 16 + g + 8][col + 1] = acc[m][i][h][3];
                }
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < mts * 16 * NT * 16; idx += W * 32) {
        const int row = idx / (NT * 16), col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        const size_t zr = zpack ? (size_t)u * MAXM + row : (size_t)r;
        z[((size_t)mat * (size_t)P + zr) * (size_t)zn + (size_t)(nt0 * 16 - col0) + col] = s;
    }
}

// gateup_epilogue for the packed compact path (split-K = 1): same values as
// `m3tis_exl3_gateup_epilogue`. `z` rows are item positions (`zrows` per matrix); Xd is
// written in fragment order, one 16-row tile x 128 columns per block, zeros in padding
// rows. Launch: grid(items * 2, N / 128), block(128).
__global__ void __launch_bounds__(128) m3tis_exl3_gateup_epilogue_items(
    const float* __restrict__ z,
    const int32_t* __restrict__ uids,
    const int32_t* __restrict__ members,
    const half* __restrict__ svh_g,
    const half* __restrict__ svh_u,
    const half* __restrict__ suh_d,
    half* __restrict__ xd,
    int32_t zrows,
    int32_t N,
    int32_t experts,
    float limit,
    float up_limit,
    int32_t act_mode, // 0 = bf16-rounded GLM SwiGLU, 1 = fp32 SwiGLU, 2 = Inkling-2 SiTU
    const int32_t* __restrict__ n_of
) {
    const int tile = blockIdx.x;
    const int blk = blockIdx.y;
    const int32_t* mem = members + tile * 16;
    if (mem[0] < 0) return;
    const int e = uids[tile >> 1];
    if (e < 0 || e >= experts) return;
    if (blk * 128 >= m3tis_exl3::slot_width(n_of, e, N)) return;
    __shared__ __align__(16) half sh[16][136];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = blk * 128 + 4 * lane;
    float sg[4], su[4], sd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sg[j] = __half2float(svh_g[(size_t)e * N + col + j]);
        su[j] = __half2float(svh_u[(size_t)e * N + col + j]);
        sd[j] = __half2float(suh_d[(size_t)e * N + col + j]);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int m = warp * 4 + r;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (mem[m] >= 0) {
            const size_t zr = (size_t)tile * 16 + m;
            float gv[4], uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float g = 0.0f, u = 0.0f;
                g += z[zr * N + col + j];
                u += z[((size_t)zrows + zr) * N + col + j];
                gv[j] = g;
                uv[j] = u;
            }
            m3tis_exl3::fwht128(gv, lane);
            m3tis_exl3::fwht128(uv, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float act;
                if (act_mode == 0) {
                    float gg = m3tis_exl3::bf16r(gv[j] * m3tis_exl3::HAD_SCALE * sg[j]);
                    float uu = m3tis_exl3::bf16r(uv[j] * m3tis_exl3::HAD_SCALE * su[j]);
                    if (limit > 0.0f) {
                        gg = m3tis_exl3::clamp_upper(gg, limit);
                        uu = m3tis_exl3::clamp_sym(uu, limit);
                    }
                    act = m3tis_exl3::bf16r(m3tis_exl3::bf16r(gg / (1.0f + expf(-gg))) * uu);
                } else {
                    float gg = gv[j] * m3tis_exl3::HAD_SCALE * sg[j];
                    float uu = uv[j] * m3tis_exl3::HAD_SCALE * su[j];
                    if (act_mode == 2) {
                        act = m3tis_exl3::situ_act(gg, uu, limit, up_limit);
                    } else {
                        if (limit > 0.0f) {
                            gg = m3tis_exl3::clamp_upper(gg, limit);
                            uu = m3tis_exl3::clamp_sym(uu, limit);
                        }
                        act = (gg / (1.0f + expf(-gg))) * uu;
                    }
                }
                // __fmul_rn: keep nvcc from fusing this product into the first FWHT add (the
                // per-pair epilogue compiles without FMAs; a fused one rounds differently).
                v[j] = __fmul_rn(act, sd[j]);
            }
            m3tis_exl3::fwht128(v, lane);
        }
        m3tis_exl3::store_row_half4(&sh[m][4 * lane], v);
    }
    __syncthreads();
    m3tis_exl3::store_tile_fragments(sh, reinterpret_cast<uint4*>(xd) + ((size_t)tile * (size_t)(N / 16) + (size_t)blk * 8) * 32);
}

// `m3tis_exl3_down_combine` (sk = 1, weighted, no slot_y, out overwritten) for output columns
// [c0, c0 + 128 * gridDim.y). `z` holds those columns from 0 with row stride `zn`. Every pair
// must name a valid expert. Launch: grid(rows, columns / 128), block(slots * 32).
__global__ void m3tis_exl3_down_combine_cols(
    const float* __restrict__ z,
    const int32_t* __restrict__ pick,
    const half* __restrict__ svh_d,
    const float* __restrict__ wts,
    float* __restrict__ out,
    int32_t zn,
    int32_t c0,
    int32_t D,
    int32_t experts,
    int32_t slots
) {
    __shared__ float4 part[32][32];
    const int r = blockIdx.x;
    const int k = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int zc = blockIdx.y * 128 + 4 * lane;
    const int col = c0 + zc;
    const int p = r * slots + k;
    const int e = pick[p];

    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (e >= 0 && e < experts) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
            s += z[(size_t)p * zn + zc + j];
            v[j] = s;
        }
        m3tis_exl3::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = v[j] * m3tis_exl3::HAD_SCALE * __half2float(svh_d[(size_t)e * D + col + j]);
    }
    part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (k != 0) return;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int q = 0; q < slots; ++q) {
        const float w = wts[r * slots + q];
        if (w != 0.0f) {
            const float4 u = part[q][lane];
            acc[0] = fmaf(w, u.x, acc[0]);
            acc[1] = fmaf(w, u.y, acc[1]);
            acc[2] = fmaf(w, u.z, acc[2]);
            acc[3] = fmaf(w, u.w, acc[3]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) out[(size_t)r * D + col + j] = acc[j];
}

} // extern "C"

// Single-up expert. Mask in the original channel basis, before the down
// rotation mixes padded channels with real ones in the last FWHT block.
extern "C" __global__ void m3tis_exl3_relu2_mask(
    const float* __restrict__ z,
    const int32_t* __restrict__ pick,
    const half* __restrict__ svh_u,
    const half* __restrict__ suh_d,
    half* __restrict__ xd,
    int32_t P, int32_t N, int32_t sk, int32_t experts, int32_t logical_inter
) {
    const int p = blockIdx.x;
    const int e = pick[p];
    if (e < 0 || e >= experts) return;
    const int lane = threadIdx.x;
    const int col = blockIdx.y * 128 + 4 * lane;
    float v[4] = {};
    for (int s = 0; s < sk; ++s) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] += z[((size_t)s * P + p) * N + col + j];
    }
    m3tis_exl3::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (col + j < logical_inter) {
            const size_t i = (size_t)e * N + col + j;
            float u = fmaxf(0.f, v[j] * m3tis_exl3::HAD_SCALE * __half2float(svh_u[i]));
            v[j] = u * u * __half2float(suh_d[i]);
        } else {
            v[j] = 0.f;
        }
    }
    m3tis_exl3::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        xd[(size_t)p * N + col + j] = __float2half_rn(v[j] * m3tis_exl3::HAD_SCALE);
}
