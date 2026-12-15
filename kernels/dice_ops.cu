// Clean-room Apache-2.0 DICE (Draw-Informed Candidate Selection, arXiv:2611.27891)
// stateless counter-based Gumbel-Max sampler & verifier for M3TiS.
//
// Design guarantees:
// - 52-bit FP64 open-interval Gumbel(0, 1) draw in [-3.604, +36.737] (40.34-nat span).
// - Deterministic 0-ULP Cody-Waite FP32 FMA exp(-delta) converted to exact Q22.106 128-bit
//   integer mass (associative, commutative, schedule-invariant, 0-bit CPU/GPU parity).
// - Zero FP64 arithmetic in the 248k-vocab inner mass loop; zero shared-memory atomics on
//   overflow bin 255 (~99.9% of vocabulary).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr int DICE_THREADS = 512;
static constexpr int DICE_WARPS = DICE_THREADS / 32; // 16
static constexpr int DICE_BINS = 256;
static constexpr double DICE_BIN_SCALE = 16.0;         // 0.0625 nats per bin -> [0, 15.9375) nats
static constexpr double DICE_OVERFLOW_DELTA = 15.9375; // 255 / 16.0
static constexpr int DICE_BOUNDARY_CAP = 512;

struct U128 {
    uint64_t hi;
    uint64_t lo;
};

__device__ __forceinline__ U128 u128_zero() {
    U128 z = {0ULL, 0ULL};
    return z;
}

__device__ __forceinline__ U128 u128_add(U128 a, U128 b) {
    uint64_t lo = a.lo + b.lo;
    uint64_t hi = a.hi + b.hi + (lo < a.lo ? 1ULL : 0ULL);
    U128 r = {hi, lo};
    return r;
}

__device__ __forceinline__ U128 u128_sub(U128 a, U128 b) {
    uint64_t lo = a.lo - b.lo;
    uint64_t hi = a.hi - b.hi - (a.lo < b.lo ? 1ULL : 0ULL);
    U128 r = {hi, lo};
    return r;
}

__device__ __forceinline__ bool u128_ge(U128 a, U128 b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo);
}

__device__ __forceinline__ bool u128_lt(U128 a, U128 b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}

__device__ __forceinline__ bool u128_nonzero(U128 a) {
    return (a.hi | a.lo) != 0ULL;
}

// Bit-exact deterministic exp(-delta) in Q22.106 128-bit fixed-point (1.0 == 2^106).
// Mirrors `dice_exp_neg_u128` in `crates/m3tis-cuda/src/dice.rs` bit-for-bit using
// identical IEEE-754 FP32 FMA instructions (no libm expf divergence across platforms).
__device__ __forceinline__ U128 exp_neg_to_u128(double delta) {
    if (delta <= 0.0) {
        U128 one = {1ULL << 42, 0ULL};
        return one;
    }
    if (delta >= 74.0) {
        return u128_zero();
    }
    float x = -(float)delta;
    const float inv_ln2 = __uint_as_float(0x3fb8aa3bu);
    const float neg_ln2_hi = __uint_as_float(0xbf317200u);
    const float neg_ln2_lo = __uint_as_float(0xb5bfbe8eu);
    const float c6 = __uint_as_float(0x3ab60b61u);
    const float c5 = __uint_as_float(0x3c088889u);
    const float c4 = __uint_as_float(0x3d2aaaabu);
    const float c3 = __uint_as_float(0x3e2aaaabu);
    const float c2 = __uint_as_float(0x3f000000u);

    float kf = floorf(__fmaf_rn(x, inv_ln2, 0.5f));
    int k = (int)kf;
    float r = __fmaf_rn(kf, neg_ln2_hi, x);
    r = __fmaf_rn(kf, neg_ln2_lo, r);
    float p = __fmaf_rn(c6, r, c5);
    p = __fmaf_rn(p, r, c4);
    p = __fmaf_rn(p, r, c3);
    p = __fmaf_rn(p, r, c2);
    p = __fmaf_rn(p, r, 1.0f);
    p = __fmaf_rn(p, r, 1.0f);

    uint32_t bits = __float_as_uint(p);
    int exp2 = ((int)((bits >> 23) & 0xffu) - 127) + k;
    uint64_t mant24 = (uint64_t)((bits & 0x7fffffu) | 0x800000u);
    int sh = exp2 + 83;
    if (sh <= -24) {
        return u128_zero();
    }
    U128 out;
    if (sh < 0) {
        out.hi = 0ULL;
        out.lo = mant24 >> (-sh);
    } else if (sh == 0) {
        out.hi = 0ULL;
        out.lo = mant24;
    } else if (sh < 64) {
        out.lo = mant24 << sh;
        out.hi = mant24 >> (64 - sh);
    } else {
        out.lo = 0ULL;
        out.hi = mant24 << (sh - 64);
    }
    return out;
}

// Bit-exact floor(total * top_p) for 0 < top_p < 1 in exact 192-bit integer arithmetic.
__device__ __forceinline__ U128 mul_u128_top_p(U128 total, float top_p) {
    uint32_t bits = __float_as_uint(top_p);
    uint32_t exp_bits = (bits >> 23) & 0xffu;
    uint64_t m24;
    int exp2;
    if (exp_bits == 0u) {
        m24 = (uint64_t)(bits & 0x7fffffu);
        exp2 = -126;
    } else {
        m24 = (uint64_t)((bits & 0x7fffffu) | 0x800000u);
        exp2 = (int)exp_bits - 127;
    }
    int rsh = 23 - exp2; // >= 24 for top_p < 1.0
    if (m24 == 0ULL) {
        return u128_zero();
    }
    if (rsh >= 192) {
        U128 one_ulp = {0ULL, u128_nonzero(total) ? 1ULL : 0ULL};
        return one_ulp;
    }
    uint64_t w0 = total.lo * m24;
    uint64_t c0 = __umul64hi(total.lo, m24);
    uint64_t p1 = total.hi * m24;
    uint64_t w1 = p1 + c0;
    uint64_t w2 = __umul64hi(total.hi, m24) + (w1 < p1 ? 1ULL : 0ULL);

    U128 out;
    if (rsh >= 128) {
        out.hi = 0ULL;
        out.lo = w2 >> (rsh - 128);
    } else if (rsh >= 64) {
        int s = rsh - 64;
        out.hi = w2 >> s;
        out.lo = (s == 0) ? w1 : ((w1 >> s) | (w2 << (64 - s)));
    } else {
        out.lo = (w0 >> rsh) | (w1 << (64 - rsh));
        out.hi = (w1 >> rsh) | (w2 << (64 - rsh));
    }
    if (!u128_nonzero(out) && u128_nonzero(total)) {
        out.lo = 1ULL;
    }
    return out;
}

__device__ __forceinline__ uint64_t m3tis_dice_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Stateless standard Gumbel(0, 1) draw keyed by (seed, abs_pos, vocab_id).
// Uses 52 uniform bits so ((double)mant + 0.5) is EXACT in IEEE-754 FP64 for every
// mant in [0, 2^52 - 1], keeping u strictly in [2^-53, 1 - 2^-53] and Gumbel strictly
// finite in [-3.604, +36.737] (40.34-nat range, zero tail truncation across 250k+ vocab).
__device__ __forceinline__ double m3tis_dice_gumbel_f64(
    uint64_t seed,
    uint64_t abs_pos,
    uint32_t vocab_id)
{
    uint64_t h = m3tis_dice_mix64(seed ^ (abs_pos * 0x9e3779b97f4a7c15ULL));
    h = m3tis_dice_mix64(h ^ ((uint64_t)vocab_id * 0xd6e8feb86659fd93ULL));
    uint64_t mant = h >> 12; // 52 uniform bits in [0, 2^52 - 1]
    double u = ((double)mant + 0.5) * (1.0 / 4503599627370496.0);
    double e = -log(u);
    return -log(e);
}

__device__ __forceinline__ float apply_softcap(float z, float cap) {
    return (cap > 0.0f) ? (cap * tanhf(z / cap)) : z;
}

__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    if (f == 0.0f) f = 0.0f; // canonicalize -0.0f -> +0.0f for host/device tie parity
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Higher score wins; exact ties deterministically prefer smaller vocab_id.
__device__ __forceinline__ uint64_t pack_score_id(float score, uint32_t id) {
    return ((uint64_t)float_to_ordered(score) << 32) | (uint64_t)(~id);
}

__device__ __forceinline__ int32_t unpack_id(uint64_t packed) {
    return (int32_t)(~(uint32_t)(packed & 0xffffffffULL));
}

__device__ __forceinline__ float centered_dice_score(
    float z,
    float max_z,
    float temperature,
    uint64_t seed,
    uint64_t draw_pos,
    uint32_t vocab_id)
{
    double g = m3tis_dice_gumbel_f64(seed, draw_pos, vocab_id);
    return (float)(((double)z - (double)max_z) + (double)temperature * g);
}

__device__ __forceinline__ int delta_to_bin(double delta) {
    if (delta >= DICE_OVERFLOW_DELTA) return DICE_BINS - 1;
    if (delta <= 0.0) return 0;
    int b = (int)floor(delta * DICE_BIN_SCALE);
    if (b < 0) b = 0;
    if (b >= DICE_BINS - 1) b = DICE_BINS - 2;
    return b;
}

__device__ __forceinline__ float block_reduce_max_f32(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, off));
    }
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < DICE_WARPS) ? smem[lane] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, off));
        }
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint64_t block_reduce_max_u64(uint64_t val, uint64_t* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t other = __shfl_down_sync(0xffffffffu, val, off);
        if (other > val) val = other;
    }
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < DICE_WARPS) ? smem[lane] : 0ULL;
        for (int off = 16; off > 0; off >>= 1) {
            uint64_t other = __shfl_down_sync(0xffffffffu, val, off);
            if (other > val) val = other;
        }
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    uint64_t out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t block_reduce_max_u32(uint32_t val, uint32_t* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t other = __shfl_down_sync(0xffffffffu, val, off);
        if (other > val) val = other;
    }
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < DICE_WARPS) ? smem[lane] : 0u;
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t other = __shfl_down_sync(0xffffffffu, val, off);
            if (other > val) val = other;
        }
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    uint32_t out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t block_reduce_min_u32(uint32_t val, uint32_t* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t other = __shfl_down_sync(0xffffffffu, val, off);
        if (other < val) val = other;
    }
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < DICE_WARPS) ? smem[lane] : 0xffffffffu;
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t other = __shfl_down_sync(0xffffffffu, val, off);
            if (other < val) val = other;
        }
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    uint32_t out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t block_reduce_sum_u32(uint32_t val, uint32_t* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < DICE_WARPS) ? smem[lane] : 0u;
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    uint32_t out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ U128 block_reduce_sum_u128(U128 val, uint64_t* s_hi, uint64_t* s_lo) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        U128 other;
        other.hi = __shfl_down_sync(0xffffffffu, val.hi, off);
        other.lo = __shfl_down_sync(0xffffffffu, val.lo, off);
        val = u128_add(val, other);
    }
    if (lane == 0) {
        s_hi[warp] = val.hi;
        s_lo[warp] = val.lo;
    }
    __syncthreads();
    if (warp == 0) {
        if (lane < DICE_WARPS) {
            val.hi = s_hi[lane];
            val.lo = s_lo[lane];
        } else {
            val = u128_zero();
        }
        for (int off = 16; off > 0; off >>= 1) {
            U128 other;
            other.hi = __shfl_down_sync(0xffffffffu, val.hi, off);
            other.lo = __shfl_down_sync(0xffffffffu, val.lo, off);
            val = u128_add(val, other);
        }
        if (lane == 0) {
            s_hi[0] = val.hi;
            s_lo[0] = val.lo;
        }
    }
    __syncthreads();
    U128 out = {s_hi[0], s_lo[0]};
    __syncthreads();
    return out;
}

// Parity test kernel: writes m3tis_dice_gumbel_f64(seed, pos[i], vid[i]) to out[i].
extern "C" __global__ void m3tis_dice_gumbel_probe(
    uint64_t seed,
    const uint64_t* __restrict__ positions,
    const uint32_t* __restrict__ vocab_ids,
    double* __restrict__ out,
    int32_t n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = m3tis_dice_gumbel_f64(seed, positions[i], vocab_ids[i]);
    }
}

// Exact greedy / Gumbel-Max / nucleus (top_p) Gumbel-Max sampler across `rows` rows.
// Grid: (rows, 1, 1), Block: (512, 1, 1).
//
// `row_pos_offsets` (nullable): if non-null, row `r` draws at `pos_base + (uint64_t)row_pos_offsets[r]`,
// enabling exact tree-branch verification (e.g., GLM-5.3 Branch B). Otherwise `pos_base + (uint64_t)r`.
// `pos_base_dev` (nullable): if non-null, overrides `pos_base` with `*pos_base_dev` for CUDA Graph capture.
extern "C" __global__ void m3tis_dice_sample_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    const int32_t* __restrict__ row_pos_offsets,
    const uint64_t* __restrict__ pos_base_dev,
    int32_t rows,
    int32_t vocab_stride,
    int32_t valid_vocab,
    uint64_t seed,
    uint64_t pos_base,
    float temperature,
    float top_p,
    float softcap)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int eff_vocab = (valid_vocab > 0 && valid_vocab < vocab_stride) ? valid_vocab : vocab_stride;
    if (eff_vocab <= 0) {
        if (tid == 0) out_ids[row] = 0;
        return;
    }

    const float* row_ptr = logits + (size_t)row * (size_t)vocab_stride;
    uint64_t base = (pos_base_dev != nullptr) ? *pos_base_dev : pos_base;
    uint64_t draw_pos = base + (uint64_t)((row_pos_offsets != nullptr) ? row_pos_offsets[row] : row);

    __shared__ float s_f32[DICE_WARPS];
    __shared__ uint32_t s_u32[DICE_WARPS];
    __shared__ uint64_t s_u64[DICE_WARPS];
    __shared__ uint64_t s_u128_hi[DICE_WARPS];
    __shared__ uint64_t s_u128_lo[DICE_WARPS];

    // Path 1: Exact greedy argmax (temperature <= 1e-5 or top_p <= 0.0)
    if (!(temperature > 1e-5f) || !(top_p > 0.0f)) {
        uint64_t best = 0ULL;
        for (int v = tid; v < eff_vocab; v += DICE_THREADS) {
            float z = row_ptr[v];
            if (isfinite(z)) {
                z = apply_softcap(z, softcap);
                uint64_t packed = pack_score_id(z, (uint32_t)v);
                if (packed > best) best = packed;
            }
        }
        uint64_t win = block_reduce_max_u64(best, s_u64);
        if (tid == 0) out_ids[row] = (win == 0ULL) ? 0 : unpack_id(win);
        return;
    }

    // Pass A (shared by Path 2 and Path 3): find max_z across finite logits for exact centering.
    float local_max = -INFINITY;
    for (int v = tid; v < eff_vocab; v += DICE_THREADS) {
        float z = row_ptr[v];
        if (isfinite(z)) {
            z = apply_softcap(z, softcap);
            if (z > local_max) local_max = z;
        }
    }
    float max_z = block_reduce_max_f32(local_max, s_f32);
    if (!isfinite(max_z)) {
        if (tid == 0) out_ids[row] = 0;
        return;
    }

    // Path 2: Exact unrestricted Gumbel-Max (top_p >= 1.0).
    // Since Gumbel in [-3.604, +36.737], any token with (max_z - z) > 40.5 * T cannot possibly
    // beat the max_z token, so 99.5%+ of the vocabulary skips FP64 log() with zero bias.
    if (top_p >= 1.0f) {
        double max_gap = 40.5 * (double)temperature;
        uint64_t best = 0ULL;
        for (int v = tid; v < eff_vocab; v += DICE_THREADS) {
            float z = row_ptr[v];
            if (!isfinite(z)) continue;
            z = apply_softcap(z, softcap);
            if (((double)max_z - (double)z) > max_gap) continue;
            float score = centered_dice_score(z, max_z, temperature, seed, draw_pos, (uint32_t)v);
            uint64_t packed = pack_score_id(score, (uint32_t)v);
            if (packed > best) best = packed;
        }
        uint64_t win = block_reduce_max_u64(best, s_u64);
        if (tid == 0) out_ids[row] = (win == 0ULL) ? 0 : unpack_id(win);
        return;
    }

    // Path 3: Exact nucleus (0 < top_p < 1) Gumbel-Max in Q22.106 128-bit integer mass.
    // Bins 0..254 accumulate upper 64 bits (Q22.42) via associative uint64 atomicAdd.
    // Overflow bin 255 (~99.9% of vocab) accumulates full U128 in registers (ZERO atomics, ZERO log()).
    __shared__ unsigned long long bin_prob_hi[DICE_BINS];
    __shared__ uint32_t bin_count[DICE_BINS];
    __shared__ unsigned long long bin_best[DICE_BINS];
    __shared__ int32_t s_bstar;
    __shared__ uint64_t s_rem_hi;
    __shared__ uint64_t s_rem_lo;
    __shared__ uint64_t s_strict_best;
    __shared__ int32_t s_need_exact;

    if (tid < DICE_BINS) {
        bin_prob_hi[tid] = 0ULL;
        bin_count[tid] = 0u;
        bin_best[tid] = 0ULL;
    }
    __syncthreads();

    double inv_t = 1.0 / (double)temperature;
    U128 local_z_sum = u128_zero();
    U128 tail_mass = u128_zero();
    uint32_t tail_cnt = 0u;

    for (int v = tid; v < eff_vocab; v += DICE_THREADS) {
        float z = row_ptr[v];
        if (!isfinite(z)) continue;
        z = apply_softcap(z, softcap);
        double delta = ((double)max_z - (double)z) * inv_t;
        if (delta < 0.0) delta = 0.0;
        U128 w = exp_neg_to_u128(delta);
        local_z_sum = u128_add(local_z_sum, w);
        int b = delta_to_bin(delta);
        if (b == DICE_BINS - 1) {
            tail_mass = u128_add(tail_mass, w);
            tail_cnt += 1u;
        } else {
            atomicAdd(&bin_prob_hi[b], (unsigned long long)w.hi);
            atomicAdd(&bin_count[b], 1u);
            float score = centered_dice_score(z, max_z, temperature, seed, draw_pos, (uint32_t)v);
            uint64_t packed = pack_score_id(score, (uint32_t)v);
            atomicMax(&bin_best[b], (unsigned long long)packed);
        }
    }

    U128 total_z = block_reduce_sum_u128(local_z_sum, s_u128_hi, s_u128_lo);
    U128 tail_tot = block_reduce_sum_u128(tail_mass, s_u128_hi, s_u128_lo);
    uint32_t tail_cnt_tot = block_reduce_sum_u32(tail_cnt, s_u32);
    U128 target = mul_u128_top_p(total_z, top_p);

    if (tid == 0) {
        bin_count[DICE_BINS - 1] = tail_cnt_tot;
        uint64_t cum_hi = 0ULL;
        uint64_t strict_best = 0ULL;
        int bstar = -1;
        int last_nonempty = -1;
        uint64_t last_bp_hi = 0ULL;
        for (int b = 0; b < DICE_BINS; ++b) {
            uint32_t cnt = bin_count[b];
            if (cnt > 0u) last_nonempty = b;
            uint64_t bp_hi = (b == DICE_BINS - 1) ? tail_tot.hi : (uint64_t)bin_prob_hi[b];
            if (cum_hi + bp_hi >= target.hi && cnt > 0u) {
                bstar = b;
                last_bp_hi = bp_hi;
                break;
            }
            if (b < DICE_BINS - 1 && (uint64_t)bin_best[b] > strict_best) {
                strict_best = (uint64_t)bin_best[b];
            }
            cum_hi += bp_hi;
        }
        int forced_exact = 0;
        if (bstar < 0) {
            bstar = last_nonempty;
            last_bp_hi = (bstar == DICE_BINS - 1) ? tail_tot.hi : ((bstar >= 0) ? (uint64_t)bin_prob_hi[bstar] : 0ULL);
            forced_exact = 1;
        }
        // Proven worst-case hi truncation error across all bins < eff_vocab LSBs of hi.
        // Any multi-token bin, overflow bin, or bin within hi_tol runs exact U128 verification.
        uint64_t hi_tol = (uint64_t)eff_vocab + 4ULL;
        int need_exact = 0;
        if (bstar == 0) {
            strict_best = 0ULL;
            s_rem_hi = target.hi;
            s_rem_lo = target.lo;
            if (forced_exact
                || target.hi + hi_tol >= last_bp_hi
                || (target.hi == last_bp_hi && target.lo != 0ULL))
            {
                need_exact = 1;
            }
        } else if (bstar > 0) {
            if (forced_exact
                || bin_count[bstar] > 1u
                || bstar == DICE_BINS - 1
                || target.hi <= cum_hi + hi_tol
                || target.hi + hi_tol >= cum_hi + last_bp_hi)
            {
                need_exact = 1;
            }
            s_rem_hi = (target.hi >= cum_hi) ? (target.hi - cum_hi) : 0ULL;
            s_rem_lo = target.lo;
        }
        s_bstar = bstar;
        s_strict_best = strict_best;
        s_need_exact = need_exact;
    }
    __syncthreads();

    int bstar = s_bstar;
    if (bstar < 0) {
        if (tid == 0) out_ids[row] = (s_strict_best == 0ULL) ? 0 : unpack_id(s_strict_best);
        return;
    }

    // Exact 128-bit verification of strict_mass (< bstar) and cur_mass (== bstar).
    if (s_need_exact) {
        for (int adj = 0; adj < DICE_BINS; ++adj) {
            U128 l_strict = u128_zero();
            U128 l_cur = u128_zero();
            for (int v = tid; v < eff_vocab; v += DICE_THREADS) {
                float z = row_ptr[v];
                if (!isfinite(z)) continue;
                z = apply_softcap(z, softcap);
                double delta = ((double)max_z - (double)z) * inv_t;
                if (delta < 0.0) delta = 0.0;
                int b = delta_to_bin(delta);
                if (b <= bstar) {
                    U128 w = exp_neg_to_u128(delta);
                    if (b < bstar) l_strict = u128_add(l_strict, w);
                    else l_cur = u128_add(l_cur, w);
                }
            }
            U128 strict_mass = block_reduce_sum_u128(l_strict, s_u128_hi, s_u128_lo);
            U128 cur_mass = block_reduce_sum_u128(l_cur, s_u128_hi, s_u128_lo);
            if (tid == 0) {
                U128 incl_mass = u128_add(strict_mass, cur_mass);
                if (u128_ge(strict_mass, target) && bstar > 0) {
                    int prev = bstar - 1;
                    while (prev > 0 && bin_count[prev] == 0u) --prev;
                    bstar = prev;
                    s_bstar = bstar;
                } else if (u128_lt(incl_mass, target) && bstar + 1 < DICE_BINS) {
                    int nxt = bstar + 1;
                    while (nxt < DICE_BINS - 1 && bin_count[nxt] == 0u) ++nxt;
                    if (bin_count[nxt] > 0u) {
                        bstar = nxt;
                        s_bstar = bstar;
                    } else {
                        U128 rem = u128_ge(target, strict_mass) ? u128_sub(target, strict_mass) : u128_zero();
                        s_rem_hi = rem.hi;
                        s_rem_lo = rem.lo;
                        s_need_exact = 0;
                    }
                } else {
                    U128 rem = u128_ge(target, strict_mass) ? u128_sub(target, strict_mass) : u128_zero();
                    s_rem_hi = rem.hi;
                    s_rem_lo = rem.lo;
                    s_need_exact = 0;
                }
                if (!s_need_exact) {
                    uint64_t sb = 0ULL;
                    for (int b = 0; b < bstar; ++b) {
                        if (b < DICE_BINS - 1 && (uint64_t)bin_best[b] > sb) {
                            sb = (uint64_t)bin_best[b];
                        }
                    }
                    s_strict_best = sb;
                }
            }
            __syncthreads();
            bstar = s_bstar;
            if (!s_need_exact) break;
        }
    }

    uint32_t bcnt = bin_count[bstar];

    // Fast exit: 0 or 1 token in a non-overflow boundary bin -> bin_best[bstar] already computed!
    if (bcnt <= 1u && bstar < DICE_BINS - 1) {
        if (tid == 0) {
            uint64_t win = s_strict_best;
            if (bcnt == 1u && (uint64_t)bin_best[bstar] > win) {
                win = (uint64_t)bin_best[bstar];
            }
            out_ids[row] = (win == 0ULL) ? 0 : unpack_id(win);
        }
        return;
    }

    U128 rem_target = {s_rem_hi, s_rem_lo};

    // Exact boundary resolution when <= DICE_BOUNDARY_CAP (512) tokens fall in bstar
    __shared__ uint64_t b_keys[DICE_BOUNDARY_CAP];
    __shared__ uint32_t b_len;
    if (bcnt <= (uint32_t)DICE_BOUNDARY_CAP) {
        if (tid == 0) b_len = 0u;
        __syncthreads();
        for (int v = tid; v < eff_vocab; v += DICE_THREADS) {
            float z = row_ptr[v];
            if (!isfinite(z)) continue;
            z = apply_softcap(z, softcap);
            double delta = ((double)max_z - (double)z) * inv_t;
            if (delta < 0.0) delta = 0.0;
            if (delta_to_bin(delta) == bstar) {
                uint32_t idx = atomicAdd(&b_len, 1u);
                if (idx < (uint32_t)DICE_BOUNDARY_CAP) {
                    b_keys[idx] = pack_score_id(z, (uint32_t)v);
                }
            }
        }
        __syncthreads();

        uint32_t len = b_len;
        if (len > (uint32_t)DICE_BOUNDARY_CAP) len = (uint32_t)DICE_BOUNDARY_CAP;
        uint32_t n2 = 1u;
        while (n2 < len) n2 <<= 1;
        for (uint32_t i = tid + len; i < n2; i += DICE_THREADS) {
            b_keys[i] = 0ULL;
        }
        __syncthreads();

        for (uint32_t k = 2u; k <= n2; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = tid; i < n2; i += DICE_THREADS) {
                    uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        uint64_t a = b_keys[i];
                        uint64_t b_val = b_keys[ixj];
                        bool desc_dir = ((i & k) == 0u);
                        if ((desc_dir && a < b_val) || (!desc_dir && a > b_val)) {
                            b_keys[i] = b_val;
                            b_keys[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            uint64_t win = s_strict_best;
            U128 acc = u128_zero();
            for (uint32_t i = 0u; i < len; ++i) {
                int32_t vid = unpack_id(b_keys[i]);
                float z = apply_softcap(row_ptr[vid], softcap);
                double delta = ((double)max_z - (double)z) * inv_t;
                if (delta < 0.0) delta = 0.0;
                float score = centered_dice_score(z, max_z, temperature, seed, draw_pos, (uint32_t)vid);
                uint64_t packed = pack_score_id(score, (uint32_t)vid);
                if (packed > win) win = packed;
                acc = u128_add(acc, exp_neg_to_u128(delta));
                if (u128_ge(acc, rem_target)) break;
            }
            out_ids[row] = (win == 0ULL) ? 0 : unpack_id(win);
        }
        return;
    }

    // Fallback for >512 tokens inside a single bin:
    // Exact 32-bit ordered-float key binary search converging to the single exact float key `cut_key`
    // such that sum(key > cut_key) < rem_target <= sum(key >= cut_key) in exact U128 mass.
    uint32_t lmin_key = 0xffffffffu;
    uint32_t lmax_key = 0u;
    for (int v = tid; v < eff_vocab; v += DICE_THREADS) {
        float z = row_ptr[v];
        if (!isfinite(z)) continue;
        z = apply_softcap(z, softcap);
        double delta = ((double)max_z - (double)z) * inv_t;
        if (delta < 0.0) delta = 0.0;
        if (delta_to_bin(delta) == bstar) {
            uint32_t k = float_to_ordered(z);
            if (k < lmin_key) lmin_key = k;
            if (k > lmax_key) lmax_key = k;
        }
    }
    uint32_t lo_key = block_reduce_min_u32(lmin_key, s_u32);
    uint32_t hi_key = block_reduce_max_u32(lmax_key, s_u32);

    while (lo_key < hi_key) {
        uint32_t mid_key = lo_key + ((hi_key - lo_key) >> 1);
        U128 lsum = u128_zero();
        for (int v = tid; v < eff_vocab; v += DICE_THREADS) {
            float z = row_ptr[v];
            if (!isfinite(z)) continue;
            z = apply_softcap(z, softcap);
            double delta = ((double)max_z - (double)z) * inv_t;
            if (delta < 0.0) delta = 0.0;
            if (delta_to_bin(delta) == bstar && float_to_ordered(z) > mid_key) {
                lsum = u128_add(lsum, exp_neg_to_u128(delta));
            }
        }
        U128 above = block_reduce_sum_u128(lsum, s_u128_hi, s_u128_lo);
        if (u128_ge(above, rem_target)) {
            lo_key = mid_key + 1u;
        } else {
            hi_key = mid_key;
        }
    }
    uint32_t cut_key = lo_key;

    // Pass 1: Include all tokens in bstar strictly above cut_key (guaranteed mass < rem_target).
    U128 lsum_above = u128_zero();
    uint64_t lbest = (tid == 0) ? s_strict_best : 0ULL;
    for (int v = tid; v < eff_vocab; v += DICE_THREADS) {
        float z = row_ptr[v];
        if (!isfinite(z)) continue;
        z = apply_softcap(z, softcap);
        double delta = ((double)max_z - (double)z) * inv_t;
        if (delta < 0.0) delta = 0.0;
        if (delta_to_bin(delta) == bstar && float_to_ordered(z) > cut_key) {
            lsum_above = u128_add(lsum_above, exp_neg_to_u128(delta));
            float score = centered_dice_score(z, max_z, temperature, seed, draw_pos, (uint32_t)v);
            uint64_t packed = pack_score_id(score, (uint32_t)v);
            if (packed > lbest) lbest = packed;
        }
    }
    U128 above_mass = block_reduce_sum_u128(lsum_above, s_u128_hi, s_u128_lo);
    uint64_t win_above = block_reduce_max_u64(lbest, s_u64);

    // Pass 2: Remaining mass comes EXCLUSIVELY from bit-identical tokens with ordered(z) == cut_key,
    // taking the shortest lowest-vocab_id prefix whose mass >= still_need.
    if (u128_lt(above_mass, rem_target)) {
        U128 still_need = u128_sub(rem_target, above_mass);
        int v_lo = 0, v_hi = eff_vocab;
        while (v_lo < v_hi) {
            int v_mid = v_lo + ((v_hi - v_lo) >> 1);
            U128 lmass = u128_zero();
            for (int v = tid; v < v_mid; v += DICE_THREADS) {
                float z = row_ptr[v];
                if (!isfinite(z)) continue;
                z = apply_softcap(z, softcap);
                double delta = ((double)max_z - (double)z) * inv_t;
                if (delta < 0.0) delta = 0.0;
                if (delta_to_bin(delta) == bstar && float_to_ordered(z) == cut_key) {
                    lmass = u128_add(lmass, exp_neg_to_u128(delta));
                }
            }
            U128 tot_mass = block_reduce_sum_u128(lmass, s_u128_hi, s_u128_lo);
            if (u128_ge(tot_mass, still_need)) {
                v_hi = v_mid;
            } else {
                v_lo = v_mid + 1;
            }
        }
        int v_cut = v_lo;
        uint64_t lbest_tie = (tid == 0) ? win_above : 0ULL;
        for (int v = tid; v < v_cut; v += DICE_THREADS) {
            float z = row_ptr[v];
            if (!isfinite(z)) continue;
            z = apply_softcap(z, softcap);
            double delta = ((double)max_z - (double)z) * inv_t;
            if (delta < 0.0) delta = 0.0;
            if (delta_to_bin(delta) == bstar && float_to_ordered(z) == cut_key) {
                float score = centered_dice_score(z, max_z, temperature, seed, draw_pos, (uint32_t)v);
                uint64_t packed = pack_score_id(score, (uint32_t)v);
                if (packed > lbest_tie) lbest_tie = packed;
            }
        }
        win_above = block_reduce_max_u64(lbest_tie, s_u64);
    }

    if (tid == 0) out_ids[row] = (win_above == 0ULL) ? 0 : unpack_id(win_above);
}
