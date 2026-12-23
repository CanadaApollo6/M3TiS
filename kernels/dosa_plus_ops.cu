// DoSA++ for sm_86. All launch shapes are independent of device positions.
#include "dsa_tc.cuh"
#include <cub/block/block_radix_sort.cuh>

using dsa_tc::bf;
constexpr int probes = 512, samples = 4096, bins = 512, capacity = 16384;
constexpr int short_history = 1, degenerate = 2, overflow = 4, underfilled = 8;
enum Kind { Ernie, DeepSeek, Glm };

struct Probe {
    float score;
    unsigned active[2];
};
struct alignas(16) Group {
    int count, flags, visible[4];
    float theta[4];
    int ids[capacity];
    Probe probe[4][probes];
    alignas(16) bf fold[4][128];
};
static_assert(sizeof(Group) == 91184);

// Mirrors Launch in dosa_plus.rs. A chunk keeps absolute GLM row offsets for
// ctrl and branch positions, but all other tensors start at the chunk.
struct Launch {
    const bf *q, *keys, *prefix;
    const void *w;
    const int *pos, *ctrl;
    float *scores;
    int *out, *lens;
    Group *groups;
    int kind, rows, heads, width, topk, stride, ratio, split, ring;
    int start, offset, trunk, branch, min_keys, target, recent, sinks;
    float qscale, wscale;

    __device__ int base() const { return ctrl ? ctrl[0] : start; }
    __device__ int fork() const { return base() + (ctrl ? ctrl[1] : trunk); }
    __device__ int branch_start() const { return ctrl ? ctrl[2] : branch; }
    __device__ bool second(int r) const { return branch_start() > 0 && offset + r >= branch_start(); }
    __device__ int length(int r) const {
        return kind == Glm ? (second(r) ? fork() : base() + offset + r + 1)
                           : min(max(pos[r], -1), width - 1) + 1;
    }
    __device__ int history(int r) const {
        if (kind == Glm)
            return min(width, length(r) / 4);
        if (kind == Ernie)
            return max(0, length(r) - (stride - topk));
        return pos[r] < 0 ? 0 : int(min((unsigned(pos[r]) + 1) / unsigned(ratio), unsigned(width)));
    }
    __device__ const bf *key(int j) const {
        if (kind == Glm)
            return keys + size_t(j % ring) * 128;
        return dsa_tc::key(prefix, keys, split, j);
    }
    __device__ float weight(int r, int h) const {
        int i = r * heads + h;
        return kind == Ernie ? static_cast<const float *>(w)[i]
                             : float(static_cast<const bf *>(w)[i]) * wscale;
    }
};
static_assert(sizeof(Launch) == 160 && offsetof(Launch, kind) == 80 && offsetof(Launch, qscale) == 148);
#define KERNEL extern "C" __global__ void

KERNEL dosa_init(Launch a) {
    int g = blockIdx.x;
    Group &s = a.groups[g];
    if (threadIdx.x == 0) {
        s.count = 0;
        s.flags = 0;
        for (int dr = 0; dr < 4 && g * 4 + dr < a.rows; ++dr) {
            s.visible[dr] = 0;
            int n = a.history(g * 4 + dr);
            if (n < a.min_keys || n <= a.topk)
                s.flags = short_history;
        }
    }
}

// Choose one point per stratum. A fixed midpoint can repeatedly sample
// the same residue in periodic, clustered keys.
static __device__ int sample_key(int i, int n, int m, int row) {
    int lo = int(int64_t(i) * n / m), hi = int(int64_t(i + 1) * n / m);
    unsigned phase = unsigned(i) * 0x9e3779b9u + unsigned(row) * 0x6a09e667u;
    return lo + __umulhi(phase, unsigned(hi - lo));
}

// One warp per probe. Store only the score and two activation bitmaps.
KERNEL dosa_probe(Launch a) {
    const int r = blockIdx.x, dr = r % 4, lane = threadIdx.x & 31;
    Group &s = a.groups[r / 4];
    if (s.flags)
        return;
    int n = a.history(r), p = blockIdx.y * 8 + threadIdx.x / 32;
    int j = sample_key(p, n, probes, dr);
    if (dr >= 2) {
        int tail = min(n / 2, 4096), span = p & 1 ? tail : n - tail;
        j = (p & 1 ? n - tail : 0) + sample_key(p / 2, span, probes / 2, dr);
    }
    const bf *k = a.key(j);
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        x[i] = float(k[32 * i + lane]);
    Probe v = {};
    for (int h = 0; h < a.heads; ++h) {
        const bf *q = a.q + (r * a.heads + h) * 128;
        float dot = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dot += float(q[32 * i + lane]) * x[i];
#pragma unroll
        for (int d = 16; d; d >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, d);
        if (dot > 0) {
            if (h < 32)
                v.active[0] |= 1u << h;
            else
                v.active[1] |= 1u << (h - 32);
            v.score += a.weight(r, h) * (a.qscale * dot);
        }
    }
    if (!lane)
        s.probe[dr][p] = v;
}

static __device__ uint64_t rank_key(float x, int j) {
    unsigned u = x == 0 ? 0 : __float_as_uint(x);
    unsigned ord = u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
    return (uint64_t(ord) << 32) | ~unsigned(j);
}

// Sixteen lanes cover one 128-element key. Calibration and scan use the same
// summation order, including at the cutoff.
static __device__ __forceinline__ float dot16(uint4 key, const bf *q) {
    uint4 v = dsa_tc::load8(q + (threadIdx.x & 15) * 8);
    float z = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        z += float(reinterpret_cast<bf *>(&key)[i]) * float(reinterpret_cast<bf *>(&v)[i]);
#pragma unroll
    for (int i = 8; i; i >>= 1)
        z += __shfl_xor_sync(0xffffffff, z, i, 16);
    return z;
}

KERNEL dosa_fold_and_calibrate(Launch a) {
    int r = blockIdx.x, dr = r % 4, t = threadIdx.x;
    Group &s = a.groups[r / 4];
    // Other CTAs in this group may set degenerate during this launch.
    if (atomicAdd(&s.flags, 0) & short_history)
        return;
    const Probe *p = s.probe[dr];
    using Sort = cub::BlockRadixSort<uint64_t, 256, 2>;
    __shared__ typename Sort::TempStorage temp;
    __shared__ int tail[11], hist[bins];
    __shared__ float coef[64], reduced[256], vals[samples], lo, hi;
    uint64_t pair[2];
    for (int i = 0; i < 2; ++i)
        pair[i] = rank_key(p[t * 2 + i].score, t * 2 + i);
    Sort(temp).SortDescending(pair);
    for (int i = 0; i < 2; ++i)
        if (2 * t + i < 11)
            tail[2 * t + i] = int(~unsigned(pair[i]));
    __syncthreads();
    if (t < a.heads) {
        int count = 0;
        for (int i = 0; i < 11; ++i)
            count += (p[tail[i]].active[t / 32] >> (t % 32)) & 1;
        coef[t] = a.weight(r, t) * (count / 11.f);
    }
    __syncthreads();
    float x = 0;
    if (t < 128)
        for (int h = 0; h < a.heads; ++h)
            x += coef[h] * float(a.q[(r * a.heads + h) * 128 + t]);
    reduced[t] = fabsf(x);
    __syncthreads();
    for (int d = 64; d; d >>= 1) {
        if (t < d)
            reduced[t] = fmaxf(reduced[t], reduced[t + d]);
        __syncthreads();
    }
    float norm = reduced[0];
    if (!(norm > 0) || !isfinite(norm) || (p[tail[0]].score == 0 && p[tail[10]].score == 0)) {
        if (!t)
            atomicOr(&s.flags, degenerate);
        return;
    }
    if (t < 128)
        s.fold[dr][t] = bf(x / norm);
    hist[t] = hist[t + 256] = 0;
    __syncthreads();
    int n = a.history(r), m = min(samples, n);
    float mn = CUDART_INF_F, mx = -CUDART_INF_F;
    for (int i = t / 16; i < ((m + 15) & ~15); i += 16) {
        int j = sample_key(i, n, m, dr);
        uint4 key = i < m ? dsa_tc::load8(a.key(j) + (t & 15) * 8) : uint4{};
        float z = dot16(key, s.fold[dr]);
        if (i < m) {
            if (!(t & 15))
                vals[i] = z;
            mn = fminf(mn, z);
            mx = fmaxf(mx, z);
        }
    }
    if (!(t & 15)) {
        reduced[t / 16] = mn;
        reduced[16 + t / 16] = mx;
    }
    __syncthreads();
    if (!t) {
        lo = reduced[0];
        hi = reduced[16];
        for (int i = 1; i < 16; ++i) {
            lo = fminf(lo, reduced[i]);
            hi = fmaxf(hi, reduced[16 + i]);
        }
    }
    __syncthreads();
    if (!(hi > lo) || !isfinite(hi - lo)) {
        if (!t)
            atomicOr(&s.flags, degenerate);
        return;
    }
    for (int i = t; i < m; i += 256) {
        int b = int((vals[i] - lo) / (hi - lo) * bins);
        atomicAdd(hist + min(max(b, 0), bins - 1), 1);
    }
    __syncthreads();
    if (!t) {
        int need = int((int64_t(a.target) * m + n - 1) / n);
        int b = bins - 1;
        while (b && need > hist[b])
            need -= hist[b--];
        s.theta[dr] = b ? lo + (hi - lo) * (b / float(bins)) : -CUDART_INF_F;
    }
}

KERNEL dosa_coarse_screen_q4(Launch a) {
    const int g = blockIdx.x, r0 = g * 4, nr = min(4, a.rows - r0);
    Group &s = a.groups[g];
    if (s.flags)
        return;
    unsigned tile = (blockIdx.z * gridDim.y + blockIdx.y) * 16;
    if (tile >= unsigned(a.width))
        return;
    int j = int(tile) + threadIdx.x / 16;
    int last = 0;
    for (int dr = 0; dr < nr; ++dr)
        last = max(last, a.history(r0 + dr));
    if ((j & ~1) >= last)
        return;
    uint4 key = j < last ? dsa_tc::load8(a.key(j) + (threadIdx.x & 15) * 8) : uint4{};
    bool keep = false;
    for (int dr = 0; dr < nr; ++dr) {
        int n = a.history(r0 + dr);
        float z = dot16(key, s.fold[dr]);
        keep |= j < n && (j < a.sinks || j >= n - a.recent || z >= s.theta[dr]);
    }
    // Exactly one producer per absolute key. Atomic arrival order is never
    // used as a tiebreaker.
    if (keep && !(threadIdx.x & 15)) {
        int slot = atomicAdd(&s.count, 1);
        if (slot < capacity)
            s.ids[slot] = j;
        for (int dr = 0; dr < nr; ++dr)
            if (j < a.history(r0 + dr))
                atomicAdd(s.visible + dr, 1);
    }
}

KERNEL dosa_finish_union(Launch a) {
    int g = blockIdx.x;
    Group &s = a.groups[g];
    if (!threadIdx.x && !s.flags) {
        if (s.count > capacity)
            s.flags |= overflow;
        for (int dr = 0; dr < 4 && 4 * g + dr < a.rows; ++dr)
            if (s.visible[dr] < a.topk)
                s.flags |= underfilled;
        s.count = min(s.count, capacity);
    }
}

KERNEL dosa_shared_rerank_q4(Launch a) {
    const Group &s = a.groups[blockIdx.x];
    const int *ids = s.flags ? nullptr : s.ids;
    int limit = ids ? s.count : a.width;
    if (a.kind == Glm)
        dsa_tc::glm(a.q, static_cast<const bf *>(a.w), a.keys, a.scores, a.base() + a.offset, a.width,
                    a.ring, a.qscale, a.wscale, a.rows, ids, limit);
    else if (a.kind == Ernie)
        dsa_tc::index<true>(a.q, a.keys, a.w, nullptr, a.pos, nullptr, a.scores, 64, a.width, 1, a.rows,
                            a.topk, a.stride - a.topk, a.prefix, a.split, ids, limit);
    else
        dsa_tc::index<false>(a.q, a.keys, a.w, nullptr, a.pos, nullptr, a.scores, a.heads, a.width,
                             a.ratio, a.rows, 0, 0, nullptr, 0, ids, limit);
}

static __device__ uint64_t candidate(const Launch &a, const Group &s, int r, int i, int n) {
    int j = s.flags ? i : s.ids[i];
    if (j >= n)
        return 0;
    float v = a.scores[size_t(r) * a.width + i];
    if (a.kind == DeepSeek && (isnan(v) || v == -CUDART_INF_F))
        return 0;
    return rank_key(v, j);
}

KERNEL dosa_select_topk(Launch a) {
    int r = blockIdx.x, t = threadIdx.x, n = a.history(r), k = a.topk;
    const Group &s = a.groups[r / 4];
    int *out = a.out + size_t(r) * a.stride;
    if (a.kind == Glm && a.length(r) / 4 <= k) {
        if (!t)
            a.lens[r] = 0;
        return;
    }
    if (a.kind == Ernie && n <= k) {
        if (!t)
            a.lens[r] = a.length(r);
        for (int i = t; i < a.stride; i += 256)
            out[i] = i < a.length(r) ? i : -1;
        return;
    }
    int count = s.flags ? n : s.count;
    __shared__ int hist[256], need, filled;
    __shared__ uint64_t cut, chosen[2048];
    if (!t) {
        need = k;
        filled = 0;
        cut = 0;
    }
    __syncthreads();
    uint64_t prefix = 0;
    if (count > k) {
        for (int shift = 56; shift >= 0; shift -= 8) {
            hist[t] = 0;
            __syncthreads();
            for (int i = t; i < count; i += 256) {
                uint64_t key = candidate(a, s, r, i, n);
                if ((key & prefix) == cut)
                    atomicAdd(hist + ((key >> shift) & 255), 1);
            }
            __syncthreads();
            if (!t) {
                for (int b = 255; b >= 0; --b) {
                    if (need <= hist[b]) {
                        cut |= uint64_t(b) << shift;
                        break;
                    }
                    need -= hist[b];
                }
            }
            prefix |= uint64_t(255) << shift;
            __syncthreads();
        }
    }
    for (int i = t; i < count; i += 256) {
        uint64_t key = candidate(a, s, r, i, n);
        if (key && key >= cut)
            chosen[atomicAdd(&filled, 1)] = a.kind == Ernie ? key : uint64_t(unsigned(key));
    }
    __syncthreads();
    // Descending ~j emits ascending positions for GLM and DeepSeek.
    uint64_t keys[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        keys[i] = 8 * t + i < filled ? chosen[8 * t + i] : 0;
    using Sort = cub::BlockRadixSort<uint64_t, 256, 8>;
    __shared__ typename Sort::TempStorage temp;
    Sort(temp).SortDescending(keys);
    for (int i = 0; i < 8 && t * 8 + i < k; ++i) {
        int j = int(~unsigned(keys[i]));
        if (a.kind == Glm) {
            for (int d = 0; d < 4; ++d)
                out[4 * (t * 8 + i) + d] = j * 4 + d;
        } else
            out[t * 8 + i] = j;
    }
    if (a.kind == Ernie) {
        for (int i = t; i < a.stride - k; i += 256)
            out[k + i] = n + i;
        if (!t)
            a.lens[r] = a.stride;
    } else if (a.kind == Glm && !t) {
        int end = a.length(r), len = k * 4;
        for (int j = end / 4 * 4; j < end && len < a.stride; ++j)
            out[len++] = j;
        if (a.second(r)) {
            for (int j = a.base() + a.branch_start(); j <= a.base() + a.offset + r && len < a.stride;
                 ++j)
                out[len++] = j;
        } else {
            for (int i = len; i < k * 4 + 3; ++i)
                out[i] = -1;
        }
        a.lens[r] = len;
    }
}
