extern "C++" {
#include "tiered_kv_common.cuh"
}

// Qwen4 sparse attention for one to eight rows (24 Q heads for qwen4_exp, 16 Q heads for qwen4_moe).
// Each query sees 512 blocks of four tokens and the partial final block. Round the score stride to four.
constexpr int q4_score_stride = 2052;

__device__ __forceinline__ int q4_visible_count(int length) {
    return min(length, 2048 + length % 4);
}

__device__ __forceinline__ int q4_cache_token(const int* blocks, int index, int length, int capacity) {
    int token = index;
    if (length / 4 > 512)
        token = index < 2048 ? blocks[index / 4] * 4 + index % 4 : length / 4 * 4 + index - 2048;
    return token < capacity ? token : token % capacity;
}

extern "C++" {
template<int NH_Q>
__device__ __forceinline__ void q4_sparse_dots_impl(
    const half* q, const half* k, const int* blocks, float* scores, int pos, int capacity, const int* position) {
    constexpr int H_PER_KV = NH_Q / 2;
    if (position) pos = *position;
    const int row = blockIdx.z, head = blockIdx.y, lane = threadIdx.x;
    const int index = blockIdx.x * 8 + threadIdx.y, length = pos + row + 1;
    if (index >= q4_visible_count(length)) return;
    const int token = q4_cache_token(blocks + row * 512, index, length, capacity);
    const uint4 query = reinterpret_cast<const uint4*>(q)[(row * NH_Q + head) * 32 + lane];
    const uint4 key = reinterpret_cast<const uint4*>(k)[(token * 2 + head / H_PER_KV) * 32 + lane];
    const half2* a = reinterpret_cast<const half2*>(&query);
    const half2* b = reinterpret_cast<const half2*>(&key);
    float dot = 0.f;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const float2 x = __half22float2(a[pair]), y = __half22float2(b[pair]);
        dot = fmaf(x.x * (1.f / 16), y.x, dot);
        dot = fmaf(x.y * (1.f / 16), y.y, dot);
    }
    dot = m3tis_q35::warp_sum(dot);
    if (!lane) scores[(row * NH_Q + head) * q4_score_stride + index] = dot;
}

// The online softmax maximum is a prefix maximum. Comparisons can run in
// parallel without changing either exponential for any visible token.
template<int NH_Q>
__device__ __forceinline__ void q4_sparse_coefficients_impl(
    const float* scores, float2* weights, int pos, const int* position) {
    if (position) pos = *position;
    const int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int count = q4_visible_count(pos + row + 1);
    const int base = (row * NH_Q + head) * q4_score_stride;
    constexpr int items = 9;
    float dots[items], maximum = -1e30f;
    #pragma unroll
    for (int j = 0; j < items; ++j) {
        int i = threadIdx.x * items + j;
        dots[j] = i < count ? scores[base + i] : -1e30f;
        maximum = fmaxf(maximum, dots[j]);
    }
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        float earlier = __shfl_up_sync(0xffffffffu, maximum, offset);
        if (lane >= offset) maximum = fmaxf(maximum, earlier);
    }
    __shared__ float warp_maxima[8];
    if (lane == 31) warp_maxima[warp] = maximum;
    __syncthreads();
    float prefix = __shfl_up_sync(0xffffffffu, maximum, 1);
    if (!lane) prefix = -1e30f;
    for (int i = 0; i < warp; ++i) prefix = fmaxf(prefix, warp_maxima[i]);
    #pragma unroll
    for (int j = 0; j < items; ++j) {
        int i = threadIdx.x * items + j;
        if (i < count) {
            float next = fmaxf(prefix, dots[j]);
            weights[base + i] = make_float2(__expf(prefix - next), __expf(dots[j] - next));
            prefix = next;
        }
    }
}

// Load independent values in groups, then update the denominator and each
// feature in the original order. A tree reduction would change the FP32 sums.
template<int NH_Q>
__device__ __forceinline__ void q4_sparse_weighted_impl(
    const float2* weights, const half* v, const half* gate, half* out,
    const int* blocks, int pos, int capacity, const int* position) {
    constexpr int H_PER_KV = NH_Q / 2;
    if (position) pos = *position;
    const int row = blockIdx.x, head = blockIdx.y, pair = threadIdx.x;
    const int length = pos + row + 1, count = q4_visible_count(length);
    weights += (row * NH_Q + head) * q4_score_stride;
    const half2* values = reinterpret_cast<const half2*>(v);
    float x = 0.f, y = 0.f, denominator = 0.f;
    constexpr int tile = 16;
    for (int start = 0; start < count; start += tile) {
        float2 w[tile];
        half2 value[tile];
        #pragma unroll
        for (int j = 0; j < tile; ++j) {
            int i = start + j;
            if (i < count) {
                int token = q4_cache_token(blocks + row * 512, i, length, capacity);
                value[j] = values[(token * 2 + head / H_PER_KV) * 128 + pair];
                w[j] = weights[i];
            }
        }
        #pragma unroll
        for (int j = 0; j < tile; ++j) {
            if (start + j < count) {
                float2 val = __half22float2(value[j]);
                denominator = denominator * w[j].x + w[j].y;
                x = fmaf(w[j].y, val.x, x * w[j].x);
                y = fmaf(w[j].y, val.y, y * w[j].x);
            }
        }
    }
    float inv = denominator > 0.f ? 1.f / denominator : 0.f;
    half2 g = reinterpret_cast<const half2*>(gate)[(row * NH_Q + head) * 256 + 128 + pair];
    reinterpret_cast<half2*>(out)[(row * NH_Q + head) * 128 + pair] =
        gate_attention(x * inv, y * inv, g, length / 4 > 512);
}
}

__global__ void m3tis_qwen4_sparse_dots(
    const half* q, const half* k, const int* blocks, float* scores, int pos, int capacity, const int* position) {
    q4_sparse_dots_impl<24>(q, k, blocks, scores, pos, capacity, position);
}
__global__ void m3tis_qwen4_sparse_dots_h16(
    const half* q, const half* k, const int* blocks, float* scores, int pos, int capacity, const int* position) {
    q4_sparse_dots_impl<16>(q, k, blocks, scores, pos, capacity, position);
}

__global__ void m3tis_qwen4_sparse_coefficients(const float* scores, float2* weights, int pos, const int* position) {
    q4_sparse_coefficients_impl<24>(scores, weights, pos, position);
}
__global__ void m3tis_qwen4_sparse_coefficients_h16(const float* scores, float2* weights, int pos, const int* position) {
    q4_sparse_coefficients_impl<16>(scores, weights, pos, position);
}

__global__ void m3tis_qwen4_sparse_weighted(
    const float2* weights, const half* v, const half* gate, half* out,
    const int* blocks, int pos, int capacity, const int* position) {
    q4_sparse_weighted_impl<24>(weights, v, gate, out, blocks, pos, capacity, position);
}
__global__ void m3tis_qwen4_sparse_weighted_h16(
    const float2* weights, const half* v, const half* gate, half* out,
    const int* blocks, int pos, int capacity, const int* position) {
    q4_sparse_weighted_impl<16>(weights, v, gate, out, blocks, pos, capacity, position);
}

// Eight lanes read successive tokens for the same feature pair. Shuffling their
// values across the warp exposes independent memory reads while each accumulator
// still visits every token in exactly the online-softmax order.
// Query heads share two KV heads. Read each selected value once into a
// feature-major tile, so the weighted sum can walk consecutive selected tokens.
__global__ void m3tis_qwen4_gather_values(const uint32_t* values, const int* blocks,
                                         uint32_t* gathered, int pos, int capacity, const int* position) {
    if (position) pos = *position;
    __shared__ uint32_t plane[32][33];
    const int lane = threadIdx.x, feature = blockIdx.x * 32 + lane;
    const int head = blockIdx.z, start = blockIdx.y * 32;
    const int length = pos + 1, count = q4_visible_count(length);
    for (int dy = threadIdx.y; dy < 32; dy += 8) {
        int i = start + dy;
        if (i < count) {
            int token = q4_cache_token(blocks, i, length, capacity);
            plane[dy][lane] = values[(token * 2 + head) * 128 + feature];
        }
    }
    __syncthreads();
    if (start + lane >= count) return;
    for (int dy = threadIdx.y; dy < 32; dy += 8) {
        int pair = blockIdx.x * 32 + dy;
        gathered[(head * 128 + pair) * 2080 + start + lane] = plane[lane][dy];
    }
}

extern "C++" {
// Consume eight selected tokens in their original order. When all eight
// retain the running maximum, the accumulator's rescaling is exactly one.
template<bool SameMaximum>
__device__ __forceinline__ void q4_accumulate_eight(unsigned bits, float2 factors, int remaining,
        int lane, float& denominator, float& x, float& y) {
    #pragma unroll
    for (int token = 0; token < 8; ++token) {
        const int source = token * 4 + lane % 4;
        const uint32_t packed = __shfl_sync(0xffffffffu, bits, source);
        const float2 value = __half22float2(*reinterpret_cast<const half2*>(&packed));
        const float b = __shfl_sync(0xffffffffu, factors.y, source);
        const float a = SameMaximum ? 1.f : __shfl_sync(0xffffffffu, factors.x, source);
        if (token < remaining) {
            denominator = denominator * a + b;
            x = fmaf(b, value.x, x * a);
            y = fmaf(b, value.y, y * a);
        }
    }
}
template<bool Gathered, int NH_Q>
__device__ __forceinline__ void q4_weighted_one(
    const float2* weights, const half* v, const half* gate, half* out,
    const int* blocks, int pos, int capacity, const int* position) {
    constexpr int H_PER_KV = NH_Q / 2;
    if (position) pos = *position;
    constexpr int token_lanes = 8, features = 4;
    const int lane = threadIdx.x % 32;
    const int pair = (blockIdx.x * 2 + threadIdx.x / 32) * features + lane % features;
    const int head = blockIdx.y, length = pos + 1, count = q4_visible_count(length);
    weights += head * q4_score_stride;
    const uint32_t* values = reinterpret_cast<const uint32_t*>(v);
    float x = 0.f, y = 0.f, denominator = 0.f;
    constexpr int loads = Gathered ? 4 : 2;
    for (int start = 0; start < count; start += loads * token_lanes) {
        uint32_t packed[loads];
        float2 factors[loads];
        #pragma unroll
        for (int j = 0; j < loads; ++j) {
            const int i = start + j * token_lanes + lane / features;
            if (i < count) {
                if constexpr (Gathered) {
                    packed[j] = values[((head / H_PER_KV) * 128 + pair) * 2080 + i];
                } else {
                    const int token = q4_cache_token(blocks, i, length, capacity);
                    packed[j] = values[(token * 2 + head / H_PER_KV) * 128 + pair];
                }
                factors[j] = weights[i];
            } else {
                packed[j] = 0;
                factors[j] = make_float2(1.f, 0.f);
            }
        }
        #pragma unroll
        for (int j = 0; j < loads; ++j) {
            const int left = count - (start + j * token_lanes);
            if (Gathered && __all_sync(0xffffffffu, factors[j].x == 1.f)) {
                q4_accumulate_eight<true>(packed[j], factors[j], left, lane, denominator, x, y);
            } else {
                q4_accumulate_eight<false>(packed[j], factors[j], left, lane, denominator, x, y);
            }
        }
    }
    if (lane < features) {
        float inv = denominator > 0.f ? 1.f / denominator : 0.f;
        half2 g = reinterpret_cast<const half2*>(gate)[head * 256 + 128 + pair];
        reinterpret_cast<half2*>(out)[head * 128 + pair] =
            gate_attention(x * inv, y * inv, g, length / 4 > 512);
    }
}
}

__global__ void m3tis_qwen4_sparse_weighted_one(
    const float2* weights, const half* v, const half* gate, half* out,
    const int* blocks, int pos, int capacity, const int* position) {
    q4_weighted_one<false, 24>(weights, v, gate, out, blocks, pos, capacity, position);
}
__global__ void m3tis_qwen4_sparse_weighted_one_h16(
    const float2* weights, const half* v, const half* gate, half* out,
    const int* blocks, int pos, int capacity, const int* position) {
    q4_weighted_one<false, 16>(weights, v, gate, out, blocks, pos, capacity, position);
}

__global__ void m3tis_qwen4_sparse_weighted_gathered(
    const float2* weights, const half* v, const half* gate, half* out,
    const int* blocks, int pos, int capacity, const int* position) {
    q4_weighted_one<true, 24>(weights, v, gate, out, blocks, pos, capacity, position);
}
__global__ void m3tis_qwen4_sparse_weighted_gathered_h16(
    const float2* weights, const half* v, const half* gate, half* out,
    const int* blocks, int pos, int capacity, const int* position) {
    q4_weighted_one<true, 16>(weights, v, gate, out, blocks, pos, capacity, position);
}

// Load several selected K/V pairs before consuming them. A warp still reduces
// scores and updates the running softmax in the original token order.
extern "C++" {
template<int Batch, int NH_Q, bool Paged = false>
__device__ __forceinline__ void q4_prefill_attention(
    const half* q, const half* gate, const half* k, const half* v, half* out,
    const int* blocks, int pos, int capacity, m3tis_tkv::PagedF16View view = {}) {
    constexpr int H_PER_KV = NH_Q / 2;
    int row = blockIdx.x, head = blockIdx.y * 8 + threadIdx.y, lane = threadIdx.x;
    const int length = pos + row + 1;
    const bool sparse = length / 4 > 512 && (!Paged || blocks);
    const int count = sparse ? q4_visible_count(length) : length;
    const int* selected = sparse ? blocks + size_t(row) * 512 : nullptr;
    uint4 query = reinterpret_cast<const uint4*>(q)[(row * NH_Q + head) * 32 + lane];
    float qr[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __half22float2(reinterpret_cast<half2*>(&query)[j]);
        qr[2*j] = a.x * (1.f / 16);
        qr[2*j+1] = a.y * (1.f / 16);
    }
    float maximum = -1e30f, denominator = 0, values[8] = {};
    for (int start = 0; start < count; start += Batch) {
        uint4 keys[Batch], input[Batch];
        #pragma unroll
        for (int j = 0; j < Batch; ++j) {
            if (start + j >= count) break;
            if constexpr (Paged) {
                const int token = sparse ? m3tis_tkv::q4_cache_token_abs(selected, start + j, length) : start + j;
                keys[j] = m3tis_tkv::load_paged_kv_token_f16<false>(view, token, head / H_PER_KV, lane);
                input[j] = m3tis_tkv::load_paged_kv_token_f16<true>(view, token, head / H_PER_KV, lane);
            } else {
                const int token = q4_cache_token(selected, start + j, length, capacity);
                size_t offset = (token * 2 + head / H_PER_KV) * 32 + lane;
                keys[j] = reinterpret_cast<const uint4*>(k)[offset];
                input[j] = reinterpret_cast<const uint4*>(v)[offset];
            }
        }
        #pragma unroll
        for (int j = 0; j < Batch; ++j) {
            if (start + j >= count) break;
            float dot = 0;
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                float2 key = __half22float2(reinterpret_cast<half2*>(&keys[j])[f]);
                dot = fmaf(qr[2*f], key.x, dot);
                dot = fmaf(qr[2*f+1], key.y, dot);
            }
            dot = __shfl_sync(0xffffffffu, m3tis_q35::warp_sum(dot), 0);
            float next = fmaxf(maximum, dot);
            float scale = __expf(maximum - next), weight = __expf(dot - next);
            denominator = denominator * scale + weight;
            maximum = next;
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                float2 value = __half22float2(reinterpret_cast<half2*>(&input[j])[f]);
                values[2*f] = fmaf(weight, value.x, values[2*f] * scale);
                values[2*f+1] = fmaf(weight, value.y, values[2*f+1] * scale);
            }
        }
    }
    float inv = denominator > 0 ? 1.f / denominator : 0;
    uint4 gates = reinterpret_cast<const uint4*>(gate)[(row * NH_Q + head) * 64 + 32 + lane];
    uint4 result;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        reinterpret_cast<half2*>(&result)[j] = gate_attention(values[2*j] * inv, values[2*j+1] * inv,
            reinterpret_cast<half2*>(&gates)[j], sparse);
    reinterpret_cast<uint4*>(out)[(row * NH_Q + head) * 32 + lane] = result;
}
}

__global__ void m3tis_qwen4_sparse_prefill(const half* q, const half* gate, const half* k, const half* v,
                                           half* out, const int* blocks, int rows, int pos, int cap) {
    if (rows <= 64) q4_prefill_attention<4, 24>(q, gate, k, v, out, blocks, pos, cap);
    else q4_prefill_attention<2, 24>(q, gate, k, v, out, blocks, pos, cap);
}
__global__ void m3tis_qwen4_sparse_prefill_h16(const half* q, const half* gate, const half* k, const half* v,
                                               half* out, const int* blocks, int rows, int pos, int cap) {
    if (rows <= 64) q4_prefill_attention<4, 16>(q, gate, k, v, out, blocks, pos, cap);
    else q4_prefill_attention<2, 16>(q, gate, k, v, out, blocks, pos, cap);
}

// Split-position decode attention (flash decoding) for one to eight rows, dense or sparse.
// Block (split, kv head, row) takes visible indices [32 split, 32 split + 32) for the H_PER_KV
// query heads (12 for 24Q, 8 for 16Q) that share the KV head. The grid covers the largest
// visible count (2051), so a captured graph serves every position; empty splits exit.
constexpr int q4_flash_chunk = 32;
constexpr int q4_flash_splits = (2051 + q4_flash_chunk - 1) / q4_flash_chunk;  // 65

extern "C++" {
template<int NH_Q, int MODE = 0, typename View = m3tis_tkv::F16View>
__device__ __forceinline__ void q4_flash_split_impl(
    const half* q, const half* k, const half* v, const int* blocks, float* partial, float2* stats,
    int pos, int capacity, const int* position, View view = {}) {
    if constexpr (MODE) view.control(position);
    constexpr int H_PER_KV = NH_Q / 2;
    constexpr int THREADS = H_PER_KV * 32;
    if (position) pos = *position;
    const int split = blockIdx.x, kv = blockIdx.y, row = blockIdx.z;
    const int length = pos + row + 1, count = q4_visible_count(length);
    const int start = split * q4_flash_chunk;
    if (start >= count) return;
    const int n = min(q4_flash_chunk, count - start);
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int* rb = blocks ? blocks + row * 512 : nullptr;
    unsigned active_mask = 0xffffffffu;
    if constexpr (MODE == 5) {
        int tok_lane = -1;
        if (lane < n) tok_lane = m3tis_tkv::q4_cache_token_abs(rb, start + lane, length);
        const bool is_gpu = (lane < n) && (tok_lane >= 0) &&
                            (tok_lane < view.n_sink || tok_lane >= view.cold_end);
        active_mask = __ballot_sync(0xffffffffu, is_gpu);
        if (active_mask == 0u) {
            const size_t head_slot = (size_t(row) * NH_Q + kv * H_PER_KV + warp) * q4_flash_splits + split;
            if (!lane) stats[head_slot] = make_float2(-1e30f, 0.f);
            return;
        }
    }
    __shared__ __align__(16) float qs[H_PER_KV][256];
    __shared__ __align__(16) half ks[q4_flash_chunk][264];
    __shared__ __align__(16) half vs[q4_flash_chunk][256];
    __shared__ __align__(16) float ps[q4_flash_chunk][H_PER_KV];
    constexpr int per = (q4_flash_chunk * 32 + THREADS - 1) / THREADS;
    uint4 kk[per], vv[per];
    #pragma unroll
    for (int i = 0; i < per; ++i) {
        const int e = t + i * THREADS, j = e / 32, c = e % 32;
        kk[i] = vv[i] = make_uint4(0, 0, 0, 0);
        if (e < q4_flash_chunk * 32 && j < n) {
            const int token = MODE ? m3tis_tkv::q4_cache_token_abs(rb, start + j, length)
                                   : q4_cache_token(rb, start + j, length, capacity);
            if constexpr (std::is_same_v<View, m3tis_tkv::PagedF16View>) {
                kk[i] = m3tis_tkv::load_paged_kv_token_f16<false>(view, token, kv, lane);
                vv[i] = m3tis_tkv::load_paged_kv_token_f16<true>(view, token, kv, lane);
            } else if constexpr (std::is_same_v<View, m3tis_tkv::Ddr5HotSinkView>) {
                kk[i] = m3tis_tkv::load_ddr5_hotsink_token_f16<false>(view, token, kv, lane);
                vv[i] = m3tis_tkv::load_ddr5_hotsink_token_f16<true>(view, token, kv, lane);
            } else if constexpr (MODE) {
                kk[i] = m3tis_tkv::load_tiered_kv_token_f16<256, MODE, false>(view, token, kv, lane);
                vv[i] = m3tis_tkv::load_tiered_kv_token_f16<256, MODE, true>(view, token, kv, lane);
            } else {
                const size_t offset = (size_t(token) * 2 + kv) * 32 + c;
                kk[i] = reinterpret_cast<const uint4*>(k)[offset];
                vv[i] = reinterpret_cast<const uint4*>(v)[offset];
            }
        }
    }
    const uint4 u = reinterpret_cast<const uint4*>(q)[(row * NH_Q + kv * H_PER_KV) * 32 + t];
    {
        const half2* h2 = reinterpret_cast<const half2*>(&u);
        float* dst = &qs[0][0] + t * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            dst[2 * i] = f.x * (1.f / 16);
            dst[2 * i + 1] = f.y * (1.f / 16);
        }
    }
    #pragma unroll
    for (int i = 0; i < per; ++i) {
        const int e = t + i * THREADS, j = e / 32, c = e % 32;
        if (e < q4_flash_chunk * 32) {
            *reinterpret_cast<uint4*>(&ks[j][c * 8]) = kk[i];
            *reinterpret_cast<uint4*>(&vs[j][c * 8]) = vv[i];
        }
    }
    __syncthreads();
    float part[4] = {};
    #pragma unroll 8
    for (int c = 0; c < 32; ++c) {
        const uint4 key = *reinterpret_cast<const uint4*>(&ks[lane][c * 8]);
        const half2* k2 = reinterpret_cast<const half2*>(&key);
        const float4 qa = *reinterpret_cast<const float4*>(&qs[warp][c * 8]);
        const float4 qb = *reinterpret_cast<const float4*>(&qs[warp][c * 8 + 4]);
        float& acc = part[c % 4];
        float2 f = __half22float2(k2[0]); acc = fmaf(qa.x, f.x, acc); acc = fmaf(qa.y, f.y, acc);
        f = __half22float2(k2[1]); acc = fmaf(qa.z, f.x, acc); acc = fmaf(qa.w, f.y, acc);
        f = __half22float2(k2[2]); acc = fmaf(qb.x, f.x, acc); acc = fmaf(qb.y, f.y, acc);
        f = __half22float2(k2[3]); acc = fmaf(qb.z, f.x, acc); acc = fmaf(qb.w, f.y, acc);
    }
    float s = (part[0] + part[1]) + (part[2] + part[3]);
    const bool valid = (MODE == 5) ? (((active_mask >> lane) & 1u) != 0u) : (lane < n);
    s = valid ? s : -1e30f;
    float m = s;
    #pragma unroll
    for (int o = 16; o; o /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float p = valid ? __expf(s - m) : 0.f;
    float l = p;
    #pragma unroll
    for (int o = 16; o; o /= 2) l += __shfl_xor_sync(0xffffffffu, l, o);
    ps[lane][warp] = p;
    const size_t head_slot = (size_t(row) * NH_Q + kv * H_PER_KV + warp) * q4_flash_splits + split;
    if (!lane) stats[head_slot] = make_float2(m, l);
    __syncthreads();
    const int group = t / 128, pair = t % 128;
    float acc[8] = {};
    for (int j = 0; j < n; ++j) {
        const float2 val = __half22float2(*reinterpret_cast<const half2*>(&vs[j][2 * pair]));
        const float4 w = *reinterpret_cast<const float4*>(&ps[j][group * 4]);
        acc[0] = fmaf(w.x, val.x, acc[0]); acc[1] = fmaf(w.x, val.y, acc[1]);
        acc[2] = fmaf(w.y, val.x, acc[2]); acc[3] = fmaf(w.y, val.y, acc[3]);
        acc[4] = fmaf(w.z, val.x, acc[4]); acc[5] = fmaf(w.z, val.y, acc[5]);
        acc[6] = fmaf(w.w, val.x, acc[6]); acc[7] = fmaf(w.w, val.y, acc[7]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t slot = (size_t(row) * NH_Q + kv * H_PER_KV + group * 4 + i) * q4_flash_splits + split;
        reinterpret_cast<float2*>(partial)[slot * 128 + pair] = make_float2(acc[2 * i], acc[2 * i + 1]);
    }
}

template<int NH_Q>
__device__ __forceinline__ void q4_flash_combine_impl(
    const float* partial, const float2* stats, const half* gate, half* out, int pos, const int* position) {
    if (position) pos = *position;
    const int head = blockIdx.x, row = blockIdx.y, pair = threadIdx.x;
    const int length = pos + row + 1, splits = (q4_visible_count(length) + q4_flash_chunk - 1) / q4_flash_chunk;
    const size_t base = (size_t(row) * NH_Q + head) * q4_flash_splits;
    __shared__ float weight[q4_flash_splits + 3];
    __shared__ float total;
    const float2 ml = pair < splits ? stats[base + pair] : make_float2(-1e30f, 0.f);
    float top = ml.x;
    #pragma unroll
    for (int o = 16; o; o /= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    __shared__ float tops[4];
    if (pair % 32 == 0) tops[pair / 32] = top;
    __syncthreads();
    top = fmaxf(fmaxf(tops[0], tops[1]), fmaxf(tops[2], tops[3]));
    const float w = pair < splits ? __expf(ml.x - top) : 0.f;
    if (pair < q4_flash_splits) weight[pair] = w;
    float d = w * ml.y;
    #pragma unroll
    for (int o = 16; o; o /= 2) d += __shfl_xor_sync(0xffffffffu, d, o);
    __syncthreads();
    if (pair % 32 == 0) tops[pair / 32] = d;
    __syncthreads();
    if (!pair) total = (tops[0] + tops[1]) + (tops[2] + tops[3]);
    __syncthreads();
    const float2* src = reinterpret_cast<const float2*>(partial) + base * 128 + pair;
    float x[4] = {}, y[4] = {};
    int s = 0;
    for (; s + 4 <= splits; s += 4) {
        float2 a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = src[(s + i) * 128];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { x[i] = fmaf(weight[s + i], a[i].x, x[i]); y[i] = fmaf(weight[s + i], a[i].y, y[i]); }
    }
    for (; s < splits; ++s) {
        const float2 a = src[s * 128];
        x[0] = fmaf(weight[s], a.x, x[0]);
        y[0] = fmaf(weight[s], a.y, y[0]);
    }
    const float inv = total > 0.f ? 1.f / total : 0.f;
    const float xs = (x[0] + x[1]) + (x[2] + x[3]), ys = (y[0] + y[1]) + (y[2] + y[3]);
    const half2 g = reinterpret_cast<const half2*>(gate)[(row * NH_Q + head) * 256 + 128 + pair];
    reinterpret_cast<half2*>(out)[(row * NH_Q + head) * 128 + pair] = gate_attention(xs * inv, ys * inv, g, length / 4 > 512);
}

template<int NH_Q, int MODE = 0>
__device__ __forceinline__ void q4_flash_split_shared_impl(
    const half* q, const half* prefix_k, const half* prefix_v,
    const half* branch_k, const half* branch_v,
    const int* blocks, float* partial, float2* stats,
    const int* slot_map, const int* row_lengths,
    int prefix_len, int suffix_cap, int capacity, m3tis_tkv::F16View view = {}) {
    constexpr int H_PER_KV = NH_Q / 2;
    constexpr int THREADS = H_PER_KV * 32;
    const int split = blockIdx.x, kv = blockIdx.y, row = blockIdx.z;
    const int length = row_lengths[row], count = q4_visible_count(length);
    const int start = split * q4_flash_chunk;
    if (start >= count) return;
    const int n = min(q4_flash_chunk, count - start);
    const int b_slot = slot_map[row];
    __shared__ __align__(16) float qs[H_PER_KV][256];
    __shared__ __align__(16) half ks[q4_flash_chunk][264];
    __shared__ __align__(16) half vs[q4_flash_chunk][256];
    __shared__ __align__(16) float ps[q4_flash_chunk][H_PER_KV];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int* rb = blocks ? blocks + row * 512 : nullptr;
    constexpr int per = (q4_flash_chunk * 32 + THREADS - 1) / THREADS;
    uint4 kk[per], vv[per];
    #pragma unroll
    for (int i = 0; i < per; ++i) {
        const int e = t + i * THREADS, j = e / 32, c = e % 32;
        kk[i] = vv[i] = make_uint4(0, 0, 0, 0);
        if (e < q4_flash_chunk * 32 && j < n) {
            const int token = MODE ? m3tis_tkv::q4_cache_token_abs(rb, start + j, length)
                                   : q4_cache_token(rb, start + j, length, capacity);
            if (token < prefix_len) {
                if constexpr (MODE) {
                    kk[i] = m3tis_tkv::load_tiered_kv_token_f16<256, MODE, false>(view, token, kv, lane);
                    vv[i] = m3tis_tkv::load_tiered_kv_token_f16<256, MODE, true>(view, token, kv, lane);
                } else {
                    const size_t offset = (size_t(token) * 2 + kv) * 32 + c;
                    kk[i] = reinterpret_cast<const uint4*>(prefix_k)[offset];
                    vv[i] = reinterpret_cast<const uint4*>(prefix_v)[offset];
                }
            } else {
                const int sidx = token - prefix_len;
                const size_t offset = ((size_t(b_slot) * size_t(suffix_cap) + size_t(sidx)) * 2 + kv) * 32 + c;
                kk[i] = reinterpret_cast<const uint4*>(branch_k)[offset];
                vv[i] = reinterpret_cast<const uint4*>(branch_v)[offset];
            }
        }
    }
    const uint4 u = reinterpret_cast<const uint4*>(q)[(row * NH_Q + kv * H_PER_KV) * 32 + t];
    {
        const half2* h2 = reinterpret_cast<const half2*>(&u);
        float* dst = &qs[0][0] + t * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            dst[2 * i] = f.x * (1.f / 16);
            dst[2 * i + 1] = f.y * (1.f / 16);
        }
    }
    #pragma unroll
    for (int i = 0; i < per; ++i) {
        const int e = t + i * THREADS, j = e / 32, c = e % 32;
        if (e < q4_flash_chunk * 32) {
            *reinterpret_cast<uint4*>(&ks[j][c * 8]) = kk[i];
            *reinterpret_cast<uint4*>(&vs[j][c * 8]) = vv[i];
        }
    }
    __syncthreads();
    float part[4] = {};
    #pragma unroll 8
    for (int c = 0; c < 32; ++c) {
        const uint4 key = *reinterpret_cast<const uint4*>(&ks[lane][c * 8]);
        const half2* k2 = reinterpret_cast<const half2*>(&key);
        const float4 qa = *reinterpret_cast<const float4*>(&qs[warp][c * 8]);
        const float4 qb = *reinterpret_cast<const float4*>(&qs[warp][c * 8 + 4]);
        float& acc = part[c % 4];
        float2 f = __half22float2(k2[0]); acc = fmaf(qa.x, f.x, acc); acc = fmaf(qa.y, f.y, acc);
        f = __half22float2(k2[1]); acc = fmaf(qa.z, f.x, acc); acc = fmaf(qa.w, f.y, acc);
        f = __half22float2(k2[2]); acc = fmaf(qb.x, f.x, acc); acc = fmaf(qb.y, f.y, acc);
        f = __half22float2(k2[3]); acc = fmaf(qb.z, f.x, acc); acc = fmaf(qb.w, f.y, acc);
    }
    float s = (part[0] + part[1]) + (part[2] + part[3]);
    s = lane < n ? s : -1e30f;
    float m = s;
    #pragma unroll
    for (int o = 16; o; o /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float p = lane < n ? __expf(s - m) : 0.f;
    float l = p;
    #pragma unroll
    for (int o = 16; o; o /= 2) l += __shfl_xor_sync(0xffffffffu, l, o);
    ps[lane][warp] = p;
    const size_t head_slot = (size_t(row) * NH_Q + kv * H_PER_KV + warp) * q4_flash_splits + split;
    if (!lane) stats[head_slot] = make_float2(m, l);
    __syncthreads();
    const int group = t / 128, pair = t % 128;
    float acc[8] = {};
    for (int j = 0; j < n; ++j) {
        const float2 val = __half22float2(*reinterpret_cast<const half2*>(&vs[j][2 * pair]));
        const float4 w = *reinterpret_cast<const float4*>(&ps[j][group * 4]);
        acc[0] = fmaf(w.x, val.x, acc[0]); acc[1] = fmaf(w.x, val.y, acc[1]);
        acc[2] = fmaf(w.y, val.x, acc[2]); acc[3] = fmaf(w.y, val.y, acc[3]);
        acc[4] = fmaf(w.z, val.x, acc[4]); acc[5] = fmaf(w.z, val.y, acc[5]);
        acc[6] = fmaf(w.w, val.x, acc[6]); acc[7] = fmaf(w.w, val.y, acc[7]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t slot = (size_t(row) * NH_Q + kv * H_PER_KV + group * 4 + i) * q4_flash_splits + split;
        reinterpret_cast<float2*>(partial)[slot * 128 + pair] = make_float2(acc[2 * i], acc[2 * i + 1]);
    }
}

template<int NH_Q>
__device__ __forceinline__ void q4_flash_combine_shared_impl(
    const float* partial, const float2* stats, const half* gate, half* out, const int* row_lengths) {
    const int head = blockIdx.x, row = blockIdx.y, pair = threadIdx.x;
    const int length = row_lengths[row], splits = (q4_visible_count(length) + q4_flash_chunk - 1) / q4_flash_chunk;
    const size_t base = (size_t(row) * NH_Q + head) * q4_flash_splits;
    __shared__ float weight[q4_flash_splits + 3];
    __shared__ float total;
    const float2 ml = pair < splits ? stats[base + pair] : make_float2(-1e30f, 0.f);
    float top = ml.x;
    #pragma unroll
    for (int o = 16; o; o /= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    __shared__ float tops[4];
    if (pair % 32 == 0) tops[pair / 32] = top;
    __syncthreads();
    top = fmaxf(fmaxf(tops[0], tops[1]), fmaxf(tops[2], tops[3]));
    const float w = pair < splits ? __expf(ml.x - top) : 0.f;
    if (pair < q4_flash_splits) weight[pair] = w;
    float d = w * ml.y;
    #pragma unroll
    for (int o = 16; o; o /= 2) d += __shfl_xor_sync(0xffffffffu, d, o);
    __syncthreads();
    if (pair % 32 == 0) tops[pair / 32] = d;
    __syncthreads();
    if (!pair) total = (tops[0] + tops[1]) + (tops[2] + tops[3]);
    __syncthreads();
    const float2* src = reinterpret_cast<const float2*>(partial) + base * 128 + pair;
    float x[4] = {}, y[4] = {};
    int s = 0;
    for (; s + 4 <= splits; s += 4) {
        float2 a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = src[(s + i) * 128];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { x[i] = fmaf(weight[s + i], a[i].x, x[i]); y[i] = fmaf(weight[s + i], a[i].y, y[i]); }
    }
    for (; s < splits; ++s) {
        const float2 a = src[s * 128];
        x[0] = fmaf(weight[s], a.x, x[0]);
        y[0] = fmaf(weight[s], a.y, y[0]);
    }
    const float inv = total > 0.f ? 1.f / total : 0.f;
    const float xs = (x[0] + x[1]) + (x[2] + x[3]), ys = (y[0] + y[1]) + (y[2] + y[3]);
    const half2 g = reinterpret_cast<const half2*>(gate)[(row * NH_Q + head) * 256 + 128 + pair];
    reinterpret_cast<half2*>(out)[(row * NH_Q + head) * 128 + pair] = gate_attention(xs * inv, ys * inv, g, length / 4 > 512);
}
}

__global__ void __launch_bounds__(384) m3tis_qwen4_flash_split(
    const half* q, const half* k, const half* v, const int* blocks, float* partial, float2* stats,
    int pos, int capacity, const int* position) {
    q4_flash_split_impl<24>(q, k, v, blocks, partial, stats, pos, capacity, position);
}
__global__ void __launch_bounds__(256) m3tis_qwen4_flash_split_h16(
    const half* q, const half* k, const half* v, const int* blocks, float* partial, float2* stats,
    int pos, int capacity, const int* position) {
    q4_flash_split_impl<16>(q, k, v, blocks, partial, stats, pos, capacity, position);
}

__global__ void __launch_bounds__(128) m3tis_qwen4_flash_combine(
    const float* partial, const float2* stats, const half* gate, half* out, int pos, const int* position) {
    q4_flash_combine_impl<24>(partial, stats, gate, out, pos, position);
}
__global__ void __launch_bounds__(128) m3tis_qwen4_flash_combine_h16(
    const float* partial, const float2* stats, const half* gate, half* out, int pos, const int* position) {
    q4_flash_combine_impl<16>(partial, stats, gate, out, pos, position);
}

__global__ void __launch_bounds__(384) m3tis_qwen4_flash_split_shared(
    const half* q, const half* prefix_k, const half* prefix_v,
    const half* branch_k, const half* branch_v,
    const int* blocks, float* partial, float2* stats,
    const int* slot_map, const int* row_lengths,
    int prefix_len, int suffix_cap, int capacity) {
    q4_flash_split_shared_impl<24>(q, prefix_k, prefix_v, branch_k, branch_v, blocks, partial, stats,
                                   slot_map, row_lengths, prefix_len, suffix_cap, capacity);
}
__global__ void __launch_bounds__(256) m3tis_qwen4_flash_split_shared_h16(
    const half* q, const half* prefix_k, const half* prefix_v,
    const half* branch_k, const half* branch_v,
    const int* blocks, float* partial, float2* stats,
    const int* slot_map, const int* row_lengths,
    int prefix_len, int suffix_cap, int capacity) {
    q4_flash_split_shared_impl<16>(q, prefix_k, prefix_v, branch_k, branch_v, blocks, partial, stats,
                                   slot_map, row_lengths, prefix_len, suffix_cap, capacity);
}

__global__ void __launch_bounds__(128) m3tis_qwen4_flash_combine_shared(
    const float* partial, const float2* stats, const half* gate, half* out, const int* row_lengths) {
    q4_flash_combine_shared_impl<24>(partial, stats, gate, out, row_lengths);
}
__global__ void __launch_bounds__(128) m3tis_qwen4_flash_combine_shared_h16(
    const float* partial, const float2* stats, const half* gate, half* out, const int* row_lengths) {
    q4_flash_combine_shared_impl<16>(partial, stats, gate, out, row_lengths);
}

extern "C++" {
template<int NH_Q, int MODE>
__device__ void q4_sparse_prefill_tiered_impl(const half* q, const half* gate, half* out,
        const int* blocks, int pos, m3tis_tkv::F16View view, const int* position) {
    if (position) pos = position[0];
    view.control(position);
    const int row = blockIdx.x, head = blockIdx.y * 8 + threadIdx.y, lane = threadIdx.x;
    const int kh = head / (NH_Q / 2), length = pos + row + 1;
    const size_t base = size_t(row) * NH_Q + head;
    float qr[8], acc[8] = {};
    m3tis_tkv::load_f16_vec<8>(q + base * 256, qr, lane);
    float maximum = -1e30f, total = 0.f;
    for (int i = 0; i < q4_visible_count(length); ++i) {
        const int token = m3tis_tkv::q4_cache_token_abs(blocks + row * 512, i, length);
        float key[8], val[8], dot = 0.f;
        m3tis_tkv::load_tiered_kv_token_f32<256, MODE, false>(view, token, kh, lane, key);
        m3tis_tkv::load_tiered_kv_token_f32<256, MODE, true>(view, token, kh, lane, val);
        #pragma unroll
        for (int d = 0; d < 8; ++d) dot = fmaf(qr[d] * (1.f / 16), key[d], dot);
        dot = m3tis_q35::warp_sum(dot);
        const float next = fmaxf(maximum, dot), alpha = __expf(maximum - next), weight = __expf(dot - next);
        maximum = next;
        total = total * alpha + weight;
        #pragma unroll
        for (int d = 0; d < 8; ++d) acc[d] = fmaf(weight, val[d], acc[d] * alpha);
    }
    const float inv = total > 0.f ? 1.f / total : 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int pair = lane * 4 + i;
        reinterpret_cast<half2*>(out)[base * 128 + pair] = gate_attention(
            acc[2*i] * inv, acc[2*i+1] * inv, reinterpret_cast<const half2*>(gate)[base * 256 + 128 + pair],
            length / 4 > 512);
    }
}
}

#define Q4_TIERED_KERNELS(FMT, MODE, SUFFIX, NH) __global__ __launch_bounds__(NH / 2 * 32) void m3tis_qwen4_flash_split_tiered_##FMT##SUFFIX( \
        const half* q, const int* blocks, float* partial, float2* stats, int pos, \
        m3tis_tkv::F16View view, const int* position) { \
    q4_flash_split_impl<NH, MODE>(q, nullptr, nullptr, blocks, partial, stats, pos, view.hot_cap, position, view); \
} \
__global__ __launch_bounds__(NH / 2 * 32) void m3tis_qwen4_flash_split_shared_tiered_##FMT##SUFFIX( \
        const half* q, const half* branch_k, const half* branch_v, const int* blocks, \
        float* partial, float2* stats, const int* slots, const int* lengths, int prefix_len, \
        int suffix_cap, m3tis_tkv::F16View view) { \
    q4_flash_split_shared_impl<NH, MODE>(q, nullptr, nullptr, branch_k, branch_v, blocks, partial, stats, \
        slots, lengths, prefix_len, suffix_cap, view.hot_cap, view); \
} \
__global__ void m3tis_qwen4_sparse_prefill_tiered_##FMT##SUFFIX( \
        const half* q, const half* gate, half* out, const int* blocks, int pos, \
        m3tis_tkv::F16View view, const int* position) { \
    q4_sparse_prefill_tiered_impl<NH, MODE>(q, gate, out, blocks, pos, view, position); \
}
Q4_TIERED_KERNELS(q4, 1, , 24)
Q4_TIERED_KERNELS(q4, 1, _h16, 16)
Q4_TIERED_KERNELS(int8, 2, , 24)
Q4_TIERED_KERNELS(int8, 2, _h16, 16)
Q4_TIERED_KERNELS(kvarn2, 4, , 24)
Q4_TIERED_KERNELS(kvarn2, 4, _h16, 16)
#undef Q4_TIERED_KERNELS

#define Q4_PAGED_KERNELS(SUFFIX, NH) \
__global__ __launch_bounds__(NH / 2 * 32) void m3tis_qwen4_flash_split_paged##SUFFIX( \
        const half* q, const int* blocks, float* partial, float2* stats, int pos, \
        m3tis_tkv::PagedF16View view, const int* position) { \
    q4_flash_split_impl<NH, 3>(q, nullptr, nullptr, blocks, partial, stats, pos, view.hot_cap, position, view); \
} \
__global__ void m3tis_qwen4_sparse_prefill_paged##SUFFIX( \
        const half* q, const half* gate, half* out, const int* blocks, int pos, \
        m3tis_tkv::PagedF16View view, const int* position) { \
    view.control(position); \
    q4_prefill_attention<2, NH, true>(q, gate, nullptr, nullptr, out, blocks, \
        position ? position[0] : pos, view.hot_cap, view); \
}
Q4_PAGED_KERNELS(, 24)
Q4_PAGED_KERNELS(_h16, 16)
#undef Q4_PAGED_KERNELS

// Split GPU+CPU DDR5 Cold-KV Attention (`--kv-tier ddr5`):
// Exact shared doorbell layout mirroring `kernels/ddr5_kv_cpu.cpp`.
extern "C++" {
struct alignas(64) Ddr5LayerDoorbell {
    uint64_t req_seq;
    int32_t rows;
    int32_t nh_q;
    int32_t pos;
    int32_t cold_end;
    int32_t n_sink;
    int32_t top_k;
    uint64_t _pad_req[4];

    uint64_t ack_seq;
    int32_t status;
    int32_t cold_blocks_used;
    uint64_t _pad_ack[6];

    uint16_t q_f16[8 * 24 * 256];
    int32_t blocks[8 * 512];

    float out_ml[8 * 24 * 2];
    float out_o[8 * 24 * 256];
};
static_assert(offsetof(Ddr5LayerDoorbell, req_seq) == 0);
static_assert(offsetof(Ddr5LayerDoorbell, ack_seq) == 64);
static_assert(offsetof(Ddr5LayerDoorbell, status) == 72);
static_assert(offsetof(Ddr5LayerDoorbell, cold_blocks_used) == 76);
static_assert(offsetof(Ddr5LayerDoorbell, q_f16) == 128);
static_assert(offsetof(Ddr5LayerDoorbell, blocks) == 98432);
static_assert(offsetof(Ddr5LayerDoorbell, out_ml) == 114816);
static_assert(offsetof(Ddr5LayerDoorbell, out_o) == 116352);
static_assert(sizeof(Ddr5LayerDoorbell) == 312960);

template<int NH_Q>
__device__ __forceinline__ void q4_flash_combine_ddr5_impl(
    const float* partial, const float2* stats, const half* gate, half* out,
    const Ddr5LayerDoorbell* db, const uint32_t* fault, int pos, const int* position) {
    __shared__ uint32_t s_fault;
    const int pair = threadIdx.x;
    if (!pair) {
        uint32_t f = 0;
        if (fault) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(f) : "l"(fault));
        }
        s_fault = f;
    }
    __syncthreads();
    if (s_fault != 0u) return;

    if (position) pos = *position;
    const int head = blockIdx.x, row = blockIdx.y;
    const int length = pos + row + 1;
    const int splits = (q4_visible_count(length) + q4_flash_chunk - 1) / q4_flash_chunk;
    const size_t base = (size_t(row) * NH_Q + head) * q4_flash_splits;
    __shared__ float weight[q4_flash_splits + 4];
    __shared__ float total;

    float2 ml = make_float2(-1e30f, 0.f);
    if (pair < splits) {
        ml = stats[base + pair];
    } else if (pair == splits) {
        ml = reinterpret_cast<const float2*>(db->out_ml)[row * NH_Q + head];
    }
    const bool active = (pair <= splits) && (ml.y > 0.f);
    float top = active ? ml.x : -1e30f;
    #pragma unroll
    for (int o = 16; o; o /= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    __shared__ float tops[4];
    if (pair % 32 == 0) tops[pair / 32] = top;
    __syncthreads();
    top = fmaxf(fmaxf(tops[0], tops[1]), fmaxf(tops[2], tops[3]));

    const float w = active ? __expf(ml.x - top) : 0.f;
    if (pair <= q4_flash_splits) weight[pair] = w;
    float d = w * ml.y;
    #pragma unroll
    for (int o = 16; o; o /= 2) d += __shfl_xor_sync(0xffffffffu, d, o);
    __syncthreads();
    if (pair % 32 == 0) tops[pair / 32] = d;
    __syncthreads();
    if (!pair) total = (tops[0] + tops[1]) + (tops[2] + tops[3]);
    __syncthreads();

    const float2* src = reinterpret_cast<const float2*>(partial) + base * 128 + pair;
    float xs = 0.f, ys = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float ws = weight[s];
        // Warp-uniform skip avoids reading uninitialized scratch for all-cold splits (NaN-safe!).
        if (ws > 0.f) {
            const float2 a = src[s * 128];
            xs = fmaf(ws, a.x, xs);
            ys = fmaf(ws, a.y, ys);
        }
    }
    const float w_cpu = weight[splits];
    if (w_cpu > 0.f) {
        const float2 c = reinterpret_cast<const float2*>(
            db->out_o + (size_t(row) * NH_Q + head) * 256)[pair];
        xs = fmaf(w_cpu, c.x, xs);
        ys = fmaf(w_cpu, c.y, ys);
    }

    const float inv = total > 0.f ? 1.f / total : 0.f;
    const half2 g = reinterpret_cast<const half2*>(gate)[(row * NH_Q + head) * 256 + 128 + pair];
    reinterpret_cast<half2*>(out)[(row * NH_Q + head) * 128 + pair] =
        gate_attention(xs * inv, ys * inv, g, length / 4 > 512);
}
}

__global__ void __launch_bounds__(256) m3tis_qwen4_ddr5_submit(
    Ddr5LayerDoorbell* db, const half* q, const int* blocks,
    int rows, int nh_q, int pos_fallback, int cold_end_fallback, int n_sink_fallback,
    const int* position, const uint32_t* fault) {
    __shared__ uint32_t s_fault;
    const int t = threadIdx.x;
    if (!t) {
        uint32_t f = 0;
        if (fault) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(f) : "l"(fault));
        }
        s_fault = f;
    }
    __syncthreads();
    if (s_fault != 0u) return;

    const int pos = position ? position[0] : pos_fallback;
    const int cold_end = position ? position[2] : cold_end_fallback;
    const int n_sink = position ? position[3] : n_sink_fallback;
    if (cold_end <= n_sink) {
        const int n_ml = rows * nh_q;
        for (int i = t; i < n_ml; i += blockDim.x) {
            reinterpret_cast<float2*>(db->out_ml)[i] = make_float2(-1e30f, 0.f);
        }
        return;
    }

    // Coalesced copy of Q [rows, nh_q, 256] FP16 into mapped-pinned doorbell.
    if ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u) {
        const int n_q_vec = rows * nh_q * 32;
        const uint4* q_src = reinterpret_cast<const uint4*>(q);
        uint4* q_dst = reinterpret_cast<uint4*>(db->q_f16);
        for (int i = t; i < n_q_vec; i += blockDim.x) {
            q_dst[i] = q_src[i];
        }
    } else {
        const int n_q_u16 = rows * nh_q * 256;
        const uint16_t* q_src = reinterpret_cast<const uint16_t*>(q);
        for (int i = t; i < n_q_u16; i += blockDim.x) {
            db->q_f16[i] = q_src[i];
        }
    }

    const bool need_blocks = (blocks != nullptr) && ((pos + rows) / 4 > 512);
    if (need_blocks) {
        if ((reinterpret_cast<uintptr_t>(blocks) & 15u) == 0u) {
            const int n_blk_vec = rows * 128;
            const uint4* b_src = reinterpret_cast<const uint4*>(blocks);
            uint4* b_dst = reinterpret_cast<uint4*>(db->blocks);
            for (int i = t; i < n_blk_vec; i += blockDim.x) {
                b_dst[i] = b_src[i];
            }
        } else {
            const int n_blk = rows * 512;
            for (int i = t; i < n_blk; i += blockDim.x) {
                db->blocks[i] = blocks[i];
            }
        }
    }

    if (!t) {
        db->rows = rows;
        db->nh_q = nh_q;
        db->pos = pos;
        db->cold_end = cold_end;
        db->n_sink = n_sink;
        db->top_k = need_blocks ? 512 : 0;
    }
    __syncthreads();
    if (!t) {
        const uint64_t next_seq = db->req_seq + 1ULL;
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&db->req_seq), "l"(next_seq) : "memory");
    }
}

__global__ void __launch_bounds__(1) m3tis_qwen4_ddr5_wait(
    const Ddr5LayerDoorbell* db, uint32_t* fault, uint64_t timeout_ns) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t f = 0;
    if (fault) {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(f) : "l"(fault));
        if (f != 0u) return;
    }
    const uint64_t target = db->req_seq;
    uint64_t ack = 0;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(ack) : "l"(&db->ack_seq));
    if (ack >= target) {
        if (db->status != 0 && fault) {
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(fault), "r"(1u) : "memory");
        }
        return;
    }
    uint64_t t0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (true) {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(ack) : "l"(&db->ack_seq));
        if (ack >= target) {
            if (db->status != 0 && fault) {
                asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(fault), "r"(1u) : "memory");
            }
            return;
        }
        uint64_t now = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - t0 >= timeout_ns) {
            if (fault) {
                asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(fault), "r"(1u) : "memory");
            }
            return;
        }
        asm volatile("nanosleep.u32 100;");
    }
}

#define Q4_DDR5_KERNELS(SUFFIX, NH) \
__global__ __launch_bounds__(NH / 2 * 32) void m3tis_qwen4_flash_split_ddr5_hotsink##SUFFIX( \
        const half* q, const int* blocks, float* partial, float2* stats, int pos, \
        m3tis_tkv::Ddr5HotSinkView view, const int* position) { \
    q4_flash_split_impl<NH, 5>(q, nullptr, nullptr, blocks, partial, stats, pos, view.hot_cap, position, view); \
} \
__global__ __launch_bounds__(128) void m3tis_qwen4_flash_combine_ddr5##SUFFIX( \
        const float* partial, const float2* stats, const half* gate, half* out, \
        const Ddr5LayerDoorbell* db, const uint32_t* fault, int pos, const int* position) { \
    q4_flash_combine_ddr5_impl<NH>(partial, stats, gate, out, db, fault, pos, position); \
}
Q4_DDR5_KERNELS(, 24)
Q4_DDR5_KERNELS(_h16, 16)
#undef Q4_DDR5_KERNELS
