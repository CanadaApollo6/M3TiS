// Flash-Next sparse attention for one to eight rows. Each query sees 512 blocks
// of four tokens and the partial final block. Round the score stride to four.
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

__global__ void m3tis_qwen4_sparse_dots(
    const half* q, const half* k, const int* blocks, float* scores, int pos, int capacity, const int* position) {
    if (position) pos = *position;
    const int row = blockIdx.z, head = blockIdx.y, lane = threadIdx.x;
    const int index = blockIdx.x * 8 + threadIdx.y, length = pos + row + 1;
    if (index >= q4_visible_count(length)) return;
    const int token = q4_cache_token(blocks + row * 512, index, length, capacity);
    const uint4 query = reinterpret_cast<const uint4*>(q)[(row * 24 + head) * 32 + lane];
    const uint4 key = reinterpret_cast<const uint4*>(k)[(token * 2 + head / 12) * 32 + lane];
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
    if (!lane) scores[(row * 24 + head) * q4_score_stride + index] = dot;
}

// The online softmax maximum is a prefix maximum. Comparisons can run in
// parallel without changing either exponential for any visible token.
__global__ void m3tis_qwen4_sparse_coefficients(const float* scores, float2* weights, int pos, const int* position) {
    if (position) pos = *position;
    const int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int count = q4_visible_count(pos + row + 1);
    const int base = (row * 24 + head) * q4_score_stride;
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
__global__ void m3tis_qwen4_sparse_weighted(
    const float2* weights, const half* v, const half* gate, half* out,
    const int* blocks, int pos, int capacity, const int* position) {
    if (position) pos = *position;
    const int row = blockIdx.x, head = blockIdx.y, pair = threadIdx.x;
    const int length = pos + row + 1, count = q4_visible_count(length);
    weights += (row * 24 + head) * q4_score_stride;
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
                value[j] = values[(token * 2 + head / 12) * 128 + pair];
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
    half2 g = reinterpret_cast<const half2*>(gate)[(row * 24 + head) * 256 + 128 + pair];
    reinterpret_cast<half2*>(out)[(row * 24 + head) * 128 + pair] =
        gate_attention(x * inv, y * inv, g, length / 4 > 512);
}

// Eight lanes read successive tokens for the same feature pair. Shuffling their
// values across the warp exposes independent memory reads while each accumulator
// still visits every token in exactly the online-softmax order.
__global__ void m3tis_qwen4_sparse_weighted_one(
    const float2* weights, const half* v, const half* gate, half* out,
    const int* blocks, int pos, int capacity, const int* position) {
    if (position) pos = *position;
    constexpr int token_lanes = 8, features = 4;
    const int lane = threadIdx.x % 32;
    const int pair = (blockIdx.x * 2 + threadIdx.x / 32) * features + lane % features;
    const int head = blockIdx.y, length = pos + 1, count = q4_visible_count(length);
    weights += head * q4_score_stride;
    const uint32_t* values = reinterpret_cast<const uint32_t*>(v);
    float x = 0.f, y = 0.f, denominator = 0.f;
    for (int start = 0; start < count; start += 2 * token_lanes) {
        uint32_t packed[2] = {};
        float2 factors[2] = {};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = start + j * token_lanes + lane / features;
            if (i < count) {
                const int token = q4_cache_token(blocks, i, length, capacity);
                packed[j] = values[(token * 2 + head / 12) * 128 + pair];
                factors[j] = weights[i];
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int t = 0; t < token_lanes; ++t) {
                const int source = t * features + lane % features;
                const uint32_t bits = __shfl_sync(0xffffffffu, packed[j], source);
                const float2 value = __half22float2(*reinterpret_cast<const half2*>(&bits));
                const float a = __shfl_sync(0xffffffffu, factors[j].x, source);
                const float b = __shfl_sync(0xffffffffu, factors[j].y, source);
                if (start + j * token_lanes + t < count) {
                    denominator = denominator * a + b;
                    x = fmaf(b, value.x, x * a);
                    y = fmaf(b, value.y, y * a);
                }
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

// Load several selected K/V pairs before consuming them. A warp still reduces
// scores and updates the running softmax in the original token order.
extern "C++" {
template<int Batch>
__device__ __forceinline__ void q4_prefill_attention(
    const half* q, const half* gate, const half* k, const half* v, half* out,
    const int* blocks, int pos, int capacity) {
    int row = blockIdx.x, head = blockIdx.y * 8 + threadIdx.y, lane = threadIdx.x;
    int length = pos + row + 1, count = q4_visible_count(length);
    uint4 query = reinterpret_cast<const uint4*>(q)[(row * 24 + head) * 32 + lane];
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
            int token = q4_cache_token(blocks + row * 512, start + j, length, capacity);
            size_t offset = (token * 2 + head / 12) * 32 + lane;
            keys[j] = reinterpret_cast<const uint4*>(k)[offset];
            input[j] = reinterpret_cast<const uint4*>(v)[offset];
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
    uint4 gates = reinterpret_cast<const uint4*>(gate)[(row * 24 + head) * 64 + 32 + lane];
    uint4 result;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        reinterpret_cast<half2*>(&result)[j] = gate_attention(values[2*j] * inv, values[2*j+1] * inv,
            reinterpret_cast<half2*>(&gates)[j], length / 4 > 512);
    reinterpret_cast<uint4*>(out)[(row * 24 + head) * 32 + lane] = result;
}
}

__global__ void m3tis_qwen4_sparse_prefill(const half* q, const half* gate, const half* k, const half* v,
                                           half* out, const int* blocks, int rows, int pos, int cap) {
    if (rows <= 64) q4_prefill_attention<4>(q, gate, k, v, out, blocks, pos, cap);
    else q4_prefill_attention<2>(q, gate, k, v, out, blocks, pos, cap);
}
