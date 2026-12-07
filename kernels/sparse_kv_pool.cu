#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr unsigned empty = 0xffffffffu;
constexpr int payload = 16, payload_capacity = 4096;
constexpr int hash_size = 8192;

__device__ unsigned acquire(const unsigned* ptr) {
    unsigned value;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(ptr) : "memory");
    return value;
}

__device__ void release(unsigned* ptr, unsigned value) {
    asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(ptr), "r"(value) : "memory");
}

__device__ unsigned long long timer() {
    unsigned long long ns;
    asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(ns));
    return ns;
}

// Both ranges contain whole cold blocks. Top-K IDs are absolute logical block numbers.
struct Selection {
    const int* picks;
    int first, end, count;

    __device__ Selection(const int* blocks, int row, int top_k, int tokens, int pos,
                         int sink, int cold_end, int max_blocks) {
        const int64_t length = int64_t(pos) + row + 1;
        picks = blocks && length / tokens > top_k ? blocks + size_t(row) * top_k : nullptr;
        first = sink / tokens + (sink % tokens != 0);
        end = min(max_blocks, cold_end / tokens);
        if (!picks && length < cold_end) end = min(end, int(length / tokens));
        count = picks ? top_k : max(0, end - first);
    }

    __device__ int block(int i) const {
        const int blk = picks ? picks[i] : first + i;
        return blk >= first && blk < end ? blk : -1;
    }
};

// Both callers bound the number of candidates to at most half the hash capacity.
struct HashEntry { unsigned slot; bool inserted; };

template<int N>
__device__ HashEntry insert(unsigned (&keys)[N], unsigned blk) {
    unsigned slot = (blk * 2654435761u) & (N - 1);
    while (true) {
        const unsigned old = atomicCAS(&keys[slot], empty, blk);
        if (old == empty || old == blk) return {slot, old == empty};
        slot = (slot + 1) & (N - 1);
    }
}

__device__ void publish(unsigned* row, unsigned misses, unsigned touched, bool overflow) {
    row[2] = misses;
    row[3] = touched;
    row[4] = overflow;
    __threadfence_system();
    release(row, misses || overflow ? 2 : 1);
}
}

extern "C" __global__ void m3tis_kv_issue_misses(
        const int* blocks, const int* block_table, unsigned* row, unsigned* fault,
        int rows, int top_k, int tokens, int max_blocks, int pos, int sink, int cold_end,
        const int* control, int max_misses) {
    const int tid = threadIdx.x;
    if (control) { pos = control[0]; cold_end = control[2]; sink = control[3]; }
    __shared__ unsigned stopped, misses, touched, next_miss, next_hit;
    if (!tid) {
        stopped = cold_end <= sink || acquire(fault);
        misses = touched = next_miss = next_hit = 0;
        row[1] = 0;
    }
    __syncthreads();
    if (stopped) {
        if (!tid) publish(row, 0, 0, false);
        return;
    }

    __shared__ unsigned keys[hash_size];
    __shared__ unsigned row_mask[hash_size / 4];
    __shared__ uint8_t out_rows[payload_capacity];
    // With no Top-K input the dense ranges are nested, including when their union
    // exceeds 4096 IDs. Visit the final range directly and report overflow exactly.
    const Selection dense(nullptr, rows - 1, top_k, tokens, pos, sink, cold_end, max_blocks);
    if (blocks) {
        for (int i = tid; i < hash_size; i += blockDim.x) keys[i] = empty;
        for (int i = tid; i < hash_size / 4; i += blockDim.x) row_mask[i] = 0;
        __syncthreads();
        for (int r = 0; r < rows; ++r) {
            const Selection selected(blocks, r, top_k, tokens, pos, sink, cold_end, max_blocks);
            for (int i = tid; i < selected.count; i += blockDim.x) {
                const int blk = selected.block(i);
                if (blk >= 0) {
                    const unsigned slot = insert(keys, blk).slot;
                    atomicOr(&row_mask[slot >> 2], 1u << ((slot & 3) * 8 + r));
                }
            }
        }
        __syncthreads();
    }
    const int count = blocks ? hash_size : dense.count;
    unsigned local_misses = 0, local_touched = 0;
    for (size_t i = tid; i < count; i += blockDim.x) {
        const unsigned blk = blocks ? keys[i] : dense.first + i;
        if (blk != empty) {
            ++local_touched;
            local_misses += block_table[blk] < 0;
        }
    }
    atomicAdd(&misses, local_misses);
    atomicAdd(&touched, local_touched);
    __syncthreads();

    const unsigned listed_misses = min(misses, unsigned(max_misses));
    // Reserve disjoint ranges per thread. Input is stable until status is released.
    unsigned mi = atomicAdd(&next_miss, local_misses);
    unsigned hi = listed_misses + atomicAdd(&next_hit, local_touched - local_misses);
    for (size_t i = tid; i < count; i += blockDim.x) {
        const unsigned blk = blocks ? keys[i] : dense.first + i;
        if (blk == empty) continue;
        const bool miss = block_table[blk] < 0;
        const unsigned idx = miss ? mi++ : hi++;
        if (idx >= payload_capacity || (miss && idx >= listed_misses)) continue;
        row[payload + idx] = blk;
        out_rows[idx] = blocks ? 31u - __clz((row_mask[i >> 2] >> ((i & 3) * 8)) & 0xffu)
                               : uint8_t(rows - 1);
    }
    __syncthreads();
    const unsigned listed_total = min(touched, unsigned(payload_capacity));
    const unsigned emitted = listed_misses + (touched - misses);
    for (unsigned w = tid; w < (listed_total + 7) / 8; w += blockDim.x) {
        unsigned packed = 0;
        for (unsigned k = 0; k < 8 && 8 * w + k < min(emitted, listed_total); ++k)
            packed |= unsigned(out_rows[8 * w + k]) << (4 * k);
        row[payload + payload_capacity + w] = packed;
    }
    __threadfence_system();
    __syncthreads();
    if (!tid) publish(row, listed_misses, touched, misses > listed_misses || touched > payload_capacity);
}

extern "C" __global__ void m3tis_kv_finish_wait(unsigned* row, unsigned* fault, unsigned long long timeout_ns) {
    if (acquire(row) == 1) return;
    const unsigned long long start = timer();
    while (true) {
        const unsigned grant = acquire(row + 1);
        if (acquire(fault)) break;
        if (grant == 1) {
            __threadfence_system();
            return;
        }
        if (grant != 0 || timer() - start >= timeout_ns) break;
        __nanosleep(128);
    }
    release(fault, 1);
    __threadfence_system();
}

extern "C" __global__ void m3tis_kv_pack_f16_blocks(
        const uint4* hot_k, const uint4* hot_v, uint4* dst_blocks, int pos0, int hot_cap) {
    const int blk = blockIdx.x;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        const int plane_offset = i % 256;
        const size_t token = (size_t(pos0) + size_t(blk) * 4 + plane_offset / 64) % hot_cap;
        dst_blocks[size_t(blk) * 512 + i] = (i < 256 ? hot_k : hot_v)[token * 64 + plane_offset % 64];
    }
}

extern "C" __global__ void m3tis_kv_scatter_blocks(
        const uint4* staging, const int* dst_slots, uint4* slab, int block_bytes, int pool_slots) {
    const int slot = dst_slots[blockIdx.x];
    if (unsigned(slot) >= unsigned(pool_slots)) return;
    const int vectors = block_bytes / 16;
    for (int i = threadIdx.x; i < vectors; i += blockDim.x)
        slab[size_t(slot) * vectors + i] = staging[size_t(blockIdx.x) * vectors + i];
}

struct KvTablePatch { unsigned layer, block_id; int slot; };
static_assert(sizeof(KvTablePatch) == 12);

extern "C" __global__ void m3tis_kv_patch_table(const KvTablePatch* patches, int count,
        int* table, int layers, int max_blocks) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= unsigned(count)) return;
    const auto p = patches[i];
    if (p.layer < unsigned(layers) && p.block_id < unsigned(max_blocks))
        table[size_t(p.layer) * max_blocks + p.block_id] = p.slot;
}

extern "C" __global__ void m3tis_kv_collect_tail_union(
        const int* blocks, int rows, int tail_start_row, int top_k, int tokens, int pos,
        int sink, int cold_end, int max_blocks, unsigned* hits, unsigned* last_row) {
    const int r = tail_start_row + blockIdx.x;
    if (r >= rows) return;
    const Selection selected(blocks, r, top_k, tokens, pos, sink, cold_end, max_blocks);
    __shared__ unsigned seen[1024];
    if (selected.picks) {
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) seen[i] = empty;
        __syncthreads();
    }
    for (size_t i = threadIdx.x; i < selected.count; i += blockDim.x) {
        const int blk = selected.block(i);
        if (blk >= 0 && (!selected.picks || insert(seen, blk).inserted)) {
            atomicAdd(&hits[blk], 1u);
            atomicMax(&last_row[blk], unsigned(pos) + r + 1);
        }
    }
}
