#pragma once
// Route bookkeeping shared by q4_publish_routes / q4_wait_routes (qwen4_exp_ops.cu) and the fused
// decode router m3tis_qwen4_route_one (qwen35_ops.cu).

extern "C++" {
template<int TopK = 10>
__device__ __forceinline__ void q4_record_singleton_groups(unsigned lane, int slot, bool valid,
        int* mapped, int* uids, int* count, int* members) {
    const unsigned mask = __ballot_sync(0xffffffffu, valid);
    if (lane < TopK) mapped[lane] = valid ? slot : -1;
    if (valid) {
        // One row selects TopK distinct experts. Each resident expert has one
        // member and its combine weight retains its original router position.
        const unsigned index = __popc(mask & ((1u << lane) - 1u));
        uids[index] = slot;
        members[index] = lane;
    }
    if (!lane) *count = __popc(mask);
}
}

// The mapped row is cache-line aligned and private to this layer for one replay. A single
// producer writes the ten picks as three aligned payloads and releases the status word
// (1, or 2 when a pick has no slot). The host's acquire orders all ten mapped IDs.
__device__ __forceinline__ void q4_release_routes(unsigned* row, uint4 lo, uint4 mid, uint2 hi, unsigned misses) {
    reinterpret_cast<uint4*>(row)[0] = lo;
    reinterpret_cast<uint4*>(row)[1] = mid;
    reinterpret_cast<uint2*>(row)[4] = hi;
    const unsigned status = misses ? 2 : 1;
    asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(row + 10), "r"(status) : "memory");
}
