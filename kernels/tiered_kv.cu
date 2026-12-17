// Clean-room Apache-2.0 NVIDIA Ampere (sm_86) shared Tiered KV Cache kernels for M3TiS.
//
// Layout for global-attention layers (head_dim D in {64, 128, 256}):
//   - Sinks:       positions `0 .. min(pos, n_sink)` pinned in BF16 (`sink_k`, `sink_v`).
//   - Cold archive: positions `n_sink .. cold_end` compressed as either:
//       * WhtQ4 (`mode == 1`): Randomized Walsh-Hadamard Transform (H_D * S) + per-group-32 affine Q4
//         (`5.0 bits/elem`, `3.20x` compression vs BF16; orthogonal so `(H S q).(H S k) = q.k` and
//         `S H sum(p_t H S v_t) = sum(p_t v_t)` with ZERO inverse WHT inside the inner KV loop!).
//       * Int8 (`mode == 2`): per-head-token symmetric INT8 + FP32 scale (`~1.94x` compression).
//       * KVarN2Nested (`mode == 4`, StrataFlux-KV): Randomized Hadamard + nested 6-bit affine
//         (`gs = 64`): top 2 bits + half2 scale/zero in VRAM (`2.50 bpw` = `2.00x` less VRAM than
//         `WhtQ4`, `6.40x` less than BF16), lower 4 refinement bits in zero-copy pinned host RAM.
//         Decode scans 2-bit VRAM only, selects top `1/128` 2-token groups (min 1, max 8/split),
//         reads `+4b` over zero-copy PCIe, and applies exact StrataFlux-KV Eq. (8) delta refinement.
//   - Hot window:  positions `hot_start .. pos` in BF16 circular ring buffer (`hot_k`, `hot_v`).
//
// Kernels:
//   1. `m3tis_tiered_kv_copy_sinks`: copy newly written positions `< n_sink` from hot ring to BF16 sinks.
//   2. `m3tis_tiered_kv_evict_q4_{64,128,256}` / `m3tis_tiered_kv_evict_int8_{64,128,256}`:
//      compress `n_evict` tokens from hot BF16 ring into cold archive.
//   3. `m3tis_tiered_kv_attend_splitk_{q4,int8}_{64,128,256}`:
//      4-row-tiled split-K online softmax over BF16 sinks (split 0) + cold archive (splits `0..n_cold_splits`),
//      writing directly into `[rows, nh_q, total_splits]` partial softmax buffers.
//   4. `m3tis_tiered_kv_attend_prefill_{q4,int8}_{64,128,256}`:
//      4-row-tiled non-causal prefill pass over BF16 sinks + cold archive, writing initial
//      `(init_m [rows, nh_q], init_l [rows, nh_q], init_o [rows, nh_q, D])` for the hot prefill kernel.

#include "tiered_kv_common.cuh"

namespace m3tis_tkv {

// ============================================================================
// Templated Eviction (Hot BF16 Ring -> Cold WhtQ4 or Int8 Archive)
// ============================================================================
template <int D, bool USE_Q4, typename T>
__device__ __forceinline__ void evict_impl(
    const T* __restrict__ hot_k,
    const T* __restrict__ hot_v,
    void* __restrict__ cold_k_q,
    void* __restrict__ cold_k_s,
    void* __restrict__ cold_v_q,
    void* __restrict__ cold_v_s,
    int32_t evict_pos0,
    int32_t n_evict,
    int32_t n_sink,
    int32_t nh_kv,
    int32_t hot_cap
) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= n_evict || kh >= nh_kv) return;

    constexpr int E = D / 32;
    const int pos = evict_pos0 + t;
    const int h_slot = pos % hot_cap;
    const int c_slot = pos - n_sink;
    const size_t h_off = ((size_t)h_slot * (size_t)nh_kv + (size_t)kh) * (size_t)D;

    float k_reg[E], v_reg[E];
    if constexpr (std::is_same_v<T, half>) {
        load_f16_vec<E>(hot_k + h_off, k_reg, lane);
        load_f16_vec<E>(hot_v + h_off, v_reg, lane);
    } else {
        load_bf16_vec<E>(hot_k + h_off, k_reg, lane);
        load_bf16_vec<E>(hot_v + h_off, v_reg, lane);
    }

    const size_t c_idx = (size_t)c_slot * (size_t)nh_kv + (size_t)kh;
    if constexpr (USE_Q4) {
        rht_fwd<E>(k_reg, lane);
        rht_fwd<E>(v_reg, lane);
        pack_q4_gs32<D>(
            k_reg,
            static_cast<uint8_t*>(cold_k_q) + c_idx * (size_t)(D / 2),
            static_cast<half2*>(cold_k_s) + c_idx * (size_t)E,
            lane
        );
        pack_q4_gs32<D>(
            v_reg,
            static_cast<uint8_t*>(cold_v_q) + c_idx * (size_t)(D / 2),
            static_cast<half2*>(cold_v_s) + c_idx * (size_t)E,
            lane
        );
    } else {
        pack_int8_vec<D>(
            k_reg,
            static_cast<int8_t*>(cold_k_q) + c_idx * (size_t)D,
            static_cast<float*>(cold_k_s) + c_idx,
            lane
        );
        pack_int8_vec<D>(
            v_reg,
            static_cast<int8_t*>(cold_v_q) + c_idx * (size_t)D,
            static_cast<float*>(cold_v_s) + c_idx,
            lane
        );
    }
}

// ============================================================================
// Templated Eviction for StrataFlux-KV KVarN2Nested (2-bit VRAM + 4-bit Pinned RAM)
// ============================================================================
template <int D, typename T>
__device__ __forceinline__ void evict_kvarn2_impl(
    const T* __restrict__ hot_k,
    const T* __restrict__ hot_v,
    void* __restrict__ cold_k_q,
    void* __restrict__ cold_k_s,
    void* __restrict__ cold_v_q,
    void* __restrict__ cold_v_s,
    uint8_t* __restrict__ cold_k_ref,
    uint8_t* __restrict__ cold_v_ref,
    int32_t evict_pos0,
    int32_t n_evict,
    int32_t n_sink,
    int32_t nh_kv,
    int32_t hot_cap
) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= n_evict || kh >= nh_kv) return;

    constexpr int E = D / 32;
    const int pos = evict_pos0 + t;
    const int h_slot = pos % hot_cap;
    const int c_slot = pos - n_sink;
    const size_t h_off = ((size_t)h_slot * (size_t)nh_kv + (size_t)kh) * (size_t)D;

    float k_reg[E], v_reg[E];
    if constexpr (std::is_same_v<T, half>) {
        load_f16_vec<E>(hot_k + h_off, k_reg, lane);
        load_f16_vec<E>(hot_v + h_off, v_reg, lane);
    } else {
        load_bf16_vec<E>(hot_k + h_off, k_reg, lane);
        load_bf16_vec<E>(hot_v + h_off, v_reg, lane);
    }

    rht_fwd<E>(k_reg, lane);
    rht_fwd<E>(v_reg, lane);

    const size_t c_idx = (size_t)c_slot * (size_t)nh_kv + (size_t)kh;
    pack_kvarn2_gs64<D>(
        k_reg,
        static_cast<uint8_t*>(cold_k_q) + c_idx * (size_t)(D / 4),
        cold_k_ref ? (cold_k_ref + c_idx * (size_t)(D / 2)) : nullptr,
        static_cast<half2*>(cold_k_s) + c_idx * (size_t)(D / 64),
        lane
    );
    pack_kvarn2_gs64<D>(
        v_reg,
        static_cast<uint8_t*>(cold_v_q) + c_idx * (size_t)(D / 4),
        cold_v_ref ? (cold_v_ref + c_idx * (size_t)(D / 2)) : nullptr,
        static_cast<half2*>(cold_v_s) + c_idx * (size_t)(D / 64),
        lane
    );
}

// ============================================================================
// Templated 4-Row-Tiled Split-K Cold + Sink Attention (Decode & Prefill!)
// ============================================================================
// When `n_cold_splits == 1 && total_splits == 1`, acts directly as the prefill
// `(init_m, init_l, init_o)` generator!
// Processes:
//   - Split 0 ALSO folds in `0 .. n_sink` BF16 sinks (exact unrotated dot + V sum),
//     then combines with split 0's cold tokens via exact log-sum-exp after inverse RHT!
//   - Splits `0 .. n_cold_splits` partition `0 .. cold_len` evenly.
// Launch: grid(n_cold_splits, (nh_q + 3) / 4, (rows + 3) / 4), block(32, 4, 1)
template <int D, bool USE_Q4>
__device__ __forceinline__ void attend_cold_splitk_impl(
    const __nv_bfloat16* __restrict__ q,       // [rows, q_row_stride] (Q head h at h * D)
    int32_t q_row_stride,
    const __nv_bfloat16* __restrict__ sink_k,  // [n_sink, nh_kv, D] BF16
    const __nv_bfloat16* __restrict__ sink_v,  // [n_sink, nh_kv, D] BF16
    const void* __restrict__ cold_k_q,
    const void* __restrict__ cold_k_s,
    const void* __restrict__ cold_v_q,
    const void* __restrict__ cold_v_s,
    float* __restrict__ part_m,                // [rows, nh_q, total_splits]
    float* __restrict__ part_l,                // [rows, nh_q, total_splits]
    float* __restrict__ part_o,                // [rows, nh_q, total_splits, D]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t n_sink,
    int32_t cold_len,
    int32_t n_cold_splits,
    int32_t total_splits,
    float scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int sp = blockIdx.x;
    const int h = blockIdx.y * 4 + threadIdx.y;
    const int r0 = blockIdx.z * 4;
    const int lane = threadIdx.x;
    if (sp >= n_cold_splits || h >= nh_q || r0 >= rows) return;
    if (ctrl_ptr != nullptr) {
        cold_len = ctrl_ptr[1];
        n_sink = ctrl_ptr[3];
    }

    constexpr int E = D / 32;
    const int nr = min(4, rows - r0);
    const int kh = h / (nh_q / nh_kv);

    float q_reg[4][E];
    float m_c[4], l_c[4], acc_c[4][E];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        m_c[j] = -1e30f;
        l_c[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            q_reg[j][i] = 0.0f;
            acc_c[j][i] = 0.0f;
        }
        if (j < nr) {
            const __nv_bfloat16* qh = q + (size_t)(r0 + j) * (size_t)q_row_stride + (size_t)h * (size_t)D;
            load_bf16_vec<E>(qh, q_reg[j], lane);
#pragma unroll
            for (int i = 0; i < E; ++i) q_reg[j][i] *= scale;
        }
    }

    // 1. Partition `0 .. cold_len` across `n_cold_splits`.
    const int chunk = (cold_len + n_cold_splits - 1) / n_cold_splits;
    const int c0 = sp * chunk;
    const int c1 = min(cold_len, c0 + chunk);

    if (c0 < c1) {
        if constexpr (USE_Q4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < nr) rht_fwd<E>(q_reg[j], lane);
            }
        }

        for (int ci = c0; ci < c1; ++ci) {
            const size_t c_idx = (size_t)ci * (size_t)nh_kv + (size_t)kh;
            float kf[E];
            if constexpr (USE_Q4) {
                dequant_q4_gs32<D>(
                    static_cast<const uint8_t*>(cold_k_q) + c_idx * (size_t)(D / 2),
                    static_cast<const half2*>(cold_k_s) + c_idx * (size_t)E,
                    kf,
                    lane
                );
            } else {
                const float ksc = __ldg(static_cast<const float*>(cold_k_s) + c_idx);
                dequant_int8_vec<D>(
                    static_cast<const int8_t*>(cold_k_q) + c_idx * (size_t)D,
                    ksc,
                    kf,
                    lane
                );
            }

            float alpha_j[4], p_j[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < nr) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < E; ++i) dot = fmaf(q_reg[j][i], kf[i], dot);
                    const float score = warp_sum(dot);
                    const float m_new = fmaxf(m_c[j], score);
                    alpha_j[j] = (l_c[j] > 0.0f) ? __expf(m_c[j] - m_new) : 0.0f;
                    p_j[j] = __expf(score - m_new);
                    l_c[j] = l_c[j] * alpha_j[j] + p_j[j];
                    m_c[j] = m_new;
                } else {
                    alpha_j[j] = 1.0f;
                    p_j[j] = 0.0f;
                }
            }

            float vf[E];
            if constexpr (USE_Q4) {
                dequant_q4_gs32<D>(
                    static_cast<const uint8_t*>(cold_v_q) + c_idx * (size_t)(D / 2),
                    static_cast<const half2*>(cold_v_s) + c_idx * (size_t)E,
                    vf,
                    lane
                );
            } else {
                const float vsc = __ldg(static_cast<const float*>(cold_v_s) + c_idx);
                dequant_int8_vec<D>(
                    static_cast<const int8_t*>(cold_v_q) + c_idx * (size_t)D,
                    vsc,
                    vf,
                    lane
                );
            }

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j >= nr) break;
                const float aj = alpha_j[j];
                const float pj = p_j[j];
#pragma unroll
                for (int i = 0; i < E; ++i) acc_c[j][i] = fmaf(pj, vf[i], acc_c[j][i] * aj);
            }
        }

        // One inverse RHT per row brings `acc_c` back to the unrotated domain!
        if constexpr (USE_Q4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < nr && l_c[j] > 0.0f) rht_inv<E>(acc_c[j], lane);
            }
        }
    }

    // 2. Split 0 folds BF16 sinks `0 .. n_sink` directly into `(m_c, l_c, acc_c)` in the unrotated domain!
    if (sp == 0 && n_sink > 0) {
        if constexpr (USE_Q4) {
            if (c0 < c1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < nr) {
                        const __nv_bfloat16* qh =
                            q + (size_t)(r0 + j) * (size_t)q_row_stride + (size_t)h * (size_t)D;
                        load_bf16_vec<E>(qh, q_reg[j], lane);
#pragma unroll
                        for (int i = 0; i < E; ++i) q_reg[j][i] *= scale;
                    }
                }
            }
        }
        for (int t = 0; t < n_sink; ++t) {
            const size_t off = ((size_t)t * (size_t)nh_kv + (size_t)kh) * (size_t)D;
            float kf[E], vf[E];
            load_bf16_vec<E>(sink_k + off, kf, lane);
            load_bf16_vec<E>(sink_v + off, vf, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j >= nr) break;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < E; ++i) dot = fmaf(q_reg[j][i], kf[i], dot);
                const float score = warp_sum(dot);
                const float m_new = fmaxf(m_c[j], score);
                const float alpha = (l_c[j] > 0.0f) ? __expf(m_c[j] - m_new) : 0.0f;
                const float p = __expf(score - m_new);
                l_c[j] = l_c[j] * alpha + p;
                m_c[j] = m_new;
#pragma unroll
                for (int i = 0; i < E; ++i) acc_c[j][i] = fmaf(p, vf[i], acc_c[j][i] * alpha);
            }
        }
    }

    // 3. Store `(m_c, l_c, acc_c)` into `part_{m,l,o}`.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= nr) break;
        const size_t slot = ((size_t)(r0 + j) * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)sp;
        if (lane == 0) {
            part_m[slot] = m_c[j];
            part_l[slot] = l_c[j];
        }
        float* po = part_o + slot * (size_t)D + (size_t)lane * (size_t)E;
#pragma unroll
        for (int i = 0; i < E; ++i) po[i] = acc_c[j][i];
    }
}

// ============================================================================
// StrataFlux-KV 4-Row-Tiled Split-K Cold + Sink Attention (2b VRAM + 4b Pinned-RAM)
// ============================================================================
// Pass 1: Scan cold archive in VRAM-only 2-bit RHT space while lane 0 of each warp tracks the
//         top `n_ref = min(8, min(n_groups, max(1, (n_groups + 127) >> 7)))` 2-token groups
//         in warp-private SMEM (`top_sc[ty][row][k]`, `top_grp[ty][row][k]`, zero cross-lane sharing!).
// Pass 2: Read `+4b` refinement nibbles over zero-copy pinned host RAM for the selected groups
//         and apply exact StrataFlux-KV Eq. (8) attention delta updates in rotated space (with
//         an exact per-row rescan fallback if a 2-bit false positive triggers FP32 cancellation).
// Pass 3: Single `rht_inv` per row + exact BF16 sinks folded on split 0.
// Launch: grid(n_cold_splits, (nh_q + 3) / 4, (rows + 3) / 4), block(32, 4, 1)
template <int D>
__device__ __forceinline__ void attend_cold_splitk_kvarn2_impl(
    const __nv_bfloat16* __restrict__ q,
    int32_t q_row_stride,
    const __nv_bfloat16* __restrict__ sink_k,
    const __nv_bfloat16* __restrict__ sink_v,
    const void* __restrict__ cold_k_q,
    const void* __restrict__ cold_k_s,
    const void* __restrict__ cold_v_q,
    const void* __restrict__ cold_v_s,
    const uint8_t* __restrict__ cold_k_ref,
    const uint8_t* __restrict__ cold_v_ref,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t n_sink,
    int32_t cold_len,
    int32_t n_cold_splits,
    int32_t total_splits,
    float scale,
    const int32_t* __restrict__ ctrl_ptr
) {
    const int sp = blockIdx.x;
    const int ty = threadIdx.y;
    const int h = blockIdx.y * 4 + ty;
    const int r0 = blockIdx.z * 4;
    const int lane = threadIdx.x;
    if (sp >= n_cold_splits || h >= nh_q || r0 >= rows) return;
    if (ctrl_ptr != nullptr) {
        cold_len = ctrl_ptr[1];
        n_sink = ctrl_ptr[3];
    }

    constexpr int E = D / 32;
    constexpr int MAX_REF_GRPS = 8;
    const int nr = min(4, rows - r0);
    const int kh = h / (nh_q / nh_kv);

    // Accessed exclusively by lane 0 of warp `ty` and broadcast via `__shfl_sync` -> zero races!
    __shared__ float top_sc[4][4][MAX_REF_GRPS];
    __shared__ int32_t top_grp[4][4][MAX_REF_GRPS];

    float q_reg[4][E];
    float m_c[4], l_c[4], acc_c[4][E];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        m_c[j] = -1e30f;
        l_c[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            q_reg[j][i] = 0.0f;
            acc_c[j][i] = 0.0f;
        }
        if (j < nr) {
            const __nv_bfloat16* qh = q + (size_t)(r0 + j) * (size_t)q_row_stride + (size_t)h * (size_t)D;
            load_bf16_vec<E>(qh, q_reg[j], lane);
#pragma unroll
            for (int i = 0; i < E; ++i) q_reg[j][i] *= scale;
        }
    }

    const int chunk = (cold_len + n_cold_splits - 1) / n_cold_splits;
    const int c0 = sp * chunk;
    const int c1 = min(cold_len, c0 + chunk);

    if (c0 < c1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < nr) rht_fwd<E>(q_reg[j], lane);
        }

        const uint8_t* ck_q = static_cast<const uint8_t*>(cold_k_q);
        const half2* ck_s = static_cast<const half2*>(cold_k_s);
        const uint8_t* cv_q = static_cast<const uint8_t*>(cold_v_q);
        const half2* cv_s = static_cast<const half2*>(cold_v_s);

        const int n_groups = (c1 - c0 + 1) >> 1;
        const bool has_ref = (cold_k_ref != nullptr && cold_v_ref != nullptr);
        const int n_ref = has_ref
            ? min(MAX_REF_GRPS, min(n_groups, max(1, (n_groups + 127) >> 7)))
            : 0;

        if (lane == 0 && n_ref > 0) {
            for (int j = 0; j < nr; ++j) {
                for (int k = 0; k < n_ref; ++k) {
                    top_sc[ty][j][k] = -1e38f;
                    top_grp[ty][j][k] = -1;
                }
            }
        }

        // Pass 1: VRAM-only 2-bit coarse scan in 2-token groups.
        for (int lg = 0; lg < n_groups; ++lg) {
            float grp_sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) grp_sc[j] = -1e38f;

            const int t0 = c0 + (lg << 1);
            const int t_end = min(c1, t0 + 2);
            for (int ci = t0; ci < t_end; ++ci) {
                const size_t c_idx = (size_t)ci * (size_t)nh_kv + (size_t)kh;
                float kf[E];
                dequant_kvarn2_2b_gs64<D>(
                    ck_q + c_idx * (size_t)(D / 4),
                    ck_s + c_idx * (size_t)(D / 64),
                    kf,
                    lane
                );

                float alpha_j[4], p_j[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < nr) {
                        float dot = 0.0f;
#pragma unroll
                        for (int i = 0; i < E; ++i) dot = fmaf(q_reg[j][i], kf[i], dot);
                        const float score = warp_sum(dot);
                        grp_sc[j] = fmaxf(grp_sc[j], score);
                        const float m_new = fmaxf(m_c[j], score);
                        alpha_j[j] = (l_c[j] > 0.0f) ? expf(m_c[j] - m_new) : 0.0f;
                        p_j[j] = expf(score - m_new);
                        l_c[j] = l_c[j] * alpha_j[j] + p_j[j];
                        m_c[j] = m_new;
                    } else {
                        alpha_j[j] = 1.0f;
                        p_j[j] = 0.0f;
                    }
                }

                float vf[E];
                dequant_kvarn2_2b_gs64<D>(
                    cv_q + c_idx * (size_t)(D / 4),
                    cv_s + c_idx * (size_t)(D / 64),
                    vf,
                    lane
                );

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j >= nr) break;
                    const float aj = alpha_j[j];
                    const float pj = p_j[j];
#pragma unroll
                    for (int i = 0; i < E; ++i) acc_c[j][i] = fmaf(pj, vf[i], acc_c[j][i] * aj);
                }
            }

            if (lane == 0 && n_ref > 0) {
                for (int j = 0; j < nr; ++j) {
                    float min_v = top_sc[ty][j][0];
                    int min_k = 0;
                    for (int k = 1; k < n_ref; ++k) {
                        if (top_sc[ty][j][k] < min_v) {
                            min_v = top_sc[ty][j][k];
                            min_k = k;
                        }
                    }
                    if (grp_sc[j] > min_v) {
                        top_sc[ty][j][min_k] = grp_sc[j];
                        top_grp[ty][j][min_k] = lg;
                    }
                }
            }
        }

        // Pass 2: Zero-copy pinned-RAM +4b refinement + exact StrataFlux-KV Eq. (8) delta update.
        if (n_ref > 0) {
            for (int j = 0; j < nr; ++j) {
                bool need_rescan = false;
                for (int k = 0; k < n_ref; ++k) {
                    int lg = (lane == 0) ? top_grp[ty][j][k] : -1;
                    lg = __shfl_sync(0xffffffffu, lg, 0);
                    if (lg < 0) continue;

                    const int t0 = c0 + (lg << 1);
                    const int t_end = min(c1, t0 + 2);
                    for (int ci = t0; ci < t_end; ++ci) {
                        const size_t c_idx = (size_t)ci * (size_t)nh_kv + (size_t)kh;
                        float k_2b[E], k_6b[E], v_2b[E], v_6b[E];
                        dequant_kvarn2_2b_gs64<D>(
                            ck_q + c_idx * (size_t)(D / 4),
                            ck_s + c_idx * (size_t)(D / 64),
                            k_2b,
                            lane
                        );
                        dequant_kvarn2_6b_gs64<D>(
                            ck_q + c_idx * (size_t)(D / 4),
                            cold_k_ref + c_idx * (size_t)(D / 2),
                            ck_s + c_idx * (size_t)(D / 64),
                            k_6b,
                            lane
                        );
                        float d_old = 0.0f, d_new = 0.0f;
#pragma unroll
                        for (int i = 0; i < E; ++i) {
                            d_old = fmaf(q_reg[j][i], k_2b[i], d_old);
                            d_new = fmaf(q_reg[j][i], k_6b[i], d_new);
                        }
                        const float l_old = warp_sum(d_old);
                        const float l_new = warp_sum(d_new);

                        if (l_new > m_c[j]) {
                            const float rescale = expf(m_c[j] - l_new);
                            l_c[j] *= rescale;
#pragma unroll
                            for (int i = 0; i < E; ++i) acc_c[j][i] *= rescale;
                            m_c[j] = l_new;
                        }
                        const float w_old = expf(l_old - m_c[j]);
                        const float w_new = expf(l_new - m_c[j]);
                        const float l_rem = l_c[j] - w_old;
                        if (l_rem < 0.0f || (l_rem <= 1e-4f * w_old && w_new < 1e-3f * w_old)) {
                            need_rescan = true;
                            break;
                        }

                        dequant_kvarn2_2b_gs64<D>(
                            cv_q + c_idx * (size_t)(D / 4),
                            cv_s + c_idx * (size_t)(D / 64),
                            v_2b,
                            lane
                        );
                        dequant_kvarn2_6b_gs64<D>(
                            cv_q + c_idx * (size_t)(D / 4),
                            cold_v_ref + c_idx * (size_t)(D / 2),
                            cv_s + c_idx * (size_t)(D / 64),
                            v_6b,
                            lane
                        );

                        l_c[j] = fmaxf(l_rem, 0.0f) + w_new;
#pragma unroll
                        for (int i = 0; i < E; ++i) {
                            acc_c[j][i] = fmaf(w_new, v_6b[i], fmaf(-w_old, v_2b[i], acc_c[j][i]));
                        }
                    }
                    if (need_rescan) break;
                }

                // Condition-number guard: since every removed weight satisfies `w_old <= 1.0f`,
                // keeping `l_c[j] >= 1.0f` bounds subtraction condition number by `<= 1 + 2*n_ref`
                // (~4 bits max). If `l_c[j] < 1.0f`, fall back to the exact cancellation-free rescan.
                if (!need_rescan && l_c[j] < 1.0f) {
                    need_rescan = true;
                }

                // Exact cancellation-free fallback for row `j` if one or more 2-bit false positives
                // held >99.99% of split mass and dropped sharply upon 6-bit refinement.
                if (need_rescan) {
                    m_c[j] = -1e30f;
                    l_c[j] = 0.0f;
#pragma unroll
                    for (int i = 0; i < E; ++i) acc_c[j][i] = 0.0f;

                    for (int lg = 0; lg < n_groups; ++lg) {
                        int matched = 0;
                        if (lane == 0) {
                            for (int k = 0; k < n_ref; ++k) {
                                if (top_grp[ty][j][k] == lg) {
                                    matched = 1;
                                    break;
                                }
                            }
                        }
                        const bool use_6b = (__shfl_sync(0xffffffffu, matched, 0) != 0);
                        const int t0 = c0 + (lg << 1);
                        const int t_end = min(c1, t0 + 2);
                        for (int ci = t0; ci < t_end; ++ci) {
                            const size_t c_idx = (size_t)ci * (size_t)nh_kv + (size_t)kh;
                            float kf[E], vf[E];
                            if (use_6b) {
                                dequant_kvarn2_6b_gs64<D>(
                                    ck_q + c_idx * (size_t)(D / 4),
                                    cold_k_ref + c_idx * (size_t)(D / 2),
                                    ck_s + c_idx * (size_t)(D / 64),
                                    kf,
                                    lane
                                );
                                dequant_kvarn2_6b_gs64<D>(
                                    cv_q + c_idx * (size_t)(D / 4),
                                    cold_v_ref + c_idx * (size_t)(D / 2),
                                    cv_s + c_idx * (size_t)(D / 64),
                                    vf,
                                    lane
                                );
                            } else {
                                dequant_kvarn2_2b_gs64<D>(
                                    ck_q + c_idx * (size_t)(D / 4),
                                    ck_s + c_idx * (size_t)(D / 64),
                                    kf,
                                    lane
                                );
                                dequant_kvarn2_2b_gs64<D>(
                                    cv_q + c_idx * (size_t)(D / 4),
                                    cv_s + c_idx * (size_t)(D / 64),
                                    vf,
                                    lane
                                );
                            }
                            float dot = 0.0f;
#pragma unroll
                            for (int i = 0; i < E; ++i) dot = fmaf(q_reg[j][i], kf[i], dot);
                            const float score = warp_sum(dot);
                            const float m_new = fmaxf(m_c[j], score);
                            const float alpha = (l_c[j] > 0.0f) ? expf(m_c[j] - m_new) : 0.0f;
                            const float p = expf(score - m_new);
                            l_c[j] = l_c[j] * alpha + p;
                            m_c[j] = m_new;
#pragma unroll
                            for (int i = 0; i < E; ++i) acc_c[j][i] = fmaf(p, vf[i], acc_c[j][i] * alpha);
                        }
                    }
                }
            }
        }

        // Pass 3a: Single inverse RHT per row brings refined `acc_c` back to unrotated domain.
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < nr && l_c[j] > 0.0f) rht_inv<E>(acc_c[j], lane);
        }
    }

    // Pass 3b: Split 0 folds exact unrotated BF16 sinks `0 .. n_sink`.
    if (sp == 0 && n_sink > 0) {
        if (c0 < c1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < nr) {
                    const __nv_bfloat16* qh =
                        q + (size_t)(r0 + j) * (size_t)q_row_stride + (size_t)h * (size_t)D;
                    load_bf16_vec<E>(qh, q_reg[j], lane);
#pragma unroll
                    for (int i = 0; i < E; ++i) q_reg[j][i] *= scale;
                }
            }
        }
        for (int t = 0; t < n_sink; ++t) {
            const size_t off = ((size_t)t * (size_t)nh_kv + (size_t)kh) * (size_t)D;
            float kf[E], vf[E];
            load_bf16_vec<E>(sink_k + off, kf, lane);
            load_bf16_vec<E>(sink_v + off, vf, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j >= nr) break;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < E; ++i) dot = fmaf(q_reg[j][i], kf[i], dot);
                const float score = warp_sum(dot);
                const float m_new = fmaxf(m_c[j], score);
                const float alpha = (l_c[j] > 0.0f) ? expf(m_c[j] - m_new) : 0.0f;
                const float p = expf(score - m_new);
                l_c[j] = l_c[j] * alpha + p;
                m_c[j] = m_new;
#pragma unroll
                for (int i = 0; i < E; ++i) acc_c[j][i] = fmaf(p, vf[i], acc_c[j][i] * alpha);
            }
        }
    }

    // Store `(m_c, l_c, acc_c)` into `part_{m,l,o}`.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= nr) break;
        const size_t slot = ((size_t)(r0 + j) * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)sp;
        if (lane == 0) {
            part_m[slot] = m_c[j];
            part_l[slot] = l_c[j];
        }
        float* po = part_o + slot * (size_t)D + (size_t)lane * (size_t)E;
#pragma unroll
        for (int i = 0; i < E; ++i) po[i] = acc_c[j][i];
    }
}

template <int E>
__device__ __forceinline__ void store_bf16_vec(__nv_bfloat16* __restrict__ dst, const float x[E], int lane) {
    __nv_bfloat16* p = dst + lane * E;
    if constexpr (E == 2) {
        *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(x[0], x[1]);
    } else if constexpr (E == 4) {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(x[0], x[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(x[2], x[3]);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(p) = u;
    } else {
        uint4 u;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(x[0], x[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(x[2], x[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(x[4], x[5]);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(x[6], x[7]);
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        u.z = *reinterpret_cast<const uint32_t*>(&b2);
        u.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(p) = u;
    }
}

template <int E>
__device__ __forceinline__ void copy_bf16_vec(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int lane
) {
    __nv_bfloat16* dp = dst + lane * E;
    const __nv_bfloat16* sp = src + lane * E;
    if constexpr (E == 2) {
        *reinterpret_cast<uint32_t*>(dp) = __ldg(reinterpret_cast<const uint32_t*>(sp));
    } else if constexpr (E == 4) {
        *reinterpret_cast<uint2*>(dp) = __ldg(reinterpret_cast<const uint2*>(sp));
    } else {
        *reinterpret_cast<uint4*>(dp) = __ldg(reinterpret_cast<const uint4*>(sp));
    }
}

template <int E>
__device__ __forceinline__ void zero_bf16_vec(__nv_bfloat16* __restrict__ dst, int lane) {
    __nv_bfloat16* dp = dst + lane * E;
    if constexpr (E == 2) {
        *reinterpret_cast<uint32_t*>(dp) = 0u;
    } else if constexpr (E == 4) {
        *reinterpret_cast<uint2*>(dp) = make_uint2(0u, 0u);
    } else {
        *reinterpret_cast<uint4*>(dp) = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void atomic_max_f32(float* addr, float val) {
    int* iaddr = reinterpret_cast<int*>(addr);
    int old = *iaddr;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(iaddr, assumed, __float_as_int(val));
    } while (assumed != old);
}

// One 16-key Ampere sm_86 BF16 Tensor Core FlashAttention-2 step (`mma.sync.m16n8k16`),
// shared by both the compressed cold archive loop and the exact BF16 sink loop.
template <int D>
__device__ __forceinline__ void tc_step_16(
    const uint32_t q_frag[D / 64][4],
    const __nv_bfloat16* sh_k,          // [16, D]
    const __nv_bfloat16* sh_v,          // [16, D + 8]
    float sh_s_part[4][16][16],
    __nv_bfloat16 sh_p[16][16],
    float sh_alpha[16],
    float sh_row_max[16],
    float o_acc[D / 32][4],
    float m_max[2],
    float l_sum[2],
    int q_rows,
    int valid_keys,
    float scale,
    int warp,
    int lane,
    float* tile_max_dst
) {
    constexpr int D_W = D / 4;
    constexpr int K_STEPS = D_W / 16;
    constexpr int N_TILES = D_W / 8;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = warp * D_W;
    const int h_sub = lane >> 4;
    const int kk_lane = lane & 15;
    const int qr0 = warp * 4 + h_sub * 2;
    const uint32_t half_mask = (h_sub == 0) ? 0x0000ffffu : 0xffff0000u;

    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        const int k0 = c0 + ks * 16 + 2 * t;
        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(sh_k + g * D + k0);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(sh_k + g * D + k0 + 8);
        const uint32_t b10 = *reinterpret_cast<const uint32_t*>(sh_k + (g + 8) * D + k0);
        const uint32_t b11 = *reinterpret_cast<const uint32_t*>(sh_k + (g + 8) * D + k0 + 8);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(s0[0]), "+f"(s0[1]), "+f"(s0[2]), "+f"(s0[3])
            : "r"(q_frag[ks][0]), "r"(q_frag[ks][1]), "r"(q_frag[ks][2]), "r"(q_frag[ks][3]), "r"(b00), "r"(b01)
        );
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(s1[0]), "+f"(s1[1]), "+f"(s1[2]), "+f"(s1[3])
            : "r"(q_frag[ks][0]), "r"(q_frag[ks][1]), "r"(q_frag[ks][2]), "r"(q_frag[ks][3]), "r"(b10), "r"(b11)
        );
    }
    sh_s_part[warp][g][2 * t]             = s0[0];
    sh_s_part[warp][g][2 * t + 1]         = s0[1];
    sh_s_part[warp][g + 8][2 * t]         = s0[2];
    sh_s_part[warp][g + 8][2 * t + 1]     = s0[3];
    sh_s_part[warp][g][8 + 2 * t]         = s1[0];
    sh_s_part[warp][g][8 + 2 * t + 1]     = s1[1];
    sh_s_part[warp][g + 8][8 + 2 * t]     = s1[2];
    sh_s_part[warp][g + 8][8 + 2 * t + 1] = s1[3];
    __syncthreads();

#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int qr = qr0 + ri;
        const bool valid = (qr < q_rows) && (kk_lane < valid_keys);
        float sc = sh_s_part[0][qr][kk_lane] + sh_s_part[1][qr][kk_lane]
                 + sh_s_part[2][qr][kk_lane] + sh_s_part[3][qr][kk_lane];
        sc = valid ? (sc * scale) : -1e30f;

        float m_blk = sc;
        m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 8));
        m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 4));
        m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 2));
        m_blk = fmaxf(m_blk, __shfl_xor_sync(half_mask, m_blk, 1));

        const bool has_any = (m_blk > -1e29f);
        const float m_new = has_any ? fmaxf(m_max[ri], m_blk) : m_max[ri];
        const float alpha = has_any ? ((m_max[ri] > -1e29f) ? __expf(m_max[ri] - m_new) : 0.0f) : 1.0f;
        const float p = (has_any && valid) ? __expf(sc - m_new) : 0.0f;
        float l_blk = p;
        l_blk += __shfl_xor_sync(half_mask, l_blk, 8);
        l_blk += __shfl_xor_sync(half_mask, l_blk, 4);
        l_blk += __shfl_xor_sync(half_mask, l_blk, 2);
        l_blk += __shfl_xor_sync(half_mask, l_blk, 1);
        if (has_any) {
            l_sum[ri] = fmaf(l_sum[ri], alpha, l_blk);
            m_max[ri] = m_new;
        }
        sh_p[qr][kk_lane] = __float2bfloat16_rn(p);
        if (kk_lane == 0) {
            sh_alpha[qr] = alpha;
            if (tile_max_dst != nullptr) sh_row_max[qr] = m_blk;
        }
    }
    __syncthreads();
    if (tile_max_dst != nullptr && warp == 0 && lane == 0) {
        float tmax = -1e30f;
        for (int q_i = 0; q_i < q_rows; ++q_i) tmax = fmaxf(tmax, sh_row_max[q_i]);
        if (tmax > -1e29f) atomic_max_f32(tile_max_dst, tmax);
    }

    const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sh_p[g][2 * t]);
    const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sh_p[g + 8][2 * t]);
    const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&sh_p[g][8 + 2 * t]);
    const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&sh_p[g + 8][8 + 2 * t]);
    const float al0 = sh_alpha[g];
    const float al1 = sh_alpha[g + 8];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        o_acc[nt][0] *= al0;
        o_acc[nt][1] *= al0;
        o_acc[nt][2] *= al1;
        o_acc[nt][3] *= al1;
        const int vc = c0 + nt * 8 + g;
        const uint16_t v0a = *reinterpret_cast<const uint16_t*>(sh_v + (2 * t) * (D + 8) + vc);
        const uint16_t v0b = *reinterpret_cast<const uint16_t*>(sh_v + (2 * t + 1) * (D + 8) + vc);
        const uint16_t v1a = *reinterpret_cast<const uint16_t*>(sh_v + (8 + 2 * t) * (D + 8) + vc);
        const uint16_t v1b = *reinterpret_cast<const uint16_t*>(sh_v + (8 + 2 * t + 1) * (D + 8) + vc);
        const uint32_t vb0 = (uint32_t)v0a | ((uint32_t)v0b << 16);
        const uint32_t vb1 = (uint32_t)v1a | ((uint32_t)v1b << 16);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
            : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(vb0), "r"(vb1)
        );
    }
    __syncthreads();
}

// ============================================================================
// Ampere sm_86 Tensor Core Cold + Sink Prefill Attention (`rows >= 16`, `total_splits == 1`)
// ============================================================================
// Cooperatively dequantizes 16 cold tokens into BF16 SMEM once and reuses across
// all 16 query rows via `mma.sync.m16n8k16` (4 warps split `D` into `D/4` each).
// `MODE`: 0 = Int8, 1 = WhtQ4, 4 = KVarN2Nested (full 6-bit nested decode).
// Launch: grid((rows + 15) / 16, nh_q, n_splits), block(128, 1, 1)
template <int D, int MODE>
__device__ __forceinline__ void attend_cold_tc_impl(
    const __nv_bfloat16* __restrict__ q,
    int32_t q_row_stride,
    const __nv_bfloat16* __restrict__ sink_k,
    const __nv_bfloat16* __restrict__ sink_v,
    const void* __restrict__ cold_k_q,
    const void* __restrict__ cold_k_s,
    const void* __restrict__ cold_v_q,
    const void* __restrict__ cold_v_s,
    const uint8_t* __restrict__ cold_k_ref,
    const uint8_t* __restrict__ cold_v_ref,
    float* __restrict__ out_m, // [rows, nh_q, total_splits]
    float* __restrict__ out_l, // [rows, nh_q, total_splits]
    float* __restrict__ out_o, // [rows, nh_q, total_splits, D]
    int32_t rows,
    int32_t nh_q,
    int32_t nh_kv,
    int32_t n_sink,
    int32_t cold_len,
    int32_t n_splits,
    int32_t total_splits,
    float scale,
    const int32_t* __restrict__ ctrl_ptr,
    float* __restrict__ tile_max_out,
    int32_t tile_max_stride,
    const int32_t* __restrict__ sparse_tiles,
    int32_t n_sparse_tiles,
    int32_t sparse_row_start
) {
    constexpr bool ROTATED = (MODE == 1 || MODE == 4);
    const int r0 = blockIdx.x * 16;
    const int h = blockIdx.y;
    const int sp = blockIdx.z;
    if (r0 >= rows || h >= nh_q || sp >= n_splits) return;
    if (ctrl_ptr != nullptr) {
        cold_len = ctrl_ptr[1];
        n_sink = ctrl_ptr[3];
    }

    constexpr int E = D / 32;
    constexpr int D_W = D / 4;
    constexpr int K_STEPS = D_W / 16;
    constexpr int N_TILES = D_W / 8;

    const int q_rows = min(16, rows - r0);
    const int kh = h / (nh_q / nh_kv);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = warp * D_W;
    const int h_sub = lane >> 4;
    const int kk_lane = lane & 15;
    const int qr0 = warp * 4 + h_sub * 2;

    union SmemKVOrO {
        struct {
            uint16_t k[16][D];
            uint16_t v[16][D + 8];
        } kv;
        float o[16][D];
    };
    __shared__ SmemKVOrO smem;
    __shared__ float sh_s_part[4][16][16];
    __shared__ __nv_bfloat16 sh_p[16][16];
    __shared__ float sh_alpha[16];
    __shared__ float sh_row_max[16];

    __nv_bfloat16* sh_k = reinterpret_cast<__nv_bfloat16*>(&smem.kv.k[0][0]);
    __nv_bfloat16* sh_v = reinterpret_cast<__nv_bfloat16*>(&smem.kv.v[0][0]);

    uint32_t q_frag[K_STEPS][4];
    float o_acc[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) o_acc[nt][c] = 0.0f;
    }
    float m_max[2] = {-1e30f, -1e30f};
    float l_sum[2] = {0.0f, 0.0f};

    auto load_q = [&](bool rotate) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rl = warp * 4 + i;
            if (rl < q_rows) {
                const __nv_bfloat16* qsrc = q + (size_t)(r0 + rl) * (size_t)q_row_stride + (size_t)h * (size_t)D;
                if (rotate) {
                    float q_tmp[E];
                    load_bf16_vec<E>(qsrc, q_tmp, lane);
                    rht_fwd<E>(q_tmp, lane);
                    store_bf16_vec<E>(sh_k + rl * D, q_tmp, lane);
                } else {
                    copy_bf16_vec<E>(sh_k + rl * D, qsrc, lane);
                }
            } else {
                zero_bf16_vec<E>(sh_k + rl * D, lane);
            }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int k0 = c0 + ks * 16 + 2 * t;
            q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(sh_k + g * D + k0);
            q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(sh_k + (g + 8) * D + k0);
            q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(sh_k + g * D + k0 + 8);
            q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(sh_k + (g + 8) * D + k0 + 8);
        }
        __syncthreads();
    };

    // 1. Cold compressed archive loop (in rotated space if ROTATED), sharded across `blockIdx.z`.
    //    Supports both exact full-cold verification (optionally recording per-64-key-tile max logits
    //    into `tile_max_out`) and sparse cold drafting (`sparse_tiles`, `64` keys/tile) for rows >= `sparse_row_start`.
    const bool use_sparse = (sparse_tiles != nullptr)
        && (n_sparse_tiles > 0)
        && (r0 >= sparse_row_start)
        && (cold_len > n_sparse_tiles * 64);
    const bool record_tile_max = (tile_max_out != nullptr)
        && (tile_max_stride > 0)
        && !use_sparse
        && (sparse_row_start == 0 || r0 < sparse_row_start);

    bool did_cold = false;
    auto run_cold_block_16 = [&](int cb, int valid_keys, float* tmax_dst) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kk = warp * 4 + i;
            const int ci = cb + kk;
            if (kk < valid_keys) {
                const size_t c_idx = (size_t)ci * (size_t)nh_kv + (size_t)kh;
                float kf[E], vf[E];
                if constexpr (MODE == 1) {
                    dequant_q4_gs32<D>(
                        static_cast<const uint8_t*>(cold_k_q) + c_idx * (size_t)(D / 2),
                        static_cast<const half2*>(cold_k_s) + c_idx * (size_t)E,
                        kf,
                        lane
                    );
                    dequant_q4_gs32<D>(
                        static_cast<const uint8_t*>(cold_v_q) + c_idx * (size_t)(D / 2),
                        static_cast<const half2*>(cold_v_s) + c_idx * (size_t)E,
                        vf,
                        lane
                    );
                } else if constexpr (MODE == 4) {
                    dequant_kvarn2_6b_gs64<D>(
                        static_cast<const uint8_t*>(cold_k_q) + c_idx * (size_t)(D / 4),
                        cold_k_ref ? (cold_k_ref + c_idx * (size_t)(D / 2)) : nullptr,
                        static_cast<const half2*>(cold_k_s) + c_idx * (size_t)(D / 64),
                        kf,
                        lane
                    );
                    dequant_kvarn2_6b_gs64<D>(
                        static_cast<const uint8_t*>(cold_v_q) + c_idx * (size_t)(D / 4),
                        cold_v_ref ? (cold_v_ref + c_idx * (size_t)(D / 2)) : nullptr,
                        static_cast<const half2*>(cold_v_s) + c_idx * (size_t)(D / 64),
                        vf,
                        lane
                    );
                } else {
                    const float ksc = __ldg(static_cast<const float*>(cold_k_s) + c_idx);
                    const float vsc = __ldg(static_cast<const float*>(cold_v_s) + c_idx);
                    dequant_int8_vec<D>(static_cast<const int8_t*>(cold_k_q) + c_idx * (size_t)D, ksc, kf, lane);
                    dequant_int8_vec<D>(static_cast<const int8_t*>(cold_v_q) + c_idx * (size_t)D, vsc, vf, lane);
                }
                store_bf16_vec<E>(sh_k + kk * D, kf, lane);
                store_bf16_vec<E>(sh_v + kk * (D + 8), vf, lane);
            } else {
                zero_bf16_vec<E>(sh_k + kk * D, lane);
                zero_bf16_vec<E>(sh_v + kk * (D + 8), lane);
            }
        }
        __syncthreads();
        tc_step_16<D>(
            q_frag, sh_k, sh_v, sh_s_part, sh_p, sh_alpha, sh_row_max,
            o_acc, m_max, l_sum, q_rows, valid_keys, scale, warp, lane, tmax_dst
        );
    };

    if (use_sparse) {
        const int n_sub = n_sparse_tiles * 4;
        const int sub_per_sp = (n_sub + n_splits - 1) / n_splits;
        const int sb0 = min(n_sub, sp * sub_per_sp);
        const int sb1 = min(n_sub, (sp + 1) * sub_per_sp);
        if (sb0 < sb1) {
            did_cold = true;
            load_q(ROTATED);
            const int32_t* kh_tiles = sparse_tiles + (size_t)kh * (size_t)n_sparse_tiles;
            for (int sb = sb0; sb < sb1; ++sb) {
                const int tile_idx = kh_tiles[sb >> 2];
                if (tile_idx < 0) continue;
                const int cb = tile_idx * 64 + (sb & 3) * 16;
                if (cb >= cold_len) continue;
                run_cold_block_16(cb, min(16, cold_len - cb), nullptr);
            }
        }
    } else {
        const int n_tiles = (cold_len + 15) >> 4;
        const int tiles_per_sp = (n_tiles + n_splits - 1) / n_splits;
        const int cb_beg = min(cold_len, sp * tiles_per_sp * 16);
        const int cb_end = min(cold_len, (sp + 1) * tiles_per_sp * 16);
        if (cb_beg < cb_end) {
            did_cold = true;
            load_q(ROTATED);
            for (int cb = cb_beg; cb < cb_end; cb += 16) {
                const int tile64 = cb >> 6;
                float* tmax_dst = (record_tile_max && tile64 < tile_max_stride)
                    ? (tile_max_out + (size_t)kh * (size_t)tile_max_stride + (size_t)tile64)
                    : nullptr;
                run_cold_block_16(cb, min(16, cb_end - cb), tmax_dst);
            }
        }
    }

    if (did_cold) {
        if constexpr (ROTATED) {
            // Unrotate FP32 accumulator ONCE in-place via unioned `smem.o`.
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int oc = c0 + nt * 8 + 2 * t;
                smem.o[g][oc]         = o_acc[nt][0];
                smem.o[g][oc + 1]     = o_acc[nt][1];
                smem.o[g + 8][oc]     = o_acc[nt][2];
                smem.o[g + 8][oc + 1] = o_acc[nt][3];
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rl = warp * 4 + i;
                if (rl < q_rows) {
                    float o_reg[E];
                    float* op = &smem.o[rl][lane * E];
#pragma unroll
                    for (int j = 0; j < E; ++j) o_reg[j] = op[j];
                    rht_inv<E>(o_reg, lane);
#pragma unroll
                    for (int j = 0; j < E; ++j) op[j] = o_reg[j];
                }
            }
            __syncthreads();
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int oc = c0 + nt * 8 + 2 * t;
                o_acc[nt][0] = smem.o[g][oc];
                o_acc[nt][1] = smem.o[g][oc + 1];
                o_acc[nt][2] = smem.o[g + 8][oc];
                o_acc[nt][3] = smem.o[g + 8][oc + 1];
            }
            __syncthreads();
        }
    }

    // 2. Fold exact unrotated BF16 sinks `0 .. n_sink` into `(m_max, l_sum, o_acc)` on split 0 only.
    if (sp == 0 && n_sink > 0) {
        if constexpr (ROTATED) {
            load_q(false);
        } else if (!did_cold) {
            load_q(false);
        }
        for (int sb = 0; sb < n_sink; sb += 16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kk = warp * 4 + i;
                const int s = sb + kk;
                if (s < n_sink) {
                    const size_t soff = ((size_t)s * (size_t)nh_kv + (size_t)kh) * (size_t)D;
                    copy_bf16_vec<E>(sh_k + kk * D, sink_k + soff, lane);
                    copy_bf16_vec<E>(sh_v + kk * (D + 8), sink_v + soff, lane);
                } else {
                    zero_bf16_vec<E>(sh_k + kk * D, lane);
                    zero_bf16_vec<E>(sh_v + kk * (D + 8), lane);
                }
            }
            __syncthreads();
            tc_step_16<D>(
                q_frag, sh_k, sh_v, sh_s_part, sh_p, sh_alpha, sh_row_max,
                o_acc, m_max, l_sum, q_rows, min(16, n_sink - sb), scale, warp, lane, nullptr
            );
        }
    }

    // 3. Store `(out_m, out_l, out_o)` at `((row * nh_q + h) * total_splits + sp)`.
    if (kk_lane == 0) {
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int qr = qr0 + ri;
            if (qr < q_rows) {
                const size_t rh = ((size_t)(r0 + qr) * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)sp;
                out_m[rh] = m_max[ri];
                out_l[rh] = l_sum[ri];
            }
        }
    }
    if (g < q_rows) {
        const size_t rh = ((size_t)(r0 + g) * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)sp;
        float* po = out_o + rh * (size_t)D + c0;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int oc = nt * 8 + 2 * t;
            po[oc]     = o_acc[nt][0];
            po[oc + 1] = o_acc[nt][1];
        }
    }
    if (g + 8 < q_rows) {
        const size_t rh = ((size_t)(r0 + g + 8) * (size_t)nh_q + (size_t)h) * (size_t)total_splits + (size_t)sp;
        float* po = out_o + rh * (size_t)D + c0;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int oc = nt * 8 + 2 * t;
            po[oc]     = o_acc[nt][2];
            po[oc + 1] = o_acc[nt][3];
        }
    }
}

// ============================================================================
// AKV Cache Engineering: In-Place KV Drop (Compaction) + RoPE Repositioning
// ============================================================================
// Copies `count` tokens from `[src_pos0 .. src_pos0 + count)` to `[dst_pos0 .. dst_pos0 + count)`
// (modulo `cap`) across `nh_kv` heads (`head_dim <= 256`), applying exact FP64-phase RoPE rotation
// `R(pos_delta)` on `[rotary_start .. rotary_start + rotary_dim)` when `rotary_dim > 0 && pos_delta != 0`.
// Launch: grid(count, nh_kv, 1), block(head_dim, 1, 1)
template <typename T>
__device__ __forceinline__ void kv_compact_repos_impl(
    T* k_buf,
    T* v_buf,
    int32_t src_pos0,
    int32_t dst_pos0,
    int32_t pos_delta,
    int32_t count,
    int32_t nh_kv,
    int32_t head_dim,
    int32_t cap,
    int32_t rotary_start,
    int32_t rotary_dim,
    int32_t interleaved,
    double rope_theta,
    float rope_scale
) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= count || kh >= nh_kv || d >= head_dim) return;

    const int src_slot = (src_pos0 + t) % cap;
    const int dst_slot = (dst_pos0 + t) % cap;
    const size_t src_base = ((size_t)src_slot * (size_t)nh_kv + (size_t)kh) * (size_t)head_dim;
    const size_t dst_base = ((size_t)dst_slot * (size_t)nh_kv + (size_t)kh) * (size_t)head_dim;

    if (dst_slot != src_slot && v_buf != nullptr) {
        v_buf[dst_base + (size_t)d] = v_buf[src_base + (size_t)d];
    }

    const int r_end = rotary_start + rotary_dim;
    const bool do_rot = (rotary_dim > 0 && pos_delta != 0);
    if (!do_rot) {
        if (dst_slot != src_slot) {
            k_buf[dst_base + (size_t)d] = k_buf[src_base + (size_t)d];
        }
        return;
    }

    __shared__ float k_sh[256];
    const T raw_k = k_buf[src_base + (size_t)d];
    float kv;
    if constexpr (std::is_same_v<T, half>) {
        kv = __half2float(raw_k);
    } else {
        kv = __bfloat162float(raw_k);
    }
    k_sh[d] = kv;
    __syncthreads();

    if (d >= rotary_start && d < r_end) {
        const int rd = d - rotary_start;
        const int half_rot = rotary_dim >> 1;
        int pair_i;
        float k0, k1;
        bool is_first;
        if (interleaved != 0) {
            pair_i = rd >> 1;
            is_first = ((rd & 1) == 0);
            const int partner = is_first ? (d + 1) : (d - 1);
            k0 = is_first ? kv : k_sh[partner];
            k1 = is_first ? k_sh[partner] : kv;
        } else {
            is_first = (rd < half_rot);
            pair_i = is_first ? rd : (rd - half_rot);
            const int partner = is_first ? (d + half_rot) : (d - half_rot);
            k0 = is_first ? kv : k_sh[partner];
            k1 = is_first ? k_sh[partner] : kv;
        }
        const double inv_freq = pow(rope_theta, -2.0 * (double)pair_i / (double)rotary_dim);
        const double angle = (double)pos_delta * (double)rope_scale * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        const float c = (float)c_d;
        const float s = (float)s_d;
        const float out_k = is_first ? (k0 * c - k1 * s) : (k1 * c + k0 * s);
        if constexpr (std::is_same_v<T, half>) {
            k_buf[dst_base + (size_t)d] = __float2half_rn(out_k);
        } else {
            k_buf[dst_base + (size_t)d] = __float2bfloat16_rn(out_k);
        }
    } else if (dst_slot != src_slot) {
        k_buf[dst_base + (size_t)d] = raw_k;
    }
}

} // namespace m3tis_tkv

extern "C" {

// 1. Copy raw 16-bit sink tokens (`pos < n_sink`) from hot circular buffer into pinned `sink_k`/`sink_v`.
// Launch: grid(count, nh_kv, 1), block(min(256, D), 1, 1)
__global__ void __launch_bounds__(256) m3tis_tiered_kv_copy_sinks(
    const uint16_t* __restrict__ hot_k,
    const uint16_t* __restrict__ hot_v,
    uint16_t* __restrict__ sink_k,
    uint16_t* __restrict__ sink_v,
    int32_t pos0,
    int32_t count,
    int32_t nh_kv,
    int32_t head_dim,
    int32_t hot_cap
) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= count || kh >= nh_kv || d >= head_dim) return;
    const int pos = pos0 + t;
    const int h_slot = pos % hot_cap;
    const size_t src = ((size_t)h_slot * (size_t)nh_kv + (size_t)kh) * (size_t)head_dim + (size_t)d;
    const size_t dst = ((size_t)pos * (size_t)nh_kv + (size_t)kh) * (size_t)head_dim + (size_t)d;
    sink_k[dst] = hot_k[src];
    sink_v[dst] = hot_v[src];
}

// 2. Evict hot BF16 ring slots -> cold archive (WhtQ4 or Int8) for D in {64, 128, 256}.
// Launch: grid(n_evict, nh_kv, 1), block(32, 1, 1)
#define DEFINE_EVICT(NAME, D, USE_Q4, T) \
__global__ void __launch_bounds__(32) NAME( \
    const T* __restrict__ hot_k, \
    const T* __restrict__ hot_v, \
    void* __restrict__ cold_k_q, \
    void* __restrict__ cold_k_s, \
    void* __restrict__ cold_v_q, \
    void* __restrict__ cold_v_s, \
    int32_t evict_pos0, \
    int32_t n_evict, \
    int32_t n_sink, \
    int32_t nh_kv, \
    int32_t hot_cap \
) { \
    m3tis_tkv::evict_impl<D, USE_Q4>( \
        hot_k, hot_v, cold_k_q, cold_k_s, cold_v_q, cold_v_s, \
        evict_pos0, n_evict, n_sink, nh_kv, hot_cap); \
}

DEFINE_EVICT(m3tis_tiered_kv_evict_q4_64,    64,  true, __nv_bfloat16)
DEFINE_EVICT(m3tis_tiered_kv_evict_q4_128,   128, true, __nv_bfloat16)
DEFINE_EVICT(m3tis_tiered_kv_evict_q4_256,   256, true, __nv_bfloat16)
DEFINE_EVICT(m3tis_tiered_kv_evict_int8_64,  64,  false, __nv_bfloat16)
DEFINE_EVICT(m3tis_tiered_kv_evict_int8_128, 128, false, __nv_bfloat16)
DEFINE_EVICT(m3tis_tiered_kv_evict_int8_256, 256, false, __nv_bfloat16)
DEFINE_EVICT(m3tis_tiered_kv_evict_f16_q4_64,    64,  true, half)
DEFINE_EVICT(m3tis_tiered_kv_evict_f16_q4_128,   128, true, half)
DEFINE_EVICT(m3tis_tiered_kv_evict_f16_q4_256,   256, true, half)
DEFINE_EVICT(m3tis_tiered_kv_evict_f16_int8_64,  64,  false, half)
DEFINE_EVICT(m3tis_tiered_kv_evict_f16_int8_128, 128, false, half)
DEFINE_EVICT(m3tis_tiered_kv_evict_f16_int8_256, 256, false, half)

#define DEFINE_EVICT_KVARN2(NAME, D, T) \
__global__ void __launch_bounds__(32) NAME( \
    const T* __restrict__ hot_k, \
    const T* __restrict__ hot_v, \
    void* __restrict__ cold_k_q, \
    void* __restrict__ cold_k_s, \
    void* __restrict__ cold_v_q, \
    void* __restrict__ cold_v_s, \
    uint8_t* __restrict__ cold_k_ref, \
    uint8_t* __restrict__ cold_v_ref, \
    int32_t evict_pos0, \
    int32_t n_evict, \
    int32_t n_sink, \
    int32_t nh_kv, \
    int32_t hot_cap \
) { \
    m3tis_tkv::evict_kvarn2_impl<D>( \
        hot_k, hot_v, cold_k_q, cold_k_s, cold_v_q, cold_v_s, cold_k_ref, cold_v_ref, \
        evict_pos0, n_evict, n_sink, nh_kv, hot_cap); \
}

DEFINE_EVICT_KVARN2(m3tis_tiered_kv_evict_kvarn2_64,      64,  __nv_bfloat16)
DEFINE_EVICT_KVARN2(m3tis_tiered_kv_evict_kvarn2_128,     128, __nv_bfloat16)
DEFINE_EVICT_KVARN2(m3tis_tiered_kv_evict_kvarn2_256,     256, __nv_bfloat16)
DEFINE_EVICT_KVARN2(m3tis_tiered_kv_evict_f16_kvarn2_64,  64,  half)
DEFINE_EVICT_KVARN2(m3tis_tiered_kv_evict_f16_kvarn2_128, 128, half)
DEFINE_EVICT_KVARN2(m3tis_tiered_kv_evict_f16_kvarn2_256, 256, half)

// 3. 4-Row-Tiled Split-K Cold + Sink Attention for D in {64, 128, 256} (both Decode & Prefill!).
// Launch: grid(n_cold_splits, (nh_q + 3) / 4, (rows + 3) / 4), block(32, 4, 1)
#define DEFINE_ATTEND(NAME, D, USE_Q4) \
__global__ void __launch_bounds__(128, 2) NAME( \
    const __nv_bfloat16* __restrict__ q, \
    int32_t q_row_stride, \
    const __nv_bfloat16* __restrict__ sink_k, \
    const __nv_bfloat16* __restrict__ sink_v, \
    const void* __restrict__ cold_k_q, \
    const void* __restrict__ cold_k_s, \
    const void* __restrict__ cold_v_q, \
    const void* __restrict__ cold_v_s, \
    float* __restrict__ part_m, \
    float* __restrict__ part_l, \
    float* __restrict__ part_o, \
    int32_t rows, \
    int32_t nh_q, \
    int32_t nh_kv, \
    int32_t n_sink, \
    int32_t cold_len, \
    int32_t n_cold_splits, \
    int32_t total_splits, \
    float scale, \
    const int32_t* __restrict__ ctrl_ptr \
) { \
    m3tis_tkv::attend_cold_splitk_impl<D, USE_Q4>( \
        q, q_row_stride, sink_k, sink_v, cold_k_q, cold_k_s, cold_v_q, cold_v_s, \
        part_m, part_l, part_o, rows, nh_q, nh_kv, n_sink, cold_len, \
        n_cold_splits, total_splits, scale, ctrl_ptr); \
}

DEFINE_ATTEND(m3tis_tiered_kv_attend_q4_64,    64,  true)
DEFINE_ATTEND(m3tis_tiered_kv_attend_q4_128,   128, true)
DEFINE_ATTEND(m3tis_tiered_kv_attend_q4_256,   256, true)
DEFINE_ATTEND(m3tis_tiered_kv_attend_int8_64,  64,  false)
DEFINE_ATTEND(m3tis_tiered_kv_attend_int8_128, 128, false)
DEFINE_ATTEND(m3tis_tiered_kv_attend_int8_256, 256, false)

#define DEFINE_ATTEND_KVARN2(NAME, D) \
__global__ void __launch_bounds__(128, 2) NAME( \
    const __nv_bfloat16* __restrict__ q, \
    int32_t q_row_stride, \
    const __nv_bfloat16* __restrict__ sink_k, \
    const __nv_bfloat16* __restrict__ sink_v, \
    const void* __restrict__ cold_k_q, \
    const void* __restrict__ cold_k_s, \
    const void* __restrict__ cold_v_q, \
    const void* __restrict__ cold_v_s, \
    const uint8_t* __restrict__ cold_k_ref, \
    const uint8_t* __restrict__ cold_v_ref, \
    float* __restrict__ part_m, \
    float* __restrict__ part_l, \
    float* __restrict__ part_o, \
    int32_t rows, \
    int32_t nh_q, \
    int32_t nh_kv, \
    int32_t n_sink, \
    int32_t cold_len, \
    int32_t n_cold_splits, \
    int32_t total_splits, \
    float scale, \
    const int32_t* __restrict__ ctrl_ptr \
) { \
    m3tis_tkv::attend_cold_splitk_kvarn2_impl<D>( \
        q, q_row_stride, sink_k, sink_v, cold_k_q, cold_k_s, cold_v_q, cold_v_s, \
        cold_k_ref, cold_v_ref, part_m, part_l, part_o, rows, nh_q, nh_kv, n_sink, \
        cold_len, n_cold_splits, total_splits, scale, ctrl_ptr); \
}

DEFINE_ATTEND_KVARN2(m3tis_tiered_kv_attend_kvarn2_64,  64)
DEFINE_ATTEND_KVARN2(m3tis_tiered_kv_attend_kvarn2_128, 128)
DEFINE_ATTEND_KVARN2(m3tis_tiered_kv_attend_kvarn2_256, 256)

// 3b. Ampere sm_86 Tensor Core Cold + Sink Attention for D in {64, 128, 256} (`rows >= 16`).
// Supports dynamic `ctrl_ptr` (CUDA Graph), per-64-key-tile max logit recording (`tile_max_out`),
// and sparse cold draft attention (`sparse_tiles` for rows >= `sparse_row_start`).
// Launch: grid((rows + 15) / 16, nh_q, n_splits), block(128, 1, 1)
#define DEFINE_ATTEND_TC(NAME, D, MODE) \
__global__ void __launch_bounds__(128) NAME( \
    const __nv_bfloat16* __restrict__ q, \
    int32_t q_row_stride, \
    const __nv_bfloat16* __restrict__ sink_k, \
    const __nv_bfloat16* __restrict__ sink_v, \
    const void* __restrict__ cold_k_q, \
    const void* __restrict__ cold_k_s, \
    const void* __restrict__ cold_v_q, \
    const void* __restrict__ cold_v_s, \
    float* __restrict__ out_m, \
    float* __restrict__ out_l, \
    float* __restrict__ out_o, \
    int32_t rows, \
    int32_t nh_q, \
    int32_t nh_kv, \
    int32_t n_sink, \
    int32_t cold_len, \
    int32_t n_splits, \
    int32_t total_splits, \
    float scale, \
    const int32_t* __restrict__ ctrl_ptr, \
    float* __restrict__ tile_max_out, \
    int32_t tile_max_stride, \
    const int32_t* __restrict__ sparse_tiles, \
    int32_t n_sparse_tiles, \
    int32_t sparse_row_start \
) { \
    m3tis_tkv::attend_cold_tc_impl<D, MODE>( \
        q, q_row_stride, sink_k, sink_v, cold_k_q, cold_k_s, cold_v_q, cold_v_s, \
        nullptr, nullptr, out_m, out_l, out_o, rows, nh_q, nh_kv, n_sink, cold_len, \
        n_splits, total_splits, scale, ctrl_ptr, tile_max_out, tile_max_stride, \
        sparse_tiles, n_sparse_tiles, sparse_row_start); \
}

DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_q4_64,    64,  1)
DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_q4_128,   128, 1)
DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_q4_256,   256, 1)
DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_int8_64,  64,  0)
DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_int8_128, 128, 0)
DEFINE_ATTEND_TC(m3tis_tiered_kv_attend_tc_int8_256, 256, 0)

#define DEFINE_ATTEND_TC_KVARN2(NAME, D) \
__global__ void __launch_bounds__(128) NAME( \
    const __nv_bfloat16* __restrict__ q, \
    int32_t q_row_stride, \
    const __nv_bfloat16* __restrict__ sink_k, \
    const __nv_bfloat16* __restrict__ sink_v, \
    const void* __restrict__ cold_k_q, \
    const void* __restrict__ cold_k_s, \
    const void* __restrict__ cold_v_q, \
    const void* __restrict__ cold_v_s, \
    const uint8_t* __restrict__ cold_k_ref, \
    const uint8_t* __restrict__ cold_v_ref, \
    float* __restrict__ out_m, \
    float* __restrict__ out_l, \
    float* __restrict__ out_o, \
    int32_t rows, \
    int32_t nh_q, \
    int32_t nh_kv, \
    int32_t n_sink, \
    int32_t cold_len, \
    int32_t n_splits, \
    int32_t total_splits, \
    float scale, \
    const int32_t* __restrict__ ctrl_ptr, \
    float* __restrict__ tile_max_out, \
    int32_t tile_max_stride, \
    const int32_t* __restrict__ sparse_tiles, \
    int32_t n_sparse_tiles, \
    int32_t sparse_row_start \
) { \
    m3tis_tkv::attend_cold_tc_impl<D, 4>( \
        q, q_row_stride, sink_k, sink_v, cold_k_q, cold_k_s, cold_v_q, cold_v_s, \
        cold_k_ref, cold_v_ref, out_m, out_l, out_o, rows, nh_q, nh_kv, n_sink, cold_len, \
        n_splits, total_splits, scale, ctrl_ptr, tile_max_out, tile_max_stride, \
        sparse_tiles, n_sparse_tiles, sparse_row_start); \
}

DEFINE_ATTEND_TC_KVARN2(m3tis_tiered_kv_attend_tc_kvarn2_64,  64)
DEFINE_ATTEND_TC_KVARN2(m3tis_tiered_kv_attend_tc_kvarn2_128, 128)
DEFINE_ATTEND_TC_KVARN2(m3tis_tiered_kv_attend_tc_kvarn2_256, 256)

// 4. Reduce `n_splits` partial softmax states into a single `(out_m, out_l, out_o)` per `(row, head)`.
// Used when prefill tail `rows` is small (e.g. 9..32) so split-K saturates all SMs on long cold archives!
// Launch: grid(rows, nh_q, 1), block(D, 1, 1) (D <= 256)
__global__ void __launch_bounds__(256) m3tis_tiered_kv_reduce_splits(
    const float* __restrict__ part_m, // [rows, nh_q, n_splits]
    const float* __restrict__ part_l, // [rows, nh_q, n_splits]
    const float* __restrict__ part_o, // [rows, nh_q, n_splits, D]
    float* __restrict__ out_m,        // [rows, nh_q]
    float* __restrict__ out_l,        // [rows, nh_q]
    float* __restrict__ out_o,        // [rows, nh_q, D]
    int32_t rows,
    int32_t nh_q,
    int32_t n_splits,
    int32_t D
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (r >= rows || h >= nh_q || d >= D) return;

    const size_t rh = (size_t)r * (size_t)nh_q + (size_t)h;
    const size_t base = rh * (size_t)n_splits;
    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[base + s] > 0.0f) {
            m_max = fmaxf(m_max, part_m[base + s]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float w = expf(part_m[base + s] - m_max);
            l_tot = fmaf(w, ls, l_tot);
            o_tot = fmaf(w, part_o[(base + (size_t)s) * (size_t)D + (size_t)d], o_tot);
        }
    }
    if (d == 0) {
        out_m[rh] = m_max;
        out_l[rh] = l_tot;
    }
    out_o[rh * (size_t)D + (size_t)d] = o_tot;
}

// 5. AKV Cache Engineering: In-Place KV Drop (Compaction) + RoPE Repositioning (arXiv:2610.28577).
// Launch: grid(count, nh_kv, 1), block(head_dim, 1, 1)
__global__ void __launch_bounds__(256) m3tis_kv_compact_repos_bf16(
    __nv_bfloat16* k_buf,
    __nv_bfloat16* v_buf,
    int32_t src_pos0,
    int32_t dst_pos0,
    int32_t pos_delta,
    int32_t count,
    int32_t nh_kv,
    int32_t head_dim,
    int32_t cap,
    int32_t rotary_start,
    int32_t rotary_dim,
    int32_t interleaved,
    double rope_theta,
    float rope_scale
) {
    m3tis_tkv::kv_compact_repos_impl<__nv_bfloat16>(
        k_buf, v_buf, src_pos0, dst_pos0, pos_delta, count, nh_kv, head_dim, cap,
        rotary_start, rotary_dim, interleaved, rope_theta, rope_scale
    );
}

__global__ void __launch_bounds__(256) m3tis_kv_compact_repos_f16(
    half* k_buf,
    half* v_buf,
    int32_t src_pos0,
    int32_t dst_pos0,
    int32_t pos_delta,
    int32_t count,
    int32_t nh_kv,
    int32_t head_dim,
    int32_t cap,
    int32_t rotary_start,
    int32_t rotary_dim,
    int32_t interleaved,
    double rope_theta,
    float rope_scale
) {
    m3tis_tkv::kv_compact_repos_impl<half>(
        k_buf, v_buf, src_pos0, dst_pos0, pos_delta, count, nh_kv, head_dim, cap,
        rotary_start, rotary_dim, interleaved, rope_theta, rope_scale
    );
}

} // extern "C"
