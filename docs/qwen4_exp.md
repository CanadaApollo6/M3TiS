# Milestone 6: Qwen3.8-Flash-Next (`qwen4_exp`)

Goal: run `turboderp/Qwen3.8-Flash-Next-exl3` (2.68 bpw, 125B-A6B) on one RTX 3090 + 62 GB RAM the M3TiS
way. Routed experts live in a VRAM cache backed by pinned RAM, the 52 GB n-gram table stays on NVMe, and only
the per-turn working set touches the GPU.

## Tier plan (measured, `tools/qwen4_exp_workingset.py`)

Five real Pi agent transcripts of 6,144 tokens each, routed by the exllamav3 reference:

| Fact | Value |
|---|---|
| Routed expert at 2.68 bpw (gate+up+down) | 1.56 MiB; 48 x 512 = 37.5 GiB |
| Non-expert weights | dense 3.4 GiB + head 0.44 GiB (VRAM); embed 1.18 GiB (host) |
| Experts touched per layer over one transcript | 486 / 512 |
| Decode hit rate, LRU 192 / 224 slots per layer | 91.6% (14.1 GiB) / 93.6% (16.4 GiB) |
| Static hottest-expert pin set, same VRAM | 8-13 points worse than LRU |
| Layer 0 at 192 slots | 74% (outlier): pin all 512 (0.78 GiB) |
| Distinct experts per 1024-token prefill chunk | 397 / 512 |
| N-gram rows | 16 x 162 B per token, 53% already read earlier, 5-11 MB per transcript |

Tiers: VRAM = dense weights + head + KV + expert cache (192-224 slots per layer, layer 0 whole). Pinned RAM =
remaining experts (~21-23 GiB) + n-gram row cache (256 MB). NVMe = n-gram table, the `.m3tis` expert pack
(cold start only).

## Architecture facts the engine must match

Source of truth: exllamav3 1.6.9 (`architecture/qwen4_exp.py`, `modules/hyperconnections.py`, `modules/ple.py`,
`modules/ngram_embedding.py`, `modules/qsa_indexer.py`), cross-checked with HF `modeling_qwen4_exp.py`.

- 48 layers; layer i is full attention when i % 4 == 3 (12 layers), else Gated DeltaNet. Every layer is MoE.
- Residual = 4 fp32 hyper-connection streams, created as 4 copies of the fp32 embedding. No input layernorm,
  no final norm.
- Hyper-connection site (attn and mlp per layer, plus the final mixer):
  `n_h = rms(x_h) * (1 + W_h)` per stream (eps 1e-6), `nf = concat(n_h)` (10240),
  `w = sigmoid(up(silu(down(nf) / 4)))` (10240 -> 320 -> 10240, f16 weights),
  `y = mean_h(w_h * n_h)` (fp16 to the sublayer), `post = 2 * sigmoid(inject(nf) / 4)` (4),
  then `x_h += post_h * sublayer(y)`. Final mixer: same `y`, no `post`, into `lm_head` (EXL3 6 bpw).
- GDN: split `in_proj_qkv` (q 2048 | k 2048 | v 6144) + `in_proj_z` 6144 + f16 `in_proj_a/b` [48, 2560];
  16 k heads / 48 v heads x 128; conv 4 + SiLU; output gate is **sigmoid** (Qwen3.5 uses SiLU); plain-weight
  gated RMSNorm.
- Full attention: `q_proj` 24 heads x (256 query | 256 gate) interleaved per head, 2 KV heads x 256, q/k
  RMSNorm (1+w), NeoX RoPE on the first 64 dims, theta 1e7 (mrope collapses to 1-D for text), scale 1/16,
  `o *= sigmoid(gate)`.
- QSA indexer: `index_qk_proj` 2560 -> 4 x 128 q + 1 x 128 raw k. Keys pooled per 4-token block
  (mean, `k_layernorm`, RoPE at the block start); score = sum over 4 heads of relu(q . k) / sqrt(128) in fp32;
  keep top min(512, blocks) complete blocks + the partial tail. Exactly dense attention up to 2051 tokens.
- MoE: router logits in fp32 from f16 `gate.weight` [512, 2560]; top-10 then softmax over the 10; SwiGLU
  experts at 640; shared expert (640) times sigmoid(`shared_expert_gate`). Experts Q3 in layers 0-3 and 44-47, Q2.5 in
  layers 4-43 (EXL3 `mul1` codebook, trellis last dim 40 = half-bit width k2 = 5).
- PLE before block 1 (`layers.1.ple`): n-gram embedding e (16 heads x 160, hashed 2- and 3-grams of token ids,
  eos-segmented, K=8 `mul1` ring rows + head bias), `key = norm_key(key_proj(e))`, `value = value_proj(e)`,
  `q = norm_query(streams)`, gate per stream = signed-sqrt((key_h . q_h) / sqrt(2560)), `gated_h =
  sigmoid(gate_h) * value`, `streams += gated + silu(conv1d_k4_dil3(norm_conv(gated)))` (conv state 9 cols).
- MTP: one QSA block with its own mixer; input combine is unverified upstream. Out of scope until phase 4.

## Module layout

New family file `crates/m3tis-models/src/qwen4_exp.rs`, following the per-family convention of `glm53.rs`,
`qwen35_moe.rs` and `inkling2.rs`. Hyper-connection streams change the residual everywhere in the forward, so
threading them through `qwen35_moe.rs` would branch its 9k lines; reuse its kernels instead.

| Piece | Reused | New |
|---|---|---|
| EXL3 dense linears (qkv, z, out, q/k/v/o, indexer, shared expert, lm_head) | `exl3_dense` / `linear_exl3` | - |
| Routed experts | `TieredExpertPool`, `.m3tis` pack (`tools/m3tis_pack.py`, PK3 for half-bit widths), `exl3_moe` | odd `k2` (2.5 bpw) support in `exl3_moe.cu`, `exl3_dense.cu`, `exl3_ref.rs` |
| GDN | `Qwen35Ops` conv1d + `gdn_step` (16/48 heads, groups 3) | sigmoid mode for `rmsnorm_gated` |
| Full attention | `qkv_prep_rope_kv`, `gqa_*_gated`, `TieredKvLayer` | QSA indexer + block-sparse attend (phase 3) |
| Router | `softmax_topk` on fp32 logits | f16-weight fp32-accum GEMV (router + shared gate stacked [513, 2560]) |
| Hyper-connections, PLE, n-gram | - | `kernels/qwen4_exp_ops.cu`, `crates/m3tis-cuda/src/qwen4_exp_ops.rs`, n-gram row store on `m3tis-io` |
| Embedding | `EmbedTable` (host) | - |

State owned by `Qwen4ExpState`: GDN conv + recurrent state (36 layers), tiered KV + QSA raw/pooled key planes
(12 layers), PLE conv state [10240, 9] + last 2 token ids, position. Streams are per-chunk scratch, never state.

## Build units (each ends in a check)

Reference: `tools/qwen4_exp_reference.py` dumps per-module outputs (`m<idx>.npy`, the 4-stream stack after each
block), routing (`experts.npy`) and greedy tokens (`argmax.npy`). Module indices: 0 embed, 1 expand, 2 block 0,
3 PLE, 4..50 blocks 1..47, 51 mixer, 52 lm_head. Per-module parity feeds the reference input `m<idx-1>` so a
unit is checked in isolation, then end to end.

0. **Half-bit EXL3.** Odd `k2` in the CPU reference, dense and MoE kernels; random-trellis parity test per
   k2 in 2..16 plus a real Q2.5 expert from the checkpoint against exllamav3's dequant. Pack the experts.
1. **Rust `.npy` reader + parity harness** (`#[ignore]` tests that read `~/.cache/m3tis/reference/qwen4_exp`).
2. **Trunk on layers 0-3** (Q3 experts, no half-bit needed): embed, expand, hc mix/apply, GDN, PLE, full attn
   (dense), router, MoE through the pool. Per-module parity on `smoke2`.
3. **All 48 layers + mixer + lm_head**, single-sequence prefill and decode, `InferenceEngine`, catalog entry,
   chat template. Check: greedy tokens match `argmax.npy` on `smoke2` and `assist`, routing matches
   `experts.npy` up to fp near-ties.
4. **QSA** for contexts > 2051 over the tiered KV. Check: logits tail and argmax on the 6,144-token `agent`
   prompts, scored against the reference's own run-to-run agreement (about 88.5% greedy and 95% routing
   at 2,051 tokens, see `docs/qwen4_exp_unit3.md`), plus agreement on positions with a clear top-two gap.
5. **Speed**: decode CUDA graph, hide misses behind cached experts and the shared expert, layer-0 pin,
   4K prefill chunks, n-gram prefetch at sampling, MTP drafter. Benchmarks on the 3090 need Riel's OK.
