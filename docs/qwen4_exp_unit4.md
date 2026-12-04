# Flash-Next long-context attention

The engine now supports sparse attention in all 12 attention layers and loads with 32,768 tokens of fp16 KV capacity on the RTX 3090. At 6,144 tokens the requested decode check passed on all five prompts. After review the gate compares against exllamav3's own 64-row MoE batching control; all five prompts pass, and across them the engine has 94 clear-margin misses against the control's 101 (see "Acceptance gate after review").

## State and kernel inputs

Each of the 12 full-attention layers owns the following buffers for one sequence. `C` is the context capacity and `R` is the number of rows in the current chunk (1 to 64).

| Buffer | Shape | Lifetime |
| --- | --- | --- |
| Main K and V | two fp16 arrays [C, 2, 256] | Sequence, in TieredKvLayer |
| Raw index keys | fp16 [C, 128] | Sequence, written at absolute token positions |
| Pooled index keys | fp16 [floor(C/4), 128] | Sequence, written as each block completes |
| Index projection | [R, 2560] × EXL3 [640, 2560] transposed → fp16 [R, 5, 128] | Chunk, four queries and one raw key |
| Index queries | fp16 [R, 4, 128] | Chunk, after RMSNorm and partial RoPE |
| Block scores | fp32 [R, floor((position+R)/4)] | Sparse chunk |
| Selected complete blocks | int32 [64, 512], first R rows valid | Reused each sparse chunk, shared across all 24 query heads |

Exllamav3 1.6.9 uses raw and pooled key planes in `QSAIndexer.update_planes`. The engine pools the four raw rows in fp32, rounds the mean to fp16, applies the key RMSNorm, and rotates the first 64 dimensions at the block start. The query uses its own norm and absolute position. Both norms add one to their learned weight.

At query position `p`, only the first `floor((p+1)/4)` blocks can compete. Each score sums four positive parts of fp32 dot products and scales by `1/sqrt(128)`. The kernel keeps at most 512 blocks and breaks score ties by smaller block ID. The existing fp16 gated GQA kernel takes a pointer to the block IDs. Each group of 12 query heads reads one KV head, with head dimension 256. The kernel reads the four KV rows of each chosen block in token order, then reads the 0 to 3 remaining visible tokens directly. For a sparse query it computes the sigmoid and its multiplication with the attention output in fp16. Dense rows retain the unit-3 gate and RoPE arithmetic, including dense rows in a chunk that crosses the boundary. M3TiS retains the partial block's raw index keys until all four rows exist. The exllamav3 paged update also writes a provisional tail pool and rebuilds it when it completes. Both paths exclude that pool from selection. Lengths through 2,051 use the dense calculation.

Exllamav3's non-cached prefill passes its selected IDs to gathered GQA in `QSAIndexer.sparse_attend_nc`. Its partial tail follows the same per-query rule. The Hugging Face implementation computes this mask from each query's visible token indices in `Qwen4ExpTextQSAIndexer.forward`.

## Memory at 32,768 tokens

| Allocation | Per token across 12 attention layers | At 32,768 tokens |
| --- | ---: | ---: |
| fp16 K and V | 24,576 B | 768 MiB |
| fp16 raw index keys | 3,072 B | 96 MiB |
| fp16 pooled keys, amortized over four rows | 768 B | 24 MiB |
| Total context-dependent state | 28,416 B | 888 MiB |

The model retains 12 block-ID buffers of 128 KiB each. The DeltaNet recurrent and convolution states and the PLE convolution history also have fixed size. One 64-row score matrix uses at most 2 MiB at the catalog ceiling. The engine allocates index planes only for capacities above 2,051. The default expert pool is 2 GiB. Including the fixed buffers, the model allocates 999.785 MiB of sequence state at 32,768. The CLI loaded that capacity with the default pool and generated token 264. It reported 3,980.6 MiB of dense weights, 999.8 MiB of state and 2,089.5 MiB of expert allocations. A simultaneous p2 parity check was active. Total GPU memory including the desktop went from 9,075 MiB to a peak of 17,148 MiB and back to 9,075 MiB. A 32,769-token capacity request failed at load time.

All KV rows stay fp16 in the contiguous `TieredKvLayer` buffers. The existing cold tier converts bf16 rows and reduces attention over contiguous ranges. Reading chosen blocks from quantized storage also requires translating the sink, ring and cold offsets, decoding their formats, and combining their softmax sums. Quantized sparse attention and its accuracy cost remain open.

## Parity method

Each supplemental exllamav3 1.6.9 invocation read one frozen token vector. Across all five prompts, reruns reproduced the original tokens, greedy IDs, routing tensors and tail logits byte for byte at the array level. This ties the new top-two scores and selected IDs to the frozen run. The three samples per layer come from the block list that the reference passed into sparse GQA.

The final engine parity test uses production chunk order from token zero, 64 rows per chunk, a 1.8 GiB expert pool and 2 GiB of pinned expert RAM. Each chunk runs all 48 layers before the next chunk begins. Every position uses the production single-row LM head and an fp32 greedy reduction. Tail metrics cover 32 rows times 248,320 vocabulary entries. Routing counts the intersection of top-ten expert sets across all 48 layers.

For decode, the test copies the live prefix state at 6,080, runs a 56-row prefill chunk, then invokes the full model separately for each of the eight known input tokens. It also compares the eight singleton calls with an eight-row prefill starting from the identical 6,136-token recurrent state, KV, index planes and PLE history, bit for bit over the full vocabulary. The separate state-carry test prefills from position zero in normal chunk order and compares every output logit around the first sparse row.

## Whole-model results at 6,144 tokens

The 99.5% clear-margin target passed on p0, p2, and p4 and failed on p1 and p3. Decode matched both the full prefill and the frozen reference on all 27 qualified rows. The full-length exllamav3 control below measures how much the result changes when only MoE batching changes.

| Prompt | Greedy IDs | Routed IDs | Greedy at gap > 4 | Tail rel-L2 | Tail cosine | 99.5% target |
| --- | --- | --- | --- | --- | --- | --- |
| p0 | 5,558/6,144 (90.46%) | 2,805,712/2,949,120 (95.14%) | 2,554/2,563 (99.65%) | 0.190384 | 0.982094 | PASS |
| p1 | 5,508/6,144 (89.65%) | 2,719,905/2,949,120 (92.23%) | 2,277/2,337 (97.43%) | 0.278935 | 0.960855 | FAIL |
| p2 | 5,471/6,144 (89.05%) | 2,820,482/2,949,120 (95.64%) | 2,007/2,017 (99.50%) | 0.133095 | 0.991198 | PASS |
| p3 | 5,302/6,144 (86.30%) | 2,790,734/2,949,120 (94.63%) | 1,877/1,893 (99.15%) | 0.288725 | 0.958790 | FAIL |
| p4 | 5,493/6,144 (89.40%) | 2,809,955/2,949,120 (95.28%) | 2,307/2,315 (99.65%) | 0.235256 | 0.972003 | PASS |

### Decode from a 6,136-token prefix

| Prompt | Decode = prefill | Decode = reference | Decode = both at gap > 1 |
| --- | --- | --- | --- |
| p0 | 8/8 | 8/8 | 5/5 |
| p1 | 7/8 | 6/8 | 6/6 |
| p2 | 8/8 | 6/8 | 4/4 |
| p3 | 8/8 | 7/8 | 7/7 |
| p4 | 7/8 | 7/8 | 5/5 |

### Selected complete block IDs

Each cell gives the number of shared IDs out of 512 at zero-based query positions 2,051, 4,096 and 6,143. The five prompt columns use live engine inputs. The isolated p1 run supplies the same reference input to both implementations at each layer.

| Layer | p0 | p1 | p2 | p3 | p4 | Isolated p1 | Worst isolated rel-L2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 512,511,510 | 512,512,512 | 512,511,510 | 512,512,511 | 512,511,510 | 512,512,512 | 0.001691 |
| 7 | 512,510,511 | 512,510,510 | 512,512,508 | 512,511,510 | 512,510,509 | 512,512,511 | 0.002410 |
| 11 | 512,509,511 | 512,511,509 | 512,511,510 | 512,511,510 | 512,510,510 | 512,512,512 | 0.002749 |
| 15 | 512,508,507 | 512,507,511 | 512,511,510 | 512,508,509 | 512,510,510 | 512,512,512 | 0.004599 |
| 19 | 512,511,509 | 512,505,508 | 512,510,508 | 512,506,505 | 511,510,503 | 512,512,512 | 0.004495 |
| 23 | 512,510,509 | 512,502,505 | 512,506,504 | 512,502,507 | 512,507,498 | 512,512,512 | 0.004526 |
| 27 | 512,508,507 | 512,502,500 | 512,507,499 | 511,500,505 | 512,509,480 | 512,512,512 | 0.006457 |
| 31 | 512,501,498 | 511,489,497 | 512,497,496 | 512,488,488 | 512,501,470 | 512,512,512 | 0.006988 |
| 35 | 511,496,496 | 511,489,489 | 512,502,481 | 512,486,490 | 511,500,438 | 512,512,512 | 0.005006 |
| 39 | 512,505,493 | 512,487,487 | 512,501,488 | 511,497,491 | 511,498,418 | 512,512,512 | 0.003632 |
| 43 | 512,503,490 | 511,482,473 | 512,496,480 | 512,492,483 | 512,493,421 | 512,512,511 | 0.004233 |
| 47 | 512,500,494 | 512,487,477 | 512,491,482 | 512,491,485 | 512,485,447 | 512,512,511 | 0.002430 |

The largest whole-model set difference occurred on p4 at layer 39, position 6,143 (418/512 shared IDs). Those selections use independently evolved hidden states. The p1 replay with identical inputs had at least 511/512 shared IDs in every sampled set.

### Device measurements

Numbers include the desktop and any concurrent local checks. They describe total device usage during each production test.

| Prompt | Before MiB | Peak MiB | After MiB | Peak °C |
| --- | --- | --- | --- | --- |
| p0 | 9067 | 23782 | 16126 | 63 |
| p1 | 15580 | 23799 | 15580 | 64 |
| p2 | 16126 | 23614 | 1841 | 63 |
| p3 | 16216 | 23786 | 15770 | 64 |
| p4 | 16168 | 23795 | 9067 | 64 |

## Corrections during implementation

| Symptom | Cause | Change and verification |
| --- | --- | --- |
| The first indexer revision returned fp16 bits 46,288 for coordinate zero of an all-ones query at position one. The reference value is 46,290. | `2eda790:kernels/qwen4_exp_ops.cu:159` rounded the sine and cosine to half before rotation. Exllamav3's uncached `rope.cu` rotates fp16-normalized values in fp32. | `8688d29` preserves fp32 through the rotation and reduces the angle before fast sin/cos. `index_rope_rounds_after_rotation` failed with 46,288 and passed with 46,290. |
| An empty index update returned CUDA error 1, invalid argument. Scoring a nonempty prefix shorter than four also requested a zero-width grid. | `2eda790:crates/m3tis-cuda/src/qwen4_exp_ops.rs:75` launched unconditionally. | `8688d29` skips empty launches and emits -1 for missing complete blocks. The CPU-reference test covers zero rows, a three-token prefix, ties and a query at the 32,768-token limit. |
| The first sparse GQA oracle rejected 0.48120117 against 0.48107848 at query 0, head 12, dimension 0. | The test compared against a single fp64 expression. The reference rounds attention to fp16 before applying the gate and rounds the result again. | The corrected oracle at `2eda790:crates/m3tis-cuda/src/qwen4_exp_ops/tests/qsa.rs:269` rounds at both boundaries. The partial-tail test passed with large values in the omitted blocks and tail. |
| The gate on a unit attention value and input −12 produced fp16 bits 103. Exllamav3 produced zero. Inputs −1 and −0.5 also differed by one fp16 ULP. | `7d891c3:kernels/qwen35_ops.cu:674` used a float sigmoid for half attention. Exllamav3 `activation_kernels.cuh:142,369` computes half exponential, addition, reciprocal and multiplication. | `ac62cd6` matches these rounding points in the shared Flash-Next gated kernel. Three of eight test values differed beforehand. All eight match the installed reference after the fix. The independent sparse-GQA CPU oracle includes the intermediate half roundings. |
| The main Q and K rotation differed by one fp16 ULP at coordinates 1 and 5 for an all-ones head at position 32,767. | `7d891c3:kernels/qwen35_ops.cu:429` computed inverse frequency using fast log/exp and multiplied the position in double. The reference multiplies an fp32 position by its stored fp32 inverse frequency. | `ac62cd6` uses the Flash-Next indexer's frequency calculation and fp32 position product for main fp16 heads at sparse positions. The 32-coordinate test went from two differing values to exact Q and K. |
| Applying the sparse precision corrections to dense rows changed the unit-3 chained routing count to 179,959/181,920 and failed its existing 99% assertion. | `ac62cd6:kernels/qwen35_ops.cu:432,599` used the corrected arithmetic for every fp16 row, including the reviewed dense prefix. | `c0a1e20` dispatches by absolute query position. The unit-3 chained count returned to 180,159/181,920. The boundary probe checks the original result at 2,050 and the fp16 sigmoid at 2,051, even when both rows use the sparse kernel entry point. |
| Raising the context ceiling exposed a 4,096-token Pi output allowance for a 2,048-token catalog output limit. | `f6aed83:crates/m3tis-cli/src/pi.rs:78` applied the minimum of 4,096 after clamping to the model limit. | `0c5d17f` applies the model maximum last. The Pi test checks a 32,768-token context and 2,048 output tokens. |

## Acceptance gate after review (2026-12-03)

The fixed 99.5% clear-margin bar was retired: exllamav3 with only its MoE batching changed (64-row control,
`unit4/moe64-p{i}`) clears it on p0 and p2 only. `unit4_agent_prefill` now gates against that control, on
positions where the frozen reference's top-two gap is above 4, separately below and above the dense/sparse
switch at 2,051:

- per region: `engine_only - control_only <= 2 * sqrt(engine_only + control_only) + 2`
- per prompt: engine clear misses <= control clear misses + 10

The review also found the index and attention rotation frequencies 1 ulp off on pairs 7, 16 and 26 under
`--use_fast_math` (`1.f / x` is approximate), growing to 6.0e-5 rad by position 32,767.
`kernels/qwen4_rotary.cuh` now divides in double; `index_rope_frequencies_hold_at_long_positions` checks
positions 32,704-32,767 against an fp64 oracle with exllamav3's fp32 semantics (worst error 0.5002 fp16 ulp
after the fix, 1.6969 before). Only Qwen4's fp16 path past position 2,051 calls this helper.

Results after both changes:

| Prompt | Greedy | Clear-margin | Clear misses engine / control | Dense engine-only / control-only | Sparse engine-only / control-only |
|---|---|---|---|---|---|
| p0 | 5547/6144 | 2555/2563 | 8 / 8 | 2 / 2 | 2 / 2 |
| p1 | 5488/6144 | 2278/2337 | 59 / 57 | 19 / 18 | 15 / 14 |
| p2 | 5471/6144 | 2012/2017 | 5 / 10 | 1 / 2 | 0 / 4 |
| p3 | 5275/6144 | 1880/1893 | 13 / 14 | 3 / 3 | 3 / 4 |
| p4 | 5471/6144 | 2306/2315 | 9 / 12 | 1 / 0 | 3 / 7 |
| All | | | **94 / 101** | | |

Before the rotation fix the totals were 103 / 101. The gate is a regression tripwire: it detects about 15-20
extra clear misses per region, not small systematic errors. The sensitive QSA check is the frozen-input
replay (`unit4_isolated_attention`, 18,429/18,432 block IDs).

Review notes kept as follow-ups: dense rows (< 2,051) keep float gate and old RoPE numerics instead of
exllamav3's fp16 gate and fp32 RoPE (below the noise; unit 3's routing assertion passes by a thin margin);
the pooled-mean fp16 rounding has no exact-bit test; the replay bound (rel-L2 < 0.1) is loose against the
observed 0.0070. A 30,720-token synthetic prompt gave finite logits, coherent text and bit-exact
decode-vs-8-row state carry; its 125 vs 106 clear misses against an exllamav3 control (p ~ 0.08) is the one
hint of excess past 6,144 tokens.

## Reference controls on prompt 1

The reference controls keep the same 6,144 input tokens and all 48 exllamav3 layers. Each row uses the original full-length winners and their top-two margins. Changing only tokenwise MoE batching leaves the layer-0 router selections identical. By layer 39 the two reference runs share 84.36% of their routed expert IDs. Changing only the sparse attention dispatch leaves the first three routers identical and gives 85.94% routing overlap at layer 39.

| Comparison against the frozen p1 run | Greedy | Top-ten expert IDs | Greedy at gap > 4 | Tail rel-L2 | Tail cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| exllamav3 rerun with original dispatch | 6,144/6,144 | 2,949,120/2,949,120 | 2,337/2,337 | 0 | 1 |
| exllamav3 row-gather attention (`EXL3_QSA_UNION=0`) | 5,652/6,144 | 2,773,362/2,949,120 | 2,292/2,337 | 0.182410 | 0.983240 |
| exllamav3 tokenwise MoE in 64-row slices, original attention | 5,525/6,144 | 2,744,378/2,949,120 | 2,280/2,337 | 0.206218 | 0.978875 |
| M3TiS with all 12 exllamav3 attention modules substituted | 5,528/6,144 | 2,718,727/2,949,120 | 2,283/2,337 | 0.264253 | 0.964528 |
| M3TiS before `ac62cd6` | 5,511/6,144 | 2,722,218/2,949,120 | 2,282/2,337 | 0.263167 | 0.964890 |
| Final M3TiS | 5,508/6,144 | 2,719,905/2,949,120 | 2,277/2,337 | 0.278935 | 0.960855 |

Of the 45 clear-margin misses with row-gather attention, 28 occur in the first 2,051 positions, where every visible token fits. The MoE-only change misses 33 of those 879 clear positions and 24 of the following 1,458. For a separate precision check, the two reference kernels received the same layer-3 Q, K, V and selected set. At 13 sampled positions, their attention outputs had relative L2 errors of at most 0.000223 against an fp64 softmax and weighted sum.

The substitution run sends the live, mixed hidden states of each M3TiS attention layer to the installed exllamav3 attention module for all 6,144 tokens at once. It uses the returned projected outputs in the native hyper-connections, recurrent layers, experts and head. On a frozen layer-3 input, the substitution helper first reproduced 7,680/7,680 sampled projected values bit for bit. With all twelve reference attention modules in the chain, it missed 54 clear positions, including 30 within the dense prefix. Against the engine revision preceding the fp16 gate and main RoPE correction, substituting all twelve attention modules gained one clear prediction. Unit 3 documented additional GDN and shared-expert precision differences. These measurements leave the contribution of each remaining component unresolved.

The unit-3 comparison on **p0, first 2,051 positions** found 1,820/2,051 greedy and 94.7% routing for the engine. Exllamav3's 6,144-token and 2,051-token runs agreed on 1,815/2,051 greedy positions and 95.0% of routing IDs. Both comparisons gave 622/624 on gap > 4. The p1 controls above measure a different prompt and the full context. The 99.5% acceptance assertion uses the frozen full-length reference for every prompt.

### Full-length reference sensitivity on all five prompts

The following numbers compare exllamav3 with tokenwise MoE calls sliced into 64-row batches against its original 6,144-row MoE calls. Attention, input tokens and every weight are identical. Each margin comes from the original run.

| Prompt | Greedy out of 6,144 | Routing out of 2,949,120 | Greedy at gap > 4 | Tail rel-L2 | Tail cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| p0 | 5,624 | 2,826,655 | 2,555/2,563 | 0.179667 | 0.983930 |
| p1 | 5,525 | 2,744,378 | 2,280/2,337 | 0.206218 | 0.978875 |
| p2 | 5,498 | 2,827,116 | 2,007/2,017 | 0.150579 | 0.988759 |
| p3 | 5,354 | 2,814,128 | 1,879/1,893 | 0.276278 | 0.962307 |
| p4 | 5,523 | 2,824,507 | 2,303/2,315 | 0.194216 | 0.981075 |

On p3, the reference control missed 14 clear positions and M3TiS missed 16. Six positions were common to both sets (1,257, 2,480, 3,418, 4,203, 4,779 and 5,816). Each run missed four clear positions before sparse selection started. Across the five prompts, the reference control itself cleared 99.5% on p0 and p2.

### Prompt 4 cached reference

A separate run used exllamav3's paged fp16 attention cache and fp32 recurrent state, with 6,136 prefix tokens followed by eight one-token calls. All five positions with a frozen reference gap above one matched the frozen winners. At position 6,143, tokens 248046 and 510 scored 16.46875 and 14.84375 in the frozen prefill, and 15.94531 and 14.09375 in the cached run. Before `ac62cd6`, M3TiS decode picked 248046 and M3TiS prefill picked 510. In the original three-way check, the 64-row prefill favored 510 by 0.13478. The singleton favored 248046 by 1.68667. The first different QSA set was at layer 3, and the first different expert set at layer 17. A separate eight-token forward from the same 6,136-token state reproduced every one of the singleton logits bit for bit. At the intermediate revision `ac62cd6`, prefill and decode both selected 248046 and all 5/5 qualified p4 positions agreed. Its prefill tail relative L2 fell from 0.213260 to 0.185579. The final build preserves the dense prefix, gets 2,307/2,315 clear positions, and still matches all 5/5 qualified decode rows. Its tail relative L2 is 0.235256.

## Isolated attention checks

On p1 the replay test feeds each layer its frozen exllamav3 hyper-connection output for all 6,144 rows. M3TiS computes its own Q, K, V, index projections, causal cache, selected sets, gated attention and output projection. At the three sparse sample positions, 33 of 36 sets match exactly. The remaining three share 511/512 IDs. The largest projected-output relative L2 is 0.006988 and the lowest cosine is 0.999976, both at layer 31, position 6,143. The fp16 gate and main RoPE correction reduced that error from 0.007393 on the same input.

| p1 result | Before the rotation correction | After |
| --- | ---: | ---: |
| Position-one rotation, fp16 bits (expected 46,290) | 46,288 | 46,290 |
| Isolated shared IDs across 36 sets | 18,430/18,432 | 18,429/18,432 |
| Maximum isolated output rel-L2 | 0.007393 | 0.007393 |
| Whole-model gap > 4 greedy IDs | 2,277/2,337 | 2,282/2,337 |

The before whole-model measurement visited ordinary 64-row chunks in layer order. The measurement after the index-rotation fix visits all 48 layers for each chunk in production order. Both measurements precede the fp16 output-gate correction. The isolated replay uses the same order and inputs on both revisions.

## Verification and scope

| Check | Result |
| --- | --- |
| Cargo workspace check | Passed |
| Format and cache unit tests | 24 and 6 passed respectively. One standard ignore in each package. The separate real EXL3 weight fixture also passed. |
| CLI and Pi provider | 21 passed. The ignored two-turn tokenizer fixture also passed when selected explicitly. The Pi test checks both the context and output limits. |
| CUDA EXL3 and shared Qwen3.5 attention | The ignored numerical EXL3 projection and the existing Qwen3.5 full-attention parity test both passed on GPU. |
| Flash-Next CUDA operators | 10 passed on GPU, including both EXL3 dispatch sizes, a four-token pool split, ties at 32,768, half gating and causal GQA tails. |
| Unit 2 per-module smoke tests | All three smoke2 tests passed. |
| Unit 3 | All three tests passed, including the original bit-exact state carry. |
| Unit 4 boundary state | All 48 full-vocabulary logit rows matched bit for bit for 48 vs 35+13 rows around position 2,051. Eight subsequent singleton calls matched one eight-row call exactly. |
| Five 6,144-token prompts | 3/5 passed the 99.5% clear-margin gate. Decode passed on 27/27 qualified rows, and all 40 singleton logit vectors matched the corresponding eight-token call exactly. |
| Catalog capacity | The CLI generated at 32,768 allocated capacity. A 32,769 capacity request produced the expected loader error. |

Full-model quality was measured through 6,144 tokens. The 32,768 checks cover allocation, generation on a short prompt, main Q/K rotation and block selection at the final position. Long-context quality above 6,144 and quantized older KV remain unmeasured.

## Reproduction

Commands run from the engine worktree on the RTX 3090. Cargo used its default debug profile. The comparator fixtures use the local Flash-Next 2.68 bpw checkpoint and its PK3 expert pack. Exllamav3 runs one prompt per invocation. Its positional input is the original token array. The supplemental directories below were new at collection time.

```bash
export RUST_TEST_THREADS=1
ref="$HOME/.cache/m3tis/reference/qwen4_exp"
weights="$HOME/models/Qwen3.8-Flash-Next-exl3-2.68bpw"
py="$HOME/.venvs/exl3/bin/python"

reference_prompt() {
    local prompt="$1" name="$2"
    shift 2
    test ! -e "$ref/unit4/$name" || return 1
    "$py" tools/qwen4_exp_reference.py "$weights" "$ref/unit4/$name" \
        --tokens-npy "$ref/agent/p$prompt/tokens.npy" --no-hidden --top2 "$@"
}
samples=(--qsa-positions 2051 4096 6143)
reference_prompt 0 run0 "${samples[@]}"
reference_prompt 1 run1 "${samples[@]}"
reference_prompt 2 run2 "${samples[@]}"
reference_prompt 3 run3 "${samples[@]}"
reference_prompt 4 run4 "${samples[@]}"
reference_prompt 1 replay-p1 "${samples[@]}" --qsa-replay
EXL3_QSA_UNION=0 reference_prompt 1 rows-p1
reference_prompt 0 moe64-p0 --moe-chunk 64
reference_prompt 1 moe64-check-p1 --moe-chunk 64
reference_prompt 2 moe64-p2 --moe-chunk 64
reference_prompt 3 moe64-p3 --moe-chunk 64
reference_prompt 4 moe64-p4 --moe-chunk 64
"$py" tools/qwen4_exp_reference.py "$weights" "$ref/unit4/decode-p4" \
    --tokens-npy "$ref/agent/p4/tokens.npy" --cached-tail 8

cargo check --workspace
cargo test -p m3tis-format -p m3tis-cache
cargo test -p m3tis-cli
cargo test -p m3tis-cli unit3_two_turn_chat_tokens -- --ignored --nocapture --test-threads=1
cargo test -p m3tis-format qwen_expert_tiles_match_exllamav3_fp16 -- --ignored --test-threads=1
cargo test -p m3tis-cuda gpu_qwen35_full_attn_rope_gqa_splitkv_and_router_parity -- --test-threads=1
cargo test -p m3tis-cuda exl3 -- --ignored --skip bench --test-threads=1
cargo test -p m3tis-cuda qwen4_exp_ops -- --test-threads=1
cargo test -p m3tis-models smoke2 -- --ignored --nocapture --test-threads=1
cargo test -p m3tis-models unit3 -- --ignored --nocapture --test-threads=1
M3TIS_QWEN4_REPLAY="$ref/unit4/replay-p1/p0" cargo test -p m3tis-models unit4_isolated_attention -- --ignored --nocapture
cargo test -p m3tis-models unit4_state_carry_exact -- --ignored --nocapture
M3TIS_QWEN4_PROMPT=1 cargo test -p m3tis-models unit4_reference_attention_substitution -- --ignored --nocapture

agent_prompt() {
    M3TIS_QWEN4_PROMPT="$1" cargo test -p m3tis-models unit4_agent_prefill \
        -- --ignored --nocapture --test-threads=1
}
agent_prompt 0
agent_prompt 1
agent_prompt 2
agent_prompt 3
agent_prompt 4

cargo build -p m3tis-cli
target/debug/m3tis forward-check qwen3.8-flash-next --tokens 248045,846,198,7734 --max-tokens 1 --max-ctx 32768 --ram-gib 2 --preset exact --temp 0 --no-drafter
target/debug/m3tis forward-check qwen3.8-flash-next --tokens 248045,846,198,7734 --max-tokens 1 --max-ctx 32769 --ram-gib 2 --preset exact --temp 0 --no-drafter
```

The second CLI command should exit with `Flash-Next context must be in 1..=32768`. The ignored EXL3 command selects the numerical GPU test and skips the two throughput benchmarks. During GPU checks a local wrapper sampled `nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader,nounits` before, during and after each process.

The optional layer-3 fp64 dispatch audit used the worktree-local probe `target/qsa-audit.py` with `"$py" target/qsa-audit.py "$weights" "$ref/unit4/qsa-audit" --tokens-npy "$ref/agent/p1/tokens.npy" --no-hidden`. The initial p1 MoE slicing probe used `target/moe64.py`. Repeating it with the committed `--moe-chunk 64` option reproduced all six saved arrays exactly.

The following CPU comparison reproduces each full-length reference control row. Set `i` and `name` to the prompt and supplemental directory.

```bash
"$py" - 1 moe64-check-p1 <<'COMPARE'
import sys
from pathlib import Path
import numpy as np
i, name = sys.argv[1:]
root = Path.home() / ".cache/m3tis/reference/qwen4_exp"
base = root / "agent" / f"p{i}"
test = root / "unit4" / name / "p0"
load = lambda d, f: np.load(d / (f + ".npy"), allow_pickle=False)
scores = load(root / "unit4" / f"run{i}" / "p0", "top2_scores")
clear = scores[:, 0] - scores[:, 1] > 4
match = load(base, "argmax") == load(test, "argmax")
a, b = load(base, "experts"), load(test, "experts")
routes = (a[..., None] == b[..., None, :]).any(axis=-1)
x, y = (load(d, "logits_tail").astype(np.float64).ravel() for d in [test, base])
print(match.sum(), match.size, routes.sum(), routes.size, match[clear].sum(), clear.sum())
print(np.linalg.norm(x-y)/np.linalg.norm(y), np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))
COMPARE
```
