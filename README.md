# M3TiS

M3TiS is a zero-dependency Rust, C++, and CUDA inference engine for large sparse Mixture-of-Experts language models on single-GPU consumer workstations. It treats GPU VRAM, pinned host RAM, and raw NVMe storage (`O_DIRECT` via dual Linux `io_uring` rings) as one exclusive 3-tier expert residency pool.

On a single NVIDIA RTX 3090 (24 GiB VRAM), Intel i5-13600K, 64 GiB DDR5, and a Samsung 990 PRO NVMe drive, M3TiS runs three sparse MoE model families:

- **GLM-5.3-Flash** (320B total parameters, 18B active, EXL3 MCG 3-bit and 2-bit routed experts with DFlash2). It reaches 73.8 tok/s on Rust code generation, 51.1 tok/s on prose, 679.9 tok/s cold prefill at 128K context, and 0.21 s time to first token from an NVMe prefix cache.
- **Qwen3.5-MoE and Ornith-1.5** (EXL3 `mul1` routed experts with DFlash v1 and DFlash2). `Ornith-1.5-35B-A3B` runs with CUDA Driver Graphs, swapped-operand `sm_86` Tensor Core kernels, stacked projections, and an exact 6-gram prompt-copy proposer ahead of DFlash v1, reaching **365.6 tok/s** on novel Rust code (quiet GPU, 7.72 ms unpreempted `nsys` round median), **416.6 to 426.4 tok/s** on code edits, **4,677.8 tok/s** cold macro-batch prefill (**4,589.0 tok/s** on 5.5K WHT-Q4 cold KV), and **9.5 ms** exact live-repeat prefix hits across 5,512 tokens. `Ornith-1.5-122B` reaches **1,158.3 tok/s** cold 8K prefill, **92.7 to 106.7 tok/s** warm Rust decode under `--preset warp` (**54.2 to 58.5 tok/s** under `--preset exact`), and **1,015.4 tok/s** prefill with **42.0 to 50.4 tok/s** decode in live 7.5K to 10.3K Pi tool-calling sessions with zero NVMe misses.
- **Inkling-2-Mini** (`inkling2_loop`, 24 physical layers unrolled to 48 logical visits, NVFP4 and MXFP8 routed experts, native `mtp.safetensors` DSpark and Markov RNN drafter, and load-time fused `harness-hub/Inkling-2-Mini-pi-adapted` thinking LoRA). It loads 100% VRAM-resident on RTX 3090 in 8.7 s, reaching **798.7 to 886.7 tok/s** with fused `sm_86` Tensor Core NVFP4 and MXFP8 prefill (`+50.5%` to `+111.8%` over the prior scalar path), **63.1 tok/s** DSpark decode (**47.2 tok/s** serial with GPU FP32 argmax) on a quiet GPU, **52.3 to 57.9 tok/s** (`4.92 to 5.18 tok/round`, up to 87.1% draft acceptance) in live 8.4K to 14.6K Pi 1.6.0 multi-turn coding sessions, and 128K context with 24/24 lossless experts in VRAM via WHT-Q4 tiered KV.

![M3TiS RTX 3090 Benchmarks](docs/assets/benchmarks.png)

## Benchmarks

All numbers below were measured on one NVIDIA RTX 3090 (24 GiB VRAM), Intel i5-13600K, 64 GiB DDR5, and one Samsung 990 PRO NVMe SSD. Rows mark whether the run used a quiet GPU (`0%` background GPU load) or a shared desktop GPU (`45%` to `100%` background GPU load, ~18.6 to 19.1 GiB free VRAM).

### GLM-5.3-Flash (320B total, 18B active)

Measured with `glm53_v2_3b2b.m3tis` (81.51 GiB, 30% 3-bit hot experts and 70% 2-bit cold experts) paired with `GLM-5.3-Flash-DFlash2`.

| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| Rust code decode (512 tokens, warm) | `--preset warp`, Q4 dense, DFlash2 | **73.80 tok/s** (5.44 tok/round, 72.0% draft accept) | Generated `RingBuf<T>` compiles and passes 4/4 `rustc --test` cases |
| Rust code decode (512 tokens, cold) | `--preset warp`, Q4 dense, DFlash2 | **52.40 to 61.56 tok/s** | Same compiled Rust verification |
| Prose decode (160 tokens, warm) | `--preset warp`, Q4 dense, DFlash2 | **51.11 tok/s** (94.2% to 95.4% Tier-1 VRAM hits) | Clean prose, 40.5 ms per round |
| Prose decode (160 tokens, cold) | `--preset warp`, Q4 dense, DFlash2 | **47.72 tok/s** | Clean prose, 43.8 ms per round |
| 128K context cold prefill (114,261 tokens) | `--max-ctx 131072 --kv-int8 --prefill-batch 8192` | **679.91 tok/s** (168.05 s total, 1.77 GiB KV state) | Exact verbatim needle recall (`HYPERNOVA-ZENITH-128K`) at token 20 |
| 128K NVMe disk prefix reload (new process) | `--prefix-cache-dir`, 877.03 MiB `.m3tispfx` | **0.21 s TTFT** (538,876 tok/s effective) | Bit-exact top-5 logits and bit-exact output tokens |

### Qwen3.5-MoE and Ornith-1.5 (`qwen3_5_moe`)

Measured with `Ornith-1.5-35B-A3B` (3.0 bpw EXL3 `mul1`, 11.25 GiB `experts.m3tis`, 100% VRAM-resident with 5.1 to 5.7 GiB VRAM left, paired with `Ornith-1.5-35B-A3B-DFlash`) and `Ornith-1.5-122B` (3.0 bpw EXL3 `mul1`, 40.50 GiB `experts.m3tis`, 3,998 to 4,190 Tier-1 VRAM slots plus 9,102 Tier-2 pinned RAM slots, paired with `Ornith-1.5-122B-DFlash2`). All runs use lossless greedy DFlash verification with zero NVMe misses during decode.

| Model and workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| `Ornith-1.5-35B-A3B` Rust code (256 tokens, quiet GPU) | CUDA Graphs, swapped-MMA Q4 and EXL3, DFlash v1 (`max-drafts=5`) | **365.62 tok/s** warm (3.10 tok/round, 42.6% accept, 8.5 ms/round; **7.72 ms/round** unpreempted `nsys` median) | 100% VRAM hit, bit-exact greedy parity (`GPU argmax`) |
| `Ornith-1.5-35B-A3B` Rust code edit (256 tokens, shared GPU) | CUDA Graphs, 6-gram prompt-copy (`copy_d=7`) plus DFlash v1 | **416.6 to 426.4 tok/s** under 60% bg GPU load (7.50 tok/round, 93.6% accept, `dr=0.00s`, `com=0.00s`) | Bit-exact 128/128 tokens vs serial greedy baseline |
| `Ornith-1.5-35B-A3B` Rust code (256 tokens, shared GPU) | CUDA Graphs, swapped-MMA Q4 and EXL3, DFlash v1 (`max-drafts=5`) | **183.4 to 213.0 tok/s** under 56% to 63% bg GPU load (vs 128.0 to 131.9 tok/s pre-graph on same load) | 100% VRAM hit, bit-exact greedy parity (`GPU argmax`) |
| `Ornith-1.5-35B-A3B` 2K macro and 5.5K Q4 prefill (quiet GPU) | TC FlashAttn-2, multi-split TC cold KV (`--kv-tier q4 --kv-window 1024`) | **4,677.8 tok/s** serial / **4,362.7 tok/s** DFlash (1,955 tok); **4,589.0 tok/s** (`chunk=256`) and **4,581.7 tok/s** (`chunk=64`) on 5,512 tok | Exact live-repeat hit in **9.5 ms** (581,609 tok/s on 5,512 tok; 6.9 to 13.5 ms on 1,955 tok), bit-exact tokens |
| `Ornith-1.5-35B-A3B` 8K to 10K context prefill (shared GPU) | Q4 dense, `--prefill-batch 4096`, TC FlashAttn-2 GQA | **2,824.7 tok/s** (8K) / **2,683.1 tok/s** (10K), **136.06 tok/s** decode | 100% VRAM hit, bit-exact greedy parity |
| `Ornith-1.5-35B-A3B` live Pi session (7.4K to 7.7K ctx, shared GPU) | `m3tis serve ornith-1.5-35b` + Pi 1.6.0 | **2,840.3 tok/s** prefill (2.62 s), **153.3 to 256.6 tok/s** decode (179 ms cached TTFT) | Multi-turn `read` tool call and accurate crate summary |
| `Ornith-1.5-35B-A3B` 29K cold-archive needle (`max_ctx=65536`, shared GPU) | `--kv-tier q4` (default), DFlash v1, TC cold prefill | **1,338.9 tok/s** prefill (vs 1,360.6 BF16), `690.3 MiB` state+kv (vs `1,516.7 MiB` BF16, **2.20x** smaller), **0.17 s** warm prefix restore | Exact verbatim recall (`M3TIS-SAPPHIRE-9042-DELTA`) from >27K deep in WHT-Q4 cold archive |
| `Ornith-1.5-122B` Rust `RingBuf<T>` (685 to 690 tok, warm) | `--preset warp` (`rb=0.05` to `0.12`, `strict_k=2`), DFlash2 | **92.68 to 106.73 tok/s** (6.12 to 6.16 tok/rd, 86.6% to 89.9% VRAM hit) | Generated `RingBuf<T>` compiles and passes 2/2 `rustc --test` cases |
| `Ornith-1.5-122B` Rust `RingBuf<T>` (634 to 671 tok, cold) | `--preset warp` (`rb=0.05` to `0.12`, `strict_k=2`), DFlash2 | **73.42 to 84.32 tok/s** (0 NVMe misses) | Same compiled `rustc --test` verification |
| `Ornith-1.5-122B` Rust `RingBuf<T>` (690 tok, exact) | `--preset exact`, DFlash2 (`conf=0.85`) | **54.23 to 58.45 tok/s** warm / **44.42 tok/s** cold (92.9% acc) | Exact routing, passes 2/2 `rustc --test` cases, 0 NVMe misses |
| `Ornith-1.5-122B` 8K context prefill + prose decode | `--prefill-batch 8192`, TC FlashAttn-2 GQA, `--preset warp` | **1,158.3 tok/s** cold prefill (6.93 s), **41.2 cold / 52.8 tok/s** warm decode (110 ms cached TTFT) | 90.4% warm VRAM hit, bit-exact macro prefill parity, 0 NVMe misses |
| `Ornith-1.5-122B` live Pi session (7.5K to 10.3K ctx) | `m3tis serve ornith-1.5-122b` (`warp`) + Pi 1.6.0 | **1,015.4 tok/s** cold prefill (7.38 s), **50.38 tok/s** Turn 1 (6.28 tok/rd), **42.04 tok/s** Turn 2 at 10.3K ctx | Multi-turn `read` + `bash` (`cargo test`), 0 NVMe misses |

### Inkling-2-Mini (`inkling2_loop`)

Measured with `thinkingmachines/Inkling-2-Mini` (24 physical layers unrolled to 48 logical visits, 20 NVFP4 layers plus 4 lossless MXFP8 coda layers totaling 14.94 GiB in VRAM, Q4 dense projections, native `mtp.safetensors` DSpark and Markov RNN drafter with zero-copy host-mapped `markov_w1`, and 96/96 load-time GPU-fused `harness-hub/Inkling-2-Mini-pi-adapted` thinking LoRA modules). Quiet-GPU rows used `0%` background GPU load; shared-GPU rows ran alongside a 45% to 100% background GPU workload (19.1 GiB free VRAM). When less than 17.5 GiB VRAM is free, M3TiS compacts the 4 MXFP8 coda layers to NVFP4 on GPU (saving 1.82 GiB VRAM, cosine similarity 0.9961) to keep all 24 expert layers VRAM-resident.

| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| Fused TC NVFP4 and MXFP8 prefill (955 tok, quiet GPU) | `--no-drafter`, `--chunk-rows 256` and `512` | **798.70 tok/s** at `chunk=256` (**+50.5%** vs 530.53); **886.70 tok/s** at `chunk=512` (**+111.8%** vs 418.57) | `58 to 64` regs/thread, 0 spill bytes, bit-exact output tokens vs scalar prefill |
| DSpark and serial decode (390-tok prompt, 128 tok, quiet GPU) | Default `--max-drafts 5` vs `--no-drafter`, 2-stage GPU FP32 argmax | **63.06 tok/s** DSpark (34.0 ms/rd, 2.15 tok/rd); **47.19 tok/s** serial; **10,000 to 21,133 tok/s** warm prefix hit | Bit-exact greedy parity (`GPU argmax`) |
| MTP DSpark and Markov decode (511 to 2,810 tok, shared GPU) | Default `--max-drafts 5`, zero-sync GPU Markov loop | **47.40 to 50.35 tok/s** (3.19 to 3.60 tok/rd, 4.1 ms/rd draft, +42.0% over 35.45 tok/s shared-GPU serial) | Clean EOS stop (`finish=stop`), bit-exact `d3`/`d5`/`d7` parity |
| 4.8K context prefill and decode (`4,784` tok, shared GPU) | `--max-ctx 8192`, default `--max-drafts 5` | **311.01 tok/s** prefill, **50.50 tok/s** decode (4.20 tok/rd, 66.2% acc) | 2.04 GiB VRAM left, zero host streaming |
| 9.2K context prefill and decode (`9,204` tok, shared GPU) | `--max-ctx 12288`, default `--max-drafts 5` | **303.70 tok/s** prefill, **43.78 tok/s** decode (3.71 tok/rd, 55.6% acc) | 1.91 GiB VRAM left under 100% concurrent GPU load |
| Live Pi 1.6.0 coding agent (8.4K to 14.6K ctx, shared GPU) | `m3tis serve inkling-2-mini` (`max_ctx=32768`, `max_drafts=5`) + Pi 1.6.0 | **52.27 to 57.86 tok/s** decode (4.92 to 5.18 tok/rd, up to 87.1% acc), 0.27 s cached TTFT (99.8% prefix hit) | Multi-turn `read`, `write`, `edit`, and `bash` loop builds `RingBuf<T>` and passes 10/10 `rustc --test` cases |
| 11K cold-archive needle at 64K ctx (`max_ctx=65536`, shared GPU) | `--kv-tier q4` (default), `--max-drafts 5` | **301.3 tok/s** prefill, **41.6 to 49.4 tok/s** decode, **0.12 s** warm prefix restore (`96,872 tok/s`) | Saves **1.46 GiB** VRAM vs BF16 (`1,047.9 + 294.6 MiB` vs `2,376.5 + 460.6 MiB`), keeping 24/24 lossless native experts with 1.49 GiB spare; bit-exact 123-token recall |
| 33.7K cold-archive needle at 128K ctx (`max_ctx=131072`, shared GPU) | `--kv-tier q4` (default), TC cold prefill, `--max-drafts 5` | **275.2 tok/s** prefill, **33.2 to 34.9 tok/s** decode (`3.81 tok/rd`, 57.7% acc) | Fits **128K context + 24/24 lossless native experts** in VRAM with 0.70 GiB spare; exact verbatim recall (`M3TIS-SAPPHIRE-9042-DELTA`) |

## Architecture

M3TiS uses zero third-party Rust crates. The workspace contains six crates and thirteen kernel files.

| Path | Responsibility |
| --- | --- |
| `crates/m3tis-format` | 4K-aligned `.m3tis` container reader (`M3TISPK1` and `M3TISPK2`), zero-copy safetensors indexer, PEFT LoRA adapter loader, CPU FP64 EXL3 reference (MCG and `mul1`), BPE tokenizer (including `o200k_base` regex parity), depth-bounded order-preserving JSON DOM (`max_depth=128`), and GLM-5.3, Qwen3.5, and Inkling-2 chat and streaming tool parsers. |
| `crates/m3tis-io` | Linux `io_uring` wrapper with `O_DIRECT`, registered pinned buffers, separate demand and prefetch rings, short-read rejection, per-ring in-flight tracking, poisoned-ring isolation, and `F_DUPFD_CLOEXEC` descriptor sharing. |
| `crates/m3tis-cuda` | CUDA driver FFI (`libcuda.so`), stream, event, executable CUDA Graphs (`CudaGraphExec`), and 4K-aligned zero-copy mapped pinned host memory management, shared `tiered_kv` cache owner, and launchers for `sm_86` cubins. |
| `crates/m3tis-cache` | Exclusive 3-tier `VRAM <- Pinned Host RAM <- NVMe` expert pool, split 3-bit and 2-bit slabs, frequency-dominant sampled-LFU and 2Q/LFU eviction, zero-eviction RAM stage-streaming, resident `suh` and `svh` scale bank, layer-ahead NVMe streamer, and AVX2 CPU EXL3 engine. |
| `crates/m3tis-models` | Model-agnostic `InferenceEngine` boundary and `config.json` architecture detector, GLM-5.3-Flash engine (KDA, MLA, sparse DSA, INT8 KV, Split-Wave MoE), Qwen3.5-MoE engine (GatedDeltaNet, partial-RoPE gated GQA, EXL3 `mul1`, exclusive VRAM and RAM swap), Inkling-2-Mini looped MoE engine (AttnRes, SConv, RelSink GQA, NVFP4 and MXFP8 MoE, native DSpark and Markov RNN MTP drafter), DFlash v1 and DFlash2 drafters, and prefix caches. |
| `crates/m3tis-cli` | CLI binary (`m3tis`), decoupled 12-worker OpenAI-compatible HTTP/1.1 and SSE server (with pre-body admission, deadlines, streaming tool calling, and UTF-8-safe stop matching), model catalog and `pull` helper, `pi` integration, benchmarks, and `pack-v2` Zipf mixed-bitwidth packer. |
| `kernels/` | Twelve CUDA `.cu` files (`exl3_moe.cu`, `linear_q4.cu`, `glm_ops.cu`, `qwen35_ops.cu`, `dflash2.cu`, `dflash_gen.cu`, `exl3_requant.cu`, `router_remap.cu`, `inkling2_ops.cu`, `nvfp4_moe.cu`, `inkling2_dspark.cu`, `tiered_kv.cu`) and one AVX2 C++ file (`exl3_cpu.cpp`). |
| `tools/` | `m3tis_pack.py` (universal EXL3 MCG and `mul1` safetensors packer emitting `M3TISPK1` or `M3TISPK2`) and `m3tis_bundle.py` (build a self-contained checkpoint bundle). |

### Key mechanisms

- **Shared tiered KV cache (`--kv-tier q4|int8|bf16`, default `q4`).** Global-attention layers pin the first 64 attention-sink tokens in BF16 (`--kv-sink`), keep the active 2,048-token sliding tail in a BF16 ring buffer (`--kv-window`), and flush older blocks in 128-token chunks into a compressed cold archive. The default `q4` tier applies an orthogonal Randomized Walsh-Hadamard Transform (`H_D * S`) with per-group-32 affine Q4 quantization (`5.0` bits per element, `3.20x` compression vs BF16, zero inverse transforms in the inner attention loop); `int8` stores symmetric per-head-token INT8 with FP32 scales (`1.94x` compression). Prefill runs Ampere `sm_86` Tensor Core (`mma.sync.m16n8k16`) dequant-to-SMEM attention with sequence splitting across long cold archives (`0.9999` cosine similarity vs FP64 across `D=64, 128, 256`, keeping `chunk_rows=64` at `4,582 tok/s` alongside `4,589 tok/s` at `256`), while decode uses split-K online softmax merged directly into each engine's native BF16 hot-window kernel. Prefix snapshots store the compressed archive directly for sub-second multi-turn restores.
- **Exclusive 3-tier split-slab caching and zero-NVMe VRAM and RAM swap.** VRAM and pinned host RAM hold distinct sets of routed experts with zero cross-tier duplication, split into separate 3-bit hot slabs and 2-bit cold slabs. When a model fits across VRAM and pinned RAM (such as `Ornith-1.5-122B`), frequency-dominant sampled-LFU promotes repeated experts by swapping victims back to RAM over PCIe while cold one-hit experts stream through a double-buffered staging ring without evicting hot VRAM slots.
- **Split-Wave async MoE.** Resident VRAM experts and shared expert MLPs run on the compute stream while Tier-2 RAM promotions and Tier-3 NVMe misses transfer asynchronously on the copy stream, followed by a second wave over newly promoted or staged experts.
- **On-GPU dense EXL3 dequant and Q4 packing.** Non-routed BF16 and EXL3 (`mul1` and MCG) weights dequantize and pack into affine Q4 (`gs=64`) on startup through reusable staging buffers. `embed_tokens` stays in host RAM (supporting BF16, FP16, and INT4/INT8 quantized embeddings).
- **Compact 128K context and hybrid linear attention.** GLM-5.3-Flash combines per-token INT8 MLA KV caches with sparse top-2048 DSA indexers (1.77 GiB at 128K context). Qwen3.5-MoE pairs register-resident recurrent GatedDeltaNet layers with `sm_86` BF16 Tensor Core FlashAttention-2 GQA prefill, 4-row-tiled FlashDecoding GQA decode, and lossless speculative state replay.
- **Residency-biased tail routing (`--preset warp`).** Primary ranks `0..strict_k` stay strictly exact, while tail ranks apply a tiebreak bonus for VRAM-resident experts (multiplicative in softmax space for Qwen3.5-MoE, additive in sigmoid space for GLM-5.3) and renormalize final weights with true unbiased probabilities.
- **CUDA Driver Graphs, swapped-operand `sm_86` MMA, and stacked projections.** For 100% VRAM-resident `qwen3_5_moe` decode and verify (`Ornith-1.5-35B-A3B`), M3TiS captures the entire 40-layer forward pass, 30-layer GatedDeltaNet commit, and 6-layer DFlash ingest and propose passes into replayable `CudaGraphExec` graphs driven by a 32-byte device step-control buffer (`pos0`, `cold_len`, `hot_start`, `n_sink`, `accept_len`). Load-time row stacking merges `in_proj_qkv` plus `in_proj_z`, `in_proj_a` plus `in_proj_b`, full-attention `q`/`k`/`v`, `shared_gate` plus `shared_up`, and `router` plus `shared_gate_logit` with zero extra VRAM. Small-batch (`rows <= 8`) Q4 dense and EXL3 MoE kernels swap `W[16, 16]` onto MMA operand A and `X[<=8, 16]` onto operand B, halving Tensor Core instructions and accumulator registers. A fused single-CTA router (`m3tis_qwen35_route_remap_group`) replaces `O(experts * pairs)` expert grouping with an `O(pairs)` warp-ballot pass, a two-stage GPU argmax kernel cuts greedy verify DtoH from 8 MB to 32 bytes, and an exact 6-gram prompt-copy proposer skips the GPU drafter on matching spans.
- **Generalized DFlash v1 and DFlash2 speculative decoding.** Shared-head parallel block-diffusion drafters support per-layer causal sliding windows and bidirectional full attention, DFlash2 dynamic 2-tap grouped convolutions, stacked `qkv_proj` with row-sliced KV ingest, event-synchronized async pinned context staging, CUDA Graph replay, and host-RAM bigram candidate selectors with lossless greedy verification.
- **Looped NVFP4 and MXFP8 MoE, fused TC prefill, PEFT LoRA GPU fusion, and native DSpark plus Markov RNN MTP.** Inkling-2-Mini runs 24 physical layers unrolled to 48 logical visits with attention residuals, static and dynamic short convolutions, relative-position sink GQA, register-tuned decode kernels (`<= 80` regs, zero spills), and fused `sm_86` Tensor Core NVFP4 and MXFP8 grouped-expert prefill kernels (`58 to 64` regs/thread, zero spills, zero BF16 weight scratch). Serial greedy decode uses two-stage FP32 GPU argmax across both Inkling-2-Mini and GLM-5.3-Flash. PEFT LoRA adapters (such as `harness-hub/Inkling-2-Mini-pi-adapted`) fuse into BF16 weights on GPU before Q4 packing with zero runtime overhead. The native `mtp.safetensors` DSpark and Markov RNN drafter executes all greedy speculative steps on GPU with zero intermediate host syncs via zero-copy mapped pinned `markov_w1` (`0` bytes VRAM) and O(1) exact SConv history rollback.
- **Layer-by-layer macro-batch prefill and content-bound prefix caching.** Expert-major prefill processes up to 8,192 tokens layer by layer so each layer's RAM or NVMe experts stream across PCIe once per macro-batch into Ampere `M=16` Tensor Core tiles without evicting hot decode slots. Prompt snapshots cache in RAM (reusing exact live-repeat logits in under 10 ms) or `.m3tispfx` files on NVMe, with GLM disk fingerprints (`glm53v3`) bound to full loaded safetensors content, drafter packing mode, and pre-prewarm pack file identity.
- **Decoupled HTTP/1.1 and SSE server and hardened `io_uring`.** `m3tis serve` runs 12 bounded I/O worker threads with pre-body generation admission (cap 8) so `/health` and `/v1/models` stay responsive under load, 5 s header and 30 s body read deadlines, a 64 KiB header cap, bounded 2 s GPU token-send backpressure with SSE error signaling on slow-client timeout, exact consumed completion token counts, and an incremental UTF-8-safe stop matcher across SSE chat, non-streaming chat, and `/v1/completions`. All `io_uring` demand, prefill, speculative, and layer-ahead rings validate full read lengths, isolate poisoned rings, keep target tickets reserved until drained, and share the open pack descriptor with `F_DUPFD_CLOEXEC`.

## Requirements

- Linux x86_64 with `io_uring` support (kernel 5.10 or newer) and `liburing` headers (`liburing-dev` or `liburing`).
- NVIDIA GPU with Compute Capability 8.6 (RTX 3090 or Ampere workstation card) and NVIDIA CUDA Toolkit (`nvcc`) plus CUDA driver (`libcuda.so`).
- Rust toolchain (edition 2024, Rust 1.85 or newer) and a C++20 compiler (`g++` with AVX2, FMA, and F16C).
- 24 GiB GPU VRAM, 32 to 64 GiB system RAM, and an NVMe SSD for GLM-5.3-Flash.

## Build and test

Build the release binary and run the 54-test workspace suite (25 GPU kernel tests in `m3tis-cuda`, verified with zero compiler warnings and zero hazards under `compute-sanitizer --tool racecheck`). Set `M3TIS_CUDA_ARCH` if you want to target a different SM architecture than `sm_86`.

```bash
cargo build --release
cargo test --workspace
```

To include the real GLM-5.3 BPE tokenizer parity test, pass `M3TIS_TEST_TOKENIZER`:

```bash
M3TIS_TEST_TOKENIZER=/path/to/tokenizer.json cargo test --workspace
```

The build produces `./target/release/m3tis`.

## Quick start

List built-in catalog models (`glm-5.3-flash`, `ornith-1.5-35b`, `ornith-1.5-122b`, `ornith-1.5-397b`, and `inkling-2-mini`):

```bash
./target/release/m3tis models
```

1. Pull a model and its companion drafter or default Pi LoRA adapter (for example `inkling-2-mini`, `ornith-1.5-35b`, `ornith-1.5-122b`, or `glm-5.3-flash`):

```bash
./target/release/m3tis pull inkling-2-mini
./target/release/m3tis pull ornith-1.5-35b
# Or pull Ornith-1.5-122B + 122B-DFlash2, or GLM-5.3-Flash + DFlash2:
./target/release/m3tis pull ornith-1.5-122b
./target/release/m3tis pull glm-5.3-flash
```

2. If you pulled an upstream EXL3 safetensors checkpoint without a pre-packed `experts.m3tis`, pack its routed experts once (not needed for `inkling-2-mini`, which loads NVFP4 and MXFP8 safetensors directly):

```bash
python3 tools/m3tis_pack.py /path/to/model-dir /path/to/model-dir/experts.m3tis
```

3. Start the OpenAI-compatible HTTP and SSE server. Named catalog models configure their preset, context window, RAM pool, drafter, and default Pi LoRA automatically:

```bash
./target/release/m3tis serve inkling-2-mini
./target/release/m3tis serve ornith-1.5-35b
# Or serve 122B or GLM-5.3-Flash:
./target/release/m3tis serve ornith-1.5-122b
./target/release/m3tis serve glm-5.3-flash
```

To pull and serve in one command, run `./target/release/m3tis run <model>`. You can also pass any local checkpoint directory (and optional `.m3tis` path) directly.

4. Query the server with any OpenAI-compatible client:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
	-H "Content-Type: application/json" \
	-d '{
		"model": "ornith-1.5-35b",
		"messages": [{"role": "user", "content": "Write a ring buffer in Rust."}],
		"max_tokens": 512,
		"stream": true
	}'
```

Endpoints exposed by `m3tis serve`:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (supports `stream: true` SSE, OpenAI `tools` and streaming `tool_calls`, `<think>` to `reasoning_content` splitting, and `prompt_tokens_details.cached_tokens`)
- `POST /v1/completions`

## Use with Pi

M3TiS writes a local `m3tis` custom provider entry directly into `~/.pi/agent/models.json` for [Pi](https://pi.dev) (tested with Pi 1.6.0) covering all catalog models:

```bash
# 1. Configure ~/.pi/agent/models.json (idempotent, preserves existing providers)
./target/release/m3tis pi setup

# 2. Start the server in one terminal
./target/release/m3tis serve ornith-1.5-122b

# 3. Launch Pi against your local model with full tool calling
pi --provider m3tis --model ornith-1.5-122b
# Or launch through M3TiS after checking /health:
./target/release/m3tis pi launch --model ornith-1.5-122b
```

Run `./target/release/m3tis pi status` to check your Pi CLI version, `~/.pi/agent/models.json`, and local server health.

## Pack and bundle checkpoints

If you start from an upstream EXL3 3.0 bpw GLM-5.3-Flash safetensors checkpoint, build a v1 pack, requantize the cold 70% Zipf tail to 2-bit on GPU, and bundle the non-routed tensors:

```bash
# 1. Pack 4K-aligned uniform 3-bit routed experts (.m3tis v1, ~107 GiB)
python3 tools/m3tis_pack.py /path/to/exl3-3bpw-ckpt glm53_v1_3b.m3tis

# 2. Optional: collect routing counts to rank hot experts
./target/release/m3tis forward-check /path/to/exl3-3bpw-ckpt glm53_v1_3b.m3tis \
	--prompt-file calibration.txt --max-tokens 256 --save-zipf zipf_hits.bin

# 3. Build mixed 3b hot / 2b cold v2 pack on GPU (~81.5 GiB)
./target/release/m3tis pack-v2 glm53_v1_3b.m3tis glm53_v2_3b2b.m3tis \
	--requant-cold-2b --zipf zipf_hits.bin --hot-frac 0.30

# 4. Build a self-contained ~98.5 GiB bundle (strips duplicate trellises, MTP, and vision)
python3 tools/m3tis_bundle.py /path/to/exl3-3bpw-ckpt glm53_v2_3b2b.m3tis \
	./GLM-5.3-Flash-Uncensored-M3TiS-v2
```

## CLI reference

```text
m3tis models
m3tis pull <model|owner/repo> [--no-drafter] [--no-lora] [--force]
m3tis run <model|owner/repo|dir> [--host 127.0.0.1] [--port 8080] [--lora <dir|repo> | --no-lora] [--kv-tier q4|int8|bf16] [options]
m3tis serve <model|owner/repo|dir> [pack.m3tis] [--preset exact|balanced|turbo|ludicrous|warp] [--drafter <dir> | --no-drafter] [--lora <dir|repo> | --no-lora] [--kv-tier q4|int8|bf16] [--kv-sink 64] [--kv-window 2048] [options]
m3tis pi [setup|launch|status] [--url http://127.0.0.1:8080/v1] [--model glm-5.3-flash] [-- <pi args...>]
m3tis info <pack.m3tis>
m3tis bench-io <pack.m3tis> [--qd 24] [--gb 12] [--fixed] [--sqpoll]
m3tis bench-pool <pack.m3tis> [--ram-gib 20] [--vram-gib 4.5] [--rounds 25] [--spec 3] [--policy 2q|clock]
m3tis bench-moe <checkpoint_dir> [pack.m3tis] [--iters 50]
m3tis forward-check <model|checkpoint_dir> [pack.m3tis] (--tokens <csv> | --prompt <text> | --prompt-file <path>) [--lora <dir|repo> | --no-lora] [--kv-tier q4|int8|bf16] [--kv-sink 64] [--kv-window 2048] [options]
m3tis pack-v2 <hot_3b.m3tis> <out_v2.m3tis> (--cold-pack <2b.m3tis> | --requant-cold-2b) [--codebook auto|mcg|mul1] [--zipf <hits.bin>] [--hot-frac 0.30]
```

Built-in presets for `forward-check` and `serve`:

- `exact`: Bit-exact routing without residency bias or NVMe pruning.
- `balanced`: Light residency bias (`strict_k=3`) and strict NVMe gating for top experts.
- `turbo`: Higher NVMe mass pruning with moderate draft depth.
- `ludicrous`: Aggressive NVMe mass pruning.
- `warp`: Exclusive VRAM and RAM prewarming, residency-biased tail routing (`strict_k=2`), confidence-gated NVMe pruning (`--nvme-prune-prob 0.65`), and 7-token DFlash2 drafting (51 to 74 tok/s on GLM-5.3-Flash; 93 to 107 tok/s on `Ornith-1.5-122B`).

## Limitations

- **Supported model families.** M3TiS currently implements GLM-5.3-Flash (`glm5_moe_dsa`, EXL3 MCG plus DFlash2), Qwen3.5-MoE (`qwen3_5_moe`, EXL3 `mul1` plus DFlash v1 and DFlash2), and Inkling-2-Mini (`inkling2_loop`, NVFP4 and MXFP8 plus native DSpark and Markov RNN MTP). Vision tensors are not loaded.
- **Ampere-focused kernels.** Custom PTX and Tensor Core kernels target `sm_86`. Other CUDA architectures may compile with `M3TIS_CUDA_ARCH` but have not been tuned or verified.
- **Single-request GPU execution.** `m3tis serve` runs one active generation on the GPU at a time without continuous multi-user batching. Twelve I/O worker threads and a pre-body admission queue (cap 8) keep `/health` and `/v1/models` responsive and reject overload with HTTP 503.
- **Cold startup time.** On-GPU Q4 dense packing plus VRAM and RAM prewarming takes roughly 6 seconds for `Ornith-1.5-35B-A3B`, 8.7 seconds for `Inkling-2-Mini` (including 96/96 LoRA fusion and MTP head folding), 17 seconds for `Ornith-1.5-122B`, and 21 to 26 seconds for `GLM-5.3-Flash` before serving requests.

## License

M3TiS is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
