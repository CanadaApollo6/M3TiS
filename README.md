# M3TiS

M3TiS is a zero-dependency Rust, C++, and CUDA inference engine for large sparse Mixture-of-Experts and dense hybrid language models on single-GPU consumer workstations. For sparse MoE checkpoints, it treats GPU VRAM, pinned host RAM, and raw NVMe storage (`O_DIRECT` via dual Linux `io_uring` rings) as one exclusive 3-tier expert residency pool.

On one NVIDIA RTX 3090 (24 GiB VRAM), Intel i5-13600K, 64 GiB DDR5, and one Samsung 990 PRO NVMe drive, M3TiS runs seven model families (up to 594B total parameters) with native streaming vision encoders (Qwen3-VL and Inkling-2, 0 MiB idle VRAM), shared-prefix lockstep batched decode (`B=2..8`), direct `cp.async` EXL3 dense execution (`1b..8b` MCG and `mul1`), a unified NVMe disk prefix cache (`M3TISPFX` v2), and a persistent pre-packed NVMe dense weight cache (`M3TISWGT` v1):

- **Qwen4-35B-A3B** (`qwen4_moe`, 35B total parameters, 3B active, turboderp EXL3 3.65 bpw `M3TISPK3` routed experts 100% resident in VRAM with `6.22 GiB` VRAM spare at 4K or `5.64 GiB` spare at 64K default and `0.0 GiB` default host RAM expert cache, a 20.8 GB PLE n-gram table read on demand from NVMe via `O_DIRECT` and `io_uring`, EXL3 `embed_tokens.trellis`, four fp32 hyper-connection streams, QSA sparse attention with FP16 WHT-Q4 and INT8 tiered KV up to 256K, zero-sync resident CUDA Graphs, Q4 `Qwen4-35B-A3B-Dflash2` (`block=8`, `GQA=8`, 163.5 MiB VRAM), native on-demand `Qwen3_5VisionModel` with FP16 3D M-RoPE, token-ID-driven anti-injection Qwen4 chat and tool protocol, shared-prefix `B=2..8` dense and sparse batching, `M3TISPFX` v2 NVMe prefix caching, and `M3TISWGT` v1 weight caching). On a quiet RTX 3090 it reaches **523.3 tok/s** warm median (**525.4 tok/s** peak, **509.5 tok/s** cold, `7.11 tok/rd`, `88.2%` accept) on Rust code edits, **507.3 tok/s** warm (**489.7 tok/s** cold, `6.73 tok/rd`) on a complete 516-token `RingBuf<T>` that passes 3/3 `rustc --test` cases, **343.0 tok/s** warm median on novel Rust codegen, **187.6 tok/s** serial zero-sync resident graph decode, **470.9 agg tok/s** shared-prefix `B=8` batched decode (**2.51x** serial, `+0.0 MiB` idle VRAM), **3,578.7 tok/s** cold 6.8K prefill (**3,542.9 tok/s** on 1.5K vision prompts, **1,973.0 tok/s** on a verified 115K cold-archive needle at 128K WHT-Q4 KV with `4.84 GiB` VRAM spare and **121.4 tok/s** DFlash2 decode), **0.125 s** 6.8K (**16.4x**) and **0.59 s** 115K (**97.8x**) cross-restart `M3TISPFX` v2 NVMe reloads, and **4.48 s** warm startup from `M3TISWGT` v1 (**1.95x** faster than 8.75 s cold).

- **GLM-5.3-Flash** (320B total parameters, 18B active, EXL3 MCG 3-bit and 2-bit routed experts with DFlash2 and CUDA Driver Graphs). It reaches **79.7 tok/s** median (**82.5 tok/s** peak) on 512-token Rust edits, **73.8 tok/s** on novel Rust code generation, **59.5 tok/s** median (**65.2 tok/s** peak) on prose, **679.9 tok/s** cold prefill at 128K context, **0.21 s** time to first token from a 128K NVMe prefix cache, **40.0x** cross-restart `M3TISPFX` v2 prefix reload, and **9.58 s** warm startup from `M3TISWGT` v1 (**4.62x** faster than 44.27 s cold BF16 packing).
- **Qwen3.5-MoE and Ornith-1.5** (EXL3 `mul1` routed experts with DFlash v1 and DFlash2, plus native on-demand `Qwen3_5VisionModel` with 3D M-RoPE). `Ornith-1.5-35B-A3B` runs with CUDA Driver Graphs, swapped-operand `sm_86` Tensor Core kernels, stacked projections, and an exact 6-gram prompt-copy proposer ahead of DFlash v1, reaching **365.6 tok/s** on novel Rust code (quiet GPU, 7.72 ms unpreempted `nsys` round median), **416.6 to 426.4 tok/s** on code edits, **654.0 tok/s** aggregate shared-prefix `B=8` batched decode (**2.83x** over `B=1` serial), **4,677.8 tok/s** cold macro-batch prefill (**4,589.0 tok/s** on 5.5K WHT-Q4 cold KV), **9.5 ms** live-repeat prefix hits, **7.0x** cross-restart NVMe prefix reload, and **0.50 to 0.77 s** warm dense weight cache reload. `Ornith-1.5-122B` reaches **1,158.3 tok/s** cold 8K prefill, **92.7 to 106.7 tok/s** warm Rust decode under `--preset warp` (**54.2 to 58.5 tok/s** under `--preset exact`), and **1,015.4 tok/s** prefill with **42.0 to 50.4 tok/s** decode in live 7.5K to 10.3K Pi tool-calling sessions with zero NVMe misses.
- **Qwen3.8-27B** (`qwen3_5`, dense 27B hybrid with 48 GatedDeltaNet layers, 16 gated GQA layers, dense SwiGLU `FF=17408`, direct `cp.async` EXL3 dense execution on unmodified trellis weights, 256-module GPU-fused `harness-hub/Qwen3.8-27B-pi-adapted` thinking LoRA, double-buffered `cp.async` Q4 Tensor Core decode, CUDA Driver Graphs, `incoai/Qwen3.8-27B-DFlash2`, and native on-demand `Qwen3_5VisionModel` at `0.999537` cosine parity against Hugging Face `transformers 5.24.0`). With `--no-lora`, direct EXL3 cuts cold startup from 25.62 s to **7.52 to 8.98 s** (**2.9 to 3.4x** faster, zero weight cache required), saves **1.40 GiB** VRAM (`13.46` to `12.06 GiB` dense), and raises median serial decode by **+6.4%** (**31.75** vs 29.85 tok/s across 5 interleaved runs). With Pi LoRA active, warm `M3TISWGT` v1 startup drops from 31.80 s to **13.34 s**. It fits Q4 target, Q4 DFlash2, and 64K WHT-Q4 KV in **16.16 GiB** VRAM (or Q3 target, Q3 DFlash2, and 128K WHT-Q4 KV in **14.37 GiB** VRAM), reaching **166.0 tok/s** on Rust code edits, **116.6 to 137.0 tok/s** on novel Rust code generation, **86.5 to 90.7 tok/s** on prose, **272.1 tok/s** aggregate `B=8` batched decode (**5.51x** over `B=1` serial), **458.8 tok/s** cold prefill on a 14K cold-archive needle prompt, and **12.7x** cross-restart NVMe prefix reload with Pi LoRA and vision.
- **Inkling-2-Mini and Inkling-2-Small** (`inkling2_loop` and `inkling2`). `Inkling-2-Mini` runs 24 physical layers unrolled to 48 logical visits with LUT-vectorized 8-lane `uint4` NVFP4 and MXFP8 routed experts, `K % 256` `cp.async` Q4 TC `m8`, full 48-visit and SConv CUDA Driver Graphs, `incoai/Inkling-2-Mini-DFlash2` as the default drafter alongside native `mtp.safetensors` DSpark fallback, load-time fused `harness-hub/Inkling-2-Mini-pi-adapted` thinking LoRA, and native on-demand `Inkling2VisionModel` Perception-Encoder ViT. It loads 100% VRAM-resident on RTX 3090 in **8.26 s** warm with `M3TISWGT` v1 (**3.34x** faster than 27.55 s baseline cold load, with 667.3 MiB dense in 0.42 s and 211.3 MiB DFlash2 in 0.13 s), reaching **125.7 tok/s** on code edits, **99.1 tok/s** in live `m3tis serve` Rust code generation (**85.9 tok/s** interleaved steady-state on a shared desktop GPU, **91.6 tok/s** uncontended serial), **242.2 tok/s** aggregate `B=8` batched decode (**2.50x** over `B=1` serial), **798.7 to 886.7 tok/s** fused `sm_86` Tensor Core NVFP4 and MXFP8 prefill, **4.4x** cross-restart NVMe prefix reload, and 128K context with 24/24 lossless experts in VRAM via WHT-Q4 tiered KV. `Inkling-2-Small` (`inkling2`, **594B total parameters**, ~15.4B active, 48 physical non-looped layers, `D=4608`, 384 routed experts per layer, `top_k=8`, `I=2304`, `Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw` `160.4 GiB` `M3TISPK2` MCG experts with zero-padding 2-slab `open_bounded(64)` split slabs (`1,778` VRAM slots + `2,810 to 3,225` pinned RAM slots) and SiTU softcapped SwiGLU, built-in 5-layer Q4 DSpark `mtp.safetensors` (`997.8 MiB` VRAM, 8 target taps), native `Inkling2VisionModel`, WHT-Q4 tiered KV, shared-prefix batching, `M3TISPFX` v2, and `M3TISWGT` v1) reaches on a quiet RTX 3090 **75.97 tok/s** peak (**69.56 tok/s** warm median, **30.71 tok/s** cold, `7.73 tok/rd`, `97.4%` accept) on Rust code edits (with a complete 992-token `RingBuf<T>` edit at **42.99 tok/s** cold passing 3/3 `rustc --test` cases), **58.99 tok/s** peak (**48.84 tok/s** warm median, **25.12 tok/s** cold) on novel Rust codegen, **29.53 tok/s** peak (**26.54 tok/s** warm median) on prose, **40.27 tok/s** warm serial `--no-drafter` (`97.5%` VRAM hit), **8.14 tok/s** warm lossless `--preset exact` (`6.68 tok/rd`, `83.7%` acc, 64/64 bit-exact parity vs serial), **60.79 agg tok/s** shared-prefix `B=4` batched decode (`+0.0 MiB` idle VRAM), **0.239 s** cross-restart 6.6K WHT-Q4 `M3TISPFX` v2 NVMe reload with exact needle recall (`FALCON-8412-RIDGE`), **19.29 tok/s** warm native multimodal vision decode (`+0.0 MiB` idle VRAM), and **1.57 s** `M3TISWGT` v1 hit (`3,940.8 MiB` dense Q4 + 18,432 expert scales; **12.04 s** `exact` / **18.95 s** `warp` warm load).
- **Qwen3.8-Flash-Next** (`qwen4_exp`, 125B total parameters, about 6B active, turboderp EXL3 2.68 bpw routed experts in a VRAM and pinned-RAM cache, a 48 GiB PLE n-gram table read from NVMe, four fp32 hyper-connection streams, QSA sparse attention with FP16 WHT-Q4 and INT8 tiered KV up to 256K, exact INT8 decode CUDA Graphs with adaptive pre-gating, native on-demand `Qwen3_5VisionModel` with FP16 3D M-RoPE, shared-prefix `B=2..8` dense and sparse batching, `M3TISPFX` v2 NVMe prefix caching, `M3TISWGT` v1 weight caching, default Q4 `Qwen3.8-Flash-Next-DFlash2` (`block=8`, `GQA=4`, `306.8 MiB` VRAM, completed-layer 4-stream HC mean taps), and opt-in `M3TIS_QWEN4_MTP=1` built-in MTP fallback). On a quiet RTX 3090 at the default 32K context, default DFlash2 reaches **230.2 tok/s** warm (**141.2 to 155.6 tok/s** cold, `5.08 tok/rd`, `80.3%` accept) on 128-token Rust codegen, **189.9 tok/s** warm median (**176.6 tok/s** cold, `5.69 tok/rd`, `97.7%` accept) on 255-token Rust edits, **175.8 tok/s** warm median (**150.6 tok/s** cold, `4.27 tok/rd`) on 255-token novel Rust codegen, **136.2 tok/s** warm median (**117.6 tok/s** cold) on 255-token prose, **99.99 tok/s** cold multimodal vision decode (`4.40 tok/rd`), and **54,822 tok/s** (**27.8x**) cross-restart 8K sparse QSA `M3TISPFX` v2 NVMe reload, while using **530.8 MiB less VRAM** than MTP (`+319` more VRAM-resident experts). With FP16 WHT-Q4 tiered KV (`--kv-tier q4`), `state+kv` drops from `1,892.3 MiB` to **895.8 MiB** at 64K (`-996.5 MiB`), adding **+628** VRAM-resident routed experts (`+283` at 32K) and reaching **1,319.4 tok/s** cold prefill on a verified 40K cold-archive needle with 0 NVMe misses. Serial decode reaches **94.4 tok/s** on new prompts (**105.2 tok/s** warm repeat), opt-in `M3TIS_QWEN4_MTP=1` reaches **181.9 tok/s** warm Rust codegen, shared-prefix `B=8` batched decode reaches **248.8 agg tok/s** warm at 32K (**270.3 agg tok/s** at 4K, **204.4 agg tok/s** cold 6K sparse QSA `B=4`, `+0.0 MiB` idle VRAM), `M3TISPFX` v2 reloads 6K in **0.14 s** (**19.0x**), and `M3TISWGT` v1 loads dense weights in **1.38 s** (**15.73 s** warm load).

![M3TiS RTX 3090 Benchmarks](docs/assets/benchmarks.png)

## Benchmarks

All numbers below were measured on one NVIDIA RTX 3090 (24 GiB VRAM), Intel i5-13600K, 64 GiB DDR5, and one Samsung 990 PRO NVMe SSD. Rows mark whether the run used a quiet GPU (`0%` background GPU load) or a shared desktop GPU (`45%` to `100%` background GPU load, about 18.6 to 19.1 GiB free VRAM).

### GLM-5.3-Flash (320B total, 18B active)

Measured with `glm53_v2_3b2b.m3tis` (81.51 GiB, 30% 3-bit hot experts and 70% 2-bit cold experts) paired with `incoai/GLM-5.3-Flash-DFlash2` and CUDA Driver Graphs.

| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| Rust code edit (512 tokens, warm, 6 interleaved runs) | `--preset warp`, CUDA Graphs, Q4 dense, DFlash2 | **79.66 tok/s** median (**82.46 tok/s** peak; 7.86 tok/round, 98.2% to 98.9% accept, 2.77 ms/round draft) | 640-token verified edit passes `rustc --test` at **72.36 tok/s** warm (**52.34 tok/s** cold) |
| Rust code decode (512 tokens, warm) | `--preset warp`, Q4 dense, DFlash2 | **73.80 tok/s** (5.44 tok/round, 72.0% draft accept) | Generated `RingBuf<T>` compiles and passes 4/4 `rustc --test` cases |
| Rust code decode (512 tokens, cold) | `--preset warp`, Q4 dense, DFlash2 | **52.40 to 61.56 tok/s** | Same compiled Rust verification |
| Prose decode (160 tokens, warm, 6 runs) | `--preset warp`, CUDA Graphs, Q4 dense, DFlash2 | **59.49 tok/s** median (**65.22 tok/s** peak; 50.93 to 65.22 tok/s) | Clean prose, bit-exact graph vs eager parity |
| Serial decode (128 tokens, `--no-drafter`) | `--preset warp`, CUDA Graphs, GPU FP32 argmax | **42.10 tok/s** warm (**35.77 tok/s** cold) | Zero-drafter baseline |
| 128K context cold prefill (114,261 tokens) | `--max-ctx 131072 --kv-int8 --prefill-batch 8192` | **679.91 tok/s** (168.05 s total, 1.77 GiB KV state) | Exact verbatim needle recall (`HYPERNOVA-ZENITH-128K`) at token 20 |
| 128K NVMe disk prefix reload (new process) | `--prefix-cache-dir`, 877.03 MiB `.m3tispfx` | **0.21 s TTFT** (538,876 tok/s effective) | Bit-exact top-5 logits and bit-exact output tokens |
| `M3TISPFX` v2 cross-restart prefix reload | Default NVMe disk cache + 1-token suffix check | **40.0x** speedup (`13.60 s` cold to `0.34 s` reload) | Bit-exact tokens on exact hit and `20+1` 1-token suffix exact prefill routing |
| Warm startup (`M3TISWGT` v1 weight cache) | Default `--weight-cache-dir`, 4.94 GiB Q4 + 587 MiB DFlash2 | **9.58 s** total (**4.62x** faster than 44.27 s cold BF16 pack; 3.43 s dense + 0.45 s drafter) | 6-decimal first-token logit parity, bit-exact tokens, and `30/30` `M3TISPFX` v2 hit |

### Qwen3.5-MoE and Ornith-1.5 (`qwen3_5_moe`)

Measured with `Ornith-1.5-35B-A3B` (3.0 bpw EXL3 `mul1`, 11.25 GiB `experts.m3tis`, 100% VRAM-resident with 5.1 to 5.7 GiB VRAM left, paired with `ornith-ai/Ornith-1.5-35B-A3B-DFlash`) and `Ornith-1.5-122B` (3.0 bpw EXL3 `mul1`, 40.50 GiB `experts.m3tis`, 3,998 to 4,190 Tier-1 VRAM slots plus 9,102 Tier-2 pinned RAM slots, paired with `incoai/Ornith-1.5-122B-DFlash2`). All runs use lossless greedy DFlash verification with zero NVMe misses during decode.

| Model and workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| `Ornith-1.5-35B-A3B` Rust code (256 tokens, quiet GPU) | CUDA Graphs, swapped-MMA Q4 and EXL3, DFlash v1 (`max-drafts=5`) | **365.62 tok/s** warm (3.10 tok/round, 42.6% accept, 8.5 ms/round; **7.72 ms/round** unpreempted `nsys` median) | 100% VRAM hit, bit-exact greedy parity (`GPU argmax`) |
| `Ornith-1.5-35B-A3B` Rust code edit (256 tokens, shared GPU) | CUDA Graphs, 6-gram prompt-copy (`copy_d=7`) plus DFlash v1 | **416.6 to 426.4 tok/s** under 60% bg GPU load (7.50 tok/round, 93.6% accept, `dr=0.00s`, `com=0.00s`) | Bit-exact 128/128 tokens vs serial greedy baseline |
| `Ornith-1.5-35B-A3B` shared-prefix batched decode (`B=8`) | `--batch 8 --temp 0.7 --no-drafter`, 128 tok, median of 3 warm runs | **654.01 agg tok/s** (**2.83x** over `231.07 tok/s` `B=1` serial) | Bit-exact greedy parity vs `B=1`, 0 MiB retained idle VRAM |
| `Ornith-1.5-35B-A3B` 2K macro and 5.5K Q4 prefill (quiet GPU) | TC FlashAttn-2, multi-split TC cold KV (`--kv-tier q4 --kv-window 1024`) | **4,677.8 tok/s** serial, **4,362.7 tok/s** DFlash (1,955 tok); **4,589.0 tok/s** (`chunk=256`) and **4,581.7 tok/s** (`chunk=64`) on 5,512 tok | Exact live-repeat hit in **9.5 ms** (581,609 tok/s on 5,512 tok), bit-exact tokens |
| `Ornith-1.5-35B-A3B` `M3TISPFX` v2 NVMe reload (3,425 tok) | Cross-restart `--prefix-cache-dir` + `2240->2241` eviction boundary check | **7.0x** speedup (`977 ms` cold to `141 ms` reload) | Bit-exact cross-restart tokens; boundary logits within EXL3 `atomicAdd` repeatability envelope |
| `Ornith-1.5-35B-A3B` warm startup (`M3TISWGT` v1) | Default `--weight-cache-dir` (1.08 GiB dense + 207 MiB DFlash) | **8.14 to 8.59 s** total (**0.50 to 0.77 s** dense hit + **0.19 s** DFlash hit, plus ~4.0 to 4.4 s expert prewarm) | Bit-exact tokens and `M3TISPFX` v2 hit across cold and warm loads; `--dense-exl3` Force hits 119.5 tok/s serial |
| `Ornith-1.5-35B-A3B` live Pi session (7.4K to 7.7K ctx, shared GPU) | `m3tis serve ornith-1.5-35b` + Pi 1.6.0 | **2,840.3 tok/s** prefill (2.62 s), **153.3 to 256.6 tok/s** decode (179 ms cached TTFT) | Multi-turn `read` tool call and accurate crate summary |
| `Ornith-1.5-35B-A3B` 29K cold-archive needle (`max_ctx=65536`, shared GPU) | `--kv-tier q4` (default), DFlash v1, TC cold prefill | **1,338.9 tok/s** prefill (vs 1,360.6 BF16), `690.3 MiB` state+kv (vs `1,516.7 MiB` BF16, **2.20x** smaller), **0.17 s** warm prefix restore | Exact verbatim recall (`M3TIS-SAPPHIRE-9042-DELTA`) from >27K deep in WHT-Q4 cold archive |
| `Ornith-1.5-122B` Rust `RingBuf<T>` (685 to 690 tok, warm) | `--preset warp` (`rb=0.05` to `0.12`, `strict_k=2`), DFlash2 | **92.68 to 106.73 tok/s** (6.12 to 6.16 tok/rd, 86.6% to 89.9% VRAM hit) | Generated `RingBuf<T>` compiles and passes 2/2 `rustc --test` cases |
| `Ornith-1.5-122B` Rust `RingBuf<T>` (634 to 671 tok, cold) | `--preset warp` (`rb=0.05` to `0.12`, `strict_k=2`), DFlash2 | **73.42 to 84.32 tok/s** (0 NVMe misses) | Same compiled `rustc --test` verification |
| `Ornith-1.5-122B` Rust `RingBuf<T>` (690 tok, exact) | `--preset exact`, DFlash2 (`conf=0.85`) | **54.23 to 58.45 tok/s** warm, **44.42 tok/s** cold (92.9% acc) | Exact routing, passes 2/2 `rustc --test` cases, 0 NVMe misses |
| `Ornith-1.5-122B` 8K context prefill and prose decode | `--prefill-batch 8192`, TC FlashAttn-2 GQA, `--preset warp` | **1,158.3 tok/s** cold prefill (6.93 s), **41.2 cold / 52.8 tok/s** warm decode (110 ms cached TTFT) | 90.4% warm VRAM hit, bit-exact macro prefill parity, 0 NVMe misses |
| `Ornith-1.5-122B` live Pi session (7.5K to 10.3K ctx) | `m3tis serve ornith-1.5-122b` (`warp`) + Pi 1.6.0 | **1,015.4 tok/s** cold prefill (7.38 s), **50.38 tok/s** Turn 1 (6.28 tok/rd), **42.04 tok/s** Turn 2 at 10.3K ctx | Multi-turn `read` + `bash` (`cargo test`), 0 NVMe misses |

### Qwen3.8-27B (`qwen3_5`)

`metis pull qwen3.8-27b` installs `CanadaApollo6/Qwen3.8-27B-M3TiS-v2`. An existing `Qwen3.8-27B-exl3@4.00bpw` directory keeps the Qwen launch defaults when served by path.

Measured with `turboderp/Qwen3.8-27B-exl3@4.00bpw` loaded directly from safetensors (zero `.m3tis` pack), chunked GPU EXL3 dequant, 256/256 load-time GPU-fused `harness-hub/Qwen3.8-27B-pi-adapted` thinking LoRA modules, affine Q4 (`13.46 GiB`) or Q3 (`10.63 GiB`) packing, double-buffered `cp.async` Q4 Tensor Core `m8` decode, full 64-layer CUDA Driver Graphs, `incoai/Qwen3.8-27B-DFlash2` (`1.00 GiB` Q4 or `0.79 GiB` Q3), and on-demand streaming `Qwen3_5VisionModel` on a desktop RTX 3090 (about 18.7 GiB free VRAM at startup).

| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| Rust code edit (636-tok prompt, 599 gen tok, 2 interleaved rounds) | Q4 dense, DFlash2 Q4, CUDA Graphs, Pi LoRA | **162.0 to 166.0 tok/s** (7.40 tok/round, 92.0% accept, 81 rounds; **482.8 to 523.4 tok/s** cold prefill, **16,686 to 18,463 tok/s** cached hit) | Pure DFlash2 beats opt-in 6-gram prompt copy (`142.5 to 153.4 tok/s`) by 10% to 14% |
| Novel Rust codegen (`--thinking`, 512 to 1,535 tok) | Q4 dense, DFlash2 Q4, CUDA Graphs, Pi LoRA | **116.55 to 136.95 tok/s** (5.73 to 6.16 tok/round, 67.5% to 74.3% accept; 1,535-tok run 118.19 tok/s with Pi LoRA vs 114.06 tok/s without) | Generated 172-line `MinHeap<T: Ord>` compiles cleanly and passes 4/4 `rustc --test` cases |
| Prose decode (128 tok) | Q4 dense, DFlash2 Q4, CUDA Graphs | **86.49 to 90.67 tok/s** (3.97 tok/round, 43.0% accept) | Bit-exact 64/64 and 128/128 greedy parity vs serial and `M3TIS_NO_GRAPH=1` |
| Serial decode (128 tok, `--no-drafter`) | Direct `cp.async` EXL3 (`--no-lora`) vs Q4 dense (5 interleaved runs, 36% to 98% shared GPU) | **31.75 tok/s** median direct EXL3 (**+6.4%** vs **29.85 tok/s** Q4; 35.56 tok/s quiet) | 0 ULP `m=1` vs `m=2..=8` bit-exactness, 115.38 tok/s DFlash2, 195.72 tok/s `B=8` |
| Direct EXL3 & `M3TISWGT` v1 startup | `--no-lora` direct EXL3 (400 tensors) and Pi LoRA hybrid (144 direct EXL3 + 256 cached Q4) | **7.52 to 8.98 s** cold direct EXL3 (**2.9 to 3.4x** vs 25.62 s, **-1.40 GiB** VRAM); **13.34 s** warm Pi LoRA (vs 31.80 s) | Bit-exact tokens across cold, warm, and `M3TISPFX` v2 cross-load hits |
| Shared-prefix batched decode (`B=8`) | `--batch 8 --temp 0.7 --no-drafter`, 128 tok, median of 3 warm runs | **272.12 agg tok/s** (**5.51x** over `49.35 tok/s` `B=1` serial) | Bit-exact greedy parity vs `B=1`, 0 MiB retained idle VRAM |
| Native streaming vision (`Qwen3_5VisionModel`) | OpenAI `image_url` and `--image`, 3D M-RoPE, 0 MiB idle VRAM | Streams 1 ViT block at a time and frees all vision buffers on return | **0.999537** cosine similarity vs Hugging Face `transformers 5.24.0`, 6-decimal M-RoPE parity |
| `M3TISPFX` v2 NVMe reload (3,425 tok + Pi LoRA + vision) | Cross-restart `--prefix-cache-dir` + `2240->2241` eviction boundary check | **12.7x** speedup (`5,326 ms` cold to `421 ms` reload) | **0.000000** `max_abs` across all 248,320 logits at WHT-Q4 eviction boundary; SHA-256 image isolation |
| 14K cold-archive needle at 64K ctx (`14,069` tok) | `--max-ctx 65536 --kv-tier q4` (default), DFlash2 Q4 | **458.82 tok/s** cold prefill, **16.16 GiB** total VRAM (2.08 GiB spare) | Exact verbatim recall (`KESTREL-7491-QUARTZ`) from ~13.2K deep in WHT-Q4 cold archive |
| 128K context Q3 (`--max-ctx 131072`) | `--dense-q3 --drafter-q3 --kv-tier q4` | **42.00 to 44.62 tok/s** decode (3.22 tok/round), **14.37 GiB** total VRAM (3.76 GiB spare) | Fits full 128K context plus 27B dense model and DFlash2 on one 24 GiB GPU |

### Inkling-2-Mini (`inkling2_loop`)

`metis pull inkling` installs `CanadaApollo6/Inkling-2-Mini-M3TiS-v2`. Use the local directory path to serve an existing upstream checkpoint.

Measured with `thinkingmachines/Inkling-2-Mini` (24 physical layers unrolled to 48 logical visits, 20 NVFP4 layers plus 4 lossless MXFP8 coda layers totaling 14.94 GiB in VRAM, Q4 dense projections with `K % 256` `cp.async` TC `m8`, 8-lane `uint4` SMEM-LUT NVFP4 and MXFP8 MoE kernels, full 48-visit and SConv CUDA Driver Graphs, default `incoai/Inkling-2-Mini-DFlash2` drafter with native `mtp.safetensors` DSpark fallback, 96/96 load-time GPU-fused `harness-hub/Inkling-2-Mini-pi-adapted` thinking LoRA modules, and native on-demand `Inkling2VisionModel`). When less than 17.5 GiB VRAM is free, M3TiS compacts the 4 MXFP8 coda layers to NVFP4 on GPU (saving 1.82 GiB VRAM, cosine similarity 0.9961) to keep all 24 expert layers VRAM-resident.

| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| Rust code edit (DFlash2 + CUDA Graphs + LUT-NVFP4) | Default `incoai/Inkling-2-Mini-DFlash2` (`max_drafts=7`, `draft_conf=0.45`) | **125.73 tok/s** (`5.85 tok/rd`, **+99%** over prior `63.06 tok/s` DSpark) | 4-way bit-exact greedy parity across serial, DFlash2 graph, DFlash2 eager, and DSpark graph |
| Live `m3tis serve` Rust codegen (2,417 tok) | Default DFlash2 + Pi LoRA + CUDA Graphs | **99.11 tok/s** (`5.28 tok/rd`) | Generated Rust passes 2/2 `rustc --test` cases |
| Interleaved steady-state codegen (5 runs, ~53% shared GPU) | Serial vs native DSpark vs default DFlash2 | **85.93 tok/s** DFlash2 (**+82.8%** over `47.01` serial, **+34.9%** over `63.72` DSpark); **91.56 tok/s** uncontended serial | 4-way bit-exact greedy parity (`GPU argmax`) |
| Shared-prefix batched decode (`B=8`) | `--batch 8 --temp 0.7 --no-drafter`, 128 tok, median of 3 warm runs | **242.16 agg tok/s** (**2.50x** over `96.89 tok/s` `B=1` serial, **1.86x** over `B=1` DFlash2) | Bit-exact greedy parity vs `B=1`, 0 MiB retained idle VRAM |
| Fused TC NVFP4 and MXFP8 prefill (955 tok, quiet GPU) | `--no-drafter`, `--chunk-rows 256` and `512` | **798.70 tok/s** at `chunk=256` (**+50.5%** vs 530.53); **886.70 tok/s** at `chunk=512` (**+111.8%** vs 418.57) | `58 to 64` regs/thread, 0 spill bytes, bit-exact output tokens vs scalar prefill |
| `M3TISPFX` v2 NVMe reload (4,082 tok + SWA-1024 + WHT-Q4 + DFlash2) | Cross-restart `--prefix-cache-dir` + `2240->2241` eviction boundary check | **4.4x** speedup (`8,500 ms` cold to `1,937 ms` reload); disk-only `slots=0` exact | **0.000000** `max_abs` across all 201,024 logits at WHT-Q4 eviction boundary |
| Warm startup (`M3TISWGT` v1 + `O_DIRECT` pinned DMA) | Default `--weight-cache-dir` (667.3 MiB dense+LoRA + 211.3 MiB DFlash2) | **8.26 s** warm (**3.34x** faster than 27.55 s baseline; **0.42 s** dense + **0.13 s** DFlash2) | Bit-exact tokens and shared `M3TISPFX` v2 hit across cold, warm, and `--no-weight-cache` |
| Native streaming vision (`Inkling2VisionModel`) | Perception-Encoder ViT + CLS + LayerScale, OpenAI `image_url` and `--image` | Streams 1 ViT block at a time, 0 MiB idle VRAM | Verified live on RTX 3090 via CLI and HTTP server with SHA-256 multimodal prefix caching |
| 33.7K cold-archive needle at 128K ctx (`max_ctx=131072`, shared GPU) | `--kv-tier q4` (default), TC cold prefill | **275.2 tok/s** prefill, **33.2 to 34.9 tok/s** DSpark decode | Fits **128K context plus 24/24 lossless native experts** in VRAM with 0.70 GiB spare; exact verbatim recall (`M3TIS-SAPPHIRE-9042-DELTA`) |

### Inkling-2-Small (`inkling2`, 594B total, ~15.4B active)

`metis pull inkling-2-small` installs `CanadaApollo6/Inkling-2-Small-M3TiS-v2` (`177.4 GiB` slim bundle shipping the pre-packed, byte-verified `160.42 GiB` `M3TISPK2` `experts.m3tis`, `3.19 GiB` `mtp.safetensors`, and `13.72 GiB` non-routed dense, vision, and scale shards). An existing `Inkling-2-Small-EXL3-2.35bpw` directory keeps the catalog defaults when served by path.

Measured on a quiet RTX 3090 with `Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw` (48 physical non-looped layers, `D=4608`, `nh_q=48`, `nh_kv=8`, 384 routed experts per layer, `top_k=8`, `I=2304`, `160.42 GiB` `M3TISPK2` `experts.m3tis` with `3/3/3` on layer 0 and `2/2/3` on layers 1 to 47, zero-padding 2-slab `open_bounded(64)` cache giving `1,778` VRAM slots `[64 hot + 1,714 cold]` and `2,810 to 3,225` pinned RAM slots `[384 hot + 2,426 to 2,841 cold]` at `16.17 GiB` expert VRAM / `1.14 GiB` spare, `3,211.7 MiB` Q4 dense, built-in 5-layer Q4 DSpark `mtp.safetensors` at `997.8 MiB` VRAM with 8 taps `[5, 11, 17, 23, 29, 35, 41, 48]`, `398.4 MiB` `state+kv`, native `Inkling2VisionModel`, and WHT-Q4 tiered KV).

| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| Rust code edit (255 tok, 5 runs) | `--preset warp`, 5L DSpark Q4 (`block=8`), bounded 2-slab EXL3 | **69.56 tok/s** warm median (**75.97 tok/s** peak, **30.71 tok/s** cold; `7.73 tok/rd`, `97.4%` accept, `dr=0.11 s`, `92.3%` VRAM hit, `2.0%` NVMe) | Full 992-token `RingBuf<T>` edit (`42.99 tok/s` cold, `7.40 tok/rd`, `91.5%` acc, natural stop) compiles and passes 3/3 `rustc --test` cases |
| Novel Rust codegen (255 tok, 5 runs) | `--preset warp`, 5L DSpark Q4 (`block=8`) | **48.84 tok/s** warm median (**58.99 tok/s** peak, **25.12 tok/s** cold; `5.43 to 5.93 tok/rd`, `64% to 73%` accept) | Clean manual `binary_search` + doc comments + unit tests |
| Prose decode (159 tok, 5 runs) | `--preset warp`, 5L DSpark Q4 (`block=8`) | **26.54 tok/s** warm median (**29.53 tok/s** peak, **12.91 tok/s** cold; `2.18 to 2.79 tok/rd`) | Coherent multi-paragraph technical prose |
| Serial baseline (`--no-drafter`, 127 tok, 3 runs) | `--preset warp --no-drafter`, `1,897` VRAM slots (`17.23 GiB`) | **40.27 tok/s** warm (**30.84** run #1, **23.34** cold; `97.5%` VRAM hit, `0.7%` NVMe) | Zero-drafter baseline |
| Lossless exact codegen (127 tok, 3 runs) | `--preset exact`, 5L DSpark Q4 (`block=8`) | **8.14 tok/s** warm (**7.14** run #1, **4.42** cold; `6.68 tok/rd`, `83.7%` accept) | 64/64 bit-exact greedy parity vs `--no-drafter` serial; 128/128 deterministic across runs |
| Shared-prefix batched decode (`B=4`, 64 tok, 3 runs) | `--preset warp --no-drafter --batch 4 --temp 0.7` | **60.79 agg tok/s** warm (**15.20 tok/s/seq**, **39.34 agg tok/s** cold, `94.6%` VRAM hit) | Native lockstep batching (`waves=1`), `+0.0 MiB` idle VRAM, 8/8 greedy parity vs `B=1` |
| 6.6K cold-archive needle + `M3TISPFX` v2 NVMe reload (`6,664` tok) | `--max-ctx 8192 --kv-tier q4`, cross-restart `495.1 MiB` `.m3tispfx` | **18.53 tok/s** cold prefill; **0.239 s TTFT** NVMe reload (**27,867 tok/s**, **1,504x** speedup); **17.70 tok/s** decode | Exact verbatim needle recall (`FALCON-8412-RIDGE`) from WHT-Q4 cold archive; 32/32 bit-exact exact-mode reload parity (`4.3 ms` on 30 tok) |
| Native streaming vision (`Inkling2VisionModel`) | `--preset warp --image docs/assets/benchmarks.png` (`920` vis tok) | **1.86 s** ViT encode, **30.63 tok/s** cold 950-tok prefill, **19.29 tok/s** warm (**9.15** cold) decode | Accurate benchmark chart OCR, `+0.0 MiB` idle VRAM delta |
| Warm startup (`M3TISWGT` v1 weight cache) | Default `--weight-cache-dir`, `3,940.8 MiB` (48L dense Q4 + LM head + `18,432` expert scales) | **1.57 s** `M3TISWGT` v1 hit; **12.04 s** warm (`exact`) / **18.95 s** warm (`warp` incl. `6.95 s` prewarm of `4,588` experts) vs **29.13 s** cold | Single-byte host-scale corruption triggers rebuild; shared `M3TISPFX` v2 compatibility |

### Qwen3.8-Flash-Next (`qwen4_exp`)

Measured with `CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2` (turboderp EXL3 2.68 bpw: 36.3 GiB `experts.m3tis` pack, 48.3 GiB n-gram table) and default companion drafter `CanadaApollo6/Qwen3.8-Flash-Next-DFlash2` (`incoai/Qwen3.8-Flash-Next-DFlash2`, `306.8 MiB` Q4 VRAM, `block=8`, `GQA=4`, completed-layer 4-stream HC mean taps `[5, 15, 25, 35, 45]`) on a quiet RTX 3090 under the catalog defaults (32K context, 10,187 expert slots in VRAM with DFlash2 or 10,671 serial and 24,064 in pinned RAM, short-context hit/miss split, and adaptive pre-gating on; 4K context rows note `--max-ctx 4096`).

| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| DFlash2 Rust codegen and edits (default 32K ctx, 5 warm runs) | Default Q4 DFlash2 (`k=7`, `conf=0.70`), split hit/miss verify graph, GDN/PLE replay commit | **230.18 tok/s** warm (**141.16** cold, `5.08 tok/rd`, `80.3%` acc) on 128-tok Rust; **189.87 tok/s** warm median (`189.64 to 190.33`, **176.61** cold, `5.69 tok/rd`, `97.7%` acc) on 255-tok edits; **175.81 tok/s** warm median (**150.61** cold, `4.27 tok/rd`) on 255-tok Rust | Bit-exact greedy parity vs serial across 21 `(k, conf)` points, `-530.8 MiB` drafter VRAM (`+319` VRAM experts) vs MTP, 0 NVMe misses |
| DFlash2 prose, stochastic, vision, and 8K sparse NVMe reload (32K ctx) | Default Q4 DFlash2 (`k=7`, `conf=0.70`), cross-restart `--prefix-cache-dir` (`7,970` tok sparse QSA) | **136.15 tok/s** warm median (`135.99 to 136.39`, **117.57** cold, `2.08 tok/rd`) on 255-tok prose; **95.03 tok/s** cold (`temp=0.7`); **99.99 tok/s** cold vision (`4.40 tok/rd`); **54,822 tok/s** (**27.8x**) 8K NVMe reload | Exact 8K needle recall (`FALCON-8412-RIDGE`), bit-exact `cold == reload == serial` (`disk=true`), 0 NVMe misses |
| Opt-in MTP Rust codegen (128 tok, default 32K ctx) | `M3TIS_QWEN4_MTP=1`, split hit/miss verify graph, GDN/PLE replay commit, GPU argmax | **181.92 tok/s** warm (**132.06 tok/s** cold; `2.82 tok/rd`, `91.1%` acc, `com=0.00 s`; **179.09 tok/s** warm / **143.56** cold at 4K) | 128/128 bit-exact greedy parity vs serial baseline, 0 NVMe misses |
| Short chat serial decode (128 tok) | `m3tis serve qwen3.8-flash-next`, adaptive pre-gating (`--no-drafter`) | **94.4 tok/s** new prompts, **105.20 tok/s** warm repeat (**96.44 tok/s** cold) | Six-case KL gate unchanged from exact build (mean KL 0.176167, top-1 0.8699, NLL 3.43713) |
| 6K `agent/p0` prefill and decode (`6,144` tok) | `--max-ctx 8192`, serial and adaptive `M3TIS_QWEN4_MTP=1` | **2,419 to 2,465 tok/s** cold prefill, **90.11 tok/s** serial decode, **88.21 tok/s** adaptive MTP (`com=0.00 s`) | 128/128 bit-exact greedy parity vs serial; agent p0 to p4 logits bit-identical to reference |
| `M3TISPFX` v2 NVMe reload (`6,144` tok `agent/p0`) | Cross-restart `--prefix-cache-dir`, scalar and MTP snapshots | **0.14 s TTFT** (**43,340 tok/s**, **19.0x** vs cold; **0.15 s** / **18.8x** with MTP; **5.8x** on `6,144+8` partial suffix) | 32/32 scalar, 64/64 MTP, and 6/6 partial-suffix bit-exact tokens across process restarts |
| Shared-prefix batched decode (`B=8` and 6K sparse `B=4`) | `--batch 8 --temp 0.7 --no-drafter` (128 tok); `--batch 4 --temp 0` at 6K sparse QSA (64 tok) | **248.76 agg tok/s** warm at 32K (**270.27 agg tok/s** warm at 4K, **2.57x** serial); **204.44 agg tok/s** cold 6K sparse `B=4` | 64/64 bit-exact greedy parity vs `B=1` in both dense and sparse QSA (`> 2051`), `+0.0 MiB` idle VRAM |
| Native streaming vision (`Qwen3_5VisionModel`) | OpenAI `image_url` and `--image`, FP16 3D M-RoPE, 0 MiB idle VRAM | Streams 1 ViT block at a time (`1,500` vis tok on `benchmarks.png` + stochastic MTP at **98.26 tok/s**, `100%` acc) | Exact chart title OCR, `+0.0 MiB` VRAM delta, SHA-256 multimodal prefix isolation across identical dimensions |
| Warm startup (`M3TISWGT` v1 weight cache) | Default `--weight-cache-dir`, 3,843.4 MiB dense weights plus 6 host scale slabs | **15.73 s** warm load (**1.38 s** `O_DIRECT` cache hit at `2.78 GB/s`, plus 7.08 s expert prewarm) | Bit-exact tokens and pregate stats across cold and warm loads, `M3TISPFX` v2 cross-load hit |
| 40K cold-archive needle and 64K WHT-Q4 KV (`39,578` tok) | `--max-ctx 65536 --kv-tier q4 --ram-gib 38`, FP16 tiered QSA | **1,319.43 tok/s** cold prefill, **895.8 MiB** `state+kv` (vs `1,892.3 MiB` `bf16`, **+628** VRAM experts: `9,827` vs `9,199`; **+283** at 32K) | Exact verbatim recall (`KESTREL-4918-NORTH`) from deep in WHT-Q4 cold archive, 0 NVMe misses |

### Qwen4-35B-A3B (`qwen4_moe`)

`metis pull qwen4-35b-a3b` installs `CanadaApollo6/Qwen4-35B-A3B-Abliterated-M3TiS-v2` (built from `orcarouter/Qwen4-35B-A3B-abliterated` with the same EXL3 3.65 bpw recipe, `13.13 GiB` `M3TISPK3` `experts.m3tis`, and bit-identical `19.37 GiB` `ng8` `ngram_embedding.safetensors`; verified 128/128 bit-exact with `CanadaApollo6/Qwen4-35B-A3B-Dflash2`, MFlashKV reload, and native vision). Existing local `Qwen4-35B-A3B-M3TiS-v2` and `Qwen4-35B-A3B-exl3-3.65bpw` directories keep the catalog defaults when served by path.

Measured on a quiet RTX 3090 with `CanadaApollo6/Qwen4-35B-A3B-M3TiS-v2` (`turboderp/Qwen4-35B-A3B-exl3@3.65bpw_h5_ng8`, `13.13 GiB` `M3TISPK3` `experts.m3tis`, all 10,240 experts resident in VRAM at `13,461.0 MiB`, `1,920.8 MiB` dense, `163.5 MiB` Q4 DFlash2, `159.0 MiB` state+kv at 4K ctx, `6.22 GiB` VRAM spare, `0.0 GiB` default RAM expert cache, and the 20.8 GB PLE n-gram table read from NVMe via `O_DIRECT` and `io_uring`) paired with `CanadaApollo6/Qwen4-35B-A3B-Dflash2` (`RadixArk/Qwen4-35B-A3B-Dflash2`, `block=8`, `GQA=8`). All decode runs have zero RAM and zero NVMe expert misses.

| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| Rust code edit (383 tok, 5 warm runs) | Resident CUDA Graphs, Q4 DFlash2 (`block=8`), `--no-thinking` | **523.30 tok/s** warm median (**522.28 to 525.37 tok/s**; **509.49 tok/s** cold; `7.11 tok/rd`, `88.2%` accept, `com=0.00 s`) | 100% VRAM expert hits, bit-exact greedy parity (`GPU argmax`) |
| Full `RingBuf<T>` Rust codegen (516 tok) | Resident CUDA Graphs, Q4 DFlash2 (`block=8`), `--no-thinking` | **507.25 tok/s** warm (**489.68 tok/s** cold; `6.73 tok/rd`, `81.8%` accept, `dr=0.10 s`, `ver=0.92 s`, `com=0.00 s`) | Generated Rust file compiles cleanly and passes 3/3 `rustc --test` cases |
| Novel Rust codegen (255 tok, 5 warm runs) | Resident CUDA Graphs, Q4 DFlash2 (`block=8`) | **342.95 tok/s** warm median (`--no-thinking`, **342.14 to 343.87**; `4.49 tok/rd`); **219.78 tok/s** median (`--thinking`, `2.91 tok/rd`) | 128/128 bit-exact greedy parity across DFlash2, serial graph, and eager |
| Prose decode (255 tok, 5 warm runs) | Resident CUDA Graphs, Q4 DFlash2 (`block=8`), `--no-thinking` | **173.35 tok/s** warm median (**173.19 to 173.49 tok/s**; **164.28 tok/s** cold; `2.31 tok/rd`) | Clean technical prose, exact 53-bit f64 stochastic rejection sampling verified |
| Serial resident graph (255 tok, 5 warm runs) | `--no-drafter`, zero-sync 100% VRAM resident CUDA Graph | **187.60 tok/s** warm median (**187.26 to 187.70 tok/s**; **177.65 tok/s** cold) | Zero-drafter baseline, 100% VRAM expert hits |
| Shared-prefix batched decode (`B=8` dense and 6.8K sparse `B=4`) | `--batch 8 --temp 0.7 --no-drafter` (128 tok, 3 warm runs); `--batch 4 --temp 0.7` at 6.8K sparse QSA | **470.86 agg tok/s** warm (**58.86 tok/s/seq**, **2.51x** serial, `470.45 to 471.10`); **334.94 agg tok/s** warm (**295.10** cold) on 6.8K sparse `B=4` | Bit-exact greedy parity vs `B=1` in dense and sparse QSA, `+0.0 MiB` idle VRAM |
| 6.8K cold prefill and `M3TISPFX` v2 NVMe reload (`6,835` tok) | `--max-ctx 8192`, cross-restart `--prefix-cache-dir` (`224.9 MiB` `.m3tispfx` with DFlash2 snapshot) | **3,578.7 tok/s** serial / **3,344.6 tok/s** DFlash2 cold prefill; **0.125 s TTFT** (**54,791 tok/s**, **16.4x** reload speedup) | Bit-exact tokens and identical `2.40 tok/rd` across process restarts |
| Native streaming vision (`qwen4_moe_vision`) | OpenAI `image_url` and `--image` (`docs/assets/benchmarks.png`, `1,500` vis tok), FP16 3D M-RoPE | **3,542.9 tok/s** multimodal prefill (`1,541` tok), **254.9 tok/s** DFlash2 decode (`4.71 s` ViT encode) | Accurate chart OCR, `+0.0 MiB` VRAM delta, SHA-256 multimodal prefix isolation |
| Warm startup (`M3TISWGT` v1 weight cache) | Default `--weight-cache-dir` (`2,070.8 MiB` dense + `144.7 MiB` DFlash2) | **4.48 s** warm with DFlash2 (**0.71 s** dense hit + **0.07 s** DFlash2 hit + **2.95 s** VRAM prewarm; **1.95x** vs `8.75 s` cold); **4.15 s** serial | Bit-exact tokens across cold and warm loads, `6.22 GiB` VRAM left |
| 115K cold-archive needle and NVMe reload at 128K ctx (`114,589` tok) | `--max-ctx 131072 --kv-tier q4` (default), DFlash2 Q4, `1,156.6 MiB` `.m3tispfx` | **1,973.00 tok/s** cold prefill, **121.36 tok/s** DFlash2 decode (`4.00 tok/rd`), **0.59 s TTFT** NVMe reload (**192,991 tok/s**, **97.8x** speedup) | Exact verbatim recall (`KESTREL-4918-NORTH`), 10/10 bit-exact reload tokens, `1,316.2 MiB` `state+kv`, `4.84 GiB` VRAM spare, 0 RAM/NVMe misses |
| 42.6K needle at 64K default and 256K headroom (`--kv-tier q4`, `int8`, `bf16`) | `--max-ctx 65536` (`q4` / `int8` / `bf16`) and `--max-ctx 262144 --kv-tier q4`, plus `2240->2241` eviction reload | **2,478.8 tok/s** prefill / **132.97 tok/s** decode at 64K `q4` (`716.2 MiB` vs `1,546.5 MiB` `bf16`, `5.64 GiB` spare); 256K `q4` uses `2,516.2 MiB` (`3.93 GiB` spare) | Exact needle recall across `q4`, `int8`, and `bf16`; 16/16 bit-exact `2240->2241` cross-restart reload parity |
| Lossless FP16 NVMe sparse KV offload (`--kv-offload-mib 32..256`, MFlashKV) | `--max-ctx 65536 --kv-offload-mib 256` + DFlash2 (`32.5K` needle), `--max-ctx 262144 --kv-offload-mib 256` headroom, and `8K` `--kv-offload-mib 32` parity (Btrfs `O_DIRECT` + `FS_NOCOW_FL`) | **578.9 MiB** `state+kv` at 64K (`2.67x` smaller than uniform FP16, `2.52 GiB` spare), **33,260 tok/s** cross-restart `M3TISPFX` v2 reload (`warmup=5120`, `78.7%` hit rate); **1,184.6 MiB** `state+kv` at 256K (`1.91 GiB` spare) | Verbatim needle recall (`MFLASHKV-7391-ORION`), bit-exact `cold == reload`, 16/16 bit-exact parity at `8K` across `621,252` NVMe misses (`5.09 GB` read) vs 0-miss pool, 0 leaked backing files |

## Architecture

M3TiS uses zero third-party Rust crates. The workspace contains six crates and twenty-one kernel files.

| Path | Responsibility |
| --- | --- |
| `crates/m3tis-format` | 4K-aligned `.m3tis` container reader (`M3TISPK1`, `M3TISPK2`, and `M3TISPK3`), `O_DIRECT`-capable safetensors indexer with streaming whole-tensor and replayable read digests, PEFT LoRA adapter loader, CPU FP64 EXL3 reference (MCG and `mul1`), zero-dependency image and base64 codec (PNG, baseline and progressive JPEG, 24/32-bit BMP, PPM/PGM, PIL-exact RGB8 bicubic resizer, Qwen3 `smart_resize`, SHA-256 content keys), BPE tokenizer (including `o200k_base` and Unicode `[\p{L}\p{M}]+` combining-mark pre-tokenization plus anti-injection plain encoding), depth-bounded order-preserving JSON DOM (`max_depth=128`), and GLM-5.3, Qwen3.5, Qwen3.8 (`reasoning_effort`), Qwen4 (token-ID-driven control parsing), and Inkling-2 chat and streaming tool parsers. |
| `crates/m3tis-io` | Linux `io_uring` wrapper with `O_DIRECT`, `FS_NOCOW_FL` (clearing inherited Btrfs compression flags), anonymous `O_TMPFILE` backing files, registered pinned buffers, opt-in `IoPriority` (`CriticalRead`, `PrefetchRead`, `BackgroundWrite`), `BoundedWriteRing` (`max_inflight <= 4` with per-ID RAW barriers), bounded-deadline reads/drains (`IORING_FEAT_EXT_ARG`), transferable off-thread ring retirement (with Linux 5.10 per-ID cancel fallback), short-read rejection, poisoned-ring isolation, and `F_DUPFD_CLOEXEC` descriptor sharing. |
| `crates/m3tis-cuda` | CUDA driver FFI (`libcuda.so`), stream, event, executable CUDA Graphs (`CudaGraphExec`), 4K-aligned zero-copy mapped pinned host memory management, shared `tiered_kv` cache owner, `sparse_kv_pool` two-stage doorbell/scatter/patch/tail-union launchers, direct `cp.async` EXL3 dense linear launcher (`exl3_dense.rs`), batched suffix attention and recurrent launchers, vision kernel launchers, and `sm_86` cubins. |
| `crates/m3tis-cache` | Exclusive 3-tier `VRAM <- Pinned Host RAM <- NVMe` expert pool, split hot/cold slabs (including partial-width splits like `3/3/3` + `2/2/3` and `open_bounded` strict VRAM/RAM budgets), frequency-dominant sampled-LFU and 2Q/LFU eviction, zero-eviction RAM stage-streaming, resident `suh` and `svh` scale bank, layer-ahead NVMe streamer, AVX2 CPU EXL3 engine, and `GlobalSparseKvPool` (global O(1) exact-LRU sparse KV tier with anonymous `O_DIRECT` NVMe backing, refcounted `fork_session`, and graph-resident doorbell service). |
| `crates/m3tis-models` | Model-agnostic `InferenceEngine` boundary and `config.json` architecture detector, GLM-5.3-Flash engine (KDA, MLA, sparse DSA, INT8 KV, Split-Wave MoE, CUDA Graphs), Qwen3.5-MoE and dense Qwen3.8-27B engine (GatedDeltaNet, partial-RoPE gated GQA, 3D interleaved M-RoPE, EXL3 `mul1`, direct `cp.async` EXL3 dense linear or Q4/Q3 + Pi LoRA fusion, exclusive VRAM and RAM swap, lockstep `B=2..8` batching, CUDA Graphs), Qwen4 engine covering `Qwen3.8-Flash-Next` (`qwen4_exp`) and `Qwen4-35B-A3B` (`qwen4_moe`, parameterized `D=2048`/`2560`, EXL3 `embed_tokens.trellis`, 4-stream hyper-connections, NVMe PLE n-gram table, QSA sparse attention with FP16 WHT-Q4/INT8 tiered KV and opt-in NVMe sparse KV offload up to 256K, FP16 3D M-RoPE vision, lockstep `B=2..8` dense and sparse batching, zero-sync resident and split hit/miss verify and replay-commit CUDA Graphs, external DFlash2 (`GQA=4`/`GQA=8`, per-architecture `CompletedHcMean` and `NextAttnMix` tap capture) and built-in MTP drafters, `M3TISPFX` v2 and `M3TISWGT` v1 caches), unified Inkling-2 engine covering `Inkling-2-Mini` (`inkling2_loop`, looped 24->48 NVFP4/MXFP8 + 48-visit CUDA Graphs + DFlash2/DSpark) and `Inkling-2-Small` (`inkling2`, 594B 48-layer 3-tier EXL3 MCG + SiTU softcapped SwiGLU + bounded 64-key pool + 5-layer Q4 DSpark + `M3TISWGT` v1 host scale caching, AttnRes, SConv, RelSink GQA, lockstep `B=2..8` batching), on-demand `Qwen3_5VisionModel` and `Inkling2VisionModel`, DFlash v1 and DFlash2 drafters, shared `fs_private.rs` POSIX cache hardening, unified `M3TISPFX` v2 NVMe disk prefix cache (`prefix_disk.rs`), and unified `M3TISWGT` v1 NVMe pre-packed dense weight cache (`weight_cache.rs`). |
| `crates/m3tis-cli` | CLI binary (`m3tis`), decoupled 12-worker OpenAI-compatible HTTP/1.1 and SSE server (pre-body admission, deadlines, OpenAI `image_url`, OpenAI `n=1..=8`, concurrent shared-prefix request coalescing, streaming tool calling, UTF-8-safe stop matching), model catalog with vision metadata and revision-pinned `pull` helper (`owner/repo@rev`, `--revision`), `pi` integration, benchmarks, and `pack-v2` Zipf mixed-bitwidth packer. |
| `kernels/` | Sixteen CUDA `.cu` files (`exl3_moe.cu`, `exl3_dense.cu`, `linear_q4.cu`, `glm_ops.cu`, `qwen35_ops.cu`, `qwen4_exp_ops.cu`, `sparse_kv_pool.cu`, `dflash2.cu`, `dflash_gen.cu`, `exl3_requant.cu`, `router_remap.cu`, `inkling2_ops.cu`, `nvfp4_moe.cu`, `inkling2_dspark.cu`, `tiered_kv.cu`, `vision_ops.cu`), four CUDA headers (`qwen4_rotary.cuh`, `qwen4_routes.cuh`, `qwen4_sparse_decode.cuh`, `tiered_kv_common.cuh`), and one AVX2 C++ file (`exl3_cpu.cpp`). |
| `tools/` | `m3tis_pack.py` (universal EXL3 MCG and `mul1` safetensors packer emitting `M3TISPK1`, `M3TISPK2` or `M3TISPK3`; `m3tis pack` writes the same bytes) and `m3tis_bundle.py` (build a self-contained checkpoint bundle). |

### Key mechanisms

- **Direct `cp.async` EXL3 dense kernel (`exl3_dense.cu`) and `M3TISWGT` v1 pre-packed NVMe weight cache (`weight_cache.rs`).** Native EXL3 dense projections (`1b..8b`, `MCG` and `mul1`, `K % 128 == 0`, `N % 128 == 0`) run directly on `sm_86` via double-buffered `cp.async` loads and a fused `FWHT128 + svh` epilogue (`0 ULP` `m=1` vs `m=2..=8` parity, CUDA Graph safe), skipping EXL3 dequantization and Q4 repacking (`--dense-exl3` forces direct EXL3 on all eligible bitwidths; `--no-dense-exl3` disables it; auto mode activates on `<= 4b` unmodified tensors). All other packed dense projections and LoRA-fused weights persist across restarts in `~/.cache/m3tis/packed-weights` (`--weight-cache-dir`, `--weight-cache-max-gib` default `32.0`, `--no-weight-cache`), streaming from NVMe into VRAM over double-buffered `2 x 32 MiB` `O_DIRECT` pinned DMA rings while preserving bit-exact `M3TISPFX` v2 prefix cache fingerprints. The weight store shares `fs_private.rs` (`dir_fd`-pinned `0700`/`0600` files, `O_PATH` no-follow quota accounting, shared `flock`, whole-file streaming integrity verification).

- **Unified NVMe disk prefix cache (`M3TISPFX` v2).** Enabled by default in `m3tis serve` (stored under `~/.cache/m3tis/prefix-cache`, or override via `--prefix-cache-dir`, `--prefix-cache-max-gib`, or `--no-prefix-cache-dir`) and available in `forward-check`. All five engines persist WHT-Q4/INT8 cold archives, BF16 attention sinks, live circular hot KV slices, QSA FP16 KV and index planes, recurrent states (GDN, PLE conv and n-gram history, conv1d, SConv, KDA, MLA, DSA), DFlash/DFlash2/DSpark/MTP drafter state, and SHA-256 multimodal vision spans across restarts. The store uses header-only startup scans, whole-record integrity digests, per-fingerprint disk quotas coordinated with shared `flock`, and `dir_fd`-pinned `openat`/`unlinkat`/`renameat` operations (`O_NOFOLLOW`, `O_NONBLOCK`, `O_PATH`, owner-only `0700`/`0600` permissions). Prefill chunks and speculative verify windows clamp to tiered-KV eviction boundaries so cold and resumed runs match bit-for-bit (`0.000000` full-vocab logit diff on `Inkling-2-Mini` and `Qwen3.8-27B`).
- **On-demand native streaming vision encoders (`Qwen3_5VisionModel` and `Inkling2VisionModel`).** Multimodal requests stream ViT blocks onto the GPU one layer at a time (supporting BF16, F16, and EXL3 6-bit `mul1` vision towers, 3D interleaved M-RoPE with `rope_delta`, and Perception-Encoder CLS plus LayerScale) and free all vision device buffers before returning, keeping idle vision VRAM overhead at 0 MiB. A zero-dependency codec decodes PNG, baseline and progressive JPEG, 24/32-bit BMP, and PPM/PGM images from OpenAI `image_url` data URIs (256 MiB cumulative request cap) or `--image` paths, binding SHA-256 content keys into both RAM and NVMe prefix caches.
- **Shared-prefix lockstep batched decode (`B=2..8`).** `Qwen35MoeEngine` (covering `Ornith-1.5` and `Qwen3.8-27B`), `Qwen4ExpEngine` (covering `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` across both dense and sparse QSA regimes), and `Inkling2LoopEngine` (covering `Inkling-2-Mini` and `Inkling-2-Small`) prefill shared prefixes once into read-only KV and decode up to 8 branches in lockstep using ephemeral per-branch suffix KV and recurrent state (`0 MiB` retained idle VRAM, zero `B=1` drafter or graph regression). `Glm53Engine` shares the prefix cache sequentially across branches. `m3tis serve` exposes OpenAI `n=1..=8` across JSON and SSE responses and coalesces concurrent HTTP requests that share a prefix (including divergent suffixes).
- **Shared tiered KV cache (`--kv-tier q4|int8|bf16`, default `q4`).** Global-attention layers (`Qwen3.5-MoE`, `Qwen3.8-27B`, `Inkling-2-Mini`, and `Inkling-2-Small` in BF16, and `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` QSA sparse layers in FP16 up to 256K) pin the first 64 attention-sink tokens (`--kv-sink`), keep the active 2,048-token sliding tail in a circular ring buffer (`--kv-window`), and flush older blocks in 128-token chunks into a compressed cold archive. The default `q4` tier applies an orthogonal Randomized Walsh-Hadamard Transform (`H_D * S`) with per-group-32 affine Q4 quantization (`5.0` bits per element, `3.20x` compression vs 16-bit); `int8` stores symmetric per-head-token INT8 with FP32 scales (`1.94x` compression). Dense BF16 prefill runs Ampere `sm_86` Tensor Core (`mma.sync.m16n8k16`) dequant-to-SMEM attention with sequence splitting (`0.9999` cosine similarity vs FP64 across `D=64, 128, 256`); Qwen4 QSA sparse decode, shared-prefix batching, and TC prefill share warp-uniform FP16 tier loaders (`tiered_kv_common.cuh`) driven by the existing 6-word CUDA Graph control block (`cold_end`, `n_sink`) with zero graph recapture and bit-for-bit FP16 parity pre-eviction.
- **NVMe-backed global sparse KV offload (MFlashKV, `--kv-offload-mib` and `--kv-offload-dir`).** Opt-in lossless FP16 cold KV tier for Qwen4 sparse attention layers (including built-in MTP when `M3TIS_QWEN4_MTP=1`, active at context `> 2051` when `--kv-offload-mib >= 32`; zero behavior change at default `0`). A single `GlobalSparseKvPool` manages one shared VRAM slab across all sparse layers and sessions with exact last-use-row LRU, active-step pinning, O(1) generation-counter session invalidation, per-session NVMe indexing, refcounted copy-on-write `fork_session`, and anonymous `O_TMPFILE` + `FS_NOCOW_FL` + `O_DIRECT` backing storage. Inside captured `CacheGraph` and `VerifyGraph` replays, two-stage `m3tis_kv_issue_misses` / `m3tis_kv_finish_wait` kernels communicate over mapped-pinned host doorbells (`st.release.sys` / `ld.acquire.sys`), overlapping NVMe reads and H2D scatter ahead of Q/K/V projections and RoPE with zero graph recapture, zero host grant on all-hit, bounded deadlines, and non-blocking off-thread ring retirement on fault. Prefill Top-K tail unions persist in `M3TISPFX` v2 and preload warm cold blocks on resume/reload. Dedicated `io_uring` priority isolation (`CriticalRead` `RT`->`BE(0)`, `PrefetchRead` `BE(4)`, `BackgroundWrite` `IDLE`->`BE(7)`, `BoundedWriteRing` `max_inflight <= 4`, plus opt-in `O_DIRECT` + `FS_NOCOW_FL` prefix-cache writeback) bounds writeback contention; on Linux block schedulers that ignore `ioprio` (`kyber`/`none`), M3TiS logs a one-time notice while retaining `O_DIRECT` and depth-4 write isolation (use `mq-deadline` or `bfq` for kernel `ioprio` scheduling).
- **Exclusive 3-tier split-slab caching and zero-NVMe VRAM and RAM swap.** VRAM and pinned host RAM hold distinct sets of routed experts with zero cross-tier duplication, split into separate 3-bit hot slabs and 2-bit cold slabs. When a model fits across VRAM and pinned RAM (such as `Ornith-1.5-122B`), frequency-dominant sampled-LFU promotes repeated experts by swapping victims back to RAM over PCIe while cold one-hit experts stream through a double-buffered staging ring without evicting hot VRAM slots.
- **CUDA Driver Graphs, double-buffered `cp.async` swapped-operand MMA, and LUT-vectorized NVFP4/MXFP8 MoE.** M3TiS captures and replays `CudaGraphExec` graphs across `Ornith-1.5-35B-A3B`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next` (1-row decode, split hit/miss MTP verify, and GDN/PLE replay commit), `Inkling-2-Mini` (all 48 logical visits plus 192-kernel SConv history commit), and `GLM-5.3-Flash`. `m3tis_linear_q4_tc_m8` uses gap-free 128B-per-row double-buffered `cp.async` loads with a coalesced `K % 256` tail stage (`537 to 755 GB/s` on RTX 3090, unifying `m=1` serial and `m=2..=8` speculative verify bit-for-bit). All 8 Inkling-2 decode and batched NVFP4/MXFP8 MoE kernels use 8-lane sub-warps, 128-bit `uint4` loads, and 256-entry SMEM FP4/FP8 LUTs with slot-order BF16 reductions.
- **On-GPU dense EXL3 dequant, Pi LoRA fusion, and Q4 or Q3 packing.** Non-routed BF16 and EXL3 (`mul1` and MCG) weights dequantize in bounded chunks on GPU, fuse PEFT LoRA deltas (`A` and `B`) in place with zero runtime overhead, and pack into affine Q4 or Q3 (`gs=64`) through reusable staging buffers.
- **Generalized DFlash v1 and DFlash2 speculative decoding.** Shared-head parallel block-diffusion drafters support per-layer causal sliding windows and bidirectional full attention, DFlash2 dynamic 2-tap grouped convolutions, `embed_norm` and `selector_softcap_mode`, stacked `qkv_proj` with row-sliced KV ingest, CUDA Graph replay, bounded sliding-window prefix snapshots, stochastic rejection sampling (`temperature > 0`), and lossless greedy verification via two-stage GPU FP32 argmax.
- **Decoupled HTTP/1.1 and SSE server and hardened `io_uring`.** `m3tis serve` runs 12 bounded I/O worker threads with pre-body generation admission (cap 8) so `/health` and `/v1/models` stay responsive under load, 5 s header and 30 s body read deadlines, a 64 KiB header cap, bounded 2 s GPU token-send backpressure with SSE error signaling on slow-client timeout, exact consumed completion token counts, and an incremental UTF-8-safe stop matcher across SSE chat, non-streaming chat, and `/v1/completions`. All `io_uring` rings validate full read lengths, isolate poisoned rings, keep target tickets reserved until drained, and share the open pack descriptor with `F_DUPFD_CLOEXEC`.

## Requirements

- Linux x86_64 with `io_uring` `IORING_FEAT_EXT_ARG` support (kernel 5.11 or newer, or Linux 5.10 LTS with backport) and `liburing` headers (`liburing-dev` or `liburing`).
- NVIDIA GPU with Compute Capability 8.6 (RTX 3090 or Ampere workstation card) and NVIDIA CUDA Toolkit (`nvcc`) plus CUDA driver (`libcuda.so`).
- Rust toolchain (edition 2024, Rust 1.85 or newer) and a C++20 compiler (`g++` with AVX2, FMA, and F16C).
- 24 GiB GPU VRAM, 32 to 64 GiB system RAM, and an NVMe SSD for GLM-5.3-Flash and Inkling-2-Small.

## Build and test

Build the release binary and run the 318-test default workspace suite (79 GPU kernel tests in `m3tis-cuda`, 66 unit and 31 integration tests in `m3tis-cli`, 64 unit and 2 integration tests in `m3tis-models`, 33 in `m3tis-cache`, 28 in `m3tis-format`, and 15 in `m3tis-io`, plus 35 `#[ignore]` live-checkpoint and microbenchmark tests; verified with zero compiler warnings, zero `compute-sanitizer --tool memcheck` errors, and zero `compute-sanitizer --tool racecheck` hazards). Set `M3TIS_CUDA_ARCH` to target a different SM architecture than `sm_86`.

```bash
cargo build --release
cargo test --workspace -- --test-threads=1
```

To include the real GLM-5.3 BPE tokenizer parity test, pass `M3TIS_TEST_TOKENIZER`:

```bash
M3TIS_TEST_TOKENIZER=/path/to/tokenizer.json cargo test --workspace -- --test-threads=1
```

The build produces `./target/release/m3tis`.

## Quick start

List built-in catalog models (`glm-5.3-flash`, `qwen4-35b-a3b`, `qwen3.8-flash-next`, `ornith-1.5-35b`, `ornith-1.5-122b`, `ornith-1.5-397b`, `inkling-2-mini`, `inkling-2-small`, and `qwen3.8-27b`):

```bash
./target/release/m3tis models
```

1. Pull a model and its companion drafter or default Pi LoRA adapter (for example `qwen4-35b-a3b`, `qwen3.8-27b`, `inkling-2-mini`, `ornith-1.5-35b`, `ornith-1.5-122b`, `qwen3.8-flash-next`, `glm-5.3-flash`, or `inkling-2-small`):

```bash
./target/release/m3tis pull qwen4-35b-a3b
./target/release/m3tis pull qwen3.8-27b
./target/release/m3tis pull inkling-2-mini
./target/release/m3tis pull ornith-1.5-35b
./target/release/m3tis pull qwen3.8-flash-next
# Or pull Ornith-1.5-122B, GLM-5.3-Flash, or Inkling-2-Small (594B):
./target/release/m3tis pull ornith-1.5-122b
./target/release/m3tis pull glm-5.3-flash
./target/release/m3tis pull inkling-2-small
```

2. If you pulled an upstream EXL3 MoE safetensors checkpoint without a pre-packed `experts.m3tis`, pack its routed experts once (`qwen3.8-27b` and `inkling-2-mini` load safetensors directly without a `.m3tis` pack). `m3tis pull` and the first `serve` or `run` do this automatically, after a free-disk check, for Qwen4 (`qwen4_exp` and `qwen4_moe`), Qwen3.5-MoE (Ornith-1.5), Inkling-2-Small (`inkling2`), and GLM-5.3 EXL3 checkpoints that ship without one. In the catalog, `ornith-1.5-397b` (168 GB on top of its 179 GB download) builds a pack on first install; the `qwen3.8-flash-next`, `qwen4-35b-a3b`, and `inkling-2-small` (`CanadaApollo6/Inkling-2-Small-M3TiS-v2`) bundles ship their packs, and upstream Flash-Next, Qwen4-35B-A3B, or `Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw` shards get one built automatically. The download size check counts the pack and 1 GiB of build headroom too: `serve` and `run` refuse to start a download whose pack will not fit, while `m3tis pull` warns and downloads. `forward-check` and `bench-moe` never build a pack:

```bash
./target/release/m3tis pack /path/to/model-dir   # writes /path/to/model-dir/experts.m3tis
```

The build refuses a checkpoint with missing or short shards, fails if a shard changes while it runs, and records the shards it read in `experts.m3tis.src`. A pack is built automatically only when the directory has none; m3tis never deletes or replaces an existing `*.m3tis` on its own. If the shards of a pack that m3tis built there change (for example after `m3tis pull --force`), or a pack does not open, `serve` and `run` refuse to load it and print the command that rebuilds it, `m3tis pack <dir> --force`; you can also delete the pack. A broken leftover pack next to a good one only gets a warning. A pack built in another directory, or copied in, is used as it is, with a warning when shards are newer than it. A model folder moved or renamed with its pack keeps the pack checked: m3tis compares the shard names and sizes, and refuses the pack if they differ. A pack that was written to, or renamed without its `.src` file, loses its record: m3tis then uses it as it is, the same as a copied pack. `m3tis pack` and `m3tis pack-v2` replace an existing output file only with `--force`. A bundle that ships its pack, such as the slim Flash-Next bundle (its shards keep only the MTP head's experts), uses any pack that opens. If that pack is missing or broken, download it again with `m3tis pull --force <model>`.

3. Start the OpenAI-compatible HTTP and SSE server. Named catalog models configure their preset, context window, RAM pool, drafter, default Pi LoRA, and NVMe prefix cache automatically:

```bash
./target/release/m3tis serve qwen4-35b-a3b
./target/release/m3tis serve qwen3.8-27b
./target/release/m3tis serve inkling-2-mini
./target/release/m3tis serve ornith-1.5-35b
# Or serve 122B, GLM-5.3-Flash, or Inkling-2-Small (594B):
./target/release/m3tis serve ornith-1.5-122b
./target/release/m3tis serve glm-5.3-flash
./target/release/m3tis serve inkling-2-small
```

To pull and serve in one command, run `./target/release/m3tis run <model>`. You can also pass any local checkpoint directory (and optional `.m3tis` path) directly.

4. Query the server with any OpenAI-compatible client (supports `stream: true`, `n: 1..=8`, `image_url` data URIs on vision-capable models, and streaming `tool_calls`):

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
- `POST /v1/chat/completions` (supports `stream: true` SSE, OpenAI `tools` and streaming `tool_calls`, OpenAI `image_url` data URIs on Qwen3-VL and Inkling-2 models, OpenAI `n=1..=8` with concurrent shared-prefix request coalescing, `<think>` to `reasoning_content` splitting, and `prompt_tokens_details.cached_tokens`)
- `POST /v1/completions` (supports `stream: true` SSE; the final chunk carries `finish_reason` and `usage`)

## `metis`: pick a model and chat with live stats

Link the binary as `metis` once:

```bash
ln -sf "$PWD/target/release/m3tis" ~/.local/bin/metis
```

Run `metis` (or bare `m3tis`) in a terminal. The picker shows each catalog model’s size, download status, and available space. Select a row to see its checkpoint, drafter, and LoRA adapter. The checkpoint must fit. You can skip a missing drafter or LoRA and launch the checkpoint. After Ctrl-C, rerun the pull. Completed files are reused and interrupted files restart from the beginning. Status checks file sizes and timestamps. If a runtime file changes, `metis pull <repo> --force --no-drafter --no-lora` checks its Hub digest and downloads a replacement if needed. An unchanged file with new metadata gets fresh local stamps. When a new revision drops files, the pull removes the ones it downloaded before and that are unchanged since, printing one line per file. Files it did not download, such as your own files or a pack built locally, stay. Force applies only to the named repository.

Use `metis ls` to list models and total disk usage. Use `metis rm <model>` to see how much space you can free and confirm removal. Add `--companions` to include the drafter and LoRA adapter. Metis refuses to remove companions shared with another catalog entry. To remove legacy weights, pass the directory path printed by `metis ls`. Scripts must pass `--yes` to confirm removal. A download can follow a model symlink within its models root. Removal refuses model symlinks and prints their targets. Run `metis pull <model>` to download them again. Add `--plain` for line-by-line progress.

After the weights are ready, `metis` starts your session.

1. Starts `m3tis serve` in the background on port 8080, or on a free port if 8080 is taken. The engine log goes to `~/.cache/m3tis/logs/<model>.log`. If an engine already serves that model on the port, `metis` reuses it.
2. Updates the `m3tis` provider in `~/.pi/agent/models.json`.
3. Opens Pi with a stats bar under the editor. The bar polls the engine's `GET /stats` and shows live decode tok/s while a reply streams, a sparkline of recent replies, prefill speed and cached tokens, draft tokens per round and acceptance, VRAM expert hit rate and disk reads, and context use.

When you quit Pi, `metis` prints the session's reply count, tokens, and average decode speed, then stops the engine it started. Pass serve flags through `m3tis pick`, for example `m3tis pick --preset warp --port 8090`.

## Use with Pi

M3TiS writes a local `m3tis` custom provider entry directly into `~/.pi/agent/models.json` for [Pi](https://pi.dev) (tested with Pi 1.6.0) covering all catalog models, including `["text", "image"]` inputs on vision-capable checkpoints:

```bash
# 1. Configure ~/.pi/agent/models.json (idempotent, preserves existing providers)
./target/release/m3tis pi setup

# 2. Start the server in one terminal
./target/release/m3tis serve inkling-2-mini

# 3. Launch Pi against your local model with full tool calling and vision
pi --provider m3tis --model inkling-2-mini
# Or launch through M3TiS after checking /health:
./target/release/m3tis pi launch --model inkling-2-mini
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
m3tis pull <model|owner/repo[@rev]> [--revision <rev>] [--no-drafter] [--no-lora] [--force]
m3tis run <model|owner/repo[@rev]|dir> [--host 127.0.0.1] [--port 8080] [--lora <dir|repo[@rev]> | --no-lora] [--kv-tier q4|int8|bf16] [--kv-offload-mib <0 or >=32>] [--kv-offload-dir <dir>] [--dense-exl3 | --no-dense-exl3] [--weight-cache-dir <dir> | --no-weight-cache] [--weight-cache-max-gib 32.0] [options]
m3tis serve <model|owner/repo[@rev]|dir> [pack.m3tis] [--preset exact|balanced|turbo|ludicrous|warp] [--drafter <dir> | --no-drafter] [--lora <dir|repo[@rev]> | --no-lora] [--dense-q3] [--drafter-q3] [--dense-exl3 | --no-dense-exl3] [--kv-tier q4|int8|bf16] [--kv-sink 64] [--kv-window 2048] [--kv-offload-mib <0 or >=32>] [--kv-offload-dir <dir>] [--prefix-cache-slots 4] [--prefix-cache-dir <dir> | --no-prefix-cache-dir] [--prefix-cache-max-gib 8.0] [--weight-cache-dir <dir> | --no-weight-cache] [--weight-cache-max-gib 32.0] [options]
m3tis pi [setup|launch|status] [--url http://127.0.0.1:8080/v1] [--model glm-5.3-flash] [-- <pi args...>]
m3tis pack <checkpoint_dir> [out.m3tis | out_dir/] [--v2] [--force]
m3tis info <pack.m3tis>
m3tis bench-io <pack.m3tis> [--qd 24] [--gb 12] [--fixed] [--sqpoll]
m3tis bench-pool <pack.m3tis> [--ram-gib 20] [--vram-gib 4.5] [--rounds 25] [--spec 3] [--policy 2q|clock]
m3tis bench-moe <checkpoint_dir> [pack.m3tis] [--iters 50]
m3tis forward-check <model|checkpoint_dir> [pack.m3tis] (--tokens <csv> | --prompt <text> | --prompt-file <path>) [--image <path> ...] [--lora <dir|repo[@rev]> | --no-lora] [--dense-q3] [--drafter-q3] [--dense-exl3 | --no-dense-exl3] [--kv-tier q4|int8|bf16] [--kv-sink 64] [--kv-window 2048] [--kv-offload-mib <0 or >=32>] [--kv-offload-dir <dir>] [--prefix-cache-dir <dir>] [--prefix-cache-max-gib 8.0] [--weight-cache-dir <dir> | --no-weight-cache] [--weight-cache-max-gib 32.0] [--batch 1..=8] [--temp 0.0] [--suffixes "a|b"] [options]
m3tis pack-v2 <hot_3b.m3tis> <out_v2.m3tis> (--cold-pack <2b.m3tis> | --requant-cold-2b) [--codebook auto|mcg|mul1] [--zipf <hits.bin>] [--hot-frac 0.30] [--force]
```

Built-in presets for `forward-check` and `serve`:

- `exact`: Bit-exact routing without residency bias or NVMe pruning.
- `balanced`: Light residency bias (`strict_k=3`) and strict NVMe gating for top experts.
- `turbo`: Higher NVMe mass pruning with moderate draft depth.
- `ludicrous`: Aggressive NVMe mass pruning.
- `warp`: Exclusive VRAM and RAM prewarming, residency-biased tail routing (`strict_k=2`), confidence-gated NVMe pruning (`--nvme-prune-prob 0.65`), and 7-token speculative drafting (59 to 82.5 tok/s on GLM-5.3-Flash; 93 to 107 tok/s on `Ornith-1.5-122B`; 49 to 76 tok/s on `Inkling-2-Small`).

## Limitations

- **Supported model families.** M3TiS currently implements GLM-5.3-Flash (`glm5_moe_dsa`, EXL3 MCG plus DFlash2, text-only in the `M3TiS-v2` bundle), Qwen3.5-MoE (`qwen3_5_moe`, EXL3 `mul1` plus DFlash v1/DFlash2 and `Qwen3_5VisionModel`), Qwen3.8-27B dense hybrid (`qwen3_5`, EXL3 `mul1` plus Pi LoRA, DFlash2, and `Qwen3_5VisionModel`), Qwen3.8-Flash-Next (`qwen4_exp`, EXL3 `mul1` plus PLE NVMe n-gram table, QSA sparse attention, default DFlash2 or opt-in MTP drafter, and `Qwen3_5VisionModel`), Qwen4-35B-A3B (`qwen4_moe`, EXL3 `mul1` plus EXL3 `embed_tokens.trellis`, PLE NVMe n-gram table, QSA sparse attention, DFlash2 or built-in MTP drafter, and `Qwen3_5VisionModel`), Inkling-2-Mini (`inkling2_loop`, NVFP4 and MXFP8 plus Pi LoRA, DFlash2 or native DSpark fallback, and `Inkling2VisionModel`), and Inkling-2-Small (`inkling2`, 594B 3-tier EXL3 MCG with SiTU softcapped SwiGLU, built-in 5-layer Q4 DSpark `mtp.safetensors`, and `Inkling2VisionModel`).
- **Ampere-focused kernels.** Custom PTX and Tensor Core kernels target `sm_86`. Other CUDA architectures may compile with `M3TIS_CUDA_ARCH` but have not been tuned or verified.
- **Shared-prefix batching scope.** Native GPU lockstep batching (`B=2..8`) runs for OpenAI `n=1..=8` and coalesced concurrent requests that share a prefix on `Qwen3.5-MoE`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` (dense and sparse QSA), `Inkling-2-Mini`, and `Inkling-2-Small` (with sequential prefix-cached reuse on `GLM-5.3-Flash`). Unrelated multi-user requests with disjoint prefixes still serialize behind the pre-body admission queue (cap 8, HTTP 503 on overload).
- **First-run startup vs warm weight cache.** The first cold launch packs non-routed BF16, LoRA-fused, or quantized dense weights (plus Qwen4 and Inkling-2-Small host scale slabs) into `~/.cache/m3tis/packed-weights` (`M3TISWGT` v1) unless `--no-weight-cache` is set. Subsequent warm startups load `Qwen4-35B-A3B` in 4.48 s with DFlash2 (0.71 s dense hit plus 0.07 s DFlash2 hit plus 2.95 s VRAM prewarm, vs 8.75 s cold), `Ornith-1.5-35B-A3B` in 8.1 to 8.6 s (0.50 to 0.77 s dense hit plus expert prewarm), `Inkling-2-Mini` in 8.26 s (0.42 s dense+LoRA hit plus 0.13 s DFlash2 hit), `GLM-5.3-Flash` in 9.58 s (3.43 s dense hit plus 0.45 s DFlash2 hit), `Qwen3.8-27B` in 7.5 to 9.0 s cold with `--no-lora` direct EXL3 or 13.34 s warm with 256-module Pi LoRA fusion, `Qwen3.8-Flash-Next` in 15.73 s (1.38 s dense+scales hit plus 7.08 s expert prewarm), and `Inkling-2-Small` in 12.04 s `exact` / 18.95 s `warp` (1.57 s dense+scales hit plus 6.95 s expert prewarm, vs 29.13 s cold).

## License

M3TiS is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
