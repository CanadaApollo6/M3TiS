# M3TiS

**M3TiS** is a zero-dependency Rust, C++, and CUDA inference engine for large sparse Mixture-of-Experts and dense hybrid language models on single-GPU consumer workstations. It treats GPU VRAM, pinned host RAM, and NVMe storage (`O_DIRECT` via dual Linux `io_uring` rings) as one exclusive 3-tier memory hierarchy — running **27B to 594B** models on a single **NVIDIA RTX 3090 (24 GiB)** with 64 GiB DDR5 and one NVMe SSD.

- **Zero third-party Rust crates** · 7 workspace crates · 28 CUDA/C++ files (`sm_86` + AVX2/F16C) · 15 ZeroLang-verified x86-64 leaves (`3,849` B in read-only `.text`) · 642 default tests (`compute-sanitizer` memcheck & racecheck clean)
- **Full local stack** · OpenAI-compatible HTTP/SSE server (`m3tis serve`), interactive TUI + [Pi](https://pi.dev) launcher (`metis`), and an ACP v1 local coding agent (`m3tis acp` + `m3tis tool`)
- **Long-context & multimodal** · On-demand `0 MiB`-idle vision (`Qwen3-VL`, `Inkling-2`, `Pixtral`, `Muse-Glimmer ViT-G/14`) with bounded host-RAM LRU vision caching, `B=2..8` shared-prefix batching, Split GPU+CPU DDR5 Cold-KV (`--kv-tier ddr5`, `0 MiB` cold VRAM), Block-Exit [Ark-GDN](https://github.com/CanadaApollo6/ark-gdn) V3/V4 + Selective Readers up to 256K (`M3TISPFX` v2 reload + TC prefill), StrataFlux-KV (`kvarn2`), MFlashKV NVMe offload, AKV cache engineering, SoloSpec self-speculation, DICE `temp>0` speculation, and HybridSpec dynamic verification

![M3TiS Engine Architecture](docs/assets/architecture.png)

## Supported Models

Catalog models pull directly from [`CanadaApollo6`](https://huggingface.co/CanadaApollo6) pre-packed M3TiS bundles or native upstream INT4 checkpoints such as [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) (with upstream checkpoints and quantizers credited in [References](#references--credits)).

| Model | Params (Total / Active) | Quantization & Drafter | Edit / Rust Decode | Cold Prefill | Extras |
| --- | --- | --- | --- | --- | --- |
| [`Qwen4-35B-A3B`](https://huggingface.co/CanadaApollo6/Qwen4-35B-A3B-Abliterated-M3TiS-v2) | 35B / 3B | EXL3 3.65 bpw (VRAM) + DFlash2 Q4 | **523.3** / 343.0 tok/s | 3,579 tok/s (1,973 @ 115K) | Vision, Pi LoRA, **DDR5 Cold-KV (256K)**, **Ark-GDN V4+Readers**, MFlashKV, NVMe PLE |
| [`Ornith-1.5-35B-A3B`](https://huggingface.co/CanadaApollo6/Ornith-1.5-35B-A3B-M3TiS-v2) | 35B / 3B | EXL3 3.0 bpw (VRAM) + DFlash v1 | **426.4** / 365.6 tok/s | 4,678 tok/s (4,589 Q4) | Vision, **Ark-GDN V3** (256K), `B=8` 654 tok/s |
| [`Qwen3.8-Flash-Next`](https://huggingface.co/CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2) *(+ [Uncensored](https://huggingface.co/CanadaApollo6/Qwen3.8-Flash-Next-Uncensored-M3TiS-v2))* | 125B / 6B | EXL3 2.68 bpw (VRAM+RAM) + DFlash2 Q4 | **230.2** / 189.9 tok/s | 2,465 tok/s (1,319 @ 40K) | Vision, **Ark-GDN V3**, 48 GiB NVMe PLE |
| [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | 30B dense | Native QAD `fractional_q4` (W4A8, VRAM) + [DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | **213.6** / 288.3 tok/s | 1,150 tok/s (214 @ 122K) | 50L ViT-G/14 Vision + LRU cache, 39 SWA-2048 + 13 Global Q4 KV (714 MiB @ 128K), ATEM tools |
| [`Qwen3.8-27B`](https://huggingface.co/CanadaApollo6/Qwen3.8-27B-M3TiS-v2) | 27B dense | Direct `cp.async` EXL3 / Q4 + DFlash2 | **166.0** / 137.0 tok/s | 523 tok/s (459 @ 14K) | Vision, Pi LoRA, **Ark-GDN V3** (256K) |
| [`Inkling-2-Mini`](https://huggingface.co/CanadaApollo6/Inkling-2-Mini-M3TiS-v2) | 26B / 3B (looped 24→48) | NVFP4 + MXFP8 (VRAM) + DFlash2 / DSpark | **125.7** / 99.1 tok/s | 887 tok/s (TC NVFP4) | Vision, Pi LoRA, 128K VRAM-resident |
| [`Ornith-1.5-122B`](https://huggingface.co/CanadaApollo6/Ornith-1.5-122B-M3TiS-v2) | 122B / 10B | EXL3 3.0 bpw (VRAM+RAM) + DFlash2 | **106.7** warp / 58.5 exact | 1,158 tok/s (8K) | Vision, **Ark-GDN V3**, 0 NVMe misses |
| [`GLM-5.3-Flash`](https://huggingface.co/CanadaApollo6/GLM-5.3-Flash-Uncensored-M3TiS-v2) | 320B / 18B | EXL3 3b/2b 3-tier NVMe + DFlash2 | **82.5** / 73.8 tok/s | 680 tok/s (114K) | 128K INT8 KV (0.21 s NVMe reload) |
| [`Inkling-2-Small`](https://huggingface.co/CanadaApollo6/Inkling-2-Small-M3TiS-v2) | 594B / 15.4B | EXL3 2.35 bpw 3-tier NVMe + 5L DSpark | **76.0** / 59.0 tok/s | 30.6 tok/s (VLM) | Vision, SiTU SwiGLU, `M3TISPFX` 1,504× |
| [`ERNIE-5.5-Flash`](https://huggingface.co/CanadaApollo6/ERNIE-5.5-Flash-Preview-M3TiS-v2) | 280B / 14B | Native MXFP4 3-tier + FP8 TC + 3L DSpark | **29.7** / 21.6 tok/s | 180 tok/s (162 @ 60K) | C128 + MLA-DSA, 4-stream mHC, 851× reload |
| [`Mistral 5 Nano`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`mistral-5-nano`) | 95B / 7B | Native MXFP4 3-tier (`M3TISPK4`) + depth-3 MTP | **132.7** / 86.0 tok/s | 16.9 tok/s (cold NVMe) | 3-Householder GDP + FP8 DSA, 3-stream Wide Residual, 30L Pixtral vision, `--prune-dead` (`-0.80 GB`, `99.99%` VRAM+RAM) |
| [`Mistral 5 Flash`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (`mistral-5-flash`) | 422B / 24B | Pruned MXFP4 3-tier (`M3TISPK4`, `-31.39 GiB`) + depth-3 MTP | `2.38 tok/rd` MTP *(HDD bring-up)* | *(HDD bring-up verified)* | 3-Householder GDP + FP8 DSA, `--prune-dead` (`-31.39 GiB` / `-15.2%` routed, `-5.3%` dense/shared), `8.57 GiB` Q4 dense |

*(Also in catalog: `ornith-1.5-397b`, auto-packed from upstream EXL3 shards on first pull. Both `Mistral 5 Nano` and `Mistral 5 Flash` are live-verified on real weights with Q4 dense, `M3TISPK4` variable-width pruning, depth-3 MoE MTP, `M3TISPFX` v2, and `M3TISWGT` v1.)*

---

## Benchmarks (1× NVIDIA RTX 3090, 24 GiB)

All benchmarks were measured on one **NVIDIA RTX 3090 (24 GiB)**, **Intel i5-13600K**, **64 GiB DDR5**, and one **Samsung 990 PRO NVMe SSD**.

### Decode & Shared-Prefix Batching

![M3TiS Decode and Batched Throughput](docs/assets/benchmarks.png)

### Cold Prefill, NVMe Prefix Reloads & Warm Startup

![Cold Prefill, NVMe Prefix Reloads, and Warm Startup](docs/assets/prefill_and_caches.png)

### Long-Context Memory, Speculation & Storage Upgrades

![Long-Context Memory, Speculation, and Storage Upgrades](docs/assets/long_context_and_spec.png)

<details>
<summary><b>Full per-model benchmark & verification tables (all 12 measured models)</b></summary>

#### Qwen4-35B-A3B (`qwen4_moe`, 35B / 3B active, 100% VRAM EXL3 + NVMe PLE)
| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| Rust code edit (383 tok, 5 warm runs) | Resident CUDA Graphs, Q4 DFlash2 (`block=8`) | **523.30 tok/s** med (**525.37** peak, **509.49** cold; `7.11 tok/rd`, `88.2%` acc) | 100% VRAM hit, bit-exact greedy parity |
| Complete `RingBuf<T>` (516 tok) | Resident CUDA Graphs, Q4 DFlash2 | **507.25 tok/s** warm (**489.68** cold; `6.73 tok/rd`) | Compiles and passes 3/3 `rustc --test` |
| Novel Rust / Prose / Serial (255 tok) | Q4 DFlash2 / `--no-drafter` | **342.95** Rust · **173.35** prose · **187.60** serial tok/s | 128/128 bit-exact greedy parity |
| Shared-prefix batching (`B=8` / 6.8K `B=4`) | `--batch 8 --temp 0.7 --no-drafter` | **470.86 agg tok/s** (`2.51×` serial); **334.94** at 6.8K sparse `B=4` | Bit-exact greedy vs `B=1`, `0 MiB` idle VRAM |
| 115K needle & reload (`114,589` tok) | `--max-ctx 131072 --kv-tier q4`, DFlash2 | **1,973.0 tok/s** pf · **121.4 tok/s** dec · **0.59 s** reload (**97.8×**) | Verbatim `KESTREL-4918-NORTH`, `4.84 GiB` spare |
| 128K Ark-GDN V4 + 2 Readers (`127,974` tok) | `--ark-gdn ... --max-ctx 135168 --kv-tier q4`, DFlash2 (`min_evict=2048`) | **1,712 tok/s** cold TC pf (`1,749` serial) · **111.6 tok/s** dec (**1.94×** vs FP16 `57.5`) · **0.35 s** NVMe reload (**361.5K tok/s**) | **824.0 MiB** state+KV (**3.79×** < FP16, `0` spills), 3/3 needles, 256/256 fixed-K reload parity, 760/768 short-ctx BF16 parity |
| Split GPU+CPU DDR5 Cold-KV (`32K`–`256K`) | `--kv-tier ddr5` (`0 MiB` cold VRAM, 16T AVX2+F16C), DFlash2 | **175.1 tok/s** @ 32K (`245.6 MiB`) · **113.3 tok/s** @ 64K (`346.7 MiB`) · **88.1 tok/s** @ 128K (`545.7 MiB`, **5.72×** < FP16, **1.40×** vs MFlashKV; `22.2K tok/s` disk reload) · **78.4 tok/s** @ 256K (`933.3 MiB`) | Lossless FP16 cold KV, **10,240/10,240** VRAM experts up to **256K** (`1.69 GiB` spare), `3/3` needles at every length, `44/44` bit-exact vs FP16 @ 32K–64K |
| MFlashKV NVMe offload (`--kv-offload-mib 256..512`) | Lossless FP16 exact-LRU (`64K` / `128K` / `256K`, `O_DIRECT` fallback under `8 MiB` `RLIMIT_MEMLOCK`) | **578.9 MiB** @ 64K (`2.67×`); **1,049.4 MiB** @ 128K (`63.0 tok/s`, `99.99%` VRAM); **1,184.6 MiB** @ 256K (`1.91 GiB` spare) | Verbatim needles (`3/3` @ 128K, `MFLASHKV-7391-ORION` @ 256K), 16/16 bit-exact across 621K misses |
| Vision & warm startup (`M3TISWGT` v1) | `qwen4_moe_vision` (`1,500` vis tok) | **3,542.9 tok/s** VLM pf, **254.9 tok/s** dec; **4.48 s** warm load (**1.95×**) | Accurate chart OCR, `+0.0 MiB` idle VRAM |

Qwen4-35B-A3B defaults to 65,536 tokens. To opt into a 384K window (prompt
plus output), run `m3tis serve qwen4-35b-a3b --kv-tier q4 --max-ctx 393216`.
The [base model](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)
supports 1,048,576 positions natively; this is an engine limit, not RoPE
scaling. Above 256K the checkpoint must declare sufficient
`text_config.max_position_embeddings`. Flash-Next remains capped at 256K.

Going from 256K to 384K adds 1,200 MiB for the ten trunk layers' Q4 cold
KV and sparse index planes alone. Allow extra VRAM for scratch and the
drafter, and host RAM for prefix snapshots. Capacity does not guarantee
recall or that a given adapter, KV tier or batch fits.

#### Ornith-1.5-35B-A3B & Ornith-1.5-122B (`qwen3_5_moe`)
| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| `35B` Rust edit / novel Rust (256 tok) | CUDA Graphs, DFlash v1 + 6-gram copy | **426.4** edit (**365.62** novel Rust; `7.72 ms/rd` unpreempted `nsys`) | 100% VRAM hit, bit-exact greedy parity |
| `35B` `B=8` batch & 2K/5.5K prefill | `--batch 8 --temp 0.7` / TC FlashAttn-2 | **654.01 agg tok/s** (`2.83×`); **4,677.8** 2K / **4,589.0** 5.5K Q4 pf | `9.5 ms` live repeat hit; **7.0×** `M3TISPFX` reload |
| `35B` Ark-GDN V3 at 256K (`260,074` tok) | `--ark-gdn .../ark-gdn --max-ctx 262144` | **60.45 tok/s** serial (`1,471 MiB` state+KV vs `19.11` BF16 / `18.17` Q4) | All 10,240 experts stay VRAM-resident |
| `35B` DICE (`T=0.7`) & HybridSpec | Synchronized Gumbel-Max / Dinkelbach | **2.04×** (`24.99` vs `12.27` contested `T=0.7`); **2.40→3.00** tok/rd (`-21%` rds) | 21,887/21,887 exact oracle; `0.00 s` GDN commit |
| `35B` StrataFlux-KV (`--kv-tier kvarn2`) | 2.5 bpw VRAM + 4b pinned RAM (3.4K NIAH) | `state+KV` **317.0 → 267.2 MiB** (`2.00×` cold VRAM cut), **1,388** pf / **72.8** dec | 100% token-identical `COBALT-7931-QUARTZ` |
| `122B` Rust `RingBuf<T>` & 8K prefill | VRAM+RAM swap, DFlash2 (`warp` / `exact`) | **106.73** warp / **58.45** exact tok/s; **1,158.3 tok/s** 8K pf | Passes 2/2 `rustc --test`, 0 NVMe misses |

#### Qwen3.8-Flash-Next (`qwen4_exp`, 125B / 6B active)
| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| DFlash2 Rust / edit / prose (32K ctx) | Q4 DFlash2 (`306.8 MiB`, `+319` experts vs MTP) | **230.18** 128-tok Rust · **189.87** edit · **175.81** novel · **136.15** prose tok/s | Bit-exact greedy across 21 `(k, conf)` points, 0 NVMe misses |
| Serial, `B=8` batch & vision | `--no-drafter` / `--batch 8` / `Qwen3_5VisionModel` | **105.2** serial · **270.3** `B=8` (4K) / **248.8** (32K) · **100.0** VLM tok/s | 64/64 dense+sparse `B=4` parity, `+0.0 MiB` idle VRAM |
| 6K–40K prefill & `M3TISPFX` v2 reload | `--kv-tier q4` (`-996.5 MiB` at 64K, `+628` experts) | **2,465** 6K / **1,319** 40K pf; **0.14 s** reload (**27.8×** 8K QSA) | Verbatim `KESTREL-4918-NORTH` & `FALCON-8412-RIDGE` |
| PLE N-gram 48.28 GiB `O_DIRECT` | Multi-lane 4T `io_uring` + flat `RowCache` | Cold 16K **1,939 → 164 ms** (**11.8×**); warm **100.5 → 25.2 ms** (**4.0×**) | Full-byte digest parity; 16-seq decode **3.76×** |

#### Muse-Glimmer-1.5-30B (`muse_glimmer`, 30B dense, 100% VRAM QAD W4A8 + DFlash-2)
| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| Novel Rust `RingBuf<T>` (5 warm runs) | CUDA Graphs, QAD W4A8 + DFlash2 (`block=16`) | **288.26 tok/s** med (`288.04–288.48`, `10.44 tok/rd`, `63.1%` acc; **290.34** @ 1,071-tok stop) vs **43.73** serial (**6.59×**) | `1,024/1,024` bit-exact greedy parity; medium effort (`226.6 tok/s`, 1,435 tok) passes 3/3 `rustc --test` |
| Rust `LruCache` edit & prose (5 warm runs) | CUDA Graphs, QAD W4A8 + DFlash2 / `--no-drafter` | **213.55** edit (`212.86–214.56`, `8.16 tok/rd`, **5.16×** vs `41.37` serial) · **89.38** prose (`3.11 tok/rd`, **1.95×** vs `45.92` serial) | `1,536/1,536` edit & `512/512` prose bit-exact greedy parity; medium effort edit (`158.5 tok/s`, 2,715 tok) passes 3/3 `rustc --test`; `8.6–9.0 s` NVMe load (`13.38` LM + `1.50 GiB` DFlash2) |
| 32K / 64K / 128K multi-needle (`122,037` tok) | 39 SWA-2048 BF16 + 13 Global NoPE Q4-g32 (`--max-ctx 131072`) | **506.7** pf / **65.2** dec (32K) · **348.4** / **50.2** (64K) · **214.0** / **33.7 tok/s** (128K, `58 ms` RAM prefix hit) | `340` / `486` / **`713.8 MiB`** state+KV (`0.70 GiB` @ 128K), **3/3** verbatim needles at every length |
| 50L ViT-G/14 Vision & server LRU cache | NVMe SSD streaming (`0 MiB` idle VRAM), `m3tis serve` | **1.64 s** 1-img (`598` tok, **1,124** pf / **351.0 tok/s** dec) · **9.66 s** 2-img single-pass batch (`2,974` tok) · **0.0 ms** Turn 2/3 LRU hits (`0.73 s` Turn 2 wall) | `+0.0 MiB` idle VRAM delta, exact multi-column table & phone OCR |

#### Qwen3.8-27B (`qwen3_5`, dense 27B hybrid)
| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| Edit / novel Rust / prose / `B=8` | Q4 dense + Pi LoRA + DFlash2 (`16.16 GiB` @ 64K) | **166.0** edit · **137.0** Rust · **90.7** prose · **272.1** `B=8` (`5.51×`) tok/s | 172-line `MinHeap` passes 4/4 `rustc --test`; `0.999537` HF vision cosine |
| Direct `cp.async` EXL3 & `M3TISWGT` v1 | `--no-lora` direct EXL3 / Pi LoRA warm | **7.52–8.98 s** cold (**3.4×**, `-1.40 GiB`, `+6.4%` serial); **13.34 s** warm LoRA | 0 ULP `m=1` vs `m=2..8`; **12.7×** `M3TISPFX` reload (`0.000000` diff) |
| Ark-GDN V3 at 128K & 256K | `--ark-gdn .../ark-gdn` | **45.56 tok/s** @ 128K + DFlash2 (`2,189 MiB` vs `14.91` Q4); **30.39 tok/s** @ 256K | BF16 OOMs ≥64K; both BF16 & WHT-Q4 OOM at 256K |

#### Inkling-2-Mini (26B looped) & Inkling-2-Small (594B / 15.4B active)
| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| `Mini` edit / live Rust / `B=8` / prefill | NVFP4+MXFP8 + DFlash2 + Pi LoRA | **125.7** edit · **99.1** live Rust · **242.2** `B=8` · **886.7** TC pf tok/s | 4-way bit-exact parity; **8.26 s** warm (**3.34×**); 128K VRAM fit |
| `Small (594B)` edit / Rust / prose / serial | 3-tier EXL3 MCG (`160.4 GiB`) + 5L DSpark Q4 | **75.97** peak (**69.56** med) edit · **58.99** Rust · **29.53** prose · **40.27** serial | 992-tok `RingBuf<T>` passes 3/3 `rustc --test`; `8.14` exact (64/64 parity) |
| `Small (594B)` `B=4`, 6.6K reload, VLM | `M3TISPFX` v2 + `M3TISWGT` v1 + `Inkling2Vision` | **60.79** `B=4` · **0.239 s** reload (**1,504×**) · **19.29** VLM · **1.57 s** weight hit | Verbatim `FALCON-8412-RIDGE`, accurate chart OCR |

#### GLM-5.3-Flash (320B / 18B active) & ERNIE-5.5-Flash (280B / 14B active)
| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| `GLM-5.3` edit / Rust / prose / serial | 3-tier `3b/2b` EXL3 (`81.5 GiB`) + DFlash2 | **82.46** peak (**79.66** med) edit · **73.80** Rust · **65.22** prose · **42.10** serial | `RingBuf<T>` passes 4/4 `rustc --test`; **9.58 s** warm (**4.62×**) |
| `GLM-5.3` 114K prefill & reload | `--max-ctx 131072 --kv-int8` (`1.77 GiB` KV) | **679.9 tok/s** cold pf · **0.21 s TTFT** NVMe reload (**800×**) | Verbatim `HYPERNOVA-ZENITH-128K`, bit-exact top-5 logits |
| `ERNIE-5.5` edit / Rust / prose / `B=8` | 3-tier MXFP4 (`143.4 GiB`) + FP8 TC + 3L DSpark | **29.74** peak (**29.22** med) edit · **21.60** Rust · **18.08** prose · **49.48** `B=8` | `RingBuf<T>` passes 3/3 `rustc --test`; `10.39` exact (64/64 parity) |
| `ERNIE-5.5` 16K/60K prefill & reload | C128 + MLA-DSA, `M3TISPFX` v2, `M3TISWGT` v1 | **180.0** 16K / **162.2** 60K pf · **0.143 s** (**636×**) / **0.448 s** (**851×**) reload | Verbatim needles, **10.61 s** exact warm load (**2.49×**) |

#### Mistral 5 Nano (95B / 7B active) & Mistral 5 Flash (422B / 24B active) (`mistral5`)
| Workload | Configuration | Throughput | Verification |
| --- | --- | --- | --- |
| `Nano-95B` B-tree & Rust (32 GiB RAM, NVMe) | Q4 dense (`2.55 GiB`) + `--prune-dead` (`48.83 GB`, `-0.80 GB`) + depth-3 MTP | **132.70 tok/s** B-tree warm (`13.63` cold NVMe; `2.61 tok/rd`) · **86.02 tok/s** Rust warm (`22.50` cold NVMe; `2.38 tok/rd`) | `48/48` bit-exact B-tree parity vs unpruned; `14,847/14,848` (`99.99%`) VRAM+RAM residency (`+80` experts); `24.34` vs `25.96 ms/rd` verify (`+6.7%`); `0.98–1.16 s` `M3TISWGT` hit; `36.1%` `w2` blocks verbatim, `0.74%` live `w2` elems changed |
| `Flash-422B` bring-up (24 GiB RAM, HDD) | Q4 dense (`8.57 GiB`) + `--prune-dead` (`187.95 GB`, `-33.66 GB` / `-31.39 GiB`) + depth-3 MTP | `2.38 tok/rd` MTP (`48.6%` acc; `0.07 tok/s` cold spinning HDD) | `8,138/18,944` experts compacted (mean width `84.8%`, `16.5%` `w2` blocks verbatim, `2.83%` live `w2` elems changed); `-18,880/355,328` (`-5.3%`) dense/shared FFN rows; coherent 32-tok output with `823 VRAM [704+119]` + `2,108 RAM [1,804+304]` split slabs |

</details>

---

## Core Systems & Implemented Research

### 1. Exclusive 3-Tier Storage, Quantized Kernels & MoE Routing
- **Exclusive VRAM ↔ Pinned RAM ↔ NVMe pool (`m3tis-cache`, `m3tis-io`).** Routed experts never duplicate across tiers. Split 3-bit hot / 2-bit cold slabs (`M3TISPK1`–`M3TISPK4`), sampled-LFU eviction, zero-NVMe PCIe RAM swap, layer-ahead NVMe prefetch, and `O_DIRECT` + `FS_NOCOW_FL` `io_uring` rings keep cold storage off the critical path.
- **Direct `cp.async` EXL3, `PRMT + LOP3` Q4/Q3/KV, QAD `fractional_q4` (W4A8), NVFP4/MXFP8, MXFP4 & native FP8 TC (`kernels/`).** Unmodified EXL3 trellis projections (`1b..8b`, MCG and `mul1` — [QTIP](https://arxiv.org/abs/2406.11235), [QuIP#](https://arxiv.org/abs/2402.04396), [ExLlamaV3](https://github.com/turboderp-org/exllamav3)) run directly on `sm_86` with fused `FWHT128 + svh` (`0 ULP` `m=1` vs `m=2..8`). Q4/Q3 dense projections (`linear_q4.cu`), tiered WHT-Q4/StrataFlux KV (`tiered_kv_common.cuh`), and Muse-Glimmer W4A16/Global Q4 KV (`muse_glimmer_ops.cu`) decode nibbles via 0-ULP `PRMT + LOP3.B32` with single-barrier double-buffered `cp.async` (`linear_q4_tc64` reaches `69.0 TFLOPS`, `1.133×` over base on RTX 3090). Native `fractional_q4` (`gs=256`) loads directly from safetensors with zero repacking for QAD W4A8 (`__dp4a` GEMV + `mma.m16n8k32.s8` Tensor Cores). Non-EXL3 weights fuse PEFT [LoRA](https://arxiv.org/abs/2106.09685) deltas on GPU and persist in `~/.cache/m3tis/packed-weights` (`M3TISWGT` v1) over double-buffered `O_DIRECT` DMA.
- **Mistral 5 per-expert MXFP4 and dense/shared dead-neuron pruning (`m3tis pack --prune-dead`).** In Clamped-ReLU² models, `m3tis pack --prune-dead [--prune-dead-exp <1..=254>]` (default `112`, UE8M0 block scale `< 2^-15`) compacts each routed expert independently to a multiple of `32` without changing the `M3TISPK4` file format (`-31.39 GiB` / `-15.2%` on `Mistral 5 Flash`, `-0.80 GB` on `Mistral 5 Nano`). Rows of `w1` gather without re-quantization, and `w2` uses densest-block hole-filling so intact 32-column blocks copy verbatim. CUDA decode and WMMA prefill kernels execute per-expert widths over proportional split hot/cold `V4Mxfp4` slabs in `m3tis-cache`. BF16 dense and shared-expert FFNs prune dead rows at load (`Q4` `gs=64` aligned, disabled via `M3TIS_MISTRAL5_PRUNE_DENSE_EXP=0`), cached in `M3TISWGT` and fingerprinted in `M3TISPFX`.
- **Calibration-based REAP structural MoE expert pruning (`m3tis reap <calibrate|prune|info>`).** Implements Router-weighted Expert Activation Pruning ([Lasby et al., 2025](https://arxiv.org/abs/2510.13999); [CerebrasResearch/reap](https://github.com/CerebrasResearch/reap)) across Qwen3.5 MoE, Inkling-2 EXL3, ERNIE-5.5 MXFP4, and GLM-5.3 without duplicating dense safetensors. Zero-VRAM-overhead sibling CUDA epilogues record exact unweighted FP32 `||f_e(t)||_2` and `max_d f_e(t)_d` (`M3TISRP1` profiles with calibrated `top_k` floor), `write_pruned_copy` emits compact 4K-aligned `.m3tis` packs with 0-byte tombstones (`PACK_FLAG_HAS_PRUNED`) and cryptographic source/live provenance (`PACK_FLAG_PRUNED_PROVENANCE`), and routers mask pruned slots to `-INFINITY` strictly after `M3TISWGT` load/save while sizing VRAM/RAM pools strictly to live experts. On RTX 3090: `Ornith-1.5-35B-A3B` matches unpruned 10-task quality (`6/10`) at 25% (`-2.88 GiB` VRAM) and 35% (`-4.05 GiB` VRAM) REAP while frequency pruning drops to `3/10`; `Ornith-1.5-122B` shrinks `40.50 -> 30.38 GiB` (`-25%`), eliminating all spinning-HDD misses at 20 GiB RAM (`12.4–19.3 GB -> 0.00 GB/req`) for **`57.2–73.9 tok/s`** decode vs `5.1–9.0 tok/s` unpruned (**8.2–13.9×**, `3/3` math parity, no drafter).
- **MoE Address-Block precision guardrail & test-time top-k calibration.** `pack-v2 --protect-address-layers` (enabled by default, surfaced on `/health`) keeps Encode (`L0`) and mid-late Address MoE layers at full precision to prevent hybrid retrieval collapse ([Zeng et al., 2026a](https://arxiv.org/abs/2611.01909)). Runtime `--moe-top-k` and `--moe-topk-norm-calibration token_alpha` implement unbiased per-token probability-mass rescaling ([Ebing et al., 2026](https://arxiv.org/abs/2612.13386)).
- **Multi-lane `io_uring` PLE n-gram table.** Inspired by [`seppia/ple-aio`](https://github.com/zengjiajun0623/seppia/tree/ple-aio), Qwen4's 20–48 GiB n-gram embedding tables use a 4-way set-associative `RowCache`, 256-SQE registered-buffer `io_uring` lanes, and demand-preemptible cross-chunk prefetch (**11.8×** faster cold 16K gathers on `Flash-Next`).

### 2. Lossless Speculative Decoding
- **Generalized DFlash / DFlash2 / DSpark / MTP & SoloSpec (`--solospec`).** Parallel block-diffusion drafters ([Chen et al., 2026](https://arxiv.org/abs/2602.06036); [z-lab/dflash](https://github.com/z-lab/dflash)), built-in MTP/DSpark heads, and unmerged draft-only SoloSpec LoRA self-speculation (32-node LiteTree verify, One-Pass packed verify+redraft, EXL3 Split-K prefill) verify losslessly inside captured CUDA Driver Graphs ([Leviathan et al., 2022](https://arxiv.org/abs/2211.17192)).
- **DICE synchronized Gumbel-Max (`kernels/dice_ops.cu`).** Stateless 52-bit FP64 counter-based Gumbel draws shared between drafter and verifier turn lossless `temperature > 0` verification back into a single GPU argmax with zero 8 MB logit DtoH copies ([Zeng et al., 2026b](https://arxiv.org/abs/2611.27891)).
- **HybridSpec dynamic verify width & fused GDN commit.** A live Dinkelbach affine latency controller picks optimal draft width per step, paired with a 2-launch multi-layer Gated DeltaNet commit and zero-snapshot Qwen4 `VerifyGraph` ([Wang et al., 2026](https://arxiv.org/abs/2611.04055)).

### 3. Long-Context KV, Block-Exit Ark-GDN & Agent Cache Engineering
- **Tiered KV & StrataFlux-KV (`--kv-tier q4|kvarn2|int8|bf16|ddr5`).** Pins attention sinks ([Xiao et al., 2023](https://arxiv.org/abs/2309.17453)) and a sliding hot ring, flushing older blocks via Randomized Walsh-Hadamard Q4 (`5.0 bpw`, `3.20×`), symmetric INT8 (`1.94×`), or nested **StrataFlux-KV `kvarn2`** (`2.50 bpw` VRAM + `4b` zero-copy pinned-RAM refinement on top 1/128 groups, `6.40×` vs BF16 — [Hyun et al., 2026](https://arxiv.org/abs/2611.08363)) with Ampere Tensor Core prefill ([Dao, 2023](https://arxiv.org/abs/2307.08691)).
- **Split GPU+CPU DDR5 Cold-KV Attention (`--kv-tier ddr5`, Qwen4 sparse models).** Keeps `0 MiB` of cold KV in GPU VRAM (`16.6 MiB` shared transient staging only). Cold FP16 4-token blocks live in demand-paged `MADV_HUGEPAGE` host DDR5 (`2.44 GiB` @ 128K, `4.88 GiB` @ 256K for 10 QSA layers). Inside captured CUDA Driver Graphs (`rows = 1..=8`), GPU submits `q` FP16 + selected block IDs over a mapped-pinned `st.release.sys` / `ld.acquire.sys` doorbell (`~4.7 µs` roundtrip) to a core-pinned AVX2+F16C+FMA SpinPool (`kernels/ddr5_kv_cpu.cpp`, parks to `0%` CPU when idle) that evaluates cold blocks in DDR5 concurrently while GPU computes hot-ring and sink splits, then merges via exact FP32 log-sum-exp. Prefill (`rows > 8`) parallel-gathers sub-tiles into a `16 MiB` (`2,048`-slot) staging slab for `sparse_gqa_paged`, with full Live / RAM / `M3TISPFX` v2 (`FLAG_DDR5_KV`) disk persistence.
- **MFlashKV NVMe sparse KV offload (`--kv-offload-mib`).** Opt-in lossless FP16 exact-LRU NVMe tier for Qwen4 sparse layers with `O_TMPFILE` + `O_DIRECT` backing, automatic `O_DIRECT` fallback when `io_uring` buffer registration exceeds default `RLIMIT_MEMLOCK`, graph-resident mapped-pinned doorbells, prefill tail warm-up, and `io_uring` read/write priority isolation ([Xu et al., 2026](https://arxiv.org/abs/2612.09588)).
- **Block-Exit Ark-GDN V3/V4 (`--ark-gdn`) & Selective Readers.** Compact `10.6–46 MiB` side-adapters ([`CanadaApollo6/ark-gdn`](https://github.com/CanadaApollo6/ark-gdn)) pair learned ~15% global KV retention with an `O(1)` [Gated DeltaNet](https://arxiv.org/abs/2412.06464) branch for evicted blocks, Ampere `sm_86` Tensor Core paged global-merge prefill (`+49%` at 128K), selective full-softmax Reader layer preservation ([Oh et al., 2026](https://arxiv.org/abs/2611.32063)), a short-context eviction floor (`--ark-gdn-min-evict-pos`, CLI default `2048`), and full Live / Host RAM / `M3TISPFX` v2 NVMe prefix caching (`0.35 s` / `361K tok/s` 128K reload). Pre-trained `ark-gdn/` adapters ship inside our `Ornith-1.5-35B`, `Ornith-1.5-122B`, `Qwen3.8-27B`, and `Qwen3.8-Flash-Next` HF repos and are auto-discovered by `m3tis acp`.
- **AKV cache engineering (`cache_ops`) & `M3TISPFX` v2 disk prefix cache.** Zero-extra-VRAM in-place KV `drop` and RoPE `repos` kernels eliminate full re-prefill during long coding sessions ([Fu et al., 2026](https://arxiv.org/abs/2610.28577)), isolated by `op_seq_hash` inside the cross-restart `M3TISPFX` v2 NVMe prefix cache (`0700`/`0600` `dir_fd`-hardened, bit-exact at tiered-KV eviction boundaries).

### 4. Local Coding Agent (`m3tis acp`), Vision & Shared-Prefix Batching
- **ACP v1 coding harness (`m3tis-acp`).** Runs local M3TiS models directly in ACP clients (such as T3 Code) with pinned `read_file`/`edit_file`/`multi_edit`/`write_file` tools, native diffs, image reads with 413 recovery, bounded background `bash` and persistent Python REPLs, full-fidelity code-mode MCP execution (`m3tis tool` over `$M3TIS_TOOL_SOCK`), immutable system-prefix summary compaction, rolling AKV drops, and `pidfd`-verified single-GPU daemon management.
- **Native vision, LRU vision cache & `B=2..8` batching.** `Qwen3_5VisionModel` (3D interleaved M-RoPE), `Inkling2VisionModel`, `Pixtral`, and 50-layer single-pass batched `Muse-Glimmer ViT-G/14` stream ViT blocks layer-by-layer (`0 MiB` idle VRAM) with SHA-256 multimodal prefix keys. `m3tis serve` caches encoded `Arc<EncodedImage>` embeddings in a bounded `256 MiB` host-RAM LRU cache with intra-request deduplication (`0.0 ms` vision encode on repeat turns). Shared-prefix lockstep batching serves OpenAI `n=1..=8` and coalesces concurrent HTTP requests with zero retained idle VRAM.
- **ZeroLang 0.14.3 verified x86-64 host leaves (`kernels/zero/`).** Fifteen statically verified machine-code leaves — nine baseline SSE2/SSSE3/scalar leaves (`json_scan_str`, `json_scan_escape`, `b64_decode_fast`, `rgba_to_rgb`, `hwc_f32_to_norm_chw`, `rgb_u8_to_norm_chw_f32`, `u8_madd_i32`, `i32_rshift_clamp_u8`, `f32_to_bf16_rne`; `2,808` B) plus six runtime-dispatched `zerolang-avx2-v1` leaves (`json_scan_str_avx2`, `json_scan_escape_avx2`, `json_scan_delimiter_avx2`, `b64_decode_fast_avx2`, `rgba_to_rgb_avx2`, `png_sub4_avx2`; `3,849` B total, all 15 passing `zero lint`, `zero catalog validate`, and `zero catalog verify`) — are SHA-256 and manifest-verified in `m3tis-format/build.rs`, embedded into read-only `.text` with non-executable `.note.GNU-stack` via `core::arch::global_asm!`, and called strictly within their verified contract bounds (with baseline SSE2/SSSE3 and portable pure-Rust fallbacks on non-AVX2 / non-`linux-x86_64` or `M3TIS_DISABLE_ZERO_KERNELS=1`). On an i5-13600K P-core, AVX2 dispatch cuts 1 MiB JSON string scan `29.94 → 17.92 µs` (**25.8×** vs Rust), 1 MiB escape scan `37.60 → 20.16 µs` (**22.4×** vs Rust), `384²` RGBA-to-RGB `20.43 → 10.68 µs` (**20.7×** vs Rust), 2 MiB Base64 decode to `236–266 µs` (**1.65×** interleaved over scalar LUT / **3.10×** vs Rust), 2 MiB PNG Sub4 unfilter `2,840 → 119.2 µs` (**23.8×** kernel / **1.32×** full decode), and 30K-entry safetensors headers `7.41 → 5.93 ms` (**2.61×** key scan), alongside the baseline `f32`-to-BF16 RNE and PIL Bicubic/Lanczos row-kernel speedups.

---

## Quick Start

### Requirements
- Linux `x86_64` with `io_uring` `IORING_FEAT_EXT_ARG` (kernel 5.11+ or 5.10 LTS backport) and `liburing` headers (`liburing-dev` / `liburing`).
- NVIDIA Ampere GPU (`sm_86`, 24 GiB VRAM recommended), CUDA Toolkit (`nvcc`), and driver (`libcuda.so`). Set `M3TIS_CUDA_ARCH` for other architectures.
- Rust 1.85+ (edition 2024) and `g++` (C++20, AVX2/FMA/F16C).

### Build & Test
```bash
cargo build --release
cargo test --workspace -- --test-threads=1   # 537 default tests (0 memcheck/racecheck hazards)
```

### Pick, Pull & Serve
```bash
# Optional: link as `metis` for interactive model picker + Pi chat with live tok/s bar
ln -sf "$PWD/target/release/m3tis" ~/.local/bin/metis
metis

# Or pull & serve directly from the CLI
./target/release/m3tis models
./target/release/m3tis pull qwen4-35b-a3b
./target/release/m3tis serve qwen4-35b-a3b   # OpenAI HTTP/SSE on http://127.0.0.1:8080

# Enable Split GPU+CPU DDR5 Cold-KV Attention (0 MiB cold VRAM, lossless FP16 up to 256K)
./target/release/m3tis serve qwen4-35b-a3b --kv-tier ddr5 --max-ctx 262144

# Enable bundled 256K Block-Exit Ark-GDN side-adapter
./target/release/m3tis serve qwen3.8-flash-next \
	--ark-gdn ~/.cache/m3tis/models/Qwen3.8-Flash-Next-M3TiS-v2/ark-gdn \
	--max-ctx 131072

# Run as a local ACP v1 coding agent (auto-discovers bundled ark-gdn/ adapters)
./target/release/m3tis acp --model qwen3.8-27b --runtime both --mode code
```

Endpoints on `m3tis serve`: `GET /health`, `GET /stats`, `GET /v1/models`, `POST /v1/chat/completions` (SSE, `tools`, `image_url`, `n=1..=8`, `cache_ops`, `reasoning_content`), and `POST /v1/completions`.

### Pack Upstream Checkpoints & Use with Pi
```bash
# Auto-pack upstream EXL3 / MXFP4 MoE shards (also runs automatically on `pull` / `serve`)
./target/release/m3tis pack /path/to/checkpoint-dir

# Per-expert MXFP4 dead-neuron pruning for Mistral 5 checkpoints (default exp < 112 = 2^-15)
./target/release/m3tis pack /path/to/NemoChonk-Flash-422B-A24B-Preview --prune-dead

# Build mixed 3b hot / 2b cold v2 packs with Address-Block precision guardrail (default on)
./target/release/m3tis pack-v2 hot_3b.m3tis mixed_3b2b.m3tis \
	--requant-cold-2b --dense-prefix 3 --zipf zipf_hits.bin --hot-frac 0.30

# REAP calibration-based structural expert pruning (no dense safetensors duplication)
./target/release/m3tis reap calibrate /path/to/Ornith-1.5-122B-M3TiS-v2 \
	--corpus cal.txt --out ornith122b.reap --max-tokens 4096 --chunk 2048
./target/release/m3tis reap prune /path/to/experts.m3tis ornith122b.reap \
	experts_reap25.m3tis --ratio 0.25 --metric reap --preserve-outliers

# Sync all catalog models into ~/.pi/agent/models.json for Pi (https://pi.dev)
./target/release/m3tis pi setup && ./target/release/m3tis pi launch --model qwen4-35b-a3b
```

<details>
<summary><b>Full CLI reference & presets</b></summary>

```text
metis | m3tis [pick [serve flags]]
m3tis models | ls | rm <model> [--companions] [--yes]
m3tis pull <model|owner/repo[@rev]> [--revision <rev>] [--no-drafter] [--no-lora] [--force] [--plain]
m3tis run <model|owner/repo|dir> [--host 127.0.0.1] [--port 8080] [--preset warp] [serve flags...]
m3tis serve <model|owner/repo|dir> [pack.m3tis]
      [--preset exact|balanced|turbo|ludicrous|warp]
      [--drafter <dir> | --no-drafter] [--solospec <dir>] [--lora <dir|repo> | --no-lora]
      [--ark-gdn <dir>] [--ark-gdn-threshold-scale <f>] [--ark-gdn-min-evict-pos <N>]
      [--moe-top-k <1..=16>] [--moe-topk-norm-calibration none|token_alpha]
      [--kv-tier q4|kvarn2|int8|bf16|ddr5] [--kv-sink 64] [--kv-window 2048]
      [--kv-offload-mib <0 or >=32>] [--kv-offload-dir <dir>]
      [--dense-exl3 | --no-dense-exl3] [--dense-q3] [--drafter-q3]
      [--prefix-cache-dir <dir> | --no-prefix-cache-dir] [--prefix-cache-max-gib 8.0]
      [--weight-cache-dir <dir> | --no-weight-cache] [--weight-cache-max-gib 32.0]
      [--max-ctx 131072] [--prefill-batch 8192] [--ram-gib 28] [--thinking | --no-thinking]
m3tis acp [stop|status] [--url http://127.0.0.1:8080] [--model <id>] [--preset <p>]
      [--ark-gdn <dir>] [--runtime bash|python|both] [--mode code|ask|yolo] [-- <serve flags...>]
m3tis tool [list|search|schema|call] ...
m3tis pi [setup|launch|status] [--model <id>] [-- <pi args...>]
m3tis pack <checkpoint_dir> [out.m3tis | out_dir/] [--v2] [--force] [--prune-dead] [--prune-dead-exp <1..=254>]
m3tis pack-v2 <hot_3b.m3tis> <out_v2.m3tis> (--cold-pack <2b.m3tis> | --requant-cold-2b)
      [--zipf <hits.bin>] [--hot-frac 0.30] [--dense-prefix 0] [--protect-address-layers | --no-protect-address-layers]
m3tis reap calibrate <model|dir> [pack.m3tis] --corpus <file> --out <reap.bin> [--max-tokens 32768] [--chunk 2048]
m3tis reap prune <in.m3tis> <reap.bin> <out.m3tis> --ratio <0.0..1.0> [--metric reap|weighted_ean|ean_mean|frequency]
      [--min-live <N>] [--preserve-outliers | --no-preserve-super] [--protect-address-layers] [--skip-layers <a,b..c>] [--global]
m3tis reap info <reap.bin> [--ratio <0.0..1.0> ...]
m3tis forward-check | bench-io | bench-pool | bench-moe | info ...
```

Presets: `exact` (bit-exact routing, no bias/pruning), `balanced` (`strict_k=3`, strict NVMe gating), `turbo` / `ludicrous` (progressive NVMe mass pruning), and `warp` (VRAM+RAM prewarm, `strict_k=2`, `--nvme-prune-prob 0.65`, 7-token drafting).

</details>

---

## Workspace Layout

| Path | Responsibility |
| --- | --- |
| `crates/m3tis-format` | `.m3tis` packs (`M3TISPK1`–`4`), `O_DIRECT` safetensors, PEFT LoRA, Ark-GDN v1/v2 & MoE Address Guardrail, zero-dep image codec, BPE tokenizer, JSON DOM, chat/tool parsers, and ZeroLang leaf verification/bindings. |
| `crates/m3tis-io` | Linux `io_uring` (`O_DIRECT`, `FS_NOCOW_FL`, `O_TMPFILE`, 256-SQE fixed buffers, `IoPriority`, `BoundedWriteRing`, `IORING_FEAT_EXT_ARG`, unwind-safe ring retirement). |
| `crates/m3tis-cuda` | CUDA driver FFI (`libcuda.so`), CUDA Driver Graphs, mapped pinned memory, `tiered_kv` (`WHT-Q4`/`kvarn2`), `sparse_kv_pool`, `dice`, `ark_gdn`, `exl3_dense`, and `sm_86` cubins. |
| `crates/m3tis-cache` | Exclusive 3-tier `VRAM ← RAM ← NVMe` expert pool, split slabs, sampled-LFU swap, AVX2 EXL3 fallback, `GlobalSparseKvPool` (MFlashKV), and `Ddr5KvPool` (Split GPU+CPU DDR5 Cold-KV). |
| `crates/m3tis-models` | Nine engine modules (`glm53`, `qwen35_moe`, `dense_rope`, `qwen4_exp`, `inkling2`, `ernie55`, `mistral5`, `muse_glimmer`, `nemotron_h`), DFlash/DSpark/SoloSpec/DICE/HybridSpec, on-demand vision, `M3TISPFX` v2, and `M3TISWGT` v1. |
| `crates/m3tis-acp` | Local ACP v1 stdio coding-agent harness, pinned file tools, bash/Python REPL, code-mode MCP bridge, rolling AKV cache drops, and `pidfd` daemon manager. |
| `crates/m3tis-cli` | `m3tis`/`metis` binary, 12-worker OpenAI HTTP/SSE server with `B=2..8` coalescing and LRU vision cache, catalog downloader/verifier, Pi integration, `pack`/`pack-v2`/`reap`, and benchmarks. |
| `kernels/` | 22 CUDA `.cu` files (including pure-register `PRMT + LOP3` FP4/Q4/Q3/KV dequant and Nemotron-H Mamba-2/NoPE GQA), 4 `.cuh` headers (`sm_86`), 2 AVX2 C++20 files (`exl3_cpu.cpp`, `ddr5_kv_cpu.cpp`), and 15 ZeroLang 0.14.3 verified x86-64 leaf bundles (`kernels/zero/`). |
| `tools/` | `m3tis_pack.py`, `m3tis_bundle.py`, `m3tis_verify_hub.py`, `build_zero_bundles.py`, `qwen4_exp_bench.py`, and `render_readme_charts.py`. |

---

## References & Credits

### Papers Implemented & Cited
- **Speculative Decoding & Sampling:**
  - Leviathan, Y. et al. (2022). *Fast Inference from Transformers via Speculative Decoding*. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
  - Chen, J. et al. (2026). *DFlash: Block Diffusion for Flash Speculative Decoding*. [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) · [z-lab/dflash](https://github.com/z-lab/dflash)
  - Wang, H. et al. (2026). *HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models*. [arXiv:2611.04055](https://arxiv.org/abs/2611.04055)
  - Zeng, G. et al. (2026). *Speculative Decoding Is Less Speculative Than You Think* (DICE). [arXiv:2611.27891](https://arxiv.org/abs/2611.27891)
- **KV Cache, Memory Hierarchy & Agent Caching:**
  - Dao, T. (2023). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
  - Xiao, G. et al. (2023). *Efficient Streaming Language Models with Attention Sinks*. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
  - Fu, T. et al. (2026). *Cache Engineering for Agents* (AKV). [arXiv:2610.28577](https://arxiv.org/abs/2610.28577) · [thu-nics/AKV](https://github.com/thu-nics/AKV)
  - Hyun, J. et al. (2026). *StrataFlux: Memory-Hierarchy-Native Low-Bit LLM Inference*. [arXiv:2611.08363](https://arxiv.org/abs/2611.08363)
  - Xu, W. et al. (2026). *MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving*. [arXiv:2612.09588](https://arxiv.org/abs/2612.09588)
- **Linear Attention, Hybrid Architectures & MoE Routing:**
  - DeepSeek-AI et al. (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (MLA). [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
  - Zhu, D. et al. (2024). *Hyper-Connections*. [arXiv:2409.19606](https://arxiv.org/abs/2409.19606) · Xie, Z. et al. (2025). *mHC: Manifold-Constrained Hyper-Connections*. [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)
  - Yang, S. et al. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)
  - Zeng, W. et al. (2026). *Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models*. [arXiv:2611.01909](https://arxiv.org/abs/2611.01909) · [yuang-chen/LinearQuery](https://github.com/yuang-chen/LinearQuery)
  - Oh, J. et al. (2026). *Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration*. [arXiv:2611.32063](https://arxiv.org/abs/2611.32063)
  - Ebing, B. et al. (2026). *Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs*. [arXiv:2612.13386](https://arxiv.org/abs/2612.13386)
  - Lasby, M. et al. (2025). *REAP the Experts: Why Pruning Prevails for One-Shot MoE Compression*. [arXiv:2510.13999](https://arxiv.org/abs/2510.13999) · [CerebrasResearch/reap](https://github.com/CerebrasResearch/reap)
- **Quantization, Adapters & Async PLE I/O:**
  - Hu, E. J. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
  - Tseng, A. et al. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* ([arXiv:2402.04396](https://arxiv.org/abs/2402.04396)) & *QTIP: Quantization with Trellises and Incoherence Processing* ([arXiv:2406.11235](https://arxiv.org/abs/2406.11235))
  - EXL3 trellis format & quantizer: [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3)
  - Async `io_uring` PLE n-gram design inspiration: [zengjiajun0623/seppia (`ple-aio`)](https://github.com/zengjiajun0623/seppia/tree/ple-aio)
  - Block-Exit Ark-GDN side-adapter distillation: [CanadaApollo6/ark-gdn](https://github.com/CanadaApollo6/ark-gdn)
  - Formally verified x86-64 leaf bundles: [ZeroLang](https://zerolang.ai) ([vercel-labs/zerolang](https://github.com/vercel-labs/zerolang))
  - Mistral 5 Clamped-ReLU² dead-neuron observation: [TTGAI (`NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300`)](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300)

### Model, Drafter & Quantizer Credits
Upstream weights, drafters, Pi adapters, and quantizations are courtesy of **Qwen**, **Meta Superintelligence Labs** (`Muse-Glimmer-1.5`), **Mistral AI**, **NVIDIA**, **Thinking Machines Lab** (`Inkling-2`), **Ornith AI**, **Zhipu AI** (`GLM-5.3`), **Baidu** (`ERNIE-5.5`), **turboderp**, **Mia-AiLab**, **JRamirez-UAB**, **davetha**, **orcarouter**, **incoai**, **RadixArk**, **harness-hub**, and **[Pi](https://pi.dev)**.

---

## License

M3TiS is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
