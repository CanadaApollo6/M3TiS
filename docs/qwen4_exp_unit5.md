# Flash-Next performance on the RTX 3090

## Workload and timing

The baseline is the release build at `aeb2022`. Each request uses one sequence, greedy sampling, an 8,192-token context allocation and at most nine output tokens. A short chat uses all 28 tokens in `smoke2/p0`. The five agent cases use all 6,144 frozen IDs in each `agent/p{0,1,2,3,4}/tokens.npy`. The text submitted to the local HTTP completions endpoint round-trips through M3TiS's tokenizer to those exact IDs for all six cases.

The CLI and HTTP server both call `Qwen4ExpEngine::generate_stream`. Prefill includes reset, expert demand and the final logit download. Decode counts executed one-token forwards. The first sampled token comes from prefill. EOS can end a request before any decode work. Timers exclude model loading. HTTP rates come from the server's completed-request statistics.

The baseline CLI allocates 2 GiB of expert VRAM and 10 GiB of expert RAM by default. The catalog server uses 2 GiB in each tier. The explicit tier run uses 14.1 GiB VRAM and 22 GiB RAM. The loader reported 4,096 Q3 slots and 4,922 Q2.5 slots in VRAM at that setting. These are the actual split-pool capacities. The per-layer LRU rates in the tier plan came from a simulation. Separate profiled and unprofiled launches with 16.4 GiB and 22 GiB both failed at `cuMemAlloc` before executing a forward. The unprofiled process started with 21.53 GiB free.

## Baseline through both public entry points

Each cell shows prefill and decode tok/s in one invocation. Percentages use the measured expert H2D bytes for prefill and the unique device bytes plus uncovered expert uploads for decode. The stock demand path fences uploads before routed compute. The CLI reopened the model per case. Each HTTP column used one server in the listed order. A dash means EOS came from prefill and the engine executed zero decode forwards. The counter build reproduced the original results in all 24 cells. The repeated comparisons appear below.

| Case | CLI default | CLI 14.1/22 GiB | HTTP default | HTTP 14.1/22 GiB |
| --- | ---: | ---: | ---: | ---: |
| short | 13.7 (17.2%) / 8.0 (22.9%) | 14.8 (18.5%) / 19.2 (21.0%) | 15.1 (18.9%) / 7.3 (20.8%) | 15.2 (19.1%) / 19.7 (21.5%) |
| p0 | 35.5 (26.8%) / 12.4 (29.6%) | 133.8 (48.3%) / 25.1 (24.1%) | 26.2 (19.8%) / 8.4 (20.5%) | 140.7 (50.3%) / 25.1 (24.4%) |
| p1 | 32.0 (26.9%) / — | 124.1 (51.6%) / — | 24.1 (20.2%) / — | 134.7 (55.6%) / — |
| p2 | 33.2 (27.2%) / 8.3 (27.3%) | 126.4 (49.4%) / 21.9 (31.8%) | 24.7 (20.2%) / 6.2 (20.2%) | 140.1 (54.4%) / 21.5 (31.2%) |
| p3 | 30.4 (24.4%) / 7.8 (22.2%) | 111.1 (40.9%) / 23.6 (24.2%) | 25.2 (20.2%) / 7.1 (20.6%) | 147.1 (53.9%) / 24.1 (24.7%) |
| p4 | 31.4 (24.8%) / — | 131.0 (49.6%) / — | 25.4 (20.1%) / — | 144.1 (54.3%) / — |

The CPU was an Intel Core i5-13600K with 20 logical CPUs. The expert pack was on the Samsung 990 PRO through dm-crypt and Btrfs. The driver was 615.78.08, CUDA was 13.5.37, rustc and Cargo were 1.99.1, and the kernel was Linux 7.2.15-5-omarchy. The card reported 24,576 MiB physical memory and PCIe 4.0 ×16 capability. All GPU jobs took the same local exclusive benchmark lock. Desktop applications remained active.

## Baseline timeline

Nsight Systems 2026.5.2 traced the first 64 IDs of agent/p0 followed by one decode forward. The second request repeated the same input in the same process. Both returned IDs 5024 and 11. The ranges below begin at the embedding expansion kernel and end at the completed full-vocabulary device-to-host copy. Initialization and CPU sampling are outside those ranges. The unprofiled runs supply the public throughput measurements.

| Traced range, milliseconds | Wall | Kernels | GPU copies | GPU idle | Projection kernel `q4_linear` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold prefill | 2,794.21 | 126.73 | 580.85 | 2,086.63 | 65.05 |
| Cold decode | 42.64 | 15.50 | 8.66 | 18.48 | 5.06 |
| Repeated prefill | 539.95 | 120.38 | 338.39 | 81.19 | 61.83 |
| Repeated decode | 22.05 | 14.78 | 1.45 | 5.82 | 4.84 |

| Kernel group in the repeated 64-token trace | Calls | GPU ms | Share of kernel time |
| --- | ---: | ---: | ---: |
| FP32 projections | 460 | 4.840 | 32.8% |
| Dense EXL3 matrix products | 313 | 4.115 | 27.9% |
| Routed EXL3 matrix products | 96 | 1.573 | 10.6% |
| Dense input rotations and split-K reductions | 625 | 1.113 | 7.5% |
| Hyper-connection normalization and mixing | 197 | 0.767 | 5.2% |
| Router softmax and top ten | 48 | 0.482 | 3.3% |
| Dense-window attention | 12 | 0.411 | 2.8% |
| GDN recurrence | 36 | 0.236 | 1.6% |
| Other kernels | 532 | 1.237 | 8.4% |

The baseline GPU executed 2,319 kernels in the repeated singleton. The dense and routed matrix products consumed 5.69 ms. The FP32 projection family took another 4.84 ms, including four-stream hyper-connections, gates and routers. Rotations, split reductions and other kernels consume the rest. Host-side CUDA API times overlap device execution. The profiler recorded 13.35 ms inside device frees and 3.27 ms issuing kernel launches during this step.

The cold prefill copied 11.71 GB of expert trellises. The aggregate DMA throughput for 512,000-byte and 614,400-byte components was 22.62 and 22.88 GB/s, respectively. Repeating the same prefill still copied 6.83 GB, all from host RAM. The first request recorded 7,387 NVMe expert misses across prefill and decode. The second recorded zero. Cold n-gram gathering and the adjacent host work left a 39.12 ms GPU kernel gap before the packed n-gram upload. The repeated prefill gap was 0.17 ms. The trace does not distinguish n-gram I/O from CPU work within those gaps. The n-gram store already caches rows in host RAM.

A counter-only build of the original release repeated that 64-token input in a separate process. It requested 992 distinct rows of 162 bytes, issued 992 aligned reads totaling 4,231,168 bytes and spent 7.442 ms in synchronous I/O. The entire gather took 7.653 ms. Its next decode token needed 16 reads totaling 69,632 bytes and took 0.289 ms to gather. Repeating the identical request issued zero n-gram reads. Gathering the same prefill and decode rows from RAM took 0.141 and 0.005 ms. Drive and desktop activity differed between invocations, so these counters describe the instrumented run separately from the 39.12 ms timeline gap.

The same counter build also ran the complete short chat and p0 at the explicit tier. Each ran twice in its own process, with eight decode forwards per request. The table sums the original synchronous n-gram calls within each phase. Physical bytes include the alignment overhead of direct I/O. Repeated requests execute every token and reuse the n-gram rows in RAM.

| Original phase | Cold read calls | Cold NVMe bytes | Cold I/O ms | Cold gather ms | Repeat NVMe bytes | Repeat gather ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short prefill | 448 | 1,925,120 | 3.576 | 3.682 | 0 | 0.058 |
| Short decode, eight steps | 104 | 446,464 | 2.050 | 2.116 | 0 | 0.023 |
| p0 prefill | 43,524 | 185,122,816 | 292.970 | 317.493 | 0 | 24.524 |
| p0 decode, eight steps | 128 | 552,960 | 2.123 | 2.182 | 0 | 0.053 |

The p0 prefill gather occupied about 0.7% of its measured 45.1 s. Each new single-token decode miss was more visible because it directly delayed its layer. Run the stock-counter CLI command below with `M3TIS_QWEN4_NGRAM_TRACE=1`, `--limit 9` and `--runs 2` to reproduce these measurements.

The repeated decode launched 2,319 kernels. The host spent 3.27 ms submitting the traced kernel launches, 2.06 ms in 1,357 device allocations and 13.35 ms in 1,355 device frees. The 48 router downloads took 1.12 ms of driver API time. Driver calls can wait for earlier GPU work, so adding those times to the GPU columns would count some work twice. The repeated decode's largest kernel costs were 4.84 ms in FP32-accumulating `q4_linear`, 4.12 ms in split-K EXL3 dense projections and 1.57 ms in grouped routed projections.

In the first 64-row stock prefill, 1,357 allocation calls and 1,356 frees occupied 390.736 ms of wall time. During 97.001 ms of those intervals the GPU had no kernel, copy or memset active. The remaining allocator time overlapped work already running on the device. `python tools/qwen4_exp_trace.py target/unit5/baseline/profile-tier-p0.sqlite --prefill-host-calls` reports both intervals.

## Decode bandwidth estimate

The loader counted 4,174,004,736 bytes (3,980.6 MiB) of resident dense weights, including the LM head. One token routes to ten experts in every layer. Their packed trellises total 761,856,000 bytes, and their six Hadamard scale arrays total 9,216,000 bytes. Reading and rewriting the 36 FP32 recurrent states adds 226,492,416 bytes. Counting one read of each weight gives about 5.17 GB per token before intermediates and KV reads. At the card's nominal 936 GB/s this corresponds to about 181 tokens/s. This is a traffic model. Kernel instruction cost, repeated reads, cache reuse and idle periods determine actual throughput.

At long context, 12 full-attention layers reading 2,048 selected tokens of FP16 K and V add about 50.3 MB of unique KV data per token. Index selection and rereads by different query heads add traffic. At the measured DMA rate of roughly 22.7 GB/s, the 163.7 MB of cold decode trellises cost at least 7.2 ms of copy time. The repeated decode transferred 24.6 MB, or about 1.1 ms. These measurements concern a 64-token prefix. Transferring misses can overlap kernels, while an expert required by a pending computation has to arrive first.

The ceiling uses decimal GB/s for bandwidth and bytes for traffic. The per-step device estimate is the sum of the resident dense tensors, the active trellises and scales, the recurrent state, the unique visible K/V vectors and the pooled FP16 index keys. For a sparse query at length `L`, the index model counts `12 × floor(L/4) × 128 × 2` bytes. For each of twelve layers, the KV term counts two FP16 planes, two KV heads, 256 features and up to 2,048 selected tokens plus the partial block. The bandwidth estimate for a miss includes its three trellises and 19,200 scale bytes. Adding only the exposed part of DMA avoids charging kernel and copy time twice.

A 150 tok/s short decode allows 6.67 ms. The useful device reads alone require about 5.53 ms. The 200 tok/s stretch allows 5.00 ms, which would require about 1.03 TB/s of useful reads, or about 0.49 GB fewer bytes per token at 936 GB/s. At 6K, 130 tok/s allows 7.69 ms. After the extra KV and index traffic, roughly 2.1 ms remain for exposed misses, kernel inefficiency and host waits combined.

A streaming-read CUDA kernel on this card read a 512 MiB array 32 times per trial, accumulated every word and returned a checked checksum. Eight trials alternating with a checked device copy measured 888.1 GB/s (887.6–888.5) for reads and 841.6 GB/s (841.4–841.9) for copies counting both directions. Using the observed read rate gives about 172 short decode tokens/s before PCIe, launches and computation. The percentage columns use the requested nominal 936 GB/s throughout.

The calibration tool runs both bandwidth tests independently of the engine. Its checked rerun measured 888.0 GB/s of device reads across eight trials (887.3–888.3), 24.06 GB/s of H2D in isolation and 22.65 GB/s per direction under simultaneous H2D and D2H across six trials. The roof calculations use the measured expert DMA rate on the model workload.

```sh
mkdir -p target/unit5
nvcc -std=c++17 -O3 -arch=sm_86 tools/qwen4_exp_bandwidth.cu -o target/unit5/bandwidth
target/unit5/bandwidth device
target/unit5/bandwidth pcie
```

## Older KV capacity

The public prefill path passes its 256-row mixer tile size to the KV allocator. Calling `TieredKvConfig::estimate_layer_vram_bytes(context, 2, 256, 256)` for each of the twelve attention layers gives the estimates below. The calculation reserves 64 sink tokens, a 2,048-token hot window and a 128-token flush block. It includes the hot ring, sink copy, cold archive and scales. QSA index planes and GDN state are separate.

| Allocated context | Uniform FP16 K and V | MiB saved with INT8 older KV | MiB saved with WHT-Q4 older KV |
| ---: | ---: | ---: | ---: |
| 6,144 | 144 MiB | 11.6 | 39.5 |
| 8,192 | 192 MiB | 35.3 | 72.5 |
| 32,768 | 768 MiB | 318.8 | 468.5 |

With the original 64-row operators, each quantized estimate saves another 4.5 MiB because the hot ring needs 192 fewer rows per layer. These are capacity estimates. Using the older tier would require FP16-compatible packing and sparse attention that reads those rows.

## What changed in the expert path

Flash-Next reuses the GLM-5.3 loader’s `read_mem_available_gib`, the expert pool’s `prewarm_vram` and `prepare_split_demand`, and its layer-ahead NVMe reader. Both engines allocate sequence state and operator scratch before measuring the remaining device memory. GLM’s captured prefixes and MoE tails provided the starting point for decode. Flash-Next also has to carry four FP32 residual streams, preserve the order of ten routed contributions and update the recurrent or sparse-attention state at the current position. The GLM throughput supplied as background has a different checkpoint and workload. All comparisons in this report use Flash-Next on both sides.

The loader starts with the dense weights, CUDA modules, operator scratch and requested context state. Automatic VRAM sizing measures what is free at that point and budgets for the residual tiles, scale mirrors, slot pointers, transient buffers and 1.5 GiB of desktop headroom. The public commands size the host pool from Linux MemAvailable with a 10 GiB reserve. At `7c61284`, the upper bound increased from 24 to 38 GiB to cover the entire 36.33 GiB pack and the read-ahead ring when enough RAM is available. Explicit pool sizes still take precedence.

Prefill visits all 64-row tiles of a batch at each layer before moving to the next layer. The hidden streams stay on the card. Each recurrent state, KV cache and PLE history sees the original token order and kernel shapes. The first layer-major revision used 2,048-token CLI batches and 4,096-token catalog server batches. Both defaults later increased to 8,192 so each 6,144-token case fits in one pass. Within each physical trellis-width slab, a decoding layer replaces its least recently used expert once it reaches its share. A prefill layer can borrow extra slots. When another layer needs them, it takes the oldest eligible expert from the layer furthest over its share. Active leases and in-flight reads are excluded. The loader pins all 512 experts of layer 0 when there is also room for a complete demand from another layer.

At a fixed 14.1 GiB VRAM and 32 GiB host budget, `7c61284` kept RAM copies of evictable device experts during prewarm. On a fresh p0 request, eight decode forwards still selected 184 nonresident experts. NVMe supplied 18 of them, down from 77, and the disk bytes fell from 126.57 MB to 28.57 MB. Across the two subsequent requests, decode needed a total of two disk loads versus nine previously. Prefill disk bytes in those repeats fell from 12.32 GB to 7.19 GB, although the second repeat issued more individual demands. These are per-phase counters from one fresh process on each revision.

With the explicit 14.1 GiB expert budget, the new pool holds 9,468 experts, including layer 0. The physical split is 1,845 Q3 slots and 7,623 Q2.5 slots. After reserving layer 0 this gives 190 slots per remaining layer, with the small remainder shared. Warming layer 0 took 0.21 s in the first cold p0 CLI run, before the request timer started.

These counts isolate the first eight decode forwards **after** the complete 6,144-token p0 prefill. Each row subtracts a prefill-only invocation from a fresh-pool invocation with the same input and nine greedy output tokens. There are 3,840 routed expert demands. The first logit vector supplies the first output token.

| Implementation | VRAM hits | RAM promotions | NVMe loads | Decode VRAM hit rate |
| --- | ---: | ---: | ---: | ---: |
| Unit 4 | 3,370 | 461 | 9 | 87.76% |
| Layer-major prefill | 3,253 | 514 | 73 | 84.71% |
| Per-layer LRU and pinned layer 0 | 3,673 | 92 | 75 | 95.65% |

Layer-major prefill reduced expert traffic over the full prompt while leaving fewer useful experts in the original global cache for the first decode steps. The layer-specific cache recovered those VRAM hits. Some remaining misses still reached NVMe because the host cache shares its capacity among all layers.

Expert grouping also changes the amount of tensor-core work at fixed PCIe traffic. For the frozen p0 routes, count each expert’s selections within a group of consecutive prompt rows and round each nonempty count up to a multiple of 16. Across all 48 layers, 512-row groups need 302,941 tiles and fill 60.8% of their rows. At 1,024 rows this falls to 249,832 tiles at 73.8% occupancy. At 2,048 rows the count is 218,313 at 84.4%. These are counts from the reference route arrays. The bytes transferred depend separately on the physical expert cache.

The new same-stream scratch allocator keeps up to 64 idle buffers and 64 MiB. In the same repeated 64-token trace used above, the single decode step made one device allocation and one free. The baseline made 1,357 and 1,355, respectively. Kernel time was 14.76 ms, DMA time was 1.45 ms, GPU idle time was 2.51 ms and wall time was 18.72 ms. Router downloads now account for much of the host wait. The GPU has to finish a router before the host can resolve its expert demand.

## Where decode spends its GPU time

A separate range trace started after prefill of all 6,144 p0 tokens and stopped after the first decode logit download. At commit `f1e0242`, that forward picked 455 resident experts, promoted 13 from RAM and fetched 12 from NVMe. The disk reads totaled 19.35 MB. Device kernels occupied 28.54 ms of the 38.64 ms range. Trellis DMA occupied 1.78 ms, all outside kernel execution. Other copies and host waits account for the remainder.

The byte counts below come from the text checkpoint's tensor headers and the kernel dimensions. They count useful bytes once. The rates divide those bytes by summed kernel duration in this trace. The GPU's L2 cache can supply some of the operands. In particular, the GDN rate is within rounding and cache effects of nominal device bandwidth.

| Kernels in the 6K decode step | Useful traffic per token | Time, ms | Effective GB/s | Share of 936 GB/s |
| --- | ---: | ---: | ---: | ---: |
| EXL3 dense matrix kernels, including the LM head | 2,673.87 MB of trellises | 4.123 | 648.5 | 69.3% |
| Grouped MoE matrix kernels | 761.86 MB of trellises | 1.594 | 478.0 | 51.1% |
| Recurrent GDN step | 226.49 MB of state reads and writes | 0.239 | 947.7 | 101.2% |
| Hyper-connection down projections | 635.70 MB of weights | 1.575 | 403.6 | 43.1% |
| Hyper-connection up projections and PLE key | 688.13 MB of weights | 1.033 | 666.1 | 71.2% |
| Hyper-connection inject and shared-expert gates | 8.11 MB of weights | 1.598 | 5.1 | 0.5% |
| Expert routers | 125.83 MB of weights | 0.287 | 438.4 | 46.8% |
| GDN A and B projections | 17.69 MB of weights | 0.370 | 47.8 | 5.1% |
| PLE value projection | 13.11 MB of weights | 0.018 | 728.2 | 77.8% |

Sparse attention took another 13.47 ms, and selecting its block IDs took 0.50 ms. Each of the original three attention CTAs per query row advanced its eight warps serially through the selected tokens. Only three SMs could execute that grid for a single-row decode. Reading the selected K and V once per KV head requires about 50.3 MB across twelve layers. Reading them once per query head requires about twelve times that amount, before cache reuse. The trace also measured 0.64 ms for the split-K dense reductions, 0.49 ms for dense input rotation, 0.59 ms for hyper-connection normalization, and 0.49 ms for router softmax and top-k.

## Storage ceiling for a cold prompt

The packed expert trellises contain 39,007,027,200 bytes, or 36.33 GiB. A complete H2D pass at the measured 22.7 GB/s takes about 1.72 s. On the first single-pass p0 run, the engine transferred 35,868,057,600 bytes, or 0.920 passes. All 22,682 expert misses came from NVMe. Layer 0 was already resident. These counters exclude the scale arrays, slot maps and loader prewarm.

Five independent `bench-io` runs each read 6.00 GB of random expert components from the production pack at queue depth 24. Median throughput was 5.61 GB/s, with a range of 5.08 to 5.67 GB/s. All five used `O_DIRECT`. The kernel declined fixed-buffer registration on this host. At the median rate, the p0 cold reads alone take 6.39 s. That corresponds to about 961 prefill tok/s, even if all compute and H2D overlap those reads. The 2,000 tok/s target allows 3.072 s for the entire prompt. Meeting it requires at least part of the working set in RAM or VRAM at request start, or a faster storage path.

The frozen reference routes provide a second check on this estimate. Counting unique expert IDs in each layer of each prompt, and excluding the pinned first layer, gives 35.56 to 36.43 GB of distinct trellises across p0 through p4. Even a cache that fetches each of those experts exactly once still has to supply those bytes.

## Full-prompt prefill profile

After switching to one layer-major pass, Nsight traced the complete 6,144-token p0 prompt with the 14.1/22 GiB pool. The 96 residual tiles had 64 rows each. From the first embedding expansion to the last full-vocabulary download the trace spanned 20.00 s. Kernels occupied 10.35 s, GPU copies occupied 1.83 s, and the GPU had 7.82 s with neither active. All 1.59 s of expert trellis H2D fell outside GPU kernels.

| Kernel group | Calls | GPU seconds |
| --- | ---: | ---: |
| Eight-row HC, router and related projections | 23,042 | 2.951 |
| Grouped EXL3 routed projections | 9,216 | 2.380 |
| Dense EXL3 prefill matrix kernels | 29,952 | 1.894 |
| Sparse attention above the dense window | 768 | 0.849 |
| Untiled projections | 20,928 | 0.690 |
| Grouping tokens by selected expert | 4,608 | 0.325 |
| Recurrent GDN step | 3,456 | 0.267 |
| Dense-window gated attention | 384 | 0.210 |

At this revision the host downloaded 4,608 router decisions, one per layer per tile. Their cumulative CUDA API time was 10.33 s. Much of it waited for preceding kernels and overlaps the kernel column. Removing storage stalls alone could not bring this implementation to 2,000 tok/s. Its traced kernel time already allowed only 594 tok/s, before transfers.

## Router synchronization and expert grouping

At `261b76c`, all 96 tiles of a layer submit their routing decisions before one download. A second full-prompt Nsight capture counted 48 router downloads, down from 4,608. The 6,144-token prefill still transferred exactly 35,868,057,600 trellis bytes. Its 1.573 s of trellis DMA all fell outside kernel execution. The trace measured 9.384 s of kernels and 6.617 s with no kernel or copy active. Grouped routed projections took 2.398 s and dense EXL3 projections took 1.928 s. Changing where the host waits leaves both costs intact.

The device receives a slot's six Hadamard scale vectors along with its three trellises. Nsight grouped the trellis copies by their exact sizes of 512,000 and 614,400 bytes. It excluded scale vectors and slot maps from the expert-pass count. Each expert sent more than once counts again.

## Decode with every routed expert resident

After graph capture and HC fusion, Nsight recorded eight one-token forwards for a repeated short chat at the 14.1/22 GiB tier. All 3,840 requested expert slots were resident. In the first step the GPU executed kernels for 12.81 ms in a 14.97 ms interval. Copies took 0.20 ms and the GPU was idle for 1.96 ms. The other seven steps had the same token IDs as the baseline.

| First fully resident step | GPU ms | Calls |
| --- | ---: | ---: |
| Split-K dense EXL3 | 4.081 | 313 |
| Paired HC down and related projections | 1.558 | 96 |
| Grouped routed EXL3 | 1.537 | 96 |
| HC up and four-stream mixing | 1.039 | 97 |
| Other FP32-accumulating projections | 0.931 | 171 |
| HC and PLE normalization | 0.595 | 100 |
| Dense split reduction and output rotation | 0.592 | 312 |
| Router softmax and top ten | 0.473 | 48 |
| Dense input rotation | 0.462 | 313 |
| Recurrent GDN step | 0.229 | 36 |

Fixed-shape graphs replayed the 36 recurrent prefixes and the 48 MoE tails. The twelve attention prefixes still used their current position. Each of 48 router readbacks returned ten selected IDs to the host. The first step submitted 84 graphs and 337 individual kernels. Its 1.96 ms of GPU idle time bounds what eliminating idle intervals alone could recover in this trace. At 150 tokens/s the entire step has 6.67 ms, about half its measured kernel time.

Revision `19e1f30` captures all 48 layers in a single graph for each attention regime. A mapped buffer publishes the ten routed IDs per layer to the host. A GPU waiter resumes missing slots after their weights arrive. In five alternating release-process pairs with a 28-token prompt and 64 decode forwards, this first whole graph was 1.71% slower on the first chat (range 1.08% to 3.80% slower), and 1.51% faster on the repeated chats (range 1.09% to 1.97% faster), compared with the segmented graphs at `260f4fa`. Each process ran six complete requests. The repeated measurement is the median of its last five. The two schedules produced the same 65 IDs in every request. The GPU error-path test also injected a failure after graph launch and verified that later waiting layers drained.

A later development binary included the direct graph intermediates, updated expert transfers and subsequent kernel work. Each of five alternating pairs used the same binary (SHA-256 `5c81b42b0b01f8d061fe4e9b2e0626be336b14e58114c6df3ba07684fbe5562f`) at the 14.1/22 GiB tier, with either segmented or whole-layer graphs. Every pair favored whole-layer replay on both the first and repeated requests. The 64-step row repeats the workload used at `19e1f30`; the longer rows include ordinary stopping at EOS. Positive values are paired gains in decode throughput.

| Development workload | Decode forwards | First request change [min, max] | Repeat change [min, max] |
| --- | ---: | ---: | ---: |
| short | 64 | +4.52% [+1.12, +5.52] | +11.26% [+10.59, +11.46] |
| short | 128 | +3.93% [+0.38, +8.84] | +7.20% [+5.40, +8.40] |
| p0 | 125 | +7.59% [+7.00, +8.42] | +7.28% [+3.64, +7.63] |

## Overlapping prefill reads and transfers

Compacting the token-to-expert lists into occupied 16-row tiles reduced grouped EXL3 execution on p0. A later trace measured 1.162 s for 1,152 grouped launches, down from 2.398 s for 9,216 launches before compaction. Both used the same 16-row tensor-core operator, with the same slot-order weighted sum.

The NVMe worker starts the next layer's reads while the GPU consumes the current layer. It reads missing weights into a bounded pinned ring. The compute thread publishes the ready buffers to the host cache. With enough VRAM for both layer leases, a separate CUDA stream can then copy the next layer into disjoint slots. In the first p0 trace with both stages, 0.427 s of 1.966 s of trellis and scale DMA overlapped kernels. The traced prompt spent 7.737 s in kernels and 3.942 s with no kernel or copy active. The transfer stage also increased trellis traffic from 35.868 GB to 37.907 GB because it stages a whole next layer before its routes are known.

## Exposed expert transfers during decode

An eight-forward Nsight range after fresh-pool p0 prefill selected the same 3,656 resident experts and missed on 184 of 3,840 demands in all three runs below. Each run transferred 297,676,800 bytes of trellises and 3,532,800 bytes of scales. The table reports mean DMA time per executed decode step. Determining a router and fetching its missing experts still requires a host decision.

| Schedule | Scale and trellis DMA, ms | DMA outside GPU kernels, ms |
| --- | ---: | ---: |
| Original graph ordering with prewarmed tiers | 1.92 | 1.92 |
| Compute the shared expert during host resolution | 1.93 | 1.70 |
| Also compute routed hits while promoting misses | 1.92 | 1.41 |

The last schedule writes all ten expert contributions into the original per-slot scratch and combines them in the original router order. Cold p0 decode varied between runs. The evidence here establishes an overlap improvement. The public rates and their ranges appear below.

## Useful bytes per kernel at 6K

One development build with paired K/V and shared gate/up projections ran the full p0 prompt and eight decode forwards. The last forward attended at length 6,152. The following figures divide the checkpoint payload by measured GPU kernel time. For sparse attention, twelve query heads share each KV head. A selected value counts once even when several heads load it. These rates include the effects of cache reuse and exclude intermediate traffic. A DRAM hardware counter would answer a different question.

| Operator | Useful MB | Kernel ms | Useful GB/s | Fraction of 936 GB/s |
| --- | ---: | ---: | ---: | ---: |
| Dense split-K trellises | 2055.54 | 2.935 | 700.3 | 74.8% |
| LM head trellis | 476.77 | 0.546 | 873.0 | 93.3% |
| Shared gate/up and K/V trellises | 141.56 | 0.395 | 358.2 | 38.3% |
| Routed trellises | 761.86 | 1.807 | 421.6 | 45.0% |
| HC down and inject weights | 643.56 | 1.054 | 610.5 | 65.2% |
| HC up weights | 635.70 | 1.037 | 613.3 | 65.5% |
| GDN recurrent state read plus write | 226.49 | 0.230 | 985.6 | 105.3% |
| Router, PLE, GDN A/B and shared gate weights | 209.31 | 0.923 | 226.7 | 24.2% |
| Selected unique keys | 25.17 | 0.193 | 130.7 | 14.0% |
| Selected unique values | 25.17 | 1.170 | 21.5 | 2.3% |
| Pooled index keys | 4.72 | 0.041 | 115.1 | 12.3% |

Dense split-K projections read about 2.06 GB of trellises in this step. The LM head came close to the nominal bandwidth. Routed projections also decoded their codebook and reduced ten independent experts. Sparse value accumulation took 1.17 ms despite a small unique payload. It repeatedly gathers noncontiguous values and updates each feature in token order. The GDN rate includes both logical reads and writes of a state. Reuse in cache can put this payload-based rate above the nominal external-memory rate.

Reproduce the breakdown on a trace ending after eight decode forwards from p0 with `python tools/qwen4_exp_trace.py target/unit5/measured/profile-tier-p0.sqlite --decode-budget 6152`. The analyzer checks the kernel counts before assigning weights to the paired projection schedule.

The final p0 forward in the full-duplex development trace had 5,226,625,536 useful device bytes. It uploaded 63,744,000 bytes of trellises and scale-size copies. Of that DMA time, 89.8% fell outside useful kernels. The resulting ceiling for this individual step was 123.4 tok/s. It consists of 5.584 ms at 936 GB/s and 2.522 ms of exposed H2D at 22.7 GB/s. Individual steps miss on different experts. The repeated headline uses traffic divided by all executed decode steps.

## What one expert-pack pass costs

On a first p0 request, the full-duplex development build uploaded 23,897,395,200 trellis bytes during prefill. Its fixed pool had already loaded 1,845 Q3 experts at 1,843,200 bytes each and 7,623 Q2.5 experts at 1,536,000 bytes each. Those 15,109,632,000 untimed load bytes plus the timed prefill bytes equal the complete 39,007,027,200-byte pack. The timer therefore covers 0.613 pack passes while startup covers another 0.387. A full pass takes 1.718 s at 22.7 GB/s and the timed fraction needs 1.053 s of H2D capacity. Separate D2H preservation, scales and kernels also use the card during the request.

## Expert writeback traffic

In a development build with a 14.1 GiB VRAM pool and 22 GiB host pool, a complete p0 prefill uploaded 23,897,395,200 bytes of trellises. Preserving the evicted experts in RAM returned the same number of bytes. On the next eight decode forwards the engine selected the same 184 nonresident experts. One required NVMe, compared with 78 before writeback. With automatic pools the first p0 request fetched all of its decode misses from host RAM.

A standalone test copied 2 GiB per active direction through pinned buffers. Six trials alternated H2D alone, D2H alone and simultaneous copies on independent streams, then checked every destination byte. The table gives decimal GB/s per direction.

| Transfer | Median | Range |
| --- | ---: | ---: |
| H2D | 24.06 | 24.04–24.06 |
| D2H | 26.33 | 26.32–26.33 |
| Full duplex, each direction | 22.65 | 22.58–22.65 |

In the p0 timeline the compute stream and DMA streams shared the card. The 23.90 GB of D2D staging occupied 146.8 ms. Expert H2D including scales occupied 1,090.0 ms and trellis D2H occupied 1,132.3 ms. Both PCIe directions were active for 748.2 ms. D2H ran outside useful kernels for 423.7 ms. Those intervals overlap, so their sum exceeds the time writeback added to the request. The per-prompt roof uses the 22.7 GB/s measured on the expert transfer path.

The full-duplex p0 trace recorded 201 device allocations and 168 frees inside the 5.340 s prefill. The host spent 201.899 ms inside these calls, of which 14.533 ms coincided with an idle GPU. That idle interval was 0.27% of the traced prefill. Reducing allocator calls alone could recover little of the observed idle time on this schedule.

The same CUDA download API served two different payloads. The 48 route downloads each returned 245,760 bytes and occupied 4,057.688 ms of host time, including 17.182 ms with an idle GPU. The 45,324 expert-component writebacks occupied 222.233 ms of host time, including 10.257 ms with an idle GPU. The route downloads waited for preceding layer kernels. Grouping these calls by destination direction alone would attribute most of their time to the wrong operation.

## Operator experiments

The GDN recurrent kernel processed an estimated 226.49 MB of state traffic per token in 0.239 ms. Its effective bandwidth already reached the nominal device rate. Fifteen variants of the routed MUL1 grouped GEMV varied its tile width, warp count and cooperative loading. They preserved the original MMA and reduction order. The best per-shape improvements saved less than 0.03 ms when weighted across one decode step. Repacking the half-precision hyper-connection projection weights also failed to improve the common down projection. The production engine keeps the better measured kernels.

One lossless encoding tested the short-context bandwidth premise directly. For the MLP hyper-connection down matrices of layers 0, 12, 24 and 36, a block used twelve bits per weight if all 256 FP16 words could be reconstructed from their sign, upper mantissa and a shared exponent range. Other blocks retained every original bit. The packed payload and its index saved 18.3% across the four matrices. All four vectors of 320 output activations matched the uncompressed kernel bit for bit on each of six alternating CUDA-graph trials. Median time per matrix rose from 11.05 µs to 20.16 µs for the fastest packed configuration. The released engine keeps the original weights.

A CPU probe read the production n-gram table for each frozen transcript through the normal store. The whole-prompt cold p0 gather took 264 ms and the immediate repeat took 16 ms. These are operator times inside a separate process. Whole-prompt row gathering removes repeated small I/O submissions, but the remaining cold storage work comes principally from expert weights. A separate probe of cross-layer lookahead trained on each prompt's prefix and tested only its held-out suffix. About 5% of its eight proposed nonresident experts per layer were needed by the next router. Promoting all eight would consume PCIe capacity for predominantly unused weights.

An instrumented layer-major build measured the physical cost inside a public p0 request at the 14.1/22 GiB tier. From a cold row cache it gathered 43,524 distinct rows. Their 7,050,888 useful bytes required 185,122,816 aligned storage bytes. The I/O calls took 351.793 ms, the worker took 384.921 ms including unpacking and the consumer waited 313.043 ms. On the immediate repeat the worker served the same prompt entirely from RAM in 21.004 ms. Its consumer waited one microsecond. These elapsed times overlap the computation that starts before PLE.

A second deterministic replay processed each transcript in order, reserved 190 LRU slots for each of layers 1 through 47, and scored all positions after a 512-token warmup. Across 13,235,200 route selections, fetching up to two absent experts used by the preceding occurrence of the same token proposed 415,623 H2D transfers. Only 94,961 of those predictions matched the actual next routes. Requiring the same two-token history gave 92,560 correct proposals out of 374,444. An online adjacent-layer co-occurrence predictor proposed one absent expert only above a fixed confidence threshold. It reached 52,995 correct proposals out of 146,995. That candidate would issue about 78,600 more physical transfers than demand-only LRU after counting prefetches, avoided demand and eviction effects. These are exact simulated counts over frozen routes. No predictor throughput is claimed.

The PLE projection change reuses each FP16 weight across prompt rows. A separate CUDA-event probe on 64 rows measured the key projection at 3.784 ms before tiling and 1.323 ms after. The value projection took 0.940 ms and 0.111 ms. The probe compared the entire FP32 output bit for bit on each shape. The production model invokes both projections once per physical tile at the PLE layer.

The n-gram reader now owns its I/O ring and row cache on a worker thread. It starts gathering at the beginning of a prompt or as soon as a decode token is known. The PLE layer consumes the ordered result and commits the history that produced it. The public first-run p0 timings for this change overlap the variation seen on this host. The benchmark establishes exact outputs and concurrent I/O submission. It does not establish a standalone p0 throughput gain.

A layer-quota replay kept the same 9,468 VRAM slots and pinned layer zero. One policy distributed the remaining slots equally within their bit-width slabs. The other estimated each layer’s miss curve from the first 3,072 positions of each transcript, then redistributed slots in groups of four. Across the 2,114 assistant positions in the held-out halves, the equal allocation missed 73,801 times. The learned allocation missed 74,334 times. Even choosing the quotas using the held-out half itself only lowered the count to 73,312. These are route-replay counts. The engine keeps the per-layer allocation.

A separate sparse-prefill experiment batched adjacent attention scores. When their running softmax maximum stayed fixed, it skipped the exact unit rescale while preserving the order of the weighted sum. On a synthetic 256-row operator at 6K context, this lowered the six-trial median from 3.639 to 2.744 ms and reproduced every output bit. On the actual p0 prompt it slowed all five paired cold release runs. Median prefill fell from 1,209.8 to 1,185.7 tok/s, or from 20.7% to 20.3% of the H2D ceiling. Both builds transferred 23,897,395,200 trellis bytes. The engine retains the original prefill operator. Four other variants failed the full-output bit comparison on the 256-row operator and were discarded before public testing.

Fusing the small decode MoE kernels is parked. Around the grouped GEMMs each layer launches `wait_routes`, `rot_in`, the gate/up epilogue and the down combine. In the warm short-chat graph they take about 14.7 µs per layer, so removing them entirely would save at most about 0.55 ms per step. An exact fold replaced five launches with two: gate/up absorbed the rotation and the epilogue, and down absorbed the combine. Its outputs matched byte for byte at k2 5 and 6 and in both activation modes, but the folded kernels were slower in isolation. Gate/up took 24.85 µs against 24.70 µs unfolded, and down took 15.85 µs against 15.41 µs. Measured alone, the three glue kernels cost only 1.7, 2.7 and 3.1 µs. Their time is a chain of dependent L2 loads rather than launch overhead, and the folded tail still pays that chain plus a fence and an atomic counter, about 0.7 µs. Removing the shared expert from the decode graph gained 0.20 ms per step, close to the time needed to read its 178 MB, so the shared expert already overlaps the routed experts at full bandwidth and merging it into the grouped GEMM would not save time either.

## MTP speculative decode

The turboderp EXL3 checkpoint includes the MTP head: 887 MB of `mtp.*` tensors, 796 MB of them the head's 512 experts at 2.5 bits per weight. `M3TIS_QWEN4_MTP=1` loads it, and without the flag nothing is allocated. The head combines each of the trunk's four pre-collapse streams with the next token's embedding, then runs one attention block and its own MoE. The exllamav3 reference calls this per-stream combine a guess. Measured greedy acceptance confirms it: short chat accepts the first draft at 0.944 and the second at 0.817, while averaging the streams first drops those rates to 0.810 and 0.325.

`qwen4_mtp_spec` compares MTP speculative decode (`max_drafts > 0`, k from `M3TIS_QWEN4_MTP_K`) with plain greedy decode on the same prompt. The first version is eager. Each round runs the pending token and k drafts as one multi-row trunk forward. It keeps the drafts that match the trunk's greedy picks, plus the trunk's next pick. A partial accept restores the GDN states, the PLE convolution state and the n-gram history from a snapshot taken before the verify, then runs the accepted rows again. Attention KV and the index's raw keys need no snapshot, because they are stored by position and later rows overwrite rejected ones. A pooled index block is rebuilt from its four raw keys when its last row arrives.

At k = 2 the eager loop verified 2.72 tokens per round on short chat, and 81 of 94 drafts were accepted. Eager one-row forwards reproduce the decode graph bit for bit, on short chat and over the 2,048 decode positions of p0. Before the fix described below, three-row forwards did not, and the output matched plain greedy for only 92 tokens. Their teacher-forced KL against the decode graph was 0.000101 on short chat, with two flipped top-1 tokens whose KL was 0.0002 and 0.00095. Over the 2,048 sparse-attention decode positions of p0 it was 0.0609, and 176 top-1 tokens flipped. That was a real difference, not tie noise, and it explained why agent continuations diverged within 6 to 52 tokens. Against the release reference, the three-row path reached KL 0.000455 and top-1 0.984 on short chat, and an all-case NLL of 3.45256. The decode graph reaches 0.000402, 1.000 and 3.43086 on the same gate. Running the final hyper-connection site one row at a time changed nothing, so the drift came from the multi-row trunk kernels.

A layer bisect (`qwen4_mtp_spec drift p0 4096 3`) compares one three-row forward with three one-row forwards from the same state. Every row first differs at layer 0's attention hyper-connection site, by at most 1.95e-3 on values near 4.4. The differences then spread to every later trace point. Router top-k picks start to flip at layer 8, and by layer 47 the residual differs by 0.5% to 6%. Over many positions the difference also builds up in the KV cache, index keys and GDN state that the verify writes, and sparse top-512 block selection amplifies it. Restoring each chunk onto the decode trajectory (`M3TIS_QWEN4_VERIFY_FRESH=1`) cut p0 from KL 0.0609 and top-1 0.914 to KL 0.0199 and top-1 0.962. So about two thirds of the drift was state written by the verify.

A forced bisect (`drift p0 4096 3 forced`) overwrites each stage's multi-row output with the one-row results before the next stage runs, so a point differs only when its own kernels differ per row. Only the hyper-connection outputs differ: the mixed inputs and the post gates of both sites in every layer. One row uses the INT8 site kernels, and several rows dequantize the INT8 weights to FP16 and run the generic norm, down, up and mix kernels. Attention with sparse selection, GDN, the router and its top-k, the routed and shared experts, PLE and every residual apply already match the one-row path bit for bit. The dense EXL3 kernels compute each row as an independent MMA column with the same split-K.

Verify forwards (`Qwen4ExpModel::verify`) therefore run the INT8 site kernels with one grid row per input row, up to eight rows. Each row reads its own streams, partial sums and gates, and the weights load once for all rows. With one row the grid and the arithmetic are unchanged. The three-row bisect then finds no differing value in any layer. Teacher-forced through the verify path, short chat and all 2,048 p0 decode positions reach KL 0 and top-1 1.000 against the decode graph, with state carried from chunk to chunk. Speculative decode now emits exactly the plain greedy tokens: 128 of 128 on short chat and 239 of 239 over the fifteen g0 to g4 cuts. `M3TIS_QWEN4_VERIFY_EXACT=0` restores the batched FP16 sites for comparison.

Verify forwards of 2 to 8 rows replay a captured verify graph (`decode_graph/verify_graph.rs`). Each layer publishes its routed expert IDs to a mapped row, and a host thread loads any missing experts and then grants the layer, so the graph waits only on a miss. Contexts past 2,051 tokens use a second capture at `max_ctx - rows`, which gives the attention selects the full-context capacity. Routed experts run on a side branch beside the shared expert. One router weight read serves all rows. Warm 3-row verify takes 14.35 ms at 6K and 14.79 ms at 32K, 1.59x a one-row step, against 16.68 and 17.11 ms eager. The graph is exact: KL 0 against the decode graph, and spec decode emits the plain greedy tokens on short chat and g0-g4.

Switches on the MTP path:

- `M3TIS_QWEN4_MTP_K` sets the drafts per round (default 2, at most 7). A request's `max_drafts` (CLI `--max-drafts`) only switches drafting on when it is above 0. Drafting also needs `temperature` 0.
- `M3TIS_QWEN4_VERIFY_GRAPH=0` runs verify rows as eager forwards. `M3TIS_QWEN4_VERIFY_EXACT=0` and `M3TIS_QWEN4_FLASH=0` do the same with a warning, because verify graphs run only the exact per-row sites and the flash decode attention.
- `M3TIS_QWEN4_VERIFY_OVERLAP=0` runs routed experts after the shared expert, and `M3TIS_QWEN4_VERIFY_ROUTER=0` keeps one router launch per row.
- `M3TIS_QWEN4_FORCE_TOKENS` and `M3TIS_QWEN4_TRAFFIC` apply only to plain decode, not to the MTP path.

## Wider mixer tiles and greedy sampling

The engine still visits each layer once for an 8,192-row batch. Within that visit it now groups up to 256 rows for attention, recurrent and hyper-connection kernels. At `aa7612b` the first tier-plan p0 prefill increased from 671.0 to 833.1 tok/s, or from 11.5% to 14.3% of the H2D-only roof for the measured bytes. Both requests transferred 23.90 GB of expert trellises. These are single-process observations. The repeated measurements and ranges appear in the revision table. A second carry test compares full-vocabulary outputs across 64-row splits at prompt lengths 256, 455 and 520, then feeds eight more tokens through each state.

Greedy sampling now downloads one 32-bit token ID after reducing the logits on the GPU. Positive-temperature generation still downloads the complete FP32 vector. The five warm short requests in the initial comparison rose from a median of 70.3 to 73.5 tok/s (38.9% to 40.6% of the zero-miss bandwidth roof). Both sides returned the same nine IDs. The separate frozen-vocabulary check also passed at both pool sizes.

## What the original state-carry gate covers

At `aeb2022`, an independent release probe fed the first 64 p0 tokens through the complete model, then supplied token 65 and compared all 248,320 FP32 logits. The 9+55 and 32+32 splits matched one 64-row call bit for bit. The 7+57 and 63+1 splits changed every logit, with maximum absolute differences of 0.58063 and 0.23809. Those splits cross the original EXL3 dispatch boundary between the one-to-eight-row split-K kernel and the larger prefill kernel. Unit 4 separately requires eight singleton forwards to match one eight-row call from the same state, including after the first sparse position.

## Release measurements after each change

Each row includes the preceding revisions. Rates are public CLI tokens/s at the fixed 14.1/22 GiB tier. Brackets give the minimum and maximum around the median. The two 6K columns use fresh processes on agent/p0. Short decode uses the five repeated chats after the initial chat in a single process. All repetitions reset sequence state and execute all prompt tokens again. Eight decode steps supplied the last eight generated IDs in each timed request.

| Revision and change | 6K prefill | 6K decode | Short decode | Cold samples | Pack passes | Frozen logits |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `aeb2022` Baseline | 135.9 [133.8–136.3] / 49.0% | 25.3 [25.1–25.4] / 24.3% | 51.3 [50.9–51.7] / 28.3% | 5 | 12.890 | Reference |
| `76bc2bf` Group prefill tiles by layer | 204.6 [193.6–207.9] / 12.3% | 22.5 [21.8–22.9] / 23.8% | 52.1 [52.0–52.1] / 28.8% | 5 | 2.152 | Exact |
| `e18712f` Recycle compute-stream scratch | 229.1 [228.2–230.9] / 13.8% | 24.3 [24.2–24.4] / 25.8% | 60.1 [60.1–60.3] / 33.2% | 5 | 2.152 | Exact |
| `f1e0242` Use per-layer LRU and pin layer zero | 245.3 [244.3–246.2] / 12.5% | 27.4 [26.2–27.4] / 19.4% | 59.9 [59.8–60.2] / 33.1% | 5 | 1.816 | Exact |
| `3015612` Reuse a projection weight across eight rows | 269.1 [268.0–269.7] / 13.7% | 27.5 [26.6–27.5] / 19.5% | 60.0 [59.9–60.2] / 33.2% | 5 | 1.816 | Exact |
| `d5137cd` Traverse all 6,144 rows per layer | 327.0 [310.7–328.3] / 8.4% | 26.9 [24.0–27.2] / 19.2% | 60.1 [60.0–60.4] / 33.2% | 5 | 0.920 | Exact |
| `3e808a6` Parallelize the sparse attention scores and weighted sum | 323.3 [304.2–327.5] / 8.3% | 37.4 [36.2–38.2] / 26.6% | 60.0 [59.6–60.1] / 33.1% | 5 | 0.920 | Exact |
| `77dbcff` Capture recurrent prefixes and MoE tails | 326.1 [312.9–329.6] / 8.4% | 40.0 [36.9–40.5] / 28.5% | 64.3 [63.3–64.5] / 35.6% | 5 | 0.920 | Exact |
| `989c0e8` Fuse singleton HC projections and mixing | 328.0 [316.3–328.6] / 8.4% | 42.3 [41.2–43.0] / 30.1% | 71.5 [70.9–71.8] / 39.5% | 5 | 0.920 | Exact |
| `ef3e399` Tile the FP32-accumulating projections | 347.9 [343.1–349.6] / 8.9% | 42.9 [42.7–43.0] / 30.5% | 71.7 [71.4–71.9] / 39.6% | 5 | 0.920 | Exact |
| `261b76c` Download each layer’s routes together | 350.5 [338.4–353.2] / 9.0% | 40.9 [40.7–42.9] / 29.1% | 71.9 [71.8–72.0] / 39.7% | 5 | 0.920 | Exact |
| `9b0097b` Compact sixteen-row expert work items | 388.0 [377.2–388.6] / 10.0% | 42.8 [41.6–42.8] / 30.5% | 71.6 [71.1–71.8] / 39.6% | 5 | 0.920 | Exact |
| `b423f83` Read the next layer from NVMe | 485.0 [457.1–487.9] / 12.5% | 42.5 [41.6–42.6] / 30.3% | 71.8 [71.6–71.9] / 39.6% | 5 | 0.920 | Exact |
| `b19b770` Stage the next layer into its own VRAM slots | 485.4 [480.3–487.5] / 13.2% | 42.0 [39.8–42.3] / 30.0% | 71.7 [71.2–72.1] / 39.6% | 5 | 0.972 | Exact |
| `8de6686` Fill both expert tiers during load | 661.1 [642.7–664.5] / 11.3% | 40.8 [40.4–42.7] / 29.6% | 71.5 [70.5–71.7] / 39.5% | 5 | 0.613 | Exact |
| `6f0dce6` Run the shared expert during router resolution | 657.5 [367.5–661.0] / 11.3% | 41.8 [19.2–43.2] / 29.5% | 71.8 [71.5–71.8] / 39.6% | 5 | 0.613 | Exact |
| `b6d3ab7` Run the resident routes during miss transfers | 659.3 [368.0–662.9] / 11.3% | 41.8 [19.0–42.9] / 28.4% | 71.5 [71.2–71.6] / 39.5% | 5 | 0.613 | Exact |
| `5af51bc` Coalesce singleton sparse value reads | 660.9 [659.0–662.3] / 11.3% | 44.8 [43.6–47.0] / 30.5% | 70.3 [70.0–70.5] / 38.8% | 5 | 0.613 | Exact |
| `3e92e9a` Tile the two FP16-input PLE projections | 682.2 / 11.7% | 46.3 / 31.5% | 71.5 [71.4–71.7] / 39.5% | 1 | 0.613 | Exact |
| `277d900` Read n-gram rows while the first layer computes | 671.0 / 11.5% | 43.8 / 29.8% | 71.5 [71.4–71.8] / 39.5% | 1 | 0.613 | Exact |
| `aa7612b` Widen mixer tiles to 256 rows | 833.1 / 14.3% | 47.1 / 32.0% | 70.3 [70.2–70.4] / 38.9% | 1 | 0.613 | Exact |
| `bd525dd` Sample greedy outputs on the GPU | 831.8 / 14.3% | 45.1 / 30.6% | 73.5 [73.4–73.7] / 40.6% | 1 | 0.613 | Exact |
| `82b540d` Narrow the singleton split-K grid | 830.4 / 14.2% | 46.5 / 31.6% | 74.1 [74.0–74.2] / 40.9% | 1 | 0.613 | Exact |

Prefill percentages divide the observed throughput by the H2D ceiling for the trellis bytes actually transferred during that request. One pack pass is 39,007,027,200 bytes. Reducing the number of passes raises that ceiling, so prefill throughput can increase while the percentage falls. Decode percentages use the device bytes above plus miss trellises and scales at 22.7 GB/s. For each transfer schedule, an eight-step trace supplies the fraction of DMA outside GPU kernels. Rows that change only compute reuse the most recent fraction as an estimate until the next trace. Before overlap, measured p0 transfers were completely exposed. Short repeated chats had zero physical expert misses.

The frozen check compares every FP32 bit in eight complete 248,320-entry logit vectors with the release baseline. It covers the 28-token chat, the 2,059-token sparse prefix, and three further greedy forwards from each state. Each revision passed the CUDA, ignored EXL3, CLI, smoke2, unit3 and bit-exact state-carry suites.

## Reproducing the public measurements

Run these commands at the engine root. The benchmark driver uses the installed checkpoint under `~/models/Qwen3.8-Flash-Next-exl3-2.68bpw` and the frozen reference arrays under `~/.cache/m3tis/reference/qwen4_exp`. Save each binary under a distinct name before moving to the next revision. The temporary directory contains the lock, the public request results and the raw process output.

```sh
cargo build --release -p m3tis-cli
mkdir -p target/unit5
cp target/release/m3tis target/unit5/measured-bin
py=/home/riels/.venvs/exl3/bin/python
for pool in default tier; do
    "$py" tools/qwen4_exp_bench.py target/unit5/measured-bin measured cli "$pool" short --runs 6
    "$py" tools/qwen4_exp_bench.py target/unit5/measured-bin measured cli "$pool" p0 p1 p2 p3 p4
    "$py" tools/qwen4_exp_bench.py target/unit5/measured-bin measured server "$pool" short p0 p1 p2 p3 p4
done
"$py" tools/qwen4_exp_bench.py target/unit5/measured-bin measured-short profile tier p0 --profile-rows 64 --limit 2 --runs 2
"$py" tools/qwen4_exp_bench.py target/unit5/measured-bin measured-long profile tier p0 --profile-rows 6144 --limit 1
python tools/qwen4_exp_trace.py target/unit5/measured-short/profile-tier-p0.sqlite
python tools/qwen4_exp_trace.py target/unit5/measured-long/profile-tier-p0.sqlite
```

The CLI calls `forward-check qwen3.8-flash-next --max-ctx 8192 --preset exact --no-drafter --temp 0 --max-tokens 9 --tokens <frozen IDs>`. The server uses `serve` with the same model, context and preset. Its loopback client checks the tokenized HTTP prompt, completion token count, finish reason and completed-request counter. Tier-plan runs add `--vram-gib 14.1 --ram-gib 22`.

The stock public timings use unmodified `aeb2022`. To reproduce its separate physical-traffic counters, build the original release in a source archive under `target`, save its binary, then add the same counter snapshots as the diagnostic run. Applying this patch to the archive leaves the active source tree available for the optimized release. The benchmark driver enables `M3TIS_QWEN4_TRAFFIC`. Its six prompts, pool flags and output limit stay the same for both builds.

```sh
src=target/unit5/stock-src
build_dir="$PWD/target/unit5/stock-build"
mkdir -p "$src"
git archive aeb2022 | tar -x -C "$src"
cargo build --release -p m3tis-cli --manifest-path "$src/Cargo.toml" --target-dir "$build_dir"
cp "$build_dir/release/m3tis" target/unit5/stock-bin
patch -p1 -d "$src" < tools/qwen4_exp_baseline_counters.patch
cargo build --release -p m3tis-cli --manifest-path "$src/Cargo.toml" --target-dir "$build_dir"
cp "$build_dir/release/m3tis" target/unit5/stock-counters-bin
"$py" tools/qwen4_exp_bench.py target/unit5/stock-counters-bin stock-counters cli tier short p0 --runs 2 --limit 129
```

To isolate storage calls within the original 64-token gather, run the same public CLI driver against the counter build with the n-gram counter enabled. Both iterations use one process and preserve the row cache.

```sh
M3TIS_QWEN4_NGRAM_TRACE=1 "$py" - <<'PYBENCH'
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path("tools").resolve()))
from qwen4_exp_bench import cli_case

root = Path("target/unit5").resolve()
ids = np.load(Path.home() / ".cache/m3tis/reference/qwen4_exp/agent/p0/tokens.npy")[:64].tolist()
cmd = [str(root / "stock-counters-bin"), "forward-check", "qwen3.8-flash-next",
       "--preset", "exact", "--no-drafter", "--max-ctx", "8192",
       "--vram-gib", "14.1", "--ram-gib", "22"]
for run in cli_case(cmd, ids, 2, 2, 0, root / "stock-ngram-prefix.log", False):
    assert run["gen"] == [5024, 11]
PYBENCH
```

Run the correctness suites on the same card with the reference arrays and checkpoint installed. Serial test execution keeps the model instances within the card's capacity.

```sh
export RUST_TEST_THREADS=1
cargo test -p m3tis-cuda
cargo test -p m3tis-cuda exl3 -- --ignored
cargo test -p m3tis-cli
cargo test -p m3tis-models smoke2 -- --ignored
cargo test -p m3tis-models unit3 -- --ignored
cargo test -p m3tis-models unit4_state_carry_exact -- --ignored
cargo test --release -p m3tis-models frozen_logits -- --ignored
for i in 0 1 2 3 4; do
    M3TIS_QWEN4_PROMPT="$i" cargo test -p m3tis-models unit4_agent_prefill -- --ignored --nocapture
done
```

The release logit test checks the SHA-256 of every little-endian FP32 vector against the original release. Setting `M3TIS_QWEN4_LOGIT_DIR` also writes the vectors for bytewise comparison. The agent tests compare every greedy winner to the frozen reference, evaluate the original clear-margin and route gates and compare all 32 final full-vocabulary rows between layer-major and tile-major execution.

The final-tail digests come from the original engine at `aeb2022`. A test-only patch gives the stock implementation 14.1/22 GiB of expert storage and writes its last 32 complete FP32 logit vectors for each prompt. The optimized public prefill reproduced all 158,924,800 bytes in a separate source build. Use a dedicated Cargo target directory for each source archive so CUDA build artifacts match its revision.

```sh
tail_src=target/unit5/stock-tail-source
mkdir -p "$tail_src" target/unit5/stock-tail-goldens
git archive aeb2022 | tar -x -C "$tail_src"
patch -p1 -d "$tail_src" < tools/qwen4_exp_stock_tail.patch
UNIT5_STOCK_TAIL_DIR="$PWD/target/unit5/stock-tail-goldens" \
    cargo test --release --manifest-path "$tail_src/Cargo.toml" \
    --target-dir "$PWD/target/unit5/stock-tail-target" -p m3tis-models \
    unit5_export_stock_tails -- --ignored --nocapture
sha256sum target/unit5/stock-tail-goldens/p?.bin
```

The single-pass p0 measurement at `d5137cd` used 0.920 H2D passes against 12.890 at the baseline. The baseline's median 135.9 prefill tok/s across five isolated cold CLI processes was 49.0% of its H2D-only ceiling. Its median 25.3 decode tok/s was 24.3% of the combined device-memory and exposed-PCIe ceiling. The repeated short-chat baseline was 51.3 tok/s, or 28.3% of its zero-miss device-memory ceiling.

## Unit 5b

Unit 5b ran on branch `t3/qwen4-unit5b` from `53c53be`. It covers INT8 hyper-connection weights for decode, a tensor-core prefill, and a host-side study of decode after a 6K prompt. Worker B's decode kernels (flash QSA and the fused router at `16dbfd2`) are on a separate branch. The pre-gating and forced-token tables below name the build they ran on: the scratch merge of both branches or this branch alone.

Unless a row says otherwise, measurements use agent/p0 (6,144 tokens), the CLI with `--ram-gib 38` and 23.0 GiB free VRAM before load. A/B pairs ran in one session with identical generated tokens. Prefill rates are the second request in one process. The first request in a fresh process ran 2,440 to 2,480 tok/s at the end of the leg.

### Correctness budget

The reference is the exact build at `53c53be`. `qwen4_kl` dumps its top-128 log-probs and scores a candidate teacher-forced over short chat and agent p0 to p4. It reports mean KL, p99 KL, top-1 agreement and true-token NLL. INT8 weights alone already move KL to about 0.10 and top-1 to about 0.90 on the agent prompts, so KL cannot rank later precision changes there. The agent bar is therefore true-token NLL ≤ 3.4608, which is the worse one-ulp control plus 0.005.

Six kept changes alter rounding: `4f2057f`, `90947dc`, `fa95492`, `b354893`, `9770bef` and `44ee240`. Every other kept change is bit-exact on the agent p0 logits against tile-major execution and `aeb2022`. The full gate at `5b721d6` passed every step: cuda 55, cuda-exl3 3, cli-weights 29, cli-bin 30, models 25, smoke2 3, unit3 3, carry 2, the INT8 tensor-core parity test, and agent p0 to p4 with all 32 final logit rows bit-exact.

| KL suite at `5b721d6` | Positions | Mean KL | Top-1 | True-token NLL |
| --- | ---: | ---: | ---: | ---: |
| Short chat | 156 | 0.000506 (p99 0.0071, max 0.0100) | 1.0000 | — |
| Agent prefill rows | 10,268 | 0.1568 | 0.8780 | 3.3993 |
| Agent decode rows | 10,368 | 0.1950 | 0.8605 | 3.4725 |
| Agent, all | 20,636 | 0.1760 | 0.8692 | 3.4361 |

Short chat meets KL ≤ 0.005 and top-1 ≥ 99%. Agent NLL 3.4361 passes the 3.4608 bar. Agent top-1 is 0.8692, against 0.8702 for the INT8 weights alone and 0.9015 and 0.9007 for the one-ulp controls. `M3TIS_QWEN4_EXACT` and the per-feature flags in the table below restore the exact kernels.

### Decode changes

Warm short chat, tier pool (14.1/22 GiB).

| Commit | Change | Exact | 8 steps, tok/s | 64 steps, tok/s |
| --- | --- | --- | ---: | ---: |
| `4f2057f` | INT8 HC weights with the site norm fused | KL | 94.63 → 101.38 | 86.76 → 91.85 |
| `92ae5c7` | HC norm loads issued before the INT8 weights | yes | 101.38 → 106.92 | 91.85 → 96.50 |
| `5e17d90` | One launch for singleton dense projections | yes | 106.92 → 110.78 | 96.50 → 99.06 |
| `46b3a82` | Previous layer's stream apply folded into the next INT8 HC site | yes | 110.9 → 111.7 (default pool) | 105.4 → 106.7 (default pool) |

`4bb48e8` bounds both route waits. The GPU stops waiting for slots after 2 s and sets a fault word. The host stops waiting for routes after 10 s. A graph-level test covers the GPU timeout. The fault path through the full engine is not tested.

Decode kernels moved to worker B after `46b3a82`.

### Prefill changes

| Commit | Change | Exact | 6K prefill, tok/s |
| --- | --- | --- | ---: |
| `90947dc` | Tensor-core HC projections (`M3TIS_QWEN4_HC_TC`) | KL | 1,109 → 1,305 * |
| `fa95492` | Tensor-core sparse-index attention (`M3TIS_QWEN4_ATTN_TC`) | KL | 1,301 → 1,471 * |
| `66c77a0` | Packed routed experts, 32-pair items over 2,048-row runs | yes | 1,764 → 1,990 |
| `c3719c3` | Packed input rotation per 16-row tile | yes | 1,999.9 → 2,040.2 |
| `0f1c1c8` | Gate/up in passes of 256 items (returns 144 expert slots) | yes | 2,040.2 → 2,038.5 |
| `e7464a4` | Next layer staged after this layer's MoE launches | yes | 2,029.1 → 2,085.0 |
| `588d0e8` | Routed MoE over 6,144-row runs | yes | 2,081.3 → 2,149.8 |
| `2cf4e1a` | Prefill GDN with a parallel prepass and warp-local recurrence | yes | 2,151.3 → 2,253.7 |
| `b354893` | Tensor-core attention for dense prefill tiles | KL | 2,253.9 → 2,346.8 |
| `16c186f` | Smem-tiled PLE and GDN a/b projections | yes | 2,340.4 → 2,385.8 |
| `333ba29` | HC apply, norm and inject fused per tensor-core site | yes | 2,387.6 → 2,429.3 |
| `cc762c9` | Scratch pool holds idle buffers for the whole prefill | yes | 2,435.3 → 2,475.7 |
| `f1d96ab` | Route fence overlapped with shared experts (`M3TIS_QWEN4_OVERLAP`) | yes | 2,475.1 → 2,496.5 |
| `9770bef` | Tensor-core router logits (`M3TIS_QWEN4_ROUTER_TC`) | KL | 2,496.5 → 2,546.4 |
| `44ee240` | FP16 activations for the HC projections (`M3TIS_QWEN4_HC_HALF`) | KL | 2,555.1 → 2,639.6 |
| `cbdecc0` | 128-row HC down and 64-row HC up tiles | yes | 2,634.9 → 2,684.0 |
| `5b721d6` | MoE apply folded into the next HC site (`M3TIS_QWEN4_DEFER_APPLY`) | yes | 2,689.7 → 2,704.9 |

\* One run per side while the desktop kept the GPU 24 to 37% busy, with the RAM pool sized from free memory. Later rows use `--ram-gib 38` on an idle desktop.

6K prefill ends at 2,705 tok/s, 135% of the 2,000 floor. The `cc762c9` change matters beyond its own gain: each `cuMemFree` waits for every stream, including expert copies in flight, so freeing scratch inside a layer stalled the GPU. GPU idle time in the 6K profile fell from 888 ms to 81 ms with the fix.

Dropped prefill ideas, with saved patches where they exist:

- Tensor-core router and PLE projections at `fa95492`: +2.6%, but short-chat top-1 fell to 0.9872 (`target/unit5c/linear-tc.patch`). The later `9770bef` router keeps short-chat tiles under 128 rows on the exact path.
- 64-row dense tiles: 0.65 to 1.00× (`target/unit5c/dropped-pf64.patch`).
- 64-pair routed items: 4.25 ms against 3.60 ms at 2,048 rows.
- 16-bit accumulation in the routed GEMM: 3.54 ms against 3.28 ms for the exact kernel.
- Register prefetch, 16-column blocks and a two-token pipeline in the GDN step: exact, not faster.

Peak VRAM during the 6K prefill is 22,661 MiB used of 24,576 MiB, with 1,109 MiB of that on the idle desktop. That leaves 1.87 GiB free, above the 1.5 GiB reserve. The pool loads 10,398 expert VRAM slots before and after the last prefill batch, with 1.92 GiB of VRAM left after load, so the wider prefill scratch does not take decode slots.

### Follow-up: prefill expert GEMM copy (parked)

This is parked because 6K prefill already runs at 135% of its floor and decode after a 6K prompt is the M6 gap.

- A microbenchmark measures about 162 TFLOPS for FP16 `mma.m16n8k16` on this RTX 3090, with FP32 accumulation as fast as FP16 accumulation. cuBLAS reaches 126 TFLOPS on the same shapes. Earlier notes in this unit that called the dense GEMMs "near peak" used a 71 TFLOPS peak and are wrong.
- The shared EXL3 prefill kernel `dense_pf` (32×128 tiles, K step 16) reaches about 35% of that peak at 6K, and the compact routed GEMM about 33%. `dense_pf` took 594 ms of the last 6K profile.
- Plan: copy the kernel into `kernels/qwen4_exp_ops.cu`, because the shared kernel belongs to the decode owner. Use 64- or 128-row tiles and a 3-stage `cp.async` K ring. Keep each output's K order so the result stays bit-exact. Then pack the compact routed rows so tiles are full.
- Profile the current 6K prefill first to size the gain.

### Decode after a 6K prompt

An Nsight trace of the second request's 32 decode steps after p0 (`5b721d6`) gives about 30.4 expert misses per step. That is about 48 MB of trellises and scales per step. H2D copies take 2.15 ms per step at about 22 GB/s, and the graph waits 1.64 ms per step for them. Host service adds about 11 µs per waiting layer. Over 128 steps the miss rate rises to 37 per step on average, because decode keeps reaching experts that prefill evicted.

All non-layer-0 experts fit in RAM (24,064 RAM slots against 10,398 in VRAM), so every miss is a RAM-to-VRAM copy. Layer 0 holds all 512 experts. The other layers share the VRAM slots through per-layer LRU at about 210 slots each.

`9d62499` adds `M3TIS_QWEN4_ROUTE_DUMP`, which writes every layer's routed IDs. Simulations over those dumps (p0, 128 steps, 210 slots per layer, LRU at 36.84 misses per step) show that decode is capacity-bound:

| Policy or capacity | Misses per step |
| --- | ---: |
| LRU, 210 slots per layer (engine) | 36.84 |
| Best online policy found (LFU with decay and a prefill prior) | 34.13 |
| Belady (future-optimal) | 27.45 |
| LRU, 190 / 230 / 260 slots | 42.07 / 32.00 / 24.56 |
| LRU, 300 / 350 / 420 slots | 16.90 / 8.76 / 2.01 |

- Eviction policy is worth at most 7% online and 25% even with perfect knowledge of the future. Capacity dominates.
- Per-layer quotas fitted to one prompt gain at most 3.8% with oracle fitting and lose on other prompts.
- Predicting routes on the host is weak. The previous layer's routes recall 0.35 of the next layer's top 4, and the previous token's routes recall 0.19.
- p3 (58 decode steps) shows the same order: Belady 14.97, LFU 15.76, frequency-initialized 17.53. p1 and p2 end within 3 decode steps.

### Forced-token decode benchmarks

Decode after p0 measured 92.9 tok/s on worker B's branch and 83.2 tok/s on the scratch merge. Both numbers are correct for their own text. The two builds round differently, so their greedy continuations differ after a few tokens, and different text routes to different experts. Over the natural continuations, B's run missed about 26 experts per step and the merge 43 to 53.

`04ce91c` adds `M3TIS_QWEN4_FORCE_TOKENS=<file>` (little-endian i32). Each step still samples, so the timing is unchanged, but the emitted token comes from the file. All builds then decode the same text and route the same experts. With the exact build's 124-token continuation of p0 forced (`target/unit5c/p0-exact-cont.bin`):

| Build | Misses per step | Decode, tok/s |
| --- | ---: | ---: |
| B alone (`16dbfd2`) | 28.9 | 89.98 |
| Scratch merge | 30.5 | 90.19 |
| This branch alone | 30.1 | 80.22, 80.87 |

Under exact numerics on the same text, this branch's prefill changes move decode misses from 33.5 to 34.5 per step. That matches the VRAM slots they cost (10,050 to 9,890). Compare decode numbers across builds only with forced tokens.

### Pre-gating the next layer's experts

The next layer's router, applied to this layer's MoE input, predicts the next layer's routes well. Offline on p0, its top 10 overlaps the real top 10 at 0.635, and at 0.538 two layers ahead.

`e22582c` adds this to the sparse decode graph behind `M3TIS_QWEN4_PREGATE=<n>` (off by default until the miss branch, then `n=2`, see below):

1. On a side stream, each layer runs the next layer's router on its MoE input and publishes the top 10 to a hint row. The hint row has the route row's layout.
2. After servicing a layer's routes, the host copies up to `n` hinted experts that are in RAM but not in VRAM. It flushes the device map, synchronizes the service stream and sets the hint row's ready word.
3. Before routing the next layer, the GPU waits on that word with the same bounded wait as the route rows.

Staged experts enter the normal per-layer LRU. The wait happens before routing, so routes, the hit/miss split and the combine order are unchanged. The KL suite with `M3TIS_QWEN4_PREGATE=2` matches the off run in every printed digit (20,636 positions, mean KL 0.175971, top-1 0.8692, NLL 3.43609), over about 10,000 sparse decode positions.

An earlier table here measured each configuration on its own greedy continuation and showed +3.7% for `n=2`. That gain belonged to the text, not to pre-gating. With the 124 tokens forced:

| Build and config | Misses per step | Staged per step (used) | Decode, tok/s |
| --- | ---: | ---: | ---: |
| Merge, off | 30.5 | — | 90.19 |
| Merge, `n=2` | 19.2 | 30.4 (32%) | 90.04 |
| This branch, off | 30.1 | — | 80.22, 80.87 |
| This branch, `n=2` | 19.4 | 30.1 (32%) | 80.98, 81.29 |

Pre-gating removes a third of the demand misses but not their time. The GPU waits for the staged copies at the flag, and two thirds of them are never used. It stayed off by default until the miss branch.

A non-blocking version was built and measured, then not kept (`M3TIS_QWEN4_PREGATE_ASYNC`, about 190 lines). Its design is race-free by construction:

- Before each sparse launch, while no graph runs, the host evicts until each partition has free slots (48 cold, 12 hot) and uploads the map. The running graph's map never names a free slot.
- Staged copies go only into free slots. A staged expert stays unpublished until its copy lands, so no map upload can name it early, including a DMA that reads the pinned host map late.
- A layer that routes to an expert still in flight sees a miss. Its service waits for that layer's staging event and publishes the expert before the demand.
- The staged copy marks the copy stream busy, so a demand miss waits for it before it can evict the RAM source.

On this branch with forced tokens, it was slower in every setting:

| Config | Misses per step | Staged per step (used) | Decode, tok/s |
| --- | ---: | ---: | ---: |
| Off | 30.1 | — | 80.87 |
| `n=1` | 22.5 | 20.7 (33%) | 78.99 |
| `n=2` | 21.1 | 26.8 (31%) | 80.27 |
| `n=3` | 20.8 | 28.6 (29%) | 76.77 |
| `n=1`, top 3 ranks | 27.4 | 5.3 (50%) | 78.41 |
| `n=2`, top 3 ranks | 27.0 | 6.0 (50%) | 78.41 |

With little staging (`n=1`, top 3), it still loses 3%. The side branch and the per-layer hint handling cost about 0.4 ms per step, which the used copies do not repay. Unused copies also share the in-order copy stream with demand misses. Pre-gating could pay only with a cheaper side branch (for example, the next layer's router fused into this layer's router GEMV, which is worker B's code) and more precise hints.

#### Pre-gating after the miss branch

`4014623` runs each layer's miss wave on its own stream beside the hit wave. On top of it, `n=2` is faster in every paired run. The runs decode p0 with the 124 tokens forced, at several VRAM expert budgets (ms per step, first request / warm, misses per step):

| VRAM experts | Off | `n=2` |
| ---: | ---: | ---: |
| 10,398 (automatic) | 10.80 / 10.50 (30.5) | 10.50 / 10.42 (19.2) |
| 10,079 | 10.96 / 10.62 (31.8) | 10.72 / 10.45 (20.2) |
| 9,739 | 11.01 / 10.75 (33.6) | 10.76 / 10.53 (21.5) |
| 9,400 | 11.07 / 10.83 (35.3) | 10.96 / 10.63 (23.1) |
| 9,928 (32K context) | 11.51 / 11.25 (32.6) | 11.31 / 11.03 (20.8) |

One server with a shared pool ran p0, p3, short and p0 again, 64 greedy steps each. It returned the same text with and without pre-gating. Decode went from 80.9, 99.0, 81.4 and 83.0 tok/s to 83.9, 97.8, 82.0 and 90.5 tok/s. Short chat runs the dense graph, so pre-gating does not touch it: 8 and 64 steps are within 0.5%, and peak VRAM is the same. The `qwen4_kl` dumps of all six KL cases match the off run byte for byte. `n=2` is now the default. `M3TIS_QWEN4_PREGATE=0` turns it off.

### VRAM for expert slots

The load-time budget leaves 1.92 GiB free. Peak free VRAM during prefill, sampled every 50 ms:

| Prompt | Peak used | Peak free |
| --- | ---: | ---: |
| p0, 6,144 tokens | 22,661 MiB | 1.87 GiB |
| p0 + p1, 8,180 tokens | 22,877 MiB | 1.66 GiB |

An 8K prefill uses about 270 MiB of the 1.92 GiB, against the 401 MiB that the budget's batch term reserves. Prefill temporaries already return to the scratch list after prefill, which then trims to 64 MiB. Against the 1.5 GiB desktop reserve:

- Sizing the batch term from this measurement returns about 160 MiB, about 110 cold slots.
- Lending what prefill needs to the pool during decode returns about 360 MiB, about 240 slots. The pool would need slots that it gives back before each prefill.

Dense weights take 3,393 MiB (attention and GDN 1,949 MiB, hyper-connection sites and routers, and a 455 MiB EXL3 lm head). Worker B's MTP head adds 887 MB, which B counts as about 430 slots.

### Capacity estimate for 6K decode

Misses per step come from the LRU simulation over the p0 route dump, scaled to the engine's 30.5 on the merge with forced tokens. Step time is 9.26 ms plus 0.060 ms per miss. The slope is the profiled 66 µs per miss times the 0.911 unprofiled-to-profiled ratio, and the intercept fits the measured 90.19 tok/s. A 2 bpw miss moves 20% fewer bytes, so it costs 0.048 ms.

| Option | Slots per layer, MTP off / on | Misses per step, MTP off | Decode, tok/s, MTP off | Misses per token, MTP on | Miss time per token, MTP on |
| --- | ---: | ---: | ---: | ---: | ---: |
| Today | 210 / 201 | 30.5 | 90 (measured) | 32.4 | 1.94 ms |
| Batch term sized from measurement | 213 / 203 | 29.9 | 90.5 | 31.9 | 1.92 ms |
| Lend prefill VRAM to decode | 215 / 206 | 29.5 | 91 | 31.3 | 1.88 ms |
| Cold experts at 2 bpw | 254 / 245 | 21.4 | 97 | 23.2 | 1.12 ms |
| All experts at 2 bpw | 276 / 267 | 17.4 | 99 | 19.1 | 0.91 ms |
| All at 2 bpw, plus the lend | 281 / 272 | 16.7 | 99 | 18.1 | 0.87 ms |
| No misses | — | 0 | 108 | 0 | 0 |

- The profile's own intercept (9.78 ms profiled) gives 112 tok/s with no misses. Capacity alone reaches 108 to 112 tok/s after 6K, short of the 130 floor and of the 119.5 tok/s that short chat runs on B's branch.
- The MTP-on columns assume that misses per verified token depend only on capacity. Rejected drafts route experts too, which multiplies misses per accepted token by verified over accepted tokens.
- Re-encoding needs KL. The agent NLL headroom is 0.025 (3.4361 against 3.4608).

Re-encode time on this machine: exllamav3 `quantize_exl3` at K=2 takes 315 ms per 2560×640 gate or up matrix and 281 ms per 640×2560 down matrix (batches of 16, synthetic Hessians). That is 0.91 s per expert: about 5.2 hours for the 20,480 cold experts and 6.2 hours for all 24,576, at full GPU load. Calibrated Hessians need the BF16 experts (about 230 GB, not local; 354 GB free) and a calibration pass per layer. Re-quantizing the current 2.5 bpw weights without calibration avoids the download but stacks two quantization errors.

### Decode gap after this unit

With forced tokens, the merge decodes 90.2 tok/s after 6K, an 11.1 ms step against 7.69 ms for the 130 tok/s floor. Misses account for about 1.8 ms of that step. Options, largest first:

- Fewer misses through capacity: a 2 bpw pack for cold experts, about +8% if KL allows (table above).
- The 9.3 ms that remains with no misses, against 8.3 ms for short chat. The sparse graph's empty miss wave and QSA attention account for most of it (see below).
- Pre-gating, only with a cheaper side branch and more precise hints.

### Unit 5 merge

`t3/qwen4-unit5-merge` starts at `700d8de` (`m6-qwen4-exp`). It merges `t3/qwen4-unit5b` at `609216f`, then worker B's `t3/qwen4-unit5b-decode` at `8806e65`. Where both branches changed a function, the merge keeps both behaviours:

- `mix_after`: the INT8 tensor-core, fused and FP16 prefill HC paths, plus B's one-row shared residual add. The residual add only applies to one row, which never takes the fused path.
- GDN mixer: B's one-row fused projection and conv/step path. Prefill rows keep the separate projections, the small-projection kernel for 64+ rows and the prefill recurrence.
- `route`: B's fused one-row router and `route_publish`. The 128+ row tensor-core router stays on the unfused path, which now calls `softmax_topk_missing` (`softmax_topk` is that call with no map).
- Decode graph: B's split and dense publishing and the residual fold. The pre-gate side branch joins the main stream before the carry.

Full gate at `2edb2ee`: cuda 55, cuda-exl3 3, cli 29 + 31, models 25, smoke2 3, unit3 3, carry 2, the INT8 tensor-core parity test, and agent p0 to p4 with all 32 final logit rows bit-exact against tile-major and `aeb2022`. KL suite: short chat 0.000432 (top-1 1.000). Agent NLL 3.4371 (bar 3.4608), top-1 0.8699.

`qwen4_kl` top-128 dumps (short, p0) check each side against its own build. With `HC_TC`, `ATTN_TC`, `DENSE_TC`, `ROUTER_TC` and `HC_HALF` set to 0, they match `8806e65` byte for byte. With `FLASH=0` they match `609216f`. `PREGATE=2`, and `FUSED_ROUTE`, `FUSED_GDN` and `FOLD_RESIDUAL` set to 0, leave them unchanged.

Release CLI, default pool, `--ram-gib 38` except short chat. Builds alternate per measurement. 23.0 GiB is free before load and 1.92 GiB after.

| tok/s | Merge | B `8806e65` | `609216f` |
| --- | ---: | ---: | ---: |
| Short chat, 8 steps (warm mean, runs 2 to 5) | 121.85 | 121.53 | 111.80 |
| Short chat, 64 steps | 121.25 | 121.20 | 109.62 |
| 2K decode, forced prompt text (1,984 + 64), warm | 98.73 | 100.04 | 44.01 |
| 6K decode, forced, first request (misses per step) | 88.50 (30.5) | 86.66 (28.9) | 80.14 (30.1) |
| 6K decode, forced, second request | 92.72 | 93.18 | 81.93 |
| 6K prefill, second request | 2,699 | 1,343 | 2,700 |

The 6K run peaks at 22,669 MiB used, leaving 1.86 GiB.

### Where 6K decode exceeds short chat

Two Nsight traces of the merge, both forcing a repeated newline token: the warm short chat, and decode after p0. Even this token misses at 6K. The comparison uses the four 6K steps with at most one miss. Wall time per step is 8.85 ms for short chat and 9.97 ms at 6K under tracing. Without tracing, a short-chat step takes 8.27 ms. A 6K step with no misses takes an estimated 9.3 ms (11.1 ms forced, less 1.8 ms of misses).

| Extra per step at 6K | µs |
| --- | ---: |
| Empty miss wave in the sparse graph: per layer `wait_routes`, `rot_in`, gate/up, epilogue, down and combine at 1–2 µs each, × 48 | ~430 |
| Top-2048 index selection (`q4_index_2048`, one block, 11.0 µs × 12) | 132 |
| Flash split over the selected tokens (5.6 → 13.2 µs × 12) | 91 |
| Sparse-variant rope/KV write (2.3 → 5.9 µs × 12) | 43 |
| Index scores (3.4 µs × 12) | 41 |
| Router with the host row published inline (8.2 → 9.5 µs × 48) | 63 |
| Flash combine (2.4 → 4.0 µs × 12) | 19 |
| Gap before the graph's first kernel (larger sparse graph; Nsight inflates it) | 105–170 |

GDN cost does not grow with context. The candidates are skipping the miss wave when a layer has no misses (a conditional graph node on the miss mask), and a multi-block top-2048 select. Both are in worker B's kernels.

### Not verified

- The engine fault path of the bounded waits.
- Pre-gating on the tier pool. The KL dumps cover p0 to p4, and the server check covers p0 and p3.
- The non-blocking pre-gate's exactness. It was not run through the KL suite.
- The 2 bpw estimates. They need a re-encoded pack and the KL suite.

## Unit 5d: the 6K decode gap

Branch `t3/qwen4-unit5d` from `7f0b06b`. Each change keeps the logits bit-identical: agent p0 to p4 bit-exact, and the KL suite unchanged (short 0.000432, agent NLL 3.43713, top-1 0.8699). Timings decode p0 with the 124 tokens forced (`p0-exact-cont.bin`), in ms per step, first request / warm.

| Commit | Change | 8K context | 32K context (default) |
| --- | --- | ---: | ---: |
| `7f0b06b` | Merge | 11.04 / 10.75 | — |
| `4014623` | Miss wave on its own stream beside the hit wave | 10.77 / 10.56 | — |
| `333fb9d` | Radix select for one-row indexes up to 4,096 blocks | 10.80 / 10.50 | 11.51 / 11.25 |
| `5ba63f2` | Pre-gating at `n=2` by default | 10.50 / 10.42 | 11.25 / 11.03 |
| `6c906bd` | Radix select up to 8,192 blocks | 10.60 / 10.38 | 10.76 / 10.54 |

- **Miss wave.** About 27 of 48 layers have no misses at a step. A layer's empty miss wave was serial behind its hit wave. It now runs on a side stream with its own scratch and joins before the combine. CUDA conditional nodes (driver 620.73.04, CUDA 13.5) work but cost more: about 19 µs of body launch per miss layer and 3.5 µs per test. `M3TIS_QWEN4_MISS_BRANCH=0` restores the serial wave.
- **One-row select.** Four 8-bit radix passes find the 512th key, and one block scan emits the winners in ID order, the same IDs as the sorts. The kernel is chosen at capture from the largest position, so at the default 32K context every one-row select used the chunked 64-bit sort (630 µs per step after 6K) until `6c906bd`. Multi-row selects are covered by the next item. `M3TIS_QWEN4_INDEX_RADIX=0` restores the sorts (11.39 / 11.06 at 32K). The gate runs at 8K, so `QWEN4_KL_MAX_CTX=32768` reran the six KL dumps at 32K: they match byte for byte with the radix select on and off, and they match the 8K dumps.
- **Pre-gating.** See *Pre-gating after the miss branch*.
- **Multi-row select.** `7f1b61d` runs the same radix select for 2 to 4 rows (the 3-row MTP verify), one block per row. Each block offsets the scores, IDs and position to its row, so row r sees (pos + r + 1) / 4 blocks, as with the sorts. Speed phase 6a extended it to 8 rows, which covers every DFlash2 verify. Selects of more than eight rows (larger prefill tiles) still use the sorts. `M3TIS_QWEN4_INDEX_RADIX_ROWS=0` restores the sorts for 2 to 8 rows. The parity tests check 1 to 4 rows at every capacity against a stable CPU ranking, with ties, and 1 to 8 rows against the sorts from 2K to 32K. The table times one 3-row select (`index_select_bench` under nsys, scores kernel excluded); a verify step runs twelve, one per attention layer:

| Context | Live position | Sort | Radix | Per verify step |
| ---: | ---: | ---: | ---: | ---: |
| 8K | 6,143 | 11.9 µs | 5.7 µs | 143 → 68 µs |
| 32K | 6,143 | 44.1 µs | 9.4 µs | 529 → 113 µs |
| 32K | 32,000 | 205.0 µs | 15.0 µs | 2.46 → 0.18 ms |

Three rows cost the same as one (15.0 against 14.9 µs at 32K live) because each row runs in its own block. The select capacity comes from `(position + rows) / 4`, which follows the context size only in a captured graph. Today's MTP verify runs eagerly with the live position, so after 6K it takes the 8K row (143 → 68 µs) at any context size, and reaches the 8,192-block kernel only past about 16K live tokens. The 32K / 6,143 row applies once a multi-row verify graph is captured at the context size.

### Older-KV tier sizing

Measured at load (`state+kv`, which includes about 116 MiB of GDN and other fixed state):

| Context | `state+kv` | Fp16 K and V | Index planes | VRAM experts |
| ---: | ---: | ---: | ---: | ---: |
| 6,272 | 286 MiB | 147 MiB | 23 MiB | 10,430 |
| 8,192 | 338 MiB | 192 MiB | 30 MiB | 10,368 |
| 16,384 | 560 MiB | 384 MiB | 60 MiB | 10,219 |
| 32,768 | 1,004 MiB | 768 MiB | 120 MiB | 9,928 |

Each context token costs 27.75 KiB over the twelve attention layers: 24 KiB of K and V and 3.75 KiB of index planes. One expert slot is 1.52 MiB.

Sweeping the expert budget at 8K context (10,398, 10,079, 9,739 and 9,400 slots) gives the marginal value of a slot after 6K:

| Pre-gating | Misses per step per 1,000 slots | ms per step per 1,000 slots | ms per miss |
| --- | ---: | ---: | ---: |
| Off | 4.9 | 0.34 | 0.069 |
| `n=2` | 3.9 | 0.21 | 0.055 |

The 32K default holds 440 fewer slots than 8K. The fit predicts 1.7 more misses per step, and the run measures 1.6 (20.8 against 19.2).

A WHT-Q4 older tier (table under *Older KV capacity*) frees 26, 134 and 308 slots at 6K, 16K and 32K context. With `n=2` that is 0.1, 0.5 and 1.2 fewer misses per step, and 6, 29 and 66 µs per step (at most 0.6%). It also needs FP16-compatible packing, sparse attention that reads quantized rows, and a KL pass. Its use is a longer context in the same VRAM, not 6K decode speed. Larger levers for 6K decode:

- Lending the unused part of the context to the pool: at 32K context with 6K in use, 722 MiB, about 474 slots (exact, but the pool must return slots as the context grows).
- 2 bpw cold experts: about 2,000 more slots (see *Capacity estimate for 6K decode*), if KL allows.


## Unit 5f: split and pre-gate for short positions

Branch `t3/qwen4-short-split` from `13e376d`. Positions below `DENSE_LIMIT` (2,051) run the dense graph. Before this change, that graph had no hit and miss waves and no pre-gate. Now it is captured with both, as the sparse graph is. Routes and the combine order do not change. `M3TIS_QWEN4_SHORT_SPLIT=0` restores the unsplit dense graph.

Exactness: the short KL dump is byte-identical to `13e376d` (KL 0.000432, top-1 1.000). The agent KL suite is identical to `13e376d` and to Unit 5d, case by case. Over the six cases, as the gate's `klall.py` sums them: n=20,636, mean KL 0.176167, top-1 0.8699, NLL 3.43713. Serve completions (short JSON, p0 JSON, streamed chat) are byte-identical to the `c47cae4` build, which has the same engine code as `d067493`. Agent p0 to p4 match tile-major and `aeb2022` bit for bit (`unit4_agent_prefill`).

The five agent cases alone give n=20,480, top-1 0.8688, NLL 3.45482. That total leaves out the short case, so do not compare it with gates set on the six-case total.

Serve at the 32K default, 9,928 expert slots, 22,970 MiB free before load. Greedy chat, 128 tokens (256 for 6K). Tok/s, warm. *New* is the mean of five different prompts. *Repeat* is one prompt four more times. *After 6K* is three new prompts after a 6K-token prompt. *CLI* is `qwen4_exp_bench` short, 64 tokens, warm repeats at 32K.

| Mode | New | Repeat | 6K | After 6K | CLI repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SHORT_SPLIT=0` (old) | 89.1 | 97.3 | 90.8 | 93.0 | 118.1 |
| Split, `PREGATE=0` | 91.7 | 99.7 | — | — | 117.1 |
| Split, `n=2` (default) | **94.4** | **100.1** | 91.1 | **97.7** | 106.3 |
| Split, `n=3` | 93.8 | 98.8 | 89.9 | 96.9 | — |
| Split, `n=4` | 93.3 | 98.5 | 89.0 | 96.1 | — |
| `n=2`, staged at the LRU cold end | 91.0 | 97.6 | 88.1 | 94.0 | 106.1 |

Misses and cost per miss on the new prompts. The zero-miss step is 8.27 ms (CLI at 8K, warm, 0 misses):

| Mode | ms per step | Demand misses per step | Staged per step (used) | ms per miss |
| --- | ---: | ---: | ---: | ---: |
| Old | 11.23 | 35.2 | 0 | 0.084 |
| Split, no pre-gate | 10.91 | 35.2 | 0 | 0.075 |
| Split, `n=2` | 10.60 | 20.7 | 31.8 (14.3) | 0.067 per raw miss |

- **Estimate.** The 95–102 tok/s estimate assumed the sparse graph's 0.043–0.055 ms per miss. Short positions reach 0.067. New prompts land at 94.4, just under the range; repeats (100.1) and after-6K (97.7) are inside it.
- **Predictability.** At `n=2`, 1,216 short steps have about 34 raw misses per step. About half are in the next-layer hint's top ten, and `n=2` stages 87% of those (14.6 per step). Only 2.2 demand misses per step remain at hint ranks 2 to 9. About 17 per step are outside the hint. `n=3` and `n=4` stage 3 to 6 more experts per step to save about one demand miss, and are slower in every column.
- **Regression.** When the whole working set fits (the CLI repeat), pre-gate's wrong guesses evict experts that the next step needs: 3 → 9 misses per step at 32K and 0 → 6 at 8K, so 118 → 106 tok/s. The split alone costs nothing there (117.1). Staging wrong guesses at the LRU cold end (`make_cold`) recovered only 8K (110 tok/s), and it cost 3.4 tok/s on new prompts and 3 tok/s at 6K, so it was not kept. An adaptive pre-gate that turns off while the miss rate is low is a later item.
