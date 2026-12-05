# M3TiS model bundle release

Four new public releases passed GPU parity and remote verification. The existing GLM weight files match the local copy. Its README and benchmark image differ.

## Verification method

The engine source was `aeb2022a82b7fe2ea98f179b113c59e5a64c01f7`. The packaging and verification tools are in `ce16119e55fb247c8d561edbc524c3a3c22390a9`. The tests used the release build on one RTX 3090.

```bash
cargo build --release
cargo build --release -p m3tis-models --example bundle_logits
```

The following commands apply to each new bundle. Set `source` to its original checkpoint directory and `staged` to its release directory. Each run uses a fresh process, the checkpoint's tokenizer, and the family loader. The tests disable disk caches, drafters, and LoRAs. They use a 128-token context and a 1 GiB host expert pool. The Ornith tests cap the VRAM expert pool at 3 GiB so the hardware can read the pack on demand.

```bash
lock=/home/riels/.t3/worktrees/Personal/t3-de068b4e-7956246dd36de669/M3TiS/target/unit5/gpu.lock
probe=target/release/examples/bundle_logits
flock "$lock" "$probe" "$source" "$name.source.bin"
flock "$lock" "$probe" "$staged" "$name.staged.bin"
cmp "$name.source.bin" "$name.staged.bin"
```

The two raw text prompts were `The capital of France is` and `What is six times seven?`. At each of four greedy steps, the dump includes the input token IDs, every FP32 logit, and the selected token ID. The comparison covers eight full-vocabulary vectors per model. The test scope is text inference on the base weights.

For the new repos, the Hub CLI was version 2.5.0. Its resumable folder command is `hf upload`. The verifier pins the public repo revision before listing its files. It compares the exact path set and byte counts, recomputes SHA-256 for each LFS object, and recomputes the Git blob ID for each ordinary file. The verifier and upload exclude the local Hub cache and Metis download manifests.

```bash
uvx hf repos create "$repo" --repo-type model --public
uvx hf upload "$repo" "$staged" --repo-type model --exclude '.cache/*' --exclude '.m3tis-download.*'
python tools/m3tis_verify_hub.py "$repo" "$staged"
```

## Weight layouts

- **Ornith.** Both releases use the original uniform 3-bit `M3TISPK1` expert pack. The loader opens the pack for trellises and reads six FP16 scale vectors per routed expert from safetensors. It detects the codebook from the layer-zero `mul1` marker. The release shards keep the scales, marker, routers, shared experts, dense weights, and vision weights. They omit routed trellises and the unused MTP network. All retained tensors matched the original dtype, shape, and payload bytes. The 35B release retains 63,795 tensors (2,293,812,864 payload bytes). The 122B release retains 75,700 (6,841,667,224 bytes). [Model loader](../crates/m3tis-models/src/qwen35_moe.rs) · [Scale loader](../crates/m3tis-cache/src/scales.rs) · [Bundle writer](../tools/m3tis_bundle.py).
- **Qwen.** The two upstream 4.00 bpw EXL3 shards suffice for the dense model. A downloaded packed-weight cache would miss on another machine. Its filename incorporates a fingerprint over the shard device, inode, size, modification and change times, configuration, adapter identity, and packing options. A CPU probe opened two byte-identical shards with the engine. Both had SHA-256 `ed0a61cabc393cafaf29333b8c45c4c957e3803c74a10747239f5587a48bdfcb`, but the shard metadata digests were `dce57899cfd6bac4` and `b0adfe8ae9d8ac3a`. The loader can build its own cache from the distributed shards. [Fingerprint inputs](../crates/m3tis-models/src/qwen35_moe.rs) · [Filesystem identity digest](../crates/m3tis-format/src/safetensors.rs).
- **Inkling.** The loader reads the NVFP4 and MXFP8 expert tensors and scales from the main safetensors shard. The bundle also includes the original DSpark MTP weights, which the engine can load when the separate DFlash2 drafter is absent. [Inkling loader](../crates/m3tis-models/src/inkling2.rs) · [DSpark loader](../crates/m3tis-models/src/inkling2_dspark.rs).

The external drafters and Pi LoRA adapters remain in their author repos. Each model card links its catalog companions. The quick-start commands use full Hub IDs so they also work before the catalog aliases point to these releases.

## GLM-5.3-Flash

Existing public repo at commit `39a69b05c91e904b71bb1516e8e259c771d48c6e`. [CanadaApollo6/GLM-5.3-Flash-Uncensored-M3TiS-v2](https://huggingface.co/CanadaApollo6/GLM-5.3-Flash-Uncensored-M3TiS-v2/tree/39a69b05c91e904b71bb1516e8e259c771d48c6e).

The card and included license identify MIT for the Z.AI base and dealignai derivative. The remote total is **105,844,392,003 bytes** across 15 files. The pack SHA-256 is `8393d3e18e606908451586357fb225eb3a137d29dabae701bbfcf6fc486278bd`.

The existing release required a read-only file audit. All file paths, all four weight shards, the pack, and the tokenizer matched. The remote README and benchmark graphic came from a newer documentation commit. Six of seven LFS SHA-256 values matched. The graphic accounts for the seventh. No GLM inference run or upload was requested.

```bash
python tools/m3tis_verify_hub.py CanadaApollo6/GLM-5.3-Flash-Uncensored-M3TiS-v2 ~/models/GLM-5.3-Flash-Uncensored-M3TiS-v2
```

| File | Hub bytes | Local comparison |
| --- | ---: | --- |
| `.gitattributes` | 1,684 | Match |
| `LICENSE` | 1,070 | Match |
| `README.md` | 8,801 | Local copy has 8,297 bytes |
| `assets/benchmarks.png` | 287,211 | Local copy has 282,098 bytes |
| `chat_template.jinja` | 8,617 | Match |
| `config.json` | 6,257 | Match |
| `generation_config.json` | 223 | Match |
| `glm53_v2_3b2b.m3tis` | 87,518,076,928 | Match |
| `model-00001-of-00004.safetensors` | 4,831,015,488 | Match |
| `model-00002-of-00004.safetensors` | 4,822,453,096 | Match |
| `model-00003-of-00004.safetensors` | 4,752,192,176 | Match |
| `model-00004-of-00004.safetensors` | 3,892,540,848 | Match |
| `model.safetensors.index.json` | 7,581,401 | Match |
| `tokenizer.json` | 20,217,442 | Match |
| `tokenizer_config.json` | 761 | Match |

Benchmark graphic SHA-256 on the Hub is `c0c5fe1c562163d0d12e592015b7a027577ce2089f9f658cba643bccf2b294fc`. The local graphic is `74095d88048f52bd4adaadb84c1708611e9dc4d1949535fd21e22526d236af47`.

## Ornith-1.5-35B-A3B

Public at `dc6bb0d7aee4eb396ce52ba1be16fd3974be0936`. [CanadaApollo6/Ornith-1.5-35B-A3B-M3TiS-v2](https://huggingface.co/CanadaApollo6/Ornith-1.5-35B-A3B-M3TiS-v2/tree/dc6bb0d7aee4eb396ce52ba1be16fd3974be0936).

Both the base model and JRamirez-UAB quantization declare MIT. The bundle includes the MIT grant, credits, and the underlying Qwen Apache 2.0 notice. [Ornith base](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/tree/10fbf86fed7ecee4a061f8b499a618f46001cac1). [JRamirez-UAB quantization](https://huggingface.co/JRamirez-UAB/Ornith-1.5-35B-A3B-EXL3-3.00bpw-24GB/tree/c183d690d4eab471ca8ab57ca0ca42c0b6650780). [Qwen foundation](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/2508b2437e382c605eb0fc52b83f5545960f6b4a).

The source directory was `~/models/Ornith-1.5-35B-A3B-EXL3-3.00bpw-24GB`. The release directory was `~/models/.publish/Ornith-1.5-35B-A3B-M3TiS-v2`. Total download is **14,401,101,268 bytes** (13.41 GiB). Expert pack SHA-256 is `4a7406f8c9faf5625a28875afec908ee48135fe8928b2ca05481e873784703e2`.

**GPU parity passed.** All eight vectors of 248,320 FP32 logits matched byte for byte. Greedy token IDs for the two prompts were `[11751, 13, 11751, 369]` and `[271, 40087, 2942, 7840]`. The source and staged dumps are each 7,946,560 bytes with SHA-256 `d52afc97018d2d86607c27de5172599c1dfbf02d858ddbfd1d61e55e35cf8054`.

**Post-upload verification passed.** All 13 paths, sizes, and hashes matched staging, including all 3 LFS SHA-256 values.

| File | Bytes | LFS SHA-256 |
| --- | ---: | --- |
| `.gitattributes` | 1,614 | Git blob verified |
| `LICENSE` | 1,132 | Git blob verified |
| `LICENSE-Qwen` | 11,544 | Git blob verified |
| `README.md` | 2,758 | Git blob verified |
| `chat_template.jinja` | 7,536 | Git blob verified |
| `config.json` | 4,189 | Git blob verified |
| `experts.m3tis` | 12,079,599,616 | `4a7406f8c9faf5625a28875afec908ee48135fe8928b2ca05481e873784703e2` |
| `generation_config.json` | 202 | Git blob verified |
| `model-00001-of-00001.safetensors` | 2,302,119,952 | `1f48e1df068a10e5fe039df8573bf39c199282c4e19ccd389798a476780d568d` |
| `model.safetensors.index.json` | 6,527,635 | Git blob verified |
| `preprocessor_config.json` | 390 | Git blob verified |
| `tokenizer.json` | 12,807,982 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| `tokenizer_config.json` | 16,718 | Git blob verified |

## Ornith-1.5-122B

Public at `17efc75eec78d59c7c2d9a8dcbcf41d2d5711c68`. [CanadaApollo6/Ornith-1.5-122B-M3TiS-v2](https://huggingface.co/CanadaApollo6/Ornith-1.5-122B-M3TiS-v2/tree/17efc75eec78d59c7c2d9a8dcbcf41d2d5711c68).

The live base and davetha cards both declare MIT. The quantizer also identifies Mia-AiLab as the donor of the head and vision tensors. That card declares MIT. The release includes the MIT grant, credits, and the Qwen Apache 2.0 notice. [Ornith base](https://huggingface.co/ornith-ai/Ornith-1.5-122B/tree/7681ef608624e7532d8164128bcffdbdbaf1b1af). [davetha quantization](https://huggingface.co/davetha/Ornith-1.5-122B-EXL3-3bpw-mixed/tree/fd4556b9551a1b6d396c9a9e231c9ebc6685c16f). [Mia-AiLab donor](https://huggingface.co/Mia-AiLab/Ornith-1.5-122B-EXL3-EAQv1-4-bpw/tree/9c5c913b3de1eef901520d6fedaf450044ea0423). [Qwen foundation](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/tree/dc4d348443bc740c68e2d77492492c11606384d5).

The source directory was `~/models/Ornith-1.5-122B-EXL3-3bpw-mixed`. The release directory was `~/models/.publish/Ornith-1.5-122B-M3TiS-v2`. Total download is **50,358,756,397 bytes** (46.90 GiB). Expert pack SHA-256 is `286e1951e3841aefbf3d62cb816fe6275222ef8f3418116326d049a2b509b748`.

**GPU parity passed.** All eight vectors of 248,320 FP32 logits matched byte for byte. Greedy token IDs for the two prompts were `[11751, 11, 321, 279]` and `[271, 40087, 2942, 7840]`. The source and staged dumps are each 7,946,560 bytes with SHA-256 `d13642a0d6af17319c42b39a2e6011d057e163fd3022564d1e5dee9c358dba36`.

**Post-upload verification passed.** All 14 paths, sizes, and hashes matched staging, including all 4 LFS SHA-256 values.

| File | Bytes | LFS SHA-256 |
| --- | ---: | --- |
| `.gitattributes` | 1,614 | Git blob verified |
| `LICENSE` | 1,141 | Git blob verified |
| `LICENSE-Qwen` | 11,544 | Git blob verified |
| `README.md` | 2,908 | Git blob verified |
| `chat_template.jinja` | 7,593 | Git blob verified |
| `config.json` | 3,703 | Git blob verified |
| `experts.m3tis` | 43,486,547,968 | `286e1951e3841aefbf3d62cb816fe6275222ef8f3418116326d049a2b509b748` |
| `generation_config.json` | 244 | Git blob verified |
| `model-00001-of-00002.safetensors` | 4,822,832,048 | `bc85f266f7ed2d29fcc5a4ade38fe7092d6acc4285974d586a5fa68dea6e4ff7` |
| `model-00002-of-00002.safetensors` | 2,028,757,128 | `7867237b9fb3b0f24571865326e44dc91b55e5ba7f2a1fc5da44f3991f30f201` |
| `model.safetensors.index.json` | 7,765,424 | Git blob verified |
| `preprocessor_config.json` | 390 | Git blob verified |
| `tokenizer.json` | 12,807,982 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| `tokenizer_config.json` | 16,710 | Git blob verified |

## Qwen3.8-27B

Public at `565ba4a03f3f1916f3cd765eb9acda269961ba1b`. [CanadaApollo6/Qwen3.8-27B-M3TiS-v2](https://huggingface.co/CanadaApollo6/Qwen3.8-27B-M3TiS-v2/tree/565ba4a03f3f1916f3cd765eb9acda269961ba1b).

The Qwen base and the 4.00 bpw revision of the turboderp quantization declare Apache 2.0. The release includes the upstream license and copyright notice. The two published shard hashes and tokenizer hash also match that quantizer revision. [Qwen base](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0). [turboderp 4.00bpw](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/113cf7ab958054860e43fb7f3063b1af19171095).

The source directory was `~/models/Qwen3.8-27B-exl3@4.00bpw`. The release directory was `~/models/.publish/Qwen3.8-27B-M3TiS-v2`. Total download is **16,873,905,582 bytes** (15.72 GiB). The engine loads this model directly from safetensors.

**GPU parity passed.** All eight vectors of 248,320 FP32 logits matched byte for byte. Greedy token IDs for the two prompts were `[11751, 13, 198, 760]` and `[271, 40087, 2942, 7840]`. The source and staged dumps are each 7,946,560 bytes with SHA-256 `7705e2b166a23ddb741c4f393b21f818982d158fa8a8ed0edcfef0d50faf6039`.

**Post-upload verification passed.** All 12 paths, sizes, and hashes matched staging, including all 3 LFS SHA-256 values.

| File | Bytes | LFS SHA-256 |
| --- | ---: | --- |
| `.gitattributes` | 1,570 | Git blob verified |
| `LICENSE` | 11,544 | Git blob verified |
| `README.md` | 2,596 | Git blob verified |
| `chat_template.jinja` | 8,952 | Git blob verified |
| `config.json` | 4,621 | Git blob verified |
| `generation_config.json` | 202 | Git blob verified |
| `model-00001-of-00002.safetensors` | 8,471,336,006 | `b1e7fcc53a2bb211460ebb65e329cdb7a5af8bd819dcbcd89e06f0ccc041e590` |
| `model-00002-of-00002.safetensors` | 8,389,473,789 | `c6d72f51b0cd99510239b264fef37bc26c950e6843f35421ce4830d4f87f8c05` |
| `model.safetensors.index.json` | 238,664 | Git blob verified |
| `preprocessor_config.json` | 390 | Git blob verified |
| `tokenizer.json` | 12,809,320 | `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` |
| `tokenizer_config.json` | 17,928 | Git blob verified |

## Inkling-2-Mini

Public at `f0b60ed81ae4ad9458818cebeb81677256c922eb`. [CanadaApollo6/Inkling-2-Mini-M3TiS-v2](https://huggingface.co/CanadaApollo6/Inkling-2-Mini-M3TiS-v2/tree/f0b60ed81ae4ad9458818cebeb81677256c922eb).

Thinking Machines Lab provides the original mixed-precision weights under Apache 2.0. The release includes the license and credits the author. The published main shard, native MTP file, and tokenizer hashes also match the author repo. [Thinking Machines Lab checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9).

The source directory was `~/models/Inkling-2-Mini`. The release directory was `~/models/.publish/Inkling-2-Mini-M3TiS-v2`. Total download is **20,188,216,156 bytes** (18.80 GiB). The engine loads this model directly from safetensors.

**GPU parity passed.** All eight vectors of 200,058 FP32 logits matched byte for byte. Greedy token IDs for the two prompts were `[152717, 13, 68014, 4867]` and `[220, 68872, 196976, 68872]`. The source and staged dumps are each 6,402,176 bytes with SHA-256 `1e744df46d30240cadc0308c8672633a38413f3e65965b0931bd2f0ececbaacc`.

**Post-upload verification passed.** All 14 paths, sizes, and hashes matched staging, including all 3 LFS SHA-256 values.

| File | Bytes | LFS SHA-256 |
| --- | ---: | --- |
| `.gitattributes` | 1,570 | Git blob verified |
| `LICENSE` | 11,358 | Git blob verified |
| `README.md` | 2,829 | Git blob verified |
| `chat_template.jinja` | 6,868 | Git blob verified |
| `config.json` | 2,722 | Git blob verified |
| `generation_config.json` | 98 | Git blob verified |
| `hf_quant_config.json` | 67,924 | Git blob verified |
| `model-00001-of-00001.safetensors` | 19,526,019,168 | `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` |
| `model.safetensors.index.json` | 109,300 | Git blob verified |
| `mtp.safetensors` | 635,801,416 | `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2` |
| `processor_config.json` | 461 | Git blob verified |
| `special_tokens_map.json` | 529 | Git blob verified |
| `tokenizer.json` | 26,178,678 | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |
| `tokenizer_config.json` | 13,235 | Git blob verified |

## Release scope

All four requested new repos are public. The existing GLM release was checked in place. The release CLI resolved each new full Hub ID to its staged model directory via `M3TIS_MODELS_DIR`. The checks cover local model loading and remote file identity. A fresh network download through the future catalog aliases, image inference, optional companion inference, and throughput measurements were outside this run.

## Qwen3.8-Flash-Next slim bundle

Staged, not uploaded. Target repo: [CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2](https://huggingface.co/CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2), which currently mirrors the full turboderp shards at `f2ee1f709cd42000e53c993ef39422797524eebd` without a pack.

The Qwen base and the turboderp EXL3 quantization use the Qwen Community License 1.0. The bundle keeps that license and credits both. [Qwen base](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa). [turboderp 2.68bpw_h6_ng8](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/d660113325e1eba20e760a9063580139bdbdfc22).

The source directory is `~/models/Qwen3.8-Flash-Next-exl3-2.68bpw`. The release directory is `~/models/Qwen3.8-Flash-Next-M3TiS-v2-slim`. The pack and the n-gram table are hardlinks to the source files.

```bash
python3 tools/m3tis_bundle.py "$source" "$source/experts.m3tis" "$staged"
```

**Layout.** The bundle drops the 73,728 language-model routed trellises (48 layers x 512 experts x 3 projections, 39,007,027,200 bytes) that `experts.m3tis` holds. It keeps 230,380 tensors (7,364,172,700 payload bytes): the MTP layer with its own 512 routed experts, the vision tower, routers, shared experts, routed expert scales and `mul1` markers. A CPU comparison read every kept tensor from both directories. All dtypes, shapes and payload bytes matched. The loader change in `qwen4_exp.rs` derives the trellis length from the pack instead of requiring the safetensors tensor. [Model loader](../crates/m3tis-models/src/qwen4_exp.rs) · [Bundle writer](../tools/m3tis_bundle.py).

**Pack identity.** Without the trellises, nothing in the shards ties the pack to the scales, so a pack with the same geometry but other widths or bytes would load and produce wrong logits. For `qwen4_exp` only, `m3tis_bundle.py` checks before writing that the pack holds every trellis it drops: same layer, expert, projection, byte length and k2, and by default the same bytes (`--no-verify-bytes` skips the byte comparison). GLM packs requantize cold experts by design and skip this check. The index metadata records `m3tis_pack_bytes`, `m3tis_pack_layers`, `m3tis_pack_experts`, `m3tis_pack_k2` (one width per pack component: 61,440 at k2=5 and 12,288 at k2=6) and `m3tis_pack_sample_sha256`, a SHA-256 of the first 4 KiB of every 256th component (288 samples). Before any weights upload, the loader checks the pack geometry and, when the routed trellises are absent, these keys and the sampled digest. It also refuses safetensors files the index does not list, other than `ngram_embedding.safetensors`. The whole check takes 0.17-0.23 s on the full and slim directories. On hardlinked copies of the staged directory with a tampered index, the probe stopped within 0.9 s in each case: no `m3tis_pack_k2`, one flipped width, `m3tis_pack_k2` as a string, a zeroed digest, a stray full shard, and a stray shard listed in the index (partial trellises). Re-staging changed only the index; both shards stayed byte-identical.

**GPU parity passed.** The probe loads each directory at the serve defaults: 32,768-token context, 8,192-row prefill and decode graphs. It generates 64 greedy tokens from a 30-token chat prompt, then replays prompt and output teacher forced. The dump holds 94 vectors of 248,320 FP32 logits. Both dumps are 93,369,456 bytes with SHA-256 `74280c724608e9b43aed2037745ae619a02a3e5a73c9b0f303d3d8a67ab0b9c4`. The first-step logit FNV-1a hash is `b39f5c7ad138a006` in both. A second pair with `M3TIS_QWEN4_MTP=1` loads the MTP layer from each directory and produces the same bytes.

```bash
lock=/home/riels/.t3/worktrees/Personal/t3-de068b4e-7956246dd36de669/M3TiS/target/unit5/gpu.lock
probe=target/release/examples/qwen4_bundle_logits
flock "$lock" timeout 600 "$probe" "$source" full.bin
flock "$lock" timeout 600 "$probe" "$staged" slim.bin
cmp full.bin slim.bin
```

`m3tis serve` on the staged directory loaded in 17.0 s and answered a 48-token chat request at 84.3 tok/s decode. It printed no pack build line.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `.gitattributes` | 1,740 | `96b9b3291e92a9534dfd7f8ed9170c6679aba6a455e19ba374d00be8bf655ae3` (the mirror's file plus `*.m3tis filter=lfs diff=lfs merge=lfs -text`) |
| `LICENSE` | 3,235 | |
| `README.md` | 3,410 | |
| `chat_template.jinja` | 8,952 | |
| `config.json` | 5,081 | |
| `experts.m3tis` | 39,008,604,160 | `83254d8666b1c1fe939c3e8da26f2d8e02287f8cdfe495c318b26abe791ff5d1` |
| `generation_config.json` | 202 | |
| `model-00001-of-00002.safetensors` | 4,842,093,264 | `1a5ff7608ac2bd382fa84e7d118d24da446ed1cebe9bf6afec47aca43fc74969` |
| `model-00002-of-00002.safetensors` | 2,551,938,204 | `c015c522cced07fc28bd4f06801090277c10c62e510c3c24d9e5ba5989023b78` |
| `model.safetensors.index.json` | 24,328,446 | `891f4ebdce147e295e25892dbcb2b9d5f33d9fee37fb88a42c7811980628f3ef` |
| `ngram_embedding.safetensors` | 51,840,275,600 | `4d3171dd6b3018264ef6cad71996c40023dd920fb91060a5f925faaa133f95cb` (same object as the mirror) |
| `preprocessor_config.json` | 390 | |
| `tokenizer.json` | 12,809,320 | `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` (same object as the mirror) |
| `tokenizer_config.json` | 17,928 | |
| `video_preprocessor_config.json` | 385 | |

Total download is **98,280,088,577 bytes** (91.53 GiB) plus `.gitattributes`. The full mirror is 98,404,817,301 bytes on the same basis and has no pack.
