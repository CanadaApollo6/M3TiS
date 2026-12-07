#!/usr/bin/env python3
"""
Build a self-contained M3TiS checkpoint bundle from an EXL3 safetensors checkpoint
and a packed `.m3tis` routed-expert container.

For Qwen3.5 MoE, retain the vision tower, router, expert scales, and codebook marker.
The supplied pack contains the routed trellises. The separate MTP network is unused.

For Qwen3.8-Flash-Next (`qwen4_exp`), drop only the language-model routed trellises. Keep the
MTP layer with its own routed experts, the vision tower, routers, shared experts, routed
expert scales and `mul1` markers. Hardlink the pack and the PLE n-gram table
(`ngram_embedding.safetensors`) into the bundle unchanged.

For Inkling-2, drop only the routed trellises under `model.llm.layers.*`. Keep the
dense and vision weights, expert scales and codebook markers, and DSpark weights
in their standalone `mtp.safetensors` file.

For GLM, strips redundant routed expert `.trellis` weights (already stored in the `.m3tis` file),
unused MTP layer (`layers.45.*`), and vision weights (`model.visual.*`), keeping only:
  - Non-routed language model weights for layers 0..44 (`embed_tokens`, `norm`, `lm_head`,
    hyper-connections, KDA/MLA attention + DSA indexers, dense FFNs, routers, shared experts)
  - EXL3 Hadamard scale vectors (`suh` / `svh`) for all 12,096 routed experts
  - Tokenizer, chat template, generation config, updated `config.json`, `LICENSE`, and `.m3tis` pack

Result for GLM-5.3-Flash + v2 mixed 3b/2b pack: ~98.5 GiB total (~17.0 GiB shards + ~81.5 GiB pack)
instead of ~223 GiB when keeping both full safetensors and the pack separately.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import time
from pathlib import Path


def read_st_header(path: Path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(hdr_len))
    return meta, 8 + hdr_len


def should_keep_tensor(name: str, num_layers: int) -> bool:
    if name in (
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    ):
        return True
    prefix = "model.language_model.layers."
    if not name.startswith(prefix):
        return False
    rest = name[len(prefix):]
    dot = rest.find(".")
    if dot <= 0:
        return False
    try:
        layer_idx = int(rest[:dot])
    except ValueError:
        return False
    if layer_idx >= num_layers:
        return False
    if ".mlp.experts." in name:
        return name.endswith(".suh") or name.endswith(".svh")
    return True


def keep_qwen_moe_tensor(name: str) -> bool:
    if name.startswith("mtp."):
        return False
    if ".mlp.experts." not in name:
        return True
    # Qwen35MoeConfig detects the routed codebook from this one marker.
    return name.endswith((".suh", ".svh", ".layers.0.mlp.experts.0.gate_proj.mul1"))


def keep_qwen4_tensor(name: str) -> bool:
    # The pack holds exactly the 48 x 512 language-model routed trellises. MTP experts are not in it.
    return not (
        name.startswith("model.language_model.layers.")
        and ".mlp.experts." in name
        and name.endswith(".trellis")
    )


# Hardlinked whole into qwen4_exp bundles; the loader reads it by this name.
QWEN4_NGRAM = "ngram_embedding.safetensors"
INKLING_MTP = "mtp.safetensors"


def link_or_copy(src: Path, dst: Path, copy: bool):
    if dst.exists():
        dst.unlink()
    if copy:
        print(f"Copying {src.name}...", flush=True)
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
        print(f"Hardlinked {src} -> {dst}")
    except OSError:
        print(f"Cross-device link unavailable; copying {src.name}...", flush=True)
        shutil.copy2(src, dst)


ROUTED_TRELLIS = re.compile(
    r"model\.(?:language_model\.|llm\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.trellis"
)
PROJ_INDEX = {"gate": 0, "up": 1, "down": 2}


def read_pack(path: Path):
    """Return (layers, experts, [(offset, len, k2) x 3 per expert in pack order]) for M3TISPK1/2/3."""
    with open(path, "rb") as f:
        hdr = f.read(4096)
        magic = hdr[:8]
        if magic == b"M3TISPK1":
            _, n_layers, n_experts, *rest = struct.unpack_from("<8sIIQQQQQQ", hdr, 0)
            strides, lens = rest[:3], rest[3:]
            entries = []
            off = 4096
            for _ in range(n_layers * n_experts):
                comps = []
                for j in range(3):
                    # tools/m3tis_pack.py writes PK1 only for uniform 3-bit trellises (k2 = 6).
                    comps.append((off, lens[j], 6))
                    off += strides[j]
                entries.append(comps)
            return n_layers, n_experts, entries
        if magic not in (b"M3TISPK2", b"M3TISPK3"):
            raise SystemExit(f"{path} is not an M3TiS expert pack (magic {magic!r})")
        _, n_layers, n_experts, toc_off, toc_bytes = struct.unpack_from("<8sIIQQ", hdr, 0)
        if toc_bytes != n_layers * n_experts * 64:
            raise SystemExit(f"{path}: TOC holds {toc_bytes} bytes for {n_layers} x {n_experts} experts")
        f.seek(toc_off)
        toc = f.read(toc_bytes)
    entries = []
    for i in range(n_layers * n_experts):
        r = struct.unpack_from("<QQQIIIIIIIBBB", toc, i * 64)
        widths = r[10:13]
        k2 = widths if magic == b"M3TISPK3" else tuple(w * 2 for w in widths)
        entries.append([(r[j], r[3 + j], k2[j]) for j in range(3)])
    return n_layers, n_experts, entries


# Sampled pack content digest for qwen4_exp bundles: SHA-256 over the first SAMPLE_BYTES of every
# SAMPLE_STRIDE-th component in pack order (288 x 4 KiB for Flash-Next). The loader recomputes it.
SAMPLE_STRIDE = 256
SAMPLE_BYTES = 4096


def pack_sample_sha256(pack: Path, entries) -> str:
    h = hashlib.sha256()
    comps = [c for comps in entries for c in comps]
    with open(pack, "rb") as f:
        for off, nbytes, _ in comps[::SAMPLE_STRIDE]:
            f.seek(off)
            h.update(f.read(min(nbytes, SAMPLE_BYTES)))
    return h.hexdigest()


def check_pack(pack: Path, dropped: dict, verify_bytes: bool):
    """Fail unless `pack` holds exactly the dropped routed trellises, with matching lengths and widths.

    Flash-Next and Inkling-2 packs regroup the checkpoint trellises byte for byte.
    GLM packs requantize cold experts to other widths by design, so they cannot pass this check.
    `dropped` maps (layer, expert, projection index) to (k2, nbytes, shard path, absolute offset).
    Returns the index metadata that ties the bundle to this pack.
    """
    n_layers, n_experts, entries = read_pack(pack)
    moe_layers = sorted({k[0] for k in dropped})
    if len(moe_layers) != n_layers or len(dropped) != n_layers * n_experts * 3:
        raise SystemExit(
            f"{pack} holds {n_layers} x {n_experts} experts, but the bundle drops "
            f"{len(dropped)} routed trellises in {len(moe_layers)} layers"
        )
    widths = []
    for key, comps in enumerate(entries):
        layer, expert = moe_layers[key // n_experts], key % n_experts
        for j, (off, nbytes, k2) in enumerate(comps):
            want = dropped.get((layer, expert, j))
            if want is None:
                raise SystemExit(f"{pack}: no dropped trellis for layer {layer} expert {expert} projection {j}")
            if (want[0], want[1]) != (k2, nbytes):
                raise SystemExit(
                    f"{pack}: layer {layer} expert {expert} projection {j} has k2={k2}, {nbytes} bytes; "
                    f"the checkpoint trellis has k2={want[0]}, {want[1]} bytes"
                )
            widths.append(k2)
    print(f"Pack check: {pack.name} holds all {len(dropped)} dropped trellises (lengths and k2 match)", flush=True)
    if verify_bytes:
        fds = {}
        try:
            with open(pack, "rb") as pf:
                for key, comps in enumerate(entries):
                    layer, expert = moe_layers[key // n_experts], key % n_experts
                    for j, (off, nbytes, _) in enumerate(comps):
                        _, _, sp, src_off = dropped[(layer, expert, j)]
                        sf = fds.get(sp) or fds.setdefault(sp, open(sp, "rb"))
                        sf.seek(src_off)
                        pf.seek(off)
                        if sf.read(nbytes) != pf.read(nbytes):
                            raise SystemExit(f"{pack}: layer {layer} expert {expert} projection {j} bytes differ")
        finally:
            for sf in fds.values():
                sf.close()
        print("Pack check: every dropped trellis matches the pack byte for byte", flush=True)
    return {
        # The Flash-Next loader checks these fields against the bundled pack.
        "m3tis_pack_layers": n_layers,
        "m3tis_pack_experts": n_experts,
        "m3tis_pack_k2": widths,
        "m3tis_pack_sample_stride": SAMPLE_STRIDE,
        "m3tis_pack_sample_bytes": SAMPLE_BYTES,
        "m3tis_pack_sample_sha256": pack_sample_sha256(pack, entries),
    }


def write_shard(out_path: Path, items: list, src_fds: dict):
    header = {"__metadata__": {"format": "pt", "bundled_by": "m3tis_bundle.py"}}
    offset = 0
    for name, dtype, shape, _, _, nbytes in items:
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    buf_size = 16 * 1024 * 1024
    with open(out_path, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        for _, _, _, sp, src_off, nbytes in items:
            sf = src_fds.get(sp)
            if sf is None:
                sf = open(sp, "rb")
                src_fds[sp] = sf
            sf.seek(src_off)
            rem = nbytes
            while rem > 0:
                chunk = sf.read(min(rem, buf_size))
                if not chunk:
                    raise SystemExit(f"Unexpected EOF reading {sp}")
                out_f.write(chunk)
                rem -= len(chunk)


def main():
    ap = argparse.ArgumentParser(description="Build a self-contained M3TiS checkpoint bundle.")
    ap.add_argument("checkpoint_dir", type=Path, help="Source EXL3 safetensors checkpoint directory")
    ap.add_argument("pack_file", type=Path, help="Packed .m3tis routed-expert container")
    ap.add_argument("output_dir", type=Path, help="Destination bundle directory")
    ap.add_argument("--max-shard-gib", type=float, default=4.5, help="Max safetensors shard size in GiB")
    ap.add_argument("--copy-pack", action="store_true", help="Copy the pack and standalone weights instead of hardlinking")
    ap.add_argument(
        "--no-verify-bytes",
        dest="verify_bytes",
        action="store_false",
        help="Flash-Next and Inkling-2: skip the byte-for-byte trellis comparison",
    )
    args = ap.parse_args()

    ckpt = args.checkpoint_dir.resolve()
    pack = args.pack_file.resolve()
    out_dir = args.output_dir.resolve()

    if not ckpt.is_dir():
        raise SystemExit(f"Missing checkpoint_dir: {ckpt}")
    if not pack.is_file():
        raise SystemExit(f"Missing pack_file: {pack}")

    cfg = json.loads((ckpt / "config.json").read_text())
    text_cfg = cfg.get("text_config", cfg)
    num_layers = int(text_cfg.get("num_hidden_layers", 45))
    hidden_size = int(text_cfg.get("hidden_size", 0))
    inter_size = int(text_cfg.get("intermediate_size", 0))

    qwen_moe = cfg.get("model_type") == "qwen3_5_moe"
    qwen4 = cfg.get("model_type") in ("qwen4_exp", "qwen4_moe")
    inkling = any(c.get("model_type") in ("inkling2", "inkling2_text") for c in (cfg, text_cfg))
    if (qwen_moe or qwen4 or inkling) and out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("Use a new or empty MoE bundle directory")
    if inkling and (hidden_size <= 0 or inter_size <= 0 or hidden_size % 16 != 0 or inter_size % 16 != 0):
        raise SystemExit(
            f"Invalid Inkling-2 config dimensions: hidden_size={hidden_size}, intermediate_size={inter_size}"
        )
    if qwen4 and not (ckpt / QWEN4_NGRAM).is_file():
        raise SystemExit(f"Missing {QWEN4_NGRAM} in {ckpt}")

    kept = []
    dropped = {}
    skipped_bytes = 0
    skipped_count = 0
    for sp in sorted(ckpt.glob("*.safetensors")):
        if (qwen4 and sp.name == QWEN4_NGRAM) or (inkling and sp.name == INKLING_MTP):
            continue
        meta, data_off = read_st_header(sp)
        for name, info in meta.items():
            if name == "__metadata__":
                continue
            b, e = info["data_offsets"]
            nbytes = e - b
            routed = ROUTED_TRELLIS.fullmatch(name)
            if qwen4:
                keep = keep_qwen4_tensor(name)
            elif inkling:
                keep = not (name.startswith("model.llm.layers.") and routed)
            elif qwen_moe:
                keep = keep_qwen_moe_tensor(name)
            else:
                keep = should_keep_tensor(name, num_layers)
            if keep:
                kept.append((name, info["dtype"], info["shape"], sp, data_off + b, nbytes))
            else:
                skipped_bytes += nbytes
                skipped_count += 1
                if routed and (inkling or (qwen4 and int(routed.group(1)) < num_layers)):
                    proj_name = routed.group(3)
                    shape = info["shape"]
                    if inkling:
                        k_dim, n_dim = (inter_size, hidden_size) if proj_name == "down" else (hidden_size, inter_size)
                        if (
                            info["dtype"] != "I16"
                            or len(shape) != 3
                            or shape[0] != k_dim // 16
                            or shape[1] != n_dim // 16
                            or shape[2] <= 0
                            or shape[2] % 8 != 0
                            or nbytes != shape[0] * shape[1] * shape[2] * 2
                        ):
                            raise SystemExit(
                                f"Invalid Inkling-2 routed trellis {name}: dtype={info['dtype']} shape={shape} "
                                f"nbytes={nbytes} (expected I16 [{k_dim // 16}, {n_dim // 16}, k2*8])"
                            )
                    key = (int(routed.group(1)), int(routed.group(2)), PROJ_INDEX[proj_name])
                    dropped[key] = (shape[2] // 8, nbytes, sp, data_off + b)

    # The pack replaces the dropped trellises: check it before writing anything.
    pack_identity = check_pack(pack, dropped, args.verify_bytes) if qwen4 or inkling else {}

    kept.sort(key=lambda x: x[0])
    total_kept_bytes = sum(x[5] for x in kept)
    print(
        f"Keeping {len(kept)} tensors ({total_kept_bytes / (1 << 30):.2f} GiB) | "
        f"Skipping {skipped_count} tensors ({skipped_bytes / (1 << 30):.2f} GiB)"
    )

    max_shard_bytes = int(args.max_shard_gib * (1 << 30))
    shards = []
    cur = []
    cur_bytes = 0
    for item in kept:
        if cur and cur_bytes + item[5] > max_shard_bytes:
            shards.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(item)
        cur_bytes += item[5]
    if cur:
        shards.append(cur)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    src_fds = {}
    weight_map = {}
    try:
        n_shards = len(shards)
        for idx, items in enumerate(shards, 1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            out_path = out_dir / fname
            s_bytes = sum(x[5] for x in items)
            print(f"Writing {fname} ({len(items)} tensors, {s_bytes / (1 << 30):.2f} GiB)...", flush=True)
            write_shard(out_path, items, src_fds)
            for item in items:
                weight_map[item[0]] = fname
    finally:
        for sf in src_fds.values():
            sf.close()

    index_obj = {
        "metadata": {
            "total_size": total_kept_bytes,
            "m3tis_pack_file": pack.name,
            "m3tis_pack_bytes": pack.stat().st_size,
            **pack_identity,
        },
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n"
    )

    if qwen_moe or qwen4 or inkling:
        shutil.copy2(ckpt / "config.json", out_dir / "config.json")
    else:
        # Write clean config.json with updated M3TiS quantization metadata
        qcfg = cfg.get("quantization_config", {})
        qcfg.pop("grafted_by", None)
        qcfg.update(
            {
                "quant_method": "exl3",
                "format": "m3tis-v2",
                "pack_file": pack.name,
                "hot_bits": 3,
                "cold_bits": 2,
                "codebook": "mcg",
                "scope": "glm53_routed_experts_only",
                "non_routed_dtype_policy": "source_native_bf16",
            }
        )
        cfg["quantization_config"] = qcfg
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    aux_files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "LICENSE",
    ]
    if qwen_moe or qwen4 or inkling:
        aux_files.append("preprocessor_config.json")
    if qwen4 or inkling:
        aux_files.append("video_preprocessor_config.json")
    if inkling:
        aux_files.extend(["processor_config.json", "special_tokens_map.json"])
    for fname in aux_files:
        src_f = ckpt / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)

    link_or_copy(pack, out_dir / pack.name, args.copy_pack)
    extra_name = None
    if qwen4:
        extra_name = QWEN4_NGRAM
    elif inkling and (ckpt / INKLING_MTP).is_file():
        extra_name = INKLING_MTP
    extra = 0
    if extra_name is not None:
        extra_path = ckpt / extra_name
        link_or_copy(extra_path, out_dir / extra_name, args.copy_pack)
        extra = extra_path.stat().st_size

    dt = time.monotonic() - t0
    total_bundle = total_kept_bytes + pack.stat().st_size + extra
    print(
        f"DONE in {dt:.1f}s | Bundle: {out_dir} | "
        f"Safetensors: {total_kept_bytes / (1 << 30):.2f} GiB ({len(shards)} shards) + "
        f"Pack: {pack.stat().st_size / (1 << 30):.2f} GiB"
        + (f" + {extra_name}: {extra / (1 << 30):.2f} GiB" if extra_name else "")
        + f" = {total_bundle / (1 << 30):.2f} GiB total"
    )


if __name__ == "__main__":
    main()
