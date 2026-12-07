#!/usr/bin/env python3
"""
Pack EXL3 routed-expert trellises into a single 4K-aligned .m3tis container
for zero-copy O_DIRECT io_uring DMA directly into CUDA pinned Host RAM.

Supports GLM-5.3-Flash, Qwen MoE, and Inkling-2 EXL3 checkpoints. Uniform 3-bit
trellises use M3TISPK1, mixed whole-bit widths use M3TISPK2, and half-bit
widths use M3TISPK3.
"""
import json
import os
import struct
import sys
import time
from pathlib import Path


def align4k(n: int) -> int:
    return (n + 4095) & ~4095


def read_st_header(path: Path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(hdr_len))
    return meta, 8 + hdr_len


def main():
    args = [a for a in sys.argv[1:] if a != "--v2"]
    force_v2 = "--v2" in sys.argv[1:]
    if len(args) < 2:
        print("usage: m3tis_pack.py <checkpoint_dir> <output.m3tis> [--v2]", file=sys.stderr)
        sys.exit(2)
    ckpt = Path(args[0])
    out_path = Path(args[1])

    cfg = json.loads((ckpt / "config.json").read_text())
    text_cfg = cfg.get("text_config", cfg)
    n_layers = int(text_cfg["num_hidden_layers"])
    n_experts = int(text_cfg.get("n_routed_experts", text_cfg.get("num_experts", 256)))

    shards = sorted(ckpt.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"No .safetensors shards found in {ckpt}")

    tensor_loc = {}
    detected_prefix = None
    for sp in shards:
        meta, data_off = read_st_header(sp)
        for name, info in meta.items():
            if name == "__metadata__":
                continue
            if not (name.endswith(".trellis") and ".mlp.experts." in name):
                continue
            if name.startswith("model.language_model.layers."):
                detected_prefix = "model.language_model."
            elif name.startswith("model.llm.layers."):
                detected_prefix = "model.llm."
            elif name.startswith("model.layers."):
                detected_prefix = "model."
            else:
                continue
            b, e = info["data_offsets"]
            shape = info["shape"]
            if len(shape) != 3 or shape[2] % 8 or not 16 <= shape[2] <= 128:
                raise SystemExit(f"Invalid EXL3 trellis shape for {name}: {shape}")
            k2 = shape[2] // 8
            tensor_loc[name] = (sp, data_off + b, e - b, k2)

    if detected_prefix is None:
        raise SystemExit(f"No routed expert .trellis tensors found in {ckpt}")

    moe_layers = [
        li
        for li in range(n_layers)
        if f"{detected_prefix}layers.{li}.mlp.experts.0.gate_proj.trellis" in tensor_loc
    ]
    if not moe_layers:
        raise SystemExit("No MoE layers detected")

    projs = ("gate_proj", "up_proj", "down_proj")
    max_lens = [0, 0, 0]
    min_lens = [1 << 62, 1 << 62, 1 << 62]
    widths = set()
    for li in moe_layers:
        for e in range(n_experts):
            for pi, proj in enumerate(projs):
                name = f"{detected_prefix}layers.{li}.mlp.experts.{e}.{proj}.trellis"
                if name not in tensor_loc:
                    raise SystemExit(f"Missing tensor: {name}")
                _, _, nbytes, k2 = tensor_loc[name]
                if nbytes > max_lens[pi]:
                    max_lens[pi] = nbytes
                if nbytes < min_lens[pi]:
                    min_lens[pi] = nbytes
                widths.add(k2)

    uniform = (max_lens == min_lens) and (widths == {6}) and (not force_v2)
    max_strides = [align4k(x) for x in max_lens]
    total_exp = len(moe_layers) * n_experts
    half_bit = any(k2 % 2 for k2 in widths)
    indexed_magic = b"M3TISPK3" if half_bit else b"M3TISPK2"
    fmt_tag = "M3TISPK1 (uniform)" if uniform else indexed_magic.decode()
    print(
        f"Checkpoint: {len(moe_layers)} MoE layers ({moe_layers[0]}..{moe_layers[-1]}) "
        f"x {n_experts} experts = {total_exp} total | k2={sorted(widths)} | format={fmt_tag}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    out_path.touch()
    os.system(f"chattr +C '{out_path}' 2>/dev/null || true")

    t0 = time.monotonic()
    fds = {}
    try:
        written = 0
        with open(out_path, "r+b", buffering=0) as out_f:
            if uniform:
                total_bytes = 4096 + total_exp * sum(max_strides)
                print(
                    f"Trellis lengths: {max_lens} | 4K strides: {max_strides} | "
                    f"pack size: {total_bytes / (1<<30):.2f} GiB"
                )
                hdr = bytearray(4096)
                struct.pack_into(
                    "<8sIIQQQQQQ",
                    hdr,
                    0,
                    b"M3TISPK1",
                    len(moe_layers),
                    n_experts,
                    max_strides[0],
                    max_strides[1],
                    max_strides[2],
                    max_lens[0],
                    max_lens[1],
                    max_lens[2],
                )
                out_f.write(hdr)
                written += 4096
                pads = [bytes(max_strides[i] - max_lens[i]) for i in range(3)]
                for li_idx, li in enumerate(moe_layers):
                    for e in range(n_experts):
                        for pi, proj in enumerate(projs):
                            name = f"{detected_prefix}layers.{li}.mlp.experts.{e}.{proj}.trellis"
                            sp, off, nbytes, _ = tensor_loc[name]
                            sf = fds.get(sp)
                            if sf is None:
                                sf = open(sp, "rb")
                                fds[sp] = sf
                            sf.seek(off)
                            buf = sf.read(nbytes)
                            if len(buf) != nbytes:
                                raise SystemExit(f"Short read on {name}")
                            out_f.write(buf)
                            if pads[pi]:
                                out_f.write(pads[pi])
                            written += max_strides[pi]
                    if (li_idx + 1) % 6 == 0 or li_idx + 1 == len(moe_layers):
                        dt = time.monotonic() - t0
                        gb = written / 1e9
                        print(
                            f"  layer {li_idx+1}/{len(moe_layers)} | {gb:.1f} GB written in {dt:.1f}s "
                            f"({gb/max(dt,1e-6):.2f} GB/s)",
                            flush=True,
                        )
            else:
                # M3TISPK2: Header [0..4096], Expert slabs [4096..toc_off], TOC [toc_off..toc_off + total_exp * 64]
                rec_bytes = 64
                toc = bytearray(total_exp * rec_bytes)
                out_f.write(bytes(4096))
                written = 4096
                key = 0
                for li_idx, li in enumerate(moe_layers):
                    for e in range(n_experts):
                        offs = [0, 0, 0]
                        lens = [0, 0, 0]
                        alens = [0, 0, 0]
                        ebits = [0, 0, 0]
                        for pi, proj in enumerate(projs):
                            name = f"{detected_prefix}layers.{li}.mlp.experts.{e}.{proj}.trellis"
                            sp, off, nbytes, k2 = tensor_loc[name]
                            sf = fds.get(sp)
                            if sf is None:
                                sf = open(sp, "rb")
                                fds[sp] = sf
                            sf.seek(off)
                            buf = sf.read(nbytes)
                            if len(buf) != nbytes:
                                raise SystemExit(f"Short read on {name}")
                            alen = align4k(nbytes)
                            offs[pi] = written
                            lens[pi] = nbytes
                            alens[pi] = alen
                            ebits[pi] = k2 if half_bit else k2 // 2
                            out_f.write(buf)
                            pad_len = alen - nbytes
                            if pad_len:
                                out_f.write(bytes(pad_len))
                            written += alen
                        struct.pack_into(
                            "<QQQIIIIIIIBBB9x",
                            toc,
                            key * rec_bytes,
                            offs[0],
                            offs[1],
                            offs[2],
                            lens[0],
                            lens[1],
                            lens[2],
                            alens[0],
                            alens[1],
                            alens[2],
                            key,  # default zipf_rank = key
                            ebits[0],
                            ebits[1],
                            ebits[2],
                        )
                        key += 1
                    if (li_idx + 1) % 6 == 0 or li_idx + 1 == len(moe_layers):
                        dt = time.monotonic() - t0
                        gb = written / 1e9
                        print(
                            f"  layer {li_idx+1}/{len(moe_layers)} | {gb:.1f} GB written in {dt:.1f}s "
                            f"({gb/max(dt,1e-6):.2f} GB/s)",
                            flush=True,
                        )
                toc_offset = written
                toc_bytes = len(toc)
                out_f.write(toc)
                written += toc_bytes
                hdr = bytearray(4096)
                struct.pack_into(
                    "<8sIIQQQQQ",
                    hdr,
                    0,
                    indexed_magic,
                    len(moe_layers),
                    n_experts,
                    toc_offset,
                    toc_bytes,
                    max_strides[0],
                    max_strides[1],
                    max_strides[2],
                )
                out_f.seek(0)
                out_f.write(hdr)
    finally:
        for sf in fds.values():
            sf.close()
    dt = time.monotonic() - t0
    print(f"DONE: {out_path} ({written/(1<<30):.2f} GiB in {dt:.1f}s, {written/1e9/max(dt,1e-6):.2f} GB/s)")


if __name__ == "__main__":
    main()
