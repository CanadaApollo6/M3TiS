#!/usr/bin/env python3
"""Dump two Qwen3.8-Flash-Next gate projections for the ignored EXL3 parity tests."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

import exllamav3_ext as ext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    out = Path(__file__).resolve().parents[1] / "target" / "exl3-reference"
    out.mkdir(parents=True, exist_ok=True)
    for layer, k2 in [(0, 6), (4, 5)]:
        prefix = f"model.language_model.layers.{layer}.mlp.experts.0.gate_proj"
        assert prefix + ".mul1" in index
        if prefix + ".trellis" not in index:
            raise SystemExit(
                f"{args.checkpoint} has no {prefix}.trellis: this tool needs a full EXL3 checkpoint, "
                "not a slim M3TiS bundle (its routed trellises live only in experts.m3tis)"
            )

        def read(suffix):
            key = f"{prefix}.{suffix}"
            with safe_open(args.checkpoint / index[key], framework="pt", device="cpu") as shard:
                return shard.get_tensor(key)

        trellis = read("trellis")
        assert trellis.dtype == torch.int16 and trellis.shape == (160, 40, 8 * k2)
        # Same rotated-basis FP16 matrix as LinearEXL3._reconstruct_inner, before the Hadamards.
        weight = torch.empty((2560, 640), dtype=torch.float16, device="cuda")
        ext.reconstruct(weight, trellis.cuda(), k2 / 2, False, True)
        for suffix, tensor in [("trellis", trellis), ("suh", read("suh")), ("svh", read("svh")),
                               ("weight.f16", weight.cpu())]:
            tensor.numpy().tofile(out / f"layer{layer}.{suffix}")
        print(f"layer {layer}, k2={k2}: {weight.numel()} FP16 weights in {out}")


if __name__ == "__main__":
    main()
