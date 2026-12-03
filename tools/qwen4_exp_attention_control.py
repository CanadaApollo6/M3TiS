"""Apply a single exllamav3 Flash-Next attention module to engine-supplied activations."""
import argparse

import numpy as np
import torch
from exllamav3 import Config, Model
from qwen4_exp_reference import load_module


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("layer", type=int, choices=range(3, 48, 4))
    parser.add_argument("tokens")
    parser.add_argument("mixed", help="engine HC mixer output, headerless little-endian fp32 [T, 2560]")
    parser.add_argument("output", help="write projected attention output as little-endian fp32 [T, 2560]")
    args = parser.parse_args()
    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokens = torch.from_numpy(np.load(args.tokens, allow_pickle=False)).long().unsqueeze(0)
    params = {"attn_mode": "flash_attn_nc", "input_ids": tokens, "quant_preserve": {}}
    model.prepare_inputs(tokens, params)
    attn = model.modules[args.layer + 3].attn
    device = torch.device("cuda:0")
    load_module(config, attn, device)
    mixed = np.fromfile(args.mixed, dtype="<f4").reshape(1, tokens.shape[1], 2560)
    x = torch.from_numpy(mixed).to(device, torch.float16)
    # HC returns fp16 at the same boundary in both engines.
    assert np.array_equal(x.float().cpu().numpy(), mixed)
    out = attn.forward(x, params)
    assert out.shape == x.shape and torch.isfinite(out).all()
    out.float().cpu().numpy().astype("<f4", copy=False).tofile(args.output)


if __name__ == "__main__":
    main()
