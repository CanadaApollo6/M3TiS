#!/usr/bin/env python3
"""Reference activations for Qwen3.8-Flash-Next (qwen4_exp) from exllamav3, one module on the GPU at a time.

Every prompt goes through the model module by module: load one module, run all prompts through it, save
the outputs, unload it. Peak VRAM is about one transformer block (~1 GB at 2.68 bpw), so the 46 GB
checkpoint runs on one 24 GB card next to a desktop.

Output, per prompt, in OUT/p<i>/:
  tokens.npy                 int32 [T]
  m<idx>.npy                 float16 module output, for modules up to and including the lm_head input
  experts.npy                int16 [moe_layers, T, top_k] routed expert ids, in layer order
  logits_tail.npy            float32 [min(T, 32), vocab] last positions
  argmax.npy                 int32 [T] greedy next token at every position
  top2_ids/scores.npy        optional int32/float32 [T, 2] (--top2)
  m<last>.npy                optional float32 [T, vocab] (--full-head)
And OUT/manifest.json with the module list (index, class, key) and the prompts.
With --cached-tail N the output is instead tokens.npy plus decode_argmax.npy and decode_logits.npy
for the N singleton calls, directly under a new OUT directory.

Run with the exllamav3 venv:
  ~/.venvs/exl3/bin/python tools/qwen4_exp_reference.py MODEL_DIR OUT [--prompts FILE.jsonl] [--no-hidden]
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from exllamav3 import Config, Model, Tokenizer
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

DEFAULT_PROMPTS = [
    {"role_prompt": "Write a Rust function that returns the n-th Fibonacci number using iteration. Explain it in two sentences."},
    {"role_prompt": "What is the capital of Canada, and which province is it in?"},
    {"role_prompt": "You are a coding agent. The test `cargo test -p m3tis-cli` fails with `error[E0425]: cannot find value `gen` in this scope`. "
                    "List the first three commands you would run to investigate, as a numbered list."},
]


def load_module(config, module, device):
    defer = module.can_defer_load()
    if defer:
        config.stc.begin_deferred_load(arena=True)
    module.load(torch.device("cpu") if module.caps.get("prefer_cpu") else device)
    if defer:
        config.stc.end_deferred_load()


@torch.inference_mode()
def cached_decode_tail(config, model, device, ids, out, tail):
    """Stream each module through one prefix and a sequence of cached one-token calls."""
    from exllamav3.cache import Cache
    from exllamav3.cache.recurrent_util import advance_recurrent_states
    from exllamav3.constants import PAGE_SIZE

    n = ids.shape[1]
    prefix = n - tail
    chunks = [ids[:, :prefix], *ids[:, prefix:].split(1, dim=1)]
    capacity = ((n + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    cache = Cache(model, capacity, max_batch_size=1, recurrent_dtype=torch.float)
    state = cache.get_new_state()
    steps = []
    start = 0
    for part in chunks:
        state.position = start
        params = dict(attn_mode="flash_attn", cache=cache, batch_shape=(1, capacity),
                      past_len=start, input_ids=part, recurrent_states=[state], quant_preserve={})
        model.prepare_inputs(part, params)
        steps.append((start, params))
        start += part.shape[1]

    # Loading a module allocates its cache planes. Run the prefix and all tail calls before unloading.
    # The position handle is shared by layers, so each layer starts again at the prefix.
    xs = chunks.copy()
    logits = []
    for idx, module in enumerate(model.modules):
        load_module(config, module, device)
        for j, (start, params) in enumerate(steps):
            if j == 0 and module.caps.get("logits_output"):
                continue
            state.position = start
            x = module.prepare_for_device(xs[j], params)
            x = module.forward(x, params)
            advance_recurrent_states(chunks[j], params, model)
            if module.caps.get("logits_output"):
                logits.append(x[0].float().cpu())
            else:
                xs[j] = x.cpu()
        module.unload()
        config.stc.release_arena()
        torch.cuda.empty_cache()
        print(f"cached module {idx} {module.key}", flush=True)
    scores = torch.cat(logits, dim=0)
    assert scores.shape == (tail, config.vocab_size) and torch.isfinite(scores).all()
    np.save(os.path.join(out, "tokens.npy"), ids[0].int().numpy())
    np.save(os.path.join(out, "decode_logits.npy"), scores.numpy())
    np.save(os.path.join(out, "decode_argmax.npy"), scores.argmax(-1).int().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument("--prompts", help="JSONL with a 'text' field (raw text) or 'role_prompt' (wrapped in the chat template)")
    inputs.add_argument("--tokens-npy", help="run one frozen int32 token sequence without retokenizing")
    ap.add_argument("--qsa-positions", type=int, nargs="+", help="capture the complete blocks actually passed to attention")
    ap.add_argument("--qsa-replay", action="store_true", help="save attention inputs and sampled outputs for isolated replay")
    ap.add_argument("--no-hidden", action="store_true", help="skip per-module outputs (routing study on long prompts)")
    ap.add_argument("--full-head", action="store_true", help="also save all head logits for isolated module parity")
    ap.add_argument("--top2", action="store_true", help="also save the top two token ids and scores at every position")
    ap.add_argument("--moe-chunk", type=int, help="reference control: split only the tokenwise MoE by this row count")
    ap.add_argument("--cached-tail", type=int, help="run one prefill then cached singleton forwards and save their logits")
    ap.add_argument("--max-tokens", type=int, default=8192)
    args = ap.parse_args()

    if args.moe_chunk is not None and args.moe_chunk < 1:
        ap.error("--moe-chunk must be positive")

    device = torch.device("cuda:0")
    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)

    if args.tokens_npy:
        tokens = np.load(args.tokens_npy, allow_pickle=False)
        if tokens.dtype != np.int32 or tokens.ndim != 1:
            ap.error("--tokens-npy requires int32 [T]")
        ids = [torch.from_numpy(tokens[:args.max_tokens]).long().unsqueeze(0)]
        texts = [""]
    else:
        rows = [json.loads(l) for l in open(args.prompts)] if args.prompts else DEFAULT_PROMPTS
        texts = [r["text"] if "text" in r else model.default_chat_prompt(r["role_prompt"]) for r in rows]
        ids = [tokenizer.encode(t, add_bos=False, encode_special_tokens=True)[:, : args.max_tokens] for t in texts]
    if args.cached_tail is not None:
        if (not args.tokens_npy or not 0 < args.cached_tail < ids[0].shape[1]
                or args.qsa_positions or args.qsa_replay or args.moe_chunk or args.full_head or args.top2):
            ap.error("--cached-tail requires a single token file, a nonempty prefix and tail, and no other dump options")
        os.makedirs(args.out, exist_ok=False)
        cached_decode_tail(config, model, device, ids[0], args.out, args.cached_tail)
        return
    if args.qsa_positions and any(pos < 2051 or pos >= x.shape[1] for x in ids for pos in args.qsa_positions):
        ap.error("each QSA sample must be a visible sparse query")

    if args.qsa_replay and not args.qsa_positions:
        ap.error("--qsa-replay requires --qsa-positions")

    os.makedirs(args.out, exist_ok=True)
    manifest = {
        "model_dir": os.path.abspath(args.model_dir),
        "modules": [{"idx": i, "class": type(m).__name__, "key": m.key} for i, m in enumerate(model.modules)],
        "prompts": [{"text": t, "tokens": int(x.shape[1])} for t, x in zip(texts, ids)],
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    # Per-prompt forward state: the running activation and exllamav3's params dict.
    # One params dict per prompt, kept across modules. "quant_preserve" is exllamav3's conversion mode: the
    # hyper-connection sites then return fresh tensors instead of per-site scratch buffers, which several
    # prompts interleaved module by module would overwrite (the same reason its quantizer sets it).
    params = [{"attn_mode": "flash_attn_nc", "input_ids": x, "quant_preserve": {}} for x in ids]
    xs = [model.prepare_inputs(x, p) for x, p in zip(ids, params)]
    experts = [[] for _ in ids]
    for i, x in enumerate(ids):
        d = os.path.join(args.out, f"p{i}")
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "tokens.npy"), x[0].numpy().astype(np.int32))

    n = len(model.modules)
    t0 = time.time()
    with torch.inference_mode():
        for idx, module in enumerate(model.modules):
            load_module(config, module, device)
            moe = [m for m in module.modules if isinstance(m, BlockSparseMLP)] if hasattr(module, "modules") else []
            sink = []
            for m in moe:
                # Short prompts would take the fused router+experts kernel, which never calls routing_fn
                m.bc_routable = False
                orig = m.routing_fn

                def capture(bsz, cfg, z, p, _orig=orig):
                    sel, w = _orig(bsz, cfg, z, p)
                    sink.append(sel.to("cpu", torch.int16).clone())
                    return sel, w

                m.routing_fn = capture
                if args.moe_chunk:
                    def chunk_moe(x, p, out_dtype=None, _forward=m.forward):
                        return torch.cat([_forward(part.contiguous(), p, out_dtype)
                                          for part in x.split(args.moe_chunk, dim=1)], dim=1)
                    m.forward = chunk_moe
            for i in range(len(xs)):
                sink.clear()
                p = params[i]
                d = os.path.join(args.out, f"p{i}")
                x = module.prepare_for_device(xs[i], p)
                if module.caps.get("logits_output"):
                    # Full-vocab logits for a long prompt do not fit (T x 248K x 4 bytes): run the head in chunks
                    am, tail = [], None
                    full_head = None
                    pos = 0
                    top_ids, top_scores = [], []
                    for c in x.split(512, dim=1):
                        logits = module.forward(c.contiguous(), p)[0].float()
                        if args.full_head:
                            if full_head is None:
                                full_head = np.lib.format.open_memmap(
                                    os.path.join(d, f"m{idx:03d}.npy"), mode="w+", dtype=np.float32,
                                    shape=(x.shape[1], logits.shape[1]),
                                )
                            full_head[pos:pos + logits.shape[0]] = logits.cpu().numpy()
                            pos += logits.shape[0]
                        am.append(logits.argmax(-1).to(torch.int32).cpu())
                        if args.top2:
                            scores, candidates = logits.topk(2, dim=-1)
                            top_ids.append(candidates.int().cpu())
                            top_scores.append(scores.cpu())
                        tail = logits[-32:].cpu() if tail is None else torch.cat([tail, logits.cpu()])[-32:]
                    np.save(os.path.join(d, "logits_tail.npy"), tail.numpy())
                    np.save(os.path.join(d, "argmax.npy"), torch.cat(am).numpy())
                    if args.top2:
                        np.save(os.path.join(d, "top2_ids.npy"), torch.cat(top_ids).numpy())
                        np.save(os.path.join(d, "top2_scores.npy"), torch.cat(top_scores).numpy())
                    del full_head
                    xs[i] = None
                    continue
                indexer = getattr(getattr(module, "attn", None), "qsa_indexer", None)
                if args.qsa_positions and indexer:
                    original_select = indexer._select_rows

                    def capture_blocks(q, pool, pos0, total, out, *rest, expand=True):
                        original_select(q, pool, pos0, total, out, *rest, expand=expand)
                        for pos in args.qsa_positions:
                            if pos0 <= pos < pos0 + len(out):
                                row = out[pos - pos0]
                                if expand:
                                    row = row[(row >= 0) & (row < (pos + 1) // 4 * 4)] // 4
                                blocks = torch.unique(row[row >= 0], sorted=True).int().cpu().numpy()
                                assert len(blocks) == indexer.block_topk
                                np.save(os.path.join(d, f"blocks_m{idx:03d}_p{pos}.npy"), blocks)

                    indexer._select_rows = capture_blocks
                if args.qsa_replay and indexer:
                    original_attention = module.attn.forward

                    def capture_attention(x, *args_, **kwargs):
                        assert x.dtype == torch.half
                        np.save(os.path.join(d, f"attn_in_m{idx:03d}.npy"), x[0].cpu().numpy())
                        out = original_attention(x, *args_, **kwargs)
                        sampled = out[0, args.qsa_positions].float().cpu().numpy()
                        np.save(os.path.join(d, f"attn_out_m{idx:03d}.npy"), sampled)
                        return out

                    module.attn.forward = capture_attention
                x = module.forward(x, p)
                if args.qsa_positions and indexer:
                    indexer._select_rows = original_select
                if args.qsa_replay and indexer:
                    module.attn.forward = original_attention
                if sink:
                    experts[i].append(torch.cat(sink, 0).numpy())
                if not args.no_hidden and torch.is_tensor(x) and x.is_floating_point():
                    np.save(os.path.join(d, f"m{idx:03d}.npy"), x.to(torch.float16).cpu().numpy())
                # Park the activation in RAM until the next module, so VRAM holds one prompt at a time
                xs[i] = x.cpu() if torch.is_tensor(x) and x.is_cuda else x
            module.unload()
            config.stc.release_arena()
            torch.cuda.empty_cache()
            gib = torch.cuda.max_memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()
            print(f"[{idx + 1}/{n}] {type(module).__name__:<18} {module.key:<40} {time.time() - t0:6.1f}s  peak {gib:5.2f} GiB", flush=True)

    for i in range(len(xs)):
        d = os.path.join(args.out, f"p{i}")
        if experts[i]:
            np.save(os.path.join(d, "experts.npy"), np.stack(experts[i]))
        am = np.load(os.path.join(d, "argmax.npy"))
        nxt = tokenizer.decode(torch.tensor(am[-1:]))
        print(f"p{i}: {manifest['prompts'][i]['tokens']} tokens, greedy next token {nxt!r}")


if __name__ == "__main__":
    main()
