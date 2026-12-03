#!/usr/bin/env python3
"""Working-set study for Qwen3.8-Flash-Next: how many routed experts and n-gram rows a turn really touches.

Reads the routing captured by tools/qwen4_exp_reference.py (OUT/p<i>/experts.npy, [layers, T, top_k]) and
answers the tier-sizing questions:

  * distinct experts per layer over a whole transcript, and how many cover 90% / 99% of activations
  * decode hit rate of a per-layer VRAM expert cache with K slots: LRU, and a static pin set learned on the
    other transcripts (leave one out); counted on assistant tokens, the ones a server generates one by one
  * PCIe traffic per generated token implied by the misses
  * distinct experts per prefill chunk (does prefill touch everything anyway?)
  * n-gram table rows per token and how often they repeat (does a RAM row cache pay?)

Writes OUT/workingset.json. Run with the exllamav3 venv:
  ~/.venvs/exl3/bin/python tools/qwen4_exp_workingset.py REF_DIR MODEL_DIR
"""

import argparse
import glob
import json
import os
import struct

import numpy as np
import torch

SLOTS = [16, 32, 64, 96, 128, 160, 192, 224, 256, 320]
CHUNKS = [1, 16, 64, 256, 1024]


def lru_hits(sel, slots):
    """sel [T, k] expert ids of one layer. Returns hit[T, k, len(slots)]: was the expert in an LRU cache of
    each size before this token. A token's k experts are used together, so they are inserted together."""
    T, k = sel.shape
    last = np.full(512, -1, np.int64)
    hit = np.zeros((T, k, len(slots)), bool)
    s = np.asarray(slots)
    for t in range(T):
        e = sel[t]
        le = last[e]
        # LRU stack distance = distinct experts used more recently than this one
        dist = (last[None, :] > le[:, None]).sum(1)
        hit[t] = (le[:, None] >= 0) & (dist[:, None] < s[None, :])
        last[e] = t
    return hit


def assistant_mask(tokens, im_start, im_end, assistant_ids):
    """True on tokens inside an assistant turn (after '<|im_start|>assistant\\n', up to and including <|im_end|>)."""
    m = np.zeros(len(tokens), bool)
    inside = False
    for i, t in enumerate(tokens):
        if t == im_start:
            inside = i + 1 < len(tokens) and tokens[i + 1] in assistant_ids
            continue
        if inside:
            m[i] = True
            if t == im_end:
                inside = False
    return m


def ngram_rows(model_dir, tokens):
    """Global n-gram table row ids [T, heads] for a token stream, using exllamav3's own hash."""
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    path = os.path.join(model_dir, "ngram_embedding.safetensors")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n

        def tensor(suffix):
            key = next(k for k in hdr if k.endswith(suffix))
            v = hdr[key]
            f.seek(base + v["data_offsets"][0])
            raw = f.read(v["data_offsets"][1] - v["data_offsets"][0])
            return torch.from_numpy(np.frombuffer(raw, np.int64).copy())

        offsets, sizes, mults = tensor(".head_offsets"), tensor(".head_vocab_sizes"), tensor(".layer_multipliers")
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tc = cfg.get("text_config", cfg)
    eos = tc.get("eos_token_id", cfg.get("eos_token_id"))
    eos = eos[0] if isinstance(eos, list) else eos
    ng = NGramEmbedding.__new__(NGramEmbedding)
    ng.ngram_size, ng.heads_per_ngram = tc["ngram_size"], tc["heads_per_ngram"]
    ng.eos_token_id = ng.boundary_id = eos
    ng.layer_multipliers, ng.head_vocab_sizes, ng.head_offsets = mults, sizes, offsets
    hist = torch.cat([torch.full((ng.ngram_size - 1,), eos), torch.from_numpy(tokens.astype(np.int64))])[None]
    return ng.compute_ngram_ids(hist, len(tokens))[0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref_dir")
    ap.add_argument("model_dir")
    ap.add_argument("--expert-mib", type=float, default=1.5629, help="one routed expert (gate+up+down) at this bpw")
    ap.add_argument("--pcie-gbs", type=float, default=24.0, help="pinned host to device bandwidth")
    args = ap.parse_args()

    from exllamav3 import Config, Tokenizer

    tok = Tokenizer.from_config(Config.from_directory(args.model_dir))
    im_start = tok.single_id("<|im_start|>")
    im_end = tok.single_id("<|im_end|>")
    assistant_ids = set(tok.encode("assistant", add_bos=False)[0].tolist())

    dirs = sorted(glob.glob(os.path.join(args.ref_dir, "p*")), key=lambda d: int(d.rsplit("p", 1)[1]))
    E = [np.load(os.path.join(d, "experts.npy")).astype(np.int64) for d in dirs]  # [L, T, k]
    toks = [np.load(os.path.join(d, "tokens.npy")) for d in dirs]
    L, _, k = E[0].shape
    masks = [assistant_mask(t, im_start, im_end, assistant_ids) for t in toks]
    out = {"prompts": [], "slots": SLOTS, "chunks": CHUNKS, "layers": L, "top_k": k}

    # Expert activation counts per prompt and layer, for the leave-one-out static pin set
    counts = np.zeros((len(E), L, 512), np.int64)
    for p, e in enumerate(E):
        for l in range(L):
            counts[p, l] = np.bincount(e[l].ravel(), minlength=512)

    for p, (e, m) in enumerate(zip(E, masks)):
        T = e.shape[1]
        r = {"tokens": int(T), "assistant_tokens": int(m.sum())}
        c = counts[p]
        r["distinct_per_layer"] = (c > 0).sum(1).tolist()
        srt = -np.sort(-c, 1)
        cum = srt.cumsum(1) / srt.sum(1, keepdims=True)
        r["cover90_per_layer"] = ((cum < 0.90).sum(1) + 1).tolist()
        r["cover99_per_layer"] = ((cum < 0.99).sum(1) + 1).tolist()

        others = counts[np.arange(len(E)) != p].sum(0)
        rank = np.argsort(-others, 1)
        lru = np.zeros((L, len(SLOTS)))
        lru_all = np.zeros((L, len(SLOTS)))
        static = np.zeros((L, len(SLOTS)))
        for l in range(L):
            h = lru_hits(e[l], SLOTS)
            lru[l] = h[m].reshape(-1, len(SLOTS)).mean(0) if m.any() else h.reshape(-1, len(SLOTS)).mean(0)
            lru_all[l] = h.reshape(-1, len(SLOTS)).mean(0)
            sel = e[l][m] if m.any() else e[l]
            for j, s in enumerate(SLOTS):
                static[l, j] = np.isin(sel, rank[l, :s]).mean()
        r["lru_hit_assistant"] = lru.mean(0).tolist()
        r["lru_hit_all"] = lru_all.mean(0).tolist()
        r["static_hit_assistant"] = static.mean(0).tolist()
        r["lru_hit_assistant_per_layer"] = lru.tolist()

        # Distinct experts a prefill chunk of n tokens touches, averaged over chunks and layers
        r["distinct_per_chunk"] = []
        for n in CHUNKS:
            vals = [len(np.unique(e[l, s:s + n])) for l in range(L) for s in range(0, T - n + 1, n)]
            r["distinct_per_chunk"].append(float(np.mean(vals)))

        rows = ngram_rows(args.model_dir, toks[p])
        flat = rows.ravel()
        uniq, first = np.unique(flat, return_index=True)
        seen_before = np.ones(len(flat), bool)
        seen_before[first] = False
        r["ngram_rows_per_token"] = int(rows.shape[1])
        r["ngram_unique_rows"] = int(len(uniq))
        r["ngram_reuse_all"] = float(seen_before.mean())
        r["ngram_reuse_assistant"] = float(seen_before.reshape(rows.shape)[m].mean()) if m.any() else None
        out["prompts"].append(r)

    def avg(key):
        return np.mean([np.asarray(r[key], float) for r in out["prompts"]], 0)

    mib, gbs = args.expert_mib, args.pcie_gbs
    lru = avg("lru_hit_assistant")
    static = avg("static_hit_assistant")
    out["summary"] = {
        "distinct_per_layer_mean": float(avg("distinct_per_layer").mean()),
        "cover90_mean": float(avg("cover90_per_layer").mean()),
        "cover99_mean": float(avg("cover99_per_layer").mean()),
        "lru_hit_assistant": lru.tolist(),
        "lru_hit_all": avg("lru_hit_all").tolist(),
        "static_hit_assistant": static.tolist(),
        "misses_per_token_lru": ((1 - lru) * k * L).tolist(),
        "pcie_ms_per_token_lru": ((1 - lru) * k * L * mib * 2**20 / (gbs * 1e9) * 1e3).tolist(),
        "vram_gib_for_slots": [s * L * mib / 1024 for s in SLOTS],
        "distinct_per_chunk": avg("distinct_per_chunk").tolist(),
        "ngram_reuse_all": float(np.mean([r["ngram_reuse_all"] for r in out["prompts"]])),
        "ngram_reuse_assistant": float(np.mean([r["ngram_reuse_assistant"] for r in out["prompts"] if r["ngram_reuse_assistant"] is not None])),
    }
    with open(os.path.join(args.ref_dir, "workingset.json"), "w") as f:
        json.dump(out, f, indent=1)
    s = out["summary"]
    print(f"distinct experts per layer per transcript: {s['distinct_per_layer_mean']:.0f} / 512, "
          f"90% cover {s['cover90_mean']:.0f}, 99% cover {s['cover99_mean']:.0f}")
    print("slots  VRAM GiB  LRU hit(asst)  LRU hit(all)  static LOO  misses/tok  PCIe ms/tok")
    for j, sl in enumerate(SLOTS):
        print(f"{sl:5d}  {s['vram_gib_for_slots'][j]:8.1f}  {lru[j]:13.3f}  {s['lru_hit_all'][j]:12.3f}  {static[j]:10.3f}"
              f"  {s['misses_per_token_lru'][j]:10.1f}  {s['pcie_ms_per_token_lru'][j]:11.2f}")
    print("distinct experts per prefill chunk:", dict(zip(CHUNKS, np.round(s["distinct_per_chunk"], 1))))
    print(f"n-gram rows already seen earlier in the transcript: all {s['ngram_reuse_all']:.3f}, "
          f"assistant {s['ngram_reuse_assistant']:.3f}")
    for i, r in enumerate(out["prompts"]):
        print(f"p{i}: {r['tokens']} tokens, {r['assistant_tokens']} assistant, n-gram unique rows {r['ngram_unique_rows']}")


if __name__ == "__main__":
    main()
