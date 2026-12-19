#!/usr/bin/env python3
"""Render crisp 2x HiDPI dark-mode PNG charts for the M3TiS README via headless Chromium."""

from __future__ import annotations

import pathlib
import struct
import subprocess
import tempfile
import zlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets"

BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  background: #0b0f17;
  color: #f3f4f6;
  font-family: "Inter", "Segoe UI", "DejaVu Sans", system-ui, -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
  font-variant-numeric: tabular-nums;
}
.canvas {
  width: 1400px;
  padding: 32px 36px 34px 36px;
  background: radial-gradient(ellipse at 50% -15%, #162238 0%, #0b0f17 62%);
}
.header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 20px;
  margin-bottom: 24px;
}
.title {
  font-size: 30px;
  font-weight: 750;
  letter-spacing: -0.02em;
  color: #f8fafc;
  line-height: 1.18;
}
.subtitle {
  margin-top: 6px;
  font-size: 14px;
  color: #94a3b8;
  line-height: 1.4;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 8px 14px;
  border-radius: 999px;
  background: rgba(16, 185, 129, 0.12);
  border: 1px solid rgba(16, 185, 129, 0.35);
  color: #6ee7b7;
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
  margin-top: 4px;
}
.pill-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #34d399;
}
.pill-blue {
  background: rgba(56, 189, 248, 0.12);
  border-color: rgba(56, 189, 248, 0.35);
  color: #7dd3fc;
}
.pill-blue .pill-dot { background: #38bdf8; }
.grid-2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 20px;
}
.grid-2-wide {
  display: grid;
  grid-template-columns: 1.18fr 0.82fr;
  gap: 20px;
}
.stack {
  display: flex;
  flex-direction: column;
  gap: 20px;
}
.card {
  background: rgba(17, 24, 39, 0.86);
  border: 1px solid #1f2d42;
  border-radius: 16px;
  padding: 22px 24px;
}
.card-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  margin-bottom: 16px;
}
.card-title {
  font-size: 18px;
  font-weight: 700;
  color: #f1f5f9;
  letter-spacing: -0.01em;
}
.card-tag {
  font-size: 12px;
  font-weight: 600;
  color: #94a3b8;
  background: rgba(148, 163, 184, 0.1);
  border: 1px solid rgba(148, 163, 184, 0.2);
  padding: 3px 9px;
  border-radius: 999px;
  white-space: nowrap;
}
.legend {
  display: flex;
  gap: 14px;
  align-items: center;
  font-size: 12px;
  color: #94a3b8;
}
.leg-item { display: inline-flex; align-items: center; gap: 6px; }
.leg-swatch { width: 10px; height: 10px; border-radius: 3px; }
.bar-list { display: flex; flex-direction: column; gap: 13px; }
.bar-row { display: flex; flex-direction: column; gap: 5px; }
.bar-meta {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px;
}
.bar-name {
  font-size: 14px;
  font-weight: 650;
  color: #e2e8f0;
}
.bar-sub {
  font-size: 12px;
  color: #8b9bb4;
  font-weight: 500;
}
.bar-track-wrap {
  display: flex;
  align-items: center;
  gap: 12px;
}
.bar-track {
  flex: 1;
  height: 11px;
  background: #1a2436;
  border-radius: 999px;
  overflow: hidden;
  position: relative;
}
.bar-track.sm { height: 8px; }
.bar-fill {
  height: 100%;
  border-radius: 999px;
}
.bar-val {
  min-width: 148px;
  text-align: right;
  font-size: 13px;
  font-weight: 700;
  color: #f8fafc;
}
.bar-val span {
  font-weight: 500;
  color: #94a3b8;
  font-size: 12px;
}
.bar-val.muted {
  color: #cbd5e1;
  font-weight: 600;
}
.footer-strip {
  margin-top: 20px;
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 16px;
}
.mini-card {
  background: rgba(15, 23, 42, 0.85);
  border: 1px solid #1e293b;
  border-radius: 12px;
  padding: 14px 16px;
}
.mini-k {
  font-size: 12px;
  font-weight: 650;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #38bdf8;
  margin-bottom: 4px;
}
.mini-v {
  font-size: 14px;
  color: #e2e8f0;
  line-height: 1.45;
}
.mini-v b { color: #f8fafc; }
.cite {
  font-size: 11.5px;
  color: #64748b;
  margin-top: 4px;
}
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 14px;
  margin-bottom: 20px;
}
.kpi {
  background: rgba(17, 24, 39, 0.86);
  border: 1px solid #1f2d42;
  border-radius: 14px;
  padding: 14px 16px;
}
.kpi-label {
  font-size: 12px;
  font-weight: 600;
  color: #94a3b8;
  margin-bottom: 4px;
}
.kpi-num {
  font-size: 24px;
  font-weight: 800;
  color: #f8fafc;
  letter-spacing: -0.02em;
}
.kpi-sub {
  margin-top: 3px;
  font-size: 12px;
  color: #64748b;
}
"""


def wrap_html(body: str, extra_css: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>{BASE_CSS}\n{extra_css}</style>
</head>
<body>
<div class="canvas" id="root">
{body}
</div>
</body>
</html>"""


def bar_pair_row(
    name: str,
    note: str,
    v1: float,
    v1_label: str,
    v1_unit: str,
    v2: float,
    v2_label: str,
    v2_unit: str,
    vmax: float,
    c1: str,
    c2: str,
) -> str:
    p1 = max(2.0, min(100.0, 100.0 * v1 / vmax))
    p2 = max(1.5, min(100.0, 100.0 * v2 / vmax))
    return f"""
    <div class="bar-row">
      <div class="bar-meta">
        <span class="bar-name">{name}</span>
        <span class="bar-sub">{note}</span>
      </div>
      <div class="bar-track-wrap">
        <div class="bar-track"><div class="bar-fill" style="width:{p1:.1f}%;background:{c1};"></div></div>
        <div class="bar-val">{v1_label} <span>{v1_unit}</span></div>
      </div>
      <div class="bar-track-wrap">
        <div class="bar-track sm"><div class="bar-fill" style="width:{p2:.1f}%;background:{c2};"></div></div>
        <div class="bar-val muted">{v2_label} <span>{v2_unit}</span></div>
      </div>
    </div>"""


def bar_single_row(
    name: str,
    note: str,
    val: float,
    val_label: str,
    val_unit: str,
    vmax: float,
    color: str,
) -> str:
    pct = max(2.5, min(100.0, 100.0 * val / vmax))
    return f"""
    <div class="bar-row">
      <div class="bar-meta">
        <span class="bar-name">{name}</span>
        <span class="bar-sub">{note}</span>
      </div>
      <div class="bar-track-wrap">
        <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div></div>
        <div class="bar-val">{val_label} <span>{val_unit}</span></div>
      </div>
    </div>"""


def chart_decode_and_batch() -> str:
    decode_rows = [
        ("Qwen4-35B-A3B", "35B-A3B · 100% VRAM EXL3 + DFlash2 Q4", 523.3, "523.3 tok/s", "edit", 187.6, "187.6 tok/s", "serial", "linear-gradient(90deg,#38bdf8,#0ea5e9)", "#334155"),
        ("Ornith-1.5-35B-A3B", "35B-A3B · 100% VRAM EXL3 + DFlash v1", 426.4, "426.4 tok/s", "edit", 365.6, "365.6 tok/s", "Rust", "linear-gradient(90deg,#22d3ee,#06b6d4)", "#155e75"),
        ("Muse-Glimmer-1.5-30B", "30B dense · QAD W4A8 + DFlash2 (6.6× vs 43.7 serial)", 288.3, "288.3 tok/s", "Rust", 213.6, "213.6 tok/s", "edit", "linear-gradient(90deg,#60a5fa,#2563eb)", "#1e3a8a"),
        ("Qwen3.8-Flash-Next", "125B-A6B · VRAM/RAM EXL3 + DFlash2 Q4", 230.2, "230.2 tok/s", "Rust", 105.2, "105.2 tok/s", "serial", "linear-gradient(90deg,#34d399,#10b981)", "#334155"),
        ("Qwen3.8-27B", "27B dense · cp.async Q4/EXL3 + DFlash2 + Pi LoRA", 166.0, "166.0 tok/s", "edit", 137.0, "137.0 tok/s", "Rust", "linear-gradient(90deg,#fb7185,#e11d48)", "#881337"),
        ("Inkling-2-Mini", "26B-A3B looped · NVFP4/MXFP8 + DFlash2", 125.7, "125.7 tok/s", "edit", 91.6, "91.6 tok/s", "serial", "linear-gradient(90deg,#fbbf24,#f59e0b)", "#334155"),
        ("Ornith-1.5-122B", "122B-A10B · VRAM+RAM swap + DFlash2", 106.7, "106.7 tok/s", "warp", 58.5, "58.5 tok/s", "exact", "linear-gradient(90deg,#a78bfa,#8b5cf6)", "#4c1d95"),
        ("GLM-5.3-Flash", "320B-A18B · 3-tier NVMe EXL3 + DFlash2", 82.5, "82.5 tok/s", "edit", 42.1, "42.1 tok/s", "serial", "linear-gradient(90deg,#4ade80,#16a34a)", "#334155"),
        ("Inkling-2-Small", "594B-A15B · 3-tier EXL3 + 5L DSpark Q4", 76.0, "76.0 tok/s", "edit", 40.3, "40.3 tok/s", "serial", "linear-gradient(90deg,#fb923c,#ea580c)", "#334155"),
        ("ERNIE-5.5-Flash", "280B-A14B · 3-tier MXFP4 + FP8 TC + 3L DSpark", 29.7, "29.7 tok/s", "edit", 18.5, "18.5 tok/s", "serial", "linear-gradient(90deg,#e879f9,#c026d3)", "#334155"),
    ]
    batch_rows = [
        ("Ornith-1.5-35B-A3B", "B=8 shared prefix · 2.83x vs B=1 serial", 654.0, "654.0 tok/s", "agg (B=8)", "linear-gradient(90deg,#22d3ee,#06b6d4)"),
        ("Qwen4-35B-A3B", "B=8 shared prefix · 2.51x vs B=1 serial", 470.9, "470.9 tok/s", "agg (B=8)", "linear-gradient(90deg,#38bdf8,#0ea5e9)"),
        ("Qwen3.8-27B", "B=8 shared prefix · 5.51x vs B=1 serial", 272.1, "272.1 tok/s", "agg (B=8)", "linear-gradient(90deg,#fb7185,#e11d48)"),
        ("Qwen3.8-Flash-Next 125B", "B=8 at 4K (248.8 at 32K) · 2.57x serial", 270.3, "270.3 tok/s", "agg (B=8)", "linear-gradient(90deg,#34d399,#10b981)"),
        ("Inkling-2-Mini", "B=8 shared prefix · 2.50x serial · 1.86x DF2", 242.2, "242.2 tok/s", "agg (B=8)", "linear-gradient(90deg,#fbbf24,#f59e0b)"),
        ("Inkling-2-Small 594B", "B=4 lockstep · 94.6% VRAM hit · 0 MiB idle", 60.8, "60.8 tok/s", "agg (B=4)", "linear-gradient(90deg,#fb923c,#ea580c)"),
        ("ERNIE-5.5-Flash 280B", "B=8 lockstep (42.9 at B=4) · 0 MiB idle", 49.5, "49.5 tok/s", "agg (B=8)", "linear-gradient(90deg,#e879f9,#c026d3)"),
    ]

    left_html = "".join(bar_pair_row(*r[:8], 540.0, r[8], r[9]) for r in decode_rows)
    right_html = "".join(bar_single_row(*r[:5], 680.0, r[5]) for r in batch_rows)

    body = f"""
    <div class="header">
      <div>
        <div class="title">M3TiS Decode &amp; Batched Throughput on 1× RTX 3090 (24 GiB)</div>
        <div class="subtitle">Zero-dependency Rust + CUDA sm_86 + Linux dual-io_uring · i5-13600K · 64 GiB DDR5 · Samsung 990 PRO NVMe</div>
      </div>
      <div class="pill"><span class="pill-dot"></span>505 default tests · 0 memcheck / racecheck hazards</div>
    </div>

    <div class="grid-2-wide">
      <div class="card">
        <div class="card-head">
          <div class="card-title">Single-Stream Decode (B=1)</div>
          <div class="legend">
            <span class="leg-item"><span class="leg-swatch" style="background:#38bdf8"></span>Speculative / peak</span>
            <span class="leg-item"><span class="leg-swatch" style="background:#475569"></span>Secondary / serial</span>
          </div>
        </div>
        <div class="bar-list">{left_html}</div>
      </div>

      <div class="stack">
        <div class="card">
          <div class="card-head">
            <div class="card-title">Shared-Prefix Batched Decode</div>
            <span class="card-tag">0 MiB retained idle VRAM</span>
          </div>
          <div class="bar-list">{right_html}</div>
        </div>

        <div class="card" style="padding:18px 22px;">
          <div class="card-head" style="margin-bottom:10px;">
            <div class="card-title" style="font-size:16px;">Speculative &amp; Routing Highlights</div>
            <span class="card-tag">Lossless GPU verify</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:10px;font-size:13px;color:#cbd5e1;line-height:1.45;">
            <div><b style="color:#38bdf8;">DICE (temp &gt; 0):</b> Synchronized 52-bit Gumbel-Max unlocks lossless sampled DFlash/DSpark across all engines — <b>2.04×</b> on Ornith-35B at <code>T=0.7</code>, zero 8 MB logit DtoH.</div>
            <div><b style="color:#34d399;">HybridSpec:</b> Dinkelbach verify-width controller + 2-launch GDN commit lifts Ornith-35B <b>2.40 → 3.00 tok/rd</b> (<code>-21%</code> rounds, <code>0.00 s</code> commit).</div>
            <div><b style="color:#fbbf24;">Test-Time MoE Top-K:</b> Runtime <code>--moe-top-k</code> + <code>token_alpha</code> norm calibration + Address-Block protection in <code>pack-v2</code>.</div>
          </div>
        </div>
      </div>
    </div>
    """
    return wrap_html(body)


def chart_prefill_and_caches() -> str:
    prefill_rows = [
        ("Ornith-1.5-35B-A3B", "2K macro / 5.5K WHT-Q4 cold KV", 4678, "4,678 tok/s", "2K", 4589, "4,589 tok/s", "5.5K Q4", "linear-gradient(90deg,#22d3ee,#06b6d4)", "#155e75"),
        ("Qwen4-35B-A3B", "6.8K QSA / 115K cold-archive needle (128K)", 3579, "3,579 tok/s", "6.8K", 1973, "1,973 tok/s", "115K Q4", "linear-gradient(90deg,#38bdf8,#0ea5e9)", "#075985"),
        ("Qwen3.8-Flash-Next 125B", "6K agent prompt / 40K needle (64K Q4)", 2465, "2,465 tok/s", "6K", 1319, "1,319 tok/s", "40K Q4", "linear-gradient(90deg,#34d399,#10b981)", "#065f46"),
        ("Ornith-1.5-122B", "8K macro-batch · VRAM+RAM, 0 NVMe misses", 1158, "1,158 tok/s", "8K", 1015, "1,015 tok/s", "Pi 7.5K", "linear-gradient(90deg,#a78bfa,#8b5cf6)", "#4c1d95"),
        ("Muse-Glimmer-1.5-30B", "30B dense · short QAD W4A8 / 122K needle (714 MiB KV)", 1150, "1,150 tok/s", "short", 214, "214 tok/s", "122K Q4", "linear-gradient(90deg,#60a5fa,#2563eb)", "#1e3a8a"),
        ("Inkling-2-Mini", "Fused sm_86 TC NVFP4/MXFP8 · chunk 512 / 256", 887, "887 tok/s", "c512", 799, "799 tok/s", "c256", "linear-gradient(90deg,#fbbf24,#f59e0b)", "#78350f"),
        ("GLM-5.3-Flash 320B", "114K verified needle at 128K · sparse DSA + 1.77 GiB INT8 KV", 680, "680 tok/s", "114K", None, "", "", "linear-gradient(90deg,#4ade80,#16a34a)", ""),
        ("Qwen3.8-27B (dense)", "636-tok prompt / 14K needle at 64K Q4", 523, "523 tok/s", "short", 459, "459 tok/s", "14K Q4", "linear-gradient(90deg,#fb7185,#e11d48)", "#881337"),
        ("ERNIE-5.5-Flash 280B", "16K & 60K C128 + MLA-DSA verified needles", 180, "180 tok/s", "16K", 162, "162 tok/s", "60K", "linear-gradient(90deg,#e879f9,#c026d3)", "#701a75"),
        ("Inkling-2-Small 594B", "950-tok VLM / 6.6K cold-archive Q4 needle", 30.6, "30.6 tok/s", "VLM", 18.5, "18.5 tok/s", "6.6K Q4", "linear-gradient(90deg,#fb923c,#ea580c)", "#7c2d12"),
    ]

    reload_rows = [
        ("Inkling-2-Small 594B (6.6K)", "0.239 s TTFT · 27,867 eff tok/s", 1504, "1,504×", "0.24 s", "linear-gradient(90deg,#fb923c,#ea580c)"),
        ("ERNIE-5.5-Flash 280B (60K)", "0.448 s TTFT · 137,937 eff tok/s", 851, "851×", "0.45 s", "linear-gradient(90deg,#e879f9,#c026d3)"),
        ("ERNIE-5.5-Flash 280B (16K)", "0.143 s TTFT · 114,549 eff tok/s", 636, "636×", "0.14 s", "linear-gradient(90deg,#d946ef,#a21caf)"),
        ("GLM-5.3-Flash 320B (114K)", "168.1 s cold → 0.21 s TTFT · 538,876 eff tok/s", 800, "800×", "0.21 s", "linear-gradient(90deg,#4ade80,#16a34a)"),
        ("Qwen4-35B-A3B (115K)", "0.59 s TTFT · 192,991 eff tok/s", 98, "97.8×", "0.59 s", "linear-gradient(90deg,#38bdf8,#0ea5e9)"),
        ("Qwen3.8-Flash-Next (8K QSA)", "0.14 s TTFT · 54,822 eff tok/s", 28, "27.8×", "0.14 s", "linear-gradient(90deg,#34d399,#10b981)"),
        ("Qwen3.8-27B (3.4K + VLM)", "0.42 s TTFT · 0.000000 boundary diff", 13, "12.7×", "0.42 s", "linear-gradient(90deg,#fb7185,#e11d48)"),
    ]

    startup_rows = [
        ("GLM-5.3-Flash 320B", "44.27 s cold → 9.58 s warm", 4.62, "4.62×", "9.6 s", "linear-gradient(90deg,#4ade80,#16a34a)"),
        ("Qwen3.8-27B (--no-lora EXL3)", "25.62 s → 7.52 s cold (-1.40 GiB VRAM)", 3.41, "3.41×", "7.5 s", "linear-gradient(90deg,#fb7185,#e11d48)"),
        ("Inkling-2-Mini", "27.55 s cold → 8.26 s warm (0.42 s dense)", 3.34, "3.34×", "8.3 s", "linear-gradient(90deg,#fbbf24,#f59e0b)"),
        ("ERNIE-5.5-Flash 280B", "26.44 s cold → 10.61 s exact (3.45 s hit)", 2.49, "2.49×", "10.6 s", "linear-gradient(90deg,#e879f9,#c026d3)"),
        ("Inkling-2-Small 594B", "29.13 s cold → 12.04 s exact (1.57 s hit)", 2.42, "2.42×", "12.0 s", "linear-gradient(90deg,#fb923c,#ea580c)"),
        ("Qwen4-35B-A3B", "8.75 s cold → 4.48 s warm (0.71 s hit)", 1.95, "1.95×", "4.5 s", "linear-gradient(90deg,#38bdf8,#0ea5e9)"),
    ]

    import math
    def log_bar(name, note, val, lbl, unit, vmax_log, color):
        pct = max(8.0, min(100.0, 100.0 * math.log10(max(val, 1.0) + 1.0) / math.log10(vmax_log + 1.0)))
        return f"""
        <div class="bar-row">
          <div class="bar-meta"><span class="bar-name">{name}</span><span class="bar-sub">{note}</span></div>
          <div class="bar-track-wrap">
            <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div></div>
            <div class="bar-val">{lbl} <span>{unit}</span></div>
          </div>
        </div>"""

    left_html = "".join(
        bar_single_row(r[0], r[1], r[2], r[3], r[4], 4800.0, r[8])
        if r[5] is None
        else bar_pair_row(*r[:8], 4800.0, r[8], r[9])
        for r in prefill_rows
    )
    top_right = "".join(log_bar(*r[:5], 1600.0, r[5]) for r in reload_rows)
    bot_right = "".join(bar_single_row(*r[:5], 5.0, r[5]) for r in startup_rows)

    body = f"""
    <div class="header">
      <div>
        <div class="title">Cold Prefill, NVMe Prefix Reloads &amp; Warm Startup</div>
        <div class="subtitle">Cross-restart M3TISPFX v2 (bit-exact eviction boundaries, 0700/0600) &amp; M3TISWGT v1 (double-buffered O_DIRECT DMA)</div>
      </div>
      <div class="pill pill-blue"><span class="pill-dot"></span>0.000000 boundary logit diff · 0.21–0.59 s 115K reload</div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div class="card-title">Cold Prefill Throughput (tok/s)</div>
          <div class="legend">
            <span class="leg-item"><span class="leg-swatch" style="background:#22d3ee"></span>Short / macro</span>
            <span class="leg-item"><span class="leg-swatch" style="background:#075985"></span>Long ctx / cold KV</span>
          </div>
        </div>
        <div class="bar-list">{left_html}</div>
      </div>

      <div class="stack">
        <div class="card">
          <div class="card-head">
            <div class="card-title">M3TISPFX v2 Cross-Restart NVMe Reloads</div>
            <span class="card-tag">log scale speedup</span>
          </div>
          <div class="bar-list" style="gap:11px;">{top_right}</div>
        </div>

        <div class="card">
          <div class="card-head">
            <div class="card-title">M3TISWGT v1 &amp; Direct EXL3 Startup Speedup</div>
            <span class="card-tag">cold → warm load</span>
          </div>
          <div class="bar-list" style="gap:11px;">{bot_right}</div>
        </div>
      </div>
    </div>
    """
    return wrap_html(body)


def chart_long_context_and_spec() -> str:
    extra_css = """
    .compare-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    .compare-table th {
      text-align: left;
      color: #94a3b8;
      font-weight: 650;
      padding: 7px 8px;
      border-bottom: 1px solid #1f2d42;
      font-size: 12px;
    }
    .compare-table td {
      padding: 8px 8px;
      border-bottom: 1px solid rgba(31, 45, 66, 0.55);
      color: #e2e8f0;
    }
    .compare-table tr:last-child td { border-bottom: none; }
    .hi { color: #34d399; font-weight: 700; }
    .hi-blue { color: #38bdf8; font-weight: 700; }
    .warn { color: #f87171; font-weight: 600; }
    .badge-sm {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 650;
      background: rgba(56, 189, 248, 0.14);
      color: #7dd3fc;
    }
    .callout-row {
      margin-top: 12px;
      padding: 10px 12px;
      border-radius: 10px;
      background: rgba(251, 191, 36, 0.08);
      border: 1px solid rgba(251, 191, 36, 0.28);
      font-size: 12.2px;
      color: #e2e8f0;
      line-height: 1.45;
    }
    .callout-row b { color: #fbbf24; }
    """

    # Card 1: Ark-GDN V3 at 128K-256K
    ark_bars = "".join([
        bar_pair_row("Ornith-1.5-35B @ 256K (260K tok)", "Ark-GDN V3 (1,471 MiB) vs BF16 (5,425) / WHT-Q4 (1,958)", 60.45, "60.45 tok/s", "Ark-GDN (3.16×)", 19.11, "19.11 tok/s", "BF16 / 18.2 Q4", 65.0, "linear-gradient(90deg,#34d399,#10b981)", "#475569"),
        bar_pair_row("Qwen3.8-27B @ 128K + DFlash2", "Ark-GDN V3 (2,189 MiB) vs WHT-Q4 (3,021 MiB · BF16 OOM)", 45.56, "45.56 tok/s", "Ark-GDN (3.06×)", 14.91, "14.91 tok/s", "WHT-Q4 KV", 65.0, "linear-gradient(90deg,#38bdf8,#0ea5e9)", "#475569"),
        bar_single_row("Qwen3.8-27B @ 256K (serial)", "4,021 MiB state+KV (0.43 GiB spare) · BF16 & WHT-Q4 OOM", 30.39, "30.39 tok/s", "only fit on 24G", 65.0, "linear-gradient(90deg,#a78bfa,#8b5cf6)"),
    ])

    # Card 2: KV Compression Tiers (strictly on bits-per-weight VRAM axis)
    kv_bars = "".join([
        bar_single_row("BF16 / FP16 Baseline", "16.0 bpw · 1.00× full precision", 16.0, "16.0 bpw", "1.00×", 16.5, "#475569"),
        bar_single_row("Symmetric INT8 (--kv-tier int8)", "8.25 bpw · 1.94× VRAM compression", 8.25, "8.25 bpw", "1.94×", 16.5, "linear-gradient(90deg,#60a5fa,#3b82f6)"),
        bar_single_row("WHT-Q4 Default (--kv-tier q4)", "5.00 bpw · 3.20× compression · RHT + gs=32", 5.0, "5.00 bpw", "3.20×", 16.5, "linear-gradient(90deg,#38bdf8,#0ea5e9)"),
        bar_single_row("StrataFlux-KV (--kv-tier kvarn2)", "2.50 bpw VRAM + 4b pinned RAM · 6.40× vs BF16 (2.0× vs Q4)", 2.5, "2.50 bpw", "6.40× VRAM", 16.5, "linear-gradient(90deg,#34d399,#10b981)"),
    ])

    # Card 3: Multi-lane io_uring PLE N-gram table
    ple_bars = "".join([
        bar_pair_row("Cold 16K Gather Wait", "Legacy 1T vs 4T + cross-chunk prefetch (full-byte digest match)", 1939.3, "1,939.3 ms", "legacy", 164.3, "164.3 ms", "4T+pf (11.8×)", 2000.0, "#475569", "linear-gradient(90deg,#34d399,#10b981)"),
        bar_pair_row("Warm 16K Gather (Flat RowCache)", "HashMap + BTreeSet vs 256 MiB 4-way set-associative cache", 100.5, "100.5 ms", "legacy", 25.2, "25.2 ms", "new (4.0×)", 110.0, "#475569", "linear-gradient(90deg,#38bdf8,#0ea5e9)"),
        bar_pair_row("16-Seq Batched Decode Gather", "Overlapped start_batch + multi-lane registered buffers", 2897.9, "2,897.9 µs", "legacy", 770.5, "770.5 µs", "new (3.76×)", 3000.0, "#475569", "linear-gradient(90deg,#a78bfa,#8b5cf6)"),
    ])

    body = f"""
    <div class="header">
      <div>
        <div class="title">Long-Context Memory, Speculation &amp; Storage Upgrades</div>
        <div class="subtitle">Research-backed runtime extensions verified on RTX 3090 (24 GiB VRAM) and Samsung 990 PRO NVMe</div>
      </div>
      <div class="pill"><span class="pill-dot"></span>Ark-GDN · StrataFlux · MFlashKV · DICE · HybridSpec · AKV</div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div class="card-title">Block-Exit Ark-GDN V3 at 128K–256K</div>
          <span class="card-tag">15% global KV + O(1) GDN</span>
        </div>
        <div class="bar-list" style="gap:15px;">{ark_bars}</div>
        <div class="cite">Published on HF under <code>ark-gdn/</code> for Ornith-35B, Ornith-122B, Qwen3.8-27B, and Qwen3.8-Flash-Next (distilled via CanadaApollo6/ark-gdn).</div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title">Cold KV VRAM Compression Tiers</div>
          <span class="card-tag">Lower bpw = more MoE VRAM slots</span>
        </div>
        <div class="bar-list" style="gap:12px;">{kv_bars}</div>
        <div class="callout-row"><b>MFlashKV (<code>--kv-offload-mib</code>):</b> Lossless FP16 exact-LRU NVMe tier with graph doorbells — <b>578.9 MiB</b> @ 64K (2.67× smaller) and <b>1,184.6 MiB</b> @ 256K (1.91 GiB spare).</div>
        <div class="cite">StrataFlux-KV (arXiv:2611.08363): Ornith-35B 3.4K NIAH drops state+KV 317.0 → 267.2 MiB (100% token-identical) via zero-copy +4b RAM delta refine.</div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title">PLE N-gram Multi-Lane io_uring &amp; RowCache</div>
          <span class="card-tag">48.28 GiB Flash-Next table</span>
        </div>
        <div class="bar-list" style="gap:15px;">{ple_bars}</div>
        <div class="cite">Inspired by seppia/ple-aio: 256-SQE registered-buffer O_DIRECT lanes + priority mailbox + demand-preemptible cross-chunk prefetch.</div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title">Speculation, Agent Cache &amp; Routing Guardrails</div>
          <span class="card-tag">Verified RTX 3090 impact</span>
        </div>
        <table class="compare-table">
          <thead>
            <tr><th style="width:142px;">Feature</th><th style="width:94px;">arXiv</th><th>Verified Result</th></tr>
          </thead>
          <tbody>
            <tr>
              <td><b>DICE Sampling</b><br><span style="color:#64748b;font-size:11.5px;">52-bit Gumbel-Max</span></td>
              <td><code>2611.27891</code></td>
              <td><span class="hi">2.04×</span> Ornith-35B at <code>T=0.7</code>; 21,887/21,887 exact oracle; 0 logit DtoH</td>
            </tr>
            <tr>
              <td><b>HybridSpec</b><br><span style="color:#64748b;font-size:11.5px;">Dinkelbach + GDN</span></td>
              <td><code>2611.04055</code></td>
              <td><span class="hi-blue">2.40→3.00</span> tok/rd greedy, <span class="hi-blue">2.10→2.65</span> at <code>T=0.7</code> (-21% rds, 0.00 s commit)</td>
            </tr>
            <tr>
              <td><b>AKV Cache Ops</b><br><span style="color:#64748b;font-size:11.5px;">drop + RoPE repos</span></td>
              <td><code>2610.28577</code></td>
              <td><span class="hi">0 extra VRAM</span> in-place drop+repos; <code>op_seq_hash</code> isolation; ACP rolling drops</td>
            </tr>
            <tr>
              <td><b>MoE Guardrail</b><br><span style="color:#64748b;font-size:11.5px;">pack-v2 + top-k</span></td>
              <td><code>2611.01909</code><br><code>2612.13386</code></td>
              <td>Protects Encode/Address layers in <code>pack-v2</code>; runtime <code>--moe-top-k</code> + <code>token_alpha</code></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    """
    return wrap_html(body, extra_css)


def chart_architecture() -> str:
    extra_css = """
    .arch-stack { display: flex; flex-direction: column; gap: 16px; }
    .layer {
      background: rgba(17, 24, 39, 0.9);
      border: 1px solid #1f2d42;
      border-radius: 16px;
      padding: 18px 22px;
    }
    .layer-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 12px;
    }
    .layer-title {
      font-size: 13px;
      font-weight: 750;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }
    .layer-note { font-size: 12px; color: #94a3b8; }
    .boxes-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
    .boxes-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
    .box {
      background: rgba(11, 15, 23, 0.85);
      border: 1px solid #26354d;
      border-radius: 12px;
      padding: 13px 15px;
    }
    .box-t {
      font-size: 14px;
      font-weight: 700;
      color: #f8fafc;
      margin-bottom: 5px;
    }
    .box-d {
      font-size: 12.2px;
      color: #94a3b8;
      line-height: 1.42;
    }
    .box-d code, .compare-table code, .cite code, code {
      color: #cbd5e1;
      background: rgba(148, 163, 184, 0.12);
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 11.5px;
      white-space: nowrap;
    }
    .arrow-row {
      display: flex;
      justify-content: center;
      align-items: center;
      gap: 10px;
      color: #475569;
      font-size: 12px;
      font-weight: 600;
      margin: -6px 0;
    }
    .tier-grid {
      display: grid;
      grid-template-columns: 1fr 28px 1fr 28px 1fr;
      align-items: stretch;
      gap: 8px;
    }
    .tier-arrow {
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 20px;
      color: #38bdf8;
      font-weight: 700;
    }
    .tier-box {
      border-radius: 12px;
      padding: 14px 16px;
      background: rgba(11, 15, 23, 0.9);
    }
    """

    body = """
    <div class="header">
      <div>
        <div class="title">M3TiS Engine Architecture</div>
        <div class="subtitle">7 zero-dependency Rust crates · 27 CUDA / C++ kernels · Exclusive 3-tier VRAM ↔ Pinned RAM ↔ NVMe io_uring pool</div>
      </div>
      <div class="pill pill-blue"><span class="pill-dot"></span>Zero 3rd-party crates · Apache 2.0</div>
    </div>

    <div class="arch-stack">
      <div class="layer" style="border-color:rgba(56,189,248,0.35);">
        <div class="layer-head">
          <div class="layer-title" style="color:#38bdf8;">1. Frontends &amp; Local Agent Harness (m3tis-cli · m3tis-acp)</div>
          <div class="layer-note">OpenAI HTTP/SSE · ACP v1 stdio JSON-RPC · Interactive TUI</div>
        </div>
        <div class="boxes-3">
          <div class="box">
            <div class="box-t">m3tis serve (HTTP / SSE)</div>
            <div class="box-d">12-worker decoupled I/O, <code>n=1..=8</code> shared-prefix coalescing, <code>image_url</code> vision, streaming tools, <code>cache_ops</code>, <code>/health</code> &amp; <code>/stats</code>.</div>
          </div>
          <div class="box">
            <div class="box-t">m3tis acp &amp; m3tis tool</div>
            <div class="box-d">ACP v1 coding harness with pinned file tools, bash/Python REPL, code-mode MCP over Unix socket, rolling AKV drops, &amp; auto <code>ark-gdn/</code> discovery.</div>
          </div>
          <div class="box">
            <div class="box-t">metis Picker &amp; Pi Integration</div>
            <div class="box-d">Catalog pull/verify/rm with disk checks, auto-packing, Pi provider sync (<code>pi.dev</code>), and live tok/s + VRAM hit stats bar.</div>
          </div>
        </div>
      </div>

      <div class="arrow-row">▼  Tokenized requests · Multimodal SHA-256 keys · Prefix cache lookup  ▼</div>

      <div class="layer" style="border-color:rgba(52,211,153,0.35);">
        <div class="layer-head">
          <div class="layer-title" style="color:#34d399;">2. Execution, Speculation &amp; Long-Context Memory (m3tis-models · m3tis-cuda)</div>
          <div class="layer-note">8 engine modules (27B–594B) · CUDA Driver Graphs (sm_86)</div>
        </div>
        <div class="boxes-4">
          <div class="box">
            <div class="box-t">Speculative Decoding</div>
            <div class="box-d">DFlash v1/v2, DSpark, MTP, SoloSpec + <b>DICE</b> 52-bit Gumbel-Max (<code>T&gt;0</code>) + <b>HybridSpec</b> Dinkelbach width &amp; 2-launch GDN commit.</div>
          </div>
          <div class="box">
            <div class="box-t">Tiered KV &amp; Offload</div>
            <div class="box-d">Sinks + hot ring + cold <code>WHT-Q4</code> / <code>INT8</code> / <b>StrataFlux</b> / <b>DDR5 Cold-KV</b> (<code>0 MiB</code> cold VRAM) + <b>MFlashKV</b> NVMe doorbells.</div>
          </div>
          <div class="box">
            <div class="box-t">Ark-GDN &amp; AKV Cache Ops</div>
            <div class="box-d"><b>Block-Exit Ark-GDN V3/V4</b> + selective Readers (256K ctx); <b>AKV</b> in-place KV <code>drop</code> + RoPE <code>repos</code> (0 extra VRAM).</div>
          </div>
          <div class="box">
            <div class="box-t">Vision &amp; Routing Controls</div>
            <div class="box-d">On-demand <code>0 MiB</code>-idle <code>Qwen3-VL</code>, <code>Inkling-2</code>, <code>Pixtral</code> &amp; <code>Muse-Glimmer ViT-G/14</code> + LRU cache; <code>B=2..8</code>; <code>--moe-top-k</code>.</div>
          </div>
        </div>
      </div>

      <div class="arrow-row">▼  Exclusive non-duplicating expert placement · Layer-ahead prefetch · Zero-eviction RAM streaming  ▼</div>

      <div class="layer" style="border-color:rgba(167,139,250,0.35);">
        <div class="layer-head">
          <div class="layer-title" style="color:#a78bfa;">3. Exclusive 3-Tier Memory Hierarchy &amp; I/O (m3tis-cache · m3tis-io · m3tis-format)</div>
          <div class="layer-note">No cross-tier duplication · MoE Address-Block precision guardrail</div>
        </div>
        <div class="tier-grid">
          <div class="tier-box" style="border:1px solid rgba(56,189,248,0.45);">
            <div class="box-t" style="color:#38bdf8;">Tier 1 · GPU VRAM (24 GiB)</div>
            <div class="box-d">Hot 3-bit / cold 2-bit split EXL3 slabs, QAD <code>fractional_q4</code> (W4A8), NVFP4/MXFP8, MXFP4, direct <code>cp.async</code> EXL3, FP8 TC, Pi LoRA, active KV &amp; GDN state.</div>
          </div>
          <div class="tier-arrow">⇄</div>
          <div class="tier-box" style="border:1px solid rgba(52,211,153,0.45);">
            <div class="box-t" style="color:#34d399;">Tier 2 · Pinned Host RAM (64 GiB)</div>
            <div class="box-d">Exclusive warm expert pool (zero-NVMe PCIe swap), <b>DDR5 Cold-KV</b> AVX2 SpinPool, <b>StrataFlux</b> <code>+4b</code> refine bank, <code>256 MiB</code> LRU vision cache, PLE <code>RowCache</code>.</div>
          </div>
          <div class="tier-arrow">⇄</div>
          <div class="tier-box" style="border:1px solid rgba(251,191,36,0.45);">
            <div class="box-t" style="color:#fbbf24;">Tier 3 · NVMe Dual io_uring (O_DIRECT)</div>
            <div class="box-d"><code>experts.m3tis</code> (<code>M3TISPK1–4</code>), 48 GiB PLE n-gram (multi-lane 256-SQE), <code>M3TISPFX</code> v2 prefix cache, <code>M3TISWGT</code> v1 weight cache, <code>MFlashKV</code> <code>O_TMPFILE</code>.</div>
          </div>
        </div>
      </div>
    </div>
    """
    return wrap_html(body, extra_css)


def _crop_png_bottom(src: pathlib.Path, dst: pathlib.Path, pad_px: int = 64) -> tuple[int, int]:
    """Zero-dependency PNG bottom trim for uniform #0b0f17 background."""
    raw = src.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat = bytearray()
    w = h = bit_depth = color_type = 0
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bit_depth, color_type = struct.unpack(">IIBB", cdata[:10])
        elif ctype == b"IDAT":
            idat.extend(cdata)
        elif ctype == b"IEND":
            break
    assert bit_depth == 8 and color_type in (2, 6), f"Unexpected PNG format: {bit_depth}/{color_type}"
    bpp = 3 if color_type == 2 else 4
    stride = w * bpp
    decomp = zlib.decompress(bytes(idat))

    # Reconstruct scanlines (standard PNG filters 0..4)
    rows: list[bytearray] = []
    prev = bytearray(stride)
    idx = 0
    for _ in range(h):
        flt = decomp[idx]
        idx += 1
        row = bytearray(decomp[idx : idx + stride])
        idx += stride
        if flt == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:  # Average
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif flt == 4:  # Paeth
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        rows.append(row)
        prev = row

    bg = (11, 15, 23)
    last_y = h - 1
    step = bpp * 4
    for y in range(h - 1, 0, -1):
        row = rows[y]
        found = False
        for i in range(0, stride, step):
            if abs(row[i] - bg[0]) > 4 or abs(row[i + 1] - bg[1]) > 4 or abs(row[i + 2] - bg[2]) > 4:
                found = True
                break
        if found:
            last_y = y
            break
    crop_h = min(h, last_y + pad_px)

    def chunk(ct: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ct + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ct + data + struct.pack(">I", crc)

    # Encode with Sub filter (type 1) for compact file sizes
    enc = bytearray()
    for y in range(crop_h):
        row = rows[y]
        enc.append(1)
        enc.extend(row[:bpp])
        enc.extend(((row[i] - row[i - bpp]) & 0xFF) for i in range(bpp, stride))

    ihdr = struct.pack(">IIBBBBB", w, crop_h, 8, color_type, 0, 0, 0)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(enc), 9)) + chunk(b"IEND", b"")
    dst.write_bytes(out)
    return w, crop_h


def render_png(html_str: str, out_path: pathlib.Path, height_hint: int = 1600) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="m3tis-charts-") as td:
        td_path = pathlib.Path(td)
        html_file = td_path / "chart.html"
        raw_png = td_path / "raw.png"
        html_file.write_text(html_str, encoding="utf-8")

        cmd = [
            "chromium",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size=1400,{height_hint}",
            f"--screenshot={raw_png}",
            html_file.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        w, h = _crop_png_bottom(raw_png, out_path, pad_px=64)
        print(f"Wrote {out_path.relative_to(REPO_ROOT)} ({w}x{h}, {out_path.stat().st_size // 1024} KiB)")


def main() -> None:
    render_png(chart_architecture(), ASSETS_DIR / "architecture.png", height_hint=1150)
    render_png(chart_decode_and_batch(), ASSETS_DIR / "benchmarks.png", height_hint=1250)
    render_png(chart_prefill_and_caches(), ASSETS_DIR / "prefill_and_caches.png", height_hint=1300)
    render_png(chart_long_context_and_spec(), ASSETS_DIR / "long_context_and_spec.png", height_hint=1250)


if __name__ == "__main__":
    main()
