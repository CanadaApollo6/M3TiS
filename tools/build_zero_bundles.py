#!/usr/bin/env python3
"""Build and formally verify M3TiS ZeroLang 0.13.0 x86-64 leaf bundles.

Generates canonical bundles under `kernels/zero/<name>/`:
  - contract.json
  - manifest.json
  - intent.md
  - tests/public.json
  - x86_64/code.bin
  - x86_64/code.hex
  - x86_64/convention.md
  - x86_64/proof-card.md

Then verifies every bundle with:
  1. `zero lint --file x86_64/code.hex --json`
  2. `zero catalog validate --dir <bundle> --json`
  3. `zero catalog verify --dir <bundle> --json`
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "kernels" / "zero"

ALL_GPRS = [
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "flags",
]
ALL_XMMS = [f"xmm{i}" for i in range(16)]


def find_zero() -> str:
    env = os.environ.get("ZERO_BIN")
    if env and Path(env).is_file():
        return env
    found = shutil.which("zero")
    if found:
        return found
    home_bin = Path.home() / ".zerolang" / "bin" / "zero"
    if home_bin.is_file():
        return str(home_bin)
    raise SystemExit("error: `zero` binary not found (checked $ZERO_BIN, PATH, ~/.zerolang/bin/zero)")


def preserves_for(clobbers: list[str], simd: bool) -> list[str]:
    universe = ALL_GPRS + (ALL_XMMS if simd else [])
    cset = set(clobbers)
    return [r for r in universe if r not in cset]


def assemble_with_nop_align(asm_template: str, td: Path) -> tuple[bytes, str]:
    """Assemble Intel-syntax x86-64 asm, replacing `# ALIGN16` markers with
    explicit 1-byte `0x90` NOPs (ZeroLang forbids `0f 1f` multi-byte NOPs).
    """
    lines = asm_template.splitlines()
    marker_indices = [i for i, ln in enumerate(lines) if ln.strip() == "# ALIGN16"]
    pads = {i: 0 for i in marker_indices}

    # Iteratively settle 1-byte NOP counts left-to-right (at most len(markers)+2 passes).
    for _ in range(len(marker_indices) + 3):
        rendered = []
        for idx, ln in enumerate(lines):
            if idx in pads:
                rendered.append(f"__align_mark_{idx}:")
                if pads[idx] > 0:
                    rendered.append("    .byte " + ", ".join(["0x90"] * pads[idx]))
            else:
                rendered.append(ln)
        src = "\n".join(rendered) + "\n"
        (td / "k.s").write_text(src)
        subprocess.run(["as", "--64", str(td / "k.s"), "-o", str(td / "k.o")], check=True)
        nm = subprocess.run(["nm", "-n", str(td / "k.o")], capture_output=True, text=True, check=True).stdout
        sym_off = {}
        for row in nm.splitlines():
            parts = row.split()
            if len(parts) >= 3 and parts[2].startswith("__align_mark_"):
                sym_off[int(parts[2].split("_")[-1])] = int(parts[0], 16)
        changed = False
        for idx in marker_indices:
            off = sym_off[idx]
            want = (16 - (off % 16)) % 16
            if want != pads[idx]:
                pads[idx] = want
                changed = True
                break  # Re-run because later label offsets shifted.
        if not changed:
            break

    subprocess.run(
        ["objcopy", "-O", "binary", "-j", ".text", str(td / "k.o"), str(td / "code.bin")],
        check=True,
    )
    raw = (td / "code.bin").read_bytes()
    dis = subprocess.run(
        ["objdump", "-d", "-M", "intel", str(td / "k.o")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    hex_lines = []
    for line in dis.splitlines():
        if "\t" in line and ":" in line.split("\t")[0]:
            parts = line.split("\t")
            off = int(parts[0].strip().rstrip(":"), 16)
            bs = parts[1].strip()
            ins = parts[2].strip() if len(parts) > 2 else ""
            # Strip trailing `<symbol+0x...>` annotations and prefix bare hex branch targets with `0x`.
            if " <" in ins:
                ins = ins.split(" <", 1)[0].strip()
            toks = ins.split()
            if len(toks) == 2 and toks[0].startswith("j") and all(c in "0123456789abcdefABCDEF" for c in toks[1]):
                ins = f"{toks[0]} 0x{toks[1]}"
            hex_lines.append(f"{off:04x}: {bs:<24s} ; {ins}")
    return raw, "\n".join(hex_lines) + "\n"


def bundles_spec() -> list[dict]:
    # -------------------------------------------------------------------------
    # 1. json_scan_str (SSE2, baseline x86-64)
    # -------------------------------------------------------------------------
    json_scan_str_asm = r"""
.intel_syntax noprefix
.text
.globl m3tis_zero_json_scan_str
m3tis_zero_json_scan_str:
    xor eax, eax
    cmp rsi, 16
    jb .Lscalar
    mov ecx, 0x22222222
    movd xmm3, ecx
    pshufd xmm3, xmm3, 0x00
    mov ecx, 0x5c5c5c5c
    movd xmm4, ecx
    pshufd xmm4, xmm4, 0x00
    lea r8, [rsi - 16]
# ALIGN16
.Lsimd:
    movdqu xmm0, [rdi + rax]
    movdqa xmm1, xmm0
    pcmpeqb xmm1, xmm3
    movdqa xmm2, xmm0
    pcmpeqb xmm2, xmm4
    por xmm1, xmm2
    pmovmskb ecx, xmm1
    pmovmskb edx, xmm0
    or ecx, edx
    jnz .Lmask
    add rax, 16
    cmp rax, r8
    jbe .Lsimd
.Lscalar:
    cmp rax, rsi
    jae .Ldone
# ALIGN16
.Lscalar_loop:
    movzx ecx, byte ptr [rdi + rax]
    cmp cl, 0x22
    je .Ldone
    cmp cl, 0x5c
    je .Ldone
    test cl, 0x80
    jnz .Ldone
    inc rax
    cmp rax, rsi
    jb .Lscalar_loop
.Ldone:
    ret
.Lmask:
    mov edx, ecx
    shr edx, 8
    lea r9, [rax + 8]
    test cl, cl
    cmovz ecx, edx
    cmovz rax, r9
    mov edx, ecx
    shr edx, 4
    lea r9, [rax + 4]
    test cl, 0x0f
    cmovz ecx, edx
    cmovz rax, r9
    mov edx, ecx
    shr edx, 2
    lea r9, [rax + 2]
    test cl, 0x03
    cmovz ecx, edx
    cmovz rax, r9
    lea r9, [rax + 1]
    test cl, 0x01
    cmovz rax, r9
    ret
"""

    # -------------------------------------------------------------------------
    # 2. json_scan_escape (SSE2, baseline x86-64)
    # -------------------------------------------------------------------------
    json_scan_escape_asm = r"""
.intel_syntax noprefix
.text
.globl m3tis_zero_json_scan_escape
m3tis_zero_json_scan_escape:
    xor eax, eax
    cmp rsi, 16
    jb .Lscalar
    mov ecx, 0x22222222
    movd xmm3, ecx
    pshufd xmm3, xmm3, 0x00
    mov ecx, 0x5c5c5c5c
    movd xmm4, ecx
    pshufd xmm4, xmm4, 0x00
    mov ecx, 0xe0e0e0e0
    movd xmm5, ecx
    pshufd xmm5, xmm5, 0x00
    pxor xmm6, xmm6
    lea r8, [rsi - 16]
# ALIGN16
.Lsimd:
    movdqu xmm0, [rdi + rax]
    movdqa xmm1, xmm0
    pcmpeqb xmm1, xmm3
    movdqa xmm2, xmm0
    pcmpeqb xmm2, xmm4
    por xmm1, xmm2
    pand xmm0, xmm5
    pcmpeqb xmm0, xmm6
    por xmm1, xmm0
    pmovmskb ecx, xmm1
    test ecx, ecx
    jnz .Lmask
    add rax, 16
    cmp rax, r8
    jbe .Lsimd
.Lscalar:
    cmp rax, rsi
    jae .Ldone
# ALIGN16
.Lscalar_loop:
    movzx ecx, byte ptr [rdi + rax]
    cmp cl, 0x22
    je .Ldone
    cmp cl, 0x5c
    je .Ldone
    cmp cl, 0x20
    jb .Ldone
    inc rax
    cmp rax, rsi
    jb .Lscalar_loop
.Ldone:
    ret
.Lmask:
    mov edx, ecx
    shr edx, 8
    lea r9, [rax + 8]
    test cl, cl
    cmovz ecx, edx
    cmovz rax, r9
    mov edx, ecx
    shr edx, 4
    lea r9, [rax + 4]
    test cl, 0x0f
    cmovz ecx, edx
    cmovz rax, r9
    mov edx, ecx
    shr edx, 2
    lea r9, [rax + 2]
    test cl, 0x03
    cmovz ecx, edx
    cmovz rax, r9
    lea r9, [rax + 1]
    test cl, 0x01
    cmovz rax, r9
    ret
"""

    # -------------------------------------------------------------------------
    # 3. b64_decode_fast (2-quad unrolled 4x256 u32 pre-shifted LUT, baseline x86-64)
    #    rdi = src (4 * n_quads bytes)
    #    rsi = n_quads
    #    rdx = dst (dst_len bytes, >= 3 * n_quads)
    #    rcx = dst_len
    #    r8  = lut_u32 (4096 bytes = 4 * 256 * u32: T0..T3 in little-endian output order)
    #    -> rax = decoded quads (0..=n_quads)
    # -------------------------------------------------------------------------
    b64_decode_fast_asm = r"""
.intel_syntax noprefix
.text
.globl m3tis_zero_b64_decode_fast
m3tis_zero_b64_decode_fast:
    push rbx
    push r12
    push r13
    xor eax, eax
    xor r10d, r10d
    cmp rsi, 2
    jb .L1_check
    cmp rcx, 6
    jb .L1_check
    lea r12, [rsi - 2]
    lea r13, [rcx - 6]
# ALIGN16
.L2:
    cmp rax, r12
    ja .L1_check
    cmp r10, r13
    ja .L1_check
    movzx r9d, byte ptr [rdi + rax*4]
    mov r9d, dword ptr [r8 + r9*4]
    movzx r11d, byte ptr [rdi + rax*4 + 1]
    or r9d, dword ptr [r8 + r11*4 + 1024]
    movzx r11d, byte ptr [rdi + rax*4 + 2]
    or r9d, dword ptr [r8 + r11*4 + 2048]
    movzx r11d, byte ptr [rdi + rax*4 + 3]
    or r9d, dword ptr [r8 + r11*4 + 3072]
    movzx ebx, byte ptr [rdi + rax*4 + 4]
    mov ebx, dword ptr [r8 + rbx*4]
    movzx r11d, byte ptr [rdi + rax*4 + 5]
    or ebx, dword ptr [r8 + r11*4 + 1024]
    movzx r11d, byte ptr [rdi + rax*4 + 6]
    or ebx, dword ptr [r8 + r11*4 + 2048]
    movzx r11d, byte ptr [rdi + rax*4 + 7]
    or ebx, dword ptr [r8 + r11*4 + 3072]
    mov r11d, r9d
    or r11d, ebx
    test r11d, r11d
    js .L1_check
    shl rbx, 24
    or r9, rbx
    mov dword ptr [rdx + r10], r9d
    shr r9, 32
    mov word ptr [rdx + r10 + 4], r9w
    add rax, 2
    add r10, 6
    jmp .L2
.L1_check:
    cmp rax, rsi
    jae .Ldone
    cmp rcx, 3
    jb .Ldone
    lea r13, [rcx - 3]
# ALIGN16
.L1:
    cmp r10, r13
    ja .Ldone
    movzx r9d, byte ptr [rdi + rax*4]
    mov r9d, dword ptr [r8 + r9*4]
    movzx r11d, byte ptr [rdi + rax*4 + 1]
    or r9d, dword ptr [r8 + r11*4 + 1024]
    movzx r11d, byte ptr [rdi + rax*4 + 2]
    or r9d, dword ptr [r8 + r11*4 + 2048]
    movzx r11d, byte ptr [rdi + rax*4 + 3]
    or r9d, dword ptr [r8 + r11*4 + 3072]
    test r9d, r9d
    js .Ldone
    mov word ptr [rdx + r10], r9w
    shr r9d, 16
    mov byte ptr [rdx + r10 + 2], r9b
    inc rax
    add r10, 3
    cmp rax, rsi
    jb .L1
.Ldone:
    pop r13
    pop r12
    pop rbx
    ret
"""

    # -------------------------------------------------------------------------
    # 4. rgba_to_rgb (SSSE3 pshufb; caller checks is_x86_feature_detected!("ssse3"))
    #    rdi = dst (dst_len bytes, >= 3 * n_pixels)
    #    rsi = dst_len
    #    rdx = src (4 * n_pixels bytes)
    #    rcx = n_pixels
    # -------------------------------------------------------------------------
    rgba_to_rgb_asm = r"""
.intel_syntax noprefix
.text
.globl m3tis_zero_rgba_to_rgb
m3tis_zero_rgba_to_rgb:
    xor eax, eax
    xor r8d, r8d
    cmp rcx, 4
    jb .Ltail
    cmp rsi, 12
    jb .Ltail
    movabs r9, 0x0908060504020100
    movq xmm1, r9
    movabs r9, 0x808080800e0d0c0a
    movq xmm2, r9
    movlhps xmm1, xmm2
    lea r9, [rcx - 4]
    lea r10, [rsi - 12]
# ALIGN16
.Lsimd:
    cmp rax, r9
    ja .Ltail
    cmp r8, r10
    ja .Ltail
    movdqu xmm0, [rdx + rax*4]
    pshufb xmm0, xmm1
    movq qword ptr [rdi + r8], xmm0
    psrldq xmm0, 8
    movd dword ptr [rdi + r8 + 8], xmm0
    add rax, 4
    add r8, 12
    jmp .Lsimd
.Ltail:
    cmp rax, rcx
    jae .Ldone
    cmp rsi, 3
    jb .Ldone
    lea r10, [rsi - 3]
# ALIGN16
.Ltail_loop:
    cmp r8, r10
    ja .Ldone
    movzx r9d, word ptr [rdx + rax*4]
    mov word ptr [rdi + r8], r9w
    movzx r9d, byte ptr [rdx + rax*4 + 2]
    mov byte ptr [rdi + r8 + 2], r9b
    inc rax
    add r8, 3
    cmp rax, rcx
    jb .Ltail_loop
.Ldone:
    ret
"""

    return [
        {
            "dir": "json_scan_str",
            "id": "m3tis/json_scan_str",
            "symbol": "m3tis_zero_json_scan_str",
            "isa_profile": "zerolang-simd-v1",
            "schema": "zerolang-contract-v2",
            "simd": True,
            "asm": json_scan_str_asm,
            "intent": (
                "# m3tis/json_scan_str\n\n"
                "Scan UTF-8 JSON string payload bytes from `buf[0..len]` and return the smallest\n"
                "index `i <= len` where `buf[i]` is `\"` (`0x22`), `\\\\` (`0x5c`), or `>= 0x80`.\n"
                "Every byte strictly before the returned index is guaranteed 7-bit ASCII without\n"
                "string terminators or escape prefixes.\n"
            ),
            "convention": (
                "# x86-64 SysV ABI\n\n"
                "- `rdi`: `buf: *const u8` (read, `len` bytes)\n"
                "- `rsi`: `len: u64`\n"
                "- `rax`: return offset `0..=len`\n"
                "- Baseline SSE2 only (no SSSE3/AVX2).\n"
            ),
            "params": [
                {
                    "reg": "rdi", "name": "buf", "kind": "ptr", "access": "read",
                    "regions": ["buf", "rodata", "scratch", "arena", "stack"],
                    "span_bytes": {"op": "param", "reg": "rsi"},
                    "align": 1, "nullable": False,
                },
                {
                    "reg": "rsi", "name": "len", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": "profile.max_input_bytes",
                },
            ],
            "returns": [
                {
                    "reg": "rax", "name": "index", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": "profile.max_input_bytes", "max_param": "rsi",
                }
            ],
            "clobbers": ["rax", "rcx", "rdx", "r8", "r9", "flags", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4"],
            "memory": {"side_effect_class": "pure", "disjoint_pairs": [], "writes_only_declared_params": True},
            "termination": {"kind": "bounded_loop", "max_iterations": {"op": "param", "reg": "rsi"}},
            "cases": [
                {"name": "empty", "buf_hex": "22", "buf_offset": 0, "len": 0, "expected_rax": 0},
                {"name": "quote_at_20", "buf_hex": ("a" * 20 + '"rest').encode().hex(), "buf_offset": 0, "len": 25, "expected_rax": 20},
                {"name": "backslash_at_17", "buf_hex": ("b" * 17 + "\\n").encode().hex(), "buf_offset": 0, "len": 19, "expected_rax": 17},
                {"name": "utf8_at_33", "buf_hex": ("c" * 33 + "\xc3\xa9").encode().hex(), "buf_offset": 0, "len": 35, "expected_rax": 33},
                {"name": "clean_32", "buf_hex": ("d" * 32).encode().hex(), "buf_offset": 0, "len": 32, "expected_rax": 32},
            ],
        },
        {
            "dir": "json_scan_escape",
            "id": "m3tis/json_scan_escape",
            "symbol": "m3tis_zero_json_scan_escape",
            "isa_profile": "zerolang-simd-v1",
            "schema": "zerolang-contract-v2",
            "simd": True,
            "asm": json_scan_escape_asm,
            "intent": (
                "# m3tis/json_scan_escape\n\n"
                "Scan UTF-8 string bytes `buf[0..len]` for the first byte requiring JSON escaping:\n"
                "`\"` (`0x22`), `\\\\` (`0x5c`), or ASCII control `< 0x20` (`(b & 0xE0) == 0`).\n"
                "Valid multi-byte UTF-8 (`>= 0x80`) passes through untouched.\n"
            ),
            "convention": (
                "# x86-64 SysV ABI\n\n"
                "- `rdi`: `buf: *const u8` (read, `len` bytes)\n"
                "- `rsi`: `len: u64`\n"
                "- `rax`: return offset `0..=len`\n"
                "- Baseline SSE2 only.\n"
            ),
            "params": [
                {
                    "reg": "rdi", "name": "buf", "kind": "ptr", "access": "read",
                    "regions": ["buf", "rodata", "scratch", "arena", "stack"],
                    "span_bytes": {"op": "param", "reg": "rsi"},
                    "align": 1, "nullable": False,
                },
                {
                    "reg": "rsi", "name": "len", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": "profile.max_input_bytes",
                },
            ],
            "returns": [
                {
                    "reg": "rax", "name": "index", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": "profile.max_input_bytes", "max_param": "rsi",
                }
            ],
            "clobbers": ["rax", "rcx", "rdx", "r8", "r9", "flags", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6"],
            "memory": {"side_effect_class": "pure", "disjoint_pairs": [], "writes_only_declared_params": True},
            "termination": {"kind": "bounded_loop", "max_iterations": {"op": "param", "reg": "rsi"}},
            "cases": [
                {"name": "empty", "buf_hex": "0a", "buf_offset": 0, "len": 0, "expected_rax": 0},
                {"name": "newline_at_19", "buf_hex": ("a" * 19 + "\nxyz").encode().hex(), "buf_offset": 0, "len": 23, "expected_rax": 19},
                {"name": "utf8_pass_ctrl_at_35", "buf_hex": ("x" * 16 + "é" * 9 + "\t").encode().hex(), "buf_offset": 0, "len": 35, "expected_rax": 34},
                {"name": "clean_32", "buf_hex": ("~!" * 16).encode().hex(), "buf_offset": 0, "len": 32, "expected_rax": 32},
            ],
        },
        {
            "dir": "b64_decode_fast",
            "id": "m3tis/b64_decode_fast",
            "symbol": "m3tis_zero_b64_decode_fast",
            "isa_profile": "zerolang-leaf-v1",
            "schema": "zerolang-contract-v1",
            "simd": False,
            "asm": b64_decode_fast_asm,
            "intent": (
                "# m3tis/b64_decode_fast\n\n"
                "Decode contiguous valid RFC 4648 base64 4-byte quads from `src` into 3-byte\n"
                "triplets in `dst` using a 4x256 pre-shifted `u32` lookup table `lut` (4096 bytes,\n"
                "little-endian output byte order with bit 31 set for whitespace, `=`, or invalid bytes).\n"
                "Processes 2 quads (8B -> 6B via 4B + 2B stores) per main-loop iteration and stops\n"
                "without writing on the first quad containing any byte with bit 31 set.\n"
            ),
            "convention": (
                "# x86-64 SysV ABI\n\n"
                "- `rdi`: `src: *const u8` (read, `n_quads * 4` bytes)\n"
                "- `rsi`: `n_quads: u64`\n"
                "- `rdx`: `dst: *mut u8` (write, `dst_len` bytes, disjoint from `src` and `lut`)\n"
                "- `rcx`: `dst_len: u64` (`>= n_quads * 3`)\n"
                "- `r8`: `lut: *const u32` (read, 4096 bytes, 4-byte aligned)\n"
                "- `rax`: decoded quads `0..=n_quads`\n"
                "- Saves/restores `rbx`, `r12`, `r13` (24 bytes stack).\n"
            ),
            "params": [
                {
                    "reg": "rdi", "name": "src", "kind": "ptr", "access": "read",
                    "regions": ["buf", "rodata", "scratch", "arena", "stack"],
                    "span_bytes": {"op": "mul", "a": {"op": "param", "reg": "rsi"}, "b": {"op": "const", "value": 4}},
                    "align": 1, "nullable": False,
                },
                {
                    "reg": "rsi", "name": "n_quads", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": 1024,
                },
                {
                    "reg": "rdx", "name": "dst", "kind": "ptr", "access": "write",
                    "regions": ["scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "param", "reg": "rcx"},
                    "align": 1, "nullable": False,
                },
                {
                    "reg": "rcx", "name": "dst_len", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": 3072,
                },
                {
                    "reg": "r8", "name": "lut", "kind": "ptr", "access": "read",
                    "regions": ["buf", "rodata", "scratch", "arena", "stack"],
                    "span_bytes": {"op": "const", "value": 4096},
                    "align": 4, "nullable": False,
                },
            ],
            "returns": [
                {
                    "reg": "rax", "name": "decoded_quads", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": 1024, "max_param": "rsi",
                }
            ],
            "clobbers": ["rax", "r9", "r10", "r11", "flags"],
            "stack_bytes": 24,
            "memory": {
                "side_effect_class": "mem_write",
                "disjoint_pairs": [["rdx", "rdi"], ["rdx", "r8"]],
                "writes_only_declared_params": True,
            },
            "termination": {"kind": "bounded_loop", "max_iterations": {"op": "param", "reg": "rsi"}},
            "cases": [
                {"name": "zero_quads", "n_quads": 0, "expected_rax": 0},
                {"name": "hello_world_3_quads", "src_ascii": "SGVsbG8sIFdv", "expected_dst_ascii": "Hello, Wo", "expected_rax": 3},
                {"name": "stops_at_padding", "src_ascii": "SGVsIQ==", "expected_dst_ascii": "Hel", "expected_rax": 1},
            ],
        },
        {
            "dir": "rgba_to_rgb",
            "id": "m3tis/rgba_to_rgb",
            "symbol": "m3tis_zero_rgba_to_rgb",
            "isa_profile": "zerolang-simd-v1",
            "schema": "zerolang-contract-v2",
            "simd": True,
            "asm": rgba_to_rgb_asm,
            "intent": (
                "# m3tis/rgba_to_rgb\n\n"
                "Pack `n_pixels` RGBA8 pixels (`src`, `4 * n_pixels` bytes) into tightly packed\n"
                "RGB8 pixels (`dst`, `3 * n_pixels` bytes) by dropping every 4th (alpha) byte.\n"
                "Processes 4 pixels (16B -> 12B) per iteration via SSSE3 `pshufb` + 8B/4B stores\n"
                "with zero writes past `3 * n_pixels`.\n"
            ),
            "convention": (
                "# x86-64 SysV ABI\n\n"
                "- `rdi`: `dst: *mut u8` (write, `dst_len` bytes, disjoint from `src`)\n"
                "- `rsi`: `dst_len: u64` (`>= n_pixels * 3`)\n"
                "- `rdx`: `src: *const u8` (read, `n_pixels * 4` bytes)\n"
                "- `rcx`: `n_pixels: u64`\n"
                "- Requires SSSE3 (`pshufb`); caller gates with `is_x86_feature_detected!(\"ssse3\")`.\n"
            ),
            "params": [
                {
                    "reg": "rdi", "name": "dst", "kind": "ptr", "access": "write",
                    "regions": ["scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "param", "reg": "rsi"},
                    "align": 1, "nullable": False,
                },
                {
                    "reg": "rsi", "name": "dst_len", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": 3072,
                },
                {
                    "reg": "rdx", "name": "src", "kind": "ptr", "access": "read",
                    "regions": ["buf", "rodata", "scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "mul", "a": {"op": "param", "reg": "rcx"}, "b": {"op": "const", "value": 4}},
                    "align": 1, "nullable": False,
                },
                {
                    "reg": "rcx", "name": "n_pixels", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": 1024,
                },
            ],
            "returns": [],
            "clobbers": ["rax", "r8", "r9", "r10", "flags", "xmm0", "xmm1", "xmm2"],
            "memory": {
                "side_effect_class": "mem_write",
                "disjoint_pairs": [["rdi", "rdx"]],
                "writes_only_declared_params": True,
            },
            "termination": {"kind": "bounded_loop", "max_iterations": {"op": "param", "reg": "rcx"}},
            "cases": [
                {"name": "zero_pixels", "n_pixels": 0},
                {"name": "five_pixels", "n_pixels": 5, "src_hex": "010203ff040506fe070809fd0a0b0cfc0d0e0ffb", "expected_dst_hex": "0102030405060708090a0b0c0d0e0f"},
            ],
        },
    ]


def build_and_verify_all() -> None:
    zero = find_zero()
    ver = subprocess.run([zero, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    print(f"Using {ver} ({zero})")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    for spec in bundles_spec():
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            raw, code_hex = assemble_with_nop_align(spec["asm"], td)
            sha = "sha256:" + hashlib.sha256(raw).hexdigest()

            bdir = OUT_ROOT / spec["dir"]
            (bdir / "x86_64").mkdir(parents=True, exist_ok=True)
            (bdir / "tests").mkdir(parents=True, exist_ok=True)
            (bdir / "x86_64" / "code.bin").write_bytes(raw)
            (bdir / "x86_64" / "code.hex").write_text(code_hex)
            (bdir / "intent.md").write_text(spec["intent"])
            (bdir / "x86_64" / "convention.md").write_text(spec["convention"])
            (bdir / "tests" / "public.json").write_text(
                json.dumps({"cases": spec["cases"]}, indent=2) + "\n"
            )

            contract = {
                "schema": spec["schema"],
                "id": spec["id"],
                "version": "0.1.0",
                "target": "linux-x86_64",
                "isa_profile": spec["isa_profile"],
                "verification_mode": "self_verified",
                "code_sha256": sha,
                "code_bytes": len(raw),
                "rodata": None,
                "allowed_entry_offsets": [0],
                "abi": {
                    "params": spec["params"],
                    "returns": spec["returns"],
                    "clobbers": spec["clobbers"],
                    "preserves": preserves_for(spec["clobbers"], spec["simd"]),
                    "stack_bytes": spec.get("stack_bytes", 0),
                    "stack_align": 8,
                },
                "memory": spec["memory"],
                "termination": spec["termination"],
            }
            (bdir / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")

            # Preliminary proof-card before running verify; update after verify with exact facts.
            def write_manifest_and_proof(facts: dict | None = None) -> str:
                if facts is None:
                    card = f"# Proof Card — {spec['id']}\n\nPending verification with `{ver}`.\n"
                else:
                    card = (
                        f"# Proof Card — {spec['id']}\n\n"
                        f"- Verifier: `{ver}` (`oracleName`: `{facts['oracleName']}`)\n"
                        f"- ISA profile: `{facts['isaProfile']}`\n"
                        f"- Verification mode: `{facts['verificationMode']}`\n"
                        f"- Code bytes: `{facts['bytes']}` (`{sha}`)\n"
                        f"- Instructions: `{facts['instructions']}`, Loops: `{facts['loops']}`, Stack bytes: `{facts['stackBytes']}`\n"
                        f"- Static checks passed: ISA allowlist, SysV register preservation, bounded memory spans, bounded monotone loops, return range.\n"
                        f"- Dynamic test note: `zero 0.13.0` has no built-in case adapter for custom `m3tis/*` IDs (`cases.executed = 0`); runtime functional parity against pure-Rust reference oracles is verified by `cargo test -p m3tis-format`.\n"
                    )
                (bdir / "x86_64" / "proof-card.md").write_text(card)
                rel_files = sorted([
                    "contract.json",
                    "intent.md",
                    "tests/public.json",
                    "x86_64/code.bin",
                    "x86_64/code.hex",
                    "x86_64/convention.md",
                    "x86_64/proof-card.md",
                ])
                files = {
                    rel: "sha256:" + hashlib.sha256((bdir / rel).read_bytes()).hexdigest()
                    for rel in rel_files
                }
                bundle_digest = "sha256:" + hashlib.sha256(
                    "".join(f"{k} {v}\n" for k, v in sorted(files.items())).encode()
                ).hexdigest()
                manifest = {
                    "schema": "zerolang-manifest-v1",
                    "id": spec["id"],
                    "version": "0.1.0",
                    "files": files,
                    "bundle_digest": bundle_digest,
                }
                (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                return bundle_digest

            write_manifest_and_proof(None)

            # 1. Lint code.hex
            r_lint = subprocess.run(
                [zero, "lint", "--file", str(bdir / "x86_64" / "code.hex"), "--json"],
                capture_output=True, text=True,
            )
            lint_j = json.loads(r_lint.stdout)
            if r_lint.returncode != 0 or not lint_j.get("ok"):
                print(f"FAIL lint {spec['id']}:\n{r_lint.stdout}")
                sys.exit(1)

            # 2. Verify contract (pass 1 to get exact facts)
            r_ver1 = subprocess.run(
                [zero, "catalog", "verify", "--dir", str(bdir), "--json"],
                capture_output=True, text=True,
            )
            ver1_j = json.loads(r_ver1.stdout)
            if r_ver1.returncode != 0 or not ver1_j.get("ok"):
                print(f"FAIL verify {spec['id']}:\n{r_ver1.stdout}")
                sys.exit(1)

            # 3. Write final proof-card with verified facts + re-seal manifest + re-validate & re-verify
            bd = write_manifest_and_proof(ver1_j["facts"])
            r_val = subprocess.run(
                [zero, "catalog", "validate", "--dir", str(bdir), "--json"],
                capture_output=True, text=True,
            )
            val_j = json.loads(r_val.stdout)
            if r_val.returncode != 0 or not val_j.get("ok"):
                print(f"FAIL validate {spec['id']}:\n{r_val.stdout}")
                sys.exit(1)

            r_ver2 = subprocess.run(
                [zero, "catalog", "verify", "--dir", str(bdir), "--json"],
                capture_output=True, text=True,
            )
            ver2_j = json.loads(r_ver2.stdout)
            if r_ver2.returncode != 0 or not ver2_j.get("ok"):
                print(f"FAIL final verify {spec['id']}:\n{r_ver2.stdout}")
                sys.exit(1)

            f = ver2_j["facts"]
            adv = len(lint_j.get("advisories", []))
            print(
                f"OK  {spec['id']:28s} {f['isaProfile']:17s} "
                f"{f['bytes']:3d}B {f['instructions']:2d} insns {f['loops']} loops "
                f"lint_adv={adv} digest={bd[:19]}..."
            )


if __name__ == "__main__":
    build_and_verify_all()
