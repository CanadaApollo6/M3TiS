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


def row_leaf(
    name: str, src_size: int, dst_size: int, setup: str, body: str, *,
    isa: str, access: str, clobbers: list[str], args: list[dict], intent: str, cases: list[dict],
) -> dict:
    """One source and one disjoint destination, with a shared element count."""
    def buffer(reg: str, label: str, width: int, mode: str) -> dict:
        regions = ["scratch", "arena", "framebuf", "stack"]
        if mode == "read":
            regions = ["buf", "rodata"] + regions
        return {
            "reg": reg, "name": label, "kind": "ptr", "access": mode, "regions": regions,
            "span_bytes": {"op": "mul", "a": {"op": "param", "reg": "rsi"}, "b": {"op": "const", "value": width}},
            "align": width, "nullable": False,
        }

    asm = f"""
.intel_syntax noprefix
.text
.globl m3tis_zero_{name}
m3tis_zero_{name}:
    cmp rsi, 16
    jb .Ldone
    lea r9, [rsi - 16]
{setup}
    xor eax, eax
# ALIGN16
.Lsimd:
{body}
    add rax, 16
    cmp rax, r9
    jbe .Lsimd
.Ldone:
    ret
"""
    return {
        "dir": name, "id": f"m3tis/{name}", "symbol": f"m3tis_zero_{name}",
        "isa_profile": "zerolang-simd-v1", "schema": "zerolang-contract-v2", "simd": True,
        "asm": asm,
        "intent": (
            f"# m3tis/{name}\n\n{intent}\n\n"
            "The leaf processes complete groups of 16 elements. Rust handles the tail.\n"
        ),
        "convention": (
            "# x86-64 SysV ABI\n\n"
            f"- `rdi` points to the source of `n * {src_size}` bytes, aligned to {src_size} (read).\n"
            "- `rsi` holds the number of elements `n` in `0..=1024`.\n"
            f"- `rdx` points to a disjoint destination of `n * {dst_size}` bytes, aligned to {dst_size} ({access}).\n"
            + "".join(f"- `{arg['reg']}` holds `{arg['name']}`.\n" for arg in args)
            + f"- Requires {isa}.\n"
        ),
        "params": [
            buffer("rdi", "src", src_size, "read"),
            {"reg": "rsi", "name": "n", "kind": "int", "width": 64, "signed": False, "min": 0, "max": 1024},
            buffer("rdx", "dst", dst_size, access),
            *args,
        ],
        "returns": [],
        "clobbers": ["rax", "r8", "r9", "flags"] + clobbers,
        "memory": {
            "side_effect_class": "mem_write",
            "disjoint_pairs": [["rdx", "rdi"]],
            "writes_only_declared_params": True,
        },
        "termination": {"kind": "bounded_loop", "max_iterations": {"op": "param", "reg": "rsi"}},
        "cases": [{"name": "empty", "n": 0}, *cases],
    }


def row_specs() -> list[dict]:
    # A byte times either signed part is exact in f32. Sum the products in
    # integer lanes so no rounding occurs when the sum needs more than 24 bits.
    madd_setup = """
    shufps xmm0, xmm0, 0
    shufps xmm1, xmm1, 0
    mov r8d, 0x80808001
    shl r8, 32
    mov eax, 0x80808000
    or r8, rax
    movq xmm6, r8
    mov r8d, 0x80808003
    shl r8, 32
    mov eax, 0x80808002
    or r8, rax
    movq xmm7, r8
    movlhps xmm6, xmm7
    movd eax, xmm1
    test eax, eax
    jnz .Lwide
    xor eax, eax
# ALIGN16
.Lsmall:
""" + "".join(f"""
    movd xmm2, dword ptr [rdi + rax + {i}]
    pshufb xmm2, xmm6
    cvtdq2ps xmm2, xmm2
    mulps xmm2, xmm0
    cvttps2dq xmm2, xmm2
    movdqu xmm3, [rdx + rax*4 + {4*i}]
    paddd xmm2, xmm3
    movdqu [rdx + rax*4 + {4*i}], xmm2""" for i in range(0, 16, 4)) + """
    add rax, 16
    cmp rax, r9
    jbe .Lsmall
    ret
.Lwide:"""
    madd = "".join(f"""
    movd xmm2, dword ptr [rdi + rax + {i}]
    pshufb xmm2, xmm6
    cvtdq2ps xmm2, xmm2
    movdqa xmm3, xmm2
    mulps xmm2, xmm0
    mulps xmm3, xmm1
    cvttps2dq xmm2, xmm2
    cvttps2dq xmm3, xmm3
    movdqu xmm4, [rdx + rax*4 + {4*i}]
    paddd xmm2, xmm3
    paddd xmm2, xmm4
    movdqu [rdx + rax*4 + {4*i}], xmm2""" for i in range(0, 16, 4))

    # The v1 profile rejects psrad. Clear discarded bits before conversion,
    # then multiply by 2^-shift. Every unsaturated result is exactly representable.
    pack = """
    packssdw xmm0, xmm1
    packssdw xmm2, xmm3
    packuswb xmm0, xmm2
    movdqu [rdx + rax], xmm0"""
    shift_setup = f"""
    test ecx, ecx
    jnz .Lpositive
    xor eax, eax
# ALIGN16
.Lpack:
    movdqu xmm0, [rdi + rax*4]
    movdqu xmm1, [rdi + rax*4 + 16]
    movdqu xmm2, [rdi + rax*4 + 32]
    movdqu xmm3, [rdi + rax*4 + 48]
{pack}
    add rax, 16
    cmp rax, r9
    jbe .Lpack
    ret
.Lpositive:
    mov r8d, 0xffffffff
    shl r8d, cl
    movd xmm4, r8d
    pshufd xmm4, xmm4, 0
    mov r8d, 127
    sub r8d, ecx
    shl r8d, 23
    movd xmm5, r8d
    pshufd xmm5, xmm5, 0"""
    shift = "".join(f"""
    movdqu xmm{i}, [rdi + rax*4 + {16*i}]
    pand xmm{i}, xmm4
    cvtdq2ps xmm{i}, xmm{i}
    mulps xmm{i}, xmm5
    cvttps2dq xmm{i}, xmm{i}""" for i in range(4)) + pack

    # Extract bit 16 of each dword, add 0x7fff, and zero this bias for NaNs.
    bf16_setup = """
    mov r8d, 1
    movd xmm3, r8d
    pshufd xmm3, xmm3, 0
    mov r8d, 0x7fff
    movd xmm4, r8d
    pshufd xmm4, xmm4, 0
    mov r8d, 0x0f0e0b0a
    shl r8, 32
    mov eax, 0x07060302
    or r8, rax
    movq xmm5, r8"""
    bf16 = "".join(f"""
    movdqu xmm0, [rdi + rax*4 + {i*4}]
    movdqa xmm1, xmm0
    movdqa xmm2, xmm0
    psrldq xmm1, 2
    cmpordps xmm2, xmm2
    pand xmm1, xmm3
    paddd xmm1, xmm4
    pand xmm1, xmm2
    paddd xmm0, xmm1
    pshufb xmm0, xmm5
    movq qword ptr [rdx + rax*2 + {i*2}], xmm0""" for i in range(0, 16, 4))
    return [
        row_leaf(
            "u8_madd_i32", 1, 4, madd_setup, madd, isa="SSSE3", access="readwrite",
            clobbers=ALL_XMMS[:5] + ["xmm6", "xmm7"],
            args=[
                {"reg": "xmm0", "name": "lo", "kind": "f32", "finite_only": True},
                {"reg": "xmm1", "name": "hi", "kind": "f32", "finite_only": True},
            ],
            intent=(
                "Add each unsigned byte times the integer weight `lo + hi` to an i32 accumulator modulo 2^32.\n"
                "The caller supplies integral f32 parts with exact byte products in the signed i32 range.\n"
                "When the full weight suffices, `hi` is zero. Otherwise `lo` is the signed remainder\n"
                "modulo 65536 and `hi` is the remaining multiple of 65536."
            ),
            cases=[
                {"name": "negative", "n": 16, "src": [255] * 16, "lo": -1.0, "hi": 0.0,
                 "dst": [0] * 16, "expected_dst": [-255] * 16},
                {"name": "split", "n": 16, "src": [255] * 16, "lo": 3.0, "hi": 131072.0,
                 "dst": [1] * 16, "expected_dst": [1 + 255 * 131075] * 16},
            ],
        ),
        row_leaf(
            "i32_rshift_clamp_u8", 4, 1, shift_setup, shift, isa="SSE2", access="write",
            clobbers=ALL_XMMS[:6],
            args=[{"reg": "rcx", "name": "shift", "kind": "int", "width": 64, "signed": False, "min": 0, "max": 31}],
            intent=(
                "Clamp each arithmetically right-shifted i32 to [0, 255] for shifts 0 through 31.\n"
                "For zero, pack directly. Otherwise clear the discarded bits, scale by `2^-shift` and saturate.\n"
                "The positive shift keeps the scaled value in i32 range even if conversion rounds up to 2^31."
            ),
            cases=[
                {"name": "zero_shift", "n": 16, "src": [-1, 0, 255, 2147483647] * 4, "shift": 0,
                 "expected_dst": [0, 0, 255, 255] * 4},
                {"name": "saturate", "n": 16, "src": [-1, 0, 255, 512] * 4, "shift": 1,
                 "expected_dst": [0, 0, 127, 255] * 4},
            ],
        ),
        row_leaf(
            "f32_to_bf16_rne", 4, 2, bf16_setup, bf16, isa="SSSE3", access="write",
            clobbers=ALL_XMMS[:6], args=[],
            intent="Round f32 to bfloat16, ties to even. Retain the original upper 16 bits for NaNs.",
            cases=[{"name": "ties_and_nans", "n": 16,
                    "src_bits": ["3f808000", "3f818000", "7fffffff", "ffffffff"] * 4,
                    "expected_dst_bits": ["3f80", "3f82", "7fff", "ffff"] * 4}],
        ),
    ]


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

    # -------------------------------------------------------------------------
    # 5. hwc_f32_to_norm_chw (baseline SSE2, 4 pixels/iter AoS3 -> SoA3 + norm)
    #    rdi = src_hwc (src_bytes = n_pixels * 12 bytes, align 4)
    #    rsi = src_bytes (0..=3072)
    #    rdx = dst_r (n_pixels * 4 bytes, align 4)
    #    rcx = dst_g (n_pixels * 4 bytes, align 4)
    #    r8  = dst_b (n_pixels * 4 bytes, align 4)
    #    r9  = n_pixels (0..=256)
    #    xmm0..xmm6 = rescale, m0, m1, m2, s0, s1, s2 (divides by std[c])
    # -------------------------------------------------------------------------
    hwc_f32_to_norm_chw_asm = r"""
.intel_syntax noprefix
.text
.globl m3tis_zero_hwc_f32_to_norm_chw
m3tis_zero_hwc_f32_to_norm_chw:
    push rbx
    xor eax, eax
    xor r10d, r10d
    test r9, r9
    jz .Ldone
    movdqa xmm8, xmm0
    shufps xmm8, xmm8, 0x00
    movdqa xmm9, xmm1
    shufps xmm9, xmm9, 0x00
    movdqa xmm10, xmm2
    shufps xmm10, xmm10, 0x00
    movdqa xmm11, xmm3
    shufps xmm11, xmm11, 0x00
    movdqa xmm12, xmm4
    shufps xmm12, xmm12, 0x00
    movdqa xmm13, xmm5
    shufps xmm13, xmm13, 0x00
    movdqa xmm14, xmm6
    shufps xmm14, xmm14, 0x00
    cmp r9, 4
    jb .Ltail_check
    cmp rsi, 48
    jb .Ltail_check
    lea r11, [r9 - 4]
    lea rbx, [rsi - 48]
# ALIGN16
.Lsimd:
    cmp rax, r11
    ja .Ltail_check
    cmp r10, rbx
    ja .Ltail_check
    movups xmm0, [rdi + r10]
    movups xmm1, [rdi + r10 + 16]
    movups xmm2, [rdi + r10 + 32]
    movdqa xmm3, xmm1
    shufps xmm3, xmm2, 0x5a
    movdqa xmm4, xmm0
    shufps xmm4, xmm3, 0x8c
    movdqa xmm5, xmm0
    shufps xmm5, xmm1, 0x05
    movdqa xmm6, xmm1
    shufps xmm6, xmm2, 0xaf
    shufps xmm5, xmm6, 0x88
    movdqa xmm6, xmm0
    shufps xmm6, xmm1, 0x5a
    shufps xmm6, xmm2, 0xc8
    mulps xmm4, xmm8
    mulps xmm5, xmm8
    mulps xmm6, xmm8
    subps xmm4, xmm9
    subps xmm5, xmm10
    subps xmm6, xmm11
    divps xmm4, xmm12
    divps xmm5, xmm13
    divps xmm6, xmm14
    movups [rdx + rax*4], xmm4
    movups [rcx + rax*4], xmm5
    movups [r8 + rax*4], xmm6
    add rax, 4
    add r10, 48
    jmp .Lsimd
.Ltail_check:
    cmp rax, r9
    jae .Ldone
    cmp rsi, 12
    jb .Ldone
    lea rbx, [rsi - 12]
# ALIGN16
.Ltail:
    cmp r10, rbx
    ja .Ldone
    movss xmm0, dword ptr [rdi + r10]
    movss xmm1, dword ptr [rdi + r10 + 4]
    movss xmm2, dword ptr [rdi + r10 + 8]
    mulps xmm0, xmm8
    mulps xmm1, xmm8
    mulps xmm2, xmm8
    subps xmm0, xmm9
    subps xmm1, xmm10
    subps xmm2, xmm11
    divps xmm0, xmm12
    divps xmm1, xmm13
    divps xmm2, xmm14
    movss dword ptr [rdx + rax*4], xmm0
    movss dword ptr [rcx + rax*4], xmm1
    movss dword ptr [r8 + rax*4], xmm2
    inc rax
    add r10, 12
    cmp rax, r9
    jb .Ltail
.Ldone:
    pop rbx
    ret
"""

    # -------------------------------------------------------------------------
    # 6. rgb_u8_to_norm_chw_f32 (SSSE3 pshufb + SSE2 cvtdq2ps + mulps/subps)
    #    rdi = src_rgb (src_bytes = n_pixels * 3 bytes, align 1)
    #    rsi = src_bytes (0..=3072)
    #    rdx = dst_r (n_pixels * 4 bytes, align 4)
    #    rcx = dst_g (n_pixels * 4 bytes, align 4)
    #    r8  = dst_b (n_pixels * 4 bytes, align 4)
    #    r9  = n_pixels (0..=1024)
    #    xmm0..xmm6 = rescale, m0, m1, m2, is0, is1, is2
    # -------------------------------------------------------------------------
    rgb_u8_to_norm_chw_f32_asm = r"""
.intel_syntax noprefix
.text
.globl m3tis_zero_rgb_u8_to_norm_chw_f32
m3tis_zero_rgb_u8_to_norm_chw_f32:
    push rbx
    xor eax, eax
    xor r10d, r10d
    test r9, r9
    jz .Ldone
    movdqa xmm8, xmm0
    shufps xmm8, xmm8, 0x00
    movdqa xmm9, xmm1
    shufps xmm9, xmm9, 0x00
    movdqa xmm10, xmm2
    shufps xmm10, xmm10, 0x00
    movdqa xmm11, xmm3
    shufps xmm11, xmm11, 0x00
    movdqa xmm12, xmm4
    shufps xmm12, xmm12, 0x00
    movdqa xmm13, xmm5
    shufps xmm13, xmm13, 0x00
    movdqa xmm14, xmm6
    shufps xmm14, xmm14, 0x00
    cmp r9, 4
    jb .Ltail_check
    cmp rsi, 12
    jb .Ltail_check
    movabs r11, 0x8080800380808000
    movq xmm5, r11
    movabs r11, 0x8080800980808006
    movq xmm3, r11
    movlhps xmm5, xmm3
    movabs r11, 0x8080800480808001
    movq xmm6, r11
    movabs r11, 0x8080800a80808007
    movq xmm3, r11
    movlhps xmm6, xmm3
    movabs r11, 0x8080800580808002
    movq xmm7, r11
    movabs r11, 0x8080800b80808008
    movq xmm3, r11
    movlhps xmm7, xmm3
    lea r11, [r9 - 4]
    lea rbx, [rsi - 12]
# ALIGN16
.Lsimd:
    cmp rax, r11
    ja .Ltail_check
    cmp r10, rbx
    ja .Ltail_check
    movq xmm0, qword ptr [rdi + r10]
    movd xmm3, dword ptr [rdi + r10 + 8]
    movlhps xmm0, xmm3
    movdqa xmm1, xmm0
    movdqa xmm2, xmm0
    pshufb xmm0, xmm5
    pshufb xmm1, xmm6
    pshufb xmm2, xmm7
    cvtdq2ps xmm0, xmm0
    cvtdq2ps xmm1, xmm1
    cvtdq2ps xmm2, xmm2
    mulps xmm0, xmm8
    mulps xmm1, xmm8
    mulps xmm2, xmm8
    subps xmm0, xmm9
    subps xmm1, xmm10
    subps xmm2, xmm11
    mulps xmm0, xmm12
    mulps xmm1, xmm13
    mulps xmm2, xmm14
    movups [rdx + rax*4], xmm0
    movups [rcx + rax*4], xmm1
    movups [r8 + rax*4], xmm2
    add rax, 4
    add r10, 12
    jmp .Lsimd
.Ltail_check:
    cmp rax, r9
    jae .Ldone
    cmp rsi, 3
    jb .Ldone
    lea rbx, [rsi - 3]
# ALIGN16
.Ltail:
    cmp r10, rbx
    ja .Ldone
    movzx r11d, byte ptr [rdi + r10]
    movd xmm0, r11d
    movzx r11d, byte ptr [rdi + r10 + 1]
    movd xmm1, r11d
    movzx r11d, byte ptr [rdi + r10 + 2]
    movd xmm2, r11d
    cvtdq2ps xmm0, xmm0
    cvtdq2ps xmm1, xmm1
    cvtdq2ps xmm2, xmm2
    mulps xmm0, xmm8
    mulps xmm1, xmm8
    mulps xmm2, xmm8
    subps xmm0, xmm9
    subps xmm1, xmm10
    subps xmm2, xmm11
    mulps xmm0, xmm12
    mulps xmm1, xmm13
    mulps xmm2, xmm14
    movss dword ptr [rdx + rax*4], xmm0
    movss dword ptr [rcx + rax*4], xmm1
    movss dword ptr [r8 + rax*4], xmm2
    inc rax
    add r10, 3
    cmp rax, r9
    jb .Ltail
.Ldone:
    pop rbx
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
        {
            "dir": "hwc_f32_to_norm_chw",
            "id": "m3tis/hwc_f32_to_norm_chw",
            "symbol": "m3tis_zero_hwc_f32_to_norm_chw",
            "isa_profile": "zerolang-simd-v1",
            "schema": "zerolang-contract-v2",
            "simd": True,
            "asm": hwc_f32_to_norm_chw_asm,
            "intent": (
                "# m3tis/hwc_f32_to_norm_chw\n\n"
                "Deinterleave `n_pixels` (`<= 256`) HWC `f32` RGB pixels into 3 planar CHW `f32`\n"
                "buffers (`dst_r`, `dst_g`, `dst_b`) while applying exact channelwise normalization\n"
                "`(x * rescale - mean[c]) / std[c]` via baseline SSE2 3x4 `shufps` transpose.\n"
            ),
            "convention": (
                "# x86-64 SysV ABI\n\n"
                "- `rdi`: `src_hwc: *const f32` (read, `src_bytes` bytes, align 4)\n"
                "- `rsi`: `src_bytes: u64` (`0..=3072`, `>= n_pixels * 12`)\n"
                "- `rdx`: `dst_r: *mut f32` (write, `n_pixels * 4` bytes, align 4)\n"
                "- `rcx`: `dst_g: *mut f32` (write, `n_pixels * 4` bytes, align 4)\n"
                "- `r8`:  `dst_b: *mut f32` (write, `n_pixels * 4` bytes, align 4)\n"
                "- `r9`:  `n_pixels: u64` (`0..=256`)\n"
                "- `xmm0..xmm6`: `rescale, m0, m1, m2, s0, s1, s2` (`f32`, finite; `s* != 0.0`)\n"
                "- Saves/restores `rbx` (8 bytes stack); baseline SSE2 only.\n"
            ),
            "params": [
                {
                    "reg": "rdi", "name": "src_hwc", "kind": "ptr", "access": "read",
                    "regions": ["buf", "rodata", "scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "param", "reg": "rsi"},
                    "align": 4, "nullable": False,
                },
                {
                    "reg": "rsi", "name": "src_bytes", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": 3072,
                },
                {
                    "reg": "rdx", "name": "dst_r", "kind": "ptr", "access": "write",
                    "regions": ["scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "mul", "a": {"op": "param", "reg": "r9"}, "b": {"op": "const", "value": 4}},
                    "align": 4, "nullable": False,
                },
                {
                    "reg": "rcx", "name": "dst_g", "kind": "ptr", "access": "write",
                    "regions": ["scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "mul", "a": {"op": "param", "reg": "r9"}, "b": {"op": "const", "value": 4}},
                    "align": 4, "nullable": False,
                },
                {
                    "reg": "r8", "name": "dst_b", "kind": "ptr", "access": "write",
                    "regions": ["scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "mul", "a": {"op": "param", "reg": "r9"}, "b": {"op": "const", "value": 4}},
                    "align": 4, "nullable": False,
                },
                {
                    "reg": "r9", "name": "n_pixels", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": 256,
                },
                {"reg": "xmm0", "name": "rescale", "kind": "f32", "finite_only": True},
                {"reg": "xmm1", "name": "m0", "kind": "f32", "finite_only": True},
                {"reg": "xmm2", "name": "m1", "kind": "f32", "finite_only": True},
                {"reg": "xmm3", "name": "m2", "kind": "f32", "finite_only": True},
                {"reg": "xmm4", "name": "s0", "kind": "f32", "finite_only": True},
                {"reg": "xmm5", "name": "s1", "kind": "f32", "finite_only": True},
                {"reg": "xmm6", "name": "s2", "kind": "f32", "finite_only": True},
            ],
            "returns": [],
            "clobbers": [
                "rax", "r10", "r11", "flags",
                "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
                "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
            ],
            "stack_bytes": 8,
            "memory": {
                "side_effect_class": "mem_write",
                "disjoint_pairs": [
                    ["rdx", "rdi"], ["rdx", "rcx"], ["rdx", "r8"],
                    ["rcx", "rdi"], ["rcx", "r8"],
                    ["r8", "rdi"],
                ],
                "writes_only_declared_params": True,
            },
            "termination": {"kind": "bounded_loop", "max_iterations": {"op": "param", "reg": "r9"}},
            "cases": [
                {
                    "name": "zero_pixels",
                    "n_pixels": 0,
                    "note": "Reference vector; bit-exact differential tests execute in crates/m3tis-format/src/zero_kernels.rs",
                },
                {
                    "name": "five_pixels_exact_div",
                    "n_pixels": 5,
                    "rescale": 0.5,
                    "mean": [1.0, 2.0, 3.0],
                    "std": [2.0, 4.0, 0.5],
                    "src_f32": [2.0, 4.0, 6.0, 6.0, 12.0, 8.0, 10.0, 20.0, 10.0, 14.0, 28.0, 12.0, 18.0, 36.0, 14.0],
                    "expected_dst_r": [0.0, 1.0, 2.0, 3.0, 4.0],
                    "expected_dst_g": [0.0, 1.0, 2.0, 3.0, 4.0],
                    "expected_dst_b": [0.0, 2.0, 4.0, 6.0, 8.0],
                },
            ],
        },
        {
            "dir": "rgb_u8_to_norm_chw_f32",
            "id": "m3tis/rgb_u8_to_norm_chw_f32",
            "symbol": "m3tis_zero_rgb_u8_to_norm_chw_f32",
            "isa_profile": "zerolang-simd-v1",
            "schema": "zerolang-contract-v2",
            "simd": True,
            "asm": rgb_u8_to_norm_chw_f32_asm,
            "intent": (
                "# m3tis/rgb_u8_to_norm_chw_f32\n\n"
                "Deinterleave `n_pixels` (`<= 1024`) packed RGB8 pixels into 3 planar CHW `f32`\n"
                "buffers (`dst_r`, `dst_g`, `dst_b`) while applying exact channelwise normalization\n"
                "`(x * rescale - mean[c]) * inv_std[c]` via SSSE3 `pshufb` + SSE2 `cvtdq2ps`.\n"
            ),
            "convention": (
                "# x86-64 SysV ABI\n\n"
                "- `rdi`: `src_rgb: *const u8` (read, `src_bytes` bytes, align 1)\n"
                "- `rsi`: `src_bytes: u64` (`0..=3072`, `>= n_pixels * 3`)\n"
                "- `rdx`: `dst_r: *mut f32` (write, `n_pixels * 4` bytes, align 4)\n"
                "- `rcx`: `dst_g: *mut f32` (write, `n_pixels * 4` bytes, align 4)\n"
                "- `r8`:  `dst_b: *mut f32` (write, `n_pixels * 4` bytes, align 4)\n"
                "- `r9`:  `n_pixels: u64` (`0..=1024`)\n"
                "- `xmm0..xmm6`: `rescale, m0, m1, m2, is0, is1, is2` (`f32`)\n"
                "- Saves/restores `rbx` (8 bytes stack); requires SSSE3 (`pshufb`).\n"
            ),
            "params": [
                {
                    "reg": "rdi", "name": "src_rgb", "kind": "ptr", "access": "read",
                    "regions": ["buf", "rodata", "scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "param", "reg": "rsi"},
                    "align": 1, "nullable": False,
                },
                {
                    "reg": "rsi", "name": "src_bytes", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": 3072,
                },
                {
                    "reg": "rdx", "name": "dst_r", "kind": "ptr", "access": "write",
                    "regions": ["scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "mul", "a": {"op": "param", "reg": "r9"}, "b": {"op": "const", "value": 4}},
                    "align": 4, "nullable": False,
                },
                {
                    "reg": "rcx", "name": "dst_g", "kind": "ptr", "access": "write",
                    "regions": ["scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "mul", "a": {"op": "param", "reg": "r9"}, "b": {"op": "const", "value": 4}},
                    "align": 4, "nullable": False,
                },
                {
                    "reg": "r8", "name": "dst_b", "kind": "ptr", "access": "write",
                    "regions": ["scratch", "arena", "framebuf", "stack"],
                    "span_bytes": {"op": "mul", "a": {"op": "param", "reg": "r9"}, "b": {"op": "const", "value": 4}},
                    "align": 4, "nullable": False,
                },
                {
                    "reg": "r9", "name": "n_pixels", "kind": "int", "width": 64, "signed": False,
                    "min": 0, "max": 1024,
                },
                {"reg": "xmm0", "name": "rescale", "kind": "f32", "finite_only": True},
                {"reg": "xmm1", "name": "m0", "kind": "f32", "finite_only": True},
                {"reg": "xmm2", "name": "m1", "kind": "f32", "finite_only": True},
                {"reg": "xmm3", "name": "m2", "kind": "f32", "finite_only": True},
                {"reg": "xmm4", "name": "is0", "kind": "f32", "finite_only": True},
                {"reg": "xmm5", "name": "is1", "kind": "f32", "finite_only": True},
                {"reg": "xmm6", "name": "is2", "kind": "f32", "finite_only": True},
            ],
            "returns": [],
            "clobbers": [
                "rax", "r10", "r11", "flags",
                "xmm0", "xmm1", "xmm2", "xmm3", "xmm5", "xmm6", "xmm7",
                "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
            ],
            "stack_bytes": 8,
            "memory": {
                "side_effect_class": "mem_write",
                "disjoint_pairs": [
                    ["rdx", "rdi"], ["rdx", "rcx"], ["rdx", "r8"],
                    ["rcx", "rdi"], ["rcx", "r8"],
                    ["r8", "rdi"],
                ],
                "writes_only_declared_params": True,
            },
            "termination": {"kind": "bounded_loop", "max_iterations": {"op": "param", "reg": "r9"}},
            "cases": [
                {
                    "name": "zero_pixels",
                    "n_pixels": 0,
                    "note": "Reference vector; bit-exact differential tests execute in crates/m3tis-format/src/zero_kernels.rs",
                },
                {
                    "name": "five_pixels_exact_mul",
                    "n_pixels": 5,
                    "rescale": 0.5,
                    "mean": [1.0, 2.0, 3.0],
                    "inv_std": [2.0, 0.5, 4.0],
                    "src_hex": "02040604080a060c0e0810120a1416",
                    "expected_dst_r": [0.0, 2.0, 4.0, 6.0, 8.0],
                    "expected_dst_g": [0.0, 1.0, 2.0, 3.0, 4.0],
                    "expected_dst_b": [0.0, 8.0, 16.0, 24.0, 32.0],
                },
            ],
        },
        *row_specs(),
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
            if r_lint.returncode != 0 or not lint_j.get("ok") or lint_j.get("advisories"):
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
