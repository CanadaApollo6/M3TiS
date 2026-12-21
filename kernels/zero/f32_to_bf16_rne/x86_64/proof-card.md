# Proof Card — m3tis/f32_to_bf16_rne

- Verifier: `zero 0.13.0 (linux-x86_64)` (`oracleName`: `builtin-x64`)
- ISA profile: `zerolang-simd-v1`
- Verification mode: `self_verified`
- Code bytes: `292` (`sha256:aef20e1bd8425815947ce5333d2048f1c7b071fba14addc823023c0d475bc50a`)
- Instructions: `72`, Loops: `1`, Stack bytes: `0`
- Static checks passed: ISA allowlist, SysV register preservation, bounded memory spans, bounded monotone loops, return range.
- Dynamic test note: `zero 0.13.0` has no built-in case adapter for custom `m3tis/*` IDs (`cases.executed = 0`); runtime functional parity against pure-Rust reference oracles is verified by `cargo test -p m3tis-format`.
