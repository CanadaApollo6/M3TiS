# Proof Card — m3tis/u8_madd_i32

- Verifier: `zero 0.13.0 (linux-x86_64)` (`oracleName`: `builtin-x64`)
- ISA profile: `zerolang-simd-v1`
- Verification mode: `self_verified`
- Code bytes: `491` (`sha256:3851a45ad209658d2f7fabc4d333f3a5a770457e4db9996899a04305258c199d`)
- Instructions: `135`, Loops: `2`, Stack bytes: `0`
- Static checks passed: ISA allowlist, SysV register preservation, bounded memory spans, bounded monotone loops, return range.
- Dynamic test note: `zero 0.13.0` has no built-in case adapter for custom `m3tis/*` IDs (`cases.executed = 0`); runtime functional parity against pure-Rust reference oracles is verified by `cargo test -p m3tis-format`.
