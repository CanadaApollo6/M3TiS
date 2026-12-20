# Proof Card — m3tis/rgb_u8_to_norm_chw_f32

- Verifier: `zero 0.13.0 (linux-x86_64)` (`oracleName`: `builtin-x64`)
- ISA profile: `zerolang-simd-v1`
- Verification mode: `self_verified`
- Code bytes: `480` (`sha256:506a6f4793222a3af1a315123310adc9ac5778c63e9fd7cd6455a133a4333764`)
- Instructions: `124`, Loops: `2`, Stack bytes: `8`
- Static checks passed: ISA allowlist, SysV register preservation, bounded memory spans, bounded monotone loops, return range.
- Dynamic test note: `zero 0.13.0` has no built-in case adapter for custom `m3tis/*` IDs (`cases.executed = 0`); runtime functional parity against pure-Rust reference oracles is verified by `cargo test -p m3tis-format`.
