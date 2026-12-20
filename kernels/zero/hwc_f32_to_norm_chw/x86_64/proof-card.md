# Proof Card — m3tis/hwc_f32_to_norm_chw

- Verifier: `zero 0.13.0 (linux-x86_64)` (`oracleName`: `builtin-x64`)
- ISA profile: `zerolang-simd-v1`
- Verification mode: `self_verified`
- Code bytes: `379` (`sha256:61486547875d461efed78ea67c3b3709c0b42795d657225638f95211f492c05b`)
- Instructions: `106`, Loops: `2`, Stack bytes: `8`
- Static checks passed: ISA allowlist, SysV register preservation, bounded memory spans, bounded monotone loops, return range.
- Dynamic test note: `zero 0.13.0` has no built-in case adapter for custom `m3tis/*` IDs (`cases.executed = 0`); runtime functional parity against pure-Rust reference oracles is verified by `cargo test -p m3tis-format`.
