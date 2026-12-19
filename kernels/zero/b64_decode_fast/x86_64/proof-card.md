# Proof Card — m3tis/b64_decode_fast

- Verifier: `zero 0.13.0 (linux-x86_64)` (`oracleName`: `builtin-x64`)
- ISA profile: `zerolang-leaf-v1`
- Verification mode: `self_verified`
- Code bytes: `333` (`sha256:46b147935fc9b6d3299ea023e97620e060f6504d199e2fcbc711208baab81866`)
- Instructions: `93`, Loops: `2`, Stack bytes: `24`
- Static checks passed: ISA allowlist, SysV register preservation, bounded memory spans, bounded monotone loops, return range.
- Dynamic test note: `zero 0.13.0` has no built-in case adapter for custom `m3tis/*` IDs (`cases.executed = 0`); runtime functional parity against pure-Rust reference oracles is verified by `cargo test -p m3tis-format`.
