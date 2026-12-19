# Proof Card — m3tis/json_scan_str

- Verifier: `zero 0.13.0 (linux-x86_64)` (`oracleName`: `builtin-x64`)
- ISA profile: `zerolang-simd-v1`
- Verification mode: `self_verified`
- Code bytes: `208` (`sha256:22aab2b7e97fce7309eaa8e81e20cf1c80e576ad06a64bb7c8e19e6657d353ca`)
- Instructions: `79`, Loops: `2`, Stack bytes: `0`
- Static checks passed: ISA allowlist, SysV register preservation, bounded memory spans, bounded monotone loops, return range.
- Dynamic test note: `zero 0.13.0` has no built-in case adapter for custom `m3tis/*` IDs (`cases.executed = 0`); runtime functional parity against pure-Rust reference oracles is verified by `cargo test -p m3tis-format`.
