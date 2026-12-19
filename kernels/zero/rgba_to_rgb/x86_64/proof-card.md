# Proof Card — m3tis/rgba_to_rgb

- Verifier: `zero 0.13.0 (linux-x86_64)` (`oracleName`: `builtin-x64`)
- ISA profile: `zerolang-simd-v1`
- Verification mode: `self_verified`
- Code bytes: `167` (`sha256:4894d9db0aa2747c5757b985b084b916b5fcfe3c181b957f2d1480d5bce4b0f1`)
- Instructions: `48`, Loops: `2`, Stack bytes: `0`
- Static checks passed: ISA allowlist, SysV register preservation, bounded memory spans, bounded monotone loops, return range.
- Dynamic test note: `zero 0.13.0` has no built-in case adapter for custom `m3tis/*` IDs (`cases.executed = 0`); runtime functional parity against pure-Rust reference oracles is verified by `cargo test -p m3tis-format`.
