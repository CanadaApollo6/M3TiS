# x86-64 SysV ABI

- `rdi` points to the source of `n * 1` bytes, aligned to 1 (read).
- `rsi` holds the number of elements `n` in `0..=1024`.
- `rdx` points to a disjoint destination of `n * 4` bytes, aligned to 4 (readwrite).
- `xmm0` holds `lo`.
- `xmm1` holds `hi`.
- Requires SSSE3.
