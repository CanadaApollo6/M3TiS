# x86-64 SysV ABI

- `rdi` points to the source of `n * 4` bytes, aligned to 4 (read).
- `rsi` holds the number of elements `n` in `0..=1024`.
- `rdx` points to a disjoint destination of `n * 1` bytes, aligned to 1 (write).
- `rcx` holds `shift`.
- Requires SSE2.
