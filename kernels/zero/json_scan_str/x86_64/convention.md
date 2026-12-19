# x86-64 SysV ABI

- `rdi`: `buf: *const u8` (read, `len` bytes)
- `rsi`: `len: u64`
- `rax`: return offset `0..=len`
- Baseline SSE2 only (no SSSE3/AVX2).
