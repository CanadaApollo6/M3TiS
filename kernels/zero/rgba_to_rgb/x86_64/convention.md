# x86-64 SysV ABI

- `rdi`: `dst: *mut u8` (write, `dst_len` bytes, disjoint from `src`)
- `rsi`: `dst_len: u64` (`>= n_pixels * 3`)
- `rdx`: `src: *const u8` (read, `n_pixels * 4` bytes)
- `rcx`: `n_pixels: u64`
- Requires SSSE3 (`pshufb`); caller gates with `is_x86_feature_detected!("ssse3")`.
