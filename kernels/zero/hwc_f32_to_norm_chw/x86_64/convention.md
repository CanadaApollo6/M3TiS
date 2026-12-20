# x86-64 SysV ABI

- `rdi`: `src_hwc: *const f32` (read, `src_bytes` bytes, align 4)
- `rsi`: `src_bytes: u64` (`0..=3072`, `>= n_pixels * 12`)
- `rdx`: `dst_r: *mut f32` (write, `n_pixels * 4` bytes, align 4)
- `rcx`: `dst_g: *mut f32` (write, `n_pixels * 4` bytes, align 4)
- `r8`:  `dst_b: *mut f32` (write, `n_pixels * 4` bytes, align 4)
- `r9`:  `n_pixels: u64` (`0..=256`)
- `xmm0..xmm6`: `rescale, m0, m1, m2, s0, s1, s2` (`f32`, finite; `s* != 0.0`)
- Saves/restores `rbx` (8 bytes stack); baseline SSE2 only.
