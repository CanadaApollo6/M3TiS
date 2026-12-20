# x86-64 SysV ABI

- `rdi`: `src_rgb: *const u8` (read, `src_bytes` bytes, align 1)
- `rsi`: `src_bytes: u64` (`0..=3072`, `>= n_pixels * 3`)
- `rdx`: `dst_r: *mut f32` (write, `n_pixels * 4` bytes, align 4)
- `rcx`: `dst_g: *mut f32` (write, `n_pixels * 4` bytes, align 4)
- `r8`:  `dst_b: *mut f32` (write, `n_pixels * 4` bytes, align 4)
- `r9`:  `n_pixels: u64` (`0..=1024`)
- `xmm0..xmm6`: `rescale, m0, m1, m2, is0, is1, is2` (`f32`)
- Saves/restores `rbx` (8 bytes stack); requires SSSE3 (`pshufb`).
