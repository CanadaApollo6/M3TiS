# x86-64 SysV ABI

- `rdi`: `src: *const u8` (read, `n_quads * 4` bytes)
- `rsi`: `n_quads: u64`
- `rdx`: `dst: *mut u8` (write, `dst_len` bytes, disjoint from `src` and `lut`)
- `rcx`: `dst_len: u64` (`>= n_quads * 3`)
- `r8`: `lut: *const u32` (read, 4096 bytes, 4-byte aligned)
- `rax`: decoded quads `0..=n_quads`
- Saves/restores `rbx`, `r12`, `r13` (24 bytes stack).
