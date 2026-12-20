# m3tis/rgb_u8_to_norm_chw_f32

Deinterleave `n_pixels` (`<= 1024`) packed RGB8 pixels into 3 planar CHW `f32`
buffers (`dst_r`, `dst_g`, `dst_b`) while applying exact channelwise normalization
`(x * rescale - mean[c]) * inv_std[c]` via SSSE3 `pshufb` + SSE2 `cvtdq2ps`.
