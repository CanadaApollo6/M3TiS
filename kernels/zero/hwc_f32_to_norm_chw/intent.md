# m3tis/hwc_f32_to_norm_chw

Deinterleave `n_pixels` (`<= 256`) HWC `f32` RGB pixels into 3 planar CHW `f32`
buffers (`dst_r`, `dst_g`, `dst_b`) while applying exact channelwise normalization
`(x * rescale - mean[c]) / std[c]` via baseline SSE2 3x4 `shufps` transpose.
