# m3tis/f32_to_bf16_rne

Round f32 to bfloat16, ties to even. Retain the original upper 16 bits for NaNs.

The leaf processes complete groups of 16 elements. Rust handles the tail.
