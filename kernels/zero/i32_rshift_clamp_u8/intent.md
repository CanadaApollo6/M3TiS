# m3tis/i32_rshift_clamp_u8

Clamp each arithmetically right-shifted i32 to [0, 255] for shifts 0 through 31.
For zero, pack directly. Otherwise clear the discarded bits, scale by `2^-shift` and saturate.
The positive shift keeps the scaled value in i32 range even if conversion rounds up to 2^31.

The leaf processes complete groups of 16 elements. Rust handles the tail.
