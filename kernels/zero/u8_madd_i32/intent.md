# m3tis/u8_madd_i32

Add each unsigned byte times the integer weight `lo + hi` to an i32 accumulator modulo 2^32.
The caller supplies integral f32 parts with exact byte products in the signed i32 range.
When the full weight suffices, `hi` is zero. Otherwise `lo` is the signed remainder
modulo 65536 and `hi` is the remaining multiple of 65536.

The leaf processes complete groups of 16 elements. Rust handles the tail.
