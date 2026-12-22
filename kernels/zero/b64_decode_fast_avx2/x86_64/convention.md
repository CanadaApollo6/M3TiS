# SysV x86-64 (AVX2)

RDI points to RSI quads (at most 1024). RDX points to RCX writable bytes. R8 points to the normalization, nibble classification, translation and packing tables in zero_kernels.rs. All inputs are disjoint from output. RAX returns quads decoded.
