# SysV x86-64 (AVX2)

RSI is the byte length (0 to 4096) of the source (RDI) and disjoint destination (RDX). RCX holds the previous pixel as a little-endian u32, or zero at row start. R8 supplies three 16-byte shuffle masks for shifting left by 4 and 8 bytes and broadcasting the final pixel.
