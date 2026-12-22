# SysV x86-64 (AVX2)

RDI points to RSI writable bytes (3 per pixel). RDX points to 4 bytes per pixel. RCX counts pixels (0 to 1024). R8 points to the 32-byte shuffle mask. Each lane selects [0,1,2,4,5,6,8,9,10,12,13,14], padded with four 0x80 bytes after the low lane indices and before the high lane indices. Output is disjoint from both inputs.
