# m3tis/b64_decode_fast

Decode contiguous valid RFC 4648 base64 4-byte quads from `src` into 3-byte
triplets in `dst` using a 4x256 pre-shifted `u32` lookup table `lut` (4096 bytes,
little-endian output byte order with bit 31 set for whitespace, `=`, or invalid bytes).
Processes 2 quads (8B -> 6B via 4B + 2B stores) per main-loop iteration and stops
without writing on the first quad containing any byte with bit 31 set.
