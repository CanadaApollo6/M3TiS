# m3tis/rgba_to_rgb

Pack `n_pixels` RGBA8 pixels (`src`, `4 * n_pixels` bytes) into tightly packed
RGB8 pixels (`dst`, `3 * n_pixels` bytes) by dropping every 4th (alpha) byte.
Processes 4 pixels (16B -> 12B) per iteration via SSSE3 `pshufb` + 8B/4B stores
with zero writes past `3 * n_pixels`.
