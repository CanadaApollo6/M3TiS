# rgba_to_rgb_avx2

Drop every fourth byte. Process eight RGBA pixels per iteration, writing exactly 24 RGB bytes. The upper lane overwrites the four unused bytes of the low lane store.
