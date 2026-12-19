# m3tis/json_scan_str

Scan UTF-8 JSON string payload bytes from `buf[0..len]` and return the smallest
index `i <= len` where `buf[i]` is `"` (`0x22`), `\\` (`0x5c`), or `>= 0x80`.
Every byte strictly before the returned index is guaranteed 7-bit ASCII without
string terminators or escape prefixes.
