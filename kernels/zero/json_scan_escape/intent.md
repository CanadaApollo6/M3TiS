# m3tis/json_scan_escape

Scan UTF-8 string bytes `buf[0..len]` for the first byte requiring JSON escaping:
`"` (`0x22`), `\\` (`0x5c`), or ASCII control `< 0x20` (`(b & 0xE0) == 0`).
Valid multi-byte UTF-8 (`>= 0x80`) passes through untouched.
