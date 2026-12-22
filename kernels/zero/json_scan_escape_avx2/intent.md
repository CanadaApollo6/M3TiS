# json_scan_escape_avx2

Return the index of the first occurrence of a quote, a backslash, or a byte below 0x20. Return the input length on a miss. Scan 32 bytes per vector and use BSF only on a nonzero mask.
