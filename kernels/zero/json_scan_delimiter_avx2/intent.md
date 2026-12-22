# json_scan_delimiter_avx2

Return the index of the first occurrence of a quote or a backslash. Return the input length on a miss. Scan 32 bytes per vector and use BSF only on a nonzero mask.
