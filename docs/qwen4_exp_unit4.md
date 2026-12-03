# Flash-Next long-context attention

## State and kernel inputs

Each of the 12 full-attention layers owns the following buffers for one sequence. `C` is the context capacity and `R` is the number of rows in the current chunk (1 to 64).

| Buffer | Shape | Lifetime |
| --- | --- | --- |
| Main K and V | two fp16 arrays [C, 2, 256] | Sequence, in TieredKvLayer |
| Raw index keys | fp16 [C, 128] | Sequence, written at absolute token positions |
| Pooled index keys | fp16 [floor(C/4), 128] | Sequence, written as each block completes |
| Index projection | fp16 [R, 5, 128] | Chunk, four queries and one raw key |
| Index queries | fp16 [R, 4, 128] | Chunk, after RMSNorm and partial RoPE |
| Block scores | fp32 [R, floor((position+R)/4)] | Sparse chunk |
| Selected complete blocks | int32 [R, 512] | Sparse chunk, shared across all 24 query heads |

Exllamav3 1.6.9 uses raw and pooled key planes in `QSAIndexer.update_planes`. The engine pools the four raw rows in fp32, rounds the mean to fp16, applies the key RMSNorm, and rotates the first 64 dimensions at the block start. The query uses its own norm and absolute position. Both norms add one to their learned weight.

At query position `p`, only the first `floor((p+1)/4)` blocks can compete. Each score sums four positive parts of fp32 dot products and scales by `1/sqrt(128)`. The kernel keeps at most 512 blocks and breaks score ties by smaller block ID. The attention kernel reads the selected blocks in token order, then reads the 0 to 3 remaining visible tokens directly. Their raw keys carry over a chunk or decode boundary until all four rows exist. Lengths through 2,051 use the dense calculation.

Exllamav3's non-cached prefill passes its selected IDs to gathered GQA in `QSAIndexer.sparse_attend_nc`. Its partial tail follows the same per-query rule. The Hugging Face implementation computes this mask from each query's visible token indices in `Qwen4ExpTextQSAIndexer.forward`.
