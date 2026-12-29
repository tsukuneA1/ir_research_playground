# Experiment1

## Abstract

First, we investigate raw(no-additional fine tuning) query encoder's contribution.
We fix doc-encoder to SPLADE in this experiment, and investigate 5 patterns as follows to systematically analyze each query encoder's contribution to retrieval performance.

1. no-query expansion, weighting: first, we investigate how it performs without query encoder.This methodology is called SPLADE-doc which is introduced in SPLADE-v2[1]. In this experiment, the weight of every wordpiece token appears in original query is set to 1.
2. only weighting: Next, we add weighting to only words emerged in original query.This aims to analyze the contribution of only weighting not expansion.
3. only expansion: The weight of original tokens are set to 1 if SPLADE project the token's weight to 0 in weighting process. Also the expanded tokens' weights also are set to 1.
4. selective expansion: In contrast to 3, we investigate the effect of tokens appears in original text but assigned zero by SPLADE projection.
5. Full-SPLADE: no need to explain. raw SPLADE.

## Settings

## Results

| Method | MRR@10 |
| --- | ---: |
| `no_query_encoding` | 0.3103 |
| `only_weighting` | 0.3612 |
| `only_expansion` | 0.3125 |
| `selection_only` | 0.3367 |
| `full` | 0.3999 |

## Conclusion

## Reference
- [1 SPLADE v2: Sparse Lexical and Expansion Model for
Information Retrieval
](https://arxiv.org/pdf/2109.10086)
- []
