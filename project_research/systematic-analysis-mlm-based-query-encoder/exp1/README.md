# Experiment1

## Abstract

First, we investigate raw(no-additional fine tuning) query encoder's contribution.
We fix doc-encoder to SPLADE in this experiment, and investigate 4 patterns as follows to systematically analyze each query encoder's contribution to retrieval performance.

1. no-query expansion, weighting: first, we investigate how it performs without query encoder.This methodology is called SPLADE-doc which is introduced in SPLADE-v2[1]
2. only weighting: Next, we add weighting to only words emerged in original query.This aims to analyze the contribution of only weighting not expansion.
3. only expansion:
4. Full-SPLADE:

## Settings

## Reference
- [1 SPLADE v2: Sparse Lexical and Expansion Model for
Information Retrieval
](https://arxiv.org/pdf/2109.10086)
- []
