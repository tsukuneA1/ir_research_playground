## The LSR paradigm

1. [SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking](https://arxiv.org/pdf/2107.05720)

    This paper introduced SPLADE, which achieved performance comparable to that of other dense and sparse retrieval methods.
    The authors used sum pooling and did not employ techniques such as knowledge distillation.

2. [SPLADE v2: Sparse Lexical and Expansion Model for Information Retrieval](https://arxiv.org/pdf/2109.10086)

    The authors improved the original SPLADE model by introducing a new pooling method and distilling knowledge from a cross-encoder using the Margin-MSE loss.
    They also introduced SPLADE-doc, an efficient variant that encodes only documents and remains competitive with other retrievers.

3. [A Unified Framework for Learned Sparse Retrieval](https://arxiv.org/pdf/2303.13416)

    The authors aimed to statistically analyze each component of LSR.
    They characterized LSR methods using a triplet (sparse encoder, regularization, supervision).
    They then systematically analyzed the components of this triplet.

4. [SPLADE-v3: New baselines for SPLADE](https://arxiv.org/pdf/2403.06789)

    The authors presented SPLADE-v3, a new version of SPLADE trained using improved techniques.

5. [Understanding Wacky Weights: A Dissection of SPLADE’s Learned Term Importance](https://arxiv.org/pdf/2605.19628)

    This paper examined the wackiness of tokens added through LSR expansion.
    Previous studies have noted that these tokens often appear unrelated to the original tokens.
    However, these observations were anecdotal.
    To study this phenomenon systematically, the authors defined wackiness in terms of each token's lexical importance.
    They found that wacky tokens primarily contributed to in-domain retrieval effectiveness.
    After reading the paper, I had some questions about how the authors defined wackiness.
    In my view, calculating wackiness for each topic separately is sufficient. There is no need to aggregate it across all topics or over the entire corpus.

6. [An Alternative to FLOPS Regularization to Effectively Productionize SPLADE-Doc](https://arxiv.org/pdf/2505.15070)

    "Understanding Wacky Weights" cited this paper.
    To address the inefficiency caused by long posting lists, the authors introduced a new regularization method based on document frequency (DF).

7. [Effective Inference-Free Retrieval for Learned Sparse Representations](https://hltcoe.jhu.edu/wp-content/uploads/2025/08/2025_SIGIR_Exploring_Expansion_in_LSR.pdf)

8. [End-to-End Query Term Weighting](https://dl.acm.org/doi/pdf/10.1145/3580305.3599815)

9. [Towards Competitive Search Relevance For Inference-Free Learned Sparse Retrievers](https://arxiv.org/pdf/2411.04403)

10. [Efficient Inverted Indexes for Approximate Retrieval over Learned Sparse Representations](https://arxiv.org/pdf/2404.18812)

## Learning strategies

1. [Improving Efficient Neural Ranking Models with Cross-Architecture Knowledge Distillation](https://arxiv.org/pdf/2010.02666)

    Margin-MSE

2. [From Distillation to Hard Negative Sampling: Making Sparse Neural IR Models More Effective](https://arxiv.org/pdf/2205.04733)

    This paper introduced SPLADE++.
