## paradigm of LSR

1. [SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking](https://arxiv.org/pdf/2107.05720)

    This paper introduced SPLADE first.SPLADE was competititve to other dense, sparse methods.
    In this paper, pooling method was SUM, and didnt use some learning techniques such as knowledge distillation.

2. [SPLADE v2: Sparse Lexical and Expansion Model for Information Retrieval](https://arxiv.org/pdf/2109.10086)

    This paper improves former SPLADE by some techniques such as new pooling method, and knowledge distillation by Cross Encoder's Margin-MSE.
    Also, it introduced new method which was efficient but still competitive to other retriever, using only doc encoding in terms of SPLADE-doc.

3. [A Unified Framework for Learned Sparse Retrieval](https://arxiv.org/pdf/2303.13416)

    This paper aimed to analyze each LSR components statistically.
    They classified LSR component types by the triplet: (Sparse Encoder, regularization, supervision)
    Additionaly, they conducted systematic analysis against the triplet.

4. [SPLADE-v3: New baselines for SPLADE](https://arxiv.org/pdf/2403.06789)

    They indicated the new SOTA SPLADE model which was trained by better methods.

5. [Understanding Wacky Weights: A Dissection of SPLADE’s Learned Term Importance](https://arxiv.org/pdf/2605.19628)

6. [An Alternative to FLOPS Regularization to Effectively Productionize SPLADE-Doc](https://arxiv.org/pdf/2505.15070)

7. [Effective Inference-Free Retrieval for Learned Sparse Representations](https://hltcoe.jhu.edu/wp-content/uploads/2025/08/2025_SIGIR_Exploring_Expansion_in_LSR.pdf)

8. [End-to-End Query Term Weighting](https://dl.acm.org/doi/pdf/10.1145/3580305.3599815)

9. [Towards Competitive Search Relevance For Inference-Free Learned Sparse Retrievers](https://arxiv.org/pdf/2411.04403)

10. [Efficient Inverted Indexes for Approximate Retrieval over Learned Sparse Representations](https://arxiv.org/pdf/2404.18812)

## Learning strategy

1. [Improving Efficient Neural Ranking Models with Cross-Architecture Knowledge Distillation](https://arxiv.org/pdf/2010.02666)

    Margin-MSE

2. [From Distillation to Hard Negative Sampling: Making Sparse Neural IR Models More Effective](https://arxiv.org/pdf/2205.04733)

    This paper is called SPLADE++.
