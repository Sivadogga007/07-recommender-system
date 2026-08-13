# Architecture Specification: Recommendation System Full Progression

## 1. System Overview

The **Recommendation System Engine** is a multi-stage machine learning system built in **Python 3.10+** demonstrating the four major architectural generations of industry recommenders on MovieLens interaction data:

```
User Query & Context
         |
         +-------------------------------------------------------------+
         |                                                             |
         v                                                             v
+------------------------------------+       +------------------------------------+
|  Two-Tower Retrieval Model         |       |  Sequential Personalization Model  |
|  - User Tower & Item Tower Vectors |       |  - GRU4Rec Next-Item Sequence      |
|  - Cosine / FAISS Vector Search    |       |  - Short-Term Intent Context       |
+------------------------------------+       +------------------------------------+
                 \                                           /
                  \                                         /
                   v                                       v
         +-------------------------------------------------------------+
         |      Candidate Pool Merger (Top-K Retrived Items)           |
         +-------------------------------------------------------------+
                                       |
                                       v
         +-------------------------------------------------------------+
         |           Second-Stage Deep Ranking Model                   |
         |  - Rescores Top-K Candidates with Heavy Non-Linear MLP     |
         +-------------------------------------------------------------+
                                       |
                                       v
                     Final Ranked Top-K Recommendations
```

---

## 2. Four Architectural Generations

1. **Matrix Factorization (SVD / ALS)**: Solves $R \approx P \cdot Q^T$ via regularized stochastic gradient descent on user/item latent factors.
2. **Neural Collaborative Filtering (NCF)**: Replaces dot products with non-linear multi-layer perceptron (MLP) layers over user and item embeddings.
3. **Two-Tower Candidate Retrieval + Deep Ranking**: Decouples fast candidate generation over the entire catalog ($O(\log N)$ vector search) from heavy candidate rescoring ($O(K)$ deep ranking).
4. **Sequential / Session-Based Personalization (GRU4Rec)**: Recurrent neural network capturing temporal interaction sequences for next-item prediction.
