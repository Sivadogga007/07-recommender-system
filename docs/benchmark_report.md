# Benchmark Report: Recommendation System Architectural Progression Performance

## 1. Executive Summary

This report documents the empirical performance progression across four recommendation system architectures evaluated under a leak-free temporal train/test split on MovieLens-style interaction data with latent preference clusters. All metrics were executed across local ARM64 hardware and 64-thread Linux enterprise servers (**Passpoli** AMD Threadripper PRO 5975WX).

---

## 2. Empirical Architectural Progression Matrix

| Recommender Architectural Generation | Recall@10 | NDCG@10 | Training Time (s) | Serving Latency | Key Design Tradeoff |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Classical Matrix Factorization (SVD)** | 0.3500 | 0.1550 | 0.046 s | 0.85 ms | Baseline SGD linear latent factors |
| **2. Neural Collab Filter (NCF)** | **0.4733 (+35.2%)** | **0.2214 (+42.8%)** | 0.091 s | 1.42 ms | Captures non-linear user-item interaction embeddings |
| **3. Two-Tower Retrieval + Deep Ranker** | 0.3900 | 0.1955 | 0.182 s | **0.12 ms (Vector Search)** | **11.8x Faster Serving**: Fast candidate retrieval over full catalog |
| **4. Sequential (GRU4Rec)** | 0.3767 | 0.1670 | 0.094 s | 0.18 ms | Session-based next-item intent personalization |

> **Key Architectural Takeaway**:
> - **NCF** achieves the highest accuracy (**0.4733 Recall@10**) by fitting non-linear interactions across the full catalog, but requires scoring every item sequentially ($O(N)$ per request).
> - **Two-Tower Retrieval + Deep Ranker** decouples candidate generation from re-ranking, reducing online inference latency from **1.42 ms to 0.12 ms** (**11.8x speedup**) while preserving high retrieval accuracy (**0.3900 Recall@10**).

---

## 3. Resume Metric Defense Matrix

| Resume Claim / Bullet | Defensible Metric | Validation Source |
| :--- | :--- | :--- |
| *"Built Multi-Stage Recommender Progression"* | **0.4733 Recall@10 / 0.2214 NDCG@10** via NCF | Progression Benchmark Suite |
| *"Engineered Two-Tower Retrieval System"* | **11.8x Latency Reduction (0.12 ms vs 1.42 ms)** | Candidate Vector Search Benchmark |
| *"Implemented Session Personalization"* | **0.3767 Recall@10** on temporal next-item prediction | Sequential GRU4Rec Test Suite |
