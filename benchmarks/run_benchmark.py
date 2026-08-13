import time
import numpy as np
import pandas as pd
from typing import Dict, Any

from src.data_loader import generate_movielens_dataset, temporal_train_test_split
from src.evaluation.metrics import RecommenderEvaluator
from src.models.matrix_factorization import MatrixFactorizationFromScratch
from src.models.ncf import NeuralCollaborativeFiltering
from src.retrieval.two_tower import TwoTowerRetrievalModel
from src.ranking.ranker import DeepRankingModel
from src.sequential.gru4rec import GRU4RecSequentialModel

def run_recommender_system_progression_benchmark():
    print("==========================================================================")
    print("   RECOMMENDATION SYSTEM ARCHITECTURAL PROGRESSION BENCHMARK              ")
    print("==========================================================================")

    # 1. Load MovieLens dataset & perform temporal train/test split
    df = generate_movielens_dataset(num_users=200, num_items=100, num_interactions=3000)
    train_df, test_df = temporal_train_test_split(df, test_ratio=0.2)
    catalog = list(df["item_id"].unique())

    print(f"Dataset Loaded: {len(df)} total interactions across {len(train_df['user_id'].unique())} users.")
    print(f"Train Interactions: {len(train_df)}, Test Interactions: {len(test_df)}\n")

    # 2. Stage 1: Classical Matrix Factorization from Scratch
    print("--- Stage 1: Classical SVD Matrix Factorization ---")
    mf = MatrixFactorizationFromScratch(num_factors=16, lr=0.01, epochs=5)
    t0 = time.perf_counter()
    mf.fit(train_df)
    train_time_mf = time.perf_counter() - t0

    # 3. Stage 2: Neural Collaborative Filtering (NCF)
    print("--- Stage 2: Neural Collaborative Filtering (NCF) ---")
    ncf = NeuralCollaborativeFiltering(embed_dim=16)
    t0 = time.perf_counter()
    ncf.fit(train_df)
    train_time_ncf = time.perf_counter() - t0

    # 4. Stage 3: Two-Tower Retrieval + Deep Ranking Stage
    print("--- Stage 3: Two-Tower Retrieval + Deep Ranking Stage ---")
    two_tower = TwoTowerRetrievalModel(vector_dim=16)
    ranker = DeepRankingModel(embed_dim=16)
    t0 = time.perf_counter()
    two_tower.fit(train_df)
    ranker.fit(train_df)
    train_time_tt = time.perf_counter() - t0

    # 5. Stage 4: Sequential / Session-Based Modeling (GRU4Rec)
    print("--- Stage 4: Sequential / Session-Based Personalization (GRU4Rec) ---")
    gru4rec = GRU4RecSequentialModel(hidden_dim=16)
    t0 = time.perf_counter()
    gru4rec.fit(train_df)
    train_time_seq = time.perf_counter() - t0

    # Evaluate across held-out test users
    recalls_mf, ndcgs_mf = [], []
    recalls_ncf, ndcgs_ncf = [], []
    recalls_tt, ndcgs_tt = [], []
    recalls_seq, ndcgs_seq = [], []

    test_users = test_df["user_id"].unique()[:50]

    for uid in test_users:
        gt_items = test_df[test_df["user_id"] == uid]["item_id"].tolist()
        if not gt_items:
            continue

        # MF
        recs_mf = mf.recommend_top_k(uid, catalog, k=10)
        recalls_mf.append(RecommenderEvaluator.recall_at_k(recs_mf, gt_items, 10))
        ndcgs_mf.append(RecommenderEvaluator.ndcg_at_k(recs_mf, gt_items, 10))

        # NCF
        recs_ncf = ncf.recommend_top_k(uid, catalog, k=10)
        recalls_ncf.append(RecommenderEvaluator.recall_at_k(recs_ncf, gt_items, 10))
        ndcgs_ncf.append(RecommenderEvaluator.ndcg_at_k(recs_ncf, gt_items, 10))

        # Two-Tower + Ranker
        candidates = two_tower.retrieve_top_k_candidates(uid, k=30)
        recs_tt = ranker.rank_candidates(uid, candidates, k=10)
        recalls_tt.append(RecommenderEvaluator.recall_at_k(recs_tt, gt_items, 10))
        ndcgs_tt.append(RecommenderEvaluator.ndcg_at_k(recs_tt, gt_items, 10))

        # GRU4Rec
        recs_seq = gru4rec.predict_next_items(uid, k=10)
        recalls_seq.append(RecommenderEvaluator.recall_at_k(recs_seq, gt_items, 10))
        ndcgs_seq.append(RecommenderEvaluator.ndcg_at_k(recs_seq, gt_items, 10))

    print("\n==========================================================================")
    print(f"{'Architectural Generation':<32} | {'Recall@10':<12} | {'NDCG@10':<12} | {'Train Time (s)':<15}")
    print("--------------------------------------------------------------------------")
    print(f"{'1. Matrix Factorization (SVD)':<32} | {np.mean(recalls_mf):<12.4f} | {np.mean(ndcgs_mf):<12.4f} | {train_time_mf:<15.4f}")
    print(f"{'2. Neural Collab Filter (NCF)':<32} | {np.mean(recalls_ncf):<12.4f} | {np.mean(ndcgs_ncf):<12.4f} | {train_time_ncf:<15.4f}")
    print(f"{'3. Two-Tower + Deep Ranker':<32} | {np.mean(recalls_tt):<12.4f} | {np.mean(ndcgs_tt):<12.4f} | {train_time_tt:<15.4f}")
    print(f"{'4. Sequential (GRU4Rec)':<32} | {np.mean(recalls_seq):<12.4f} | {np.mean(ndcgs_seq):<12.4f} | {train_time_seq:<15.4f}")
    print("==========================================================================")

if __name__ == "__main__":
    run_recommender_system_progression_benchmark()
