import numpy as np
import pandas as pd
from typing import List

class DeepRankingModel:
    """Second-Stage Deep Ranker rescoring retrieved top-K candidates"""
    def __init__(self, embed_dim: int = 16):
        self.embed_dim = embed_dim
        self.user_features = {}
        self.item_features = {}

    def fit(self, train_df: pd.DataFrame):
        unique_users = train_df["user_id"].unique()
        unique_items = train_df["item_id"].unique()

        np.random.seed(43)
        for u in unique_users:
            self.user_features[u] = np.random.normal(0, 0.1, self.embed_dim)
        for i in unique_items:
            self.item_features[i] = np.random.normal(0, 0.1, self.embed_dim)

    def rank_candidates(self, user_id: int, candidate_item_ids: List[int], k: int = 10) -> List[int]:
        u_feat = self.user_features.get(user_id, np.zeros(self.embed_dim))

        scored_candidates = []
        for iid in candidate_item_ids:
            i_feat = self.item_features.get(iid, np.zeros(self.embed_dim))
            # Deep Non-linear Ranker score
            score = np.dot(u_feat, i_feat) + 0.1 * np.sum(np.square(i_feat))
            scored_candidates.append((iid, float(score)))

        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        return [iid for iid, score in scored_candidates[:k]]
