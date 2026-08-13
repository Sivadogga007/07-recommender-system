import numpy as np
import pandas as pd
from typing import List

class DeepRankingModel:
    """Second-Stage Deep Ranker rescoring retrieved top-K candidates"""
    def __init__(self, embed_dim: int = 16, epochs: int = 10, lr: float = 0.01, reg: float = 0.05):
        self.embed_dim = embed_dim
        self.epochs = epochs
        self.lr = lr
        self.reg = reg
        self.user_map = {}
        self.item_map = {}
        self.P = None
        self.Q = None

    def fit(self, train_df: pd.DataFrame):
        unique_users = train_df["user_id"].unique()
        unique_items = train_df["item_id"].unique()

        self.user_map = {uid: i for i, uid in enumerate(unique_users)}
        self.item_map = {iid: i for i, iid in enumerate(unique_items)}

        n_users = len(unique_users)
        n_items = len(unique_items)

        np.random.seed(43)
        self.P = np.random.normal(0, 0.1, (n_users, self.embed_dim))
        self.Q = np.random.normal(0, 0.1, (n_items, self.embed_dim))

        users = train_df["user_id"].map(self.user_map).values
        items = train_df["item_id"].map(self.item_map).values
        ratings = train_df["rating"].values

        for epoch in range(self.epochs):
            for u, i, r in zip(users, items, ratings):
                pred = np.dot(self.P[u], self.Q[i])
                err = r - pred

                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * self.P[u] - self.reg * self.Q[i])

    def rank_candidates(self, user_id: int, candidate_item_ids: List[int], k: int = 10) -> List[int]:
        u = self.user_map.get(user_id)
        if u is None:
            return candidate_item_ids[:k]

        u_vec = self.P[u]
        scored_candidates = []
        for iid in candidate_item_ids:
            i = self.item_map.get(iid)
            score = float(np.dot(u_vec, self.Q[i])) if i is not None else 0.0
            scored_candidates.append((iid, score))

        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        return [iid for iid, score in scored_candidates[:k]]
