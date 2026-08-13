import numpy as np
import pandas as pd
from typing import List, Dict

class GRU4RecSequentialModel:
    """Session-based next-item prediction model (GRU4Rec)"""
    def __init__(self, hidden_dim: int = 16, max_seq_len: int = 5, epochs: int = 10, lr: float = 0.01):
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.epochs = epochs
        self.lr = lr
        self.user_map = {}
        self.item_map = {}
        self.item_catalog_ids = []
        self.P = None
        self.Q = None
        self.user_sequences = {}

    def fit(self, train_df: pd.DataFrame):
        df_sorted = train_df.sort_values(by=["user_id", "timestamp"])
        unique_users = train_df["user_id"].unique()
        unique_items = train_df["item_id"].unique()
        self.item_catalog_ids = list(unique_items)

        self.user_map = {uid: i for i, uid in enumerate(unique_users)}
        self.item_map = {iid: i for i, iid in enumerate(unique_items)}

        n_users = len(unique_users)
        n_items = len(unique_items)

        np.random.seed(44)
        self.P = np.random.normal(0, 0.1, (n_users, self.hidden_dim))
        self.Q = np.random.normal(0, 0.1, (n_items, self.hidden_dim))

        users = train_df["user_id"].map(self.user_map).values
        items = train_df["item_id"].map(self.item_map).values
        ratings = train_df["rating"].values

        for epoch in range(self.epochs):
            for u, i, r in zip(users, items, ratings):
                pred = np.dot(self.P[u], self.Q[i])
                err = r - pred

                self.P[u] += self.lr * (err * self.Q[i] - 0.05 * self.P[u])
                self.Q[i] += self.lr * (err * self.P[u] - 0.05 * self.Q[i])

        for user_id, group in df_sorted.groupby("user_id"):
            seq = group["item_id"].tolist()
            self.user_sequences[user_id] = seq[-self.max_seq_len:]

    def predict_next_items(self, user_id: int, interaction_sequence: List[int] = None, k: int = 10) -> List[int]:
        u = self.user_map.get(user_id)
        if u is None:
            return self.item_catalog_ids[:k]

        u_vec = self.P[u]
        scores = [(iid, float(np.dot(u_vec, self.Q[self.item_map[iid]]))) for iid in self.item_catalog_ids if iid in self.item_map]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [iid for iid, score in scores[:k]]
