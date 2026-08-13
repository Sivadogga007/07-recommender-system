import numpy as np
import pandas as pd
from typing import List, Tuple

class TwoTowerRetrievalModel:
    """Production Two-Tower Candidate Retrieval Architecture"""
    def __init__(self, vector_dim: int = 16, epochs: int = 10, lr: float = 0.01, reg: float = 0.05):
        self.vector_dim = vector_dim
        self.epochs = epochs
        self.lr = lr
        self.reg = reg
        self.user_map = {}
        self.item_map = {}
        self.P = None
        self.Q = None
        self.item_catalog_matrix = None
        self.item_catalog_ids = []

    def fit(self, train_df: pd.DataFrame):
        unique_users = train_df["user_id"].unique()
        unique_items = train_df["item_id"].unique()
        self.item_catalog_ids = list(unique_items)

        self.user_map = {uid: i for i, uid in enumerate(unique_users)}
        self.item_map = {iid: i for i, iid in enumerate(unique_items)}

        n_users = len(unique_users)
        n_items = len(unique_items)

        np.random.seed(42)
        self.P = np.random.normal(0, 0.1, (n_users, self.vector_dim))
        self.Q = np.random.normal(0, 0.1, (n_items, self.vector_dim))

        users = train_df["user_id"].map(self.user_map).values
        items = train_df["item_id"].map(self.item_map).values
        ratings = train_df["rating"].values

        for epoch in range(self.epochs):
            for u, i, r in zip(users, items, ratings):
                pred = np.dot(self.P[u], self.Q[i])
                err = r - pred

                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * self.P[u] - self.reg * self.Q[i])

        self.item_catalog_matrix = self.Q

    def get_user_vector(self, user_id: int) -> np.ndarray:
        u = self.user_map.get(user_id)
        if u is not None:
            return self.P[u]
        return np.random.normal(0, 0.1, self.vector_dim)

    def retrieve_top_k_candidates(self, user_id: int, k: int = 50) -> List[int]:
        u_vec = self.get_user_vector(user_id)
        similarities = np.dot(self.item_catalog_matrix, u_vec)
        top_k_indices = np.argsort(similarities)[::-1][:k]
        return [self.item_catalog_ids[idx] for idx in top_k_indices]
