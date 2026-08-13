import numpy as np
import pandas as pd

class MatrixFactorizationFromScratch:
    """Classical SVD Matrix Factorization optimized via SGD from scratch"""
    def __init__(self, num_factors: int = 16, lr: float = 0.01, reg: float = 0.05, epochs: int = 10):
        self.num_factors = num_factors
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.P = None # User latent matrix
        self.Q = None # Item latent matrix
        self.user_map = {}
        self.item_map = {}
        self.global_mean = 0.0

    def fit(self, train_df: pd.DataFrame):
        unique_users = train_df["user_id"].unique()
        unique_items = train_df["item_id"].unique()

        self.user_map = {uid: i for i, uid in enumerate(unique_users)}
        self.item_map = {iid: i for i, iid in enumerate(unique_items)}
        self.global_mean = train_df["rating"].mean()

        n_users = len(unique_users)
        n_items = len(unique_items)

        np.random.seed(42)
        self.P = np.random.normal(0, 0.1, (n_users, self.num_factors))
        self.Q = np.random.normal(0, 0.1, (n_items, self.num_factors))

        users = train_df["user_id"].map(self.user_map).values
        items = train_df["item_id"].map(self.item_map).values
        ratings = train_df["rating"].values

        for epoch in range(self.epochs):
            for u, i, r in zip(users, items, ratings):
                pred = np.dot(self.P[u], self.Q[i])
                err = r - pred

                # SGD Update Rule with L2 Regularization
                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * self.P[u] - self.reg * self.Q[i])

    def predict_rating(self, user_id: int, item_id: int) -> float:
        u = self.user_map.get(user_id)
        i = self.item_map.get(item_id)
        if u is None or i is None:
            return self.global_mean
        return float(np.dot(self.P[u], self.Q[i]))

    def recommend_top_k(self, user_id: int, catalog_items: list, k: int = 10) -> list:
        scores = [(item_id, self.predict_rating(user_id, item_id)) for item_id in catalog_items]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [item_id for item_id, score in scores[:k]]
