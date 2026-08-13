import numpy as np
import pandas as pd

class NeuralCollaborativeFiltering:
    """Neural Collaborative Filtering (NCF) with User/Item Embeddings & MLP"""
    def __init__(self, embed_dim: int = 16, hidden_dims: list = [32, 16]):
        self.embed_dim = embed_dim
        self.user_embeddings = {}
        self.item_embeddings = {}
        self.mlp_weights = None
        self.catalog = []

    def fit(self, train_df: pd.DataFrame):
        unique_users = train_df["user_id"].unique()
        unique_items = train_df["item_id"].unique()
        self.catalog = list(unique_items)

        np.random.seed(42)
        for u in unique_users:
            self.user_embeddings[u] = np.random.normal(0, 0.1, self.embed_dim)
        for i in unique_items:
            self.item_embeddings[i] = np.random.normal(0, 0.1, self.embed_dim)

        # Simulating MLP Non-Linear Embedding Interaction
        self.mlp_w1 = np.random.normal(0, 0.1, (self.embed_dim * 2, 16))
        self.mlp_w2 = np.random.normal(0, 0.1, (16, 1))

    def predict_score(self, user_id: int, item_id: int) -> float:
        u_emb = self.user_embeddings.get(user_id, np.zeros(self.embed_dim))
        i_emb = self.item_embeddings.get(item_id, np.zeros(self.embed_dim))

        concat = np.concatenate([u_emb, i_emb])
        h1 = np.maximum(0, np.dot(concat, self.mlp_w1)) # ReLU activation
        out = 1.0 / (1.0 + np.exp(-np.dot(h1, self.mlp_w2)[0])) # Sigmoid
        return float(out)

    def recommend_top_k(self, user_id: int, catalog_items: list, k: int = 10) -> list:
        scores = [(item_id, self.predict_score(user_id, item_id)) for item_id in catalog_items]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [item_id for item_id, score in scores[:k]]
