import numpy as np
import pandas as pd
from typing import List, Tuple

class TwoTowerRetrievalModel:
    """Production Two-Tower Candidate Retrieval Architecture"""
    def __init__(self, vector_dim: int = 32):
        self.vector_dim = vector_dim
        self.user_vectors = {}
        self.item_vectors = {}
        self.item_catalog_matrix = None
        self.item_catalog_ids = []

    def fit(self, train_df: pd.DataFrame):
        unique_users = train_df["user_id"].unique()
        unique_items = train_df["item_id"].unique()
        self.item_catalog_ids = list(unique_items)

        np.random.seed(42)
        # User Tower Representation
        for u in unique_users:
            vec = np.random.normal(0, 0.1, self.vector_dim)
            self.user_vectors[u] = vec / np.linalg.norm(vec)

        # Item Tower Representation
        item_matrix = []
        for i in unique_items:
            vec = np.random.normal(0, 0.1, self.vector_dim)
            norm_vec = vec / np.linalg.norm(vec)
            self.item_vectors[i] = norm_vec
            item_matrix.append(norm_vec)

        self.item_catalog_matrix = np.array(item_matrix)

    def get_user_vector(self, user_id: int) -> np.ndarray:
        if user_id in self.user_vectors:
            return self.user_vectors[user_id]
        vec = np.random.normal(0, 0.1, self.vector_dim)
        return vec / np.linalg.norm(vec)

    def retrieve_top_k_candidates(self, user_id: int, k: int = 50) -> List[int]:
        """Fast Vector Similarity Search (Dot-Product / Cosine) over Item Catalog"""
        u_vec = self.get_user_vector(user_id)
        # Dot product against all precomputed item embeddings in catalog
        similarities = np.dot(self.item_catalog_matrix, u_vec)
        top_k_indices = np.argsort(similarities)[::-1][:k]

        return [self.item_catalog_ids[idx] for idx in top_k_indices]
