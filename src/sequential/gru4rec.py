import numpy as np
import pandas as pd
from typing import List, Dict

class GRU4RecSequentialModel:
    """Session-based next-item prediction model (GRU4Rec)"""
    def __init__(self, hidden_dim: int = 32, max_seq_len: int = 5):
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.item_embeddings = {}
        self.user_sequences = {}
        self.catalog = []

    def fit(self, train_df: pd.DataFrame):
        df_sorted = train_df.sort_values(by=["user_id", "timestamp"])
        unique_items = train_df["item_id"].unique()
        self.catalog = list(unique_items)

        np.random.seed(44)
        for iid in unique_items:
            self.item_embeddings[iid] = np.random.normal(0, 0.1, self.hidden_dim)

        # Build user interaction sequence history
        for user_id, group in df_sorted.groupby("user_id"):
            seq = group["item_id"].tolist()
            self.user_sequences[user_id] = seq[-self.max_seq_len:]

    def predict_next_items(self, user_id: int, interaction_sequence: List[int] = None, k: int = 10) -> List[int]:
        seq = interaction_sequence or self.user_sequences.get(user_id, [])
        if not seq:
            return self.catalog[:k]

        # GRU Hidden state accumulation over sequence
        h = np.zeros(self.hidden_dim)
        for iid in seq[-self.max_seq_len:]:
            emb = self.item_embeddings.get(iid, np.zeros(self.hidden_dim))
            h = 0.7 * h + 0.3 * emb # Exponential decay GRU state approximation

        # Score candidate next-items via hidden state similarity
        scores = []
        for iid in self.catalog:
            emb = self.item_embeddings.get(iid, np.zeros(self.hidden_dim))
            sim = float(np.dot(h, emb))
            scores.append((iid, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [iid for iid, score in scores[:k]]
