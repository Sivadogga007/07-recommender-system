import numpy as np
import pandas as pd
from typing import List, Dict

class RecommenderEvaluator:
    @staticmethod
    def recall_at_k(recommended_items: List[int], ground_truth_items: List[int], k: int) -> float:
        top_k = recommended_items[:k]
        hits = set(top_k).intersection(set(ground_truth_items))
        return len(hits) / len(ground_truth_items) if ground_truth_items else 0.0

    @staticmethod
    def ndcg_at_k(recommended_items: List[int], ground_truth_items: List[int], k: int) -> float:
        top_k = recommended_items[:k]
        gt_set = set(ground_truth_items)
        
        dcg = 0.0
        for i, item in enumerate(top_k):
            if item in gt_set:
                dcg += 1.0 / np.log2(i + 2)

        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(gt_set), k)))
        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def rmse(predictions: np.ndarray, actuals: np.ndarray) -> float:
        return float(np.sqrt(np.mean((predictions - actuals) ** 2)))

    @staticmethod
    def mae(predictions: np.ndarray, actuals: np.ndarray) -> float:
        return float(np.mean(np.abs(predictions - actuals)))
