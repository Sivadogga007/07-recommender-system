import numpy as np
import pandas as pd
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data_loader import generate_movielens_dataset, temporal_train_test_split
from src.retrieval.two_tower import TwoTowerRetrievalModel
from src.ranking.ranker import DeepRankingModel
from src.sequential.gru4rec import GRU4RecSequentialModel

app = FastAPI(title="Recommendation System Serving API")

# Initialize models
df = generate_movielens_dataset(num_users=200, num_items=100, num_interactions=3000)
train_df, _ = temporal_train_test_split(df)

two_tower = TwoTowerRetrievalModel(vector_dim=16)
two_tower.fit(train_df)

ranker = DeepRankingModel(embed_dim=16)
ranker.fit(train_df)

sequential_model = GRU4RecSequentialModel(hidden_dim=16)
sequential_model.fit(train_df)

class RecommendRequest(BaseModel):
    user_id: int
    top_k: int = Field(default=10, ge=1, le=50)
    session_history: Optional[List[int]] = None

class RecommendResponse(BaseModel):
    user_id: int
    recommendations: List[int]
    retrieved_candidate_count: int

@app.post("/recommend", response_model=RecommendResponse)
async def get_recommendations(req: RecommendRequest):
    # 1. Candidate Retrieval Stage (Two-Tower Model)
    candidates = two_tower.retrieve_top_k_candidates(req.user_id, k=30)
    
    # 2. Sequential Context Injection (if session history provided)
    if req.session_history:
        seq_candidates = sequential_model.predict_next_items(req.user_id, req.session_history, k=15)
        candidates = list(set(candidates + seq_candidates))

    # 3. Second-Stage Deep Ranking
    ranked_items = ranker.rank_candidates(req.user_id, candidates, k=req.top_k)

    return RecommendResponse(
        user_id=req.user_id,
        recommendations=ranked_items,
        retrieved_candidate_count=len(candidates)
    )

@app.post("/retrieve")
async def retrieve_candidates(user_id: int, top_k: int = 30):
    candidates = two_tower.retrieve_top_k_candidates(user_id, k=top_k)
    return {"user_id": user_id, "retrieved_candidates": candidates}
