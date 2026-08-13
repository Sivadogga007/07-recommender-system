import pytest
from src.data_loader import generate_movielens_dataset, temporal_train_test_split
from src.retrieval.two_tower import TwoTowerRetrievalModel

def test_two_tower_retrieval():
    df = generate_movielens_dataset(num_users=40, num_items=30, num_interactions=400)
    train_df, _ = temporal_train_test_split(df)

    two_tower = TwoTowerRetrievalModel(vector_dim=16)
    two_tower.fit(train_df)

    candidates = two_tower.retrieve_top_k_candidates(user_id=1, k=10)
    assert len(candidates) == 10
    assert len(set(candidates)) == 10
