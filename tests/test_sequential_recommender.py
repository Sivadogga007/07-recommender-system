import pytest
from src.data_loader import generate_movielens_dataset, temporal_train_test_split
from src.sequential.gru4rec import GRU4RecSequentialModel

def test_gru4rec_next_item_prediction():
    df = generate_movielens_dataset(num_users=30, num_items=25, num_interactions=300)
    train_df, _ = temporal_train_test_split(df)

    model = GRU4RecSequentialModel(hidden_dim=16)
    model.fit(train_df)

    next_items = model.predict_next_items(user_id=1, interaction_sequence=[2, 5, 8], k=5)
    assert len(next_items) == 5
