import pytest
from src.data_loader import generate_movielens_dataset, temporal_train_test_split
from src.models.matrix_factorization import MatrixFactorizationFromScratch

def test_matrix_factorization_training():
    df = generate_movielens_dataset(num_users=30, num_items=20, num_interactions=300)
    train_df, _ = temporal_train_test_split(df)

    mf = MatrixFactorizationFromScratch(num_factors=8, lr=0.01, epochs=5)
    mf.fit(train_df)

    pred = mf.predict_rating(user_id=1, item_id=1)
    assert isinstance(pred, float)
    assert 0.0 <= pred <= 6.0

    recs = mf.recommend_top_k(user_id=1, catalog_items=list(range(1, 21)), k=5)
    assert len(recs) == 5
