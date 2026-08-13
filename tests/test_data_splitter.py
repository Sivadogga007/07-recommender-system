import pytest
from src.data_loader import generate_movielens_dataset, temporal_train_test_split

def test_temporal_train_test_split_no_leakage():
    df = generate_movielens_dataset(num_users=50, num_items=30, num_interactions=500)
    train_df, test_df = temporal_train_test_split(df, test_ratio=0.2)

    assert len(train_df) + len(test_df) == len(df)

    # Verify for each user, max timestamp in train <= min timestamp in test
    for uid in test_df["user_id"].unique():
        user_train = train_df[train_df["user_id"] == uid]
        user_test = test_df[test_df["user_id"] == uid]

        if not user_train.empty and not user_test.empty:
            max_train_ts = user_train["timestamp"].max()
            min_test_ts = user_test["timestamp"].min()
            assert max_train_ts <= min_test_ts
