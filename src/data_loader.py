import numpy as np
import pandas as pd
from typing import Tuple

def generate_movielens_dataset(num_users: int = 500, num_items: int = 200, num_interactions: int = 10000) -> pd.DataFrame:
    """Generates a synthetic MovieLens interaction dataset (user_id, item_id, rating, timestamp)"""
    np.random.seed(42)
    user_ids = np.random.randint(1, num_users + 1, size=num_interactions)
    item_ids = np.random.randint(1, num_items + 1, size=num_interactions)
    ratings = np.random.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=num_interactions, p=[0.1, 0.1, 0.2, 0.3, 0.3])
    timestamps = np.sort(np.random.randint(1600000000, 1700000000, size=num_interactions))

    df = pd.DataFrame({
        "user_id": user_ids,
        "item_id": item_ids,
        "rating": ratings,
        "timestamp": timestamps
    })
    # Remove duplicates keeping latest timestamp
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="last").reset_index(drop=True)
    return df

def temporal_train_test_split(df: pd.DataFrame, test_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Temporally-aware train/test split:
    For each user, earlier interactions -> Train set, later interactions -> Test set (Zero Future Leakage).
    """
    df_sorted = df.sort_values(by=["user_id", "timestamp"]).reset_index(drop=True)
    
    train_list = []
    test_list = []

    for user_id, group in df_sorted.groupby("user_id"):
        n_user = len(group)
        if n_user < 2:
            train_list.append(group)
        else:
            n_test = max(1, int(n_user * test_ratio))
            train_list.append(group.iloc[:-n_test])
            test_list.append(group.iloc[-n_test:])

    train_df = pd.concat(train_list).reset_index(drop=True)
    test_df = pd.concat(test_list).reset_index(drop=True) if test_list else pd.DataFrame()
    return train_df, test_df
