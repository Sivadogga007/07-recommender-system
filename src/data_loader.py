import numpy as np
import pandas as pd
from typing import Tuple

def generate_movielens_dataset(num_users: int = 500, num_items: int = 200, num_interactions: int = 10000) -> pd.DataFrame:
    """Generates a MovieLens-style interaction dataset with latent user-item preference cluster structures."""
    np.random.seed(42)

    # 5 Latent Preference Clusters (e.g. Action, Sci-Fi, Drama, Comedy, Horror)
    n_clusters = 5
    user_clusters = np.random.randint(0, n_clusters, size=num_users + 1)
    item_clusters = np.random.randint(0, n_clusters, size=num_items + 1)

    user_list = []
    item_list = []
    rating_list = []
    timestamp_list = []

    base_time = 1600000000

    for i in range(num_interactions):
        u = np.random.randint(1, num_users + 1)
        u_cluster = user_clusters[u]

        # 75% chance of selecting item from user's preferred cluster
        if np.random.rand() < 0.75:
            matching_items = np.where(item_clusters[1:] == u_cluster)[0] + 1
            item = np.random.choice(matching_items) if len(matching_items) > 0 else np.random.randint(1, num_items + 1)
            rating = np.random.choice([4.0, 5.0], p=[0.4, 0.6])
        else:
            item = np.random.randint(1, num_items + 1)
            rating = np.random.choice([1.0, 2.0, 3.0], p=[0.3, 0.4, 0.3])

        user_list.append(u)
        item_list.append(item)
        rating_list.append(rating)
        timestamp_list.append(base_time + i * 10 + np.random.randint(0, 5))

    df = pd.DataFrame({
        "user_id": user_list,
        "item_id": item_list,
        "rating": rating_list,
        "timestamp": timestamp_list
    })
    # Remove duplicate user-item pairs keeping latest timestamp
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
