"""
data_loader.py
--------------
Handles loading the MovieLens 100K dataset, mapping raw 1-based user/item IDs
to contiguous 0-based indices, splitting into train/test sets, and building
sparse adjacency lists so the model only ever iterates over observed ratings.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import os


# Type alias for readability: (neighbor_indices, rating_values)
AdjacencyList = List[Tuple[np.ndarray, np.ndarray]]


def load_split(
    fold: int = 1,
    data_dir: str = "data/",
) -> Tuple[np.ndarray, np.ndarray, int, int, Dict[int, int], Dict[int, int]]:
    """
    Load an official MovieLens 100K 80/20 split (u{fold}.base and u{fold}.test).

    Parameters
    ----------
    fold : int
        Split index in {1, 2, 3, 4, 5}.
    data_dir : str
        Directory containing the extracted MovieLens 100K files.

    Returns
    -------
    train_data : np.ndarray of shape (N_train, 3)
    test_data : np.ndarray of shape (N_test, 3)
        Rows are (user_idx, item_idx, rating) using shared 0-based indices.
    num_users : int
    num_items : int
    user2idx : dict[int, int]
    item2idx : dict[int, int]
    """
    train_df=pd.read_table(os.path.join(data_dir,f"u{fold}.base"),header=None,names=['user_id','item_id','rating','time'])
    test_df=pd.read_table(os.path.join(data_dir,f"u{fold}.test"),header=None,names=['user_id','item_id','rating','time'])
    all_users=sorted(set(train_df['user_id']).union(set(test_df['user_id'])))
    all_items=sorted(set(train_df['item_id']).union(set(test_df['item_id'])))
    num_users=len(all_users)
    num_items=len(all_items)
    user2idx={all_users[i]:i for i in range(num_users)}
    item2idx={all_items[i]:i for i in range(num_items)}
    train_data = np.column_stack([
        train_df["user_id"].map(user2idx).to_numpy(dtype=np.int64),
        train_df["item_id"].map(item2idx).to_numpy(dtype=np.int64),
        train_df["rating"].to_numpy(dtype=np.float64),
    ])
    test_data = np.column_stack([
        test_df["user_id"].map(user2idx).to_numpy(dtype=np.int64),
        test_df["item_id"].map(item2idx).to_numpy(dtype=np.int64),
        test_df["rating"].to_numpy(dtype=np.float64),
    ])
    return train_data, test_data, num_users, num_items, user2idx, item2idx

def build_adjacency(
    train_data: np.ndarray,
    num_users: int,
    num_items: int,
) -> Tuple[AdjacencyList, AdjacencyList]:
    """
    Build sparse adjacency lists from training interactions.

    Instead of storing a dense (m x n) matrix filled with zeros for unwatched
    movies, we store only observed ratings for each user and each item.

    Parameters
    ----------
    train_data : np.ndarray of shape (N_train, 3)
        Training rows of (user_idx, item_idx, rating).
    num_users : int
        Total number of users (m).
    num_items : int
        Total number of items (n).

    Returns
    -------
    user_ratings : list of (np.ndarray, np.ndarray), length num_users
        user_ratings[i] = (item_indices, ratings) rated by user i.
    item_ratings : list of (np.ndarray, np.ndarray), length num_items
        item_ratings[j] = (user_indices, ratings) who rated item j.
    """
    m=num_users;n=num_items
    user_ratings=[[[],[]] for i in range(m)]
    item_ratings=[[[],[]] for i in range(n)]
    for i in range(len(train_data)):
        user,item,rating=train_data[i]
        user=int(user);item=int(item)
        user_ratings[user][0].append(item);user_ratings[user][1].append(rating)
        item_ratings[item][0].append(user);item_ratings[item][1].append(rating)
    for i in range(m):
        item_indices, ratings=user_ratings[i]
        user_ratings[i]=(np.array(item_indices,dtype=np.int64),np.array(ratings,dtype=np.float64))
    for i in range(n):
        user_indices, ratings=item_ratings[i]
        item_ratings[i]=(np.array(user_indices,dtype=np.int64),np.array(ratings,dtype=np.float64))
    return user_ratings,item_ratings

def split_train_val(
    data: np.ndarray,
    val_frac: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Randomly split training interactions into train and validation sets.

    Parameters
    ----------
    data : np.ndarray of shape (N, 3)
        Full training split (e.g., u1.base).
    val_frac : float
        Fraction of rows reserved for validation (default 0.2).
    seed : int
        Random seed for reproducible splits.

    Returns
    -------
    train_split : np.ndarray of shape (N_train, 3)
    val_split : np.ndarray of shape (N_val, 3)
    """
    if not (0.0 < val_frac < 1.0):
        raise ValueError("val_frac must be strictly between 0 and 1.")
    n_val=int(len(data)*val_frac)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(data))
    val_split = data[perm[:n_val]]
    train_split = data[perm[n_val:]]
    return train_split,val_split

if __name__ == "__main__":
    base, test, m, n, u2i, i2i = load_split()
    train_split, val_split = split_train_val(base, val_frac=0.2, seed=42)
    u_adj, i_adj = build_adjacency(train_split, m, n)

    print(f"Users: {m}, Items: {n}, Total ratings: {len(base) + len(test)}")
    print(f"Train: {len(train_split)}, Val: {len(val_split)}, Test: {len(test)}")
    print(f"User 0 rated {len(u_adj[0][0])} movies in train_split.")
    print(f"Item 0 has {len(i_adj[0][0])} ratings in train_split.")