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


# Type alias for readability: (neighbor_indices, rating_values)
AdjacencyList = List[Tuple[np.ndarray, np.ndarray]]


def load_movielens(
    path: str = "data/ml-100k/u.data",
) -> Tuple[np.ndarray, int, int, Dict[int, int], Dict[int, int]]:
    """
    Load MovieLens 100K ratings and remap raw IDs to contiguous 0-based indices.

    Parameters
    ----------
    path : str
        Path to the tab-separated `u.data` file containing columns:
        (user_id, item_id, rating, timestamp).

    Returns
    -------
    interactions : np.ndarray of shape (N, 3)
        Each row is (user_idx, item_idx, rating) with 0-based integer indices.
    num_users : int
        Total number of unique users (m).
    num_items : int
        Total number of unique items (n).
    user2idx : dict[int, int]
        Mapping from raw MovieLens user_id to 0-based matrix row index.
    item2idx : dict[int, int]
        Mapping from raw MovieLens item_id to 0-based matrix column index.
    """
    return 


def train_test_split(
    interactions: np.ndarray,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Randomly split interactions into train and test arrays using a fixed seed.

    Parameters
    ----------
    interactions : np.ndarray of shape (N, 3)
        Array of (user_idx, item_idx, rating) rows.
    test_ratio : float
        Fraction of ratings reserved for testing (default: 0.2).
    seed : int
        Random seed for reproducible splits across hyperparameter sweeps.

    Returns
    -------
    train_data : np.ndarray of shape (N_train, 3)
    test_data : np.ndarray of shape (N_test, 3)
    """
    return 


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
    return


if __name__ == "__main__":
    data, m, n, u2i, i2i = load_movielens()
    train, test = train_test_split(data)
    u_adj, i_adj = build_adjacency(train, m, n)

    print(f"Users: {m}, Items: {n}, Total ratings: {len(data)}")
    print(f"Train: {len(train)}, Test: {len(test)}")
    print(f"User 0 rated {len(u_adj[0][0])} movies in train.")
    print(f"Item 0 has {len(i_adj[0][0])} ratings in train.")