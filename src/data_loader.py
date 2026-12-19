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


def load_split(
    fold: int = 1,
    data_dir: str = "data/ml-100k",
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
    train, test, m, n, u2i, i2i = load_split()
    u_adj, i_adj = build_adjacency(train, m, n)
    # print(f"Users: {m}, Items: {n}, Total ratings: {len(data)}")
    print(f"Train: {len(train)}, Test: {len(test)}")
    print(f"User 0 rated {len(u_adj[0][0])} movies in train.")
    print(f"Item 0 has {len(i_adj[0][0])} ratings in train.")