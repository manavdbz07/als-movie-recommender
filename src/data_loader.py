"""
data_loader.py
--------------
Handles loading the MovieLens 100K dataset, mapping raw 1-based user/item IDs
to contiguous 0-based indices, splitting into train/test sets, and building
sparse adjacency lists so the model only ever iterates over observed ratings.

Functions to implement:
- load_movielens(path): Read u.data (user_id, item_id, rating, timestamp),
  map IDs to 0..m-1 and 0..n-1, return (interactions, m, n, user2idx, item2idx).
- train_test_split(interactions, test_ratio=0.2, seed=42): Reproducible
  shuffled 80/20 split using np.random.default_rng(seed).
- build_adjacency(train_data, m, n): Build user_ratings[i] = (item_ids, ratings)
  and item_ratings[j] = (user_ids, ratings) as lists of NumPy arrays.
"""