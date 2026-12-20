"""
baselines.py
------------
Baseline rating predictors built strictly from the training split.
Used as benchmarks against ALS and as cold-start fallbacks.
"""

from typing import Dict, Tuple
import numpy as np

from src.data_loader import AdjacencyList, load_split, build_adjacency, split_train_val


def fit_item_mean_baseline(
    train_data: np.ndarray,
    num_items: int,
) -> Tuple[float, Dict[int, float]]:
    """
    Compute the global training mean and per-film training means.

    Parameters
    ----------
    train_data : np.ndarray of shape (N_train, 3)
        Training rows of (user_idx, item_idx, rating).
    num_items : int
        Total number of items (n).

    Returns
    -------
    global_mean : float
        Overall average rating across all training rows.
    item_means : dict[int, float]
        Mapping from item_idx -> mean training rating for films that
        have at least one rating in train_data.
    """
    total_sum=0
    item_sum={}
    item_count={}
    for user,item,rating in train_data:
        item=int(item)
        total_sum+=rating
        item_sum[item]=item_sum.get(item,0)+rating
        item_count[item]=item_count.get(item,0)+1
    global_mean=total_sum/len(train_data)
    item_means={i:item_sum[i]/item_count[i] for i in item_sum}
    return global_mean,item_means

def predict_item_mean(
    data: np.ndarray,
    global_mean: float,
    item_means: Dict[int, float],
) -> np.ndarray:
    """
    Predict ratings using each film's training mean, falling back to
    global_mean for unseen films.

    Parameters
    ----------
    data : np.ndarray of shape (N, 3)
        Evaluation rows of (user_idx, item_idx, rating).
    global_mean : float
        Fallback overall training mean.
    item_means : dict[int, float]
        Training mean rating for each seen film.

    Returns
    -------
    preds : np.ndarray of shape (N,)
        Predicted ratings aligned row-for-row with data.
    """
    preds=[]
    for user,item,rating in data:
        item=int(item)
        if item in item_means: preds.append(item_means[item])
        else: preds.append(global_mean)
    return np.array(preds)

def predict_global_mean(
    data: np.ndarray,
    global_mean: float,
) -> np.ndarray:
    """
    Optional sanity-check baseline: predict global_mean for every row.

    Parameters
    ----------
    data : np.ndarray of shape (N, 3)
        Evaluation rows of (user_idx, item_idx, rating).
    global_mean : float
        Overall training mean.

    Returns
    -------
    preds : np.ndarray of shape (N,)
        Constant array filled with global_mean.
    """
    return np.full((len(data),),global_mean)

if __name__ == "__main__":
    # Toy training split: (user_idx, item_idx, rating)
    # Films:
    #   Item 0 -> ratings [5, 4, 3]  -> mean = 4.0
    #   Item 1 -> ratings [3, 1]     -> mean = 2.0
    #   Item 2 -> ratings [5]        -> mean = 5.0
    #   Item 3 -> unseen in train    -> falls back to global mean = 3.5
    toy_train = np.array([
        [0, 0, 5.0],
        [0, 1, 3.0],
        [1, 0, 4.0],
        [1, 1, 1.0],
        [2, 0, 3.0],
        [2, 2, 5.0],
    ], dtype=np.float64)

    num_items = 4

    # Toy test rows covering all 4 cold/warm cases:
    #   (2, 1) -> Warm-Warm (item 1 seen   -> 2.0)
    #   (0, 3) -> Warm-Cold (item 3 unseen -> 3.5)
    #   (3, 0) -> Cold-Warm (item 0 seen   -> 4.0)
    #   (3, 3) -> Cold-Cold (item 3 unseen -> 3.5)
    toy_test = np.array([
        [2, 1, 2.0],
        [0, 3, 4.0],
        [3, 0, 5.0],
        [3, 3, 3.0],
    ], dtype=np.float64)

    global_mean, item_means = fit_item_mean_baseline(toy_train, num_items)
    item_preds = predict_item_mean(toy_test, global_mean, item_means)
    global_preds = predict_global_mean(toy_test, global_mean)

    print(f"Global mean: {global_mean:.2f}")
    print(f"Item means:  {item_means}")
    print(f"Item-mean preds:   {item_preds}")
    print(f"Global-mean preds: {global_preds}")

    # Sanity assertions
    assert np.isclose(global_mean, 3.5)
    assert item_means == {0: 4.0, 1: 2.0, 2: 5.0}
    assert np.allclose(item_preds, [2.0, 3.5, 4.0, 3.5])
    assert np.allclose(global_preds, [3.5, 3.5, 3.5, 3.5])
    print("All toy baseline checks passed!")











# # --- Optional extension (not required for Project, useful for repo polish) ---

# def fit_bias_baseline(
#     user_ratings: AdjacencyList,
#     item_ratings: AdjacencyList,
#     num_users: int,
#     num_items: int,
#     lam: float = 5.0,
#     n_iters: int = 10,
# ) -> Tuple[float, np.ndarray, np.ndarray]:
#     """
#     Fit regularized user and item biases for r_hat = mu + b_u + b_i
#     via alternating closed-form updates.

#     Returns
#     -------
#     global_mean : float
#     b_u : np.ndarray of shape (num_users,)
#     b_i : np.ndarray of shape (num_items,)
#     """
#     pass


# def predict_bias(
#     data: np.ndarray,
#     global_mean: float,
#     b_u: np.ndarray,
#     b_i: np.ndarray,
# ) -> np.ndarray:
#     """
#     Predict ratings as global_mean + b_u[u] + b_i[i].

#     Returns
#     -------
#     preds : np.ndarray of shape (N,)
#     """
#     pass

