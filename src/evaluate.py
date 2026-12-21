"""
evaluate.py
-----------
Evaluation metrics for comparing ALS against baselines on validation
and test splits, including optional warm/cold-start breakdowns.
"""

from typing import Dict
import numpy as np

from src.data_loader import AdjacencyList
# from data_loader import AdjacencyList


def compute_rmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Compute Root Mean Squared Error between true and predicted ratings.

    Parameters
    ----------
    y_true : np.ndarray of shape (N,)
        Ground-truth ratings.
    y_pred : np.ndarray of shape (N,)
        Predicted ratings aligned row-for-row with y_true.

    Returns
    -------
    rmse : float
        sqrt(mean((y_true - y_pred)^2)).
    """
    return np.sqrt(np.mean((y_true-y_pred)**2))


def compute_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Optional companion metric: compute Mean Absolute Error.

    Parameters
    ----------
    y_true : np.ndarray of shape (N,)
    y_pred : np.ndarray of shape (N,)

    Returns
    -------
    mae : float
        mean(|y_true - y_pred|).
    """
    return np.mean(np.abs(y_true-y_pred))


def evaluate_predictions(
    data: np.ndarray,
    preds: np.ndarray,
    user_ratings: AdjacencyList,
    item_ratings: AdjacencyList,
) -> Dict[str, float]:
    """
    Compute overall RMSE (and optionally MAE) plus a breakdown across
    warm-warm pairs vs. cold-start fallback pairs.

    Parameters
    ----------
    data : np.ndarray of shape (N, 3)
        Evaluation rows of (user_idx, item_idx, rating).
    preds : np.ndarray of shape (N,)
        Predicted ratings aligned row-for-row with data.
    user_ratings : AdjacencyList
        Training adjacency list for viewers (used to flag warm vs. cold).
    item_ratings : AdjacencyList
        Training adjacency list for films (used to flag warm vs. cold).

    Returns
    -------
    metrics : dict[str, float]
        Dictionary containing keys such as:
        - "rmse"
        - "mae"
        - "warm_rmse" (if any warm-warm rows exist)
        - "cold_rmse" (if any cold-start rows exist)
        - "n_total", "n_warm", "n_cold"
    """
    u_idx = data[:, 0].astype(np.int64)
    i_idx = data[:, 1].astype(np.int64)
    rating=data[:,2]
    metrics={"rmse":compute_rmse(rating,preds),"mae":compute_mae(rating,preds)}
    warm=np.array([len(user_ratings[u][0])>0 and len(item_ratings[i][0])>0 for u,i in zip(u_idx,i_idx)],dtype=bool)
    cold=~warm
    metrics["n_total"] = float(len(rating))
    metrics["n_warm"] = float(np.sum(warm))
    metrics["n_cold"] = float(np.sum(cold))
    if np.any(warm): metrics["warm_rmse"] = compute_rmse(rating[warm], preds[warm])
    if np.any(cold): metrics["cold_rmse"] = compute_rmse(rating[cold], preds[cold])
    return metrics
def evaluate_by_item_frequency(
    data: np.ndarray,
    preds: np.ndarray,
    item_ratings,
    low_thresh: int = 10,
    high_thresh: int = 50,
) -> Dict[str, Dict[str, float]]:
    """
    Break down RMSE by how many training ratings each film had.
    Buckets: unseen (0), infrequent (1..low_thresh), medium, frequent (>high_thresh).
    """
    i_idx = data[:, 1].astype(np.int64)
    y_true = data[:, 2]
    counts = np.array([len(item_ratings[i][0]) for i in i_idx], dtype=np.int64)

    buckets = {
        "unseen (0)": counts == 0,
        f"infrequent (1-{low_thresh})": (counts >= 1) & (counts <= low_thresh),
        f"medium ({low_thresh + 1}-{high_thresh})": (counts > low_thresh) & (counts <= high_thresh),
        f"frequent (>{high_thresh})": counts > high_thresh,
    }

    summary: Dict[str, Dict[str, float]] = {}
    for name, mask in buckets.items():
        if np.any(mask):
            summary[name] = {
                "n": float(np.sum(mask)),
                "rmse": compute_rmse(y_true[mask], preds[mask]),
            }
    return summary
if __name__ == "__main__":
    # 1. Basic RMSE & MAE checks
    y_true = np.array([5.0, 3.0], dtype=np.float64)
    y_pred = np.array([4.0, 4.0], dtype=np.float64)
    assert np.isclose(compute_rmse(y_true, y_pred), 1.0)
    assert np.isclose(compute_mae(y_true, y_pred), 1.0)

    assert np.isclose(compute_rmse(y_true, y_true), 0.0)
    assert np.isclose(compute_mae(y_true, y_true), 0.0)
    print("Basic RMSE & MAE checks passed.")

    # 2. Mixed warm/cold toy check (user 1 and item 2 are cold-start)
    user_ratings = [
        (np.array([0, 1], dtype=np.int64), np.array([5.0, 3.0], dtype=np.float64)),
        (np.array([], dtype=np.int64), np.array([], dtype=np.float64)),  # cold user
    ]
    item_ratings = [
        (np.array([0], dtype=np.int64), np.array([5.0], dtype=np.float64)),
        (np.array([0], dtype=np.int64), np.array([3.0], dtype=np.float64)),
        (np.array([], dtype=np.int64), np.array([], dtype=np.float64)),  # cold item
    ]

    toy_data = np.array([
        [0, 0, 5.0],  # warm-warm: err = 1.0
        [0, 1, 3.0],  # warm-warm: err = 0.0
        [0, 2, 4.0],  # warm-cold: err = 2.0
        [1, 0, 2.0],  # cold-warm: err = 0.0
    ], dtype=np.float64)
    toy_preds = np.array([4.0, 3.0, 2.0, 2.0], dtype=np.float64)

    metrics = evaluate_predictions(toy_data, toy_preds, user_ratings, item_ratings)
    print("Mixed warm/cold metrics:", metrics)

    assert metrics["n_total"] == 4.0
    assert metrics["n_warm"] == 2.0
    assert metrics["n_cold"] == 2.0
    assert np.isclose(metrics["rmse"], np.sqrt(1.25))
    assert np.isclose(metrics["mae"], 0.75)
    assert np.isclose(metrics["warm_rmse"], np.sqrt(0.5))
    assert np.isclose(metrics["cold_rmse"], np.sqrt(2.0))

    # 3. All-warm check: cold_rmse should be absent (not NaN)
    warm_only_data = toy_data[:2]
    warm_only_preds = toy_preds[:2]
    warm_metrics = evaluate_predictions(
        warm_only_data, warm_only_preds, user_ratings, item_ratings
    )
    assert warm_metrics["n_cold"] == 0.0
    assert "cold_rmse" not in warm_metrics
    print("All-warm edge-case check passed.")
    print("All evaluate.py checks passed!")