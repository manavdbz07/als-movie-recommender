"""
evaluate.py
-----------
Evaluation metrics for comparing ALS against baselines on validation
and test splits, including optional warm/cold-start breakdowns.
"""

from typing import Dict
import numpy as np

from src.data_loader import AdjacencyList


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
    rating=data[:,2]
    metrics={"rmse":compute_rmse(rating,preds),"mae":compute_mae(rating,preds)}


if __name__ == "__main__":
    # Quick smoke test:
    # 1. Pass y_true = [5.0, 3.0], y_pred = [4.0, 4.0] -> RMSE = 1.0, MAE = 1.0
    # 2. Pass identical arrays -> RMSE = 0.0, MAE = 0.0
    # 3. Verify evaluate_predictions on a small toy split with 1 cold row.
    pass