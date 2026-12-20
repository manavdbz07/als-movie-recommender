"""
main.py
-------
End-to-end experiment runner for the MovieLens 100K ALS recommender:
1. Load u1.base / u1.test and carve out a validation split from u1.base.
2. Benchmark global-mean and film-mean baselines on the validation split.
3. Grid search latent dimension (d) and regularization (lam) on train/val.
4. Retrain ALS with the winning (best_d, best_lam) on all of u1.base.
5. Evaluate baselines and ALS on u1.test and report RMSE breakdowns.
"""

from typing import Dict, List, Tuple
import numpy as np

from src.data_loader import (
    load_split,
    build_adjacency,
    split_train_val,
)
from src.baselines import (
    fit_item_mean_baseline,
    predict_item_mean,
    predict_global_mean,
)
from src.als import train_als, predict_als
from src.evaluate import evaluate_predictions


def run_grid_search(
    train_split: np.ndarray,
    val_split: np.ndarray,
    num_users: int,
    num_items: int,
    d_values: List[int],
    lam_values: List[float],
    n_sweeps: int = 20,
    seed: int = 42,
) -> Tuple[int, float, List[Dict[str, float]]]:
    """
    Evaluate every (d, lam) pair on (train_split, val_split).

    Steps to implement inside:
    - Build adjacency lists and baseline means strictly from train_split.
    - For each (d, lam):
        - Train ALS on train_split with fixed seed.
        - Assert obj_history is monotonically non-increasing (tol=1e-9).
        - Predict on val_split and evaluate with evaluate_predictions.
        - Store {"d": d, "lam": lam, "val_rmse": ..., "final_obj": ...}.
    - Track and return the (best_d, best_lam) with lowest val_rmse.

    Returns
    -------
    best_d : int
    best_lam : float
    results : list[dict[str, float]]
    """
    pass


def run_final_evaluation(
    base_data: np.ndarray,
    test_data: np.ndarray,
    num_users: int,
    num_items: int,
    best_d: int,
    best_lam: float,
    n_sweeps: int = 20,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, float]], List[float]]:
    """
    Retrain baselines and ALS on the full u1.base using (best_d, best_lam)
    and evaluate all models on u1.test.

    Steps to implement inside:
    - Rebuild adjacency lists and baseline means on full base_data.
    - Evaluate predict_global_mean on test_data.
    - Evaluate predict_item_mean on test_data.
    - Train ALS on base_data, verify monotonicity, and evaluate predict_als.

    Returns
    -------
    all_metrics : dict[str, dict[str, float]]
        Keys: "global_mean", "item_mean", "als".
    obj_history : list[float]
        Objective history from the final ALS training run.
    """
    pass


def print_results_table(
    all_metrics: Dict[str, Dict[str, float]],
) -> None:
    """
    Pretty-print overall, warm-warm, and cold-start RMSE for each model.
    """
    pass


def main() -> None:
    """
    Configure hyperparameters and execute the full pipeline.
    """
    # 1. Config
    #    fold = 1, data_dir = "data/", val_frac = 0.2, seed = 42
    #    d_values = [2, 5, 10]
    #    lam_values = [0.1, 1.0, 5.0, 10.0, 20.0]
    #    n_sweeps = 20

    # 2. Load u1.base / u1.test and split u1.base into train_split / val_split

    # 3. Compute validation baseline RMSEs (gives a reference bar during tuning)

    # 4. Run run_grid_search and print best (best_d, best_lam)

    # 5. Run run_final_evaluation on full u1.base -> u1.test

    # 6. Print final comparison table (optional: plot obj_history with matplotlib)
    pass


if __name__ == "__main__":
   main()