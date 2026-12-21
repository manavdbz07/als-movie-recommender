"""
plots.py
--------
Generates and saves figures for Project 12:
1. Objective vs. sweep curve (convergence check)
2. Validation RMSE across (d, lam)
3. Film-mean baseline vs. ALS RMSE by film training frequency
4. Optional investigation: RMSE across latent dimension d by film frequency
"""

from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np


def plot_objective_history(
    obj_history: List[float],
    save_path: str = "figures/objective_vs_sweep.png",
) -> None:
    """
    Plot regularized ALS objective against sweep number.

    Parameters
    ----------
    obj_history : list[float]
        Length 1 + 2 * n_sweeps (index 0 = init, 0.5 = one half-sweep).
    save_path : str
        Output PNG path (create parent directory if missing).
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    plt.plot(np.arange(len(obj_history))/2.0,obj_history,marker='o',markersize=3,linewidth=1.8)
    plt.title("Regularized ALS objective against sweep number")
    plt.xlabel("Sweep number (0.5 = one half-sweep)")
    plt.ylabel("Objective value")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path,dpi=150)
    plt.close()

def plot_grid_search(
    results: List[Dict[str, float]],
    save_path: str = "figures/grid_search_rmse.png",
) -> None:
    """
    Plot validation RMSE versus regularization (lam) with one curve per d.

    Parameters
    ----------
    results : list[dict[str, float]]
        Output list from run_grid_search, each dict having "d", "lam", "val_rmse".
    save_path : str
        Output PNG path.
    """
    pass


def plot_frequency_comparison(
    item_freq: Dict[str, Dict[str, float]],
    als_freq: Dict[str, Dict[str, float]],
    save_path: str = "figures/freq_vs_infreq_rmse.png",
) -> None:
    """
    Plot a grouped bar chart comparing film-mean baseline vs. ALS RMSE
    across film training-frequency buckets.

    Parameters
    ----------
    item_freq : dict[str, dict[str, float]]
        Bucket summary for the film-mean baseline (from evaluate_by_item_frequency).
    als_freq : dict[str, dict[str, float]]
        Bucket summary for ALS (from evaluate_by_item_frequency).
    save_path : str
        Output PNG path.
    """
    pass


def plot_dim_by_frequency(
    freq_by_d: Dict[int, Dict[str, Dict[str, float]]],
    save_path: str = "figures/dim_by_frequency.png",
) -> None:
    """
    Optional investigation plot: compare test RMSE across d = 2, 5, 10
    within each film-frequency bucket (with lam fixed).

    Parameters
    ----------
    freq_by_d : dict[int, dict[str, dict[str, float]]]
        Maps latent dimension d -> output of evaluate_by_item_frequency.
    save_path : str
        Output PNG path.
    """
    pass


if __name__ == "__main__":
    # Quick smoke test with toy data:
    # 1. Pass a decreasing obj_history list -> verify figures/objective_vs_sweep.png is saved.
    # 2. Pass a small results list for d in [2, 5, 10] -> verify figures/grid_search_rmse.png.
    # 3. Pass two toy frequency dicts -> verify figures/freq_vs_infreq_rmse.png.
    pass