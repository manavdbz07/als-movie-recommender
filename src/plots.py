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
        Output PNG path.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    sweeps = np.arange(len(obj_history)) / 2.0

    plt.figure(figsize=(7, 4.5))
    plt.plot(sweeps, obj_history, marker="o", markersize=3, linewidth=1.8)
    plt.title("Regularized ALS objective against sweep number")
    plt.xlabel("Sweep number (0.5 = one half-sweep)")
    plt.ylabel("Objective value")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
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
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    d_vals = sorted({int(r["d"]) for r in results})

    plt.figure(figsize=(7, 4.5))
    for d in d_vals:
        subset = sorted(
            [r for r in results if int(r["d"]) == d],
            key=lambda x: x["lam"],
        )
        lams = [r["lam"] for r in subset]
        rmses = [r["val_rmse"] for r in subset]
        plt.plot(lams, rmses, marker="o", linewidth=1.8, label=f"d = {d}")

    plt.xscale("log")
    plt.xlabel("Regularization parameter (λ)")
    plt.ylabel("Validation RMSE")
    plt.title("Validation RMSE across latent dimension d and λ")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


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
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    buckets = [b for b in item_freq.keys() if b in als_freq]
    x = np.arange(len(buckets))
    width = 0.36

    item_rmses = [item_freq[b]["rmse"] for b in buckets]
    als_rmses = [als_freq[b]["rmse"] for b in buckets]

    plt.figure(figsize=(7.5, 4.5))
    bars_item = plt.bar(x - width / 2, item_rmses, width, label="Film-mean baseline")
    bars_als = plt.bar(x + width / 2, als_rmses, width, label="ALS")

    for bars in (bars_item, bars_als):
        for bar in bars:
            h = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.01,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.xticks(x, buckets, rotation=12)
    plt.ylabel("Test RMSE")
    plt.title("Test RMSE by film training frequency")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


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
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    d_vals = sorted(freq_by_d.keys())
    if not d_vals:
        return

    buckets = list(freq_by_d[d_vals[0]].keys())
    buckets = [b for b in buckets if all(b in freq_by_d[d] for d in d_vals)]

    x = np.arange(len(buckets))
    total_width = 0.72
    bar_width = total_width / len(d_vals)

    plt.figure(figsize=(8, 4.5))
    for idx, d in enumerate(d_vals):
        offset = (idx - (len(d_vals) - 1) / 2) * bar_width
        rmses = [freq_by_d[d][b]["rmse"] for b in buckets]
        bars = plt.bar(x + offset, rmses, bar_width, label=f"d = {d}")
        for bar in bars:
            h = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.008,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    plt.xticks(x, buckets, rotation=12)
    plt.ylabel("Test RMSE")
    plt.title("Effect of latent dimension d across film frequency buckets")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    # Quick smoke test with toy data
    toy_obj = [120000.0, 95000.0, 82000.0, 76000.0, 73500.0, 72800.0, 72500.0]
    plot_objective_history(toy_obj, "figures/smoke_objective.png")

    toy_grid = [
        {"d": 2, "lam": 1.0, "val_rmse": 0.99},
        {"d": 2, "lam": 5.0, "val_rmse": 0.95},
        {"d": 2, "lam": 10.0, "val_rmse": 0.94},
        {"d": 5, "lam": 1.0, "val_rmse": 1.03},
        {"d": 5, "lam": 5.0, "val_rmse": 0.94},
        {"d": 5, "lam": 10.0, "val_rmse": 0.93},
        {"d": 10, "lam": 1.0, "val_rmse": 1.12},
        {"d": 10, "lam": 5.0, "val_rmse": 0.96},
        {"d": 10, "lam": 10.0, "val_rmse": 0.935},
    ]
    plot_grid_search(toy_grid, "figures/smoke_grid.png")

    toy_item = {
        "unseen (0)": {"n": 20, "rmse": 1.12},
        "infrequent (1-10)": {"n": 800, "rmse": 1.09},
        "medium (11-50)": {"n": 5000, "rmse": 1.04},
        "frequent (>50)": {"n": 14180, "rmse": 0.99},
    }
    toy_als = {
        "unseen (0)": {"n": 20, "rmse": 1.12},
        "infrequent (1-10)": {"n": 800, "rmse": 1.05},
        "medium (11-50)": {"n": 5000, "rmse": 0.96},
        "frequent (>50)": {"n": 14180, "rmse": 0.90},
    }
    plot_frequency_comparison(toy_item, toy_als, "figures/smoke_freq.png")

    toy_freq_by_d = {
        2: toy_als,
        5: {k: {"n": v["n"], "rmse": v["rmse"] - 0.01} for k, v in toy_als.items()},
        10: {k: {"n": v["n"], "rmse": v["rmse"] - 0.015} for k, v in toy_als.items()},
    }
    plot_dim_by_frequency(toy_freq_by_d, "figures/smoke_dim_freq.png")
    print("Smoke test plots saved to figures/")