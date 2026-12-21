"""
main.py
-------
End-to-end experiment runner for the MovieLens 100K ALS recommender:
1. Load u1.base / u1.test and carve out a validation split from u1.base.
2. Benchmark global-mean and film-mean baselines on the validation split.
3. Grid search latent dimension (d) and regularization (lam) on train/val.
4. Retrain ALS with the winning (best_d, best_lam) on all of u1.base.
5. Evaluate baselines and ALS on u1.test and report overall + frequency breakdowns.
6. Optional investigation: fix best_lam and compare d in {2, 5, 10} by film frequency.
7. Generate and save all four plots into figures/.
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
from src.evaluate import evaluate_predictions, evaluate_by_item_frequency
from src.plots import (
    plot_objective_history,
    plot_grid_search,
    plot_frequency_comparison,
    plot_dim_by_frequency,
)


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

    Returns
    -------
    best_d : int
    best_lam : float
    results : list[dict[str, float]]
    """
    user_ratings, item_ratings = build_adjacency(train_split, num_users, num_items)
    global_mean, item_means = fit_item_mean_baseline(train_split, num_items)
    best_d = d_values[0]
    best_lam = lam_values[0]
    best_val_rmse = float("inf")
    results: List[Dict[str, float]] = []

    for d in d_values:
        for lam in lam_values:
            P, Q, obj_history = train_als(
                train_split, user_ratings, item_ratings, num_users, num_items, d, lam, n_sweeps, seed
            )
            for k in range(len(obj_history) - 1):
                assert obj_history[k + 1] <= obj_history[k] + 1e-9, (
                    f"Objective increased for d={d}, lam={lam} at half-sweep {k}: "
                    f"{obj_history[k]} -> {obj_history[k + 1]}"
                )
            preds = predict_als(val_split, P, Q, user_ratings, item_ratings, global_mean, item_means)
            metrics = evaluate_predictions(val_split, preds, user_ratings, item_ratings)
            val_rmse = metrics["rmse"]
            results.append({
                "d": float(d),
                "lam": float(lam),
                "val_rmse": val_rmse,
                "final_obj": obj_history[-1],
            })

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_d = d
                best_lam = lam

    return best_d, best_lam, results


def run_final_evaluation(
    base_data: np.ndarray,
    test_data: np.ndarray,
    num_users: int,
    num_items: int,
    best_d: int,
    best_lam: float,
    n_sweeps: int = 20,
    seed: int = 42,
) -> Tuple[
    Dict[str, Dict[str, float]],
    List[float],
    Dict[str, Dict[str, float]],
    Dict[str, Dict[str, float]],
]:
    """
    Retrain baselines and ALS on the full u1.base using (best_d, best_lam)
    and evaluate all models on u1.test (overall + by film training frequency).

    Returns
    -------
    all_metrics : dict[str, dict[str, float]]
        Keys: "global_mean", "item_mean", "als".
    obj_history : list[float]
        Objective history from the final ALS training run.
    item_freq : dict[str, dict[str, float]]
        Film-mean RMSE breakdown by film training frequency.
    als_freq : dict[str, dict[str, float]]
        ALS RMSE breakdown by film training frequency.
    """
    user_ratings, item_ratings = build_adjacency(base_data, num_users, num_items)
    global_mean, item_means = fit_item_mean_baseline(base_data, num_items)

    P, Q, obj_history = train_als(
        base_data, user_ratings, item_ratings, num_users, num_items, best_d, best_lam, n_sweeps, seed
    )
    for k in range(len(obj_history) - 1):
        assert obj_history[k + 1] <= obj_history[k] + 1e-9, (
            f"Final ALS objective increased at half-sweep {k}: "
            f"{obj_history[k]} -> {obj_history[k + 1]}"
        )

    als_preds = predict_als(test_data, P, Q, user_ratings, item_ratings, global_mean, item_means)
    als_metrics = evaluate_predictions(test_data, als_preds, user_ratings, item_ratings)

    global_preds = predict_global_mean(test_data, global_mean)
    global_metrics = evaluate_predictions(test_data, global_preds, user_ratings, item_ratings)

    item_preds = predict_item_mean(test_data, global_mean, item_means)
    item_metrics = evaluate_predictions(test_data, item_preds, user_ratings, item_ratings)

    all_metrics = {
        "global_mean": global_metrics,
        "item_mean": item_metrics,
        "als": als_metrics,
    }

    # Film training-frequency breakdown (frequent vs. infrequent films)
    item_freq = evaluate_by_item_frequency(test_data, item_preds, item_ratings)
    als_freq = evaluate_by_item_frequency(test_data, als_preds, item_ratings)

    return all_metrics, obj_history, item_freq, als_freq


def run_dim_frequency_investigation(
    base_data: np.ndarray,
    test_data: np.ndarray,
    num_users: int,
    num_items: int,
    d_values: List[int],
    lam: float,
    n_sweeps: int = 20,
    seed: int = 42,
) -> Dict[int, Dict[str, Dict[str, float]]]:
    """
    Optional investigation: fix lambda and compare test RMSE across d_values
    separately for infrequent vs. frequent films.
    """
    user_ratings, item_ratings = build_adjacency(base_data, num_users, num_items)
    global_mean, item_means = fit_item_mean_baseline(base_data, num_items)

    freq_by_d: Dict[int, Dict[str, Dict[str, float]]] = {}
    for d in d_values:
        P, Q, _ = train_als(
            base_data, user_ratings, item_ratings, num_users, num_items, d, lam, n_sweeps, seed
        )
        preds = predict_als(test_data, P, Q, user_ratings, item_ratings, global_mean, item_means)
        freq_by_d[d] = evaluate_by_item_frequency(test_data, preds, item_ratings)
        overall = evaluate_predictions(test_data, preds, user_ratings, item_ratings)["rmse"]
        print(f"  d={d:>2} (lam={lam}) -> u1.test RMSE: {overall:.4f}")

    return freq_by_d


def print_results_table(
    all_metrics: Dict[str, Dict[str, float]],
) -> None:
    """
    Pretty-print overall, warm-warm, and cold-start RMSE (plus MAE)
    for each model evaluated on the test split.
    """
    header = (
        f"{'Model':<14} | {'RMSE':>8} | {'MAE':>8} | "
        f"{'Warm RMSE':>10} | {'Cold RMSE':>10}"
    )
    divider = "-" * len(header)

    print("\n" + divider)
    print(header)
    print(divider)

    for model_name, metrics in all_metrics.items():
        rmse = metrics["rmse"]
        mae = metrics["mae"]
        warm_rmse = (
            f"{metrics['warm_rmse']:.4f}" if "warm_rmse" in metrics else "N/A"
        )
        cold_rmse = (
            f"{metrics['cold_rmse']:.4f}" if "cold_rmse" in metrics else "N/A"
        )
        print(
            f"{model_name:<14} | {rmse:>8.4f} | {mae:>8.4f} | "
            f"{warm_rmse:>10} | {cold_rmse:>10}"
        )

    print(divider)

    sample = next(iter(all_metrics.values()), None)
    if sample is not None:
        n_total = int(sample.get("n_total", 0))
        n_warm = int(sample.get("n_warm", 0))
        n_cold = int(sample.get("n_cold", 0))
        print(f"Rows: {n_total} total ({n_warm} warm-warm, {n_cold} cold-start)\n")


def print_frequency_table(title: str, freq_summary: Dict[str, Dict[str, float]]) -> None:
    """Pretty-print RMSE breakdown by film training-frequency bucket."""
    print(f"\n{title}")
    header = f"{'Bucket':<22} | {'Count':>7} | {'RMSE':>8}"
    divider = "-" * len(header)
    print(divider)
    print(header)
    print(divider)
    for bucket, stats in freq_summary.items():
        print(f"{bucket:<22} | {int(stats['n']):>7} | {stats['rmse']:>8.4f}")
    print(divider)


def main() -> None:
    """
    Configure hyperparameters and execute the full pipeline.
    """
    # 1. Config
    fold = 1
    data_dir = "data/"
    val_frac = 0.2
    seed = 42
    d_values = [2, 5, 10]
    lam_values = [0.1, 1.0, 5.0, 10.0, 20.0]
    n_sweeps = 20

    # 2. Load u1.base / u1.test and split u1.base into train_split / val_split
    base_data, test_data, num_users, num_items, user2idx, item2idx = load_split(
        data_dir=data_dir, fold=fold
    )
    train_split, val_split = split_train_val(base_data, val_frac=val_frac, seed=seed)

    print(
        f"Loaded fold {fold}: {num_users} users, {num_items} items | "
        f"train={len(train_split)}, val={len(val_split)}, test={len(test_data)}"
    )

    # 3. Compute validation baseline RMSEs (reference bar during tuning)
    train_u_adj, train_i_adj = build_adjacency(train_split, num_users, num_items)
    val_global_mean, val_item_means = fit_item_mean_baseline(train_split, num_items)

    val_global_preds = predict_global_mean(val_split, val_global_mean)
    val_item_preds = predict_item_mean(val_split, val_global_mean, val_item_means)

    val_global_metrics = evaluate_predictions(
        val_split, val_global_preds, train_u_adj, train_i_adj
    )
    val_item_metrics = evaluate_predictions(
        val_split, val_item_preds, train_u_adj, train_i_adj
    )

    print("\nValidation baselines:")
    print(f"  Global mean RMSE : {val_global_metrics['rmse']:.4f}")
    print(f"  Film mean RMSE   : {val_item_metrics['rmse']:.4f}")

    # 4. Run grid search on (train_split, val_split)
    print("\nRunning grid search...")
    best_d, best_lam, gs_results = run_grid_search(
        train_split=train_split,
        val_split=val_split,
        num_users=num_users,
        num_items=num_items,
        d_values=d_values,
        lam_values=lam_values,
        n_sweeps=n_sweeps,
        seed=seed,
    )

    print("\nGrid search results (val_rmse):")
    for row in gs_results:
        marker = " <-- best" if (row["d"] == best_d and row["lam"] == best_lam) else ""
        print(
            f"  d={int(row['d']):>2}, lam={row['lam']:>4.1f} | "
            f"val_rmse={row['val_rmse']:.4f} | final_obj={row['final_obj']:.2f}{marker}"
        )

    print(f"\nSelected hyperparameters: best_d={best_d}, best_lam={best_lam}")
    plot_grid_search(gs_results, save_path="figures/grid_search_rmse.png")

    # 5. Retrain on full u1.base and evaluate on u1.test
    all_metrics, obj_history, item_freq, als_freq = run_final_evaluation(
        base_data=base_data,
        test_data=test_data,
        num_users=num_users,
        num_items=num_items,
        best_d=best_d,
        best_lam=best_lam,
        n_sweeps=n_sweeps,
        seed=seed,
    )

    print(
        f"Final ALS training objective: {obj_history[0]:.2f} -> {obj_history[-1]:.2f} "
        f"({len(obj_history) - 1} half-sweeps)"
    )
    plot_objective_history(obj_history, save_path="figures/objective_vs_sweep.png")

    # 6. Print final comparison table & frequency breakdowns on u1.test
    print_results_table(all_metrics)
    print_frequency_table("Film-mean baseline by film frequency (u1.test):", item_freq)
    print_frequency_table(f"ALS (d={best_d}, lam={best_lam}) by film frequency (u1.test):", als_freq)
    plot_frequency_comparison(item_freq, als_freq, save_path="figures/freq_vs_infreq_rmse.png")

    # 7. Optional investigation: fix best_lam, compare d in {2, 5, 10} by frequency
    print(f"\nRunning optional investigation (lam={best_lam}, d in {d_values})...")
    freq_by_d = run_dim_frequency_investigation(
        base_data=base_data,
        test_data=test_data,
        num_users=num_users,
        num_items=num_items,
        d_values=d_values,
        lam=best_lam,
        n_sweeps=n_sweeps,
        seed=seed,
    )
    plot_dim_by_frequency(freq_by_d, save_path="figures/dim_by_frequency.png")

    print("\nAll figures saved to figures/.")


if __name__ == "__main__":
    main()
# 0.9347, 0.9314, 0.9234, 0.9247, 0.9277 (With clipping) avg-> 0.92838