import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


def load_ratings(path):
    """Load MovieLens tab-separated ratings (user, item, rating, timestamp)."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for line in reader:
            if not line:
                continue
            u, i, r = int(line[0]), int(line[1]), float(line[2])
            rows.append((u, i, r))
    return rows


def compute_objective(rows, P, Q, lam, user_to_idx, item_to_idx):
    """J(P, Q) = sum_{(u,i) in Omega} (r_ui - p_u^T q_i)^2 + lam * (||P||_F^2 + ||Q||_F^2)."""
    sq_err = 0.0
    for u, i, r in rows:
        ui = user_to_idx.get(u)
        ii = item_to_idx.get(i)
        if ui is not None and ii is not None:
            pred = float(np.dot(P[ui], Q[ii]))
            diff = r - pred
            sq_err += diff * diff
    reg = lam * (float(np.sum(P * P)) + float(np.sum(Q * Q)))
    return sq_err + reg


def fit_als(rows, d, lam, sweeps=15, seed=42, init_scale=0.05, check_monotonic=False):
    """Alternate exact ridge updates for viewers (P) and films (Q)."""
    users = sorted({u for u, _, _ in rows})
    items = sorted({i for _, i, _ in rows})
    user_to_idx = {u: idx for idx, u in enumerate(users)}
    item_to_idx = {i: idx for idx, i in enumerate(items)}

    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, init_scale, size=(len(users), d))
    Q = rng.normal(0.0, init_scale, size=(len(items), d))

    user_obs = [[] for _ in range(len(users))]
    item_obs = [[] for _ in range(len(items))]
    for u, i, r in rows:
        ui = user_to_idx[u]
        ii = item_to_idx[i]
        user_obs[ui].append((ii, r))
        item_obs[ii].append((ui, r))

    eye_d = np.eye(d)
    history = []

    if check_monotonic:
        obj_init = compute_objective(rows, P, Q, lam, user_to_idx, item_to_idx)
        history.append(("init", obj_init))

    for s in range(1, sweeps + 1):
        for ui, obs in enumerate(user_obs):
            if not obs:
                P[ui] = 0.0
                continue
            idx = [ii for ii, _ in obs]
            r_vec = np.array([r for _, r in obs], dtype=float)
            Q_obs = Q[idx]
            A = Q_obs.T @ Q_obs + lam * eye_d
            b = Q_obs.T @ r_vec
            P[ui] = np.linalg.solve(A, b)

        if check_monotonic:
            obj_p = compute_objective(rows, P, Q, lam, user_to_idx, item_to_idx)
            prev_obj = history[-1][1]
            if obj_p > prev_obj + 1e-7:
                raise AssertionError(
                    f"Objective increased after P update at sweep {s}: {prev_obj} -> {obj_p}"
                )
            history.append((f"sweep_{s}_P", obj_p))

        for ii, obs in enumerate(item_obs):
            if not obs:
                Q[ii] = 0.0
                continue
            idx = [ui for ui, _ in obs]
            r_vec = np.array([r for _, r in obs], dtype=float)
            P_obs = P[idx]
            A = P_obs.T @ P_obs + lam * eye_d
            b = P_obs.T @ r_vec
            Q[ii] = np.linalg.solve(A, b)

        if check_monotonic:
            obj_q = compute_objective(rows, P, Q, lam, user_to_idx, item_to_idx)
            prev_obj = history[-1][1]
            if obj_q > prev_obj + 1e-7:
                raise AssertionError(
                    f"Objective increased after Q update at sweep {s}: {prev_obj} -> {obj_q}"
                )
            history.append((f"sweep_{s}_Q", obj_q))

    return {
        "P": P,
        "Q": Q,
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "history": history,
    }


def build_baseline_stats(rows):
    """Compute overall training mean, per-film training mean, and per-film counts."""
    global_mean = float(np.mean([r for _, _, r in rows]))
    sums = defaultdict(float)
    counts = defaultdict(int)
    for _, i, r in rows:
        sums[i] += r
        counts[i] += 1
    item_means = {i: sums[i] / counts[i] for i in sums}
    return global_mean, item_means, counts


def rmse(y_true, y_pred):
    arr_t = np.asarray(y_true, dtype=float)
    arr_p = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((arr_t - arr_p) ** 2)))


def predict_baseline(rows, global_mean, item_means):
    return [item_means.get(i, global_mean) for _, i, _ in rows]


def predict_als(rows, model, global_mean, item_means, clip_range=None):
    """Predict with dot product when both factors exist; fall back to film/global mean."""
    P = model["P"]
    Q = model["Q"]
    u_map = model["user_to_idx"]
    i_map = model["item_to_idx"]

    preds = []
    for u, i, _ in rows:
        ui = u_map.get(u)
        ii = i_map.get(i)
        if ui is not None and ii is not None:
            pred = float(np.dot(P[ui], Q[ii]))
        else:
            pred = item_means.get(i, global_mean)

        if clip_range is not None:
            lo, hi = clip_range
            pred = min(max(pred, lo), hi)
        preds.append(pred)
    return preds


def run_tiny_check():
    """Step 1: tiny incomplete table + monotonicity verification."""
    tiny_rows = [
        (1, 10, 4.0), (1, 20, 2.0),
        (2, 10, 5.0), (2, 30, 3.0),
        (3, 20, 1.0), (3, 30, 4.0),
    ]
    model = fit_als(tiny_rows, d=2, lam=1.0, sweeps=8, seed=7, check_monotonic=True)
    print("=== Step 1: Tiny Table Monotonicity Check ===")
    for label, val in model["history"]:
        print(f"  {label:12s}: {val:.4f}")


def split_train_val(base_rows, val_fraction=0.15, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(base_rows))
    n_val = int(len(base_rows) * val_fraction)
    val_set = set(idx[:n_val].tolist())
    tr_rows = [row for k, row in enumerate(base_rows) if k not in val_set]
    val_rows = [row for k, row in enumerate(base_rows) if k in val_set]
    return tr_rows, val_rows


def eval_by_popularity(test_rows, test_als_preds, test_base_preds, item_counts, threshold):
    few_t, few_p, few_b = [], [], []
    many_t, many_p, many_b = [], [], []

    for (_, i, r), p_als, p_base in zip(test_rows, test_als_preds, test_base_preds):
        if item_counts[i] < threshold:
            few_t.append(r)
            few_p.append(p_als)
            few_b.append(p_base)
        else:
            many_t.append(r)
            many_p.append(p_als)
            many_b.append(p_base)

    return {
        "few_n": len(few_t),
        "few_als": rmse(few_t, few_p) if few_t else float("nan"),
        "few_base": rmse(few_t, few_b) if few_t else float("nan"),
        "many_n": len(many_t),
        "many_als": rmse(many_t, many_p) if many_t else float("nan"),
        "many_base": rmse(many_t, many_b) if many_t else float("nan"),
    }


def run_movielens_fold(fold_name, base_path, test_path, val_fraction=0.15, sweeps=12, few_threshold=20, seed=42, fixed_cfg=None, clip_range=(1.0, 5.0)):
    base_rows = load_ratings(base_path)
    test_rows = load_ratings(test_path)

    tr_rows, val_rows = split_train_val(base_rows, val_fraction=val_fraction, seed=seed)
    tr_global, tr_item_means, _ = build_baseline_stats(tr_rows)
    val_true = [r for _, _, r in val_rows]
    val_base_rmse = rmse(val_true, predict_baseline(val_rows, tr_global, tr_item_means))

    dims = [2, 5, 10]
    lambdas = [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]

    val_grid = {}
    if fixed_cfg is None:
        best_cfg = None
        best_val_rmse = float("inf")
        for d in dims:
            for lam in lambdas:
                model = fit_als(tr_rows, d=d, lam=lam, sweeps=sweeps, seed=seed)
                val_preds = predict_als(val_rows, model, tr_global, tr_item_means, clip_range=clip_range)
                score = rmse(val_true, val_preds)
                val_grid[(d, lam)] = score
                if score < best_val_rmse:
                    best_val_rmse = score
                    best_cfg = (d, lam)
    else:
        best_cfg = fixed_cfg
        model = fit_als(tr_rows, d=best_cfg[0], lam=best_cfg[1], sweeps=sweeps, seed=seed)
        val_preds = predict_als(val_rows, model, tr_global, tr_item_means, clip_range=clip_range)
        best_val_rmse = rmse(val_true, val_preds)

    best_d, best_lam = best_cfg

    full_global, full_item_means, full_item_counts = build_baseline_stats(base_rows)
    full_model = fit_als(base_rows, d=best_d, lam=best_lam, sweeps=sweeps, seed=seed)

    test_true = [r for _, _, r in test_rows]
    test_base_preds = predict_baseline(test_rows, full_global, full_item_means)
    test_als_preds = predict_als(test_rows, full_model, full_global, full_item_means, clip_range=clip_range)

    test_base_rmse = rmse(test_true, test_base_preds)
    test_als_rmse = rmse(test_true, test_als_preds)
    pop = eval_by_popularity(test_rows, test_als_preds, test_base_preds, full_item_counts, few_threshold)

    return {"fold": fold_name, "d": best_d, "lam": best_lam, "val_base_rmse": val_base_rmse, "val_als_rmse": best_val_rmse, "test_base_rmse": test_base_rmse, "test_als_rmse": test_als_rmse, "val_grid": val_grid, **pop}


def print_grid_summary(label, grid, top_k=5):
    ranked = sorted(grid.items(), key=lambda kv: kv[1])
    formatted = ", ".join(f"(d={d}, lam={lam})={score:.4f}" for (d, lam), score in ranked[:top_k])
    print(f"  {label} top-{min(top_k, len(ranked))}: {formatted}")


def run_all_folds(data_dir, folds=(1, 2, 3, 4, 5), val_fraction=0.15, sweeps=12, few_threshold=20, seed=42, shared_hparams=False, show_grids=False):
    data_dir = Path(data_dir)
    fold_pairs = []
    for k in folds:
        base_file = data_dir / f"u{k}.base"
        test_file = data_dir / f"u{k}.test"
        if not base_file.exists() or not test_file.exists():
            raise FileNotFoundError(f"Missing fold u{k} files in {data_dir}")
        fold_pairs.append((f"u{k}", base_file, test_file))

    fixed_cfg = None
    if shared_hparams:
        aggregated_grid = defaultdict(list)
        for idx, (name, base_file, _) in enumerate(fold_pairs):
            base_rows = load_ratings(base_file)
            tr_rows, val_rows = split_train_val(base_rows, val_fraction=val_fraction, seed=seed + idx)
            tr_global, tr_item_means, _ = build_baseline_stats(tr_rows)
            val_true = [r for _, _, r in val_rows]
            val_base = rmse(val_true, predict_baseline(val_rows, tr_global, tr_item_means))
            print(f"  [{name}] val baseline RMSE={val_base:.4f}")

            for d in [2, 5, 10]:
                for lam in [0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 20.0]:
                    model = fit_als(tr_rows, d=d, lam=lam, sweeps=sweeps, seed=seed + idx)
                    val_preds = predict_als(val_rows, model, tr_global, tr_item_means, clip_range=(1.0, 5.0))
                    aggregated_grid[(d, lam)].append(rmse(val_true, val_preds))

        mean_grid = {cfg: float(np.mean(scores)) for cfg, scores in aggregated_grid.items()}
        fixed_cfg = min(mean_grid.keys(), key=lambda cfg: mean_grid[cfg])
        print(
            f"\nShared (d, lam) across folds: d={fixed_cfg[0]}, lam={fixed_cfg[1]} "
            f"(mean val RMSE={mean_grid[fixed_cfg]:.4f})"
        )
        print_grid_summary("Shared grid", mean_grid, top_k=5)

    results = []
    print("\n=== Per-Fold Results ===")
    for idx, (name, base_file, test_file) in enumerate(fold_pairs):
        res = run_movielens_fold(
            fold_name=name,
            base_path=base_file,
            test_path=test_file,
            val_fraction=val_fraction,
            sweeps=sweeps,
            few_threshold=few_threshold,
            seed=seed + idx,
            fixed_cfg=fixed_cfg,
        )
        results.append(res)
        print(
            f"  {res['fold']} | d={res['d']:2d} lam={res['lam']:5.2f} | "
            f"val_base={res['val_base_rmse']:.4f} val_als={res['val_als_rmse']:.4f} | "
            f"test_base={res['test_base_rmse']:.4f} test_als={res['test_als_rmse']:.4f} | "
            f"few(<{few_threshold})={res['few_als']:.4f} many={res['many_als']:.4f}"
        )
        if show_grids and res["val_grid"]:
            print_grid_summary(res["fold"], res["val_grid"], top_k=5)

    print("\nTuned lambdas per fold:", {r["fold"]: r["lam"] for r in results})

    def mean_std(key):
        vals = np.array([r[key] for r in results], dtype=float)
        return float(np.nanmean(vals)), float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0

    print("\n=== Summary Across Folds ===")
    for label, key in [
        ("Val Baseline RMSE", "val_base_rmse"),
        ("Val ALS RMSE     ", "val_als_rmse"),
        ("Test Baseline    ", "test_base_rmse"),
        ("Test ALS         ", "test_als_rmse"),
        ("Few-rated ALS    ", "few_als"),
        ("Few-rated Base   ", "few_base"),
        ("Many-rated ALS   ", "many_als"),
        ("Many-rated Base  ", "many_base"),
    ]:
        m, s = mean_std(key)
        print(f"  {label}: {m:.4f} +/- {s:.4f}")


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="ALS ridge recommender for MovieLens 100K.")
    parser.add_argument("--data-dir", default=str(script_dir), help="Directory with u1..u5 splits")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="Fold numbers to evaluate (e.g., 1 2 3 4 5)")
    parser.add_argument("--val-frac", type=float, default=0.15, help="Validation fraction of uK.base")
    parser.add_argument("--sweeps", type=int, default=12, help="Number of alternating sweeps")
    parser.add_argument("--few-threshold", type=int, default=20, help="Cutoff for few vs many ratings")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--shared-hparams", action="store_true", help="Pick one (d, lam) by averaging validation RMSE across all folds")
    parser.add_argument("--show-grids", action="store_true", help="Print top-5 (d, lam) validation RMSE scores for each fold")
    parser.add_argument("--skip-tiny", action="store_true", help="Skip Step 1 monotonicity check")
    args = parser.parse_args()

    if not args.skip_tiny:
        run_tiny_check()

    run_all_folds(
        data_dir=args.data_dir,
        folds=args.folds,
        val_fraction=args.val_frac,
        sweeps=args.sweeps,
        few_threshold=args.few_threshold,
        seed=args.seed,
        shared_hparams=args.shared_hparams,
        show_grids=args.show_grids,
    )
# === Per-Fold Results ===
#   u1 | d= 2 lam= 1.00 | val_base=1.0203 val_als=0.9272 | test_base=1.0334 test_als=0.9347 | few(<20)=1.0883 many=0.9214
#   u2 | d= 2 lam= 2.00 | val_base=1.0145 val_als=0.9177 | test_base=1.0305 test_als=0.9303 | few(<20)=1.1194 many=0.9147
#   u3 | d= 2 lam= 1.00 | val_base=1.0230 val_als=0.9314 | test_base=1.0197 test_als=0.9235 | few(<20)=1.1112 many=0.9088
#   u4 | d= 2 lam= 1.00 | val_base=1.0344 val_als=0.9348 | test_base=1.0169 test_als=0.9242 | few(<20)=1.0884 many=0.9113
#   u5 | d= 2 lam= 2.00 | val_base=1.0321 val_als=0.9379 | test_base=1.0223 test_als=0.9288 | few(<20)=1.1270 many=0.9129

# Tuned lambdas per fold: {'u1': 1.0, 'u2': 2.0, 'u3': 1.0, 'u4': 1.0, 'u5': 2.0}

# === Summary Across Folds ===
#   Val Baseline RMSE: 1.0248 +/- 0.0083
#   Val ALS RMSE     : 0.9298 +/- 0.0079
#   Test Baseline    : 1.0246 +/- 0.0071
#   Test ALS         : 0.9283 +/- 0.0046
#   Few-rated ALS    : 1.1069 +/- 0.0178
#   Few-rated Base   : 1.2486 +/- 0.0298
#   Many-rated ALS   : 0.9138 +/- 0.0048
#   Many-rated Base  : 1.0060 +/- 0.0046