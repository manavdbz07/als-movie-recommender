"""MovieLens: alternate gradient descent on people and movies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import csv
from pathlib import Path

import numpy as np

DIMENSIONS = 7
ROOT = Path(__file__).resolve().parent


def cost(P, Q, users, movies, ratings, lam, signed=False):
    """Sum the chosen error and both penalties once per observed rating."""
    predictions = np.einsum("ij,ij->i", P[users], Q[movies])
    errors = ratings - predictions
    user_norms = np.sum(P**2, axis=1)
    movie_norms = np.sum(Q**2, axis=1)
    error_terms = errors if signed else errors**2
    return np.sum(error_terms + lam * (user_norms[users] + movie_norms[movies]))


def group_rows(ids, size):
    order = np.argsort(ids, kind="stable")
    counts = np.bincount(ids, minlength=size)
    return np.split(order, counts.cumsum()[:-1])


def gradient_descent(target, fixed, groups, other_ids, ratings, lam, steps, signed=False):
    """For each person or movie, take several gradient steps with the other side fixed."""
    # Cache the sums for gradient = 2 * (A @ vector - b) within this half-sweep.
    size, d = target.shape
    A = np.empty((size, d, d))
    b = np.empty_like(target)
    identity = np.eye(d)
    for j, rows in enumerate(groups):
        X = fixed[other_ids[rows]]
        A[j] = lam * len(rows) * identity
        if signed:
            # d(r - x.T @ v)/dv = -x, independent of the rating.
            b[j] = 0.5 * X.sum(axis=0)
        else:
            A[j] += X.T @ X
            b[j] = X.T @ ratings[rows]

    # A row-sum bound on curvature gives each vector a safe learning rate.
    bound = np.abs(A).sum(axis=2).max(axis=1)
    rate = 0.5 / np.where(bound > 0, bound, 1)
    for _ in range(steps):
        gradient = 2 * (np.einsum("ijk,ik->ij", A, target) - b)
        target -= rate[:, None] * gradient


def fit(users, movies, ratings, lam=0.12, tolerance=0.1, steps=10,
        max_sweeps=2000, seed=42, signed=False, fold=None):
    if lam < 0 or tolerance <= 0 or steps < 1 or max_sweeps < 1:
        raise ValueError("Use nonnegative lambda and positive tolerance, steps and sweep cap.")
    if signed and lam < 0.5:
        raise ValueError("Unrestricted signed loss is unbounded below for lambda < 0.5. Try --lam 0.6.")
    n_movies = movies.max() + 1
    P = np.zeros((users.max() + 1, DIMENSIONS))
    Q = np.random.default_rng(seed).uniform(0.1, 1.0, (n_movies, DIMENSIONS))
    by_user = group_rows(users, len(P))
    by_movie = group_rows(movies, n_movies)
    Q[np.bincount(movies, minlength=n_movies) == 0] = 0
    history = [cost(P, Q, users, movies, ratings, lam, signed)]

    for sweep in range(1, max_sweeps + 1):
        # First learn user preferences, then learn movie weights.
        gradient_descent(P, Q, by_user, movies, ratings, lam, steps, signed=signed)
        gradient_descent(Q, P, by_movie, users, ratings, lam, steps, signed=signed)
        current = cost(P, Q, users, movies, ratings, lam, signed)
        change = abs(history[-1] - current)
        if not np.isfinite(current) or current > history[-1] + 1e-7:
            raise ArithmeticError("Cost increased or became non-finite.")
        history.append(current)
        if sweep == 1 or sweep % 25 == 0 or change < tolerance:
            print(f"u{fold} sweep {sweep}: cost={current:.6f}, change={change:.6f}", flush=True)
        if change < tolerance:
            break
    else:
        raise RuntimeError("Sweep cap reached before convergence. Increase --max-sweeps.")
    return P, Q, np.array(history)


def run_fold(fold, args, results):
    data = args.data
    users, movies, ratings = np.loadtxt(data / f"u{fold}.base", usecols=(0, 1, 2),
                                       dtype=int, unpack=True)
    users -= 1
    movies -= 1
    P, Q, history = fit(users, movies, ratings, lam=args.lam,
                        tolerance=args.tolerance, steps=args.steps,
                        max_sweeps=args.max_sweeps, signed=args.signed, fold=fold)
    output = results / f"u{fold}"
    output.mkdir(parents=True, exist_ok=True)
    names = [f"factor_{j+1}" for j in range(DIMENSIONS)]
    for label, matrix in [("user", P), ("movie", Q)]:
        with (output / f"{label}_vectors.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([label + "_id", *names])
            for index, row in enumerate(matrix, start=1):
                writer.writerow([index, *row])
    np.savetxt(output / "cost.csv", np.column_stack((np.arange(len(history)), history)),
               delimiter=",", header="sweep,cost", comments="", fmt=["%d", "%.10f"])

    u, i, y = np.loadtxt(data / f"u{fold}.test", usecols=(0, 1, 2), dtype=int, unpack=True)
    u -= 1
    i -= 1
    # Include test IDs beyond the training array bounds in the cold-start fallback.
    known = np.isin(u, users) & np.isin(i, movies)
    predictions = np.full(len(y), ratings.mean())
    predictions[known] = np.sum(P[u[known]] * Q[i[known]], axis=1)
    cold = ~known
    rmse = np.sqrt(np.mean((predictions.clip(1, 5) - y)**2))
    print(f"u{fold} RMSE: {rmse:.5f} ({cold.sum()} global-mean fallbacks)", flush=True)
    return [f"u{fold}", len(ratings), len(y), len(history)-1, cold.sum(), rmse]


def run(args):
    output = ROOT / "results" / "free_gd"
    if args.signed:
        output = output.with_name(output.name + "_signed")
    results = output / "five_fold"
    # Each worker starts with fresh factors and sees just its own training ratings.
    train_fold = partial(run_fold, args=args, results=results)
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(train_fold, range(1, 6)))
    mean_rmse = np.mean([row[-1] for row in rows])
    with (results / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fold", "train_ratings", "held_out_ratings", "sweeps", "cold_pairs", "rmse"])
        writer.writerows(rows)
        writer.writerow(["mean", "", "", "", "", mean_rmse])
    print(f"Mean five-fold RMSE: {mean_rmse:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refit all five folds and the final model using saved validation scores by default.")
    parser.add_argument("--data", type=Path, default=ROOT / "ml-100k")
    parser.add_argument("--lam", type=float, help="Fixed-mode penalty (default 0.12)")
    parser.add_argument("--tolerance", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=10, help="GD steps per half-sweep")
    parser.add_argument("--max-sweeps", type=int, default=2000)
    parser.add_argument("--free", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--signed", action="store_true", help="Use r - p.T @ q directly (try --lam 0.6)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fixed", action="store_true", help="Run the original fixed configuration")
    mode.add_argument("--refit", action="store_true", help="Refit all five folds and the final model (default)")
    mode.add_argument("--final-only", action="store_true", help="Train only the final model")
    mode.add_argument("--nested", action="store_true",
                        help="Select d and lambda independently inside each MovieLens base split")
    parser.add_argument("--workers", type=int, default=6, help="Parallel nested CV workers")
    args = parser.parse_args()
    custom = (args.signed or args.free or args.lam is not None
              or (args.tolerance, args.steps, args.max_sweeps) != (0.1, 10, 2000))
    if args.lam is None:
        args.lam = 0.12
    if custom and (args.refit or args.nested or args.final_only):
        parser.error("Nested CV uses the predefined grid and solver settings.")
    if args.fixed or custom:
        run(args)
    else:
        if args.workers < 1:
            parser.error("--workers must be positive")
        from investigation.nested import run_nested
        run_nested(args.data, args.workers, refit=not args.nested,
                   final_only=args.final_only)
