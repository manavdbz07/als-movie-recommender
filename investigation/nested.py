"""Five outer MovieLens splits, each with five-fold inner model selection."""
import csv
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from investigation.search import fit_sparse

GRID = tuple(product((2, 5, 7, 10), (.075, .10, .12, .14, .20)))


def ratings(path):
    return np.loadtxt(path, usecols=(0, 1, 2), dtype=int)


def score(train, holdout, d, lam, output=None):
    # fit_sparse converts IDs to zero-based indices, so give it a private copy.
    users, movies, r = train.T.copy()
    p, q, sweeps = fit_sparse(users, movies, r, d, lam, label=output.stem if output else None)
    if output is not None:
        save_model(output, users, movies, r, p, q, sweeps, lam)
    u, i, y = holdout.T
    u, i = u - 1, i - 1
    known = np.isin(u, users) & np.isin(i, movies)
    pred = np.full(len(y), r.mean())
    pred[known] = (p[u[known]] * q[i[known]]).sum(axis=1)
    rmse = np.sqrt(np.mean((pred.clip(1, 5) - y)**2))
    return rmse, sweeps, int((~known).sum())


def validate(job):
    data, outer, d, lam = job
    base = ratings(data / f"u{outer}.base")
    # Identical partitions for all candidates in this outer fold.
    order = np.random.default_rng(42).permutation(len(base))
    errors = []
    for validation in np.array_split(order, 5):
        mask = np.ones(len(base), dtype=bool)
        mask[validation] = False
        errors.append(score(base[mask], base[validation], d, lam)[0])
    return outer, d, lam, *errors, np.mean(errors)


def save_model(path, users, movies, r, p, q, sweeps, lam):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, P=p, Q=q, d=p.shape[1], lam=lam, sweeps=sweeps,
                        ratings=len(r), global_mean=r.mean(),
                        user_counts=np.bincount(users), movie_counts=np.bincount(movies))


def base_signature(data):
    digest = hashlib.sha256()
    for k in range(1, 6):
        digest.update(ratings(data / f"u{k}.base").astype("<i8").tobytes())
    return digest.hexdigest()


def run_nested(data, workers=6, out=Path(__file__).parent, refit=False, final_only=False):
    signature = base_signature(data)
    cache = out / "nested_base.sha256"
    if refit or final_only:
        if not cache.exists() or cache.read_text().strip() != signature:
            raise ValueError("Training splits changed or cache missing. Run python genre_gd.py --nested.")
        with (out / "nested_inner.csv").open() as stream:
            records = list(csv.DictReader(stream))
        rows = []
        for rec in records:
            errors = [float(rec[f"v{j}"]) for j in range(1, 6)]
            rows.append((int(rec["outer"]), int(rec["d"]), float(rec["lambda"]),
                         *errors, np.mean(errors)))
        expected = {(k, d, lam) for k in range(1, 6) for d, lam in GRID}
        if (len(rows) != len(expected) or {r[:3] for r in rows} != expected
                or not np.isfinite(rows).all()):
            raise ValueError("Invalid inner scores. Run python genre_gd.py --nested.")
    else:
        rows = search_grid(data, workers)
    refit_models(data, out, rows, final_only, workers)
    if final_only:
        return
    cache.write_text(signature + "\n")


def search_grid(data, workers):
    jobs = [(data, k, d, lam) for k in range(1, 6) for d, lam in GRID]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(validate, jobs):
            rows.append(row)
            print(f"Validated {len(rows)}/{len(jobs)} candidates", flush=True)

    return rows


def refit_models(data, out, rows, final_only=False, workers=6):
    models = out.parent / "results" / "nested"
    # Freeze every choice before opening any outer test file.
    winners = [min((r for r in rows if r[0] == k), key=lambda r: r[-1])
               for k in range(1, 6)]
    votes = Counter((r[1], r[2]) for r in winners)
    final_d, final_lam = min(votes, key=lambda pair: (-votes[pair], pair))
    if final_only:
        print("Using saved validation scores. Training only the final model.", flush=True)
        return fit_final(data, models, final_d, final_lam)

    with ProcessPoolExecutor(max_workers=min(6, workers)) as pool:
        folds = [pool.submit(refit_fold, data, models, row) for row in winners]
        final = pool.submit(fit_final, data, models, final_d, final_lam)
        results = [job.result() for job in folds]
        final.result()

    for k, d, lam, _, sweeps, cold, _, rmse in results:
        print(f"u{k} | d={d} lambda={lam} | {sweeps} sweeps | test RMSE {rmse:.6f} ({cold} global-mean fallbacks)")

    for name, header, records in [
        ("nested_inner", "outer,d,lambda,v1,v2,v3,v4,v5,mean_rmse", rows),
        ("nested_outer", "outer,d,lambda,inner_rmse,sweeps,cold,film_mean_rmse,test_rmse", results),
    ]:
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(records)
    print(f"Mean five-fold RMSE: {np.mean([r[-1] for r in results]):.6f}")


def fit_final(data, models, final_d, final_lam):
    # One complete partition covers MovieLens once. Combining all bases would duplicate rows.
    full = np.vstack([ratings(data / "u1.base"), ratings(data / "u1.test")])
    if len(full) != 100000 or len(np.unique(full[:, :2], axis=0)) != len(full):
        raise ValueError("Expected 100,000 distinct MovieLens user-film pairs")
    users, movies, r = full.T.copy()
    p, q, sweeps = fit_sparse(users, movies, r, final_d, final_lam, label="final")
    save_model(models / "final.npz", users, movies, r, p, q, sweeps, final_lam)
    print(f"Final model: d={final_d}, lambda={final_lam}, {sweeps} sweeps")


def refit_fold(data, models, winner):
    k, d, lam, *_, validation = winner
    base = ratings(data / f"u{k}.base")
    test = ratings(data / f"u{k}.test")
    rmse, sweeps, cold = score(base, test, d, lam, models / f"u{k}.npz")
    counts = np.bincount(base[:, 1], minlength=test[:, 1].max()+1)
    sums = np.bincount(base[:, 1], weights=base[:, 2], minlength=len(counts))
    means = np.divide(sums, counts, out=np.full(len(counts), base[:, 2].mean()),
                      where=counts > 0)
    baseline = np.sqrt(np.mean((means[test[:, 1]] - test[:, 2])**2))
    return k, d, lam, validation, sweeps, cold, baseline, rmse
