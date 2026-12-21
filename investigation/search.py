"""Five-fold ratings-only gradient descent. Requires NumPy and SciPy."""
import csv
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix


def half(target, fixed, observed, scores, counts, lam, upper, lookup):
    # Each row of observed selects the other side's rated vectors.
    # Sum their symmetric outer products, computing each unique entry once.
    products = fixed[:, upper[0]] * fixed[:, upper[1]]
    gram = (observed @ products)[:, lookup]
    diag = np.arange(target.shape[1])
    gram[:, diag, diag] += lam * counts[:, None]
    b = scores @ fixed
    bound = np.abs(gram).sum(axis=2).max(axis=1)
    rate = 0.5 / np.where(bound > 0, bound, 1)
    for _ in range(10):
        gradient = 2 * (np.einsum("ijk,ik->ij", gram, target) - b)
        target -= rate[:, None] * gradient
    return gram, b


def evaluate(job):
    data, d, lam, fold = job
    u, i, r = np.loadtxt(data / ("u1.base" if fold == "inner" else f"u{fold}.base"), dtype=int, usecols=(0,1,2), unpack=True)
    if fold == "inner":
        validation, training = np.split(np.random.default_rng(42).permutation(len(u)), [16000])
        a, b, y = u[validation], i[validation], r[validation]
        u, i, r = u[training], i[training], r[training]
    u -= 1
    i -= 1
    scores = csr_matrix((r.astype(float), (u, i)))
    observed = scores.copy()
    observed.data.fill(1)
    users = np.bincount(u)
    movies = np.bincount(i)
    p = np.zeros((len(users), d))
    q = np.random.default_rng(42).uniform(0.1, 1, (len(movies), d))
    q[movies == 0] = 0
    upper = np.triu_indices(d)
    lookup = np.empty((d,d), dtype=int)
    lookup[upper] = np.arange(len(upper[0]))
    lookup[(upper[1], upper[0])] = lookup[upper]
    user_side = (observed, scores, users)
    movie_side = (observed.T.tocsr(), scores.T.tocsr(), movies)
    constant = float(r @ r)
    previous = constant + lam * (movies @ (q*q).sum(axis=1))
    for sweep in range(1, 2001):
        half(p, q, *user_side, lam, upper, lookup)
        gram, rhs = half(q, p, *movie_side, lam, upper, lookup)
        # Expand the squared errors using the cached movie-side quadratic.
        loss = constant + np.sum(q * (np.einsum("ijk,ik->ij",gram,q) - 2*rhs))
        loss += lam * (users @ (p*p).sum(axis=1))
        if not np.isfinite(loss) or loss > previous + 1e-7:
            raise ArithmeticError(job)
        if abs(previous-loss) < 0.1:
            break
        previous = loss
    else:
        raise RuntimeError(job)
    direct = np.sum((r - (p[u]*q[i]).sum(axis=1))**2)
    direct += lam * (np.square(p[u]).sum() + np.square(q[i]).sum())
    assert abs(direct-loss) < 1e-6
    if fold != "inner":
        a, b, y = np.loadtxt(data / f"u{fold}.test", dtype=int, usecols=(0,1,2), unpack=True)
    a -= 1
    b -= 1
    known = np.isin(a,u) & np.isin(b,i)
    pred = np.full(len(y),r.mean())
    pred[known] = (p[a[known]]*q[b[known]]).sum(axis=1)
    rmse = np.sqrt(np.mean((pred.clip(1,5)-y)**2))
    if fold == "inner" and lam == .12 and d in (2,7):
        counts = np.bincount(i, minlength=b.max()+1)
        ids, freq = np.unique(b,return_counts=True)
        sse = np.bincount(b,weights=(pred.clip(1,5)-y)**2)
        values = np.column_stack([ids+1,counts[ids],freq,np.sqrt(sse[ids]/freq)])
        np.savetxt(Path(__file__).parent/f"films{d}.csv",values,delimiter=",",
                   header="movie_id,training,validation,rmse",fmt=["%d","%d","%d","%.9f"],comments="")
    return d, lam, fold, sweep, rmse



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("MOVIELENS_DIR", "ml-100k")))
    parser.add_argument("--inner", action="store_true", help="Select within u1.base only")
    args = parser.parse_args()
    out = Path(__file__).parent
    if args.inner:
        jobs = [(args.data, d, lam, "inner") for d in (2,5,7,10)
                for lam in (.075,.1,.12,.14,.2)]
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(evaluate,jobs))
        with (out/"inner.csv").open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["d","lambda","fold","sweeps","rmse"])
            writer.writerows(rows)
        return

    # The original search refined promising regions, so the grid is irregular.
    with (out/"grid.csv").open() as stream:
        pairs = [(int(r["d"]),float(r["lambda"])) for r in csv.DictReader(stream)]
    pairs.extend([(7,.05),(7,.2),(7,.3)])
    jobs = [(args.data,d,lam,k) for d,lam in pairs for k in range(1,6)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(evaluate,jobs))
    with (out/"grid.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["d","lambda","u1","u2","u3","u4","u5","mean_rmse"])
        for j,(d,lam) in enumerate(pairs[:-3]):
            scores = [row[-1] for row in rows[5*j:5*j+5]]
            writer.writerow([d,lam,*scores,np.mean(scores)])
    with (out/"tail.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["d","lambda","fold","sweeps","rmse"])
        writer.writerows(rows[-15:])


if __name__ == "__main__":
    main()

