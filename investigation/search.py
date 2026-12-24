"""Sparse implementation of count-weighted alternating gradient descent."""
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


def fit_sparse(u, i, r, d, lam, label=None):
    """Fit count-weighted GD. Convert one-based user and film arrays in place."""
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
            raise ArithmeticError((d, lam, sweep))
        change = abs(previous - loss)
        converged = change < 0.1
        if label and (sweep == 1 or sweep % 20 == 0 or converged):
            print(f"{label} sweep {sweep}: cost={loss:.6f}, change={change:.6f}\n", end="", flush=True)
        if converged:
            break
        previous = loss
    else:
        raise RuntimeError((d, lam, sweep))
    direct = np.sum((r - (p[u]*q[i]).sum(axis=1))**2)
    direct += lam * (np.square(p[u]).sum() + np.square(q[i]).sum())
    assert abs(direct-loss) < 1e-6
    return p, q, sweep
