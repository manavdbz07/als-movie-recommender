"""
als.py
------
From-scratch Alternating Least Squares (ALS) matrix factorization
minimizing regularized squared error strictly over observed ratings:

    min_{P, Q} sum_{(u,i) in Omega} (r_ui - p_u^T q_i)^2
               + lam * (sum_u ||p_u||_2^2 + sum_i ||q_i||_2^2)
"""

from typing import Dict, List, Tuple
import numpy as np

# from src.data_loader import AdjacencyList
from data_loader import AdjacencyList

def compute_objective(
    train_data: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lam: float,
) -> float:
    """
    Compute the exact regularized ALS objective over observed ratings.

    Parameters
    ----------
    train_data : np.ndarray of shape (N_train, 3)
        Training rows of (user_idx, item_idx, rating).
    P : np.ndarray of shape (num_users, d)
        Viewer latent factor matrix.
    Q : np.ndarray of shape (num_items, d)
        Film latent factor matrix.
    lam : float
        L2 regularization penalty (lambda > 0).

    Returns
    -------
    obj : float
        Sum of squared errors on train_data plus
        lam * (||P||_F^2 + ||Q||_F^2).
    """
    obj=lam*(np.sum(P**2)+np.sum(Q**2))
    users=train_data[:,0].astype(np.int64)
    items=train_data[:,1].astype(np.int64)
    ratings = train_data[:, 2]
    preds=np.sum(P[users]*Q[items],axis=1)
    sq_err=np.sum((ratings-preds)**2)
    obj+=sq_err
    return float(obj)

def update_user_factors(
    P: np.ndarray,
    Q: np.ndarray,
    user_ratings: AdjacencyList,
    lam: float,
) -> np.ndarray:
    """
    Half-sweep 1: fix Q and solve the ridge problem for every viewer.

    For each viewer u with at least one rating:
        (Q_u^T Q_u + lam * I_d) p_u = Q_u^T r_u

    Viewers with zero training ratings should get a zero vector.

    Parameters
    ----------
    P : np.ndarray of shape (num_users, d)
    Q : np.ndarray of shape (num_items, d)
    user_ratings : AdjacencyList
    lam : float

    Returns
    -------
    P_new : np.ndarray of shape (num_users, d)
        Updated viewer factor matrix.
    """
    pass


def update_item_factors(
    P: np.ndarray,
    Q: np.ndarray,
    item_ratings: AdjacencyList,
    lam: float,
) -> np.ndarray:
    """
    Half-sweep 2: fix P and solve the ridge problem for every film.

    For each film i with at least one rating:
        (P_i^T P_i + lam * I_d) q_i = P_i^T r_i

    Films with zero training ratings should get a zero vector.

    Parameters
    ----------
    P : np.ndarray of shape (num_users, d)
    Q : np.ndarray of shape (num_items, d)
    item_ratings : AdjacencyList
    lam : float

    Returns
    -------
    Q_new : np.ndarray of shape (num_items, d)
        Updated film factor matrix.
    """
    pass


def train_als(
    train_data: np.ndarray,
    user_ratings: AdjacencyList,
    item_ratings: AdjacencyList,
    num_users: int,
    num_items: int,
    d: int,
    lam: float,
    n_sweeps: int = 20,
    seed: int = 42,
    init_scale: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """
    Initialize P and Q to small random values and alternate exact viewer
    and film ridge updates for n_sweeps full sweeps.

    Record the objective value:
    - before sweep 0 (initial random state)
    - after every half-sweep (after viewer update AND after film update)

    Parameters
    ----------
    train_data : np.ndarray of shape (N_train, 3)
    user_ratings : AdjacencyList
    item_ratings : AdjacencyList
    num_users : int
    num_items : int
    d : int
        Latent dimension.
    lam : float
        Regularization parameter (lambda > 0).
    n_sweeps : int
        Number of full ALS sweeps (each sweep = 1 viewer + 1 film update).
    seed : int
        Random seed for reproducibility.
    init_scale : float
        Standard deviation for Gaussian initialization.

    Returns
    -------
    P : np.ndarray of shape (num_users, d)
    Q : np.ndarray of shape (num_items, d)
    obj_history : list[float]
        Length 1 + 2 * n_sweeps. Should be monotonically non-increasing.
    """
    pass


def predict_als(
    data: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    user_ratings: AdjacencyList,
    item_ratings: AdjacencyList,
    global_mean: float,
    item_means: Dict[int, float],
) -> np.ndarray:
    """
    Predict ratings for rows in data using P[u] . Q[i] when both viewer u
    and film i have at least one training rating. Otherwise fall back to
    item_means[i] if film i was seen in train, else global_mean.

    Parameters
    ----------
    data : np.ndarray of shape (N, 3)
        Evaluation rows of (user_idx, item_idx, rating).
    P : np.ndarray of shape (num_users, d)
    Q : np.ndarray of shape (num_items, d)
    user_ratings : AdjacencyList
        Used to check whether viewer u was trained (>= 1 rating).
    item_ratings : AdjacencyList
        Used to check whether film i was trained (>= 1 rating).
    global_mean : float
    item_means : dict[int, float]

    Returns
    -------
    preds : np.ndarray of shape (N,)
    """
    pass


if __name__ == "__main__":...
    # 1. Hand-update check:
      #  Q = np.array([[1.0], [2.0]])
      #  user_ratings = [(np.array([0, 1], dtype=np.int64), np.array([3.0, 5.0]))]
    #    Call update_user_factors with lam=1.0 -> should return [[13/6]] (~2.1667).
    #
    # 2. Toy incomplete matrix check:
    #    Run train_als on a tiny 4x4 incomplete table and assert
      #  obj_history[k+1] <= obj_history[k] + 1e-9 for every half-sweep k.