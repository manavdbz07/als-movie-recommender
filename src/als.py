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

from src.data_loader import AdjacencyList
# from data_loader import AdjacencyList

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
    num_users,d=P.shape
    P_new=np.zeros((num_users,d),dtype=np.float64)
    reg_identity=lam*(np.identity(d))
    for u in range(num_users):
        item_idx,ru=user_ratings[u]
        if len(item_idx) == 0: continue
        Qu=Q[item_idx]
        A=Qu.T@Qu + reg_identity
        b=Qu.T@ru
        P_new[u]=np.linalg.solve(A,b)
    return P_new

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
    num_items,d=Q.shape
    Q_new=np.zeros((num_items,d),dtype=np.float64)
    reg_identity=lam*(np.identity(d))
    for i in range(num_items):
        user_idx,ru=item_ratings[i]
        if len(user_idx) == 0: continue
        Pu=P[user_idx]
        A=Pu.T@Pu + reg_identity
        b=Pu.T@ru
        Q_new[i]=np.linalg.solve(A,b)
    return Q_new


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
s    d : int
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
    rng = np.random.default_rng(seed)
    P = rng.normal(loc=0.0, scale=init_scale, size=(num_users, d)) # mean = 0 , standard deviation = init_scale
    Q = rng.normal(loc=0.0, scale=init_scale, size=(num_items, d))
    obj_history=[compute_objective(train_data,P,Q,lam)]
    for i in range(n_sweeps):
        P=update_user_factors(P,Q,user_ratings,lam)
        obj_history.append(compute_objective(train_data,P,Q,lam))
        Q=update_item_factors(P,Q,item_ratings,lam)
        obj_history.append(compute_objective(train_data,P,Q,lam))
    return P,Q,obj_history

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
    preds=[]
    for user,item,rating in data:
        user=int(user);item=int(item)
        if len(user_ratings[user][0])>0 and len(item_ratings[item][0])>0: preds.append(P[user]@Q[item])
        else:
            if len(item_ratings[item][0])>0: preds.append(item_means[item])
            else: preds.append(global_mean)
    return np.array(preds,dtype=np.float64)


if __name__ == "__main__":...
    # 1. Hand-update check:
      #  Q = np.array([[1.0], [2.0]])
      #  user_ratings = [(np.array([0, 1], dtype=np.int64), np.array([3.0, 5.0]))]
    #    Call update_user_factors with lam=1.0 -> should return [[13/6]] (~2.1667).
    #
    # 2. Toy incomplete matrix check:
    #    Run train_als on a tiny 4x4 incomplete table and assert
      #  obj_history[k+1] <= obj_history[k] + 1e-9 for every half-sweep k.
if __name__ == "__main__":
    # 1. Exact 1D hand-update check:
    #    Q = [[1.0], [2.0]], ratings = [3.0, 5.0], lam = 1.0
    #    (Q^T Q + lam) p = Q^T r  =>  (1^2 + 2^2 + 1) p = 1*3 + 2*5  =>  6p = 13
    P_hand = np.zeros((2, 1), dtype=np.float64)
    Q_hand = np.array([[1.0], [2.0]], dtype=np.float64)
    u_adj_hand = [
        (np.array([0, 1], dtype=np.int64), np.array([3.0, 5.0], dtype=np.float64)),
        (np.array([], dtype=np.int64), np.array([], dtype=np.float64)),  # cold user
    ]
    P_hand_new = update_user_factors(P_hand, Q_hand, u_adj_hand, lam=1.0)
    assert np.isclose(P_hand_new[0, 0], 13.0 / 6.0), f"Expected 13/6, got {P_hand_new[0, 0]}"
    assert np.allclose(P_hand_new[1], [0.0]), "Cold-start user should stay zero"
    print(f"Hand-update check passed: p_0 = {P_hand_new[0, 0]:.6f}")

    # 2. Toy incomplete 4x4 matrix (user 3 and item 3 are cold-start / unseen)
    toy_train = np.array([
        [0, 0, 5.0],
        [0, 1, 3.0],
        [1, 0, 4.0],
        [1, 1, 1.0],
        [2, 0, 3.0],
        [2, 2, 5.0],
    ], dtype=np.float64)

    num_users, num_items = 4, 4
    user_ratings = [
        (np.array([0, 1], dtype=np.int64), np.array([5.0, 3.0], dtype=np.float64)),
        (np.array([0, 1], dtype=np.int64), np.array([4.0, 1.0], dtype=np.float64)),
        (np.array([0, 2], dtype=np.int64), np.array([3.0, 5.0], dtype=np.float64)),
        (np.array([], dtype=np.int64), np.array([], dtype=np.float64)),
    ]
    item_ratings = [
        (np.array([0, 1, 2], dtype=np.int64), np.array([5.0, 4.0, 3.0], dtype=np.float64)),
        (np.array([0, 1], dtype=np.int64), np.array([3.0, 1.0], dtype=np.float64)),
        (np.array([2], dtype=np.int64), np.array([5.0], dtype=np.float64)),
        (np.array([], dtype=np.int64), np.array([], dtype=np.float64)),
    ]

    # 3. Monotonic objective check across every half-sweep
    P, Q, obj_history = train_als(
        train_data=toy_train,
        user_ratings=user_ratings,
        item_ratings=item_ratings,
        num_users=num_users,
        num_items=num_items,
        d=2,
        lam=0.5,
        n_sweeps=10,
        seed=42,
    )
    assert len(obj_history) == 1 + 2 * 10
    for k in range(len(obj_history) - 1):
        assert obj_history[k + 1] <= obj_history[k] + 1e-9, (
            f"Objective increased at half-sweep {k}: {obj_history[k]} -> {obj_history[k + 1]}"
        )
    assert np.allclose(P[3], 0.0) and np.allclose(Q[3], 0.0)
    print(
        f"Monotonicity check passed: {obj_history[0]:.4f} -> {obj_history[-1]:.4f} "
        f"({len(obj_history)} entries)"
    )

    # 4. Prediction & cold-start fallback check (Warm-Warm, Warm-Cold, Cold-Warm, Cold-Cold)
    global_mean = 3.5
    item_means = {0: 4.0, 1: 2.0, 2: 5.0}
    toy_test = np.array([
        [2, 1, 2.0],  # Warm-Warm -> P[2] @ Q[1]
        [0, 3, 4.0],  # Warm-Cold -> global_mean (3.5)
        [3, 0, 5.0],  # Cold-Warm -> item_means[0] (4.0)
        [3, 3, 3.0],  # Cold-Cold -> global_mean (3.5)
    ], dtype=np.float64)

    preds = predict_als(
        toy_test, P, Q, user_ratings, item_ratings, global_mean, item_means
    )
    assert isinstance(preds, np.ndarray) and preds.shape == (4,)
    assert np.isclose(preds[0], P[2] @ Q[1])
    assert np.isclose(preds[1], 3.5)
    assert np.isclose(preds[2], 4.0)
    assert np.isclose(preds[3], 3.5)
    print(f"Predict check passed: {preds}")
    print("All toy ALS checks passed!")