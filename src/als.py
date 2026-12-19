"""
als.py
------
Implements Alternating Least Squares (ALS) matrix factorization from scratch
using NumPy. Supports both standard L2 regularization (lambda * I_k) and
weighted-lambda regularization (ALS-WR: lambda * |Omega_i| * I_k), with
regularized loss tracking after every half-step to verify monotonicity.

Class & methods to implement:
- ALSRecommender:
  - __init__(k=10, lam=1.0, n_iters=15, weighted_reg=False, seed=42)
  - _update_factor(target_matrix, fixed_matrix, adjacency): Shared closed-form
    ridge solver using np.linalg.solve(A, b) with cold-start handling.
  - compute_loss(U, V, user_ratings): Exact regularized objective over observed
    training entries (used to assert monotonic decrease at each half-step).
  - fit(user_ratings, item_ratings, train_data, test_data, mu=0.0, b_u=None, b_i=None):
    Initialize U, V randomly; alternate user/item updates; log loss and RMSEs.
  - predict(pairs, clip=True): Vectorized prediction U[i] . V[j] (+ biases if
    provided), optionally clipped to [1.0, 5.0].
"""
