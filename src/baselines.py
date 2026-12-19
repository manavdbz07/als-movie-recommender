"""
baselines.py
------------
Implements simple benchmark models (global mean and regularized user/item bias)
to evaluate how much actual improvement ALS latent factors provide over basic
systematic offsets (harsh critics and universally popular movies).

Functions to implement:
- fit_global_mean(train_data): Compute global mean rating mu on train_data only.
- fit_biases(user_ratings, item_ratings, mu, lam_b=5.0, n_iters=5): Iteratively
  compute regularized user biases (b_u) and item biases (b_i).
- predict_baseline(pairs, mu, b_u, b_i, clip=True): Predict mu + b_u[i] + b_i[j],
  optionally clipped to [1.0, 5.0].
- compute_residuals(user_ratings, item_ratings, mu, b_u, b_i): (Optional) Build
  residual adjacency lists r_ij - (mu + b_u[i] + b_i[j]) if training ALS on
  residuals instead of raw ratings.
"""