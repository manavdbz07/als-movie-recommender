"""
evaluate.py
-----------
Provides evaluation metrics for both predictive accuracy (RMSE) and ranking/
exposure allocation (top-N recommendations and popularity concentration).

Functions to implement:
- rmse(y_true, y_pred): Compute Root Mean Squared Error.
- recommend_top_n(U, V, user_ratings, N=5, mu=0.0, b_u=None, b_i=None): Score
  all unrated movies per user (masking rated ones with -np.inf) and return top N.
- exposure_concentration(recs, item_counts, top_frac=0.05): Compute the share
  of all top-N recommendation slots going to the most popular items (plus how
  many catalog movies receive zero recommendations).
"""