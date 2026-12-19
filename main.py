"""
main.py
-------
Entry point for the ALS Movie Recommender pipeline on MovieLens 100K.

Workflow to implement:
1. Load u.data, split 80/20, and build sparse adjacency lists.
2. Fit and print Global Mean RMSE and Regularized Bias Baseline RMSE.
3. Fit ALSRecommender (default k=10, lam=1.0) and save the convergence plot.
4. Run a small grid sweep over k and lam (optionally comparing standard ALS vs.
   ALS-WR) and print a Markdown table of test RMSEs.
5. Generate top-5 recommendations, measure popularity/exposure concentration,
   and save the exposure plot.
"""