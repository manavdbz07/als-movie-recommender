"""
plots.py
--------
Generates and saves clean diagnostic plots into results/ for the README.

Functions to implement:
- plot_convergence(history, save_path): Side-by-side subplots of regularized
  training loss vs. half-step and Train/Test RMSE vs. iteration.
- plot_exposure_curve(recs, item_counts, save_path): Cumulative share of top-N
  recommendations vs. movie popularity rank to visualize popularity bias.
"""