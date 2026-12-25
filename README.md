# Recommending films by solving ridge problems

**Team:** Manav Sancheti, Krishang Goel, Priyansh Natani, Aradhya Purwar  
**Course:** MTL2003 — Winter Project 12

## Summary

We implement a from-scratch Alternating Least Squares (ALS) matrix-factorization recommender in NumPy and compare it with a per-film mean baseline on the five official MovieLens 100K train/test folds. The recorded five-fold results give a mean test RMSE of **0.9283** for ALS versus **1.0246** for the baseline, a **9.39% reduction** in mean RMSE.

The implementation uses exact ridge-regression updates for user and film latent factors, validation-based hyperparameter selection, and a fallback prediction for users or films whose latent factor is unavailable.

> **Result provenance:** The five-fold table and aggregate values below are transcribed from the experiment log preserved at the bottom of `main.py`. I independently reran the `u1` fold with the same split, seed, grid, and 12 sweeps; its validation and test RMSEs matched the log to four decimal places. The full five-fold grid search was not completed in this environment, so the remaining folds and aggregate should be treated as the repository's recorded run rather than a fresh end-to-end rerun.

## Model

Let \(\Omega\) be the observed user–film ratings. We approximate each rating by a dot product of a user vector \(p_u\in\mathbb{R}^d\) and a film vector \(q_i\in\mathbb{R}^d\):

\[
\widehat r_{ui}=p_u^\top q_i.
\]

The regularized least-squares objective is

\[
J(P,Q)=
\sum_{(u,i)\in\Omega}(r_{ui}-p_u^\top q_i)^2
+\lambda\left(\lVert P\rVert_F^2+\lVert Q\rVert_F^2\right).
\]

### Alternating ridge updates

With the film factors fixed, each user factor is updated independently:

\[
p_u =
\left(\sum_{i\in I_u}q_iq_i^\top+\lambda I_d\right)^{-1}
\left(\sum_{i\in I_u}r_{ui}q_i\right).
\]

Then, with the user factors fixed, each film factor is updated:

\[
q_i =
\left(\sum_{u\in U_i}p_up_u^\top+\lambda I_d\right)^{-1}
\left(\sum_{u\in U_i}r_{ui}p_u\right).
\]

The code solves these small linear systems with `numpy.linalg.solve`; it does not form an explicit matrix inverse. One sweep consists of a complete user update followed by a complete film update. The tiny synthetic example also checks that the regularized objective does not increase after either block update.

## Experimental setup

- **Dataset:** MovieLens 100K, using the five supplied official `u1`–`u5` train/test splits.
- **Validation:** 15% of each `.base` split is held out using a seeded NumPy permutation.
- **Latent dimension:** \(d\in\{2,5,10\}\).
- **Regularization:** \(\lambda\in\{0.05,0.1,0.5,1,2,5,10,20\}\).
- **Training:** 12 alternating sweeps; random initialization with standard deviation 0.05.
- **Selection:** choose \((d,\lambda)\) by validation RMSE separately for each fold.
- **Prediction range:** ALS predictions are clipped to \([1,5]\).
- **Metric:** root mean squared error (RMSE), where lower is better.

The baseline predicts the training mean for each film. If a test film has no training ratings, it falls back to the global training mean. ALS uses the dot product when both latent factors exist and otherwise falls back to the film mean (or global mean if the film is unseen).

## Recorded results

### Per-fold results

| Fold | \(d\) | \(\lambda\) | Validation baseline | Validation ALS | Test baseline | Test ALS |
|---|---:|---:|---:|---:|---:|---:|
| u1 | 2 | 1 | 1.0203 | 0.9272 | 1.0334 | 0.9347 |
| u2 | 2 | 2 | 1.0145 | 0.9177 | 1.0305 | 0.9303 |
| u3 | 2 | 1 | 1.0230 | 0.9314 | 1.0197 | 0.9235 |
| u4 | 2 | 1 | 1.0344 | 0.9348 | 1.0169 | 0.9242 |
| u5 | 2 | 2 | 1.0321 | 0.9379 | 1.0223 | 0.9288 |
| **Mean ± sample SD** | — | — | **1.0248 ± 0.0083** | **0.9298 ± 0.0079** | **1.0246 ± 0.0071** | **0.9283 ± 0.0046** |

The selected latent dimension is \(d=2\) in all five recorded folds. The selected regularization values are \(\lambda=1\) for u1, u3 and u4, and \(\lambda=2\) for u2 and u5.

![Test RMSE by fold](figures/test_rmse_by_fold.png)

### Performance by film training frequency

Films are split by their number of ratings in the full `.base` training fold: fewer than 20 ratings versus at least 20 ratings.

| Film group | Baseline RMSE | ALS RMSE |
|---|---:|---:|
| Few-rated (<20) | 1.2486 ± 0.0298 | 1.1069 ± 0.0178 |
| Many-rated (≥20) | 1.0060 ± 0.0046 | 0.9138 ± 0.0048 |

![Popularity group RMSE](figures/popularity_group_rmse.png)

ALS improves on the per-film mean baseline in both frequency groups. The larger error for less frequently rated films is consistent with having fewer observations from which to estimate a useful film representation.

## Reproduction

Download and extract the [MovieLens 100K dataset](https://grouplens.org/datasets/movielens/100k/). The directory passed to `--data-dir` must contain `u1.base`, `u1.test`, ..., `u5.base`, `u5.test`.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the full five-fold experiment:

```bash
python main.py --data-dir path/to/ml-100k
```

Run the tiny-table objective monotonicity check and one fold:

```bash
python main.py --data-dir path/to/ml-100k --folds 1
```

Print the best validation configurations for each fold:

```bash
python main.py --data-dir path/to/ml-100k --show-grids
```

To use one shared hyperparameter pair selected by averaging validation RMSE across folds:

```bash
python main.py --data-dir path/to/ml-100k --shared-hparams
```

## Repository structure

- `main.py` — complete experiment pipeline: data loading, ALS fitting, baseline, validation tuning, evaluation and diagnostics.
- `requirements.txt` — Python dependencies.
- `src/` — separate module scaffolding; the runnable implementation used for the results above is currently in `main.py`.

## References

- F. M. Harper and J. A. Konstan, “The MovieLens Datasets: History and Context,” *ACM Transactions on Interactive Intelligent Systems*, 2015.
- MovieLens 100K dataset, GroupLens Research: https://grouplens.org/datasets/movielens/100k/
