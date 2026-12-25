# Movie Recommendation with Alternating Least Squares

A NumPy implementation of **regularized matrix factorization** for the MovieLens 100K dataset, using Alternating Least Squares (ALS) to predict user ratings.

**Course:** MTL2003 — Winter Project 12  
**Team:** Manav Sancheti · Krishang Goel · Priyansh Natani · Aradhya Purwar

---

## Overview

This project implements an ALS recommender from scratch and compares it with a simple per-film mean baseline. The experiment uses the five official MovieLens 100K train/test folds.

Across the recorded folds, ALS achieves a mean test RMSE of **0.9283**, compared with **1.0246** for the baseline — a **9.39% reduction**.

| Model | Mean test RMSE | Sample SD |
|---|---:|---:|
| Per-film mean baseline | 1.0246 | 0.0071 |
| ALS matrix factorization | **0.9283** | **0.0046** |

Lower RMSE indicates more accurate predictions.

> **About the results:** The values in this README are transcribed from the experiment log preserved in `main.py`. The `u1` fold was independently rerun with the same split, seed, hyperparameter grid and 12 ALS sweeps; its validation and test RMSE values matched the log to four decimal places. The complete five-fold grid search was not rerun in this environment. The other fold results and aggregate statistics should therefore be understood as the repository's recorded experiment results, not as a fresh end-to-end rerun.

## 1. Method

### 1.1 Matrix factorization

Let \(\Omega\) denote the set of observed user–film ratings. The model represents each user \(u\) by a latent vector \(p_u \in \mathbb{R}^d\) and each film \(i\) by a latent vector \(q_i \in \mathbb{R}^d\).

The predicted rating is their dot product:

$$
\widehat{r}_{ui} = p_u^\top q_i
$$

The model learns the user and film vectors by minimizing the regularized squared error:

$$
\min_{P,Q}
\left[
\sum_{(u,i)\in\Omega}
\left(r_{ui}-p_u^\top q_i\right)^2
+
\lambda\left(\lVert P\rVert_F^2+\lVert Q\rVert_F^2\right)
\right]
$$

Here, \(\lambda\) controls the strength of regularization, while \(d\) is the number of latent factors.

### 1.2 Alternating ridge-regression updates

Optimizing all user and film factors simultaneously is difficult. ALS instead alternates between two simpler steps.

**User update — hold film vectors fixed.** For each user \(u\), update:

$$
p_u =
\left(
\sum_{i\in I_u}q_iq_i^\top+\lambda I_d
\right)^{-1}
\left(
\sum_{i\in I_u}r_{ui}q_i
\right)
$$

**Film update — hold user vectors fixed.** For each film \(i\), update:

$$
q_i =
\left(
\sum_{u\in U_i}p_up_u^\top+\lambda I_d
\right)^{-1}
\left(
\sum_{u\in U_i}r_{ui}p_u
\right)
$$

In these expressions, \(I_u\) is the set of films rated by user \(u\), and \(U_i\) is the set of users who rated film \(i\). \(I_d\) is the \(d\times d\) identity matrix.

The implementation solves the corresponding linear systems with `numpy.linalg.solve`; it does **not** explicitly calculate matrix inverses. One ALS sweep consists of a complete user update followed by a complete film update. A small synthetic example checks that the regularized objective does not increase after either block update.

## 2. Experimental setup

| Component | Configuration |
|---|---|
| Dataset | MovieLens 100K |
| Evaluation splits | Five official folds: `u1`–`u5` |
| Validation split | 15% of each `.base` file, selected using a seeded NumPy permutation |
| Latent dimension (\(d\)) | 2, 5, 10 |
| Regularization (\(\lambda\)) | 0.05, 0.1, 0.5, 1, 2, 5, 10, 20 |
| ALS training | 12 alternating sweeps |
| Initialization | Random factors, standard deviation 0.05 |
| Hyperparameter selection | Lowest validation RMSE, selected separately for each fold |
| Prediction range | ALS predictions clipped to [1, 5] |
| Evaluation metric | Root mean squared error (RMSE) |

### Baseline and fallback predictions

The baseline predicts the mean rating of a film in the training data. If a film has no training ratings, it uses the global training-set mean.

ALS predicts a rating using the dot product when both the user and film latent factors are available. If a required factor is unavailable, it falls back to the film mean; for an unseen film, it uses the global training mean.

## 3. Results

### 3.1 Results by fold

The best hyperparameter pair for each fold is selected using that fold's validation split.

| Fold | Best \(d\) | Best \(\lambda\) | Validation RMSE: baseline | Validation RMSE: ALS | Test RMSE: baseline | Test RMSE: ALS |
|---|---:|---:|---:|---:|---:|---:|
| u1 | 2 | 1 | 1.0203 | 0.9272 | 1.0334 | **0.9347** |
| u2 | 2 | 2 | 1.0145 | 0.9177 | 1.0305 | **0.9303** |
| u3 | 2 | 1 | 1.0230 | 0.9314 | 1.0197 | **0.9235** |
| u4 | 2 | 1 | 1.0344 | 0.9348 | 1.0169 | **0.9242** |
| u5 | 2 | 2 | 1.0321 | 0.9379 | 1.0223 | **0.9288** |
| **Mean ± sample SD** | — | — | **1.0248 ± 0.0083** | **0.9298 ± 0.0079** | **1.0246 ± 0.0071** | **0.9283 ± 0.0046** |

The selected latent dimension is \(d=2\) for all five recorded folds. The selected regularization value is \(\lambda=1\) for folds u1, u3 and u4, and \(\lambda=2\) for folds u2 and u5.

![Test RMSE by fold](figures/test_rmse_by_fold.png)

### 3.2 Results by film rating frequency

To examine how performance varies with the amount of training data available for a film, films are grouped by their number of ratings in the full `.base` training fold:

- **Few-rated films:** fewer than 20 training ratings.
- **Many-rated films:** 20 or more training ratings.

| Film group | Baseline RMSE | ALS RMSE |
|---|---:|---:|
| Few-rated (<20) | 1.2486 ± 0.0298 | **1.1069 ± 0.0178** |
| Many-rated (≥20) | 1.0060 ± 0.0046 | **0.9138 ± 0.0048** |

![RMSE by film rating frequency](figures/popularity_group_rmse.png)

ALS performs better than the per-film mean baseline in both groups. Both models have higher error on less frequently rated films, where fewer observations are available to estimate reliable film representations.

## 4. Running the project

### Requirements

- Python 3
- NumPy
- pandas
- Matplotlib

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

### Download the dataset

Download and extract [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/). The extracted directory supplied to the program must contain all ten files:

```text
u1.base   u1.test
u2.base   u2.test
u3.base   u3.test
u4.base   u4.test
u5.base   u5.test
```

### Run the experiments

Run all five folds:

```bash
python main.py --data-dir path/to/ml-100k
```

Run the synthetic objective check and the first fold only:

```bash
python main.py --data-dir path/to/ml-100k --folds 1
```

Print the best validation configuration for each fold:

```bash
python main.py --data-dir path/to/ml-100k --show-grids
```

Use one shared hyperparameter pair, selected by averaging validation RMSE across folds:

```bash
python main.py --data-dir path/to/ml-100k --shared-hparams
```

## 5. Repository structure

```text
.
├── main.py
├── requirements.txt
├── README.md
├── figures/
│   ├── test_rmse_by_fold.png
│   └── popularity_group_rmse.png
└── src/
    └── (module scaffolding)
```

- `main.py` contains the runnable experiment pipeline: data loading, baseline prediction, ALS fitting, validation tuning, evaluation and diagnostics.
- `requirements.txt` lists the Python dependencies.
- `figures/` contains the result plots embedded above.
- `src/` contains separate module scaffolding. The implementation used for the recorded results currently resides in `main.py`.

## References

1. F. M. Harper and J. A. Konstan, “The MovieLens Datasets: History and Context,” *ACM Transactions on Interactive Intelligent Systems*, 2015.
2. [MovieLens 100K dataset — GroupLens Research](https://grouplens.org/datasets/movielens/100k/).
