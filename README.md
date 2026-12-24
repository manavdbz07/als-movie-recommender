# Predicting film ratings with alternating gradient descent

**Krishang Goel · 2025MT61646 · IIT Delhi · Winter Project 12**

On MovieLens 100K, personalisation reduced mean five-fold RMSE from **1.02455 to 0.92250** (9.96%). The model beat film averages on every fold. Its biggest improvement came from films with only 1–10 training ratings.

![Five outer test scores and pooled errors by film history](figures/evaluation.png)

## Run locally

Install the dependencies and place the five [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) pairs (`u1.base`, `u1.test` through `u5.test`) directly in `ml-100k/`.

```bash
python -m pip install -r requirements.txt
python genre_gd.py
```

| Command | Fits | Output |
|---|---:|---|
| `python genre_gd.py` or `--refit` | 6 | Five outer scores and one final model, using saved validation scores |
| `python genre_gd.py --nested` | 506 | Repeat the full search, then refit |
| `python genre_gd.py --final-only` | 1 | Train only the final model |

The default runs the six fits in parallel. Use `--workers 2` to limit concurrency or `--data PATH` to locate the files. Each fit prints cost and change since the previous sweep at sweep 1, every 20 sweeps and at convergence. Test scores appear after training. Repeat `--nested` if the data, solver, split or grid changes.

## What did each fold select?

For each outer fold, we shuffled its 80,000 training ratings with seed 42 and formed five inner folds. Each candidate trained on 64,000 ratings and validated on 16,000, rotating the validation set five times. We froze all five winners before opening the outer test files, then evaluated each refit on 20,000 ratings.

| Fold | d | λ | Inner RMSE | Sweeps | Film mean | Test RMSE |
|---|---:|---:|---:|---:|---:|---:|
| u1 | 5 | 0.12 | 0.92978 | 169 | 1.03341 | 0.92927 |
| u2 | 7 | 0.14 | 0.92943 | 270 | 1.03048 | 0.92382 |
| u3 | 5 | 0.14 | 0.93422 | 111 | 1.01966 | 0.91978 |
| u4 | 5 | 0.12 | 0.93093 | 246 | 1.01688 | 0.91985 |
| u5 | 5 | 0.12 | 0.93149 | 128 | 1.02234 | 0.91979 |
| **Mean** | | | | | **1.02455** | **0.92250** |

**Final model.** Three folds chose the same pair, **d = 5 and λ = 0.12**. Each fold had one vote regardless of test RMSE. The [final model](results/nested/final.npz) trained on all 100,000 distinct ratings in 135 sweeps. Its matrices have shapes 943 × 5 and 1,682 × 5.

The outer mean estimates the fold-specific selection procedure. The final model has no independent test score. Earlier experiments on these ratings informed the grid, so a fresh dataset would provide a stronger check.

[Inner scores](investigation/nested_inner.csv) · [Outer results](investigation/nested_outer.csv) · [Selection code](investigation/nested.py)

## How much capacity helps?

![Validation RMSE across all 20 dimension and penalty pairs](figures/grid.png)

Each cell averages 25 inner validation scores across five outer splits. Gold outlines mark pairs chosen by at least one fold. **Five factors with λ = 0.12** had the lowest average (0.93146) and won three folds.

![Validation RMSE as lambda varies for each dimension and as dimension varies for each lambda](figures/tuning.png)

Read the left plot along a row of the heatmap, holding d fixed. The right plot follows a column, holding λ fixed. Both use the same RMSE scale.

- **Dimension.** At λ = 0.12, moving from 2 to 5 factors improved validation RMSE from 0.93604 to 0.93146. At 10 factors it rose to 0.93526.
- **Penalty.** At 10 factors, increasing λ from 0.075 to 0.14 lowered RMSE from 0.96000 to 0.93300. At 0.20 it climbed to 0.94425. Larger models benefited from stronger regularisation.
- **Sensitivity.** At five factors, λ = 0.12 and 0.14 differed by only 0.00012 RMSE. The data give little reason to insist on one exact penalty.

## Which films benefit?

We pooled each rating’s single outer prediction and grouped it by the film’s training count in that fold. The baseline predicts the film’s training mean. Both methods use the global training mean for unseen films. The factor model also uses it for unseen viewers.

| Training ratings | Test ratings | Film mean RMSE | Model RMSE | Reduction |
|---|---:|---:|---:|---:|
| 0 | 167 | 1.7429 | 1.7429 | 0% |
| 1–10 | 3,271 | 1.3153 | 1.1207 | 14.8% |
| 11–50 | 18,478 | 1.0829 | 0.9643 | 11.0% |
| 51+ | 78,084 | 0.9939 | 0.9004 | 9.4% |

Frequent films had the lowest error. Sparse films gained more because their averages rely on few observations. With one rating, ridge gives a unique update $q=rp/(\|p\|^2+\lambda)$, but one viewer supplies all the directional information.

## Where the model misses

![Share of rounded predictions by actual rating and mean continuous prediction versus actual rating](figures/ratings.png)

Each heatmap row shows what the model predicted for one actual rating. Of the 21,201 five-star ratings, **69.9% rounded to four stars** and only **11.2% rounded to five**. At the other extreme, 78.8% of one-star ratings rounded to two or three. Only the heatmap uses rounded predictions.

Mean absolute error was 0.732 stars. Predictions averaged 2.48 for actual one-star ratings and 3.91 for five-star ratings. The model pulls both extremes toward the middle.

## Model and convergence

The dot product of learned viewer and film vectors predicts a rating. We use only observed ratings, with no genre inputs. Each vector’s penalty scales with its training count.

$$
L = \sum_{(u,i)\in\Omega}(r_{ui}-p_u^\top q_i)^2
+ \lambda\left(\sum_u n_u\|p_u\|^2+\sum_i n_i\|q_i\|^2\right).
$$

Film vectors start uniformly in [0.1, 1) and viewer vectors start at zero. Each sweep takes ten gradient steps on viewers with films fixed, then ten on films with viewers fixed. For a block with design matrix $X$, set $A=X^\top X+\lambda nI$. The [solver](investigation/search.py) uses step size $1/(2\|A\|_\infty)$ for each observed vector. Training stops when the absolute cost change falls below 0.1. Only evaluation clips scores to [1, 5].

**Hand check.** For film factors 1 and 2 and ratings 3 and 5, the brief’s unit penalty gives $p=13/6$. Our count-weighted penalty is $2\lambda$, so λ = 0.5 reproduces that result. On a [tiny incomplete table](investigation/toy.csv), GD loss fell from 85.23 to 6.23 with no increase across 20 half-sweeps.

### Exact ridge versus gradient descent

![Objective versus sweep and median runtime for the matched solvers](figures/solvers.png)

Both methods used u1, five factors, λ = 0.12, identical initialisation and the same stopping rule. An exact ridge solve is one Newton step for the fixed quadratic block.

| Update | Sweeps | Median time | Test RMSE |
|---|---:|---:|---:|
| Gradient descent | 169 | 14.67 s | 0.92927 |
| Exact ridge | 82 | 13.35 s | 0.92899 |

Exact updates roughly halved the sweep count. Each sweep cost more, so the median time savings were smaller. The RMSE gap was just 0.00027 using unrounded scores. [Timings](investigation/timing.csv) cover updates and cost checks in three serial reference runs. They do not measure the parallel sparse refit.

## Reproduce the graphs

From the repository root, run the following after fitting. The first command refreshes the benchmark and toy checks. The second checks all 100,000 outer predictions against the saved fold scores and rebuilds the plots and [frequency table](investigation/frequency.csv).

```bash
python -m investigation.benchmark
python -m investigation.figures
```

The original seven-factor experiment remains available via `python genre_gd.py --fixed`. It writes separate outputs under `results/free_gd/`.

Reading · [Koren, Bell and Volinsky (2009), Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263)
