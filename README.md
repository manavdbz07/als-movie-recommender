# Recommending films by solving ridge problems

**IIT Delhi · MTL2003 · Winter Project 12**<br>
Manav Sancheti · Krishang Goel · Priyansh Natani · Aradhya Purwar

On 20,000 held-out MovieLens ratings, **two latent factors reduced RMSE by 9.55%** over predicting each film’s average rating. The largest gain came from films with just 1–10 training ratings.

## Three implementations, one test set

Each implementation tuned on part of `u1.base`, refit on all 80,000 ratings and predicted `u1.test`. Lower RMSE is better.

| Implementation | Update rule | d | λ | Sweeps | Test RMSE |
|---|---|---:|---:|---:|---:|
| [Krishang](https://github.com/manavdbz07/als-movie-recommender/blob/krishang/investigation/refit.csv) | Alternating gradient descent, count-weighted ridge | 7 | 0.14 | 145 | **0.9278** |
| [Manav](src/als.py) | Exact alternating least squares (ALS) | 2 | 1 | 20 | 0.9347 |
| [Priyansh](https://github.com/manavdbz07/als-movie-recommender/tree/Priyansh-main) | Exact ALS with per-fold tuning | 2 | 1 | 12 | 0.9347 |

**Why Manav’s implementation on `main`?** It solves the project’s ridge objective exactly for each fixed block, records the loss after every half-sweep and reports errors across four film-frequency groups. Priyansh’s single-file runner makes it easy to repeat the experiment across all five folds.

Krishang achieved the lowest error. His penalty scales with each user’s or film’s rating count, so λ has a different meaning. The search grids and validation sizes also differed. The 0.0069 advantage cannot be attributed to gradient descent alone.

## How the selected model learns

Each viewer and film gets a vector of $d$ learned features. Only observed ratings enter the loss.

$$
L(P,Q)=\sum_{(u,i)\in\Omega}(r_{ui}-p_u^\top q_i)^2
+\lambda(\|P\|_F^2+\|Q\|_F^2).
$$

With film vectors fixed, stack the films a viewer rated into $X$ and solve $(X^\top X+\lambda I)p=X^\top r$. Each quadratic needs one Newton step, implemented with `numpy.linalg.solve`. Swap roles and update all films to complete one sweep.

- **Hand check.** For factors 1 and 2, ratings 3 and 5, and λ = 1, the first update gives $p=(3+2\times5)/(1^2+2^2+1)=13/6$.
- **Descent check.** The tiny incomplete table’s loss fell from 85.14 to 12.34 without increasing in any of 20 half-sweeps. The full refit fell from 1,096,152 to 69,201 in 20 sweeps.

## How dimension and regularisation affect RMSE

We used 64,000 training ratings and 16,000 validation ratings from `u1.base` (seed 42). Each cell shows validation RMSE after 20 sweeps.

| d ╲ λ | 0.1 | 1 | 5 | 10 | 20 |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.9351 | **0.9251** | 0.9458 | 0.9880 | 1.0858 |
| 5 | 1.0172 | 0.9720 | 0.9523 | 0.9817 | 1.0772 |
| 10 | 1.1379 | 1.0505 | 0.9759 | 0.9854 | 1.0759 |

<img src="figures/grid_search_rmse.png" width="49%" alt="Validation RMSE against lambda for each dimension"> <img src="figures/objective_vs_sweep.png" width="49%" alt="Training objective drops most in the first two sweeps">

**Dimension.** At λ = 1, increasing d from 2 to 10 lowered training loss from 57,150 to 40,016 while validation RMSE rose from 0.9251 to 1.0505. The extra factors overfit.

**Penalty.** Increasing λ from 0.1 to 5 helped d = 10 substantially. Both larger models peaked in accuracy at λ = 5, but neither beat **d = 2, λ = 1**. At λ = 20 every model performed worse than at λ = 5.

## Where personalisation helps

After refitting, test RMSE was **0.9347** for ALS, **1.0334** for film means and **1.1537** for the global mean. ALS missed by **0.7295 stars** on average (MAE).

| Training ratings per film | Test ratings | Film mean RMSE | ALS RMSE | Reduction |
|---|---:|---:|---:|---:|
| 0 | 32 | 1.9064 | 1.9064 | 0% |
| 1–10 | 723 | 1.3294 | 1.1194 | 15.8% |
| 11–50 | 3,787 | 1.0984 | 0.9697 | 11.7% |
| 51+ | 15,458 | 0.9980 | 0.9132 | 8.5% |

<img src="figures/freq_vs_infreq_rmse.png" width="49%" alt="Film means versus ALS by training count"> <img src="figures/dim_by_frequency.png" width="49%" alt="At lambda one, two factors win in every seen-film group">

Frequent films had the lowest error, but sparse films gained the most over their noisy averages. With just one rating, ridge gives a unique film vector $q=rp/(\|p\|^2+\lambda)$, yet only one viewer informs its direction. At λ = 1, increasing d helped none of the three seen-film groups on average.

Predictions are clipped to 1–5 at evaluation. An unseen viewer gets the film mean. An unseen film gets the global training mean, explaining the tie on all 32 cold-start ratings.

## Reproduce the main results

Place `u1.base` and `u1.test` from [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) in `data/`, then run from the repository root.

```bash
python -m pip install -r requirements.txt
python main.py
```

[Experiment](main.py) · [ALS solver](src/als.py) · [Evaluation](src/evaluate.py) · [Figures](figures/)
