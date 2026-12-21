# Recommending films by solving ridge problems

**IIT Delhi · MTL103 / MTL2003 · Winter Project 12**  
Krishang Goel · Manav Sancheti · Priyansh Natani · Aradhya Purwar

Can a viewer’s ratings tell us more than a film’s average score? On the 20,000 ratings in MovieLens 100K’s `u1.test`, exact alternating least squares (ALS) reduced RMSE from **1.03341 to 0.93473**. That is a **9.55% reduction in RMSE**. The improvement was larger for films with fewer than 50 training ratings.

| Question | Finding |
|---|---|
| How many factors? | Two gave the lowest validation RMSE of the seven dimensions tested. |
| How much regularisation? | At two factors, λ = 1 scored 0.92506. λ = 2 was close at 0.92544. |
| Which optimiser? | Exact updates were more accurate after 20 sweeps. Batched gradient descent reached nearly the same validation error in 32% less time at the stopping threshold. |
| Which code should anchor `main`? | Use `manav_main` for the required exact solver. Keep the weighted gradient method as a separate experiment. |

[Branch review](#branch-review) · [Model](#model-and-hand-check) · [Dimension](#how-many-factors) · [Penalty](#how-much-regularisation) · [Runtime](#exact-ridge-updates-versus-gradient-descent) · [Test results](#performance-on-unseen-ratings) · [Reproduction](#reproduce-the-study)

## Branch review

The selection criterion is whether a reader can reproduce the assignment’s objective, exact half-sweeps and held-out comparison. The following links pin the versions reviewed.

| Branch | What the code does | Decision |
|---|---|---|
| [`main` · 90abb53](https://github.com/manavdbz07/als-movie-recommender/tree/90abb53ca805619609c6220ca6869cfbfb540609) | The entry point and ALS module describe a planned pipeline. Running the entry point performs no training. | Keep the repository history and replace the scaffold through a reviewed merge. |
| [`manav_main` · 90c3966](https://github.com/manavdbz07/als-movie-recommender/tree/90c3966b39c82cc9fd87b09c70d29c95d827d331) | Solves each ridge system with NumPy, tracks both half-sweeps, separates validation from test, implements film and global means, and has executable toy checks. Five commits ahead of the reviewed main, zero behind. | **Recommended base.** Its mathematical objective and checks match the brief. Address the integration issues below before promotion. |
| [`krishang` · 8876877](https://github.com/manavdbz07/als-movie-recommender/tree/8876877040e08b7d189b202dbc2d25e89cf40b8a) | Runs five independent folds, exports vectors, and uses a separate learning rate per vector. It weights each penalty by rating count and checks cost after a complete sweep. Three commits ahead and two behind main. | Preserve the gradient implementation and five-fold study. Its different objective and split make it unsuitable as the reference solution for the brief. |

**Changes needed before merging.** The [entry point](https://github.com/manavdbz07/als-movie-recommender/blob/90c3966b39c82cc9fd87b09c70d29c95d827d331/main.py) selects fold 5 and `data/`. Default to fold 1 and accept the data directory as an argument. In [`predict_als`](https://github.com/manavdbz07/als-movie-recommender/blob/90c3966b39c82cc9fd87b09c70d29c95d827d331/src/als.py), the clipped array is assigned to `preds_arr` but the function returns `preds`. A one-pair check with factors 2 and 4 returned 8 even with clipping enabled. Return the clipped array when requested and test both modes. Warm/cold reporting alone also misses the distinction between a film with one rating and one with 500. The [study runner](report/investigate.py) selects fold 1, clips explicitly at evaluation, and reports training-count groups. The [reference code](report/src/) preserves the reviewed implementation.

### Why the earlier seven-factor result differs

The [weighted five-fold experiment](https://github.com/manavdbz07/als-movie-recommender/blob/8876877040e08b7d189b202dbc2d25e89cf40b8a/results/free_gd/five_fold/scores.csv) reported **0.92033** with seven factors and λ = 0.12. In that model, a vector with 100 ratings receives a diagonal penalty of 12, while a vector with one rating receives 0.12. The reference study applies the same λ to both. The earlier experiment also used the five supplied test folds to choose settings. Its mean is a model-selection score. Comparing it directly with the single-fold score below would mix changes in penalty, data and optimiser.

## Model and hand check

Only observed pairs enter the loss. A missing rating contributes no error. For viewer $u$ and film $i$, the model predicts $\hat r_{ui}=p_u^Tq_i$. Each coordinate is learned from ratings. Neither genre indicators nor movie titles enter training.

$$
J(P,Q)=\sum_{(u,i)\in\Omega}(r_{ui}-p_u^Tq_i)^2+
\lambda\left(\sum_u\lVert p_u\rVert_2^2+\sum_i\lVert q_i\rVert_2^2\right).
$$

Fix the film vectors. Stack the vectors for films rated by one viewer into $X$ and their ratings into $r$. With $A=X^TX+\lambda I$ and $b=X^Tr$, the gradient is $2(Ap-b)$. Solve $Ap=b$ for this viewer. Exchange users and films for the second half-sweep. Positive λ makes $A$ positive definite, even if $X$ has fewer rows than columns.

**The one-dimensional check** uses film factors 1 and 2, ratings 3 and 5, and λ = 1.

$$
(3-p)^2+(5-2p)^2+p^2=34-26p+6p^2,\qquad
12p-26=0\quad\Rightarrow\quad p=\frac{13}{6}.
$$

The same user-update routine returned **2.1666667**. The second derivative is 12, so the minimum is unique.

### Does every half-sweep decrease the objective?

The toy problem has six known ratings. Dashes are missing entries. The empty row and column test how the solver handles no observations.

| Viewer | A | B | C | D |
|---|---:|---:|---:|---:|
| 1 | 5 | 3 | — | — |
| 2 | 4 | 1 | — | — |
| 3 | 3 | — | 5 | — |
| 4 | — | — | — | — |

Each exact update minimises over one block while the other stays fixed. The previous block is a feasible choice, so the new loss cannot be larger. The joint problem remains non-convex. This argument gives monotonicity without guaranteeing the global minimum.

At $d=2$, λ = 0.5 and seed 42, the toy cost went from **85.1363** to **84.4849** after updating users, then to **54.6264** after updating films. It reached **12.3405** after 10 sweeps. All 20 half-sweeps passed the numerical check, and the empty row and column learned zero vectors. The final MovieLens refit passed all 40 checks and ended at **69,200.55**. Each panel has its own scale. [Toy trace](report/toy.csv) · [Refit trace](report/refit.csv)

![Regularised objective at every half-sweep on the incomplete toy table and the final MovieLens refit](report/objective.png)

## Experimental design

MovieLens 100K contains 100,000 ratings on a 1–5 scale from 943 viewers on 1,682 films. The study follows the split specified in the brief.

| Stage | Ratings | Use |
|---|---:|---|
| Training | 64,000 | Last 80% of a seed-42 permutation of `u1.base`. Fit vectors and training means. |
| Validation | 16,000 | First 20% of that permutation. Rank 56 combinations by validation RMSE. |
| Refit | 80,000 | Train the selected model from a fresh initialisation on all of `u1.base`. Recompute means and counts. |
| Test | 20,000 | Score the refit and baselines on `u1.test`. No user–film pair overlaps the base file. |

For this investigation, the grid and selection use only `u1.base`. The team had already examined `u1.test` in earlier experiments, including five-fold tuning. The reported score is therefore a reproducible benchmark on the prescribed split, with prior exposure to the test data.

Each grid fit uses **20 full sweeps**, matching the branch’s fixed budget. Both factor matrices start from independent normal draws with standard deviation 0.1 and seed 42. Training uses raw dot products. Rating metrics clip predictions to [1, 5]. RMSE is the square root of the mean squared error across individual ratings, in stars. The film-mean validation baseline is **1.01833**. [All 56 runs](report/grid.csv)

## How many factors?

At fixed λ = 1, going from one to two factors lowered validation RMSE from 0.94450 to 0.92506. Going from two to 19 lowered training RMSE from 0.85514 to 0.46318 while validation RMSE rose to 1.15357. The widening gap is consistent with overfitting. Giving each dimension its own penalty softened the effect, but two factors still won.

![Training versus validation at a fixed penalty, and lowest validation RMSE per dimension after tuning](report/dimension.png)

| Factors | Best λ | Train RMSE | Validation RMSE | Fewer than 50 | At least 50 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.1 | 0.90932 | 0.94268 | 1.00210 | 0.91946 |
| **2** | **1** | **0.85514** | **0.92506** | **1.00096** | 0.89501 |
| 3 | 2 | 0.82677 | 0.92965 | 1.01973 | **0.89362** |
| 5 | 5 | 0.81165 | 0.95225 | 1.07199 | 0.90337 |
| 7 | 5 | 0.77081 | 0.96528 | 1.09216 | 0.91328 |
| 10 | 7 | 0.76002 | 0.97491 | 1.11714 | 0.91602 |
| 19 | 10 | 0.75500 | 0.99795 | 1.17520 | 0.92291 |

The last two columns use counts from the 64,000 training rows. They cover 4,357 and 11,643 validation ratings respectively. Three factors performed slightly better on frequent films, but that gain was outweighed by worse predictions on the smaller group. Overall RMSE pools squared errors before taking the square root.

### Which films benefit from more dimensions?

Hold λ = 1 fixed and increase $d$ from 2 to 5. Among the 277 films with at least 20 validation ratings, **118 improved**. For instance, film 240 improved by 0.374 stars while film 1012 worsened by 0.800. These are illustrative extremes from the same validation split. The threshold keeps a single validation rating from determining a film’s result. [Film-level errors for all validation films](report/films.csv)

| MovieLens ID | Training ratings | Validation ratings | RMSE at 2 | RMSE at 5 |
|---:|---:|---:|---:|---:|
| 240 | 94 | 32 | 1.2373 | 0.8634 |
| 324 | 79 | 20 | 1.1950 | 0.8220 |
| 53 | 82 | 23 | 1.1733 | 1.6675 |
| 1012 | 61 | 21 | 0.6477 | 1.4474 |

## How much regularisation?

At two factors, λ = 0.1 left the model flexible enough to fit the training set slightly better than λ = 1, but its validation error was higher. Increasing λ from 1 to 20 pushed both errors up. A large penalty shrinks the vectors and pulls raw dot products towards zero, below the rating scale. At λ = 20 the model even trailed the validation film mean.

![Validation RMSE at eight penalties, showing a shallow minimum at two factors and different minima for five and ten factors](report/penalty.png)

| λ | 0.1 | 1 | 2 | 3 | 5 | 7 | 10 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training, d = 2 | .85186 | .85514 | .86033 | .86861 | .88606 | .90406 | .93158 | 1.03251 |
| Validation, d = 2 | .93507 | **.92506** | .92544 | .93073 | .94585 | .96211 | .98803 | 1.08584 |

The minimum is shallow. λ = 1 beat λ = 2 by only 0.00037 RMSE using unrounded values. At five and ten factors the best tested penalties moved to 5 and 7. The grid identifies a useful range under this particular seed, split and sweep budget.

## Exact ridge updates versus gradient descent

For one vector $v$, the Hessian is $2A$. A full Newton step on this quadratic gives

$$
v_{next}=v-(2A)^{-1}2(Av-b)=A^{-1}b.
$$

The ALS code calls `np.linalg.solve(A, b)` once per observed vector. This is equivalent to one Newton step on the current ridge subproblem. Updating the other block changes that subproblem, so the complete factorisation still needs repeated sweeps.

For gradient descent (GD), we adapted the batched update from `krishang` to the same unweighted $A=X^TX+\lambda I$. It takes ten steps per vector per half-sweep using

$$
v_{t+1}=v_t-2\alpha(Av_t-b),\qquad
\alpha=\frac{1}{2\max_j\sum_k |A_{jk}|}.
$$

The maximum absolute row sum bounds the largest eigenvalue of $A$. This step size controls the decrease of the quadratic. GD reuses $A$ and $b$ for ten steps, then rebuilds them when the opposite block changes.

### Two ways to compare the solvers

Both use the same 64,000 rows, initial factors, $d=2$, λ = 1, loss checks and scoring. The first comparison limits both to 20 sweeps. The second stops each at its first full-sweep relative cost decrease below $10^{-4}$. Neither stopping rule uses validation labels. [Timing runs](report/timing.csv) · [Half-sweep traces](report/convergence.csv)

| Rule | Method | Sweeps | Updates per active vector | Final objective | Validation RMSE | Median seconds |
|---|---|---:|---:|---:|---:|---:|
| Fixed | Exact ALS | 20 | 20 solves | 57,149.96 | 0.925063 | 1.586 |
| Fixed | Batched GD | 20 | 200 gradient steps | 57,326.32 | 0.927907 | 1.092 |
| Relative | Exact ALS | 85 | 85 solves | 55,475.42 | 0.924115 | 6.820 |
| Relative | Batched GD | 86 | 860 gradient steps | 55,480.21 | 0.924152 | 4.618 |

![Objective trajectories and median training seconds for ALS and gradient descent under two stopping rules](report/runtime.png)

At 20 sweeps ALS gained 0.00284 RMSE. At the relative threshold the difference shrank to 0.000037. GD took 32.3% less wall time at that threshold. It batches small matrix-vector operations across users, while the reference ALS code issues a separate solve for each user or film. At two factors, Python and solver-call overhead can matter. This is an implementation-specific timing result.

With $k$ observations per vector, forming the normal matrix costs $O(kd^2)$ in both implementations. A dense direct solve adds $O(d^3)$ and ten cached GD steps add $O(10d^2)$. Poor conditioning can make GD need additional steps. Timings are medians of three serial fits per method in alternating order on an Intel Core Ultra 5 125U, Python 3.14.3 and NumPy 2.4.4, with one BLAS thread requested. The timer includes both updates and both objective calculations, excluding loading, initialisation, scoring and disk writes. Repetitions measure timing variability at a fixed seed.

## Performance on unseen ratings

After selecting $d=2$ and λ = 1, we refit for the original 20 sweeps on all 80,000 base ratings. The training mean was 3.52835. The film baseline averages only the ratings of that film. For an unseen viewer with a known film, ALS uses the film mean. For an unseen film, both methods use the global training mean. [Full metrics including MAE and unclipped results](report/test.csv)

| Test group | Ratings | Distinct films | Global RMSE | Film-mean RMSE | ALS RMSE | Reduction vs film mean |
|---|---:|---:|---:|---:|---:|---:|
| **All** | **20,000** | **1,410** | **1.15368** | **1.03341** | **0.93473** | **9.55%** |
| Few, 0–49 training ratings | 4,395 | 885 | 1.34472 | 1.14725 | 1.00301 | 12.57% |
| Many, 50 or more | 15,605 | 525 | 1.09387 | 0.99901 | 0.91458 | 8.45% |
| Of the few, exactly one | 38 | 32 | 1.91999 | 1.79179 | 1.54352 | 13.86% |
| Of the few, unseen | 32 | 32 | 1.90635 | 1.90635 | 1.90635 | 0% |

The last two rows are subsets of the few-rating group. Fifty is a reporting threshold chosen to separate sparse from well-observed films. Frequent films were easier to predict, yet the largest absolute gain over film means was in the few-rating group. Mean absolute error fell from 0.82757 to 0.72953 stars overall. Clipping changed 252 test predictions, taking ALS RMSE from 0.93594 to 0.93473.

### One rating can give a unique vector and a weak prediction

With only one training rating $r$ from a viewer whose factor is $p$, the film update solves $(pp^T+\lambda I)q=rp$. Its unique solution is

$$
q=\frac{r}{\lVert p\rVert^2+\lambda}p.
$$

Only the direction of $p$ is informed by the rating. Regularisation sets all perpendicular components to zero. A future viewer $v$ receives prediction $r(v^Tp)/(\lVert p\rVert^2+\lambda)$. Adding coordinates creates no extra evidence about that movie. The 38 one-rating test cases averaged 1.54352 RMSE, well above 0.91458 for frequent films. The small sample limits how confidently we can generalise that difference.

## Reproduce the study

Use Python 3 with NumPy, pandas and Matplotlib. Place the original MovieLens 100K files `u1.base` and `u1.test` under `ml-100k/`, or supply their directory with `--data`. Run these commands from the directory containing this README.

```bash
python -m pip install numpy pandas matplotlib
python report/investigate.py --data ml-100k
python report/figures.py
```

The first script runs the hand and toy checks, rebuilds the grid, benchmarks the two optimisers and writes the CSVs. Add `--reuse-grid` to use the saved selection grid. The second script redraws the figures. The [reference modules](report/src/) come from the reviewed `manav_main` commit. The [experiment runner](report/investigate.py) contains the common evaluation policy and GD comparison. The timing results will vary across machines.

For the separate weighted experiment, use `python genre_gd.py` on the [krishang branch](https://github.com/manavdbz07/als-movie-recommender/tree/8876877040e08b7d189b202dbc2d25e89cf40b8a) with all five supplied fold pairs. It writes vectors and scores to `results/free_gd/five_fold/`.

## Data and reading

- GroupLens Research, University of Minnesota. [MovieLens 100K dataset and split documentation](https://grouplens.org/datasets/movielens/100k/). F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
- Yehuda Koren, Robert Bell and Chris Volinsky (2009). [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263), *Computer* 42(8), 30–37.