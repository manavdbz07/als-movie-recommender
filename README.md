# Can seven numbers predict a movie rating?

**MovieLens 100K · Weighted alternating gradient descent · IIT Delhi, Project 12**  
Krishang Goel · `2025MT61646` · [Model](genre_gd.py) · [Run locally](#run-locally) · [Reproduce the investigation](#reproduce-the-investigation)

![Five-fold comparison. Gradient descent beats the film mean in each fold, averaging 0.92033 RMSE.](investigation/folds.png)

Two people gave *Toy Story* two stars. The model predicted **2.68** for one and **4.40** for the other. What did it learn about their tastes, and when does that extra information help?

In fold 1, film 1 had 383 training ratings and a mean of 3.89. A film-average predictor gives everyone that same score. Our model takes the dot product of two seven-dimensional vectors, one for the viewer and one for the film. It learned both from ratings alone.

| Viewer | Film mean | Personalised prediction | Actual | Which was closer? |
|---:|---:|---:|---:|---|
| 49 | 3.89 | 2.68 | 2 | Personalised by 1.21 stars |
| 340 | 3.89 | 4.31 | 5 | Personalised by 0.41 stars |
| 213 | 3.89 | 4.40 | 2 | Film mean by 0.50 stars |

These examples illustrate both outcomes. Across 100,000 held-out predictions, personalisation reduced pooled RMSE by **10.17%**. It put **5,974 more predictions within one star** of the actual rating. [All fold-1 predictions for this film](investigation/film1.csv) · [Accuracy tables](investigation/accuracy.csv)

[Model](#what-the-model-learns) · [Five folds](#what-does-092033-mean) · [Dimension and λ](#why-seven-factors) · [Film history](#which-films-benefit) · [Solver benchmark](#exact-ridge-or-gradient-descent) · [Failure analysis](#where-the-model-misses)

## Run locally

From the repository root, with the five original `ml-100k/uN.base` and `uN.test` pairs in place, run

```bash
python -m pip install numpy
python genre_gd.py
```

The script trains five independent models in parallel. Each [fold directory](results/free_gd/five_fold/) receives `user_vectors.csv`, `movie_vectors.csv` and `cost.csv`. The [scorecard](results/free_gd/five_fold/scores.csv) records sweeps, fallback counts and RMSE. A fresh run replaces these outputs.

| Setting | Default | Where to change it |
|---|---:|---|
| Latent dimension | 7 | `DIMENSIONS` in [genre_gd.py](genre_gd.py#L10) |
| Penalty | 0.12 | `--lam` |
| Gradient steps per block | 10 | `--steps` |
| Absolute cost-change tolerance | 0.1 | `--tolerance` |
| Maximum sweeps | 2,000 | `--max-sweeps` |
| Initialisation seed | 42 | `fit()` |

## What the model learns

For an observed viewer–film pair $(u,i)$, write the actual rating as $r_{ui}$ and the prediction as $p_u^Tq_i$. With 943 viewers and 1,682 films, seven factors give up to **18,375 scalar parameters** for a table with 1,586,126 possible entries. Each fit sees 80,000 of those entries. Missing pairs contribute no training error.

Film coordinates start as independent uniform draws in $[0.1,1)$ and user coordinates start at zero. If both started at zero, both gradients would vanish. The model reads user IDs, film IDs and ratings. A coordinate has no fixed genre label. Rotating both sets of vectors by the same orthogonal matrix preserves every prediction.

### Why weight the penalty by rating count?

Let $n_u$ and $n_i$ count a viewer’s and a film’s training ratings. The [implemented objective](genre_gd.py#L14) is

$$
J(P,Q)=\sum_{(u,i)\in\Omega}(r_{ui}-p_u^Tq_i)^2
+\lambda\left(\sum_u n_u\lVert p_u\rVert_2^2+\sum_i n_i\lVert q_i\rVert_2^2\right).
$$

The code adds both penalties inside the observed-pair sum. A viewer with 100 ratings therefore contributes 100 copies of their penalty. The project brief penalises each vector once. This branch deliberately investigates the count-weighted variant.

For one active vector $v$ with $n$ observations, divide its subproblem by $n$. The result is **mean squared error plus $\lambda\lVert v\rVert^2$**. The same λ now controls shrinkage relative to an average error for every vector. With an unweighted penalty the corresponding coefficient would be $\lambda/n$. Using the same numerical λ in the two models changes the effective shrinkage.

### One sweep, from code to equations

1. **Group the observed rows.** [`group_rows`](genre_gd.py#L24) builds row indices for each viewer and film. For a viewer, $X$ contains just the film vectors they rated, and $r$ holds those ratings.
2. **Fix films and learn viewers.** [`gradient_descent`](genre_gd.py#L30) caches $A=X^TX+\lambda nI$ and $b=X^Tr$. It updates all viewer vectors in a batch for ten steps.
3. **Swap the roles.** Each film uses its raters’ newly updated vectors. Ten more gradient steps complete a sweep.
4. **Check the objective.** [`fit`](genre_gd.py#L55) rejects a non-finite cost or an increase greater than $10^{-7}$. It stops when the absolute change over one full sweep is below 0.1. This threshold is in total objective units, independent of the RMSE scale.

For an active vector the update is

$$
v\leftarrow v-2\alpha(Av-b),\qquad
\alpha=\frac{1}{2\max_j\sum_k |A_{jk}|}.
$$

The maximum absolute row sum bounds the largest eigenvalue of $A$. Since the Hessian is $2A$, this gives a conservative step for the current quadratic. Each vector gets its own rate, recomputed when the opposite block changes. Empty vectors use a zero-gradient path and receive a fallback at prediction time. The two blocks together form a non-convex problem.

### A hand check that catches a weighting mistake

Take film factors 1 and 2 with ratings 3 and 5. The brief’s example is $(3-p)^2+(5-2p)^2+p^2$. Differentiation gives $12p-26=0$, hence $p=13/6$.

In this implementation the coefficient of $p^2$ is $2\lambda$. The update is therefore $p=13/(5+2\lambda)$. **λ = 0.5 reproduces 13/6. With λ = 1 the correct weighted answer is 13/7.** In one dimension the step size above reaches the quadratic minimum in one step. The [executable check](investigation/benchmark.py) verifies both answers for GD and the direct solver.

## What does 0.92033 mean?

Each fold trains from scratch on its supplied 80,000-row base file and predicts its 20,000-row test file. The [audit](investigation/audit.py) checks that training and test pairs are disjoint in each fold and that the five test files cover 100,000 distinct pairs. The five training sets overlap. Every mean and film count below comes from that fold’s training file.

| Fold | Film-mean RMSE | Model RMSE | Model MAE | Sweeps | Fallbacks |
|---|---:|---:|---:|---:|---:|
| u1 | 1.03341 | 0.92629 | 0.73355 | 176 | 32 |
| u2 | 1.03048 | 0.92181 | 0.72706 | 327 | 36 |
| u3 | 1.01966 | 0.91612 | 0.72428 | 238 | 36 |
| u4 | 1.01688 | 0.91904 | 0.72718 | 276 | 27 |
| u5 | 1.02234 | 0.91838 | 0.73061 | 162 | 36 |
| **Mean** | **1.02455** | **0.92033** | **0.72854** | **235.8** | **33.4** |

RMSE is in stars and gives larger errors extra weight. The branch reports the arithmetic mean of five RMSEs. Pooling all squared errors before taking the square root gives **0.92034**. The difference comes from the order of averaging and taking the square root.

| Pooled over all 100,000 predictions | RMSE ↓ | MAE ↓ | Within ½ star ↑ | Within 1 star ↑ |
|---|---:|---:|---:|---:|
| Training-set global mean | 1.12569 | 0.94473 | 34.17% | 61.32% |
| Training-set film mean | 1.02457 | 0.81742 | 37.07% | 67.04% |
| **Seven-factor GD** | **0.92034** | **0.72854** | **41.67%** | **73.01%** |

The film baseline falls back to the global mean for an unseen film. Our model uses the global mean if either factor is untrained. Training uses raw scores. Clipping at evaluation changed 539 predictions and reduced pooled RMSE from 0.92128 to 0.92034. The observed improvement over film means is much larger than the clipping effect.

> **How to interpret the score.** We used all five supplied test folds to tune the branch defaults. The 0.92033 figure is a cross-validation selection score. A separate exercise below follows the brief’s within-base validation protocol. The team had already examined these folds, so a fully independent estimate would require fresh data or an outer evaluation loop.

## Why seven factors?

The original search tested 63 dimension–penalty pairs across 12 dimensions. Three additional settings at seven factors extended the penalty curve, giving **66 settings and 330 fold fits**. The search refined promising regions, so the number of λ values differs by dimension. The left plot includes a common λ = 0.125 comparison across all 12 dimensions. The horizontal positions show tested values in order. [Original grid](investigation/grid.csv) · [Additional runs](investigation/tail.csv)

![Mean RMSE declines up to seven factors after penalty tuning and varies little thereafter. The penalty curve rises on both sides of 0.12.](investigation/tuning.png)

| Factors | Best tested λ | Mean RMSE | Factors | Best tested λ | Mean RMSE |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.075 | 0.92743 | 9 | 0.125 | 0.92129 |
| 3 | 0.100 | 0.92396 | 10 | 0.125 | 0.92122 |
| 5 | 0.115 | 0.92200 | 15 | 0.125 | 0.92158 |
| 6 | 0.115 | 0.92117 | 19 | 0.125 | 0.92124 |
| **7** | **0.120** | **0.92033** | 25 | 0.125 | 0.92119 |
| 8 | 0.115 | 0.92055 | 30 | 0.125 | 0.92062 |

Among the prescribed dimensions 2, 5 and 10, **10 performed best**. Extending the search, seven beat eight by 0.00022 RMSE and 30 by 0.00029. Eight actually scored better on folds 3, 4 and 5. Seven is a compact choice with a slight average advantage. Repeating the search with different initialisations could change the ranking.

### How sensitive is the penalty?

| λ at d = 7 | 0.05 | 0.075 | 0.10 | 0.115 | 0.12 | 0.125 | 0.14 | 0.15 | 0.20 | 0.30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean RMSE | .94736 | .93062 | .92180 | .92038 | **.92033** | .92043 | .92183 | .92361 | .93982 | .98264 |

Weak shrinkage allows a few ratings to move vectors substantially. Strong shrinkage pulls dot products towards zero, a poor prediction on a 1–5 scale. The practical finding is the broad low-error region around 0.115–0.125. Moving from 0.115 to 0.12 changed the mean by less than 0.00005.

### What if we select using only u1.base?

For the project’s prescribed split, a seed-42 permutation reserves 16,000 of the 80,000 base rows for validation. We fit the remaining 64,000 and compare every combination of four dimensions and five penalties. The table shows validation RMSE. [Twenty fits](investigation/inner.csv) · [Full-base refit](investigation/refit.csv)

| d / λ | 0.075 | 0.10 | 0.12 | 0.14 | 0.20 |
|---:|---:|---:|---:|---:|---:|
| 2 | .923771 | .924430 | .926229 | .929029 | .942627 |
| 5 | .934453 | .927181 | **.923675** | .923745 | .936743 |
| 7 | .937113 | .926092 | .924092 | **.923672** | .936667 |
| 10 | .949172 | .929930 | .926727 | .924710 | .937181 |

Seven factors with λ = 0.14 edged out five with λ = 0.12 by **0.0000039** using unrounded scores. We refit the winner on all 80,000 base rows for 145 sweeps. On the 20,000 `u1.test` ratings, RMSE was **0.92776**, compared with **1.03341** for film means. The five-fold defaults remain the configuration used in the rest of this report.

## Which films benefit?

We classify each prediction by the number of ratings its film received in the corresponding training fold. The 50-rating cut separates less observed films from better observed films. The detailed count bands show how much that single cut hides.

| Film history | Held-out ratings | Film mean | Seven-factor GD | RMSE reduction |
|---|---:|---:|---:|---:|
| Fewer than 50 | 21,218 | 1.12862 | 1.00016 | 11.38% |
| 50 or more | 78,782 | 0.99469 | 0.89763 | 9.76% |
| Zero, included above | 167 | 1.74295 | 1.74295 | 0% |
| Exactly one, included above | 211 | 1.86893 | 1.58010 | 15.45% |

![Pooled RMSE by film history, and validation errors at two versus seven factors for 277 films](investigation/history.png)

**Does a wider vector help a sparse film?** The answer depends on the comparison. Against the film mean, GD improves both groups. Against a two-factor model, the picture changes. On the separate validation split at fixed λ = 0.12, increasing the dimension from 2 to 7 **raised** RMSE from 0.99243 to 1.00738 on 4,357 infrequent-film ratings. It **lowered** RMSE from 0.90021 to 0.89092 on the other 11,643. The larger group drove the overall improvement.

Of 277 films with at least 20 validation observations, 180 improved. Film 240 went from 1.23262 to 0.89046, while film 1012 went from 0.68109 to 0.92717. The scatter plot uses one point per film. The group scores weight each rating equally. [Two-factor breakdown](investigation/films2.csv) · [Seven-factor breakdown](investigation/films7.csv)

### A unique vector from a single rating

For one rating $r$ from viewer $p$, the film’s exact ridge target is

$$
q^*=\frac{r}{\lVert p\rVert^2+\lambda}p.
$$

The positive penalty gives a unique minimiser. The sole observation constrains the component parallel to $p$, and the penalty drives every perpendicular component to zero at the minimum. A new viewer’s prediction depends entirely on their alignment with that one rater. This explains how a well-defined update can coexist with a **1.58010 RMSE** on one-rating cases. Ten GD steps approximate this target.

## Exact ridge or gradient descent?

For fixed opposite factors, the Hessian is $2A$. One Newton step sends $v$ to $v-(2A)^{-1}2(Av-b)=A^{-1}b$. The exact benchmark computes that solution with `np.linalg.solve`. Both methods alternate because changing one block changes the other block’s ridge systems.

We compared the two update rules with **the same count-weighted objective**, fold 1, seven factors, λ = 0.12, seed 42 and absolute tolerance 0.1. The benchmark uses identical factors at initialisation. It also checks the cost between the two halves of every sweep. [Benchmark code](investigation/benchmark.py) · [All timed fits](investigation/timing.csv) · [Sweep traces](investigation/trace.csv)

| Measure | Gradient descent | Exact ridge |
|---|---:|---:|
| Per active vector, per sweep | 10 gradient steps | 1 linear solve |
| Sweeps to tolerance | 176 | 55 |
| Updates per active vector | 1,760 steps | 55 solves |
| Median time for the first 20 sweeps | 1.92 s | 2.37 s |
| Median time to tolerance | 16.87 s | 6.58 s |
| Final training objective | 127,252.22 | 127,249.15 |
| Fold-1 RMSE | **0.92629** | 0.92676 |

![One gradient descent sweep is cheaper, but direct solves reach the tolerance faster](investigation/timing.png)

**GD saved about 20% per sweep, yet took 2.57 times as long to finish.** The direct update needed fewer sweeps. Its final training cost was marginally lower, while the GD prediction error was 0.00047 lower. One fold and one seed give little reason to prefer either solver on accuracy. Exact ridge has the clearer runtime advantage in this experiment.

For $n$ observed ratings of a vector, both implementations spend $O(nd^2)$ forming the normal matrix. The remaining dense work is $O(d^3)$ for a solve or $O(10d^2)$ for ten cached gradient steps. A cheaper step can still lose on total runtime when many more steps are required.

<details>
<summary>Timing protocol and convergence checks</summary>

Three serial runs per method alternated order on an Intel Core Ultra 5 125U, Python 3.14.3 and NumPy 2.4.4. The benchmark requests one BLAS thread. Wall time includes both updates and both loss evaluations per sweep. It excludes loading, grouping, initialisation, prediction and file writes. These single-fold times differ from the normal five-worker command. The three fits use identical seeds to measure timing variation.

The incomplete toy table uses observed triples (viewer, film, rating) with zero-based IDs: (0,0,5), (0,1,3), (1,0,4), (1,1,1), (2,0,3), (2,2,5). Both two-dimensional factor matrices start with small Gaussian draws, seed 42, λ = 0.12. Both solvers passed all 20 half-sweep checks. GD moved from 85.2301 to 82.8652 after the first user update, 10.5228 after the first sweep and 6.2255 after ten sweeps. [Toy trace](investigation/toy.csv)

![Toy half-sweeps and real training loss by full sweep. The toy curves nearly coincide.](investigation/solvers.png)

The main training loop checks complete sweeps. The benchmark adds half-sweep checks. A falling objective establishes progress on the regularised training problem. Validation RMSE can follow a different trajectory.

</details>

## Where the model misses

**One-star and five-star reactions are the hardest to reproduce exactly.** The mean prediction is 2.47 for actual one-star ratings and 3.92 for actual five-star ratings. Of 21,201 five-star cases, 14,720 rounded to four and 2,570 rounded to five. The model compresses individual reactions toward the centre.

![Row-normalised prediction heatmap and mean prediction by actual rating](investigation/ratings.png)

The heatmap rounds only for display. All reported RMSE and MAE values use continuous predictions. The mean signed error, prediction minus truth, was **−0.130 stars**. A useful follow-up would fit explicit viewer and film intercepts using training data, then test whether they reduce that bias and improve held-out RMSE. These experiments measure rating prediction. A real top-five recommendation task would also need a ranking metric. [Counts behind the heatmap](investigation/rounded.csv) · [Mean predictions](investigation/calibration.csv)

## Reproduce the investigation

The main model needs NumPy. The analysis scripts additionally use pandas, SciPy and Matplotlib. Run these commands at the repository root. Run the default model first if the saved vectors came from another configuration.

```bash
python -m pip install numpy pandas scipy matplotlib
python genre_gd.py
python -m investigation.audit
python -m investigation.benchmark
python -m investigation.search --inner
python -m investigation.refit
python -m investigation.figures
```

The figures use the included full search tables. To regenerate all 330 fold fits as well, run `python -m investigation.search` before regenerating the figures. The [search script](investigation/search.py) reads the original parameter pairs from `grid.csv`, adds the three tail settings and uses sparse matrix products to sum the same per-vector normal equations. It checks the expanded objective against the direct sum. The branch’s own gradient routine reproduced the winning setting on all five folds.

- [Training history](investigation/training.csv) records the starting objective, final objective, last change and training error by fold.
- [Audit code](investigation/audit.py) reconstructs predictions from the saved vectors, verifies each final cost, checks fold coverage and calculates all baselines.
- [Plot code](investigation/figures.py) generates the six figures from CSVs. [Refit code](investigation/refit.py) selects the best inner-validation pair and evaluates it on fold 1.

### Data and references

- GroupLens Research, University of Minnesota. [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) · F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
- Yehuda Koren, Robert Bell and Chris Volinsky (2009). [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263). The branch uses the basic dot-product model and investigates a frequency-weighted penalty with approximate alternating updates.

