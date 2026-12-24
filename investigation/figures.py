"""Rebuild the README charts from nested CV outputs and the solver benchmark."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from investigation.nested import ratings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "investigation"
FIG = ROOT / "figures"
BLUE, GREEN, ORANGE, INK = "#3559AB", "#008175", "#B45323", "#192D47"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "axes.titleweight": "bold", "axes.titlepad": 14,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C2CFDA", "xtick.color": INK, "ytick.color": INK,
                     "legend.frameon": False, "axes.axisbelow": True})


def table(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.35), layout="constrained")
    for ax in axes:
        ax.grid(axis="y", color="#E6EBF0")
    return fig, *axes


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=155)
    plt.close(fig)


def tuning():
    rows = table("nested_inner")
    dims = sorted({int(r["d"]) for r in rows})
    penalties = sorted({float(r["lambda"]) for r in rows})
    errors = np.empty((len(dims), len(penalties)))
    for j, d in enumerate(dims):
        for k, lam in enumerate(penalties):
            matches = [r for r in rows if int(r["d"]) == d and float(r["lambda"]) == lam]
            assert len(matches) == 5
            errors[j, k] = np.mean([float(r["mean_rmse"]) for r in matches])
    print(errors)
    fig, left, right = panels()
    for d, values, color in zip(dims, errors, [ORANGE, GREEN, BLUE, "#825597"]):
        left.plot(penalties, values, "o-", color=color, label=f"d = {d}", lw=2)
    left.set(xticks=penalties, xlabel="Penalty λ", ylabel="Mean inner RMSE",
             title="Sensitivity to regularisation")
    left.legend(ncol=2)
    colors = [ORANGE, "#825597", GREEN, BLUE, "#697886"]
    for lam, values, color in zip(penalties, errors.T, colors):
        right.plot(dims, values, "o-", lw=2, color=color, label=f"λ = {lam:g}")
    right.set(xticks=dims, xlabel="Latent dimension d", ylabel="Mean inner RMSE",
              title="Sensitivity to dimension")
    right.legend(ncol=2, loc="upper left", fontsize=10)
    for ax in (left, right):
        ax.set_ylim(errors.min() - .002, errors.max() + .003)
    save(fig, "tuning")

    fig, ax = plt.subplots(figsize=(11, 3.9), layout="constrained")
    heatmap(ax, errors, penalties, dims, "YlGnBu_r", ".5f")
    ax.set(title="Mean inner RMSE  ·  darker is better", xlabel="Penalty λ",
           ylabel="Latent dimension d")
    for row in table("nested_outer"):
        x = penalties.index(float(row["lambda"]))
        y = dims.index(int(row["d"]))
        ax.add_patch(plt.Rectangle((x-.48, y-.46), .96, .92,
                                   fill=False, color="#FFBE55", lw=2.5))
    save(fig, "grid")


def heatmap(ax, values, columns, rows, palette, fmt):
    ax.grid(False)
    im = ax.imshow(values, aspect="auto", cmap=palette)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (y, x), value in np.ndenumerate(values):
        rgb = im.cmap(im.norm(value))[:3]
        color = "white" if np.dot(rgb, [.299, .587, .114]) < .54 else INK
        ax.text(x, y, format(value, fmt), ha="center", va="center",
                color=color, weight="bold", fontsize=11)


def rating_errors(truth, predicted):
    stars = np.arange(1, 6)
    counts = np.zeros((5, 5), dtype=int)
    rounded = np.floor(predicted + .5).astype(int)
    np.add.at(counts, (truth - 1, rounded - 1), 1)
    shares = counts / counts.sum(axis=1, keepdims=True)
    means = [predicted[truth == v].mean() for v in stars]
    fig, left, right = panels()
    heatmap(left, shares, stars, stars, "GnBu", ".1%")
    left.set(title="Predicted stars within each rating", xlabel="Rounded prediction",
             ylabel="Actual stars")
    right.plot(stars, stars, "--", color="#78889B", label="Exact agreement")
    right.plot(stars, means, "o-", color=GREEN, lw=2.5, label="Mean prediction")
    for x, y in zip(stars, means):
        right.annotate(f"{y:.2f}", (x, y), xytext=(0, 12 if x <= 3 else -19),
                       textcoords="offset points", ha="center", weight="bold")
    right.set(title="Predictions move toward the middle", xticks=stars,
              yticks=stars, xlabel="Actual stars", ylabel="Predicted stars")
    right.margins(x=.09)
    right.legend(loc="upper left")
    print("Rounded prediction counts", counts)
    save(fig, "ratings")


def evaluation():
    rows = table("nested_outer")
    baseline, model, history, truth, predicted, pairs = [], [], [], [], [], []
    for k, row in enumerate(rows, 1):
        assert int(row["outer"]) == k
        base = ratings(ROOT / "ml-100k" / f"u{k}.base")
        test = ratings(ROOT / "ml-100k" / f"u{k}.test")
        pairs.append(test[:, :2])
        u, i, y = test.T
        with np.load(ROOT / "results" / "nested" / f"u{k}.npz") as m:
            assert m["d"] == int(row["d"]) and m["lam"] == float(row["lambda"])
            counts = np.bincount(base[:, 1], minlength=i.max()+1)
            sums = np.bincount(base[:, 1], weights=base[:, 2], minlength=len(counts))
            mean = base[:, 2].mean()
            film = np.divide(sums, counts, out=np.full(len(counts), mean), where=counts > 0)[i]
            known = np.isin(u, base[:, 0]) & (counts[i] > 0)
            assert (~known).sum() == int(row["cold"])
            pred = np.full(len(y), mean)
            pred[known] = (m["P"][u[known]-1] * m["Q"][i[known]-1]).sum(axis=1)
            pred = pred.clip(1, 5)
        for values, key, target in [(film, "film_mean_rmse", baseline), (pred, "test_rmse", model)]:
            score = np.sqrt(np.mean((values-y)**2))
            np.testing.assert_allclose(score, float(row[key]), atol=1e-10, rtol=0)
            target.append(score)
        history.extend(zip(counts[i], (film-y)**2, (pred-y)**2))
        predicted.extend(pred)
        truth.extend(y)
    assert len(np.unique(np.vstack(pairs), axis=0)) == len(truth) == 100000
    rating_errors(np.asarray(truth), np.asarray(predicted))
    print("MAE", np.mean(np.abs(np.subtract(predicted, truth))))
    print("By actual rating", [np.mean(np.array(predicted)[np.array(truth)==v]) for v in range(1,6)])
    cnt, film, gd = np.array(history).T
    groups = np.digitize(cnt, [1, 11, 51])
    labels = ["Unseen", "1–10", "11–50", "51+"]
    with (OUT / "frequency.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["training_count", "test_ratings", "film_rmse", "gd_rmse"])
        for j, name in enumerate(["0", "1-10", "11-50", "51+"]):
            mask = groups == j
            writer.writerow([name, mask.sum(), np.sqrt(film[mask].mean()), np.sqrt(gd[mask].mean())])
    fig, left, right = panels()
    x = np.arange(1, 6)
    left.plot(x, baseline, "s-", color=ORANGE, label="Film mean", lw=2)
    left.plot(x, model, "o-", color=GREEN, label="Gradient descent", lw=2)
    left.set(xticks=x, xlabel="Outer fold", ylabel="Test RMSE", title="All five outer tests")
    left.legend(loc="center", ncol=2)
    x = np.arange(4)
    for offsets, values, color in [(-.19, film, ORANGE), (.19, gd, GREEN)]:
        bars = right.bar(x+offsets, [np.sqrt(values[groups == j].mean()) for j in x], .37, color=color)
        right.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    right.set(xticks=x, xticklabels=labels, xlabel="Training ratings per film",
              ylabel="Pooled test RMSE", title="Error by film history")
    right.margins(y=.15)
    save(fig, "evaluation")


def solvers():
    fig, left, right = panels()
    trace, times = table("trace"), table("timing")
    for method, color in [("GD", GREEN), ("Exact", BLUE)]:
        rows = [r for r in trace if r["repeat"] == "1" and r["method"] == method]
        loss = np.array([float(r["loss"]) for r in rows])
        assert len(loss) > 1 and len(times) == 6, "Complete the benchmark first"
        assert np.all(np.diff(loss) <= 1e-7)
        left.semilogy(range(len(loss)), loss, color=color, label=method, lw=2,
                      linestyle="--" if method == "Exact" else "-")
        data = [float(r["seconds"]) for r in times if r["method"] == method]
        bar = right.barh([method], [np.median(data)], height=.45, color=color)
        right.bar_label(bar, fmt="%.2f s", padding=5)
    left.legend()
    left.set(title="Training objective on u1.base", xlabel="Full sweeps", ylabel="Weighted loss · log scale")
    right.grid(False)
    right.margins(x=.22, y=.35)
    right.set(title="Median of three runs", xlabel="Seconds in update and loss calculations")
    save(fig, "solvers")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    evaluation()
    tuning()
    solvers()
