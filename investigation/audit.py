"""Reconstruct held-out metrics from the branch's saved factors."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).parent
DATA = Path(os.environ.get("MOVIELENS_DIR","ml-100k"))
RESULTS = Path(os.environ.get("MODEL_RESULTS","results/free_gd/five_fold"))


def evaluate(k):
    folder = RESULTS/f"u{k}"
    p,q = [np.loadtxt(folder/f"{name}_vectors.csv",delimiter=",",skiprows=1)[:,1:]
           for name in ("user","movie")]
    assert p.shape[1] == q.shape[1] == 7
    u,i,r = np.loadtxt(DATA/f"u{k}.base",dtype=int,usecols=(0,1,2),unpack=True)
    a,b,y = np.loadtxt(DATA/f"u{k}.test",dtype=int,usecols=(0,1,2),unpack=True)
    assert len(u)==80000 and len(y)==20000 and not set(zip(u,i)).intersection(zip(a,b))
    counts = np.bincount(i,minlength=max(b)+1)
    totals = np.bincount(i,weights=r,minlength=len(counts))
    means = np.divide(totals,counts,out=np.full(len(counts),r.mean()),where=counts>0)
    known = np.isin(a,u) & (counts[b]>0)
    raw = np.full(len(y),r.mean())
    raw[known] = (p[a[known]-1]*q[b[known]-1]).sum(axis=1)
    history = pd.read_csv(folder/"cost.csv").cost.values
    assert np.all(-np.diff(history)[:-1]>=.1) and 0<=history[-2]-history[-1]<.1
    train_pred = (p[u-1]*q[i-1]).sum(axis=1)
    loss = np.sum((r-train_pred)**2)+.12*(np.square(p[u-1]).sum()+np.square(q[i-1]).sum())
    np.testing.assert_allclose(loss,history[-1],atol=1e-6,rtol=0)
    scores = pd.DataFrame(dict(fold=k,user=a,movie=b,rating=y,count=counts[b],
                          global_mean=r.mean(),film_mean=means[b],raw=raw,gd=raw.clip(1,5)))
    return scores, [k,len(history)-1,history[0],history[-1],history[-2]-history[-1],
                    np.sqrt(np.mean((train_pred.clip(1,5)-r)**2))]


def summarize(df,group):
    rows = []
    for key in ["global_mean","film_mean","gd","raw"]:
        err = df[key]-df.rating
        rows.append([group,key,len(df),np.sqrt(np.mean(err**2)),err.abs().mean(),
                     (err.abs()<=.5).mean(),(err.abs()<=1).mean(),err.mean()])
    return rows


if __name__ == "__main__":
    folds, training = zip(*(evaluate(k) for k in range(1,6)))
    df = pd.concat(folds,ignore_index=True)
    assert len(df)==100000 and not df.duplicated(["user","movie"]).any()
    pd.DataFrame(training,columns=["fold","sweeps","initial","final","change","train_rmse"]).to_csv(
        OUT/"training.csv",index=False)
    groups = {"All":df,"Few":df[df["count"]<50],"Many":df[df["count"]>=50]}
    for k,fold in enumerate(folds,1):
        groups[f"u{k}"] = fold
    for lo,hi in [(0,0),(1,1),(2,9),(10,49),(50,99),(100,9999)]:
        groups[f"{lo}-{hi}"] = df[df["count"].between(lo,hi)]
    rows = [row for group,sample in groups.items() for row in summarize(sample,group)]
    metrics = pd.DataFrame(rows,columns=["group","model","n","rmse","mae","within_half","within_one","bias"])
    metrics.to_csv(OUT/"accuracy.csv",index=False)
    print(metrics[metrics.model.isin(["gd","film_mean"])].round(5).to_string(index=False))
    print("Clipped",sum(df.raw!=df.gd),"example",df.iloc[0].to_dict())
    print("Mean",metrics[(metrics.model=="gd")&metrics.group.str.startswith("u")].rmse.mean())
    df[(df.fold==1) & (df.movie==1)].to_csv(OUT/"film1.csv",index=False)
    summary = df.groupby("rating").agg(n=("rating","size"),mean_prediction=("gd","mean"))
    print(summary)
    summary.to_csv(OUT/"calibration.csv")
    pd.crosstab(df.rating,np.floor(df.gd+.5).astype(int)).to_csv(OUT/"rounded.csv")

