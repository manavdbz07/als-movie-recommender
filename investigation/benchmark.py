"""Matched weighted ridge solvers. Run as python -m investigation.benchmark."""
import csv
import os
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import genre_gd as model

OUT = Path(__file__).parent
DATA = Path(os.environ.get("MOVIELENS_DIR", "ml-100k"))
D, LAM = 5, 0.12


def exact(target, fixed, groups, ids, ratings, lam, steps):
    eye = np.eye(target.shape[1])
    for j, rows in enumerate(groups):
        if len(rows) == 0:
            target[j] = 0
            continue
        x = fixed[ids[rows]]
        target[j] = np.linalg.solve(x.T @ x + lam * len(rows) * eye, x.T @ ratings[rows])


def toy():
    # The brief uses a single penalty of 1. Two weighted terms of 0.5 match it.
    for lam in (0.5, 1.0):
        for update in (exact, model.gradient_descent):
            p = np.zeros((1,1))
            update(p,np.array([[1.],[2.]]),[np.arange(2)],np.arange(2),np.array([3.,5.]),lam,1)
            np.testing.assert_allclose(p[0,0],13/(5+2*lam))
    u = np.array([0,0,1,1,2,2])
    i = np.array([0,1,0,1,0,2])
    y = np.array([5,3,4,1,3,5])
    traces = []
    for update in (exact, model.gradient_descent):
        rng = np.random.default_rng(42)
        p, q = rng.normal(0,.1,(2,3,2))
        history = [model.cost(p,q,u,i,y,.12)]
        for _ in range(10):
            for a,b,x,z in [(p,q,u,i),(q,p,i,u)]:
                update(a,b,model.group_rows(x,len(a)),z,y,.12,10)
                history.append(model.cost(p,q,u,i,y,.12))
        assert np.all(np.diff(history)<=1e-8)
        traces.append(history)
    np.savetxt(OUT/"toy.csv",np.column_stack((np.arange(21)/2,*traces)),
               delimiter=",",header="sweep,exact,gd",comments="")


def run(method, update, repeat, train, test):
    u,i,r = train
    a,b,y = test
    user_rows = model.group_rows(u,u.max()+1)
    movie_rows = model.group_rows(i,i.max()+1)
    p = np.zeros((len(user_rows),D))
    q = np.random.default_rng(42).uniform(.1,1.,(len(movie_rows),D))
    q[np.bincount(i)==0] = 0
    known = np.isin(a,u) & np.isin(b,i)
    previous = model.cost(p,q,u,i,r,LAM)
    elapsed = 0.
    trace = [[method,repeat,0,0.,previous]]
    for sweep in range(1,2001):
        start = perf_counter()
        update(p,q,user_rows,i,r,LAM,10)
        middle = model.cost(p,q,u,i,r,LAM)
        update(q,p,movie_rows,u,r,LAM,10)
        loss = model.cost(p,q,u,i,r,LAM)
        elapsed += perf_counter()-start
        assert loss <= middle+1e-7 and middle <= previous+1e-7
        trace.append([method,repeat,sweep,elapsed,loss])
        if abs(previous-loss)<.1:
            break
        previous = loss
    else:
        raise RuntimeError("Did not converge")
    pred = np.full(len(y),r.mean())
    pred[known] = (p[a[known]]*q[b[known]]).sum(axis=1)
    rmse = np.sqrt(np.mean((pred.clip(1,5)-y)**2))
    print(method,repeat,sweep,elapsed,loss,rmse,flush=True)
    return [method,repeat,sweep,elapsed,loss,rmse], trace


def read(suffix):
    u,i,r = np.loadtxt(DATA/f"u1.{suffix}",usecols=(0,1,2),dtype=int,unpack=True)
    return u-1,i-1,r


if __name__ == "__main__":
    toy()
    train, test = read("base"), read("test")
    methods = [("GD",model.gradient_descent),("Exact",exact)]
    with (OUT/"timing.csv").open("w",newline="") as out, (OUT/"trace.csv").open("w",newline="") as log:
        writer, history = csv.writer(out, lineterminator="\n"),csv.writer(log, lineterminator="\n")
        writer.writerow(["method","repeat","sweeps","seconds","loss","rmse"])
        history.writerow(["method","repeat","sweep","seconds","loss"])
        for rep in (1,2,3):
            for name,update in methods:
                row,trace = run(name,update,rep,train,test)
                writer.writerow(row)
                history.writerows(trace)
                out.flush()
            methods.reverse()
