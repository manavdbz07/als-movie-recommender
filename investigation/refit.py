"""Select on u1.base only and score the fresh refit on u1.test."""
from pathlib import Path
import numpy as np
import pandas as pd
from investigation.audit import DATA, OUT
from investigation.search import evaluate

if __name__ == "__main__":
    grid = pd.read_csv(OUT/"inner.csv")
    best = grid.loc[grid.rmse.idxmin()]
    d, lam = int(best.d), float(best["lambda"])
    result = evaluate((DATA,d,lam,1))
    print(result)
    pd.DataFrame([result],columns=["d","lambda","fold","sweeps","rmse"]).to_csv(
        OUT/"refit.csv",index=False)
    films = pd.read_csv(OUT/"films2.csv").merge(pd.read_csv(OUT/"films7.csv"),
            on=["movie_id","training","validation"],suffixes=("_2","_7"))
    films["delta"] = films.rmse_7-films.rmse_2
    sample = films[films.validation>=20].sort_values("delta")
    print(len(sample), (sample.delta<0).sum(),sample.head(3),sample.tail(3))
    for _,part in films.groupby(films.training>=50):
        print(part.validation.sum(), np.sqrt(np.average(part[["rmse_2","rmse_7"]]**2,
                          weights=part.validation,axis=0)))
