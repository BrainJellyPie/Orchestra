"""Hyperparameters of Orchestra on the six tuning data sets.

usage: python src/tuning.py OUT.csv"""

import os
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(k, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import bench
import tables
import orchestra as orc

BASE = {}
VARIANTS = {
    "default": {},
    "penalty 0.05": dict(penalty=0.05),
    "penalty 0.20": dict(penalty=0.20),
    "penalty 0.07": dict(penalty=0.07),
    "penalty 0.15": dict(penalty=0.15),
    "leaf 3": dict(leaf=3),
    "leaf 10": dict(leaf=10),
    "samples 500": dict(samples=500),
    "features .4": dict(features=0.4),
    "features 1.0": dict(features=1.0),
    "80 trees": dict(trees=80),
    "width .15": dict(width=0.15),
    "no reweighting": dict(reweight=False),
}


def one(name, seed, tag, kw):
    a, ya, b, yb, _ = tables.split(name, seed)
    f = bench.predictor().fit(a, ya)
    T = orc.Orchestra(seed=seed, **{**BASE, **kw}).fit(a)
    out = []
    for cond, pop, sh in (("mix", "mix", 0), ("drift", "same", 0.6), ("both", "mix", 0.6)):
        C = bench.case(a, ya, b, yb, seed, pop, sh)
        t = time.time()
        Z = T.tune(C["raw"])
        t = time.time() - t
        h, m = C["drifted"], T.retuned
        e = np.mean(
            [
                np.sqrt(np.mean((T.score(Z[:, j], j) - T.score(C["clean"][:, j], j)) ** 2))
                for j in range(a.shape[1])
            ]
        )
        out.append(
            dict(
                variant=tag,
                data=name,
                seed=seed,
                cond=cond,
                r2=max(-1, bench.r2(C["y"], f.predict(Z))),
                without_drift=bench.r2(C["y"], f.predict(C["clean"])),
                jaccard=(m & h).sum() / (m | h).sum() if (m | h).any() else 1.0,
                error=e,
                sec=t,
            )
        )
    return out


if __name__ == "__main__":
    pick = sys.argv[2].split(";") if len(sys.argv) > 2 else list(VARIANTS)
    out = sys.argv[1]
    for tag in pick:
        r = Parallel(2)(delayed(one)(n, s, tag, VARIANTS[tag]) for n in tables.TUNING for s in (10, 11, 12))
        D = pd.DataFrame(sum(r, []))
        D.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        g = D.groupby("cond")[["r2", "jaccard", "error", "sec"]].mean().round(3)
        print(
            f"{tag:24s} mean {D.groupby('cond').r2.mean().mean():.4f} jac {D.jaccard.mean():.3f} err {D.error.mean():.3f} |",
            {c: tuple(float(v) for v in g.loc[c]) for c in g.index},
            flush=True,
        )
