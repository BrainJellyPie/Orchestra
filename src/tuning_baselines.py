"""Hyperparameters of the comparison methods on the six tuning data sets.

usage: python src/tuning_baselines.py OUT.csv"""

import os
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import bench
import tables
import baselines as B

GRID = {
    "Sinkhorn transport": (B.sinkhorn, "reg", (0.05, 0.1, 0.3, 1.0)),
    "Unbalanced transport": (
        B.unbalanced,
        "reg,reg_m",
        ((0.02, 0.1), (0.02, 1.0), (0.05, 0.03), (0.05, 0.1), (0.05, 0.3), (0.05, 1.0), (0.1, 0.5)),
    ),
    "Mutual nearest neighbors": (
        B.nearest_neighbors,
        "k,sigma",
        ((10, 0.5), (20, 0.5), (20, 1.0), (50, 1.0), (50, 2.0), (50, 4.0), (100, 2.0), (100, 4.0)),
    ),
    "Kernel reconstruction": (B.associative, "h", (0.25, 0.5, 1.0, 2.0)),
    "Blind calibration": (
        B.blind_calibration,
        "energy,lam",
        ((0.9, 0.05), (0.95, 0.05), (0.95, 0.3), (0.95, 1.0), (0.99, 0.05), (0.99, 0.3)),
    ),
    "DANN": (B.dann, "lam", (0.03, 0.1, 0.3, 1.0)),
    "TCA": (B.tca, "mu", (0.001, 0.01, 0.1, 1.0)),
    "DataFix-type repair": (B.datafix, "stop", (0.55, 0.65, 0.75, 0.85)),
    "Drift randomization": (B.drift_randomization, "copies", (5, 10, 20, 40)),
}
rows = []
for name in tables.TUNING:
    for seed in (10, 11):
        a, ya, b, yb, _ = tables.split(name, seed)
        s = B.Site(a, ya, "reg", seed)
        for cond, pop, sh in (("mix", "mix", 0), ("drift", "same", 0.6), ("both", "mix", 0.6)):
            C = bench.case(a, ya, b, yb, seed, pop, sh)
            for m, (f, arg, vals) in GRID.items():
                for v in vals:
                    kw = dict(zip(arg.split(","), v if isinstance(v, tuple) else (v,)))
                    t = time.time()
                    p = f(s, C["raw"].copy(), **kw)
                    rows.append(
                        dict(
                            method=m,
                            setting=str(kw),
                            data=name,
                            seed=seed,
                            cond=cond,
                            r2=max(-1, bench.r2(C["y"], p)),
                            sec=time.time() - t,
                        )
                    )
        pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
        print(name, seed, flush=True)
D = pd.DataFrame(rows)
T = D.pivot_table(index=["method", "setting"], columns="cond", values="r2")
T["mean"] = T.mean(1)
T["sec"] = D.groupby(["method", "setting"]).sec.mean()
print(T.round(3).to_string())
