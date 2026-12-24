"""Main experiments.

usage: python run_all_orchestra_experiments.py STAGE [STAGE ...] | all
stages: bench variants amount selection samples other_drift models home_simulation theory identity
        twin twin_example months air sites penalty
The results are written to output/<stage>.csv, or to the folder in ORCHESTRA_OUT."""

import os
import sys
import time
import warnings

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(k, "1")
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, "src"))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
import bench
import tables
import baselines as B
import orchestra as orc
import realdata as rd

OUT = os.environ.get("ORCHESTRA_OUT", os.path.join(H, "output"))
os.makedirs(OUT, exist_ok=True)
JOBS = int(os.environ.get("ORCHESTRA_JOBS", 2))
CONDS = dict(none=("same", 0.0), mix=("mix", 0.0), drift=("same", 0.6), both=("mix", 0.6))
SEEDS = (20, 21, 22)


def run_stage(stage, tasks, fn):
    """Compute all tasks of a stage. Each task returns {part: [rows]}, written to <stage>.csv or <stage>_<part>.csv."""
    collected = {}
    for result in Parallel(JOBS)(delayed(fn)(*t) for t in tasks):
        for part, rows in result.items():
            collected.setdefault(part, []).extend(rows)
    for part, rows in collected.items():
        name = stage + (f"_{part}" if part else "") + ".csv"
        pd.DataFrame(rows).to_csv(os.path.join(OUT, name), index=False)
    print(f"{stage}: {len(tasks)} tasks completed", flush=True)


def quality(task, y, p):
    if task == "reg":
        return max(-1.0, bench.r2(y, p))
    return float((np.asarray(p).argmax(1) == y).mean())


def redundancy(T, seed=0):
    """Redundancy: out-of-bag R2 of a forest that predicts each sensor from the other sensors at home."""
    from sklearn.ensemble import ExtraTreesRegressor

    return np.array(
        [
            max(
                0.0,
                ExtraTreesRegressor(
                    60, min_samples_leaf=5, bootstrap=True, oob_score=True, random_state=seed, n_jobs=1
                )
                .fit(np.delete(T.G, j, 1), T.G[:, j])
                .oob_score_,
            )
            for j in range(T.d)
        ]
    )


def rmse(T, A, C):
    return np.array([np.sqrt(np.mean((T.score(A[:, j], j) - T.score(C[:, j], j)) ** 2)) for j in range(T.d)])


# ---- comparison on 26 data sets
def fisher_scores(s, R, n_null=30):
    """Conditional score test with a Gaussian model (Kulinski et al. 2020); threshold from resampled home samples."""
    r = np.random.RandomState(0)
    A = s.A
    T = np.clip(s.std(R), -8, 8)
    d = A.shape[1]

    def stat(P, Q):
        f = lambda X: (X.mean(0), np.linalg.inv(np.cov(X.T) + 1e-3 * np.eye(d)))
        (m1, K1), (m2, K2) = f(P), f(Q)
        Z = np.vstack([P, Q])
        return ((((Z - m1) @ K1) - ((Z - m2) @ K2)) ** 2).mean(0)

    null = np.array(
        [stat(A[r.permutation(len(A))[: len(A) // 2]], A[r.choice(len(A), len(T))]) for _ in range(n_null)]
    )
    v = stat(A, T)
    return v / (null.mean(0) + 1e-12), v > np.maximum(null.max(0), 1e-12)


def finders(s, T, R):
    """Detection of drifted sensors: every method returns a score and a decision for each sensor."""
    from scipy.stats import ks_2samp

    d = R.shape[1]
    k = np.where(s.sensor)[0]
    ev = sensor_gains(T)
    out = {"Orchestra": (ev, T.retuned.copy())}
    q = [ks_2samp(R[:, j], s.X[:, j]) for j in range(d)]
    out["KS test"] = (np.array([v.statistic for v in q]), np.array([v.pvalue for v in q]) < 0.05 / d)
    out["Conditional score test"] = fisher_scores(s, R)
    m = B.datafix_mask(s, R)
    from sklearn.ensemble import RandomForestClassifier

    f = RandomForestClassifier(100, min_samples_leaf=3, random_state=0, n_jobs=1).fit(
        np.vstack([s.A, s.std(R)]), np.r_[np.zeros(len(s.A)), np.ones(len(R))]
    )
    out["Domain classifier"] = (f.feature_importances_ + m, m)
    return {a: (b[k], c[k]) for a, (b, c) in out.items()}, k


def sensor_gains(T):
    """Gain of the best curve of each sensor in nats per reading, with all other sensors at their final curves."""
    s = T.best
    e = np.zeros(T.d)
    for j in np.where(T.can)[0]:
        _, v, v0 = T._tune_one(s["LP"][j], j)
        e[j] = (v - v0) / len(T.R)
    return e


def bench_task(name, seed):
    from sklearn.metrics import roc_auc_score

    a, ya, b, yb, cols = tables.split(name, seed)
    s = B.Site(a, ya, "reg", seed)
    t = time.time()
    T = orc.Orchestra(seed=seed).fit(a)
    fit_s = time.time() - t
    red = redundancy(T, seed)
    acc, sens, who = [], [], []
    for cond, (pop, share) in CONDS.items():
        C = bench.case(a, ya, b, yb, seed, pop, share)
        R, X, y, drifted = C["raw"], C["clean"], C["y"], C["drifted"]
        key = dict(data=name, seed=seed, cond=cond)
        t = time.time()
        Z = T.tune(R.copy())
        sec = time.time() - t
        acc.append(
            dict(
                **key,
                method="Orchestra",
                score=quality("reg", y, s.frozen(Z)),
                sec=sec,
                fit_sec=fit_s,
                start=T.start,
                retuned=int(T.retuned.sum()),
                n_drifted=int(drifted.sum()),
            )
        )
        acc.append(dict(**key, method="Without drift", score=quality("reg", y, s.frozen(X)), sec=0.0))
        for m, f in B.METHODS.items():
            t = time.time()
            p = f(s, R.copy())
            acc.append(dict(**key, method=m, score=quality("reg", y, np.nan_to_num(p)), sec=time.time() - t))
        F, k = finders(s, T, R)
        Q = np.stack([B.quantile_map(R[:, j], a[:, j]) if s.sensor[j] else R[:, j] for j in range(T.d)], 1)
        G = R * 1.0
        for j in k:
            G[:, j] = (R[:, j] - R[:, j].mean()) / (R[:, j].std() + 1e-12) * a[:, j].std() + a[:, j].mean()
        e_raw, e_our, e_q, e_z = (rmse(T, v, X) for v in (R, Z, Q, G))
        sh = np.array([T.score(X[:, j], j).mean() for j in range(T.d)])
        for i, j in enumerate(k):
            sens.append(
                dict(
                    **key,
                    sensor=cols[j],
                    redundancy=red[j],
                    drifted=int(drifted[j]),
                    selected=int(T.retuned[j]),
                    gain=F["Orchestra"][0][i],
                    err_raw=e_raw[j],
                    err_orchestra=e_our[j],
                    err_quantile=e_q[j],
                    err_combat=e_z[j],
                    population_shift=sh[j],
                )
            )
        for m, (v, flag) in F.items():
            h = drifted[k].astype(bool)
            tp = (flag & h).sum()
            who.append(
                dict(
                    **key,
                    method=m,
                    auc=roc_auc_score(h, v) if h.any() and not h.all() else np.nan,
                    tp=int(tp),
                    fp=int((flag & ~h).sum()),
                    fn=int((~flag & h).sum()),
                    tn=int((~flag & ~h).sum()),
                )
            )
    return {"": acc, "sensors": sens, "finders": who}


# ---- variants of the method
VARIANTS = {
    "Orchestra": {},
    "Quantile matching": dict(curve="distribution"),
    "No listening": dict(listen=False),
    "No penalty": dict(penalty=0.0),
    "Raw start only": dict(starts=("raw",)),
    "Quantile start only": dict(starts=("quantile",)),
    "No sequential step": dict(sequential=False),
    "No reweighting": dict(reweight=False),
    "No final fit": dict(final_samples=0),
}


def variants_task(name, seed):
    a, ya, b, yb, _ = tables.split(name, seed)
    s = B.Site(a, ya, "reg", seed)
    rows = []
    U = orc.Orchestra(seed=seed).fit(a)
    M = {k: (U if k == "Orchestra" else orc.Orchestra(seed=seed, **kw).fit(a)) for k, kw in VARIANTS.items()}
    for cond in ("mix", "drift", "both"):
        C = bench.case(a, ya, b, yb, seed, *CONDS[cond])
        h = C["drifted"]
        for k, T in M.items():
            t = time.time()
            Z = T.tune(C["raw"].copy())
            t = time.time() - t
            m = np.asarray(T.retuned)
            rows.append(
                dict(
                    data=name,
                    seed=seed,
                    cond=cond,
                    method=k,
                    score=quality("reg", C["y"], s.frozen(Z)),
                    jaccard=(m & h).sum() / (m | h).sum() if (m | h).any() else 1.0,
                    false_positives=int((m & ~h).sum()),
                    missed=int((~m & h).sum()),
                    error=rmse(U, Z, C["clean"])[U.sensor].mean(),
                    sec=t,
                )
            )
        rows.append(
            dict(
                data=name,
                seed=seed,
                cond=cond,
                method="Without drift",
                score=quality("reg", C["y"], s.frozen(C["clean"])),
            )
        )
    return {"": rows}


# ---- amount of drift, selection of cases, number of samples
FAST = [
    "No adaptation",
    "ComBat",
    "Quantile normalization",
    "Unbalanced transport",
    "Mutual nearest neighbors",
    "DANN",
    "Drift randomization",
]


def compare(s, T, C, key, methods=FAST):
    R, h, m0 = C["raw"], C["drifted"], None
    Z = T.tune(R.copy())
    m = T.retuned
    rows = [
        dict(
            **key,
            method="Orchestra",
            score=quality("reg", C["y"], s.frozen(Z)),
            jaccard=(m & h).sum() / (m | h).sum() if (m | h).any() else 1.0,
            error=rmse(T, Z, C["clean"])[T.sensor].mean(),
        )
    ]
    rows.append(dict(**key, method="Without drift", score=quality("reg", C["y"], s.frozen(C["clean"]))))
    return rows + [
        dict(**key, method=k, score=quality("reg", C["y"], np.nan_to_num(B.METHODS[k](s, R.copy()))))
        for k in methods
    ]


def few(seed):
    # methods for the conditions with different drift and sample numbers
    few_ = ["No adaptation", "Quantile normalization", "ComBat", "Mutual nearest neighbors"]
    return FAST if seed == SEEDS[0] else few_


def amount_task(name, seed):
    a, ya, b, yb, _ = tables.split(name, seed)
    s = B.Site(a, ya, "reg", seed)
    T = orc.Orchestra(seed=seed).fit(a)
    rows = []
    k = np.where(bench.is_sensor(a))[0]
    order = np.random.RandomState(seed).permutation(k)
    for pop in ("same", "mix"):
        for share in (0.2, 0.4, 0.6, 0.8, 1.0):
            drifted = np.zeros(a.shape[1], bool)
            drifted[order[: max(1, int(round(share * len(k))))]] = True
            rows += compare(
                s,
                T,
                bench.case(a, ya, b, yb, seed, pop, drifted=drifted),
                dict(data=name, seed=seed, sweep="share", x=share, mix=pop),
                few(seed),
            )
        for strength in (0.25, 0.5, 1.5, 2.0):
            rows += compare(
                s,
                T,
                bench.case(a, ya, b, yb, seed, pop, 0.6, strength),
                dict(data=name, seed=seed, sweep="strength", x=strength, mix=pop),
                few(seed),
            )
        rows += compare(
            s,
            T,
            bench.case(a, ya, b, yb, seed, pop, 0.6, 1.0),
            dict(data=name, seed=seed, sweep="strength", x=1.0, mix=pop),
            few(seed),
        )
    return {"": rows}


def selection_task(name, seed):
    a, ya, b, yb, _ = tables.split(name, seed)
    s = B.Site(a, ya, "reg", seed)
    T = orc.Orchestra(seed=seed).fit(a)
    rows = []
    for pop in ("mix", "outcome", "direction"):
        for share in (0.0, 0.6):
            rows += compare(
                s,
                T,
                bench.case(a, ya, b, yb, seed, pop, share),
                dict(data=name, seed=seed, mix=pop, share=share),
                few(seed),
            )
    return {"": rows}


def samples_task(name, seed):
    a, ya, b, yb, _ = tables.split(name, seed)
    s = B.Site(a, ya, "reg", seed)
    T = orc.Orchestra(seed=seed).fit(a)
    rows = []
    m = ["No adaptation", "ComBat", "Quantile normalization"]
    for n in (50, 100, 200, 400, 800):
        C = bench.case(a, ya, b, yb, seed, "mix", 0.6, n=1200)
        keep = np.random.RandomState(seed).permutation(len(C["y"]))
        i = keep[:n]
        if len(i) < n:
            continue
        full = dict(C)
        K = {k: (v[i] if k in ("clean", "raw", "y") else v) for k, v in C.items()}
        Z = T.tune(K["raw"].copy())
        g = {j: T.curve_of(j) for j in np.where(T.retuned)[0]}
        W = full["raw"].copy()
        for j in g:
            W[:, j] = g[j](W[:, j])
        q = lambda f: quality("reg", full["y"], f)
        rows.append(dict(data=name, seed=seed, side="new", n=n, method="Orchestra", score=q(s.frozen(W))))
        rows.append(
            dict(
                data=name, seed=seed, side="new", n=n, method="No adaptation", score=q(s.frozen(full["raw"]))
            )
        )
        rows.append(
            dict(
                data=name,
                seed=seed,
                side="new",
                n=n,
                method="Without drift",
                score=q(s.frozen(full["clean"])),
            )
        )
        Q = full["raw"].copy()
        for j in np.where(s.sensor)[0]:
            u, ix = np.unique(K["raw"][:, j], return_index=True)
            v = B.quantile_map(K["raw"][:, j], a[:, j])[ix]
            Q[:, j] = np.interp(full["raw"][:, j], u, v)
        rows.append(
            dict(data=name, seed=seed, side="new", n=n, method="Quantile normalization", score=q(s.frozen(Q)))
        )
    for n in (200, 400, 800):
        if n > len(a):
            continue
        T2 = orc.Orchestra(seed=seed).fit(a[:n])
        C = bench.case(a, ya, b, yb, seed, "mix", 0.6)
        Z = T2.tune(C["raw"].copy())
        rows.append(
            dict(
                data=name,
                seed=seed,
                side="home",
                n=n,
                method="Orchestra",
                score=quality("reg", C["y"], s.frozen(Z)),
            )
        )
        for k, V in (("No adaptation", C["raw"]), ("Without drift", C["clean"])):
            rows.append(
                dict(
                    data=name,
                    seed=seed,
                    side="home",
                    n=n,
                    method=k,
                    score=quality("reg", C["y"], s.frozen(V)),
                )
            )
        Q = np.stack(
            [
                B.quantile_map(C["raw"][:, j], a[:n, j]) if s.sensor[j] else C["raw"][:, j]
                for j in range(a.shape[1])
            ],
            1,
        )
        rows.append(
            dict(
                data=name,
                seed=seed,
                side="home",
                n=n,
                method="Quantile normalization",
                score=quality("reg", C["y"], s.frozen(Q)),
            )
        )
    return {"": rows}


FORMS = (
    "increasing",
    "noise 0.25",
    "noise 0.5",
    "not monotonic",
    "late onset",
    "nearly constant",
    "joint shift",
)


def other_drift_task(name, seed):
    """Other forms of drift under a new mix of cases."""
    a, ya, b, yb, _ = tables.split(name, seed)
    s = B.Site(a, ya, "reg", seed)
    T = orc.Orchestra(seed=seed).fit(a)
    rows = []
    base = bench.case(a, ya, b, yb, seed, "mix", 0.6)
    drifted = base["drifted"]
    sd = a.std(0) + 1e-12
    for how in FORMS:
        r = np.random.RandomState(3000 + seed)
        C = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in base.items()}
        R, X = C["raw"], C["clean"]
        for j in np.where(drifted)[0]:
            if how.startswith("noise"):
                R[:, j] += float(how.split()[1]) * R[:, j].std() * r.randn(len(R))  # drift and noise
            if how == "not monotonic":
                u = (X[:, j] - np.median(a[:, j])) / sd[j]
                # response that is not monotonic
                R[:, j] = np.median(a[:, j]) + sd[j] * np.where(u > 0.8, 1.6 - u, u)
            if how == "late onset":
                h = len(R) // 2
                R[:h, j] = X[:h, j]  # drift begins after half of the samples
            if how == "nearly constant":
                R[:, j] = np.median(a[:, j]) + 1e-3 * sd[j] * r.randn(len(R))  # nearly constant output
        # shift of all sensors along the first principal direction
        if how == "joint shift":
            _, _, V = np.linalg.svd((T.G - T.G.mean(0))[:, T.sensor], full_matrices=False)
            v = V[0] / np.abs(V[0]).max()
            R[:] = X
            for q, j in enumerate(np.where(T.sensor)[0]):
                R[:, j] = X[:, j] + 1.0 * v[q] * sd[j]
            C["drifted"] = T.sensor.copy()
        rows += compare(
            s,
            T,
            C,
            dict(data=name, seed=seed, form=how),
            ["No adaptation", "Quantile normalization", "DataFix-type repair", "Drift randomization"],
        )
    return {"": rows}


def models_task(name, seed):
    """Corrected readings as input of other models that were trained at home."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    a, ya, b, yb, _ = tables.split(name, seed)
    s = B.Site(a, ya, "reg", seed)
    T = orc.Orchestra(seed=seed).fit(a)
    C = bench.case(a, ya, b, yb, seed, "mix", 0.6)
    R = C["raw"]
    m, sd = ya.mean(), ya.std()
    lo, hi = ya.min() - sd, ya.max() + sd
    V = {
        "Orchestra": T.tune(R.copy()),
        "No adaptation": R,
        "Quantile normalization": np.stack(
            [B.quantile_map(R[:, j], a[:, j]) if s.sensor[j] else R[:, j] for j in range(a.shape[1])], 1
        ),
        "Without drift": C["clean"],
    }
    M = {
        "Boosted trees": bench.predictor(seed),
        "Random forest": RandomForestRegressor(200, min_samples_leaf=3, random_state=seed, n_jobs=1),
        "Nearest neighbors": make_pipeline(StandardScaler(), KNeighborsRegressor(10)),
        "Support vector machine": make_pipeline(StandardScaler(), SVR(C=3.0)),
        "Neural network": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=400, random_state=seed),
        ),
        "Linear": make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 12))),
    }
    return {
        "": [
            dict(
                data=name,
                seed=seed,
                model=k,
                method=v,
                score=quality("reg", C["y"], np.clip(f.predict(Z) * sd + m, lo, hi)),
            )
            for k, f in ((k, f.fit(a, (ya - m) / sd)) for k, f in M.items())
            for v, Z in V.items()
        ]
    }


def home_simulation_task(name, seed):
    """Loss in a simulation at home: a part of the home samples acts as a new site with simulated changes."""
    a, ya, _, _, _ = tables.split(name, seed)
    rows = []
    for rep in range(3):
        i = np.random.RandomState(4000 + 10 * seed + rep).permutation(len(a))
        c = int(0.6 * len(a))
        u, v = i[:c], i[c:]
        s = B.Site(a[u], ya[u], "reg", seed)
        T = orc.Orchestra(seed=seed).fit(a[u])
        for cond in ("mix", "both"):
            pop, share = CONDS[cond]
            C = bench.case(a[u], ya[u], a[v], ya[v], 100 * seed + rep, pop, share)
            Z = T.tune(C["raw"].copy())
            m, h = T.retuned, C["drifted"]
            rows.append(
                dict(
                    data=name,
                    seed=seed,
                    rep=rep,
                    cond=cond,
                    orchestra=quality("reg", C["y"], s.frozen(Z)),
                    raw=quality("reg", C["y"], s.frozen(C["raw"])),
                    without_drift=quality("reg", C["y"], s.frozen(C["clean"])),
                    false_positives=int((m & ~h).sum()),
                    missed=int((~m & h).sum()),
                    sensors=int(T.can.sum()),
                )
            )
    return {"": rows}


# ---- simulations with known distributions
class World:
    """Case types with known shares and independent Gaussian sensors with standard deviation sigma given the type."""

    def __init__(w, sigma, d=10, K=8, seed=0):
        r = np.random.RandomState(seed)
        w.d, w.K, w.s = d, K, sigma
        m = r.randn(K, d)
        w.M = (m - m.mean(0)) / m.std(0) * np.sqrt(1 - sigma**2)
        w.p = np.full(K, 1 / K)

    def draw(w, n, p, r):
        t = r.choice(w.K, n, p=p)
        return w.M[t] + w.s * r.randn(n, w.d), t

    def logtype(w, X, p, j):  # log P(T | all sensors but j)
        l = np.log(p) - 0.5 * (((X[:, None] - w.M[None]) / w.s) ** 2 * (np.arange(w.d) != j)).sum(2)
        from scipy.special import logsumexp

        return l - logsumexp(l, 1, keepdims=True)

    def logcond(w, x, X, p, j):
        from scipy.special import logsumexp

        return logsumexp(w.logtype(X, p, j) - 0.5 * ((x[:, None] - w.M[None, :, j]) / w.s) ** 2, 1) - np.log(
            w.s * np.sqrt(2 * np.pi)
        )


def theory_task(kind, sigma, share, seed):
    r = np.random.RandomState(7000 + seed)
    w = World(sigma, seed=seed)
    A, _ = w.draw(1500, w.p, r)
    q = r.dirichlet(np.full(w.K, 0.5)) + 0.01
    q /= q.sum()
    X, _ = w.draw(20000 if kind == "information" else 600, q, r)
    red = 0.0
    # information in nats per reading: a new mix, its bound, and drifts of three sizes
    if kind == "information":
        pop, bound, dr = [], [], {0.25: [], 0.5: [], 1.0: []}
        for j in range(w.d):
            lq, lp = w.logcond(X[:, j], X, q, j), w.logcond(X[:, j], X, w.p, j)
            pop.append((lq - lp).mean())
            a, b = w.logtype(X, q, j), w.logtype(X, w.p, j)
            bound.append((np.exp(a) * (a - b)).sum(1).mean())
            for k in dr:
                dr[k].append((lp - w.logcond(X[:, j] + k, X, w.p, j)).mean())
        from sklearn.ensemble import ExtraTreesRegressor

        red = np.mean(
            [
                ExtraTreesRegressor(
                    60, min_samples_leaf=5, bootstrap=True, oob_score=True, random_state=0, n_jobs=1
                )
                .fit(np.delete(A, j, 1), A[:, j])
                .oob_score_
                for j in range(w.d)
            ]
        )
        return {
            "information": [
                dict(
                    sigma=sigma,
                    seed=seed,
                    redundancy=max(red, 0),
                    mix=np.mean(pop),
                    bound=np.mean(bound),
                    **{f"drift_{k}": np.mean(v) for k, v in dr.items()},
                )
            ]
        }
    T = orc.Orchestra(seed=seed).fit(A)
    k = int(round(share * w.d))
    drifted = np.zeros(w.d, bool)
    drifted[r.permutation(w.d)[:k]] = True
    R, drifted, _ = bench.drift(X, A, r, drifted=drifted)
    Z = T.tune(R.copy())
    m = T.retuned
    red = redundancy(T).mean()
    Q = np.stack([B.quantile_map(R[:, j], A[:, j]) for j in range(w.d)], 1)
    return {
        "error": [
            dict(
                sigma=sigma,
                share=share,
                seed=seed,
                redundancy=red,
                jaccard=(m & drifted).sum() / (m | drifted).sum() if (m | drifted).any() else 1.0,
                err_raw=rmse(T, R, X).mean(),
                err_orchestra=rmse(T, Z, X).mean(),
                err_quantile=rmse(T, Q, X).mean(),
            )
        ]
    }


def identity_task(seed):
    """Loss of score of incorrect curves and total information over all sensors."""
    r = np.random.RandomState(9000 + seed)
    w = World(r.uniform(0.35, 0.8), d=8, seed=seed)
    A, _ = w.draw(1500, w.p, r)
    X, _ = w.draw(3000, w.p, r)
    V, _ = w.draw(20000, w.p, r)
    T = orc.Orchestra(seed=seed, final_samples=0).fit(A)
    out = []
    for rep in range(6):
        k = r.randint(1, 6)
        drifted = np.zeros(w.d, bool)
        drifted[r.permutation(w.d)[:k]] = True
        g = {
            j: (np.exp(r.uniform(-0.5, 0.5)), r.uniform(-1, 1) * r.choice([0.3, 1.0]))
            for j in np.where(drifted)[0]
        }
        put = lambda U: np.stack([U[:, j] * g[j][0] + g[j][1] if j in g else U[:, j] for j in range(w.d)], 1)
        HV, HX = put(V), put(X)
        info = 0.0
        for j in range(w.d):
            info += (w.logcond(V[:, j], V, w.p, j) - w.logcond(HV[:, j], HV, w.p, j)).mean() - (
                np.log(g[j][0]) if j in g else 0.0
            )
        val = {}
        for lab, U in (("true", X), ("wrong", HX)):
            LPs = [
                T.density(np.stack([T.score(U[:, q], q) for q in range(w.d)], 1), j, np.full(T.n, 1 / T.n))[0]
                for j in range(w.d)
            ]
            S = np.stack([T.score(U[:, q], q) for q in range(w.d)], 1)
            val[lab] = sum(
                orc._along(LPs[j], S[:, j], orc.LO, T.dx) / len(U) + np.mean(_logslope(T, U[:, j], j))
                for j in range(w.d)
            )
        out.append(
            dict(
                seed=seed,
                rep=rep,
                changed=k,
                information=info,
                lost=val["true"] - val["wrong"] - sum(np.log(g[j][0]) for j in g),
            )
        )
    return {"": out}


def _logslope(T, x, j):
    """Logarithm of the slope of the home scale at x, with a kernel estimate of the home density."""
    v = T.S[j]
    h = 1.06 * v.std() * len(v) ** -0.2
    f = np.exp(-0.5 * ((x[:, None] - v[None]) / h) ** 2).mean(1) / h / np.sqrt(2 * np.pi)
    z = T.score(x, j)
    return np.log(np.maximum(f, 1e-4)) + 0.5 * z**2 + 0.5 * np.log(2 * np.pi)


# ---- real recordings
REAL = [
    "No adaptation",
    "ComBat",
    "Quantile normalization",
    "Rank features",
    "CORAL",
    "Linear Monge map",
    "Sinkhorn transport",
    "Unbalanced transport",
    "Subspace alignment",
    "TCA",
    "Mutual nearest neighbors",
    "Kernel mean matching",
    "Density-ratio weights",
    "DANN",
    "Drift randomization",
    "Kernel reconstruction",
    "Blind calibration",
    "DataFix-type repair",
]


def real_case(A, y, R, yr, task, seed, key, extra=None):
    s = B.Site(A, y, task, seed)
    T = orc.Orchestra(seed=seed).fit(A)
    Z = T.tune(R.copy())
    rows = [
        dict(
            **key,
            method="Orchestra",
            score=quality(task, yr, s.frozen(Z)),
            retuned=int(T.retuned.sum()),
            start=T.start,
        )
    ]
    if extra is not None:
        rows.append(dict(**key, method="Without drift", score=quality(task, yr, s.frozen(extra))))
    for m in REAL:
        try:
            p = np.nan_to_num(B.METHODS[m](s, R.copy()))
            rows.append(dict(**key, method=m, score=quality(task, yr, p)))
        except Exception as e:
            rows.append(dict(**key, method=m, score=np.nan, error=type(e).__name__))
    return rows, s, T, Z


def twin_task(home, new, mix, seed):
    d = rd.twin_table()
    S = [f"s{i}" for i in range(1, 9)]
    r = np.random.RandomState(seed)
    a, b = d[d.unit == home], d[d.unit == new]
    a = a.iloc[r.permutation(len(a))[:1500]]
    lev = b.gas.astype(int) * 3 + (b.conc > 30).astype(int) + (b.conc > 60).astype(int)
    if mix:
        w = np.random.RandomState(100 + seed).dirichlet(np.full(12, 0.5)) + 0.01
        p = (w / np.bincount(lev, minlength=12))[lev]
        b = b.iloc[r.choice(len(b), 600, replace=False, p=p / p.sum())]
    else:
        b = b.iloc[r.permutation(len(b))[:600]]
    A, R = np.log(a[S].values), np.log(b[S].values)
    key = dict(home=home, new=new, mix=int(mix), seed=seed)
    rows, s, T, Z = real_case(A, a.gas.values.astype(int), R, b.gas.values.astype(int), "clf", seed, key)
    h = d[d.unit == home].groupby(["gas", "conc", "t"])[S].mean()
    n = d[d.unit == new].groupby(["gas", "conc", "t"])[S].mean()
    i = h.index.intersection(n.index)
    P, Q = np.log(h.loc[i].values), np.log(n.loc[i].values)
    cur = []
    # paired readings: same gas, concentration and time in both arrays
    for j in range(8):
        tuned = T.curve_of(j)(Q[:, j]) if T.retuned[j] else Q[:, j]
        e = lambda v: float(np.sqrt(np.mean((v - P[:, j]) ** 2)) / P[:, j].std())
        q = np.interp(Q[:, j], *_curve(R[:, j], B.quantile_map(R[:, j], A[:, j])))
        cur.append(
            dict(
                **key,
                sensor=j + 1,
                selected=int(T.retuned[j]),
                gain=sensor_gains(T)[j],
                err_raw=e(Q[:, j]),
                err_orchestra=e(tuned),
                err_quantile=e(q),
            )
        )
    return {"": rows, "sensors": cur}


def _curve(x, y):
    u, i = np.unique(x, return_index=True)
    return u, y[i]


def twin_example_task(home, new, seed):
    """Curves and paired readings of one pair of arrays with a new mix of gases."""
    d = rd.twin_table()
    S = [f"s{i}" for i in range(1, 9)]
    r = np.random.RandomState(seed)
    a, b = d[d.unit == home], d[d.unit == new]
    a = a.iloc[r.permutation(len(a))[:1500]]
    lev = b.gas.astype(int) * 3 + (b.conc > 30).astype(int) + (b.conc > 60).astype(int)
    w = np.random.RandomState(100 + seed).dirichlet(np.full(12, 0.5)) + 0.01
    p = (w / np.bincount(lev, minlength=12))[lev]
    b = b.iloc[r.choice(len(b), 600, replace=False, p=p / p.sum())]
    A, R = np.log(a[S].values), np.log(b[S].values)
    T = orc.Orchestra(seed=seed).fit(A)
    Z = T.tune(R.copy())
    h, n = [d[d.unit == u].groupby(["gas", "conc", "t"])[S].mean() for u in (home, new)]
    i = h.index.intersection(n.index)
    P, Q = np.log(h.loc[i].values), np.log(n.loc[i].values)
    g = np.stack(
        [np.linspace(np.quantile(R[:, j], 0.002), np.quantile(R[:, j], 0.998), 200) for j in range(8)], 1
    )
    np.savez_compressed(
        os.path.join(OUT, f"twin_example_{home}_{new}.npz"),
        paired_home=P,
        paired_new=Q,
        gas=np.array([k[0] for k in i]),
        conc=np.array([k[1] for k in i]),
        grid=g,
        curve=np.stack([T.curve_of(j)(g[:, j]) if T.retuned[j] else g[:, j] for j in range(8)], 1),
        quantile=np.stack(
            [np.interp(g[:, j], *_curve(R[:, j], B.quantile_map(R[:, j], A[:, j]))) for j in range(8)], 1
        ),
        selected=T.retuned,
        gain=sensor_gains(T),
        raw=R,
        home=A,
        mix=np.bincount(b.gas.astype(int), minlength=4) / 600,
    )
    return {"": [dict(home=home, new=new, seed=seed, retuned=int(T.retuned.sum()))]}


def months_task(setting, k, seed):
    m, X, _ = rd.drift_batches()
    b = m.batch.values.astype(int)
    g = m.gas.values.astype(int)
    src = [1] if setting == "first" else [k - 1]
    r = np.random.RandomState(seed)
    i, o = np.where(np.isin(b, src))[0], np.where(b == k)[0]
    i, o = r.permutation(i)[:1500], r.permutation(o)[:1000]
    sg = lambda v: np.sign(v) * np.log1p(np.abs(v))
    return {
        "": real_case(sg(X[i]), g[i], sg(X[o]), g[o], "clf", seed, dict(setting=setting, batch=k, seed=seed))[
            0
        ]
    }


def air_task(target, first, seed):
    d, s = rd.air_quality()
    q = d.dropna(subset=s + [target]).reset_index(drop=True)
    mo = (q.time.dt.year - 2004) * 12 + q.time.dt.month - 3
    r = np.random.RandomState(seed)
    i = np.where((mo >= first) & (mo < first + 4))[0]
    i = r.permutation(i)[:1500]
    y = np.log1p(q[target].values.astype(float))
    m, sd = y[i].mean(), y[i].std()
    y = (y - m) / sd
    rows = []
    for k in range(first + 4, 13):
        o = np.where(mo == k)[0]
        if len(o) >= 150:
            rows += real_case(
                q[s].values[i],
                y[i],
                q[s].values[o],
                y[o],
                "reg",
                seed,
                dict(target=target, first=first, month=int(k), ahead=int(k - first - 3), seed=seed),
            )[0]
    return {"": rows}


def sites_task(source, home, new, seed):
    """Transfer between stations, years and patient groups, with original readings and with simulated drift."""
    if source == "Beijing stations":
        d, f = rd.beijing()
        st = sorted(d.station.unique())
        a, b, y = d[d.station == st[home]], d[d.station == st[new]], "PM2.5"
    elif source == "Turbine years":
        d, f = rd.turbine()
        a, b, y = d[d.year == home], d[d.year == new], "NOX"
    elif source == "Forecast years":
        d, f = rd.temperature()
        a, b, y = d[d.year == home], d[d.year == new], "Next_Tmax"
    else:
        d, f = rd.parkinsons()
        u = np.random.RandomState(home).permutation(d["subject#"].unique())
        g = np.array_split(u, 2)
        a, b, y = d[d["subject#"].isin(g[0])], d[d["subject#"].isin(g[1])], "total_UPDRS"
    r = np.random.RandomState(seed)
    a, b = a.iloc[r.permutation(len(a))[:1500]], b.iloc[r.permutation(len(b))[:600]]
    t = np.log1p if source == "Beijing stations" else (lambda v: v)
    ya, yb = t(a[y].values.astype(float)), t(b[y].values.astype(float))
    m, sd = ya.mean(), ya.std()
    A, C = a[f].values.astype(float), b[f].values.astype(float)
    rows = []
    for share in (0.0, 0.6):
        R, drifted = (
            (C, None) if share == 0 else bench.drift(C, A, np.random.RandomState(2000 + seed), share)[:2]
        )
        rows += real_case(
            A,
            (ya - m) / sd,
            R,
            (yb - m) / sd,
            "reg",
            seed,
            dict(source=source, home=home, new=new, share=share, seed=seed),
            extra=C,
        )[0]
    return {"": rows}


def blocks(t, k=5):
    return np.minimum(np.argsort(np.argsort(t, kind="stable"), kind="stable") * k // len(t), k - 1)


def penalty_task(source, *arg):
    """Standard and learned penalty for the arrays, the street monitor and the natural shifts."""
    if source == "twin":
        home, new, mix, seed = arg
        d = rd.twin_table()
        S = [f"s{i}" for i in range(1, 9)]
        r = np.random.RandomState(seed)
        a, b = d[d.unit == home], d[d.unit == new]
        a = a.iloc[r.permutation(len(a))[:1500]]
        lev = b.gas.astype(int) * 3 + (b.conc > 30).astype(int) + (b.conc > 60).astype(int)
        if mix:
            w = np.random.RandomState(100 + seed).dirichlet(np.full(12, 0.5)) + 0.01
            p = (w / np.bincount(lev, minlength=12))[lev]
            b = b.iloc[r.choice(len(b), 600, replace=False, p=p / p.sum())]
        else:
            b = b.iloc[r.permutation(len(b))[:600]]
        A, ya, g, task = np.log(a[S].values), a.gas.values.astype(int), a.rep.values, "clf"
        cases = [(dict(home=home, new=new, mix=int(mix)), np.log(b[S].values), b.gas.values.astype(int))]
    elif source == "air":
        target, first, seed = arg
        d, f = rd.air_quality()
        q = d.dropna(subset=f + [target]).reset_index(drop=True)
        mo = (q.time.dt.year - 2004) * 12 + q.time.dt.month - 3
        r = np.random.RandomState(seed)
        i = np.where((mo >= first) & (mo < first + 4))[0]
        i = r.permutation(i)[:1500]
        y = np.log1p(q[target].values.astype(float))
        y = (y - y[i].mean()) / y[i].std()
        X = q[f].values
        A, ya, g, task = X[i], y[i], blocks(i), "reg"
        cases = [
            (dict(target=target, first=first, month=int(k), ahead=int(k - first - 3)), X[mo == k], y[mo == k])
            for k in range(first + 4, 13)
            if (mo == k).sum() >= 150
        ]
    else:
        home, new, seed = arg
        if source == "Beijing stations":
            d, f = rd.beijing()
            st = sorted(d.station.unique())
            a, b, y = d[d.station == st[home]], d[d.station == st[new]], "PM2.5"
        elif source == "Turbine years":
            d, f = rd.turbine()
            a, b, y = d[d.year == home], d[d.year == new], "NOX"
        elif source == "Forecast years":
            d, f = rd.temperature()
            a, b, y = d[d.year == home], d[d.year == new], "Next_Tmax"
        else:
            d, f = rd.parkinsons()
            u = np.random.RandomState(home).permutation(d["subject#"].unique())
            g2 = np.array_split(u, 2)
            a, b, y = d[d["subject#"].isin(g2[0])], d[d["subject#"].isin(g2[1])], "total_UPDRS"
        r = np.random.RandomState(seed)
        i, o = r.permutation(len(a))[:1500], r.permutation(len(b))[:600]
        g = (
            blocks(i)
            if source != "Patient groups"
            else np.searchsorted(np.unique(a["subject#"]), a["subject#"].values[i]) % 5
        )
        a, b = a.iloc[i], b.iloc[o]
        t = np.log1p if source == "Beijing stations" else (lambda v: v)
        ya, yb = t(a[y].values.astype(float)), t(b[y].values.astype(float))
        m, sd = ya.mean(), ya.std()
        A, C, task = a[f].values.astype(float), b[f].values.astype(float), "reg"
        ya = (ya - m) / sd
        cases = [
            (
                dict(home=home, new=new, share=sh),
                C if sh == 0 else bench.drift(C, A, np.random.RandomState(2000 + seed), sh)[0],
                (yb - m) / sd,
            )
            for sh in (0.0, 0.6)
        ]
    c = orc.learn_penalty(A, g, seed)
    s = B.Site(A, ya, task, seed)
    M = {
        "Orchestra": orc.Orchestra(seed=seed).fit(A),
        "Orchestra, learned penalty": orc.Orchestra(seed=seed, penalty=c).fit(A),
    }
    rows = []
    for key, R, y in cases:
        for k, T in M.items():
            Z = T.tune(R.copy())
            rows.append(
                dict(
                    source=source,
                    seed=seed,
                    **key,
                    method=k,
                    penalty=c,
                    score=quality(task, y, s.frozen(Z)),
                    retuned=int(T.retuned.sum()),
                )
            )
    return {source.split()[0].lower(): rows}


STAGES = {
    "bench": (lambda: [(n, s) for s in SEEDS for n in tables.ALL], bench_task),
    "variants": (lambda: [(n, SEEDS[0]) for n in tables.ALL], variants_task),
    "amount": (lambda: [(n, s) for s in SEEDS for n in tables.ALL], amount_task),
    "selection": (lambda: [(n, s) for s in SEEDS for n in tables.ALL], selection_task),
    "samples": (lambda: [(n, s) for s in SEEDS for n in tables.ALL], samples_task),
    "other_drift": (lambda: [(n, SEEDS[0]) for n in tables.ALL], other_drift_task),
    "models": (lambda: [(n, SEEDS[0]) for n in tables.ALL], models_task),
    "home_simulation": (lambda: [(n, s) for s in SEEDS for n in tables.ALL], home_simulation_task),
    "theory": (
        lambda: [
            ("information", v, 0.0, s)
            for v in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
            for s in range(8)
        ]
        + [
            ("error", v, q, s)
            for v in (0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
            for q in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
            for s in range(6)
        ],
        theory_task,
    ),
    "identity": (lambda: [(s,) for s in range(30)], identity_task),
    "twin": (
        lambda: [
            (h, n, m, s)
            for s in SEEDS[:2]
            for m in (False, True)
            for h in range(1, 6)
            for n in range(1, 6)
            if h != n
        ],
        twin_task,
    ),
    "twin_example": (lambda: [(1, 3, SEEDS[0])], twin_example_task),
    "months": (
        lambda: [
            (q, k, s)
            for s in SEEDS[:2]
            for q in ("first", "previous")
            for k in range(2 if q == "first" else 3, 11)
        ],
        months_task,
    ),
    "air": (
        lambda: [(t, f, SEEDS[0]) for t in ("CO(GT)", "NOx(GT)", "C6H6(GT)") for f in (0, 3, 6)],
        air_task,
    ),
    "sites": (
        lambda: [("Beijing stations", h, (h + k) % 12, SEEDS[0]) for h in range(12) for k in (1, 5)]
        + [
            ("Turbine years", h, n, SEEDS[0])
            for h, n in ((2011, 2012), (2011, 2015), (2012, 2013), (2012, 2014), (2013, 2014), (2014, 2015))
        ]
        + [("Forecast years", h, h + 1, SEEDS[0]) for h in range(2013, 2017)]
        + [("Patient groups", h, 0, SEEDS[0]) for h in range(6)],
        sites_task,
    ),
    "penalty": (
        lambda: [("Patient groups", h, 0, SEEDS[0]) for h in range(6)]
        + [
            ("Turbine years", h, n, SEEDS[0])
            for h, n in ((2011, 2012), (2011, 2015), (2012, 2013), (2012, 2014), (2013, 2014), (2014, 2015))
        ]
        + [("Forecast years", h, h + 1, SEEDS[0]) for h in range(2013, 2017)]
        + [("air", t, f, SEEDS[0]) for t in ("CO(GT)", "NOx(GT)", "C6H6(GT)") for f in (0, 3, 6)]
        + [
            ("twin", h, n, m, SEEDS[0])
            for m in (True, False)
            for h in range(1, 6)
            for n in range(1, 6)
            if h != n
        ]
        + [("Beijing stations", h, (h + k) % 12, SEEDS[0]) for h in range(12) for k in (1, 5)],
        penalty_task,
    ),
}

if __name__ == "__main__":
    want = sys.argv[1:] or ["all"]
    want = list(STAGES) if want == ["all"] else want
    for st in want:
        tasks, fn = STAGES[st]
        run_stage(st, tasks(), fn)
