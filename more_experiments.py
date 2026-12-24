"""Further experiments.

usage: python more_experiments.py STAGE [STAGE ...] | all
stages: house constant_output exchange validation twin_repair exchange_repair combined mixstrength all_drifted random_groups
The stage validation reads the learned penalties from the stage penalty of run_all_orchestra_experiments.py."""

import sys
import copy
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all_orchestra_experiments import (
    np,
    pd,
    bench,
    tables,
    B,
    orc,
    rd,
    quality,
    rmse,
    sensor_gains,
    blocks,
    CONDS,
    SEEDS,
    OUT,
    run_stage,
    redundancy,
)

REFERENCE, S8 = "Without drift", [f"s{i}" for i in range(1, 9)]
YEARS = ((2011, 2012), (2011, 2015), (2012, 2013), (2012, 2014), (2013, 2014), (2014, 2015))


# ---- validation at the home site
def home_site(source, home, seed):
    """Home readings, outcome and natural groups of a home site."""
    r = np.random.RandomState(seed)
    if source == "twin":
        d = rd.twin_table()
        a = d[d.unit == home]
        a = a.iloc[r.permutation(len(a))[:1500]]
        return np.log(a[S8].values), a.gas.values.astype(int), a.rep.values, "clf"
    if source == "months":
        m, X, _ = rd.drift_batches()
        b = m.batch.values.astype(int)
        i = np.where(b == home)[0]
        i = r.permutation(i)[:1500]
        return np.sign(X[i]) * np.log1p(np.abs(X[i])), m.gas.values.astype(int)[i], blocks(i), "clf"
    if source == "air":
        t, first = home
        d, f = rd.air_quality()
        q = d.dropna(subset=f + [t]).reset_index(drop=True)
        mo = (q.time.dt.year - 2004) * 12 + q.time.dt.month - 3
        i = np.where((mo >= first) & (mo < first + 4))[0]
        i = r.permutation(i)[:1500]
        y = np.log1p(q[t].values.astype(float))
        return q[f].values[i], (y[i] - y[i].mean()) / y[i].std(), blocks(i), "reg"
    if source == "beijing":
        d, f = rd.beijing()
        st = sorted(d.station.unique())
        a, y = d[d.station == st[home]], "PM2.5"
    elif source == "turbine":
        d, f = rd.turbine()
        a, y = d[d.year == home], "NOX"
    elif source == "forecast":
        d, f = rd.temperature()
        a, y = d[d.year == home], "Next_Tmax"
    else:
        d, f = rd.parkinsons()
        u = np.random.RandomState(home).permutation(d["subject#"].unique())
        a, y = d[d["subject#"].isin(np.array_split(u, 2)[0])], "total_UPDRS"
    i = r.permutation(len(a))[:1500]
    g = (
        blocks(i)
        if source != "patient"
        else np.searchsorted(np.unique(a["subject#"]), a["subject#"].values[i]) % 5
    )
    a = a.iloc[i]
    v = a[y].values.astype(float)
    v = np.log1p(v) if source == "beijing" else v
    return a[f].values.astype(float), (v - v.mean()) / v.std(), g, "reg"


def validation_task(source, home, seed):
    """Each natural group acts as the new site with its original readings and with simulated drift, for three options."""
    home = tuple(home) if isinstance(home, list) else home
    A, y, g, task = home_site(source, home, seed)
    old = {
        "twin": lambda d: d.home == home,
        "beijing": lambda d: d.home == home,
        "turbine": lambda d: d.home == home,
        "forecast": lambda d: d.home == home,
        "patient": lambda d: d.home == home,
        "air": lambda d: (d.target == home[0]) & (d["first"] == home[1]),
    }
    if source == "months":
        c = orc.learn_penalty(A, g, seed)
    else:
        d = pd.read_csv(os.path.join(OUT, f"penalty_{source}.csv"))
        c = float(d[old[source](d)].penalty.iloc[0])
    rows = []
    for q in np.unique(g):
        u, v = g != q, g == q
        s = B.Site(A[u], y[u], task, seed)
        T = orc.Orchestra(seed=seed).fit(A[u])
        for share in (0.0, 0.6):
            R = (
                A[v]
                if share == 0
                else bench.drift(A[v], A[u], np.random.RandomState(5000 + int(q)), share)[0]
            )
            key = dict(source=source, home=str(home), seed=seed, penalty=c, group=int(q), share=share)
            rows.append(
                dict(**key, option="no correction", score=quality(task, y[v], s.frozen(R)), retuned=0)
            )
            for lab, p in (("standard penalty", 0.10), ("learned penalty", c)):
                T.penalty = p
                Z = T.tune(R.copy())
                rows.append(
                    dict(
                        **key,
                        option=lab,
                        score=quality(task, y[v], s.frozen(Z)),
                        retuned=int(T.retuned.sum()),
                    )
                )
    out = {"": rows}
    if source == "months":
        m, X, _ = rd.drift_batches()
        b = m.batch.values.astype(int)
        gas = m.gas.values.astype(int)
        s = B.Site(A, y, task, seed)
        T = orc.Orchestra(seed=seed).fit(A)
        new = []
        for k, setting in ([(k, "first") for k in range(2, 11)] if home == 1 else []) + (
            [(home + 1, "previous")] if 2 <= home <= 9 else []
        ):
            r = np.random.RandomState(seed)
            r.permutation(np.where(b == home)[0])
            o = r.permutation(np.where(b == k)[0])[:1000]
            R = np.sign(X[o]) * np.log1p(np.abs(X[o]))
            key = dict(source=source, seed=seed, setting=setting, batch=k, penalty=c)
            new.append(
                dict(**key, method="No adaptation", score=quality(task, gas[o], s.frozen(R)), retuned=0)
            )
            for lab, p in (("Orchestra", 0.10), ("Orchestra, learned penalty", c)):
                T.penalty = p
                Z = T.tune(R.copy())
                new.append(
                    dict(
                        **key,
                        method=lab,
                        score=quality(task, gas[o], s.frozen(Z)),
                        retuned=int(T.retuned.sum()),
                    )
                )
        out["months"] = new
    return out


# ---- exchange of channels between gas sensor arrays
EXCHANGE = [
    "No adaptation",
    "Quantile normalization",
    "ComBat",
    "CORAL",
    "Mutual nearest neighbors",
    "Kernel reconstruction",
    "DataFix-type repair",
    "DANN",
]


def exchanged(home, new, k, mix, seed):
    """Home samples and new samples of one array, with k channels of the new samples from another array."""
    d = rd.twin_table()
    d["sec"] = (d.t / 5).round().astype(int)
    r = np.random.RandomState(seed)
    a, b = d[d.unit == home], d[d.unit == new]
    i = r.permutation(len(a))
    H, P = a.iloc[i[:1500]], a.iloc[i[1500:]]
    P = P.merge(
        b.sample(frac=1, random_state=seed).drop_duplicates(["gas", "conc", "sec"])[
            ["gas", "conc", "sec"] + S8
        ],
        on=["gas", "conc", "sec"],
        suffixes=("", "_other"),
    )
    lev = P.gas.astype(int) * 3 + (P.conc > 30).astype(int) + (P.conc > 60).astype(int)
    n = min(600, len(P) * 3 // 4)
    if mix:
        w = np.random.RandomState(100 + seed).dirichlet(np.full(12, 0.5)) + 0.01
        p = (w / np.maximum(np.bincount(lev, minlength=12), 1))[lev]
        P = P.iloc[r.choice(len(P), n, replace=False, p=p / p.sum())]
    else:
        P = P.iloc[r.permutation(len(P))[:n]]
    drifted = np.zeros(8, bool)
    drifted[np.random.RandomState(6000 + 100 * home + 10 * new + seed).permutation(8)[:k]] = True
    A, C, O = np.log(H[S8].values), np.log(P[S8].values), np.log(P[[c + "_other" for c in S8]].values)
    R = np.where(drifted, O, C)
    return A, H.gas.values.astype(int), R, P.gas.values.astype(int), n, drifted, C


def exchange_task(home, new, k, mix, seed):
    A, y, R, yr, n, drifted, C = exchanged(home, new, k, mix, seed)
    s = B.Site(A, y, "clf", seed)
    T = orc.Orchestra(seed=seed).fit(A)
    Z = T.tune(R.copy())
    m = T.retuned
    key = dict(home=home, new=new, k=k, mix=int(mix), seed=seed, rows=n)
    e = lambda V: rmse(T, V, C)
    rows = [
        dict(
            **key,
            method="Orchestra",
            score=quality("clf", yr, s.frozen(Z)),
            detected=int((m & drifted).sum()),
            false_positives=int((m & ~drifted).sum()),
            err=e(Z)[drifted].mean(),
            raw=e(R)[drifted].mean(),
        ),
        dict(**key, method=REFERENCE, score=quality("clf", yr, s.frozen(C))),
    ]
    q = B.datafix_mask(s, R, most=1.0)
    from scipy.stats import ks_2samp

    ks = np.array([ks_2samp(R[:, j], A[:, j]).pvalue < 0.05 / 8 for j in range(8)])
    rows += [
        dict(**key, method=lab, detected=int((v & drifted).sum()), false_positives=int((v & ~drifted).sum()))
        for lab, v in (("Domain classifier", q), ("KS test", ks))
    ]
    return {
        "": rows
        + [
            dict(**key, method=l, score=quality("clf", yr, np.nan_to_num(B.METHODS[l](s, R.copy()))))
            for l in EXCHANGE
        ]
    }


def repaired(s, R, m):
    from sklearn.ensemble import ExtraTreesRegressor

    ok, Z = np.where(~m)[0], R.copy()
    for j in np.where(m)[0]:
        Z[:, j] = (
            ExtraTreesRegressor(60, min_samples_leaf=3, n_jobs=1, random_state=0)
            .fit(s.X[:, ok], s.X[:, j])
            .predict(R[:, ok])
        )
    return Z


def exchange_repair_task(home, new, k, mix, seed):
    """DataFix-type repair with the wider limit after an exchange of channels."""
    A, y, R, yr, n = exchanged(home, new, k, mix, seed)[:5]
    s = B.Site(A, y, "clf", seed)
    m = B.datafix_mask(s, R, most=1.0)
    return {
        "": [
            dict(
                home=home,
                new=new,
                k=k,
                mix=int(mix),
                seed=seed,
                rows=n,
                method="DataFix-type repair, wider limit",
                score=quality("clf", yr, np.nan_to_num(s.frozen(repaired(s, R, m)))),
                removed=int(m.sum()),
            )
        ]
    }


def twin_repair_task(home, new, mix, seed):
    """DataFix-type repair with both limits when all channels belong to another array."""
    d = rd.twin_table()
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
    A, y, R, yr = (
        np.log(a[S8].values),
        a.gas.values.astype(int),
        np.log(b[S8].values),
        b.gas.values.astype(int),
    )
    s = B.Site(A, y, "clf", seed)
    f = lambda V: quality("clf", yr, np.nan_to_num(s.frozen(V)))
    m = B.datafix_mask(s, R, most=1.0)
    h = B.datafix_mask(s, R)
    return {
        "": [
            dict(home=home, new=new, mix=int(mix), seed=seed, method="No adaptation", score=f(R), removed=0),
            dict(
                home=home,
                new=new,
                mix=int(mix),
                seed=seed,
                method="DataFix-type repair",
                score=f(repaired(s, R, h)),
                removed=int(h.sum()),
            ),
            dict(
                home=home,
                new=new,
                mix=int(mix),
                seed=seed,
                method="DataFix-type repair, wider limit",
                score=f(repaired(s, R, m)),
                removed=int(m.sum()),
            ),
        ]
    }


# ---- strength of the new mix
def mixstrength_task(name, seed):
    from sklearn.cluster import KMeans

    a, ya, b, yb, _ = tables.split(name, seed)
    s = B.Site(a, ya, "reg", seed)
    T = orc.Orchestra(seed=seed).fit(a)
    rows = []
    Q = (b - b.mean(0)) / (b.std(0) + 1e-12)
    g = KMeans(8, n_init=2, random_state=seed).fit_predict(Q)
    base = np.bincount(g, minlength=8) / len(g)
    u = np.argsort(np.argsort(yb)) / len(yb)
    n = min(600, len(b) // 2)
    for kind, xs in (("mix", (0.1, 0.35, 1.0, 5.0)), ("outcome", (1.0, 2.5, 5.0))):
        for x in xs:
            r = np.random.RandomState(1000 + seed)
            if kind == "mix":
                w = r.dirichlet(np.full(8, x))
                p = (w / np.maximum(np.bincount(g, minlength=8), 1))[g]
            else:
                p = np.exp(r.choice([-1, 1]) * x * u)
            i = r.choice(len(b), n, replace=True, p=p / p.sum())
            tv = 0.5 * np.abs(np.bincount(g[i], minlength=8) / n - base).sum()
            for share in (0.0, 0.6):
                C = b[i]
                R = (
                    C.copy()
                    if share == 0
                    else bench.drift(C, a, np.random.RandomState(2000 + seed), share)[0]
                )
                key = dict(data=name, seed=seed, kind=kind, x=x, share=share, distance=tv)
                f = lambda p: quality("reg", yb[i], np.nan_to_num(p))
                Z = T.tune(R.copy())
                rows += [
                    dict(**key, method="Orchestra", score=f(s.frozen(Z)), retuned=int(T.retuned.sum())),
                    dict(**key, method=REFERENCE, score=f(s.frozen(C))),
                ]
                rows += [
                    dict(**key, method=l, score=f(B.METHODS[l](s, R.copy())))
                    for l in (
                        "No adaptation",
                        "Quantile normalization",
                        "Mutual nearest neighbors",
                        "DataFix-type repair",
                    )
                ]
    return {"": rows}


# ---- combinations of comparison methods
def weighted_map(x, target, w, knots=65):
    p = np.r_[0.002, 0.005, np.linspace(0.01, 0.99, knots), 0.995, 0.998]
    o = np.argsort(target)
    c = np.cumsum(w[o])
    c = (c - 0.5 * w[o]) / c[-1]
    a, b = np.quantile(x, p), np.interp(p, c, target[o])
    u = np.unique(a)
    if len(u) < 3:
        return x - x.mean() + np.average(target, weights=w)
    v = np.array([b[a == t].mean() for t in u])
    s0, s1 = (v[1] - v[0]) / (u[1] - u[0]), (v[-1] - v[-2]) / (u[-1] - u[-2])
    return np.where(
        x < u[0], v[0] + s0 * (x - u[0]), np.where(x > u[-1], v[-1] + s1 * (x - u[-1]), np.interp(x, u, v))
    )


def combined_task(name, seed):
    from lightgbm import LGBMClassifier

    a, ya, b, yb, _ = tables.split(name, seed)
    s = B.Site(a, ya, "reg", seed)
    rows, who = [], []
    for cond, (pop, share) in CONDS.items():
        C = bench.case(a, ya, b, yb, seed, pop, share)
        R, y, h = C["raw"], C["y"], C["drifted"]
        key = dict(data=name, seed=seed, cond=cond)
        d = R.shape[1]
        k = np.where(s.sensor)[0]
        q = lambda V: quality("reg", y, np.nan_to_num(s.frozen(V)))
        f = LGBMClassifier(n_estimators=60, num_leaves=7, verbose=-1, n_jobs=1, random_state=0).fit(
            np.vstack([s.A, s.std(R)]), np.r_[np.zeros(len(a)), np.ones(len(R))]
        )
        p = np.clip(f.predict_proba(s.A)[:, 1], 1e-3, 1 - 1e-3)
        w = p / (1 - p)
        w = w / w.sum() + 0.1 / len(w)
        rows.append(
            dict(
                **key,
                method="Weighted quantile normalization",
                score=q(
                    np.stack(
                        [weighted_map(R[:, j], a[:, j], w) if s.sensor[j] else R[:, j] for j in range(d)], 1
                    )
                ),
            )
        )
        for lab, most in (("half", 0.5), ("all", 1.0)):
            m = B.datafix_mask(s, R, most=most) & s.sensor
            rows.append(
                dict(
                    **key,
                    method=f"Quantile normalization of the selected sensors, {lab}",
                    score=q(
                        np.stack([B.quantile_map(R[:, j], a[:, j]) if m[j] else R[:, j] for j in range(d)], 1)
                    ),
                )
            )
            who.append(
                dict(
                    **key,
                    method="Domain classifier, " + dict(half="half", all="wider limit")[lab],
                    tp=int((m & h)[k].sum()),
                    fp=int((m & ~h)[k].sum()),
                    fn=int((~m & h)[k].sum()),
                    tn=int((~m & ~h)[k].sum()),
                )
            )
        from sklearn.ensemble import ExtraTreesRegressor

        ok = np.where(~B.datafix_mask(s, R, most=1.0))[0]
        Z = R.copy()
        for j in np.setdiff1d(np.arange(d), ok):
            Z[:, j] = (
                ExtraTreesRegressor(60, min_samples_leaf=3, n_jobs=1, random_state=0)
                .fit(a[:, ok], a[:, j])
                .predict(R[:, ok])
            )
        rows.append(dict(**key, method="DataFix-type repair, wider limit", score=q(Z)))
    return {"": rows, "finders": who}


# ---- sensors with nearly constant output
def nearly_constant(a, R, share=0.01):
    w = lambda V: np.quantile(V, 0.95, axis=0) - np.quantile(V, 0.05, axis=0)
    return bench.is_sensor(a) & (w(R) < share * w(a))


def constant_output_task(name, seed):
    from sklearn.ensemble import ExtraTreesRegressor

    a, ya, b, yb, _ = tables.split(name, seed)
    s = B.Site(a, ya, "reg", seed)
    C = bench.case(a, ya, b, yb, seed, "mix", 0.6)
    R = C["raw"].copy()
    r = np.random.RandomState(3000 + seed)
    sd = a.std(0) + 1e-12
    h = C["drifted"]
    for j in np.where(h)[0]:
        R[:, j] = np.median(a[:, j]) + 1e-3 * sd[j] * r.randn(len(R))
    m = nearly_constant(a, R)
    ok = np.where(~m)[0]
    rows = [
        dict(
            data=name,
            seed=seed,
            method="detection",
            score=np.nan,
            detected=int((m & h).sum()),
            false_positives=int((m & ~h).sum()),
            other=int(nearly_constant(a, C["raw"]).sum()),
        )
    ]
    if len(ok) == 0:
        return {
            "": rows
            + [
                dict(
                    data=name,
                    seed=seed,
                    method="Orchestra with prediction",
                    score=quality("reg", C["y"], s.frozen(R)),
                )
            ]
        }
    T = orc.Orchestra(seed=seed).fit(a[:, ok]) if len(ok) > 1 else None
    Z = R.copy()
    Z[:, ok] = T.tune(R[:, ok].copy()) if T is not None else R[:, ok]
    for j in np.where(m)[0]:
        Z[:, j] = (
            ExtraTreesRegressor(60, min_samples_leaf=5, n_jobs=1, random_state=0)
            .fit(a[:, ok], a[:, j])
            .predict(Z[:, ok])
        )
    return {
        "": rows
        + [
            dict(
                data=name,
                seed=seed,
                method="Orchestra with prediction",
                score=quality("reg", C["y"], s.frozen(Z)),
            )
        ]
    }


# ---- drift of all sensors
SEARCH_VARIANTS = {
    "Orchestra": {},
    "Raw start only": dict(starts=("raw",)),
    "Quantile start only": dict(starts=("quantile",)),
    "No sequential step": dict(sequential=False),
    "No reweighting": dict(reweight=False),
}


def all_drifted_task(kind, name, new, seed):
    if kind == "all":
        a, ya, b, yb, _ = tables.split(name, seed)
        k = bench.is_sensor(a)
        C = bench.case(a, ya, b, yb, seed, "mix", drifted=k.copy())
        R, y, task = C["raw"], C["y"], "reg"
    else:
        d = rd.twin_table()
        r = np.random.RandomState(seed)
        q, b = d[d.unit == name], d[d.unit == new]
        q = q.iloc[r.permutation(len(q))[:1500]]
        lev = b.gas.astype(int) * 3 + (b.conc > 30).astype(int) + (b.conc > 60).astype(int)
        w = np.random.RandomState(100 + seed).dirichlet(np.full(12, 0.5)) + 0.01
        p = (w / np.bincount(lev, minlength=12))[lev]
        b = b.iloc[r.choice(len(b), 600, replace=False, p=p / p.sum())]
        a, ya, R, y, task = (
            np.log(q[S8].values),
            q.gas.values.astype(int),
            np.log(b[S8].values),
            b.gas.values.astype(int),
            "clf",
        )
    s = B.Site(a, ya, task, seed)
    T = orc.Orchestra(seed=seed).fit(a)
    rows = []
    for lab, kw in SEARCH_VARIANTS.items():
        U = copy.copy(T)
        U.__dict__.update(kw)
        Z = U.tune(R.copy())
        rows.append(
            dict(
                kind=kind,
                data=str(name),
                new=str(new),
                seed=seed,
                method=lab,
                score=quality(task, y, s.frozen(Z)),
                retuned=int(U.retuned.sum()),
            )
        )
    return {"": rows}


# ---- learned penalty with random groups of home samples
def random_groups_task(name, seed):
    a, ya, b, yb, _ = tables.split(name, seed)
    g = np.random.RandomState(8000 + seed).randint(0, 5, len(a))
    c = orc.learn_penalty(a, g, seed)
    rows = []
    if c > 0.10:
        s = B.Site(a, ya, "reg", seed)
        T = orc.Orchestra(seed=seed, penalty=c).fit(a)
    for cond, (pop, share) in CONDS.items():
        if c > 0.10:
            C = bench.case(a, ya, b, yb, seed, pop, share)
            Z = T.tune(C["raw"].copy())
            m, h = T.retuned, C["drifted"]
            rows.append(
                dict(
                    data=name,
                    seed=seed,
                    cond=cond,
                    penalty=c,
                    score=quality("reg", C["y"], s.frozen(Z)),
                    detected=int((m & h).sum()),
                    false_positives=int((m & ~h).sum()),
                )
            )
        else:
            # equal to the standard penalty: the results are those of the stage bench
            empty = dict(score=np.nan, detected=np.nan, false_positives=np.nan)
            rows.append(dict(data=name, seed=seed, cond=cond, penalty=c, **empty))
    return {"": rows}


# ---- example of one house
def house_task(seed):
    from sklearn.ensemble import ExtraTreesRegressor

    a, ya, b, yb, cols = tables.split("smart_home", seed)
    keep = [i for i, c in enumerate(cols) if c != "21"]
    a, b, cols = a[:, keep], b[:, keep], [cols[i] for i in keep]
    s = B.Site(a, ya, "reg", seed)
    T = orc.Orchestra(seed=seed).fit(a)
    C = bench.case(a, ya, b, yb, seed, "mix", 0.6)
    Z = T.tune(C["raw"].copy(), record=True)
    d = T.d
    imp = np.zeros((d, d))
    for j in range(d):
        o = np.delete(np.arange(d), j)
        imp[j, o] = (
            ExtraTreesRegressor(100, min_samples_leaf=5, max_features=0.7, random_state=0, n_jobs=1)
            .fit(T.G[:, o], T.G[:, j])
            .feature_importances_
        )
    log = T.log["raw"] + T.log["end"]
    L = {k: np.array([q[k] for q in log]) for k in ("retuned", "J", "gain", "changed")}
    ns = lambda V: np.stack([T.score(V[:, j], j) for j in range(d)], 1)
    np.savez_compressed(
        os.path.join(OUT, "example_house.npz"),
        home=a,
        clean=C["clean"],
        raw=C["raw"],
        tuned=Z,
        drifted=C["drifted"],
        retuned=T.retuned,
        imp=imp,
        cols=np.array(cols),
        redundancy=redundancy(T),
        gain=sensor_gains(T),
        quantile=np.stack([B.quantile_map(C["raw"][:, j], a[:, j]) for j in range(d)], 1),
        zclean=ns(C["clean"]),
        zraw=ns(C["raw"]),
        ztuned=ns(Z),
        grid=T.grid,
        expected=np.stack([T.density(ns(Z), j, T.w)[0] for j in range(d)]),
        start=T.start,
        **{f"log_{k}": v for k, v in L.items()},
    )
    return {
        "": [
            dict(
                data="house",
                seed=seed,
                score=quality("reg", C["y"], s.frozen(Z)),
                raw=quality("reg", C["y"], s.frozen(C["raw"])),
                without_drift=quality("reg", C["y"], s.frozen(C["clean"])),
                retuned=int(T.retuned.sum()),
                n_drifted=int(C["drifted"].sum()),
                detected=int((T.retuned & C["drifted"]).sum()),
                start=T.start,
            )
        ]
    }


s0 = SEEDS[0]
PAIRS = [(h, n) for h in range(1, 6) for n in range(1, 6) if h != n]
STAGES = {
    "house": (lambda: [(s0,)], house_task),
    "constant_output": (lambda: [(n, s0) for n in tables.ALL], constant_output_task),
    "exchange": (
        lambda: [
            (h, n, k, m, s) for s in SEEDS[:2] for k in (2, 4, 6) for m in (True, False) for h, n in PAIRS
        ],
        exchange_task,
    ),
    "validation": (
        lambda: [("turbine", h, s0) for h in (2011, 2012, 2013, 2014)]
        + [("forecast", h, s0) for h in range(2013, 2017)]
        + [("twin", h, s0) for h in range(1, 6)]
        + [("beijing", h, s0) for h in range(12)]
        + [("patient", h, s0) for h in range(6)]
        + [("air", [t, f], s0) for t in ("CO(GT)", "NOx(GT)", "C6H6(GT)") for f in (0, 3, 6)]
        + [("months", h, s0) for h in range(1, 10)],
        validation_task,
    ),
    "twin_repair": (
        lambda: [(h, n, m, s) for s in SEEDS[:2] for m in (True, False) for h, n in PAIRS],
        twin_repair_task,
    ),
    "exchange_repair": (
        lambda: [
            (h, n, k, m, s) for s in SEEDS[:2] for k in (2, 4, 6) for m in (True, False) for h, n in PAIRS
        ],
        exchange_repair_task,
    ),
    "combined": (lambda: [(n, s) for s in SEEDS for n in tables.ALL], combined_task),
    "mixstrength": (lambda: [(n, s0) for n in tables.ALL], mixstrength_task),
    "all_drifted": (
        lambda: [("all", n, "", s0) for n in tables.ALL] + [("arrays", h, n, s0) for h, n in PAIRS],
        all_drifted_task,
    ),
    "random_groups": (lambda: [(n, s) for s in SEEDS for n in tables.ALL], random_groups_task),
}

if __name__ == "__main__":
    want = sys.argv[1:] or ["all"]
    want = list(STAGES) if want == ["all"] else want
    for st in want:
        tasks, fn = STAGES[st]
        run_stage(st, tasks(), fn)
