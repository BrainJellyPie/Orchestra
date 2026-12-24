"""Home site and simulated new site: selection of cases and drift of the sensors."""

import numpy as np
from sklearn.cluster import KMeans
from lightgbm import LGBMRegressor


def predictor(seed=0):
    return LGBMRegressor(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=10,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        verbose=-1,
        n_jobs=1,
        random_state=seed,
    )


def r2(y, p):
    return 1 - np.mean((y - p) ** 2) / np.var(y)


def is_sensor(ref):
    """Inputs with more than ten distinct values at home are sensors."""
    return np.array([len(np.unique(ref[:, j])) > 10 for j in range(ref.shape[1])])


def drift(X, ref, r, share=0.6, strength=1.0, drifted=None, kinds=(0, 1, 2)):
    """Increasing drift of selected sensors: slope and offset, curved response or saturation."""
    Z = X.copy()
    d = X.shape[1]
    sensor = is_sensor(ref)
    if drifted is None:
        drifted = (r.rand(d) < share) & sensor
        if not drifted.any():
            drifted[r.choice(np.where(sensor)[0])] = True
    maps = {}
    for j in np.where(drifted)[0]:
        lo, hi, sd = np.quantile(ref[:, j], 0.005), np.quantile(ref[:, j], 0.995), ref[:, j].std()
        k = kinds[r.randint(len(kinds))]
        if k == 0:
            a, b = np.exp(strength * r.uniform(-0.6, 0.6)), strength * r.uniform(-0.8, 0.8) * sd
            g = lambda x, a=a, b=b: x * a + b
        elif k == 1:
            p = np.exp(strength * r.uniform(0.3, 0.9) * r.choice([-1, 1]))
            g = (
                lambda x, p=p, lo=lo, hi=hi: lo
                + (hi - lo)
                * np.sign((x - lo) / (hi - lo + 1e-12))
                * np.abs((x - lo) / (hi - lo + 1e-12)) ** p
            )
        else:
            q, a = strength * r.uniform(1.0, 3.0) + 1e-3, np.exp(strength * r.uniform(-0.3, 0.3))
            g = (
                lambda x, q=q, a=a, lo=lo, hi=hi: lo
                + (hi - lo) * np.tanh(q * (x - lo) / (hi - lo + 1e-12)) / np.tanh(q) * a
            )
        Z[:, j] = g(X[:, j])
        maps[j] = g
    return Z, drifted, maps


def new_population(X, y, r, n, kind="mix", K=8, conc=0.35):
    """Indices of the new samples. mix: clusters with new weights; outcome: selection by the outcome;
    direction: selection along a random direction; same: same mix of cases."""
    n = min(n, len(X) // 2)
    if kind == "same":
        return r.choice(len(X), n, replace=False)
    S = (X - X.mean(0)) / (X.std(0) + 1e-12)
    if kind == "mix":
        g = KMeans(K, n_init=2, random_state=r.randint(10**6)).fit_predict(S)
        w = r.dirichlet(np.full(K, conc)) + 0.01
        p = (w / np.maximum(np.bincount(g, minlength=K), 1))[g]
    elif kind == "outcome":
        u = np.argsort(np.argsort(y)) / len(y)
        p = np.exp(r.choice([-1, 1]) * 2.5 * u)
    elif kind == "direction":
        v = r.randn(S.shape[1])
        u = S @ (v / np.linalg.norm(v))
        u = np.argsort(np.argsort(u)) / len(u)
        p = np.exp(2.5 * u)
    return r.choice(len(X), n, replace=False, p=p / p.sum())


def case(X, y, Xpool, ypool, seed, mix="same", share=0.0, strength=1.0, n=600, drifted=None):
    """New site for the home site (X, y): readings without drift, raw readings, outcomes and drifted sensors."""
    i = new_population(Xpool, ypool, np.random.RandomState(1000 + seed), n, mix)
    C = Xpool[i]
    if share > 0 or drifted is not None:
        R, h, g = drift(C, X, np.random.RandomState(2000 + seed), share, strength, drifted)
    else:
        R, h, g = C.copy(), np.zeros(X.shape[1], bool), {}
    return dict(clean=C, raw=R, y=ypool[i], drifted=h, maps=g, rows=i)
