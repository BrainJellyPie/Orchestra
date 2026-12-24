"""Comparison methods.

Every method uses the labeled home samples (X, y) and the unlabeled raw readings R of the new site, and returns
predictions for R (values in regression, class probabilities in classification).
CORAL, the linear Monge map, Sinkhorn transport, subspace alignment, TCA, kernel mean matching and density-ratio
weights are based on SKADA, and unbalanced transport is based on POT. The other methods follow their published descriptions."""

import warnings
import numpy as np
from lightgbm import LGBMRegressor, LGBMClassifier
import bench

warnings.filterwarnings("ignore")


def model(task, seed=0, n=250):
    kw = dict(
        n_estimators=n,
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
    return LGBMRegressor(**kw) if task == "reg" else LGBMClassifier(**kw)


def out(m, X, task):
    return m.predict(X) if task == "reg" else m.predict_proba(X)


def fitted(X, y, task, seed, w=None):
    return model(task, seed).fit(X, y, sample_weight=w)


class Site:
    """Home site with its model and scales."""

    def __init__(s, X, y, task="reg", seed=0):
        s.X, s.y, s.task, s.seed = X, y, task, seed
        s.m, s.s = X.mean(0), X.std(0) + 1e-12
        s.A = (X - s.m) / s.s
        s.f = fitted(X, y, task, seed)
        s.S = [np.sort(X[:, j]) for j in range(X.shape[1])]
        s.sensor = bench.is_sensor(X)

    def frozen(s, Z):
        return out(s.f, Z, s.task)

    def std(s, R):
        return (R - s.m) / s.s

    def back(s, T):
        return T * s.s + s.m


def quantile_map(x, target, knots=65):
    p = np.r_[0.002, 0.005, np.linspace(0.01, 0.99, knots), 0.995, 0.998]
    a, b = np.quantile(x, p), np.quantile(target, p)
    u = np.unique(a)
    if len(u) < 3:
        return x - x.mean() + target.mean()
    v = np.array([b[a == t].mean() for t in u])
    s0, s1 = (v[1] - v[0]) / (u[1] - u[0]), (v[-1] - v[-2]) / (u[-1] - u[-2])
    return np.where(
        x < u[0], v[0] + s0 * (x - u[0]), np.where(x > u[-1], v[-1] + s1 * (x - u[-1]), np.interp(x, u, v))
    )


def no_adaptation(s, R):
    return s.frozen(R)


def quantile(s, R):
    return s.frozen(
        np.stack([quantile_map(R[:, j], s.X[:, j]) if s.sensor[j] else R[:, j] for j in range(R.shape[1])], 1)
    )


def _ranks(X):
    return np.stack(
        [
            (np.searchsorted(np.sort(x), x, "left") + np.searchsorted(np.sort(x), x, "right")) / 2 / len(x)
            for x in X.T
        ],
        1,
    )


def ranks(s, R):
    return out(fitted(_ranks(s.X), s.y, s.task, s.seed), _ranks(R), s.task)


def combat(s, R):
    """ComBat with the home site as reference batch (Johnson et al. 2007)."""
    k = np.where(s.sensor & (R.std(0) > 1e-12))[0]
    T = s.std(R)
    D = T[:, k]
    n = len(D)
    g, v = D.mean(0), D.var(0, ddof=1)
    g0, t2 = g.mean(), g.var(ddof=1) + 1e-12
    mv, vv = v.mean(), v.var(ddof=1) + 1e-12
    al, be = (2 * vv + mv**2) / vv, (mv * vv + mv**3) / vv
    gs, ds = g.copy(), v.copy()
    for _ in range(100):
        gn = (t2 * n * g + ds * g0) / (t2 * n + ds)
        dn = (0.5 * ((D - gn) ** 2).sum(0) + be) / (n / 2 + al - 1)
        q = max(np.abs(gn - gs).max(), np.abs(dn - ds).max())
        gs, ds = gn, dn
        if q < 1e-5:
            break
    T[:, k] = (D - gs) / np.sqrt(ds)
    return s.frozen(s.back(T))


def _skada(s, R, adapter, sub=None):
    r = np.random.RandomState(s.seed)
    i = np.arange(len(s.A)) if sub is None or sub >= len(s.A) else r.choice(len(s.A), sub, replace=False)
    A, T = s.A[i], np.clip(s.std(R), -8, 8)
    X = np.vstack([A, T])
    d = np.r_[np.ones(len(A)), -2 * np.ones(len(T))].astype(int)
    o = adapter.fit_transform(X, sample_domain=d)
    w = None
    if isinstance(o, tuple):
        o, p = o
        w = np.asarray(p["sample_weight"])[: len(A)] if "sample_weight" in p else None
    o = np.nan_to_num(np.asarray(o, float))
    y = s.y[i]
    if w is not None:
        w = np.nan_to_num(w)
        w = w / max(w.mean(), 1e-12) + 1e-3
    return out(fitted(o[: len(A)], y, s.task, s.seed, w), o[len(A) :], s.task)


def coral(s, R):
    import skada

    return _skada(s, R, skada.CORALAdapter())


def monge(s, R):
    import skada

    return _skada(s, R, skada.LinearOTMappingAdapter(reg=1e-2))


def sinkhorn(s, R, reg=0.05):
    import skada

    return _skada(s, R, skada.EntropicOTMappingAdapter(reg_e=reg, norm="median", max_iter=300))


def subspace(s, R):
    import skada

    return _skada(s, R, skada.SubspaceAlignmentAdapter(n_components=max(2, int(0.8 * R.shape[1]))))


def tca(s, R, mu=0.001):
    import skada

    return _skada(
        s,
        R,
        skada.TransferComponentAnalysisAdapter(kernel="rbf", mu=mu, n_components=min(2 * R.shape[1], 30)),
        sub=600,
    )


def kmm(s, R):
    import skada

    return _skada(s, R, skada.KMMReweightAdapter(kernel="rbf", gamma=1 / (2 * R.shape[1]), B=10.0))


def density_ratio(s, R):
    import skada

    return _skada(
        s,
        R,
        skada.DiscriminatorReweightAdapter(
            LGBMClassifier(n_estimators=60, num_leaves=7, verbose=-1, n_jobs=1, random_state=0)
        ),
    )


def unbalanced(s, R, reg=0.05, reg_m=0.3):
    import ot

    A, T = s.A, np.clip(s.std(R), -8, 8)
    M = ot.dist(T, A)
    M /= np.median(M)
    P = ot.unbalanced.sinkhorn_unbalanced(
        np.full(len(T), 1 / len(T)), np.full(len(A), 1 / len(A)), M, reg, (100.0, reg_m), numItermax=500
    )
    P = np.nan_to_num(P)
    g = P.sum(1, keepdims=True)
    Z = np.where(g > 1e-12, P @ A / np.maximum(g, 1e-300), T)
    return s.frozen(s.back(Z))


def nearest_neighbors(s, R, k=100, sigma=4.0):
    """Mutual nearest neighbors (Haghverdi et al. 2018) with smoothed correction vectors."""
    from sklearn.neighbors import NearestNeighbors

    A, T = s.A, np.clip(s.std(R), -8, 8)
    k = min(k, len(T) // 3)
    a = NearestNeighbors(n_neighbors=k).fit(A).kneighbors(T)[1]
    b = NearestNeighbors(n_neighbors=k).fit(T).kneighbors(A)[1]
    B = np.zeros((len(A), len(T)), bool)
    B[np.arange(len(A))[:, None], b] = True
    M = np.zeros((len(T), len(A)), bool)
    M[np.arange(len(T))[:, None], a] = True
    M &= B.T
    n = M.sum(1)  # M[i, h]: new sample i and home sample h are mutual neighbors
    if not n.any():
        return s.frozen(R)
    V = M.astype(float) @ A - n[:, None] * T
    # weights by the distance to the new sample
    K = np.exp(-((T[:, None] - T[None]) ** 2).sum(2) / R.shape[1] / (2 * sigma**2)) + 1e-12
    return s.frozen(s.back(T + K @ V / (K @ n)[:, None]))


def associative(s, R, h=0.5):
    """Kernel reconstruction: auto-associative kernel regression (Baraldi et al. 2015)."""
    A, T = s.A, np.clip(s.std(R), -8, 8)
    D = np.stack([np.abs(A - t).clip(0, 3).sum(1) for t in T]) / R.shape[1]
    D = D - D.min(1, keepdims=True)
    W = np.exp(-((D / (0.2 * h)) ** 2))
    return s.frozen(s.back(W @ A / W.sum(1, keepdims=True)))


def blind_calibration(s, R, energy=0.95, lam=0.3):
    """Blind calibration of slopes and offsets in a linear subspace (Balzano and Nowak 2007), with a quadratic penalty."""
    A, T = s.A, np.clip(s.std(R), -8, 8)
    d = T.shape[1]
    U, e, _ = np.linalg.svd(A.T @ A / len(A))
    q = min(int(np.searchsorted(np.cumsum(e) / e.sum(), energy)) + 1, d - 1)
    N = np.eye(d) - U[:, :q] @ U[:, :q].T
    Q = np.zeros((2 * d, 2 * d))
    G = T.T @ T / len(T)
    mu = T.mean(0)
    Q[:d, :d] = N * G
    Q[:d, d:] = N * mu[:, None]
    Q[d:, :d] = N * mu[None]
    Q[d:, d:] = N
    P = lam * np.diag(np.r_[np.ones(d), np.ones(d)])
    g = np.linalg.solve(Q + P, P @ np.r_[np.ones(d), np.zeros(d)])
    return s.frozen(s.back(T * g[:d] + g[d:]))


def dann(s, R, lam=0.1, epochs=40):
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    torch.manual_seed(s.seed)
    A, T = [torch.tensor(np.clip(v, -5, 5), dtype=torch.float32) for v in (s.A, s.std(R))]
    d = A.shape[1]
    K = 1 if s.task == "reg" else int(s.y.max()) + 1
    y = torch.tensor(s.y, dtype=torch.float32 if K == 1 else torch.long)
    F = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
    Y = nn.Linear(64, K)
    D = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    o1 = torch.optim.Adam([*F.parameters(), *Y.parameters()], 2e-3, weight_decay=1e-4)
    o2 = torch.optim.Adam(D.parameters(), 2e-3)
    bce = nn.BCEWithLogitsLoss()
    sup = (lambda p, t: ((p[:, 0] - t) ** 2).mean()) if K == 1 else nn.CrossEntropyLoss()
    for e in range(epochs):
        for i in torch.randperm(len(A)).split(128):
            q = torch.randint(len(T), (len(i),))
            fa, ft = F(A[i]), F(T[q])
            l = bce(D(fa.detach())[:, 0], torch.zeros(len(i))) + bce(D(ft.detach())[:, 0], torch.ones(len(i)))
            o2.zero_grad()
            l.backward()
            o2.step()
            l = sup(Y(fa), y[i]) - lam * min(1, e / 20) * (
                bce(D(fa)[:, 0], torch.zeros(len(i))) + bce(D(ft)[:, 0], torch.ones(len(i)))
            )
            o1.zero_grad()
            l.backward()
            o1.step()
    with torch.no_grad():
        p = Y(F(T))
        return p[:, 0].numpy() if K == 1 else torch.softmax(p, 1).numpy()


def drift_randomization(s, R, copies=20):
    """Drift randomization: a model trained on home samples with simulated drift."""
    r = np.random.RandomState(s.seed)
    X = np.vstack([s.X] + [bench.drift(s.X, s.X, r, r.uniform(0.2, 1))[0] for _ in range(copies)])
    m = model(s.task, s.seed, 350)
    m.set_params(num_leaves=31).fit(X, np.tile(s.y, copies + 1))
    return out(m, R, s.task)


def datafix_mask(s, R, stop=0.75, step=0.1, most=0.5):
    """Domain classifier (Barrabes et al. 2023): sensors with the largest importance are removed until both sites are similar."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score

    r = np.random.RandomState(s.seed)
    A, T = s.A[r.choice(len(s.A), min(len(s.A), len(R)), replace=False)], s.std(R)
    keep = list(range(R.shape[1]))
    y = np.r_[np.zeros(len(A)), np.ones(len(T))]
    while len(keep) > max(1, int(np.ceil((1 - most) * R.shape[1]))):
        m = RandomForestClassifier(100, min_samples_leaf=3, oob_score=True, n_jobs=1, random_state=0).fit(
            np.vstack([A, T])[:, keep], y
        )
        acc = balanced_accuracy_score(y, m.oob_decision_function_[:, 1] > 0.5)
        if acc < stop:
            break
        o = np.argsort(-m.feature_importances_)
        c = np.cumsum(m.feature_importances_[o])
        k = max(1, int((c <= step * 2 * (acc - 0.5)).sum()))
        k = min(k, len(keep) - max(1, int(np.ceil((1 - most) * R.shape[1]))))
        keep = [q for i, q in enumerate(keep) if i not in set(o[:k])]
    m = np.ones(R.shape[1], bool)
    m[keep] = False
    return m


def datafix(s, R, stop=0.75):
    from sklearn.ensemble import ExtraTreesRegressor

    bad = datafix_mask(s, R, stop)
    ok = np.where(~bad)[0]
    Z = R.copy()
    for j in np.where(bad)[0]:
        Z[:, j] = (
            ExtraTreesRegressor(60, min_samples_leaf=3, n_jobs=1, random_state=0)
            .fit(s.X[:, ok], s.X[:, j])
            .predict(R[:, ok])
        )
    return s.frozen(Z)


METHODS = {
    "No adaptation": no_adaptation,
    "ComBat": combat,
    "Quantile normalization": quantile,
    "Rank features": ranks,
    "CORAL": coral,
    "Linear Monge map": monge,
    "Sinkhorn transport": sinkhorn,
    "Unbalanced transport": unbalanced,
    "Subspace alignment": subspace,
    "TCA": tca,
    "Mutual nearest neighbors": nearest_neighbors,
    "Kernel mean matching": kmm,
    "Density-ratio weights": density_ratio,
    "DANN": dann,
    "Drift randomization": drift_randomization,
    "Kernel reconstruction": associative,
    "Blind calibration": blind_calibration,
    "DataFix-type repair": datafix,
}
