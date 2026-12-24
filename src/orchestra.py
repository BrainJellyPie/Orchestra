"""Orchestra: correction of drifted sensors under a new mix of cases.

Home site: readings X (n samples, d sensors). New site: raw readings R without labels.

1. Reference models. A forest for each sensor gives the density of the sensor given all other sensors.
2. Score. A set of increasing curves g is evaluated by the penalized pseudo-likelihood
       J(g) = sum_j sum_i [log p(g_j(R_ij) | corrected readings of the other sensors) + log g_j'(R_ij)] - c m |corrected|.
3. Curves. Dynamic programming finds the best increasing, piecewise linear curve of one sensor on a grid.
4. Search. A change is accepted when it raises J. The search starts from the raw readings and from the
   quantile-normalized readings, a sequential step continues from both solutions, and the solution with the highest J
   is selected.

All densities are defined on the normal-score scale of the home readings.
"""

import numpy as np
import numba as nb
from scipy.special import ndtri, ndtr
from sklearn.ensemble import ExtraTreesRegressor

F32 = np.float32
LO, HI = -3.6, 3.6


# ---- compiled kernels
@nb.njit(fastmath=True, cache=True)
def _densities(Z, root, feat, thr, lc, rc, leafid, a, eb, ew, B, ker, off, back, eps, smooth):
    """Density of a sensor for every sample, from the home samples in the leaves that the sample reaches.

    eb, ew: bin and weight of every stored home reading; smooth: log density on the grid, else the histogram."""
    n = Z.shape[0]
    T = root.shape[0]
    S = ker.shape[1]
    M = off.shape[0]
    L = np.empty((n, T), np.int32)
    out = np.empty((n, M if smooth else B), np.float32)
    H = np.zeros((n, B), np.float32)
    for i in range(n):
        h = H[i]
        for t in range(T):
            q = root[t]
            while lc[q] >= 0:
                q = root[t] + (lc[q] if Z[i, feat[q]] <= thr[q] else rc[q])
            u = leafid[q]
            L[i, t] = u
            for e in range(a[u], a[u + 1]):
                h[eb[e]] += ew[e]
        if smooth:
            for l in range(M):
                v = np.float32(0)
                o = off[l]
                for k in range(S):
                    v += h[o + k] * ker[l, k]
                out[i, l] = np.log((1 - eps) * v + eps * back[l])
        else:
            out[i] = h
    return out, L, H


@nb.njit(fastmath=True, cache=True)
def _update_densities(
    Z, root, feat, thr, lc, rc, leafid, a, eb, ew, uses, bit, L0, H0, P0, ker, off, back, eps, smooth
):
    """Update of _densities after a change of one sensor: only trees that use this sensor are evaluated again."""
    n, T = L0.shape
    S = ker.shape[1]
    M = off.shape[0]
    L = L0.copy()
    H = H0.copy()
    P = P0.copy()
    for i in range(n):
        retuned = False
        for t in range(T):
            u = L[i, t]
            if not (uses[u] & bit):
                continue
            q = root[t]
            while lc[q] >= 0:
                q = root[t] + (lc[q] if Z[i, feat[q]] <= thr[q] else rc[q])
            v = leafid[q]
            if v == u:
                continue
            for e in range(a[u], a[u + 1]):
                H[i, eb[e]] -= ew[e]
            for e in range(a[v], a[v + 1]):
                H[i, eb[e]] += ew[e]
            L[i, t] = v
            retuned = True
        if retuned:
            if smooth:
                for l in range(M):
                    x = np.float32(0)
                    o = off[l]
                    for k in range(S):
                        x += max(H[i, o + k], np.float32(0)) * ker[l, k]
                    P[i, l] = np.log((1 - eps) * x + eps * back[l])
            else:
                P[i] = np.maximum(H[i], 0)
    return P, L, H


@nb.njit(cache=True)
def _leafuses(root, feat, lc, rc, leafid, nl):
    """Bit mask of the sensors on the path to every leaf."""
    out = np.zeros(nl, np.uint64)
    for t in range(len(root)):
        stack = [(0, np.uint64(0))]
        while stack:
            q, m = stack.pop()
            p = root[t] + q
            if lc[p] < 0:
                out[leafid[p]] = m
            else:
                m2 = m | (np.uint64(1) << np.uint64(feat[p]))
                stack.append((lc[p], m2))
                stack.append((rc[p], m2))
    return out


@nb.njit(cache=True)
def _leafweights(a, mem, w, T):
    out = np.empty(len(mem), np.float32)
    for u in range(len(a) - 1):
        s = 0.0
        for e in range(a[u], a[u + 1]):
            s += w[mem[e]]
        for e in range(a[u], a[u + 1]):
            out[e] = w[mem[e]] / (s * T)
    return out


@nb.njit(fastmath=True, cache=True)
def _leaf_shares(L, a, mem, w, n):
    """Mean share of each home sample in the leaves that the new samples reach."""
    acc = np.zeros(n)
    m, T = L.shape
    for i in range(m):
        for t in range(T):
            u = L[i, t]
            s = 0.0
            for e in range(a[u], a[u + 1]):
                s += w[mem[e]]
            for e in range(a[u], a[u + 1]):
                acc[mem[e]] += w[mem[e]] / s
    return acc / (m * T)


@nb.njit(fastmath=True, cache=True)
def _best_curve(LP, seg, frac, ds, dx, smin, smax):
    """Best increasing, piecewise linear curve by dynamic programming, on every second grid value and then near the solution.

    LP (m, L): log density of each sample (sorted by reading) at each grid value; seg, frac: interval of each sample and
    position inside the interval; ds: length of each interval. Returns the grid value at each knot."""
    m, L = LP.shape
    Q = ds.shape[0]
    F = 12
    A = np.zeros((Q, F, L), np.float32)
    N = np.zeros(Q)
    for i in range(m):
        q = seg[i]
        f = min(int(frac[i] * F), F - 1)
        N[q] += 1
        for l in range(L):
            A[q, f, l] += LP[i, l]
    pos = (np.arange(F) + 0.5) / F
    path = np.zeros(Q + 1, np.int64)
    lo = np.zeros(Q + 1, np.int64)
    hi = np.full(Q + 1, L - 1)
    for step in (2, 1):
        V = np.full((Q + 1, L), -1e30)
        V[0, lo[0] : hi[0] + 1] = 0.0
        P = np.zeros((Q + 1, L), np.int64)
        for q in range(Q):
            for b in range(lo[q + 1], hi[q + 1] + 1, step):
                best = -1e30
                arg = -1
                for a in range(lo[q], min(hi[q], b - 1) + 1, step):
                    sl = (b - a) * dx / ds[q]
                    if sl < smin or sl > smax:
                        continue
                    v = V[q, a] + N[q] * np.log(sl)
                    if v <= -1e29:
                        continue
                    for f in range(F):
                        p = a + (b - a) * pos[f]
                        l = int(p)
                        g = p - l
                        v += (1 - g) * A[q, f, l] + g * A[q, f, min(l + 1, L - 1)]
                    if v > best:
                        best = v
                        arg = a
                V[q + 1, b] = best
                P[q + 1, b] = arg
        path[Q] = np.argmax(V[Q])
        for q in range(Q, 0, -1):
            path[q - 1] = max(P[q, path[q]], 0)
        lo = np.maximum(path - 3, 0)
        hi = np.minimum(path + 3, L - 1)
    return path


@nb.njit(fastmath=True, cache=True)
def _along(LP, x, x0, dx):
    m, L = LP.shape
    v = 0.0
    for i in range(m):
        p = min(max((x[i] - x0) / dx, 0.0), L - 1.001)
        l = int(p)
        f = p - l
        v += (1 - f) * LP[i, l] + f * LP[i, l + 1]
    return v


# ---- the method
class Orchestra:
    def __init__(
        self,
        trees=40,
        leaf=5,
        features=0.7,
        width=0.10,
        penalty=0.10,
        samples=300,
        knots=10,
        levels=91,
        background=0.03,
        floor=0.10,
        passes=3,
        rounds=2,
        starts=("raw", "quantile"),
        sequential=True,
        reweight=True,
        min_gain=1.0,
        listen=True,
        curve="monotone",
        final_samples=1000,
        final_knots=20,
        seed=0,
    ):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})

    # ---- home site
    def fit(self, X):
        X = np.asarray(X, float)
        self.n, self.d = X.shape
        d = self.d
        self.S = [np.sort(X[:, j]) for j in range(d)]
        self.sensor = np.array([len(np.unique(X[:, j])) > 10 for j in range(d)])
        self.G = np.stack([self.score(X[:, j], j) for j in range(d)], 1)
        self.grid = np.linspace(LO, HI, self.levels)
        self.dx = self.grid[1] - self.grid[0]
        self.B = 121
        bg = np.linspace(LO, HI, self.B)
        self.bw = bg[1] - bg[0]
        self.bin = [self._bin(self.G[:, j]) for j in range(d)]
        h = self.width
        c = np.round((self.grid - LO) / self.bw).astype(int)
        r = int(np.ceil(4.5 * h / self.bw))
        self.off = np.clip(c - r, 0, self.B - 2 * r - 1).astype(np.int64)
        k = self.off[:, None] + np.arange(2 * r + 1)[None]
        self.ker = (np.exp(-0.5 * ((bg[k] - self.grid[:, None]) / h) ** 2) / h / np.sqrt(2 * np.pi)).astype(
            F32
        )
        self.back = (np.exp(-0.5 * (self.grid / 1.5) ** 2) / 1.5 / np.sqrt(2 * np.pi)).astype(F32)
        self.forest = {}
        self.loaded = {}
        for j in range(d):
            self._forest(j, None)
        return self

    def _bin(self, z):
        return np.clip(np.round((z - LO) / self.bw), 0, self.B - 1).astype(np.int64)

    def score(self, x, j):
        """Normal score of a reading on the home scale, continued linearly beyond the home range."""
        v = self.S[j]
        n = len(v)
        u = (np.searchsorted(v, x, "left") + np.searchsorted(v, x, "right")) / 2 / n
        z = ndtri(np.clip(u, 0.5 / n, 1 - 0.5 / n))
        lo, hi, sd = v[0], v[-1], v.std() + 1e-12
        return np.where(x < lo, z - (lo - x) / sd, np.where(x > hi, z + (x - hi) / sd, z))

    def unscore(self, z, j):
        v = self.S[j]
        n = len(v)
        sd = v.std() + 1e-12
        zl, zh = ndtri(0.5 / n), ndtri(1 - 0.5 / n)
        x = np.interp(ndtr(z) * n - 0.5, np.arange(n), v)
        return np.where(z < zl, v[0] + (z - zl) * sd, np.where(z > zh, v[-1] + (z - zh) * sd, x))

    def _forest(self, j, others):
        """Reference model of sensor j with the listed sensors as inputs (None: all other sensors)."""
        key = (j, others)
        if key in self.forest:
            return self.forest[key]
        o = np.array([k for k in range(self.d) if k != j] if others is None else others, int)
        f = ExtraTreesRegressor(
            self.trees,
            min_samples_leaf=self.leaf,
            max_features=self.features,
            max_depth=None if self.listen else 1,
            random_state=self.seed + j,
            n_jobs=1,
        )
        Q = self.G[:, o] if self.listen else np.zeros((self.n, 1))
        f.fit(Q, self.G[:, j])
        app = f.apply(Q)
        root, F, H, A, C, I, Ls = [], [], [], [], [], [], []
        b = nl = 0
        for t, e in enumerate(f.estimators_):
            e = e.tree_
            lf = e.children_left < 0
            q = np.full(e.node_count, -1)
            q[lf] = nl + np.arange(lf.sum())
            root.append(b)
            F.append(o[np.maximum(e.feature, 0)] if self.listen else np.zeros(e.node_count, int))
            H.append(e.threshold)
            A.append(e.children_left)
            C.append(e.children_right)
            I.append(q)
            Ls.append(q[app[:, t]])
            nl += lf.sum()
            b += e.node_count
        Ls = np.concatenate(Ls)
        mem = np.tile(np.arange(self.n), self.trees)
        s = np.argsort(Ls, kind="stable")
        out = (
            np.array(root, np.int32),
            np.concatenate(F).astype(np.int32),
            np.concatenate(H).astype(np.float64),
            np.concatenate(A).astype(np.int32),
            np.concatenate(C).astype(np.int32),
            np.concatenate(I).astype(np.int32),
            np.r_[0, np.cumsum(np.bincount(Ls, minlength=nl))].astype(np.int32),
            mem[s].astype(np.int32),
        )
        out += (_leafuses(*[out[k] for k in (0, 1, 3, 4, 5)], nl) if self.d <= 64 and self.listen else None,)
        self.forest[key] = out
        return out

    def density(self, Z, j, w, others=None):
        """Log density of sensor j on the grid for every sample, and the leaves that the samples reach."""
        F, c = self._load(j, others, w)
        return _densities(
            np.asarray(Z, np.float32).astype(np.float64),
            *F[:7],
            c[2],
            c[1],
            self.B,
            self.ker,
            self.off,
            self.back,
            self.background,
            self.sensor[j]
        )

    def _load(self, j, others, w):
        F = self._forest(j, others)
        key = (j, others)
        c = self.loaded.get(key)
        if c is None or c[0] is not w:
            c = (w, _leafweights(F[6], F[7], w, self.trees), self.bin[j][F[7]].astype(np.int32))
            self.loaded[key] = c
        return F, c

    def _density_after(self, Z, k, w, j, old):
        """Log density of sensor k after a change of sensor j."""
        F, c = self._load(k, None, w)
        if F[8] is None:
            return self.density(Z, k, w)
        return _update_densities(
            np.asarray(Z, np.float32).astype(np.float64),
            *F[:7],
            c[2],
            c[1],
            F[8],
            np.uint64(1 << int(j)),
            old[1],
            old[2],
            old[0],
            self.ker,
            self.off,
            self.back,
            self.background,
            self.sensor[k]
        )

    # ---- new site
    def _open(self, R, knots=None):
        m = len(R)
        self.R = R
        self.own = []
        for j in range(self.d):
            v = np.sort(R[:, j])
            u = (np.searchsorted(v, R[:, j], "left") + np.searchsorted(v, R[:, j], "right")) / 2 / m
            z = ndtri(np.clip(u, 0.5 / m, 1 - 0.5 / m))
            kn = np.unique(np.quantile(z, np.linspace(0, 1, (knots or self.knots) + 1), method="nearest"))
            o = np.argsort(z, kind="stable")
            ds = np.diff(kn)
            sg = np.clip(np.searchsorted(kn, z[o], "right") - 1, 0, max(len(kn) - 2, 0))
            fr = (z[o] - kn[sg]) / ds[sg] if len(ds) else np.zeros(m)
            rk = R[o[np.searchsorted(z[o], kn)], j]
            self.own.append(
                dict(z=z, knots=kn, order=o, seg=sg, frac=fr, ds=ds, raw=rk, home=self.score(rk, j))
            )
        self.can = np.array([self.sensor[j] and len(self.own[j]["knots"]) > 2 for j in range(self.d)])

    def _place(self, xk, j):
        q = self.own[j]
        x = np.empty(len(q["z"]))
        x[q["order"]] = xk[q["seg"]] + np.diff(xk)[q["seg"]] * q["frac"]
        return x

    def _slope(self, xk, j):
        q = self.own[j]
        return np.log(np.maximum(np.diff(xk) / q["ds"], 1e-2))[q["seg"]].sum()

    def _put(self, j, retuned, xk):
        return self._place(xk, j) if retuned else self.score(self.R[:, j], j)

    def _term(self, LP, z, xk, j):
        if self.can[j]:
            return _along(LP, z, LO, self.dx) + self._slope(xk, j)
        if self.sensor[j]:
            return _along(LP, z, LO, self.dx)
        return np.log(
            LP[np.arange(len(z)), self._bin(z)] * (1 - self.background) + self.background * 0.1
        ).sum()

    def _tune_one(self, LP, j):
        """Best curve of sensor j, its score and the score of the unchanged reading."""
        q = self.own[j]
        LPs = LP[q["order"]]
        if self.curve == "monotone":
            xk = self.grid[_best_curve(LPs, q["seg"], q["frac"], q["ds"], self.dx, 0.05, 20.0)]
            v = _along(LP, self._place(xk, j), LO, self.dx) + self._slope(xk, j)
        else:  # variant: quantile matching to the average density of the reference model
            H = np.exp(LP).mean(0)
            c = np.cumsum(H)
            c = (c - 0.5 * H) / c[-1]
            xk = np.interp(ndtr(q["knots"]), c, self.grid)
            xk = np.maximum.accumulate(xk + 1e-3 * np.arange(len(xk)))
            v = _along(LP, self._place(xk, j), LO, self.dx) + self._slope(xk, j)
        x0 = q["home"]
        v0 = _along(LP, self._place(x0, j), LO, self.dx) + self._slope(x0, j)
        return xk, v, v0

    # ---- search
    def _state(self, retuned, xk, w=None):
        Z = np.stack([self._put(j, retuned[j], xk[j]) for j in range(self.d)], 1)
        return dict(
            Z=Z, retuned=retuned.copy(), xk=list(xk), w=np.full(self.n, 1 / self.n) if w is None else w
        )

    def _evaluate(self, s):
        s["densities"] = [self.density(s["Z"], j, s["w"]) for j in range(self.d)]
        return self._value(s)

    def _value(self, s):
        s["LP"], s["L"] = [h[0] for h in s["densities"]], [h[1] for h in s["densities"]]
        s["T"] = np.array([self._term(s["LP"][j], s["Z"][:, j], s["xk"][j], j) for j in range(self.d)])
        s["J"] = s["T"].sum() - self.penalty * len(self.R) * s["retuned"].sum()
        return s

    def _with(self, s, j, xk, retuned):
        """Solution after a change of sensor j."""
        Z = s["Z"].copy()
        Z[:, j] = self._put(j, retuned, xk)
        x2 = list(s["xk"])
        x2[j] = xk
        m2 = s["retuned"].copy()
        m2[j] = retuned
        densities = [
            s["densities"][k] if k == j else self._density_after(Z, k, s["w"], j, s["densities"][k])
            for k in range(self.d)
        ]
        return self._value(dict(Z=Z, retuned=m2, xk=x2, w=s["w"], densities=densities))

    def _greedy(self, s, log=None):
        c = self.penalty * len(self.R)
        for step in range(3 * self.d):
            prop = []
            for j in np.where(self.can)[0]:
                xk, v, v0 = self._tune_one(s["LP"][j], j)
                now = s["T"][j] - c * s["retuned"][j]
                prop.append((v - c - now, j, xk, True))
                if s["retuned"][j]:
                    prop.append((v0 - now, j, self.own[j]["home"], False))
            prop.sort(key=lambda q: -q[0])
            best = None
            for g, j, xk, m in prop[:3]:  # first change that raises J
                if g < self.min_gain:
                    break
                t = self._with(s, j, xk, m)
                if t["J"] > s["J"] + self.min_gain:
                    best = (t, j)
                    break
            if best is None:
                break
            s = best[0]
            if log is not None:
                log.append(self._snapshot(s, best[1]))
        return s

    def _reweigh(self, s):
        if not self.reweight:
            return s
        a = np.mean(
            [
                _leaf_shares(s["L"][j], self._forest(j, None)[6], self._forest(j, None)[7], s["w"], self.n)
                for j in range(self.d)
            ],
            0,
        )
        s = dict(s)
        s["w"] = (1 - self.floor) * a / a.sum() + self.floor / self.n
        return self._evaluate(s)

    def _refit(self, s):
        """Compute the curves of all corrected sensors again."""
        if not s["retuned"].any():
            return s
        t = dict(Z=s["Z"].copy(), retuned=s["retuned"].copy(), xk=list(s["xk"]), w=s["w"])
        for _ in range(self.passes):
            for j in np.where(t["retuned"])[0]:
                xk, v, v0 = self._tune_one(self.density(t["Z"], j, t["w"])[0], j)
                t["xk"][j] = xk
                t["Z"][:, j] = self._place(xk, j)
        t = self._evaluate(t)
        return t if t["J"] > s["J"] else s

    def _sequential_step(self, trusted, w):
        """Sequential step: correct the sensors one after another, each with the sensors that are unchanged or corrected."""
        retuned = np.zeros(self.d, bool)
        xk = [q["home"] for q in self.own]
        s = self._state(retuned, xk, w)
        done = [j for j in range(self.d) if trusted[j] or not self.can[j]]
        todo = [j for j in range(self.d) if j not in done]
        C = np.abs(np.corrcoef(self.G.T))
        while todo:
            j = max(todo, key=lambda k: C[k, done].max() if done else 0.0)
            todo.remove(j)
            LP = self.density(s["Z"], j, w, tuple(sorted(done)))[0]
            xk, v, v0 = self._tune_one(LP, j)
            s["retuned"][j] = True
            s["xk"][j] = xk
            s["Z"][:, j] = self._place(xk, j)
            done.append(j)
        return self._evaluate(s)

    def _improve(self, s, log=None):
        for _ in range(self.rounds):
            J = s["J"]
            s = self._greedy(s, log)
            s = self._reweigh(s)
            s = self._refit(s)
            if abs(s["J"] - J) < 5:
                break
        return s

    def _snapshot(self, s, j=-1):
        gain = np.zeros(self.d)
        for k in np.where(self.can)[0]:
            _, v, v0 = self._tune_one(s["LP"][k], k)
            gain[k] = (v - (s["T"][k])) / len(self.R)
        return dict(retuned=s["retuned"].copy(), J=s["J"], gain=gain, changed=j)

    def tune(self, R, record=False, start_sets=None):
        """Corrected readings for the raw readings R of the new site."""
        R = np.asarray(R, float)
        i = np.random.RandomState(self.seed + 7).permutation(len(R))[: self.samples]
        self._open(R[i])
        d = self.d
        no = np.zeros(d, bool)
        sets = {"raw": no, "quantile": self.can.copy()}
        if start_sets:
            sets.update(start_sets)
        self.runs = {}
        self.log = {}
        for name in list(self.starts) + list(start_sets or {}):
            mv = sets[name]
            xk = [self.own[j]["knots"].copy() if mv[j] else self.own[j]["home"] for j in range(d)]
            log = [] if record else None
            s = self._evaluate(self._state(mv, xk))
            if record:
                log.append(self._snapshot(s))
            self.runs[name] = self._improve(s, log)
            self.log[name] = log
        if self.sequential:
            seen = set()
            for name in list(self.runs):
                s = self.runs[name]
                tr = ~s["retuned"]
                key = tuple(tr)
                if key in seen or not (tr & self.can).any() or not s["retuned"].any():
                    continue
                seen.add(key)
                self.runs["sequential from " + name] = self._improve(self._sequential_step(tr, s["w"]))
        self.start = max(self.runs, key=lambda k: self.runs[k]["J"])
        s = self.runs[self.start]
        if record:
            self.log["end"] = [self._snapshot(s)]
        if self.final_samples and s["retuned"].any():
            s = self._refine(s, R)
        self.best = s
        self.retuned, self.J, self.w = s["retuned"], s["J"], s["w"]
        return self.apply(R, s)

    def _refine(self, s, R):
        """Final fit of the curves with more samples and more knots."""
        g = {j: self.curve_of(j, s) for j in np.where(s["retuned"])[0]}
        i = np.random.RandomState(self.seed + 8).permutation(len(R))[: self.final_samples]
        self._open(R[i], self.final_knots)
        xk = [
            self.score(g[j](self.own[j]["raw"]), j) if j in g else self.own[j]["home"] for j in range(self.d)
        ]
        t = self._state(s["retuned"], xk, s["w"])
        for _ in range(self.passes):
            for j in g:
                xk, v, v0 = self._tune_one(self.density(t["Z"], j, t["w"])[0], j)
                t["xk"][j] = xk
                t["Z"][:, j] = self._place(xk, j)
        return self._evaluate(t)

    def apply(self, R, s=None):
        s = s or self.best
        O = np.array(R, float)
        for j in np.where(s["retuned"])[0]:
            O[:, j] = self.curve_of(j, s)(O[:, j])
        return O

    def curve_of(self, j, s=None):
        """Curve of sensor j as a function of the raw reading."""
        s = s or self.best
        if not s["retuned"][j]:
            return lambda x: x
        u, i = np.unique(self.R[:, j], return_index=True)
        h = self.unscore(self._place(s["xk"][j], j)[i], j)
        k = max(1, len(u) // 30)
        a0, a1 = (h[k] - h[0]) / (u[k] - u[0]), (h[-1] - h[-1 - k]) / (u[-1] - u[-1 - k])
        return lambda x: np.where(
            x < u[0],
            h[0] + a0 * (x - u[0]),
            np.where(x > u[-1], h[-1] + a1 * (x - u[-1]), np.interp(x, u, h)),
        )

    def gains(self):
        """Gain of the best curve of each sensor in nats per reading, with all other sensors at their final curves."""
        s = self.best
        e = np.zeros(self.d)
        for j in np.where(self.can)[0]:
            _, v, v0 = self._tune_one(s["LP"][j], j)
            e[j] = (v - v0) / len(self.R)
        return e


def learn_penalty(X, groups, seed=0, q=0.95, floor=0.10, **kw):
    """Learned penalty: q-quantile of the gains when each natural group of home samples acts as the new site."""
    X = np.asarray(X, float)
    G = []
    for g in np.unique(groups):
        T = Orchestra(seed=seed, **kw).fit(X[groups != g])
        T.tune(X[groups == g])
        G.append(T.gains()[T.can])
    return max(floor, float(np.quantile(np.concatenate(G), q)))
