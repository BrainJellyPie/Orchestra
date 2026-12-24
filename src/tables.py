"""Public data sets for regression. Files are downloaded once into ORCHESTRA_DATA (default: ./data)."""

import os
import io
import time
import zipfile
import urllib.request
import urllib.error
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
ROOT = os.environ.get(
    "ORCHESTRA_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
)
PMLB = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{0}/{0}.tsv.gz"
TB = "https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/main/reg_num/{0}.csv"
UCI = "https://archive.ics.uci.edu/static/public/{0}/{1}.zip"


def fetch(url, rel, timeout=300):
    p = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        for wait in (5, 15, 45, 90, 0):
            try:
                d = urllib.request.urlopen(
                    urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=timeout
                ).read()
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or not wait:
                    raise
                time.sleep(wait)
        open(p, "wb").write(d)
    return p


def _pmlb(name):
    d = pd.read_csv(fetch(PMLB.format(name), f"pmlb/{name}.tsv.gz"), sep="\t", compression="gzip")
    return d.drop(columns="target"), d.target


def _tb(name):
    d = pd.read_csv(fetch(TB.format(name), f"tabbench/reg_num_{name}.csv"))
    return d.iloc[:, :-1], d.iloc[:, -1]


def _uci(num, slug, short, member, reader):
    z = zipfile.ZipFile(fetch(UCI.format(num, slug), f"uci/{short}.zip"))
    n = [k for k in z.namelist() if member in k and "MACOSX" not in k][0]
    return reader(io.BytesIO(z.read(n)))


def _ccpp():
    d = _uci(294, "combined+cycle+power+plant", "ccpp", "Folds5x2_pp.xlsx", pd.read_excel)
    return d[["AT", "V", "AP", "RH"]], d["PE"]


def _turbine():
    z = zipfile.ZipFile(fetch(UCI.format(551, "gas+turbine+co+and+nox+emission+data+set"), "uci/turbine.zip"))
    d = pd.concat([pd.read_csv(io.BytesIO(z.read(f"gt_{y}.csv"))) for y in range(2011, 2016)])
    return d.drop(columns=["CO", "NOX"]), d["NOX"]


def _appliances():
    d = _uci(374, "appliances+energy+prediction", "appliances", ".csv", pd.read_csv)
    return d.drop(columns=["date", "Appliances", "lights", "rv1", "rv2"]), d["Appliances"]


def _airfoil():
    d = _uci(291, "airfoil+self+noise", "airfoil", ".dat", lambda b: pd.read_csv(b, sep="\t", header=None))
    return d.iloc[:, :5], d.iloc[:, 5]


def _concrete():
    d = _uci(165, "concrete+compressive+strength", "concrete", ".xls", pd.read_excel)
    return d.iloc[:, :8], d.iloc[:, 8]


def _naval():
    d = _uci(
        316,
        "condition+based+maintenance+of+naval+propulsion+plants",
        "naval",
        "data.txt",
        lambda b: pd.read_csv(b, sep=r"\s+", header=None),
    )
    return d.iloc[:, :16], d.iloc[:, 16]


def _protein():
    d = _uci(265, "physicochemical+properties+of+protein+tertiary+structure", "protein", ".csv", pd.read_csv)
    return d.iloc[:, 1:], d.iloc[:, 0]


def _biastemp():
    d = _uci(
        514, "bias+correction+of+numerical+prediction+model+temperature+forecast", "bias", ".csv", pd.read_csv
    ).dropna()
    return d.drop(columns=["station", "Date", "Next_Tmax", "Next_Tmin"]), d["Next_Tmax"]


def _parkinsons():
    d = _uci(189, "parkinsons+telemonitoring", "parkinsons", ".data", pd.read_csv)
    return d.drop(columns=["subject#", "motor_UPDRS", "total_UPDRS"]), d["total_UPDRS"]


def _grid():
    d = _uci(471, "electrical+grid+stability+simulated+data", "grid", ".csv", pd.read_csv)
    return d.iloc[:, :12], d["stab"]


def _sml():
    z = zipfile.ZipFile(fetch(UCI.format(274, "sml2010"), "uci/sml.zip"))
    A = []
    for n in z.namelist():
        t = z.read(n).decode().splitlines()
        A.append(pd.DataFrame([l.split()[2:] for l in t[1:] if l.strip()]).astype(float))
    d = pd.concat(A)
    return d.drop(columns=[0]), d[0]  # target: indoor temperature of the dining room


def _kin8nm():
    b = io.StringIO(
        open(
            fetch("https://api.openml.org/data/v1/download/3626/kin8nm.arff", "openml/kin8nm.arff"),
            encoding="utf-8",
            errors="ignore",
        ).read()
    )
    r = [l for l in b.read().splitlines()]
    k = [i for i, l in enumerate(r) if l.strip().lower() == "@data"][0]
    d = pd.DataFrame(
        [list(map(float, l.split(","))) for l in r[k + 1 :] if l.strip() and not l.startswith("%")]
    )
    return d.iloc[:, :-1], d.iloc[:, -1]


TUNING = ["537_houses", "225_puma8NH", "218_house_8L", "503_wind", "227_cpu_small", "344_mv"]
DESIGN = [
    "cpu_act",
    "elevators",
    "wine_quality",
    "houses",
    "house_16H",
    "diamonds",
    "Brazilian_houses",
    "house_sales",
    "sulfur",
    "MiamiHousing2016",
    "abalone",
    "Bike_Sharing_Demand",
]
SPECIAL = dict(
    power_plant=_ccpp,
    gas_turbine=_turbine,
    appliances=_appliances,
    airfoil=_airfoil,
    concrete=_concrete,
    naval=_naval,
    protein=_protein,
    temperature_bias=_biastemp,
    parkinsons=_parkinsons,
    grid_stability=_grid,
    smart_home=_sml,
    kin8nm=_kin8nm,
)
HELD_OUT = list(SPECIAL) + ["pol", "nyc-taxi-green-dec-2016"]
ALL = DESIGN + HELD_OUT


def table(name):
    X, y = SPECIAL[name]() if name in SPECIAL else _pmlb(name) if name in TUNING else _tb(name)
    X = X.apply(
        lambda c: (
            pd.factorize(c)[0] if c.dtype == object or str(c.dtype) in ("str", "string", "category") else c
        )
    )
    return X.values.astype(float), np.asarray(y, float), [str(c) for c in X.columns]


def split(name, seed, ntr=1500, nte=2500):
    """Home samples with standardized outcome, and the remaining samples for the new site."""
    X, y, cols = table(name)
    r = np.random.RandomState(seed)
    i = r.permutation(len(y))[: ntr + nte]
    X, y = X[i], y[i]
    if y.min() > 0 and pd.Series(y).skew() > 1:
        y = np.log(y)
    a, b, c, d = train_test_split(
        X,
        y,
        train_size=min(ntr, int((0.7 if len(X) >= 4000 or name in TUNING + DESIGN else 0.5) * len(y))),
        random_state=seed,
    )
    k = a.std(0) > 0
    m, s = c.mean(), c.std()
    return a[:, k], (c - m) / s, b[:, k], (d - m) / s, [n for n, q in zip(cols, k) if q]
