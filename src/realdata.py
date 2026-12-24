"""Recordings from real sensors (UCI Machine Learning Repository)."""

import io
import re
import os
import zipfile
import numpy as np
import pandas as pd
from tables import fetch, UCI, ROOT

GASES = ["CO", "Ea", "Ey", "Me"]
GAS_NAMES = ["Carbon monoxide", "Ethanol", "Ethylene", "Methane"]


def twin_table():
    """Five gas sensor arrays with eight sensors (UCI 361): unit, gas, concentration, repeat, time and readings."""
    p = os.path.join(ROOT, "uci", "twin_1hz.npy")
    if not os.path.exists(p):
        z = zipfile.ZipFile(fetch(UCI.format(361, "twin+gas+sensor+arrays"), "uci/twin.zip", 1800))
        out = []
        for n in sorted(k for k in z.namelist() if k.endswith(".txt")):
            m = re.search(r"B(\d)_G(..)_F(\d+)_R(\d)", n)
            A = np.array(
                [[float(v) for v in l.split()] for l in z.read(n).split(b"\n")[::100] if len(l.split()) == 9]
            )
            out.append(
                np.column_stack(
                    [
                        np.full(len(A), int(m[1])),
                        np.full(len(A), GASES.index(m[2])),
                        np.full(len(A), int(m[3])),
                        np.full(len(A), int(m[4])),
                        A,
                    ]
                )
            )
        np.save(p, np.concatenate(out).astype(np.float32))
    A = np.load(p).astype(float)
    d = pd.DataFrame(A, columns=["unit", "gas", "conc", "rep", "t"] + [f"s{i}" for i in range(1, 9)])
    return d[(d.t >= 60) & (d.t < 200) & (d.t % 5 < 1)].reset_index(drop=True)


def drift_batches():
    """Gas sensors over 36 months in ten batches (UCI 270), with the steady-state response of each sensor."""
    z = zipfile.ZipFile(
        fetch(UCI.format(270, "gas+sensor+array+drift+dataset+at+different+concentrations"), "uci/gas270.zip")
    )
    out = []
    for b in range(1, 11):
        for l in z.read(f"batch{b}.dat").decode().splitlines():
            q = l.split()
            g, c = q[0].split(";")
            v = np.array([float(k.split(":")[1]) for k in q[1:]])
            out.append(np.r_[b, int(g) - 1, float(c), v])
    A = np.array(out)
    return pd.DataFrame(A[:, :3], columns=["batch", "gas", "conc"]), A[:, 3::8], A[:, 3:]


def air_quality():
    """Street monitor next to a reference station (UCI 360)."""
    z = zipfile.ZipFile(fetch(UCI.format(360, "air+quality"), "uci/airq.zip"))
    d = (
        pd.read_csv(io.BytesIO(z.read("AirQualityUCI.csv")), sep=";", decimal=",")
        .iloc[:, :15]
        .dropna(how="all")
    )
    d["time"] = pd.to_datetime(d.Date + " " + d.Time, format="%d/%m/%Y %H.%M.%S")
    s = [c for c in d if c.startswith("PT08")] + ["T", "RH", "AH"]
    d = d.replace(-200, np.nan)
    return d, s


def beijing():
    """Hourly air quality and weather at 12 stations in Beijing, 2013 to 2017 (UCI 501)."""
    z = zipfile.ZipFile(fetch(UCI.format(501, "beijing+multi+site+air+quality+data"), "uci/beijing.zip"))
    z = zipfile.ZipFile(io.BytesIO(z.read("PRSA2017_Data_20130301-20170228.zip")))
    d = pd.concat([pd.read_csv(io.BytesIO(z.read(n))) for n in z.namelist() if n.endswith(".csv")])
    f = ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "WSPM"]
    return d.dropna(subset=f + ["PM2.5"]).reset_index(drop=True), f


def turbine():
    z = zipfile.ZipFile(fetch(UCI.format(551, "gas+turbine+co+and+nox+emission+data+set"), "uci/turbine.zip"))
    d = pd.concat(
        [pd.read_csv(io.BytesIO(z.read(f"gt_{y}.csv"))).assign(year=y) for y in range(2011, 2016)]
    ).reset_index(drop=True)
    return d, ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP"]


def temperature():
    z = zipfile.ZipFile(
        fetch(
            UCI.format(514, "bias+correction+of+numerical+prediction+model+temperature+forecast"),
            "uci/bias.zip",
        )
    )
    d = pd.read_csv(io.BytesIO(z.read("Bias_correction_ucl.csv"))).dropna().reset_index(drop=True)
    d["year"] = pd.to_datetime(d.Date).dt.year
    return d, [
        c
        for c in d.columns
        if c not in ("station", "Date", "year", "Next_Tmax", "Next_Tmin", "lat", "lon", "DEM", "Slope")
    ]


def parkinsons():
    z = zipfile.ZipFile(fetch(UCI.format(189, "parkinsons+telemonitoring"), "uci/parkinsons.zip"))
    d = pd.read_csv(io.BytesIO(z.read("parkinsons_updrs.data")))
    return d, [c for c in d.columns if c not in ("subject#", "motor_UPDRS", "total_UPDRS", "test_time")]
