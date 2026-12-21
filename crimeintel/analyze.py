"""Anomaly flags and size-independent clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .data import crime_columns


def yoy_anomalies(df: pd.DataFrame, year: int | None = None, z: float = 3.5, min_base: int = 50) -> pd.DataFrame:
    """Districts whose year-on-year change is extreme vs the robust (median/MAD) spread of ALL districts that year.
    Small bases (< min_base cases) are skipped: +100% on 5 cases is noise, not news."""
    year = year or int(df["YEAR"].max())
    cur = df[df["YEAR"] == year][["STATE/UT", "DISTRICT", "TOTAL"]]
    prev = df[df["YEAR"] == year - 1][["STATE/UT", "DISTRICT", "TOTAL"]].rename(columns={"TOTAL": "PREV"})
    m = cur.merge(prev, on=["STATE/UT", "DISTRICT"])
    m = m[m["PREV"] >= min_base].copy()
    if len(m) < 20:
        return m.iloc[0:0].assign(change_pct=[], robust_z=[])
    chg = np.log(m["TOTAL"].clip(lower=1) / m["PREV"])
    med = chg.median()
    mad = (chg - med).abs().median() * 1.4826 or 1e-9
    m["change_pct"] = (np.exp(chg) - 1) * 100
    m["robust_z"] = (chg - med) / mad
    return m[m["robust_z"].abs() >= z].sort_values("robust_z", key=abs, ascending=False).reset_index(drop=True)


def cluster_states(df: pd.DataFrame, k: int = 4, year: int | None = None) -> pd.DataFrame:
    """Cluster states by crime MIX (each crime's share of the state's total), so big states don't just cluster with big states."""
    cols = crime_columns(df)
    d = df if year is None else df[df["YEAR"] == year]
    s = d.groupby("STATE/UT")[cols].sum()
    s = s[s.sum(axis=1) > 0]
    share = s.div(s.sum(axis=1), axis=0)
    k = max(2, min(k, len(share) - 1))
    lab = KMeans(k, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(share))
    out = pd.DataFrame({"STATE/UT": share.index, "cluster": lab})
    out["top_crimes"] = [", ".join(share.loc[s_].nlargest(3).index) for s_ in out["STATE/UT"]]
    return out
