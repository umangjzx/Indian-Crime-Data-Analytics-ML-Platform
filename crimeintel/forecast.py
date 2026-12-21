"""Next-year district totals from PAST years only, evaluated by rolling-origin (train on years < Y, test on year Y)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["lag1", "lag2", "lag3", "growth1", "mean3", "n_years"]


def panel(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (state, district, year) with features from earlier years and `target` = that year's TOTAL (log1p scale)."""
    d = df[["STATE/UT", "DISTRICT", "YEAR", "TOTAL"]].sort_values(["STATE/UT", "DISTRICT", "YEAR"]).copy()
    g = d.groupby(["STATE/UT", "DISTRICT"])["TOTAL"]
    ok_gap = d.groupby(["STATE/UT", "DISTRICT"])["YEAR"].diff() == 1          # only consecutive years count as "last year"
    d["lag1"] = g.shift(1).where(ok_gap)
    d["lag2"] = g.shift(2)
    d["lag3"] = g.shift(3)
    d["growth1"] = np.log1p(d["lag1"]) - np.log1p(d["lag2"])
    d["mean3"] = d[["lag1", "lag2", "lag3"]].mean(axis=1)
    d["n_years"] = g.cumcount()
    d["target"] = d["TOTAL"]
    return d.dropna(subset=["lag1"])


def _fit(train: pd.DataFrame) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.06, max_iter=150, l2_regularization=2.0, random_state=0).fit(
        train[FEATURES], np.log1p(train["target"]) - np.log1p(train["lag1"]))   # learn the change vs last year


def predict(m, X: pd.DataFrame) -> np.ndarray:
    return np.expm1(np.log1p(X["lag1"]) + m.predict(X[FEATURES])).clip(lower=0).to_numpy()


def mape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    k = y > 0
    return float(np.mean(np.abs(y[k] - p[k]) / y[k]) * 100) if k.any() else float("nan")


def rolling_origin(df: pd.DataFrame, min_train_years: int = 3) -> dict:
    p = panel(df)
    years = sorted(p["YEAR"].unique())
    rows = []
    for y in years[min_train_years:]:
        tr, te = p[p["YEAR"] < y], p[p["YEAR"] == y]
        if len(tr) < 50 or len(te) < 10:
            continue
        m = _fit(tr)
        rows.append({"year": int(y), "n": int(len(te)), "model": mape(te["target"], predict(m, te)),
                     "last_year": mape(te["target"], te["lag1"]), "mean3": mape(te["target"], te["mean3"].fillna(te["lag1"]))})
    if not rows:
        return {"valid": False, "reason": "need more years of data"}
    r = pd.DataFrame(rows)
    out = {"valid": True, "folds": rows, "mape_model": float(r["model"].mean()), "mape_last_year": float(r["last_year"].mean()),
           "mape_mean3": float(r["mean3"].mean())}
    best = min(out["mape_last_year"], out["mape_mean3"])
    out["beats_baselines"] = bool(out["mape_model"] < best)
    out["improvement_vs_best_baseline_pct"] = round(100 * (1 - out["mape_model"] / best), 1)
    return out


def next_year(df: pd.DataFrame) -> pd.DataFrame:
    """Forecast for (max year + 1) for districts that have the latest year."""
    p = panel(df)
    m = _fit(p)
    last = df["YEAR"].max()
    cur = df[df["YEAR"] == last][["STATE/UT", "DISTRICT", "TOTAL"]].copy()
    hist = df.sort_values("YEAR").groupby(["STATE/UT", "DISTRICT"])["TOTAL"].apply(list)
    rows = []
    for _, r in cur.iterrows():
        h = hist[(r["STATE/UT"], r["DISTRICT"])]
        l = lambda k: h[-k] if len(h) >= k else np.nan
        x = pd.DataFrame([{"lag1": l(1), "lag2": l(2), "lag3": l(3), "growth1": np.log1p(l(1)) - np.log1p(l(2)),
                           "mean3": np.nanmean([l(1), l(2), l(3)]), "n_years": len(h)}])
        rows.append({"STATE/UT": r["STATE/UT"], "DISTRICT": r["DISTRICT"], "last_year_total": float(l(1)), "forecast": float(predict(m, x)[0])})
    return pd.DataFrame(rows)
