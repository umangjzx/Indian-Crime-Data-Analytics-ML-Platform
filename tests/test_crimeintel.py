import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from crimeintel import analyze, brief, data, forecast
from crimeintel.llm import LLMConfig


def ncrb(states=8, districts=12, years=range(2001, 2013), seed=0, with_total_rows=True):
    """Synthetic NCRB-like table: district size x state trend x noise, several crime types."""
    r = np.random.default_rng(seed)
    rows = []
    for s in range(states):
        trend = r.normal(0.02, 0.03)
        for d in range(districts):
            size = r.lognormal(5, 0.8)
            for i, y in enumerate(years):
                base = size * np.exp(trend * i) * r.lognormal(0, 0.08)
                rows.append({"STATE/UT": f"STATE {s}", "DISTRICT": f"D{s}-{d}", "YEAR": y,
                             "MURDER": r.poisson(base * 0.01), "THEFT": r.poisson(base * 0.5 * (1 + s / 10)),
                             "RIOTS": r.poisson(base * 0.03), "CHEATING": r.poisson(base * 0.1 * (2 if s % 2 else 1))})
    df = pd.DataFrame(rows)
    if with_total_rows:
        tot = df.groupby(["STATE/UT", "YEAR"], as_index=False).sum(numeric_only=True)
        tot["DISTRICT"] = "TOTAL"
        df = pd.concat([df, tot[df.columns]])
    return df


def test_clean_drops_total_rows_and_recomputes_total_from_crimes_only():
    raw = ncrb(2, 3, range(2001, 2004))
    out = data.clean(raw)
    assert not out["DISTRICT"].str.contains("TOTAL").any()
    assert (out["TOTAL"] == out[data.crime_columns(out)].sum(axis=1)).all()


def test_clean_uses_existing_total_column_and_collapses_duplicates():
    raw = ncrb(1, 2, range(2001, 2003), with_total_rows=False)
    raw["TOTAL IPC"] = 123
    out = data.clean(pd.concat([raw, raw.iloc[:1]]))
    assert out["TOTAL"].iloc[0] == 123 or out["TOTAL"].iloc[0] == 246   # duplicate row collapsed by sum into one row
    assert len(out) == len(raw)
    assert "TOTAL IPC" not in out.columns and data.crime_columns(out) == ["MURDER", "THEFT", "RIOTS", "CHEATING"]


def test_missing_columns_error():
    with pytest.raises(ValueError):
        data.clean(pd.DataFrame({"YEAR": [2001]}))


def test_panel_uses_only_earlier_years():
    df = data.clean(ncrb(2, 3, range(2001, 2008)))
    p = forecast.panel(df)
    row = p[(p["DISTRICT"] == "D0-0") & (p["YEAR"] == 2005)].iloc[0]
    prev = df[(df["DISTRICT"] == "D0-0") & (df["YEAR"] == 2004)]["TOTAL"].iloc[0]
    assert row["lag1"] == prev and row["target"] == df[(df["DISTRICT"] == "D0-0") & (df["YEAR"] == 2005)]["TOTAL"].iloc[0]


def test_gap_year_is_not_called_last_year():
    df = data.clean(ncrb(1, 2, [2001, 2002, 2004, 2005]))
    p = forecast.panel(df)
    assert not ((p["YEAR"] == 2004)).any()       # 2003 missing: 2004 has no valid lag1


def test_rolling_origin_reports_baselines():
    ev = forecast.rolling_origin(data.clean(ncrb(10, 15)))
    assert ev["valid"] and len(ev["folds"]) >= 5
    assert ev["mape_last_year"] > 0 and ev["mape_model"] < 40
    assert isinstance(ev["beats_baselines"], bool)


def test_needs_enough_years():
    assert forecast.rolling_origin(data.clean(ncrb(3, 5, [2001, 2002])))["valid"] is False


def test_anomaly_detected_and_small_base_ignored():
    df = data.clean(ncrb(10, 15, range(2001, 2008)))
    idx = (df["DISTRICT"] == "D2-3") & (df["YEAR"] == 2007)
    df.loc[idx, "TOTAL"] *= 4
    small = (df["DISTRICT"] == "D4-4")
    df.loc[small & (df["YEAR"] == 2006), "TOTAL"] = 5
    df.loc[small & (df["YEAR"] == 2007), "TOTAL"] = 50
    a = analyze.yoy_anomalies(df)
    assert "D2-3" in set(a["DISTRICT"]) and "D4-4" not in set(a["DISTRICT"])


def test_clusters_by_mix_not_size():
    df = data.clean(ncrb(8, 6, range(2001, 2004)))
    big = df["STATE/UT"] == "STATE 0"
    df.loc[big, data.crime_columns(df)] *= 100                     # same mix, 100x the volume
    c = analyze.cluster_states(df, 2)
    assert set(c.columns) == {"STATE/UT", "cluster", "top_crimes"} and len(c) == 8
    # STATE 0 (x100 volume) must not be isolated purely by size: it shares a cluster with similar-mix states
    assert (c["cluster"] == c.loc[c["STATE/UT"] == "STATE 0", "cluster"].iloc[0]).sum() > 1


def test_briefer_llm_must_keep_numbers():
    df = data.clean(ncrb(6, 10, range(2001, 2008)))
    b = brief.build(df)
    bad = brief.Briefer(LLMConfig("http://x", "m"), chat_fn=lambda *a: {"content": '{"text": "Crime is up 999%."}'}).write(b)
    assert bad["mode"] == "rules" and "counts, not rates" in bad["caveat"]
    ok = brief.Briefer(LLMConfig("http://x", "m"), chat_fn=lambda *a: {"content": '{"text": "%s"}' % brief.rule_text(b).replace('"', "'")}).write(b)
    assert ok["mode"] == "llm:m"


def test_api():
    from crimeintel.api import app
    c = TestClient(app)
    buf = io.StringIO()
    ncrb(6, 10, range(2001, 2009)).to_csv(buf, index=False)
    r = c.post("/analyze", json={"csv": buf.getvalue(), "clusters": 3})
    j = r.json()
    assert r.status_code == 200 and j["year"] == 2008 and j["next_year_top10"] and j["clusters"] and j["brief"]["text"]
    assert c.post("/analyze", json={"csv": "a,b\n" + "1,2\n" * 20}).status_code == 422
    assert c.post("/analyze", json={"csv": "STATE/UT,DISTRICT,YEAR,X\nA,B,2001,1\nA,B,2001,2\nA,C,2001,3\n"}).status_code == 422
