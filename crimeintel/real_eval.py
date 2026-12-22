"""Rolling-origin forecast check on the real NCRB state series (2014-2023): does the model beat 'same as last year'?"""
from __future__ import annotations

import json
from pathlib import Path

from . import forecast, ncrb

OUT = Path(__file__).resolve().parents[1] / "results" / "real_state_forecast.json"
DISTORTED = (2020, 2021, 2022)  # years touched by the 2020 spike (and the rebound after it), see README


def run() -> dict:
    df = ncrb.load_snapshot()
    res = forecast.rolling_origin(df)
    folds = res["folds"]

    def avg(rows, k):
        return round(sum(r[k] for r in rows) / len(rows), 2)

    calm = [r for r in folds if r["year"] not in DISTORTED]
    piv = df.pivot(index="STATE/UT", columns="YEAR", values="TOTAL")
    jump = (piv[2020] / piv[2019]).sort_values(ascending=False)
    return {
        "source": "data.gov.in NCRB state-wise IPC crimes, 2014-2023", "states": int(piv.shape[0]), "years": [int(y) for y in piv.columns],
        "folds": [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()} for r in folds],
        "all_folds": {m: avg(folds, m) for m in ("model", "last_year", "mean3")},
        "calm_years_only": {"years": [r["year"] for r in calm], **{m: avg(calm, m) for m in ("model", "last_year", "mean3")}},
        "model_beats_last_year_all_folds": avg(folds, "model") < avg(folds, "last_year"),
        "ratio_2020_over_2019": {"median_state": round(float(jump.median()), 2), "largest": {k: round(float(v), 2) for k, v in jump.head(4).items()}},
        "tamil_nadu": {int(y): int(v) for y, v in piv.loc["TAMIL NADU"].items()},
    }


if __name__ == "__main__":
    r = run()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: r[k] for k in ("all_folds", "calm_years_only", "model_beats_last_year_all_folds", "ratio_2020_over_2019")}, indent=2))
