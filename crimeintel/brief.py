"""Analyst brief. Findings are computed; an optional LLM may reword but must keep every number and add none."""
from __future__ import annotations

import io
import json
import re
from typing import Callable

import pandas as pd

from . import analyze, data, forecast
from .llm import LLMConfig, chat as http_chat

SYSTEM = ("Rewrite this crime-statistics summary for a policy analyst in 3-4 sentences. Keep every number and place name "
          "exactly, add none, and make no causal claims or predictions about individuals or communities. "
          'Reply with JSON {"text": str}.')
CAVEAT = ("Reported counts reflect reporting and registration practices as well as crime; no population data is used, so figures "
          "are counts, not rates.")


def build(df: pd.DataFrame) -> dict:
    ev = forecast.rolling_origin(df)
    an = analyze.yoy_anomalies(df)
    year = int(df["YEAR"].max())
    top_states = df[df["YEAR"] == year].groupby("STATE/UT")["TOTAL"].sum().nlargest(3)
    return {
        "year": year, "districts": int(df[["STATE/UT", "DISTRICT"]].drop_duplicates().shape[0]),
        "top_states": [{"state": s, "total": int(v)} for s, v in top_states.items()],
        "anomalies": [{"state": r["STATE/UT"], "district": r["DISTRICT"], "change_pct": round(float(r["change_pct"]), 1),
                       "robust_z": round(float(r["robust_z"]), 1)} for _, r in an.head(5).iterrows()],
        "forecast_eval": ev, "caveat": CAVEAT,
    }


def rule_text(b: dict) -> str:
    ts = ", ".join(f"{t['state']} ({t['total']:,})" for t in b["top_states"])
    t = f"In {b['year']}, the highest reported totals were {ts}."
    if b["anomalies"]:
        a = "; ".join(f"{x['district']}, {x['state']} ({x['change_pct']:+.0f}%)" for x in b["anomalies"][:3])
        t += f" Unusual year-on-year changes: {a}."
    ev = b["forecast_eval"]
    if ev.get("valid"):
        t += (f" Forecast check: rolling-origin error {ev['mape_model']:.1f}% vs {min(ev['mape_last_year'], ev['mape_mean3']):.1f}% for the best "
              f"naive baseline ({'model adds value' if ev['beats_baselines'] else 'no improvement over naive'}).")
    return t


def _nums(s: str) -> set[str]:
    return set(re.findall(r"\d[\d,]*\.?\d*", s))


class Briefer:
    def __init__(self, llm: LLMConfig | None = None, chat_fn: Callable = http_chat):
        self.llm = llm if llm is not None else LLMConfig.from_env()
        self.chat_fn = chat_fn

    def write(self, b: dict) -> dict:
        text, mode = rule_text(b), "rules"
        if self.llm:
            try:
                msg = self.chat_fn(self.llm, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], None)
                raw = (msg.get("content") or "").strip()
                if raw.startswith("```"):
                    raw = raw.strip("`").removeprefix("json").strip()
                cand = str(json.loads(raw)["text"]).strip()[:1000]
                if _nums(cand) == _nums(text):
                    text, mode = cand, f"llm:{self.llm.model}"
            except Exception:
                pass
        return {"text": text, "mode": mode, "caveat": CAVEAT}


def from_csv_text(text: str) -> pd.DataFrame:
    return data.clean(pd.read_csv(io.StringIO(text)))
