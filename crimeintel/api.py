"""FastAPI: POST /analyze with CSV text -> findings, forecast check, anomalies, state clusters, brief."""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import analyze, brief, forecast

app = FastAPI(title="Crime Analytics API", version="2.0.0")
briefer = brief.Briefer()


class Req(BaseModel):
    csv: str = Field(min_length=20, max_length=8_000_000)
    clusters: int = Field(4, ge=2, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "llm": briefer.llm.model if briefer.llm else None}


@app.post("/analyze")
def analyze_ep(req: Req):
    try:
        df = brief.from_csv_text(req.csv)
    except Exception as exc:
        raise HTTPException(422, f"could not read CSV: {exc}") from exc
    if df["YEAR"].nunique() < 2:
        raise HTTPException(422, "need at least two years of data")
    b = brief.build(df)
    nxt = forecast.next_year(df).sort_values("forecast", ascending=False).head(10)
    return {**b, "next_year_top10": nxt.round(0).to_dict("records"),
            "clusters": analyze.cluster_states(df, req.clusters).to_dict("records"), "brief": briefer.write(b)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("crimeintel.api:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
