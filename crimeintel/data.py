"""Load an NCRB-style district-wise IPC table (STATE/UT, DISTRICT, YEAR, <crime columns>, optional TOTAL IPC).

Cleaning that the dashboard did not do:
  * rows that are themselves totals ("TOTAL", "ZZ TOTAL", "ALL INDIA") are removed, or they double-count every state;
  * TOTAL is recomputed from the crime-type columns only when the file has none, and never from aggregate columns;
  * duplicate (state, district, year) rows are collapsed.
"""
from __future__ import annotations

import re

import pandas as pd

ID_COLS = ["STATE/UT", "DISTRICT", "YEAR"]
TOTAL_NAMES = {"TOTAL IPC", "TOTAL_IPC", "TOTAL"}
AGG_ROW = re.compile(r"(^|\s)(zz\s*)?(total|all india|grand total)(\s|$)", re.I)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in ID_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df["STATE/UT"] = df["STATE/UT"].astype(str).str.strip().str.upper()
    df["DISTRICT"] = df["DISTRICT"].astype(str).str.strip().str.upper()
    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
    df = df.dropna(subset=["YEAR"])
    df["YEAR"] = df["YEAR"].astype(int)
    df = df[~df["DISTRICT"].str.contains(AGG_ROW) & ~df["STATE/UT"].str.contains(AGG_ROW)]
    crime = [c for c in df.columns if c not in ID_COLS and c.upper().replace(" ", "_") not in {"TOTAL_IPC", "TOTAL"}]
    for c in crime + [c for c in df.columns if c.upper() in TOTAL_NAMES]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.groupby(ID_COLS, as_index=False).sum(numeric_only=True)
    total_col = next((c for c in df.columns if c.upper() in TOTAL_NAMES), None)
    if total_col is None:
        df["TOTAL"] = df[crime].sum(axis=1)
    else:
        df = df.rename(columns={total_col: "TOTAL"})
    return df


def crime_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLS + ["TOTAL"]]


def load_csv(path: str) -> pd.DataFrame:
    return clean(pd.read_csv(path))
