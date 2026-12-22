"""Official NCRB state-wise IPC crime totals, 2014-2023, from data.gov.in ("Crime in India" tables).

State-level yearly totals, not district records. They are real, so they test the forecast on a genuine series (the earlier
checks used synthetic data). A committed snapshot (data/ncrb_state_ipc.csv) keeps tests offline; refresh with
`python -m crimeintel.ncrb refresh` (needs DATA_GOV_IN_API_KEY in the environment or .env).

Normalisation that matters:
  * state names differ between editions ("A & N Islands", "Andaman and Nicobar Islands"), so they are mapped to one name;
  * aggregate rows ("Total State(s)", "Total All India") are dropped;
  * Jammu & Kashmir / Ladakh and Dadra & Nagar Haveli / Daman & Diu were reorganised in 2019-20, which breaks their series,
    so they are excluded rather than patched.
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data" / "ncrb_state_ipc.csv"
API = "https://api.data.gov.in/resource/{rid}"
USER_AGENT = "Mozilla/5.0 (compatible; crimeintel/2.0)"  # data.gov.in stalls the default python-requests agent
UNIT = "STATE TOTAL"

# (resource id, years taken from this table). Later tables win where editions overlap (2 cells differ by 1 and 104 cases).
TABLES = [
    ("5fc77683-bbda-4fb8-834a-fd7f96df5015", (2014, 2015, 2016)),
    ("3cb4c6bd-9a23-4c56-ad14-d9d53246bc5e", (2017,)),
    ("02f6a785-8d84-4198-a16b-06be32ab82c6", (2018,)),
    ("ff6dfc35-7e0a-4bde-8f61-a992197904c0", (2019, 2020, 2021)),
    ("15150682-a9ed-475d-b0e3-67b292e90d22", (2022,)),
]
HEAD_2023 = "93550bf5-cc46-412c-beb3-d2e677bdb0a5"  # crime-head-wise 2023; the total column is "total cognizable IPC crimes (I)"

EXCLUDED = {"JAMMU & KASHMIR", "LADAKH", "DADRA & NAGAR HAVELI", "DAMAN & DIU", "DADRA & NAGAR HAVELI & DAMAN & DIU"}
ALIASES = {"A & N ISLAND": "ANDAMAN & NICOBAR ISLANDS", "A & N ISLANDS": "ANDAMAN & NICOBAR ISLANDS", "A&N ISLANDS": "ANDAMAN & NICOBAR ISLANDS",
           "D & N HAVELI": "DADRA & NAGAR HAVELI", "D&N HAVELI": "DADRA & NAGAR HAVELI"}


class NcrbDataError(RuntimeError):
    pass


def canon(name: str) -> str:
    n = re.sub(r"\s+", " ", str(name).replace("&amp;", "&")).strip().upper().replace(" AND ", " & ")
    return ALIASES.get(n, n)


def is_aggregate(name: str) -> bool:
    return bool(re.match(r"^\s*(total|na$)", str(name), re.I)) or "ALL INDIA" in str(name).upper()


def fetch(rid: str, key: str, session=requests, tries: int = 4, pause: float = 4.0) -> dict:
    last = "unknown"
    for attempt in range(tries):
        try:
            r = session.get(API.format(rid=rid), params={"api-key": key, "format": "json", "limit": 1000}, headers={"User-Agent": USER_AGENT}, timeout=120)
        except requests.RequestException as exc:
            last = type(exc).__name__
        else:
            if r.status_code == 200:
                try:
                    body = r.json()
                except ValueError as exc:
                    raise NcrbDataError("data.gov.in returned something that is not JSON") from exc
                if not isinstance(body.get("records"), list) or not body["records"]:
                    raise NcrbDataError(f"resource {rid} has no records")
                return body
            if r.status_code < 500 and r.status_code != 429:
                raise NcrbDataError(f"data.gov.in returned HTTP {r.status_code} for resource {rid}")
            last = f"HTTP {r.status_code}"
        if attempt < tries - 1:
            time.sleep(pause * (attempt + 1))
    raise NcrbDataError(f"data.gov.in did not answer for resource {rid} after {tries} tries ({last})")


def _count(v) -> int | None:
    s = str(v).replace(",", "").strip()
    return int(float(s)) if re.fullmatch(r"\d+(\.0+)?", s) else None


def _state_field(rec: dict) -> str:
    f = next((k for k in rec if k.startswith("state_ut")), None)
    if f is None:
        raise NcrbDataError("no state column: the portal may have changed this table")
    return f


def parse_years(records: list[dict], years: tuple[int, ...]) -> pd.DataFrame:
    """Long frame (STATE/UT, YEAR, TOTAL) for the requested years of a table that has one column per year."""
    sf = _state_field(records[0])
    cols = {}
    for y in years:
        c = next((k for k in records[0] if re.fullmatch(rf"(year___)?_?{y}(_col_\d+_)?", k)), None)
        if c is None:
            raise NcrbDataError(f"column for {y} is missing")
        cols[y] = c
    rows = [{"STATE/UT": canon(r[sf]), "YEAR": y, "TOTAL": _count(r[c])} for r in records if not is_aggregate(r[sf]) for y, c in cols.items()]
    out = pd.DataFrame(rows).dropna(subset=["TOTAL"])
    out["TOTAL"] = out["TOTAL"].astype(int)
    return out


def parse_head_2023(records: list[dict]) -> pd.DataFrame:
    sf = _state_field(records[0])
    c = next((k for k in records[0] if k.startswith("total_cognizable_ipc_crimes___i_")), None)
    if c is None:
        raise NcrbDataError("total cognizable IPC crimes column is missing from the 2023 table")
    rows = [{"STATE/UT": canon(r[sf]), "YEAR": 2023, "TOTAL": _count(r[c])} for r in records if not is_aggregate(r[sf])]
    return pd.DataFrame(rows).dropna(subset=["TOTAL"]).astype({"TOTAL": int})


def assemble(frames: list[pd.DataFrame]) -> pd.DataFrame:
    df = pd.concat(frames, ignore_index=True)
    df = df[~df["STATE/UT"].isin(EXCLUDED)]
    if df.duplicated(["STATE/UT", "YEAR"]).any():
        raise NcrbDataError("a state-year appears twice")
    df.insert(1, "DISTRICT", UNIT)
    return df.sort_values(["STATE/UT", "YEAR"]).reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    n_years = df.groupby("STATE/UT")["YEAR"].nunique()
    if n_years.min() != 10 or n_years.nunique() != 1:
        raise NcrbDataError(f"every state should have 10 years, got {n_years.value_counts().to_dict()}")
    if (df["TOTAL"] <= 0).any():
        raise NcrbDataError("non-positive crime total")


def build_snapshot(key: str, session=requests, pause: float = 4.0) -> pd.DataFrame:
    frames = [parse_years(fetch(rid, key, session, pause=pause)["records"], years) for rid, years in TABLES]
    frames.append(parse_head_2023(fetch(HEAD_2023, key, session, pause=pause)["records"]))
    df = assemble(frames)
    validate(df)
    return df


def load_snapshot(path: Path = SNAPSHOT) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        validate(df)
        return df
    except (OSError, ValueError, KeyError) as exc:
        raise NcrbDataError(f"snapshot unavailable or malformed: {type(exc).__name__}") from exc


def _key() -> str:
    k = os.environ.get("DATA_GOV_IN_API_KEY", "")
    env = ROOT / ".env"
    if not k and env.exists():
        for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("DATA_GOV_IN_API_KEY="):
                k = line.split("=", 1)[1].strip().strip("'\"")
    return k


if __name__ == "__main__":
    if sys.argv[1:] != ["refresh"]:
        raise SystemExit("usage: python -m crimeintel.ncrb refresh   (needs DATA_GOV_IN_API_KEY in the environment or .env)")
    if not _key():
        raise SystemExit("DATA_GOV_IN_API_KEY is not set")
    snap = build_snapshot(_key())
    SNAPSHOT.parent.mkdir(exist_ok=True)
    snap.to_csv(SNAPSHOT, index=False)
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}: {snap['STATE/UT'].nunique()} states x {snap['YEAR'].nunique()} years")
