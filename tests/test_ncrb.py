import pandas as pd
import pytest
import requests

from crimeintel import ncrb, real_eval
from crimeintel.ncrb import NcrbDataError


def recs(sf, ycols, rows):
    return [{sf: n, **dict(zip(ycols, vals))} for n, *vals in rows]


T1 = recs("state_ut", ["_2019", "_2020", "_2021"], [("Tamil Nadu", 168116, 891700, 322852), ("A & N Islands", 1, 2, 3), ("Total State(S)", 9, 9, 9),
                                                   ("Total All India", 9, 9, 9), ("Goa", "NA", "1,000", 5)])


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._b = status, body

    def json(self):
        if self._b is None:
            raise ValueError("x")
        return self._b


def test_canon_maps_aliases_and_ampersands():
    assert ncrb.canon("A & N Island") == ncrb.canon("Andaman  and Nicobar Islands") == "ANDAMAN & NICOBAR ISLANDS"
    assert ncrb.canon("Tamil Nadu") == "TAMIL NADU"


@pytest.mark.parametrize("n,agg", [("Total State(S)", True), ("TOTAL ALL INDIA", True), ("Total (UTs)", True), ("NA", True), ("Tamil Nadu", False), ("Totapur", False)])
def test_aggregate_detection(n, agg):
    assert ncrb.is_aggregate(n) is agg


def test_parse_years_drops_aggregates_and_unparseable_cells():
    df = ncrb.parse_years(T1, (2019, 2020, 2021))
    assert "TOTAL STATE(S)" not in set(df["STATE/UT"]) and not any(ncrb.is_aggregate(s) for s in df["STATE/UT"])
    tn = df[df["STATE/UT"] == "TAMIL NADU"].set_index("YEAR")["TOTAL"]
    assert tn[2020] == 891700
    goa = df[df["STATE/UT"] == "GOA"].set_index("YEAR")["TOTAL"]
    assert goa.to_dict() == {2020: 1000, 2021: 5}  # "NA" skipped, "1,000" parsed


def test_changed_layout_is_an_error():
    with pytest.raises(NcrbDataError, match="column for 2024"):
        ncrb.parse_years(T1, (2024,))
    with pytest.raises(NcrbDataError, match="no state column"):
        ncrb.parse_years([{"x": 1}], (2019,))


def test_head_2023_uses_the_incidence_column():
    r = [{"state_ut": "Tamil Nadu", "total_cognizable_ipc_crimes___i_____col_422_": 203804, "total_cognizable_ipc_crimes___v_____col_423_": 219099}]
    assert ncrb.parse_head_2023(r)["TOTAL"].tolist() == [203804]
    with pytest.raises(NcrbDataError):
        ncrb.parse_head_2023([{"state_ut": "x"}])


def full(states=("TAMIL NADU", "GOA")):
    return pd.DataFrame([{"STATE/UT": s, "YEAR": y, "TOTAL": 100 + y % 7} for s in states for y in range(2014, 2024)])


def test_assemble_excludes_reorganised_units_and_rejects_duplicates():
    df = full(("TAMIL NADU", "LADAKH", "JAMMU & KASHMIR", "DADRA & NAGAR HAVELI & DAMAN & DIU"))
    out = ncrb.assemble([df])
    assert set(out["STATE/UT"]) == {"TAMIL NADU"} and (out["DISTRICT"] == ncrb.UNIT).all()
    with pytest.raises(NcrbDataError, match="twice"):
        ncrb.assemble([df, df])


def test_validate_requires_complete_positive_series():
    ncrb.validate(ncrb.assemble([full()]))
    with pytest.raises(NcrbDataError, match="10 years"):
        ncrb.validate(ncrb.assemble([full()]).iloc[1:])
    bad = ncrb.assemble([full()])
    bad.loc[0, "TOTAL"] = 0
    with pytest.raises(NcrbDataError, match="non-positive"):
        ncrb.validate(bad)


def test_fetch_retries_then_fails_cleanly():
    class S:
        n = 0

        def get(self, *a, **k):
            S.n += 1
            if S.n < 3:
                raise requests.ConnectionError("down")
            return Resp(200, {"records": [{"a": 1}]})

    assert ncrb.fetch("x", "k", S(), pause=0)["records"]

    class Down:
        def get(self, *a, **k):
            return Resp(403)

    with pytest.raises(NcrbDataError, match="403"):
        ncrb.fetch("x", "k", Down(), pause=0)


def test_committed_snapshot_matches_the_published_numbers():
    df = ncrb.load_snapshot()
    assert df["STATE/UT"].nunique() == 33 and sorted(df["YEAR"].unique()) == list(range(2014, 2024))
    tn = df[df["STATE/UT"] == "TAMIL NADU"].set_index("YEAR")["TOTAL"]
    assert tn[2019] == 168116 and tn[2020] == 891700 and tn[2022] == 193913 and tn[2023] == 203804
    assert not any(ncrb.is_aggregate(s) for s in df["STATE/UT"])


def test_real_evaluation_is_consistent_and_reproducible():
    a = real_eval.run()
    assert a == real_eval.run()
    assert a["model_beats_last_year_all_folds"] == (a["all_folds"]["model"] < a["all_folds"]["last_year"])
    assert set(a["calm_years_only"]["years"]).isdisjoint(real_eval.DISTORTED)
    assert a["ratio_2020_over_2019"]["largest"]["TAMIL NADU"] > 5  # Tamil Nadu spiked in 2020; the median state did not
    assert a["ratio_2020_over_2019"]["median_state"] < 1.2
