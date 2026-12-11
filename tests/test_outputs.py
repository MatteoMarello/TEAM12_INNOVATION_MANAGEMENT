"""Checks on the published outputs (run: pytest tests). They need no private data."""
from pathlib import Path
import pandas as pd

A = Path(__file__).resolve().parents[1] / "analysis"
CHINESE = {"HUAWEI", "SUNGROW", "DALIAN RONGKE POWER"}


def test_eu_flag_assigned_by_firm_id():
    c = pd.read_csv(A / "step6/outputs/2_choose.csv", index_col=0)
    flag = c["EU funding rule on high-risk inverters/PCS"] != "—"
    assert set(c.index[flag]) == CHINESE


def test_backtest_uses_only_data_public_at_each_freeze():
    o = pd.read_csv(A / "step4/outputs/8_backtest_observability.csv")
    for _, r in o.iterrows():
        assert pd.Timestamp(r["latest date any of their signals is known"]) <= pd.Timestamp(r["freeze"])
        assert pd.Timestamp(r["latest date a training signal is known"]) <= pd.Timestamp(r["freeze"])
    assert o["all known by the freeze"].all()


def test_quadrant_and_future_score_agree():
    f = pd.read_csv(A / "step4/outputs/step4_future_score.csv", index_col=0)
    q = pd.read_csv(A / "step5/outputs/step5_quadrant.csv", index_col=0)
    assert (f["future score"].round(2) == q.loc[f.index, "future"].round(2)).all()
    assert f["future score"].idxmax() == "TOYOTA MOTOR"


def test_toyota_reading_covers_42_families():
    r = pd.read_csv(A / "step6/inputs/toyota_2020_22_reading.csv")
    assert len(r) == r.docdb_family_id.nunique() == 42
