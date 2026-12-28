"""Metrics: hand-made cases with known answers."""
import math

import numpy as np
import pandas as pd
import pytest

from research.common.schema import Prediction
from research.eval import metrics as M


def P(pid, ranked, selected=None, error=None):
    return Prediction(pair_id=pid, system="t", ranked_codes=ranked, selected_codes=selected, error=error)


GOLD = {"a": "1111111111", "b": "2222222222", "c": "3333333333", "d": "4444444444"}


def frame():
    preds = [
        P("a", ["1111111111", "9999999999"]),                       # rank 1
        P("b", ["2222229999", "9999999999", "2222222222"],           # rank 3, but not selected
          selected=["2222229999", "9999999999"]),
        P("c", [], error="boom"),                                    # error, empty
        # d missing
    ]
    return M.per_query(preds, GOLD).set_index("pair_id")


def test_per_query_values():
    df = frame()
    assert list(df.index) == ["a", "b", "c", "d"]
    assert df.loc["a", "hit"] and df.loc["a", "rank"] == 1 and df.loc["a", "rr"] == 1.0
    assert not df.loc["b", "hit"]                      # gold not in selected set
    assert df.loc["b", "rank"] == 3 and df.loc["b", "rr"] == pytest.approx(1 / 3)
    assert not df.loc["b", "hit_at_1"] and df.loc["b", "hit_at_3"] and df.loc["b", "hit_at_10"]
    assert df.loc["b", "hit6"] and df.loc["b", "hit4"] and df.loc["b", "hit2"]
    assert df.loc["b", "top1_6"] and not df.loc["b", "top1_10"]
    assert df.loc["b", "set_size"] == 2
    assert df.loc["c", "error"] and df.loc["c", "empty"] and not df.loc["c", "hit"]
    assert pd.isna(df.loc["c", "rank"]) and df.loc["c", "rr"] == 0
    assert df.loc["d", "missing"] and not df.loc["d", "hit"] and df.loc["d", "set_size"] == 0
    assert not df.loc["a", "missing"]


def test_summarize_counts_missing_as_miss():
    df = frame().reset_index()
    s = M.summarize(df, n_boot=200)
    assert s["n"] == 4 and s["n_missing"] == 1 and s["n_error"] == 1 and s["n_empty"] == 1
    assert s["hit"]["mean"] == pytest.approx(0.25)
    assert s["hit_excl_missing"]["mean"] == pytest.approx(1 / 3)
    assert s["rr"]["mean"] == pytest.approx((1 + 1 / 3) / 4)
    assert s["hit_at_3"]["mean"] == pytest.approx(0.5)
    assert s["set_size"]["mean"] == pytest.approx((2 + 2 + 0) / 3)
    assert s["mrr"] == s["rr"]


def test_first_prediction_wins_on_duplicates():
    preds = [P("a", ["1111111111"]), P("a", ["9999999999"])]
    df = M.per_query(preds, {"a": "1111111111"})
    assert bool(df.loc[0, "hit"])


def test_bootstrap_deterministic_and_sane():
    v = np.r_[np.ones(30), np.zeros(70)]
    r1 = M.bootstrap_ci(v, n=2000, seed=42)
    r2 = M.bootstrap_ci(v, n=2000, seed=42)
    assert r1 == r2
    mean, lo, hi = r1
    assert mean == pytest.approx(0.3) and lo < 0.3 < hi
    assert 0.18 < lo < 0.26 and 0.34 < hi < 0.42
    w = np.random.default_rng(0).normal(size=200)   # continuous values: another seed gives another CI
    assert M.bootstrap_ci(w, n=2000, seed=7) != M.bootstrap_ci(w, n=2000, seed=42)
    assert all(math.isnan(x) for x in M.bootstrap_ci([]))


def test_bootstrap_constant():
    assert M.bootstrap_ci([1, 1, 1], n=100) == (1.0, 1.0, 1.0)


def test_paired_bootstrap():
    a = np.r_[np.ones(60), np.zeros(40)]
    b = np.r_[np.ones(40), np.zeros(60)]
    r = M.paired_bootstrap(a, b, n=2000)
    assert r["diff"] == pytest.approx(0.2) and r["lo"] > 0 and r["p"] < 0.01
    assert r == M.paired_bootstrap(a, b, n=2000)
    same = M.paired_bootstrap(a, a, n=500)
    assert same["diff"] == 0 and same["p"] == 1.0


def test_paired_bootstrap_aligns_series():
    a = pd.Series([1, 0, 1], index=["x", "y", "z"])
    b = pd.Series([1, 1, 0], index=["z", "y", "x"])   # x: 1-0, y: 0-1, z: 1-1
    assert M.paired_bootstrap(a, b, n=200)["diff"] == pytest.approx(0.0)


def test_mcnemar_exact_branch():
    # b01 = 2 (a wrong, b right), b10 = 8 -> exact two-sided binomial p = 0.109375
    a = [0, 0] + [1] * 8 + [1] * 5
    b = [1, 1] + [0] * 8 + [1] * 5
    r = M.mcnemar(a, b)
    assert (r["b01"], r["b10"], r["method"]) == (2, 8, "exact")
    assert r["p"] == pytest.approx(0.109375)


def test_mcnemar_chi2_branch():
    # b01 = 10, b10 = 20 -> chi2 = (10 - 1)^2 / 30 = 2.7
    a = [0] * 10 + [1] * 20
    b = [1] * 10 + [0] * 20
    r = M.mcnemar(a, b)
    assert r["method"] == "chi2_cc" and r["statistic"] == pytest.approx(2.7)
    from scipy.stats import chi2
    assert r["p"] == pytest.approx(chi2.sf(2.7, 1))


def test_mcnemar_no_discordant():
    assert M.mcnemar([1, 0], [1, 0])["p"] == 1.0


def test_cost_latency_summary():
    preds = [Prediction("a", "t", ["1111111111"], latency_s=1.0, cost_usd=0.1),
             Prediction("b", "t", [], latency_s=3.0, cost_usd=0.3)]
    s = M.summarize(M.per_query(preds, {"a": "1111111111", "b": "2222222222", "c": "3333333333"}), n_boot=100)
    lat = s["cost_latency"]["latency_s"]
    assert lat["n"] == 2 and lat["mean"] == 2.0 and lat["total"] == 4.0 and lat["p50"] == 2.0
    assert s["cost_latency"]["cost_usd"]["total"] == pytest.approx(0.4)
    M.format_summary(s)
