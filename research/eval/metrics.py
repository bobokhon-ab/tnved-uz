"""Metrics and statistics for every system (API fixed in research/CONTRACT.md).

Per query (one row per pair_id in gold):
- hit       gold in Prediction.returned (selected_codes, or ranked_codes when None) -> HitRate
- rank      1-based position of gold in ranked_codes, None if absent; rr = 1/rank or 0
- hit_at_k  gold in ranked_codes[:k], k = 1, 3, 5, 10
- hit2/4/6  gold[:n] in {c[:n] for c in returned}
- top1_n    ranked_codes[0][:n] == gold[:n], n = 2, 4, 6, 10
- set_size  len(returned); empty = set_size == 0; error = Prediction.error is set
- missing   no prediction for this pair_id: all hits False, counted as a miss

Statistics:
- bootstrap_ci: percentile CI of the mean.
- paired_bootstrap: CI of mean(a - b) over paired queries; two-sided p from the
  null-centred bootstrap: p = (#{|mean* - diff| >= |diff|} + 1) / (n + 1).
- mcnemar: b01 = #(a wrong, b right), b10 = #(a right, b wrong).
  Exact binomial test when b01 + b10 < 25, else chi-square with continuity correction.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from research.common.schema import Prediction

KS = (1, 3, 5, 10)
PREFIXES = (2, 4, 6)
TOP1 = (2, 4, 6, 10)
# Metrics that get a mean + bootstrap CI in summarize(), in report order.
RATE_METRICS = (["hit"] + [f"hit_at_{k}" for k in KS] + ["rr"] + [f"hit{n}" for n in PREFIXES]
                + [f"top1_{n}" for n in TOP1])
_CHUNK = 500


def _as_dict(preds) -> dict[str, Prediction]:
    if isinstance(preds, Mapping):
        return dict(preds)
    out: dict[str, Prediction] = {}
    for p in preds:
        out.setdefault(p.pair_id, p)   # first prediction per pair_id wins
    return out


def per_query(preds: Iterable[Prediction] | Mapping[str, Prediction], gold: dict[str, str]) -> pd.DataFrame:
    by_id = _as_dict(preds)
    rows = []
    for pid, g in gold.items():
        p = by_id.get(pid)
        r = {"pair_id": pid, "gold": g, "missing": p is None}
        if p is None:
            r.update(hit=False, rank=None, rr=0.0, set_size=0, empty=True, error=False, n_ranked=0,
                     latency_s=np.nan, cost_usd=np.nan, tokens_in=np.nan, tokens_out=np.nan,
                     n_llm_calls=np.nan, n_search_calls=np.nan)
            r.update({f"hit_at_{k}": False for k in KS})
            r.update({f"hit{n}": False for n in PREFIXES})
            r.update({f"top1_{n}": False for n in TOP1})
        else:
            ranked = list(p.ranked_codes or [])
            ret = list(p.returned or [])
            rank = ranked.index(g) + 1 if g in ranked else None
            r.update(hit=g in ret, rank=rank, rr=1.0 / rank if rank else 0.0, set_size=len(ret),
                     empty=len(ret) == 0, error=p.error is not None, n_ranked=len(ranked),
                     latency_s=p.latency_s, cost_usd=p.cost_usd, tokens_in=p.tokens_in,
                     tokens_out=p.tokens_out, n_llm_calls=p.n_llm_calls, n_search_calls=p.n_search_calls)
            r.update({f"hit_at_{k}": g in ranked[:k] for k in KS})
            r.update({f"hit{n}": g[:n] in {c[:n] for c in ret} for n in PREFIXES})
            r.update({f"top1_{n}": bool(ranked) and ranked[0][:n] == g[:n] for n in TOP1})
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df["rank"] = df["rank"].astype("Int64")
    return df


def bootstrap_ci(values, n: int = 10000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, lo, hi): percentile bootstrap CI of the mean. NaN values are dropped."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    m = len(v)
    if m == 0:
        return (math.nan, math.nan, math.nan)
    means = _boot_means(v, n, seed)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(v.mean()), float(lo), float(hi))


def _boot_means(v: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = len(v)
    out = np.empty(n)
    for s in range(0, n, _CHUNK):   # chunks keep memory small for big splits
        e = min(n, s + _CHUNK)
        idx = rng.integers(0, m, size=(e - s, m))
        out[s:e] = v[idx].mean(axis=1)
    return out


def _paired(a, b) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
        j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
        return j["a"].to_numpy(dtype=float), j["b"].to_numpy(dtype=float)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired inputs differ in length: {a.shape} vs {b.shape}")
    return a, b


def paired_bootstrap(a, b, n: int = 10000, seed: int = 42, alpha: float = 0.05) -> dict:
    """Paired bootstrap of mean(a - b). Series are aligned on their index (pair_id)."""
    a, b = _paired(a, b)
    d = a - b
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return {"diff": math.nan, "lo": math.nan, "hi": math.nan, "p": math.nan, "n": 0}
    diff = float(d.mean())
    means = _boot_means(d, n, seed)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    if np.all(d == d[0]) and diff == 0:
        p = 1.0
    else:
        p = float((np.sum(np.abs(means - diff) >= abs(diff)) + 1) / (n + 1))
    return {"diff": diff, "lo": float(lo), "hi": float(hi), "p": min(p, 1.0), "n": int(len(d))}


def mcnemar(a_bool, b_bool) -> dict:
    """McNemar test on paired booleans. Series are aligned on their index."""
    a, b = _paired(a_bool, b_bool)
    a, b = a.astype(bool), b.astype(bool)
    b01 = int(np.sum(~a & b))
    b10 = int(np.sum(a & ~b))
    nd = b01 + b10
    if nd == 0:
        return {"b01": 0, "b10": 0, "statistic": 0.0, "p": 1.0, "method": "none"}
    if nd < 25:
        p = stats.binomtest(b01, nd, 0.5).pvalue
        return {"b01": b01, "b10": b10, "statistic": float(min(b01, b10)), "p": float(p), "method": "exact"}
    chi = (abs(b01 - b10) - 1) ** 2 / nd
    return {"b01": b01, "b10": b10, "statistic": float(chi), "p": float(stats.chi2.sf(chi, 1)),
            "method": "chi2_cc"}


def _dist(x: pd.Series) -> dict:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "total": None}
    return {"n": int(len(x)), "mean": float(x.mean()), "p50": float(x.quantile(0.5)),
            "p95": float(x.quantile(0.95)), "total": float(x.sum())}


def cost_latency_summary(df: pd.DataFrame) -> dict:
    """Mean, p50, p95 and total of latency, cost, tokens and call counts (missing rows skipped)."""
    d = df[~df["missing"]] if "missing" in df else df
    return {c: _dist(d[c]) for c in ("latency_s", "cost_usd", "tokens_in", "tokens_out",
                                     "n_llm_calls", "n_search_calls") if c in d}


def summarize(df: pd.DataFrame, n_boot: int = 10000, seed: int = 42) -> dict:
    """Means + 95% bootstrap CIs over all rows (missing = miss), plus set size and cost stats."""
    out: dict = {
        "n": int(len(df)),
        "n_missing": int(df["missing"].sum()) if len(df) else 0,
        "n_error": int(df["error"].sum()) if len(df) else 0,
        # empty outputs among pairs that have a prediction (missing pairs are counted apart)
        "n_empty": int((df["empty"] & ~df["missing"]).sum()) if len(df) else 0,
    }
    for m in RATE_METRICS:
        mean, lo, hi = bootstrap_ci(df[m].astype(float) if len(df) else [], n=n_boot, seed=seed)
        out[m] = {"mean": mean, "lo": lo, "hi": hi}
    out["mrr"] = out["rr"]
    # HitRate over pairs that have a prediction (for cross-checks only; the main number is "hit").
    scored = df[~df["missing"]] if len(df) else df
    mean, lo, hi = bootstrap_ci(scored["hit"].astype(float) if len(scored) else [], n=n_boot, seed=seed)
    out["hit_excl_missing"] = {"mean": mean, "lo": lo, "hi": hi, "n": int(len(scored))}
    ss = scored["set_size"] if len(scored) else pd.Series(dtype=float)
    nonempty = ss[ss > 0]
    out["set_size"] = {
        "mean": float(ss.mean()) if len(ss) else None,
        "median": float(ss.median()) if len(ss) else None,
        "p95": float(ss.quantile(0.95)) if len(ss) else None,
        "min": int(ss.min()) if len(ss) else None,
        "max": int(ss.max()) if len(ss) else None,
        "mean_nonempty": float(nonempty.mean()) if len(nonempty) else None,
    }
    out["cost_latency"] = cost_latency_summary(df) if len(df) else {}
    out["bootstrap"] = {"n": n_boot, "seed": seed, "alpha": 0.05, "method": "percentile"}
    return out


def format_summary(s: dict) -> str:
    """Short text table for the console."""
    def f(m):
        x = s[m]
        return f"{x['mean']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]" if x["mean"] == x["mean"] else "nan"
    lines = [f"n={s['n']}  missing={s['n_missing']}  errors={s['n_error']}  empty={s['n_empty']}",
             f"HitRate      {f('hit')}",
             f"HitRate (excl. missing, n={s['hit_excl_missing']['n']}) {f('hit_excl_missing')}"]
    for k in KS:
        lines.append(f"Hit@{k:<9}{f(f'hit_at_{k}')}")
    lines.append(f"MRR          {f('rr')}")
    for n in PREFIXES:
        lines.append(f"hit{n:<10}{f(f'hit{n}')}")
    for n in TOP1:
        lines.append(f"top1_{n:<8}{f(f'top1_{n}')}")
    ss = s["set_size"]
    if ss["mean"] is not None:
        lines.append(f"set size     mean {ss['mean']:.2f}  median {ss['median']:.1f}  p95 {ss['p95']:.1f}  max {ss['max']}")
    lat = s.get("cost_latency", {}).get("latency_s")
    if lat and lat["n"]:
        lines.append(f"latency s    mean {lat['mean']:.2f}  p50 {lat['p50']:.2f}  p95 {lat['p95']:.2f}")
    cost = s.get("cost_latency", {}).get("cost_usd")
    if cost and cost["n"]:
        lines.append(f"cost USD     total {cost['total']:.4f}  mean {cost['mean']:.5f}")
    return "\n".join(lines)
