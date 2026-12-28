"""Shared helpers for the Phase F analysis scripts.

- Loads run folders (runs/<run_id>/{config.json, predictions.jsonl, metrics.json}).
- Calls research.eval.metrics through the API in research/CONTRACT.md.
- Writes every table as CSV + Markdown + LaTeX (booktabs).

Nothing here invents a number: every value comes from the files that are read.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from research.common.paths import REFERENCE, RUNS, SPLITS
from research.common.schema import Prediction, read_predictions

OUT_ROOT = RUNS / "_analysis"
SEED = 42
N_BOOT = 10_000


# --------------------------------------------------------------------------- metrics access
class MetricsMissing(RuntimeError):
    pass


def get_metrics():
    """Return the research.eval.metrics module (Phase B) or raise MetricsMissing with a clear message."""
    try:
        from research.eval import metrics
    except ImportError as e:  # pragma: no cover - depends on Phase B
        raise MetricsMissing(
            "research/eval/metrics.py is not available yet (Phase B). "
            f"Run-based analyses need per_query, bootstrap_ci, paired_bootstrap and mcnemar. ({e})"
        ) from e
    for name in ("per_query", "bootstrap_ci", "paired_bootstrap", "mcnemar"):
        if not hasattr(metrics, name):
            raise MetricsMissing(f"research.eval.metrics has no '{name}' (see research/CONTRACT.md).")
    return metrics


def _bootstrap_ci_local(values, n=N_BOOT, seed=SEED, alpha=0.05):
    """Percentile bootstrap of the mean. Used only when research.eval.metrics is missing."""
    x = np.asarray(list(values), dtype=float)
    if len(x) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for i in range(0, n, 1000):
        k = min(1000, n - i)
        idx = rng.integers(0, len(x), size=(k, len(x)))
        means[i:i + k] = x[idx].mean(axis=1)
    return (float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def bootstrap_ci(values, n=N_BOOT, seed=SEED, alpha=0.05):
    """metrics.bootstrap_ci when Phase B exists, else the local percentile bootstrap (same defaults)."""
    try:
        m = get_metrics()
        mean, lo, hi = m.bootstrap_ci(list(values), n=n, seed=seed, alpha=alpha)
        return float(mean), float(lo), float(hi)
    except MetricsMissing:
        return _bootstrap_ci_local(values, n=n, seed=seed, alpha=alpha)


def bootstrap_source() -> str:
    try:
        get_metrics()
        return "research.eval.metrics.bootstrap_ci"
    except MetricsMissing:
        return "local percentile bootstrap (research.eval.metrics missing)"


def paired_test(a, b) -> dict:
    """Paired bootstrap of mean(a) - mean(b). The sign is checked against our own diff."""
    m = get_metrics()
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    res = dict(m.paired_bootstrap(list(a), list(b), n=N_BOOT, seed=SEED))
    own = float(a.mean() - b.mean()) if len(a) else float("nan")
    diff, lo, hi = float(res["diff"]), float(res["lo"]), float(res["hi"])
    if len(a) and abs(diff - own) > 1e-9 and abs(diff + own) <= 1e-9:
        diff, lo, hi = -diff, -hi, -lo  # metrics returned mean(b) - mean(a): flip to a - b
    return {"diff": diff, "lo": lo, "hi": hi, "p": float(res["p"])}


def mcnemar_test(a_bool, b_bool) -> dict:
    """McNemar via metrics.mcnemar. a_only / b_only are counted here, so their meaning is fixed."""
    m = get_metrics()
    a = np.asarray(a_bool, dtype=bool)
    b = np.asarray(b_bool, dtype=bool)
    res = dict(m.mcnemar(list(a), list(b)))
    return {"a_only": int((a & ~b).sum()), "b_only": int((~a & b).sum()),
            "statistic": float(res.get("statistic", float("nan"))), "p": float(res["p"])}


def holm(pvals: Iterable[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaN stays NaN)."""
    p = [float(x) for x in pvals]
    idx = [i for i, x in enumerate(p) if not math.isnan(x)]
    order = sorted(idx, key=lambda i: p[i])
    m = len(order)
    out = [float("nan")] * len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


# --------------------------------------------------------------------------- data loading
def load_split_df(name: str, splits_dir: Path | None = None) -> pd.DataFrame:
    path = Path(splits_dir or SPLITS) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"split file not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_codes_2022(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(Path(path or REFERENCE / "codes.csv"), dtype=str, keep_default_na=False)


def flatten(d, prefix: str = "") -> dict:
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(flatten(v, key))
            else:
                out[key] = v
    return out


def _first(flat: dict, names: tuple[str, ...]):
    for n in names:
        if n in flat and flat[n] not in (None, ""):
            return flat[n]
    for n in names:  # nested keys: match on the last part
        for k, v in flat.items():
            if k.split(".")[-1] == n and v not in (None, ""):
                return v
    return None


@dataclass
class Run:
    run_id: str
    path: Path
    config: dict
    flat: dict
    system: str
    split: str
    preds: list[Prediction]
    gold: dict[str, str]
    split_df: pd.DataFrame
    metrics_json: dict = field(default_factory=dict)

    @property
    def n_missing(self) -> int:
        have = {p.pair_id for p in self.preds}
        return sum(1 for pid in self.gold if pid not in have)

    def model(self, key: str | None = None) -> str:
        if key:
            v = self.flat.get(key)
            return "" if v is None else str(v)
        vals = []
        for k, v in self.flat.items():
            last = k.split(".")[-1].lower()
            if (last == "model" or last.endswith("_model")) and "embed" not in last and v not in (None, ""):
                if str(v) not in vals:
                    vals.append(str(v))
        return " + ".join(vals)


def resolve_run(arg: str | Path) -> Path:
    p = Path(arg)
    if p.is_dir():
        return p
    q = RUNS / str(arg)
    if q.is_dir():
        return q
    raise FileNotFoundError(f"run folder not found: {arg} (also tried {q})")


def load_run(arg, split: str | None = None, splits_dir: Path | None = None) -> Run:
    path = resolve_run(arg)
    cfg_path = path / "config.json"
    config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    flat = flatten(config)
    split_name = split or _first(flat, ("split", "split_name"))
    if not split_name:
        raise ValueError(f"{path}: config.json has no 'split'; pass --split")
    system = str(_first(flat, ("system", "system_name", "name")) or "")
    preds_path = path / "predictions.jsonl"
    if not preds_path.exists():
        raise FileNotFoundError(f"{preds_path} not found")
    preds = read_predictions(preds_path)
    # keep the last prediction per pair_id (a resumed run may append)
    seen: dict[str, Prediction] = {}
    for p in preds:
        seen[p.pair_id] = p
    sdf = load_split_df(str(split_name), splits_dir)
    gold = dict(zip(sdf["pair_id"], sdf["code"]))
    preds = [p for pid, p in seen.items() if pid in gold]
    mj = path / "metrics.json"
    metrics_json = json.loads(mj.read_text(encoding="utf-8")) if mj.exists() else {}
    return Run(run_id=path.name, path=path, config=config, flat=flat, system=system or path.name,
               split=str(split_name), preds=preds, gold=gold, split_df=sdf, metrics_json=metrics_json)


LIVE_SHARE = 0.9  # a row counts as "live" when at least this share of its API cost was really paid


def cost_info(p: Prediction) -> tuple[float, bool]:
    """(uncached cost in USD, live) for one prediction.

    A cache hit costs 0 in cost_usd. The LLM client keeps the full price in Usage.cost_usd_uncached;
    systems store it in extras["usage"] (or extras["cost_usd_uncached"]).
    - stored outputs (extras keys "stored_*", B6): cost and latency unknown -> (NaN, False).
    - uncached cost: that value; 0 for a system with no API call; cost_usd when the run is older than
      the field and cost_usd > 0 (a lower bound if some calls were cache hits); NaN when unknown.
    - live: the latency is real, i.e. at least LIVE_SHARE of the uncached cost was paid now
      (embedding cache hits cost almost nothing, so they do not matter). Unknown -> False.
    """
    ex = p.extras if isinstance(p.extras, dict) else {}
    usage = ex.get("usage") if isinstance(ex.get("usage"), dict) else {}
    unc = ex.get("cost_usd_uncached", usage.get("cost_usd_uncached"))
    n_cached = ex.get("n_cached_calls", usage.get("n_cached"))
    paid = float(p.cost_usd or 0.0)
    if any(str(k).startswith("stored_") for k in ex):
        return float("nan"), False  # stored outputs (B6, deployed v1 2025): cost and latency not logged
    if unc is not None:
        unc = float(unc)
        if unc > 0:
            return unc, paid >= LIVE_SHARE * unc - 1e-12
        return unc, not n_cached  # free model or no call: live unless a call came from the cache
    if paid > 0:
        return paid, True         # old run without the field: best estimate (lower bound if partly cached)
    if not p.n_llm_calls:
        return 0.0, True          # local system: no API call
    return float("nan"), False    # old run, all calls from the cache: cost and latency unknown


def per_query(run: Run) -> pd.DataFrame:
    """metrics.per_query on the run, restricted to pair_ids that have a prediction, plus cost/latency."""
    m = get_metrics()
    df = m.per_query(run.preds, run.gold)
    if "pair_id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "pair_id"})
    have = {p.pair_id for p in run.preds}
    df = df[df["pair_id"].isin(have)].copy()
    rows = []
    for p in run.preds:
        unc, live = cost_info(p)
        rows.append({"pair_id": p.pair_id, "latency_s": p.latency_s, "cost_usd": p.cost_usd,
                     "cost_usd_uncached": unc, "live": live,
                     "tokens_in": p.tokens_in, "tokens_out": p.tokens_out, "n_llm_calls": p.n_llm_calls,
                     "n_search_calls": p.n_search_calls, "is_error": p.error is not None})
    extra = pd.DataFrame(rows, columns=["pair_id", "latency_s", "cost_usd", "cost_usd_uncached", "live",
                                        "tokens_in", "tokens_out", "n_llm_calls", "n_search_calls",
                                        "is_error"])
    keep = ["pair_id"] + [c for c in extra.columns if c != "pair_id" and c not in df.columns]
    df = df.merge(extra[keep], on="pair_id", how="left")
    return df.set_index("pair_id", drop=False)


def common_ids(dfs: list[pd.DataFrame]) -> list[str]:
    ids = set(dfs[0].index)
    for d in dfs[1:]:
        ids &= set(d.index)
    return sorted(ids)


def as_float(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(float).to_numpy()


def q(x, p) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, p)) if len(x) else float("nan")


def summary_row(df: pd.DataFrame) -> dict:
    """Metrics of one run on a fixed set of rows (df already restricted)."""
    hit = as_float(df["hit"])
    mean, lo, hi = bootstrap_ci(hit)
    row = {"n": len(df), "hit": mean, "hit_lo": lo, "hit_hi": hi}
    for k in (1, 3, 5, 10):
        col = f"hit_at_{k}"
        row[col] = float(as_float(df[col]).mean()) if col in df else float("nan")
    row["mrr"] = float(as_float(df["rr"]).mean()) if "rr" in df else float("nan")
    for k in (2, 4, 6):
        col = f"hit{k}"
        row[col] = float(as_float(df[col]).mean()) if col in df else float("nan")
    ss = pd.to_numeric(df.get("set_size"), errors="coerce") if "set_size" in df else pd.Series(dtype=float)
    row["set_size_mean"] = float(ss.mean()) if len(ss) else float("nan")
    row["set_size_median"] = float(ss.median()) if len(ss) else float("nan")
    row["empty_share"] = float(as_float(df["empty"]).mean()) if "empty" in df else float("nan")
    row["errors"] = int(df["is_error"].sum()) if "is_error" in df else 0
    row["cost_paid_per_query"] = float(pd.to_numeric(df["cost_usd"], errors="coerce").mean())
    if "cost_usd_uncached" in df:  # real cost per query: cache hits counted at full price
        unc = pd.to_numeric(df["cost_usd_uncached"], errors="coerce")
        row["cost_per_query"] = float(unc.mean()) if unc.notna().any() else float("nan")
        row["n_cost_unknown"] = int(unc.isna().sum())
    else:
        row["cost_per_query"] = row["cost_paid_per_query"]
        row["n_cost_unknown"] = 0
    live = df["live"].astype(bool) if "live" in df else pd.Series(True, index=df.index)
    lat = pd.to_numeric(df["latency_s"], errors="coerce")[live]
    if len(lat) and (lat.fillna(0) == 0).all():
        lat = lat.iloc[0:0]  # no timing logged (e.g. stored v1 outputs): unknown, not 0 s
    row["n_latency"] = int(len(lat))  # latency only over live rows (a cache hit returns in ~0 s)
    row["latency_p50"] = q(lat, 50)
    row["latency_p95"] = q(lat, 95)
    return row


# --------------------------------------------------------------------------- output
def out_dir(name: str, override: str | Path | None = None) -> Path:
    d = Path(override) if override else OUT_ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fmt(v, digits: int = 3) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if math.isnan(v):
            return "–"
        if float(v).is_integer() and abs(v) >= 1000:
            return f"{int(v):,}"
        return f"{v:.{digits}f}"
    return str(v)


def format_df(df: pd.DataFrame, digits: dict[str, int] | None = None, default: int = 3) -> pd.DataFrame:
    digits = digits or {}
    out = df.copy().astype(object)
    for c in df.columns:
        out[c] = [_fmt(v, digits.get(c, default)) for v in df[c]]
    return out


_TEX_ESC = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
            "~": r"\textasciitilde{}", "^": r"\^{}", "\\": r"\textbackslash{}"}


def tex_escape(s: str) -> str:
    return "".join(_TEX_ESC.get(ch, ch) for ch in str(s))


def to_markdown(fdf: pd.DataFrame) -> str:
    cols = [str(c) for c in fdf.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in fdf.iterrows():
        lines.append("| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in r) + " |")
    return "\n".join(lines)


def to_latex(fdf: pd.DataFrame, caption: str = "", label: str = "") -> str:
    cols = [str(c) for c in fdf.columns]
    align = "l" + "r" * (len(cols) - 1)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in fdf.iterrows():
        row = " & ".join(tex_escape(str(v).replace("\n", " ")) for v in r)
        if row.startswith("["):  # else \\ or \midrule would read "[...]" as its optional argument
            row = "{}" + row
        lines.append(row + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        lines.append(rf"\caption{{{tex_escape(caption)}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, d: Path, stem: str, caption: str = "", label: str = "",
                digits: dict[str, int] | None = None, notes: list[str] | None = None,
                tex_columns: list[str] | None = None) -> dict[str, Path]:
    """Write <stem>.csv (raw values), <stem>.md and <stem>.tex (formatted)."""
    d.mkdir(parents=True, exist_ok=True)
    paths = {"csv": d / f"{stem}.csv", "md": d / f"{stem}.md", "tex": d / f"{stem}.tex"}
    df.to_csv(paths["csv"], index=False, encoding="utf-8")
    fdf = format_df(df, digits)
    md = []
    if caption:
        md += [f"## {caption}", ""]
    md.append(to_markdown(fdf))
    if notes:
        md += [""] + [f"- {n}" for n in notes]
    paths["md"].write_text("\n".join(md) + "\n", encoding="utf-8")
    tdf = fdf[tex_columns] if tex_columns else fdf
    paths["tex"].write_text(to_latex(tdf, caption, label), encoding="utf-8")
    return paths


def ci_str(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    if any(math.isnan(x) for x in (mean, lo, hi)):
        return "–"
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def pp_str(diff: float, lo: float, hi: float) -> str:
    """Difference in percentage points with CI."""
    if any(math.isnan(x) for x in (diff, lo, hi)):
        return "–"
    return f"{100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def p_str(p: float) -> str:
    if p is None or math.isnan(p):
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def norm_name(s: str) -> str:
    """Lower case, ё→е, letters and digits only (for name comparison)."""
    s = str(s or "").lower().replace("ё", "е")
    return re.sub(r"[^0-9a-zа-я]+", "", s)


def parse_labels(items: list[str] | None) -> dict[str, str]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"expected RUN=LABEL, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out
