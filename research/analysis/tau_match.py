"""Matched set size for the control baselines (post hoc, decided 26 Dec 2026 before any dev result).

Rule: for each control X, pick tau (max_set 5, same set rule as v2) on the dev split so that the mean
dev set size of X is closest to v2's dev set size (3.26, run v2c3_noex_dev200, tau 0.1 / max 5).
Then apply that tau to X's stored test scores, offline (no new calls), and compare with v2 on test.

Usage: PYTHONPATH=. uv run python research/analysis/tau_match.py
Output: runs/_analysis/tau_match/tau_match.{md,json}
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from research.systems.v2 import select_set

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "_analysis" / "tau_match"
TAUS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5]
MAX_SET = 5
V2_DEV_SIZE = 3.26  # runs/_analysis/calibration_dev/sweep_v2c3_noex_dev200.txt (tau 0.1, max 5)
V2_TEST = "v2_noex_test"
CONTROLS = {  # name: (dev run, test run, score field in extras)
    "B9 (Sonnet + code list)": ("b9_codelist_dev200", "b9_codelist_test", "step2_codes"),
    "B9sh (Sonnet step 1 + Haiku step 2)": ("b9sh_codelist_dev", "b9sh_codelist_test", "step2_codes"),
    "B10 (flat selection)": ("b10_flat_dev", "b10_flat_test", "codes"),
}
SEED, N_BOOT = 42, 10_000


def gold(split: str) -> dict[str, str]:
    with open(ROOT / "processed" / "splits" / f"{split}.csv", encoding="utf-8") as f:
        return {r["pair_id"]: r["code"] for r in csv.DictReader(f)}


def load(run: str) -> dict[str, dict]:
    out = {}
    with open(ROOT / "runs" / run / "predictions.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["pair_id"]] = d
    return out


def sets_at(preds: dict[str, dict], field: str, tau: float) -> dict[str, list[str]]:
    res = {}
    for pid, d in preds.items():
        items = (d.get("extras") or {}).get(field) or []
        score = {c: float(s) for c, s in items}
        ranked = d.get("ranked_codes") or []
        res[pid] = select_set(ranked, score, tau, MAX_SET) if score else list(d.get("selected_codes") or [])
    return res


def hit_size(sets: dict[str, list[str]], g: dict[str, str]) -> tuple[np.ndarray, float]:
    ids = sorted(g)
    hits = np.array([g[i] in sets.get(i, []) for i in ids], dtype=float)
    size = float(np.mean([len(sets.get(i, [])) for i in ids]))
    return hits, size


def paired_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    d = a - b
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    g_dev, g_test = gold("dev"), gold("test")
    v2 = load(V2_TEST)
    v2_hits, v2_size = hit_size({k: d.get("selected_codes") or [] for k, d in v2.items()}, g_test)
    rows, lines = [], ["# Controls at matched set size (post hoc)", "",
                       f"Rule: tau on dev (max {MAX_SET}) with mean set size closest to v2 dev ({V2_DEV_SIZE}); "
                       "applied offline to stored test scores. Paired bootstrap 10,000, seed 42.", "",
                       f"v2 test: HitRate {v2_hits.mean():.3f}, mean set {v2_size:.2f}", ""]
    for name, (dev_run, test_run, field) in CONTROLS.items():
        if not all((ROOT / "runs" / r / "predictions.jsonl").exists() for r in (dev_run, test_run)):
            lines.append(f"- {name}: run {dev_run} or {test_run} missing, skipped")
            continue
        dev = load(dev_run)
        sweep = []
        for t in TAUS:
            h, s = hit_size(sets_at(dev, field, t), g_dev)
            sweep.append((t, float(h.mean()), s))
        tau = min(sweep, key=lambda x: (abs(x[2] - V2_DEV_SIZE), -x[0]))[0]
        test = load(test_run)
        h_old, s_old = hit_size(sets_at(test, field, 0.1), g_test)
        h_new, s_new = hit_size(sets_at(test, field, tau), g_test)
        d, lo, hi = paired_ci(h_new, v2_hits)
        rows.append({"system": name, "dev_sweep": sweep, "tau": tau, "test_hit_tau01": h_old.mean(),
                     "test_size_tau01": s_old, "test_hit_matched": h_new.mean(), "test_size_matched": s_new,
                     "minus_v2_pp": 100 * d, "ci_pp": [100 * lo, 100 * hi]})
        lines += [f"## {name}", "", "| tau | dev HitRate | dev mean set |", "|---|---|---|"]
        lines += [f"| {t} | {h:.3f} | {s:.2f} |" for t, h, s in sweep]
        lines += ["", f"- chosen tau: {tau}",
                  f"- test at tau 0.1: HitRate {h_old.mean():.3f}, set {s_old:.2f}",
                  f"- test at chosen tau: HitRate {h_new.mean():.3f}, set {s_new:.2f}",
                  f"- minus v2: {100*d:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]", ""]
    (OUT / "tau_match.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "tau_match.json").write_text(json.dumps({"v2_test_hit": v2_hits.mean(), "v2_test_size": v2_size,
                                                    "rows": rows}, indent=2), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
