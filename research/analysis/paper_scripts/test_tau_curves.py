"""Test tau sweep (post hoc, offline from stored scores) for v2 and B9: HitRate against mean set size, max 5.

tau was not chosen on test; these curves only show both designs at every set size (figure fig:setsize).
Set rule: research/systems/v2.py select_set (score >= tau x top score, at most 5 codes).
v2 scores: extras.code_scores (dict, top 10, rounded to 4 digits); B9 scores: extras.step2_codes.
The rounding flips the set rule on items near the threshold (25 items at tau 0.1: size 3.28, not 3.30).
So at tau 0.1 (the run's own tau) v2 uses the stored selected_codes, which are exact.
At other taus v2 uses the rounded scores; "n_borderline" counts items with a code within 1e-4 of the threshold.

Usage: PYTHONPATH=. uv run python research/analysis/paper_scripts/test_tau_curves.py
Output: runs/_analysis/tau_match/test_tau_curves.json
"""
import json

from research.analysis.tau_match import MAX_SET, OUT, TAUS, gold, hit_size, load, sets_at
from research.systems.v2 import select_set

CHECKS = {("v2", 0.1): (0.778, 3.30), ("B9", 0.1): (0.710, 1.85), ("B9", 0.01): (0.802, 3.48)}


V2_RUN_TAU = 0.1  # runs/v2_noex_test/config.json select_tau


def v2_sets(preds, tau):
    if tau == V2_RUN_TAU:
        return {pid: list(d.get("selected_codes") or []) for pid, d in preds.items()}
    res = {}
    for pid, d in preds.items():
        score = {c: float(s) for c, s in ((d.get("extras") or {}).get("code_scores") or {}).items()}
        ranked = d.get("ranked_codes") or []
        res[pid] = select_set(ranked, score, tau, MAX_SET) if score else list(d.get("selected_codes") or [])
    return res


def n_borderline(preds, tau):
    n = 0
    for d in preds.values():
        score = {c: float(s) for c, s in ((d.get("extras") or {}).get("code_scores") or {}).items()}
        ranked = d.get("ranked_codes") or []
        if not score or not ranked:
            continue
        top = score.get(ranked[0], 0.0)
        n += any(abs(score.get(c, 0.0) - tau * top) <= 1e-4 for c in ranked[: MAX_SET + 1])
    return n


def main() -> int:
    g = gold("test")
    v2, b9 = load("v2_noex_test"), load("b9_codelist_test")
    out = {"note": "test tau sweep, post hoc; tau was not chosen on test; max_set 5", "max_set": MAX_SET}
    for name, fn in [("v2", lambda t: v2_sets(v2, t)), ("B9", lambda t: sets_at(b9, "step2_codes", t))]:
        pts = []
        for t in TAUS:
            h, s = hit_size(fn(t), g)
            pt = {"tau": t, "size": round(s, 2), "hit": round(float(h.mean()), 3)}
            if name == "v2":
                pt["n_borderline"] = 0 if t == V2_RUN_TAU else n_borderline(v2, t)
            pts.append(pt)
            print(f"{name} tau {t}: size {s:.2f}, HitRate {h.mean():.3f}", pt.get("n_borderline", ""))
        out[name] = pts
    bad = []
    for (name, t), (hit, size) in CHECKS.items():
        p = next(p for p in out[name] if p["tau"] == t)
        if (p["hit"], p["size"]) != (hit, size):
            bad.append(f"{name} tau {t}: got {p['hit']}/{p['size']}, want {hit}/{size}")
    out["sanity_ok"] = not bad
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "test_tau_curves.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("sanity checks:", "ok" if not bad else "; ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
