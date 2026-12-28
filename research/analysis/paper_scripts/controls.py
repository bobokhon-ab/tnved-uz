"""Paired Hit@k / MRR / set-size-matched comparisons for the control baselines B9, B10 (Dec 24, 2026)."""
import json
import numpy as np
from research.analysis._common import load_run, paired_test, mcnemar_test

RUNS = {"v2": "v2_noex_test", "B9": "b9_codelist_test", "B10": "b10_flat_test", "B7": "b7_sonnet56_test", "B9h": "b9h_codelist_test"}
runs = {k: load_run(v) for k, v in RUNS.items()}
gold = runs["v2"].gold  # pair_id -> gold code
ids = sorted(gold)
ranked = {k: {p.pair_id: list(p.ranked_codes) for p in r.preds} for k, r in runs.items()}
sel = {k: {p.pair_id: list(p.selected_codes or p.ranked_codes) for p in r.preds} for k, r in runs.items()}

def g(pid):
    x = gold[pid]
    return x if isinstance(x, str) else getattr(x, "code", x)

def hitk(name, k):
    return np.array([float(g(i) in ranked[name].get(i, [])[:k]) for i in ids])

def hitset(name):
    return np.array([float(g(i) in sel[name].get(i, [])) for i in ids])

def rr(name):
    out = []
    for i in ids:
        r = ranked[name].get(i, [])
        out.append(1.0 / (r.index(g(i)) + 1) if g(i) in r else 0.0)
    return np.array(out)

res = {"n": len(ids), "runs": RUNS}
for a, b in [("B9", "v2"), ("B10", "v2"), ("B9", "B7"), ("B9h", "v2"), ("B9h", "B9")]:
    d = {}
    for k in (1, 2, 3, 5, 10):
        d[f"hit@{k}"] = {"a": hitk(a, k).mean(), "b": hitk(b, k).mean(), **paired_test(hitk(a, k), hitk(b, k))}
    d["hit_set"] = {"a": hitset(a).mean(), "b": hitset(b).mean(), **paired_test(hitset(a), hitset(b)),
                    "mcnemar_p": mcnemar_test(hitset(a) > 0, hitset(b) > 0)["p"]}
    d["mrr"] = {"a": rr(a).mean(), "b": rr(b).mean(), **paired_test(rr(a), rr(b))}
    res[f"{a}_minus_{b}"] = d
# B9 details: queries where step 1 gave no 2022 subtree, and gold 6-digit among B9's prefixes
preds9 = {p.pair_id: p for p in runs["B9"].preds}
res["B9_fallback_b7"] = sum(1 for p in preds9.values() if p.extras.get("fallback_b7"))
res["B9_gold_in_subtree"] = float(np.mean([any(g(i).startswith(x) for x in preds9[i].extras.get("prefixes", [])) for i in ids]))
res["B9_set_size_mean"] = float(np.mean([len(sel["B9"][i]) for i in ids]))
res["B9h_set_size_mean"] = float(np.mean([len(sel["B9h"][i]) for i in ids]))
res["B9h_errors"] = sum(1 for p in runs["B9h"].preds if p.error)
res["B10_no_code"] = sum(1 for p in runs["B10"].preds if p.error)
preds10 = {p.pair_id: p for p in runs["B10"].preds}
res["B10_gold_in_pool"] = float(np.mean([g(i) in preds10[i].extras.get("pool", []) for i in ids]))
json.dump(res, open("runs/_analysis/controls/controls.json", "w"), indent=1, default=float)
for k, v in res.items():
    if isinstance(v, dict) and "hit_set" in v:
        print(k)
        for m, x in v.items():
            print(f"  {m:8s} a={x['a']:.3f} b={x['b']:.3f} d={100*x['diff']:+.1f} [{100*x['lo']:+.1f},{100*x['hi']:+.1f}] p={x['p']:.4f}" + (f" mcn={x['mcnemar_p']:.4g}" if 'mcnemar_p' in x else ""))
    elif k not in ("runs",):
        print(k, v)
