"""Free check after panel 4 (R4): design effect when every step uses Haiku 5.5.
A3 (v2 tree design, Haiku 5.5 for analysis and decisions) minus B9h (code-list design, Haiku 5.5 in both steps).
Fixed k (Hit@1/3/5/10, MRR) and set HitRate at each system's own tau 0.1; coverage of the gold code.
No dev run of B9h exists for a matched tau, so set sizes differ: read set HitRate with the set size.
Usage: PYTHONPATH=. uv run python research/analysis/paper_scripts/a3_minus_b9h.py
Output: runs/_analysis/free_checks/a3_minus_b9h.json
"""
import csv, json
import numpy as np
SEED, N_BOOT = 42, 10_000
g = {r["pair_id"]: r["code"] for r in csv.DictReader(open("processed/splits/test.csv", encoding="utf-8"))}
ids = sorted(g)
def load(run): return {json.loads(l)["pair_id"]: json.loads(l) for l in open(f"runs/{run}/predictions.jsonl", encoding="utf-8")}
def ci(a, b):
    rng = np.random.default_rng(SEED); d = a.astype(float) - b.astype(float)
    bt = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return [round(100 * float(d.mean()), 1), round(100 * float(np.percentile(bt, 2.5)), 1), round(100 * float(np.percentile(bt, 97.5)), 1)]
def metrics(p):
    rk = {i: p[i].get("ranked_codes") or [] for i in ids}
    m = {f"hit@{k}": np.array([g[i] in rk[i][:k] for i in ids]) for k in (1, 3, 5, 10)}
    m["mrr"] = np.array([1 / (rk[i].index(g[i]) + 1) if g[i] in rk[i] else 0.0 for i in ids])
    m["set_hit"] = np.array([g[i] in (p[i].get("selected_codes") or []) for i in ids])
    m["set_size"] = np.array([len(p[i].get("selected_codes") or []) for i in ids])
    return m
a3, b9h = load("a3_haikuanalysis_test"), load("b9h_codelist_test")
ma, mb = metrics(a3), metrics(b9h)
out = {"A3": {k: round(float(v.mean()), 3) for k, v in ma.items()}, "B9h": {k: round(float(v.mean()), 3) for k, v in mb.items()},
       "A3_minus_B9h": {k: ci(ma[k], mb[k]) for k in ma if k != "set_size"}}
cov_a3 = np.array([g[i][:4] in {str(b.get("heading"))[:4] for b in (a3[i].get("extras") or {}).get("beams") or []} for i in ids])
cov_b = np.array([any(g[i].startswith(q) for q in (b9h[i].get("extras") or {}).get("prefixes") or []) for i in ids])
out["coverage"] = {"A3": round(float(cov_a3.mean()), 3), "B9h": round(float(cov_b.mean()), 3)}
both = cov_a3 & cov_b
from math import comb
def mcn(a, b):
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum()); n = n10 + n01; k = min(n10, n01)
    return n10, n01, float(f"{min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n):.2g}") if n else 1.0
out["joint"] = {"both": int(both.sum()), "A3_only": int((cov_a3 & ~cov_b).sum()), "B9h_only": int((~cov_a3 & cov_b).sum()),
                "set_diff": ci(ma["set_hit"][both], mb["set_hit"][both]), "mcnemar_set": mcn(ma["set_hit"][both], mb["set_hit"][both]),
                "hit1_diff": ci(ma["hit@1"][both], mb["hit@1"][both]),
                "A3_size": round(float(ma["set_size"][both].mean()), 2), "B9h_size": round(float(mb["set_size"][both].mean()), 2), "A3_set": round(float(ma["set_hit"][both].mean()), 3), "B9h_set": round(float(mb["set_hit"][both].mean()), 3),
                "A3_hit1": round(float(ma["hit@1"][both].mean()), 3), "B9h_hit1": round(float(mb["hit@1"][both].mean()), 3)}
json.dump(out, open("runs/_analysis/free_checks/a3_minus_b9h.json", "w"), indent=2)
for k, v in out.items(): print(k, v)
