"""Free checks after panel 3 (no API calls).
1) Coverage: share of test items whose gold code is in the codes a system's decision model sees, and HitRate given coverage.
   v2: gold heading in the beam (all codes of beam headings are shown). B10: gold in the flat pool of 50.
   B9/B9sh: gold under one of the step-1 prefixes. Sets at tau 0.1 (Table 4) and at the matched tau (Table 6).
2) B7 with invalid codes removed: Hit@k and MRR of B7's ranked list kept to 2022 codes, against B9 and v2.
"""
import csv, json, sys
import numpy as np
sys.path.insert(0, ".")
from research.analysis.tau_match import sets_at
from research.systems._baseline_utils import valid_codes
g = {r["pair_id"]: r["code"] for r in csv.DictReader(open("processed/splits/test.csv", encoding="utf-8"))}
ids = sorted(g)
def load(run): return {json.loads(l)["pair_id"]: json.loads(l) for l in open(f"runs/{run}/predictions.jsonl", encoding="utf-8")}
tm = {r["system"].split(" ")[0]: r["tau"] for r in json.load(open("runs/_analysis/tau_match/tau_match.json"))["rows"]}
out = {}
def cov_report(name, preds, covered, field=None, tau_m=None):
    cov = np.array([covered(preds[i], g[i]) for i in ids])
    sel = {i: preds[i].get("selected_codes") or [] for i in ids}
    hit = np.array([g[i] in sel[i] for i in ids])
    r = {"coverage": cov.mean(), "hit_tau_own": hit.mean(), "hit_given_cov_tau_own": hit[cov].mean()}
    if field and tau_m is not None:
        sm = sets_at(preds, field, tau_m); hm = np.array([g[i] in sm[i] for i in ids])
        r.update(tau_matched=tau_m, hit_matched=hm.mean(), hit_given_cov_matched=hm[cov].mean())
    out[name] = {k: round(float(v), 3) for k, v in r.items()}
v2 = load("v2_noex_test")
def v2cov(p, y):
    beams = (p.get("extras") or {}).get("beams") or []
    heads = set()
    for b in beams:
        h = b.get("heading") if isinstance(b, dict) else (b[0] if isinstance(b, (list, tuple)) else b)
        heads.add(str(h)[:4])
    return y[:4] in heads
cov_report("v2", v2, v2cov)
b10 = load("b10_flat_test")
cov_report("B10", b10, lambda p, y: y in ((p.get("extras") or {}).get("pool") or []), "codes", tm["B10"])
for name, run in [("B9", "b9_codelist_test"), ("B9sh", "b9sh_codelist_test")]:
    pr = load(run)
    cov_report(name, pr, lambda p, y: any(y.startswith(q) for q in (p.get("extras") or {}).get("prefixes") or []), "step2_codes", tm[name])
# 2) B7 valid-only
V = valid_codes()
def rank_metrics(lists):
    r = {}
    for k in (1, 3, 5, 10): r[f"hit@{k}"] = float(np.mean([g[i] in lists[i][:k] for i in ids]))
    r["mrr"] = float(np.mean([1 / (lists[i].index(g[i]) + 1) if g[i] in lists[i] else 0 for i in ids]))
    return {k: round(v, 3) for k, v in r.items()}
b7 = load("b7_sonnet56_test")
out["B7_raw"] = rank_metrics({i: b7[i].get("ranked_codes") or [] for i in ids})
out["B7_valid_only"] = rank_metrics({i: [c for c in (b7[i].get("ranked_codes") or []) if c in V] for i in ids})
out["B9"] = {**out["B9"], **rank_metrics({i: load("b9_codelist_test")[i].get("ranked_codes") or [] for i in ids})} if False else out["B9"]
b9 = load("b9_codelist_test"); out["B9_rank"] = rank_metrics({i: b9[i].get("ranked_codes") or [] for i in ids})
out["v2_rank"] = rank_metrics({i: v2[i].get("ranked_codes") or [] for i in ids})
json.dump(out, open("runs/_analysis/free_checks/coverage_and_b7valid.json", "w"), indent=2)
for k, v in out.items(): print(k, v)
