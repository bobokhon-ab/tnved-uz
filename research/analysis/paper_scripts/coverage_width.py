"""Free check after the draft-g skeptic review: coverage at heading level and number of codes shown.
Tree (v2, A3): gold heading in the beam; codes shown = all 2022 codes of the beam headings.
Code list (B9, B9h): gold heading among the 4-digit parts of the step-1 prefixes; codes shown = n_subtree_codes.
Usage: PYTHONPATH=. uv run python research/analysis/paper_scripts/coverage_width.py
Output: runs/_analysis/free_checks/coverage_width.json
"""
import csv, json
from collections import Counter
import numpy as np
g = {r["pair_id"]: r["code"] for r in csv.DictReader(open("processed/splits/test.csv", encoding="utf-8"))}
ids = sorted(g)
def load(r): return {json.loads(l)["pair_id"]: json.loads(l) for l in open(f"runs/{r}/predictions.jsonl", encoding="utf-8")}
nh = Counter(r["code"][:4] for r in csv.DictReader(open("processed/reference/codes.csv", encoding="utf-8")) if len(r["code"]) == 10)
out = {}
for name, run in [("v2", "v2_noex_test"), ("A3", "a3_haikuanalysis_test")]:
    p = load(run); hs = {i: {str(b.get("heading"))[:4] for b in p[i]["extras"].get("beams") or []} for i in ids}
    out[name] = {"heading_cov": round(float(np.mean([g[i][:4] in hs[i] for i in ids])), 3),
                 "codes_shown": round(float(np.mean([sum(nh[h] for h in hs[i]) for i in ids])), 1)}
for name, run in [("B9", "b9_codelist_test"), ("B9h", "b9h_codelist_test")]:
    p = load(run)
    out[name] = {"heading_cov": round(float(np.mean([g[i][:4] in {q[:4] for q in p[i]["extras"].get("prefixes") or []} for i in ids])), 3),
                 "codes_shown": round(float(np.mean([p[i]["extras"].get("n_subtree_codes") or 0 for i in ids])), 1)}
# Source of the gold heading in the beam (tree): headings of the top-20 retrieved codes (retrieval_top) and/or
# the headings that the analysis model proposed from its own knowledge (llm_headings). The top-100 retrieval
# headings are not logged, so "retrieval" here is a lower bound.
for name, run in [("v2", "v2_noex_test"), ("A3", "a3_haikuanalysis_test")]:
    p = load(run); c = {"in_beam": 0, "retrieval_top20": 0, "llm_only": 0, "neither": 0}
    for i in ids:
        e = p[i]["extras"]; h = g[i][:4]
        if h not in {str(b.get("heading"))[:4] for b in e.get("beams") or []}: continue
        c["in_beam"] += 1
        if h in {str(x)[:4] for x in e.get("retrieval_top") or []}: c["retrieval_top20"] += 1
        elif h in {str(x)[:4] for x in e.get("llm_headings") or []}: c["llm_only"] += 1
        else: c["neither"] += 1
    out[name]["gold_heading_source"] = c
json.dump(out, open("runs/_analysis/free_checks/coverage_width.json", "w"), indent=2); print(out)
