"""Free check after panel 4 (R1, R6): results on the test items whose gold code is still in the current list.
Current list = customs site list (Dec 2026); codes missing there: runs/_analysis/drift/drift_label_codes.csv.
Usage: PYTHONPATH=. uv run python research/analysis/paper_scripts/current_list_subset.py
Output: runs/_analysis/free_checks/current_list_subset.json
"""
import csv, json
import numpy as np
g = {r["pair_id"]: r["code"] for r in csv.DictReader(open("processed/splits/test.csv", encoding="utf-8"))}
ids = sorted(g)
gone = {r["code"] for r in csv.DictReader(open("runs/_analysis/drift/drift_label_codes.csv", encoding="utf-8"))}
keep = np.array([g[i] not in gone for i in ids])
RUNS = {"v2": "v2_noex_test", "B9": "b9_codelist_test", "B9sh": "b9sh_codelist_test", "B9h": "b9h_codelist_test",
        "B10": "b10_flat_test", "A3": "a3_haikuanalysis_test", "B7": "b7_sonnet56_test"}
out = {"n_all": len(ids), "n_current": int(keep.sum())}
for k, r in RUNS.items():
    p = {json.loads(l)["pair_id"]: json.loads(l) for l in open(f"runs/{r}/predictions.jsonl", encoding="utf-8")}
    s = np.array([g[i] in (p[i].get("selected_codes") or []) for i in ids])
    h1 = np.array([(p[i].get("ranked_codes") or [None])[0] == g[i] for i in ids])
    out[k] = {"set_all": round(float(s.mean()), 3), "set_current": round(float(s[keep].mean()), 3), "set_gone": round(float(s[~keep].mean()), 3),
              "hit1_all": round(float(h1.mean()), 3), "hit1_current": round(float(h1[keep].mean()), 3)}
json.dump(out, open("runs/_analysis/free_checks/current_list_subset.json", "w"), indent=2)
for k, v in out.items(): print(k, v)
