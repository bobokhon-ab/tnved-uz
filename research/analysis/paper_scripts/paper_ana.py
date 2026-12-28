"""Extra numbers for paper section 7 (Analysis). Free, local, reads saved predictions only.

    PYTHONHASHSEED=0 uv run python runs/_analysis/paper_ana/compute.py
Writes runs/_analysis/paper_ana/paper_ana.json (+ prints it).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.eval import metrics as M
from research.common.schema import read_predictions

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"
SPL = ROOT / "processed" / "splits"
OUT = ROOT / "runs" / "_analysis" / "paper_ana" / "paper_ana.json"


def preds(run):
    d = {}
    for p in read_predictions(RUNS / run / "predictions.jsonl"):
        d[p.pair_id] = p
    return d


def ci(v):
    m, lo, hi = M.bootstrap_ci(np.asarray(v, dtype=float))
    return [round(m, 4), round(lo, 4), round(hi, 4)]


def pq(run, gold):
    return M.per_query(preds(run), gold).set_index("pair_id")


def paired(a, b):
    r = M.paired_bootstrap(np.asarray(a, float), np.asarray(b, float))
    mc = M.mcnemar(np.asarray(a, bool), np.asarray(b, bool))
    return {"paired": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in r.items()},
            "mcnemar": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in mc.items()}}


res = {}
test = pd.read_csv(SPL / "test.csv", dtype=str, keep_default_na=False)
gold = dict(zip(test.pair_id, test.code))
codes22 = set(pd.read_csv(ROOT / "processed/reference/codes.csv", dtype=str)["code"])
from research.analysis.drift import load_site
site = set(load_site()["code"])

# ---------------------------------------------------------------- B8 clean subset
fl = pd.read_csv(RUNS / "_analysis/b8_leak/b8_exa_test_flags.csv", dtype=str)
for c in ("text_leak", "gold_in_results", "any_leak"):
    fl[c] = fl[c] == "True"
groups = {"all": fl["pair_id"].tolist(), "clean": fl.loc[~fl.any_leak, "pair_id"].tolist(),
          "gold_in_results": fl.loc[fl.gold_in_results, "pair_id"].tolist(),
          "text_leak": fl.loc[fl.text_leak, "pair_id"].tolist(),
          "any_leak": fl.loc[fl.any_leak, "pair_id"].tolist()}
runs = {"b8": "b8_exa_test", "b7": "b7_sonnet56_test", "v2": "v2_noex_test"}
tabs = {k: pq(r, gold) for k, r in runs.items()}
b8 = {}
for g, ids in groups.items():
    b8[g] = {"n": len(ids)}
    for k, t in tabs.items():
        b8[g][k] = {"hit": ci(t.loc[ids, "hit"]), "hit6": ci(t.loc[ids, "hit6"])}
    b8[g]["b8_minus_b7"] = paired(tabs["b8"].loc[ids, "hit"], tabs["b7"].loc[ids, "hit"])
    b8[g]["v2_minus_b8"] = paired(tabs["v2"].loc[ids, "hit"], tabs["b8"].loc[ids, "hit"])
res["b8_subsets"] = b8

# ---------------------------------------------------------------- B7/B8 code validity
val = {}
for k in ("b7", "b8"):
    P = preds(runs[k])
    ret = [c for p in P.values() for c in (p.returned or [])]
    top = [p.ranked_codes[0] for p in P.values() if p.ranked_codes]
    val[k] = {
        "returned_codes": len(ret),
        "returned_not_in_2022": sum(c not in codes22 for c in ret),
        "returned_not_in_2022_but_in_site": sum((c not in codes22) and (c in site) for c in ret),
        "returned_not_in_either": sum((c not in codes22) and (c not in site) for c in ret),
        "returned_not_10_digits": sum(not (len(c) == 10 and c.isdigit()) for c in ret),
        "top1_n": len(top),
        "top1_not_in_2022": sum(c not in codes22 for c in top),
        "top1_not_in_2022_but_in_site": sum((c not in codes22) and (c in site) for c in top),
        "queries_any_returned_not_in_2022": sum(any(c not in codes22 for c in (p.returned or [])) for p in P.values()),
        "top1_6digit_right_10digit_wrong": int(sum(bool(p.ranked_codes) and p.ranked_codes[0][:6] == gold[p.pair_id][:6]
                                                   and p.ranked_codes[0] != gold[p.pair_id] for p in P.values())),
        "top1_6digit_right_10digit_wrong_not_in_2022": int(sum(bool(p.ranked_codes) and p.ranked_codes[0][:6] == gold[p.pair_id][:6]
                                                               and p.ranked_codes[0] != gold[p.pair_id] and p.ranked_codes[0] not in codes22
                                                               for p in P.values())),
        "n_queries": len(P),
    }
v2P = preds("v2_noex_test")
val["v2"] = {"returned_not_in_2022": sum(c not in codes22 for p in v2P.values() for c in (p.returned or []))}
res["code_validity"] = val

# ---------------------------------------------------------------- repeated goods
rw = pd.read_csv(SPL / "rw_raw.csv", dtype=str, keep_default_na=False)
t_by_text = {}
for pid, txt in zip(test.pair_id, test.text):
    t_by_text.setdefault(txt, []).append(pid)
mapping, amb, nomatch = {}, 0, 0
for rid, txt in zip(rw.pair_id, rw.text):
    m = t_by_text.get(txt, [])
    if len(m) == 1:
        mapping[rid] = m[0]
    elif len(m) > 1:
        amb += 1
    else:
        nomatch += 1
rwgold = dict(zip(rw.pair_id, rw.code))
same_gold = sum(rwgold[r] == gold[t] for r, t in mapping.items())
rep = pq("v2_repeat_rwraw", rwgold)
noex = tabs["v2"]
ids = list(mapping)
a = rep.loc[ids]
b = noex.loc[[mapping[i] for i in ids]]
RP = preds("v2_repeat_rwraw")
gold_in_ex = sum(rwgold[i] in [e[0] for e in (RP[i].extras.get("examples") or [])] for i in ids)
res["repeat"] = {
    "n_rw": len(rw), "mapped": len(mapping), "ambiguous": amb, "no_match": nomatch, "same_gold": same_gold,
    "with_ex": {"hit": ci(a.hit), "hit1": ci(a.hit_at_1), "set": float(a.set_size.mean()), "hit6": ci(a.hit6)},
    "without": {"hit": ci(b.hit), "hit1": ci(b.hit_at_1), "set": float(b.set_size.mean()), "hit6": ci(b.hit6)},
    "diff_hit": paired(a.hit.values, b.hit.values),
    "diff_hit1": paired(a.hit_at_1.values, b.hit_at_1.values),
    "gold_in_examples": gold_in_ex,
}
# new goods: v2_ex_test examples
EX = preds("v2_ex_test")
res["new_goods_examples"] = {
    "n": len(EX),
    "gold_code_in_examples": sum(gold[p] in [e[0] for e in (q.extras.get("examples") or [])] for p, q in EX.items()),
    "gold_heading_in_examples": sum(gold[p][:4] in [e[0][:4] for e in (q.extras.get("examples") or [])] for p, q in EX.items()),
}

# ---------------------------------------------------------------- maybe_truncated stratum
tr = test.set_index("pair_id")["maybe_truncated"] == "True"
v1t = pq("v1_mini_test", gold)
res["truncated"] = {"n_true": int(tr.sum())}
for k, t in (("v2", noex), ("v1", v1t), ("b7", tabs["b7"]), ("b8", tabs["b8"])):
    res["truncated"][k] = {"trunc": ci(t.loc[tr[tr].index, "hit"]), "not_trunc": ci(t.loc[tr[~tr].index, "hit"])}

OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
print(json.dumps(res, indent=1, ensure_ascii=False, default=str))

# ---------------------------------------------------------------- rewrite subset (308) vs rest of test
rw_test_ids = set(mapping.values())
rest = [p for p in test.pair_id if p not in rw_test_ids]
sub = sorted(rw_test_ids)
res["rw_subset"] = {"n_sub": len(sub), "n_rest": len(rest)}
for k, t in (("v2", noex), ("v1", v1t), ("b7", tabs["b7"]), ("b8", tabs["b8"])):
    res["rw_subset"][k] = {"sub": ci(t.loc[sub, "hit"]), "rest": ci(t.loc[rest, "hit"])}
    if k != "v2":
        res["rw_subset"][k]["v2_minus_sub"] = paired(noex.loc[sub, "hit"], t.loc[sub, "hit"])
        res["rw_subset"][k]["v2_minus_rest"] = paired(noex.loc[rest, "hit"], t.loc[rest, "hit"])

# ---------------------------------------------------------------- v1 flags, exact counts
v1e = pd.read_csv(RUNS / "_analysis/errors/v1_test_per_query.csv", dtype=str)
miss = v1e.hit != "True"
res["v1_flags"] = {"misses": int(miss.sum()),
                   "miss_gold_in_candidates": int(((v1e.gold_in_candidates == "True") & miss).sum()),
                   "miss_gold_not_in_candidates": int(((v1e.gold_in_candidates == "False") & miss).sum()),
                   "miss_gold_forbidden": int(((v1e.gold_forbidden == "True") & miss).sum()),
                   "all_gold_in_candidates": int((v1e.gold_in_candidates == "True").sum())}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
print(json.dumps({k: res[k] for k in ("rw_subset", "v1_flags")}, indent=1))
