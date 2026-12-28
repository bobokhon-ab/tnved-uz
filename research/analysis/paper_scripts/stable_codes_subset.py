"""Results on the test items whose gold code is stable: in both code lists with the same name.

Free, local, reads saved predictions and the two code lists only. No API calls.

    PYTHONPATH=. uv run python research/analysis/paper_scripts/stable_codes_subset.py

Lists: 2022 = processed/reference/codes.csv; current = customs site list (research.analysis.drift.load_site).
Name status: research.analysis.drift.name_status (same definition as drift_summary: 11,435 same, 143 cut on
site, 396 different among kept codes). Status of a gold code:
    gone       not in the current list (or not in the 2022 list)
    renamed    in both lists, name status "different"
    cut        in both lists, the site name is a strict prefix of the 2022 name ("cut_on_site")
    same       in both lists, same normalized name
Stable subset (main) = same + cut, as in drift_summary, where "renamed" counts only "different".
Strict subset = same only (also drops cut names).
HitRate = gold in selected_codes; Hit@1 = ranked_codes[0] is gold. Δ = v2 − X in points, paired bootstrap
(_common.paired_test, 10,000 resamples, seed 42, sorted pair_id order) and exact McNemar (_common.mcnemar_test).
Writes runs/_analysis/free_checks/stable_codes_subset.json.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from research.analysis._common import load_codes_2022, load_run, load_split_df, mcnemar_test, paired_test
from research.analysis.drift import load_site, name_status

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs" / "_analysis" / "free_checks" / "stable_codes_subset.json"
RUNS = {"v2": "v2_noex_test", "A3": "a3_haikuanalysis_test", "B7": "b7_sonnet56_test", "B9": "b9_codelist_test",
        "B9sh": "b9sh_codelist_test", "B9h": "b9h_codelist_test", "B10": "b10_flat_test"}


def main() -> None:
    c22 = load_codes_2022().drop_duplicates("code").set_index("code")
    site = load_site().set_index("code")
    test = load_split_df("test")
    gold = dict(zip(test.pair_id, test.code))
    ids = sorted(gold)

    def status(c: str) -> str:
        if c not in c22.index or c not in site.index:
            return "gone"
        heads = (c22.at[c, "heading_name"], site.at[c, "ZNAK_4"] if "ZNAK_4" in site.columns else "")
        st = name_status(c22.at[c, "full_name"], site.at[c, "ZNAK_10"], heads)
        return {"same": "same", "cut_on_site": "cut", "different": "renamed"}[st]

    st = {c: status(c) for c in set(gold.values())}
    item_st = np.array([st[gold[i]] for i in ids])
    masks = {"all": np.ones(len(ids), bool), "stable (same + cut)": np.isin(item_st, ["same", "cut"]),
             "strict (same only)": item_st == "same", "renamed": item_st == "renamed", "gone": item_st == "gone"}

    hit, h1 = {}, {}
    for k, rid in RUNS.items():
        run = load_run(rid)
        p = {x.pair_id: x for x in run.preds}
        assert set(p) == set(ids), k
        hit[k] = np.array([gold[i] in set(p[i].selected_codes or []) for i in ids])
        h1[k] = np.array([bool(p[i].ranked_codes) and p[i].ranked_codes[0] == gold[i] for i in ids])

    subsets = {}
    for name, m in masks.items():
        r = {"n": int(m.sum()),
             "hitrate": {k: round(float(v[m].mean()), 4) for k, v in hit.items()},
             "hit1": {k: round(float(v[m].mean()), 4) for k, v in h1.items()},
             "order_hitrate": sorted(hit, key=lambda k: -hit[k][m].mean())}
        if name in ("all", "stable (same + cut)", "strict (same only)"):
            r["v2_minus"] = {}
            for k in RUNS:
                if k == "v2":
                    continue
                it = paired_test(hit["v2"][m].astype(float), hit[k][m].astype(float))
                mc = mcnemar_test(hit["v2"][m], hit[k][m])
                r["v2_minus"][k] = {"d_pp": round(100 * it["diff"], 2), "lo_pp": round(100 * it["lo"], 2),
                                    "hi_pp": round(100 * it["hi"], 2), "v2_only": mc["a_only"],
                                    "x_only": mc["b_only"], "mcnemar_p": mc["p"]}
        subsets[name] = r

    out = {"runs": RUNS, "n_test": len(ids),
           "gold_code_status": dict(Counter(st.values())), "item_status": dict(Counter(item_st.tolist())),
           "order_changes_stable": subsets["all"]["order_hitrate"] != subsets["stable (same + cut)"]["order_hitrate"],
           "order_changes_strict": subsets["all"]["order_hitrate"] != subsets["strict (same only)"]["order_hitrate"],
           "subsets": subsets, "method": __doc__}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("codes:", out["gold_code_status"], "items:", out["item_status"])
    for name, r in subsets.items():
        print(f"{name} n={r['n']}: " + " ".join(f"{k}={v:.3f}" for k, v in r["hitrate"].items()),
              "| order:", " > ".join(r["order_hitrate"]))
        for k, x in r.get("v2_minus", {}).items():
            print(f"   v2-{k}: {x['d_pp']:+.1f} [{x['lo_pp']:+.1f}, {x['hi_pp']:+.1f}] p={x['mcnemar_p']:.3g}")
    print("order changes:", out["order_changes_stable"], out["order_changes_strict"])


if __name__ == "__main__":
    main()
