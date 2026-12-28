"""B8 - B7 gain on the leak groups of the B8 audit (text leak only, code leak only, both, neither).

Free, local, reads saved predictions and the existing leak flags only.

    PYTHONPATH=. PYTHONHASHSEED=0 uv run python runs/_analysis/b8_textleak/b8_textleak.py

Groups: runs/_analysis/b8_leak/b8_exa_test_flags.csv (made by research/analysis/b8_leak.py; the source of
Table tab:b8leak via runs/_analysis/paper_ana/compute.py). text = text_leak, code = gold_in_results.
Hits: research.analysis._common.per_query (same as compare.py). Paired bootstrap: _common.paired_test
(10,000 resamples, seed 42). Cluster CI: whole source files resampled (see runs/_analysis/cluster/cluster.py).
Search queries: not logged by the run (OpenRouter web plugin; extras keep only the cited results).
As a proxy, the script counts 4- to 10-digit numbers in the item text that the request carried.
Writes b8_textleak.json and b8_textleak.md (counts and rates only, no texts).
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from research.analysis._common import as_float, load_run, mcnemar_test, paired_test, per_query

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "runs" / "_analysis" / "b8_textleak"  # outputs stay with the run data
FLAGS = ROOT / "runs/_analysis/b8_leak/b8_exa_test_flags.csv"

_spec = importlib.util.spec_from_file_location("cluster", HERE.parent / "cluster" / "cluster.py")
_cl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cl)
NUM = re.compile(r"(?<!\d)\d{4,10}(?!\d)")


def main() -> None:
    test = pd.read_csv(ROOT / "processed/splits/test.csv", dtype=str, keep_default_na=False).set_index("pair_id")
    fl = pd.read_csv(FLAGS, dtype=str).set_index("pair_id")
    for c in ("text_leak", "gold_in_results", "any_leak", "gold_and_text_same_result"):
        fl[c] = fl[c] == "True"
    b8 = per_query(load_run("b8_exa_test"))
    b7 = per_query(load_run("b7_sonnet56_test"))
    v2 = per_query(load_run("v2_noex_test"))
    # flags-file order, as in runs/_analysis/paper_ana/compute.py: the bootstrap draws depend on item order
    ids = [i for i in fl.index if i in b8.index and i in b7.index]
    fl = fl.loc[ids]
    t, g = fl.text_leak, fl.gold_in_results
    files = test.loc[ids, "first_row"].str.split("#").str[0]

    # proxy for "guessed code in the search query": 4-10 digit numbers in the item text
    nums = {pid: NUM.findall(test.at[pid, "text"]) for pid in ids}
    has_num = pd.Series({pid: bool(n) for pid, n in nums.items()})
    gold_pref = pd.Series({pid: any(len(x) >= 4 and test.at[pid, "code"].startswith(x) for x in n)
                           for pid, n in nums.items()})
    gold_full = pd.Series({pid: test.at[pid, "code"] in n for pid, n in nums.items()})

    groups = {
        "all": pd.Series(True, index=ids),
        "neither (no leak)": ~t & ~g,
        "text leak only": t & ~g,
        "code leak only": g & ~t,
        "both (text and code)": t & g,
        "text leak (any)": t,
        "code leak (any)": g,
        "any leak": t | g,
        "item text without a 4-10 digit number": ~has_num,
        "item text with a 4-10 digit number": has_num,
        "no number, no leak": ~has_num & ~t & ~g,
    }
    rows = []
    for name, mask in groups.items():
        gid = [i for i in ids if mask[i]]
        row = {"group": name, "n": len(gid)}
        for m, lab in (("hit", "HitRate"), ("hit_at_1", "Hit@1")):
            a, b = as_float(b8.loc[gid, m]), as_float(b7.loc[gid, m])
            it = paired_test(a, b)
            mc = mcnemar_test(a > 0, b > 0)
            cl = _cl.cluster_boot(a - b, files.loc[gid].to_numpy())
            row.update({f"{lab}_b7": float(b.mean()), f"{lab}_b8": float(a.mean()),
                        f"{lab}_v2": float(as_float(v2.loc[gid, m]).mean()),
                        f"{lab}_d": it["diff"], f"{lab}_lo": it["lo"], f"{lab}_hi": it["hi"],
                        f"{lab}_cl_lo": cl["lo"], f"{lab}_cl_hi": cl["hi"],
                        f"{lab}_b8_only": mc["a_only"], f"{lab}_b7_only": mc["b_only"], f"{lab}_mcnemar_p": mc["p"]})
        rows.append(row)
    df = pd.DataFrame(rows)

    sg = test.loc[ids, "source_group"]
    by_group = {}
    for name, mask in (("text leak (any)", t), ("text leak only", t & ~g), ("both", t & g), ("all test", None)):
        s = sg if mask is None else sg[mask[mask].index]
        by_group[name] = {k: int(v) for k, v in s.value_counts().items()}
    text_by_file = {k: int(v) for k, v in files[t[t].index].value_counts().sort_index().items()}

    checks = {"text": int(t.sum()), "code": int(g.sum()), "any": int((t | g).sum()),
              "overlap_both_flags": int((t & g).sum()),
              "both_in_one_result": int(fl.gold_and_text_same_result.sum()),
              "identity_ok": int(t.sum()) + int(g.sum()) - int((t & g).sum()) == int((t | g).sum()),
              "any_leak_column_matches": bool((fl.any_leak == (t | g)).all())}
    queries = {"stored": False,
               "note": "predictions keep only the cited results (url, title, content); no search query is logged",
               "items_text_with_4_10_digit_number": int(has_num.sum()),
               "items_text_with_gold_prefix_ge4": int(gold_pref.sum()),
               "items_text_with_full_gold_code": int(gold_full.sum()),
               "code_in_text_column": int((test.loc[ids, "code_in_text"] == "True").sum())}
    out = {"run_b8": "b8_exa_test", "run_b7": "b7_sonnet56_test", "n": len(ids), "checks": checks,
           "search_queries": queries, "source_group": by_group, "text_leak_by_file": text_by_file,
           "rows": df.to_dict(orient="records"), "method": __doc__}
    (HERE / "b8_textleak.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    def pp(x):
        return f"{100 * x:+.1f}"

    L = ["# B8 − B7 by leak group (test, cited Exa results)", "",
         f"- Counts: text {checks['text']}, code {checks['code']}, any {checks['any']}. "
         f"Items with both flags: {checks['overlap_both_flags']} "
         f"({checks['text']} + {checks['code']} − {checks['overlap_both_flags']} = {checks['any']}). "
         f"Both in one result: {checks['both_in_one_result']}.",
         "- Δ = B8 − B7 in points. Item CI: paired bootstrap (10,000, seed 42). Cluster CI: whole source files. "
         "b8/b7 only: discordant items (McNemar).", ""]
    for lab in ("HitRate", "Hit@1"):
        L += [f"## {lab}", "", "| group | n | B7 | B8 | v2 | Δ pp | item 95% CI | cluster 95% CI | B8 only / B7 only | McNemar p |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in df.iterrows():
            L.append(f"| {r.group} | {r.n} | {r[f'{lab}_b7']:.3f} | {r[f'{lab}_b8']:.3f} | {r[f'{lab}_v2']:.3f} | "
                     f"{pp(r[f'{lab}_d'])} | [{pp(r[f'{lab}_lo'])}, {pp(r[f'{lab}_hi'])}] | "
                     f"[{pp(r[f'{lab}_cl_lo'])}, {pp(r[f'{lab}_cl_hi'])}] | "
                     f"{r[f'{lab}_b8_only']} / {r[f'{lab}_b7_only']} | {r[f'{lab}_mcnemar_p']:.3g} |")
        L.append("")
    L += ["## Search queries", "",
          "- Not stored: the run keeps only the cited results, so guessed codes in queries cannot be counted.",
          f"- Proxy, the item text sent in the request: {queries['items_text_with_4_10_digit_number']} items "
          f"have a 4-10 digit number; {queries['items_text_with_gold_prefix_ge4']} have a number that is a "
          f"prefix (>= 4 digits) of the gold code; {queries['items_text_with_full_gold_code']} hold the full gold code.",
          "", "## Source group (counts only)", ""]
    for k, v in by_group.items():
        L.append(f"- {k}: " + ", ".join(f"{a} {b}" for a, b in v.items()))
    L.append("- text leak (any) by file: " + ", ".join(f"{k.replace('.xlsx', '')} {v}" for k, v in text_by_file.items()))
    (HERE / "b8_textleak.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
