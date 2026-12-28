"""Paired tests for the code-level table (tab:levels): each system against v2 at 2, 4, 6 and 10 digits.

Free, local, reads saved predictions only. No API calls.

    PYTHONPATH=. uv run python research/analysis/paper_scripts/levels_paired.py

Per item: top1_n = ranked_codes[0][:n] == gold[:n] (metrics.per_query over all gold items; a missing prediction counts as a miss,
so B6 is over all 739 items, as in tab:levels). Δ = system minus v2, in points. CI: paired bootstrap
(_common.paired_test, 10,000 resamples, seed 42), items in sorted pair_id order. p: McNemar
(_common.mcnemar_test). Holm correction over the 27 tests of the 2-, 4- and 6-digit columns (the 10-digit
column equals Hit@1 and is reported for reference, without Holm).
Writes runs/_analysis/free_checks/levels_paired.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.analysis._common import as_float, get_metrics, holm, load_run, mcnemar_test, paired_test

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs" / "_analysis" / "free_checks" / "levels_paired.json"
RUNS = {"v2": "v2_noex_test", "B8": "b8_exa_test", "B7": "b7_sonnet56_test", "B5": "b5_dsflash_test",
        "B9": "b9_codelist_test", "B9sh": "b9sh_codelist_test", "B9h": "b9h_codelist_test",
        "B10": "b10_flat_test", "v1 rebuilt": "v1_mini_test", "B6": "b6_v1_stored_test"}
LEVELS = (2, 4, 6, 10)


def main() -> None:
    acc, ids = {}, None
    for k, rid in RUNS.items():
        run = load_run(rid)
        pq = get_metrics().per_query(run.preds, run.gold)  # all gold items; missing = miss
        if "pair_id" in pq.columns:
            pq = pq.set_index("pair_id")
        assert len(pq) == len(run.gold), (k, len(pq), len(run.gold))
        order = sorted(pq.index)
        ids = order if ids is None else ids
        assert order == ids, k
        acc[k] = {n: np.array(as_float(pq.loc[ids, f"top1_{n}"]), dtype=float) for n in LEVELS}
    rows = []
    for k in RUNS:
        if k == "v2":
            continue
        for n in LEVELS:
            a, b = acc[k][n], acc["v2"][n]
            it = paired_test(a, b)
            mc = mcnemar_test(a > 0, b > 0)
            rows.append({"system": k, "digits": n, "acc": float(a.mean()), "acc_v2": float(b.mean()),
                         "d_pp": round(100 * it["diff"], 2), "lo_pp": round(100 * it["lo"], 2),
                         "hi_pp": round(100 * it["hi"], 2), "sys_only": mc["a_only"], "v2_only": mc["b_only"],
                         "mcnemar_p": mc["p"]})
    fam = [i for i, r in enumerate(rows) if r["digits"] != 10]
    adj = holm([rows[i]["mcnemar_p"] for i in fam])
    for i, p in zip(fam, adj):
        rows[i]["holm_p"] = p
    out = {"runs": RUNS, "n": len(ids), "rows": rows, "method": __doc__}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("n =", out["n"])
    for r in rows:
        h = f" holm={r['holm_p']:.3g}" if "holm_p" in r else ""
        print(f"{r['system']:<11}{r['digits']:>3}  {r['acc']:.3f} vs {r['acc_v2']:.3f}  "
              f"{r['d_pp']:+5.1f} [{r['lo_pp']:+5.1f}, {r['hi_pp']:+5.1f}]  "
              f"({r['sys_only']} vs {r['v2_only']}) p={r['mcnemar_p']:.3g}{h}")


if __name__ == "__main__":
    main()
