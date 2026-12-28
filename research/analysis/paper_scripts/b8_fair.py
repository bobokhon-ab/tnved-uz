"""B8 fair comparison: drop only the clear leaks, keep the legitimate tariff lookups.

Free, local, reads saved predictions and the existing leak flags only. No API calls.

    PYTHONPATH=. uv run python research/analysis/paper_scripts/b8_fair.py

Reviewer point: the "no leak" subset (458 items) also drops items where B8 found the gold code on a tariff or
code-list page. That lookup is legitimate. Here we drop only the record leaks:
- all minus clear contamination: drop the 58 items where a record / seller page with the gold code also holds
  the item text ("code leak: record, same page has the text leak");
- all minus record leaks: drop the 157 items with a gold code on a record or seller page ("code leak: record").
Groups: research/analysis/paper_scripts/b8_leak_sites.build() (same flags, same domain mapping).
HitRate = gold in the selected set (_common.per_query). Δ in points. CI: paired bootstrap (_common.paired_test,
10,000 resamples, seed 42), items in flags-file order as in b8_leak_sites.py. McNemar exact (_common.mcnemar_test).
Rows "all" and "no leak" are checks against the paper (v2 − B8 = +6.8, B8 − B7 = +1.1 on no leak).
Writes runs/_analysis/b8_leak/b8_fair.json.
"""
from __future__ import annotations

import json

import pandas as pd

from research.analysis._common import as_float, load_run, mcnemar_test, paired_test, per_query
from research.analysis.paper_scripts.b8_leak_sites import OUT, build

CLEAR = "code leak: record, same page has the text leak"
RECORD = "code leak: record"


def main() -> None:
    bd = build()
    ids = bd["ids"]
    v2 = per_query(load_run("v2_noex_test")).set_index("pair_id", drop=False)
    sysd = {"v2": v2, "B8": bd["b8"], "B7": bd["b7"]}
    assert all(i in v2.index for i in ids)
    alln = pd.Series(True, index=ids)
    subsets = {
        "all": alln,
        f"all minus clear contamination ({int(bd['extra'][CLEAR].sum())})": ~bd["extra"][CLEAR],
        f"all minus record leaks ({int(bd['groups'][RECORD].sum())})": ~bd["groups"][RECORD],
        "no leak (paper)": bd["groups"]["no leak"],
    }
    pairs = [("v2", "B8"), ("B8", "B7"), ("v2", "B7")]
    rows = []
    for name, mask in subsets.items():
        gid = [i for i in ids if mask[i]]
        h = {k: as_float(d.loc[gid, "hit"]) for k, d in sysd.items()}
        r = {"subset": name, "n": len(gid), **{f"hit_{k}": float(v.mean()) for k, v in h.items()}}
        for a, b in pairs:
            it = paired_test(h[a], h[b])
            mc = mcnemar_test(h[a] > 0, h[b] > 0)
            r[f"{a}-{b}"] = {"d_pp": round(100 * it["diff"], 2), "lo_pp": round(100 * it["lo"], 2),
                             "hi_pp": round(100 * it["hi"], 2), f"{a}_only": mc["a_only"],
                             f"{b}_only": mc["b_only"], "mcnemar_p": mc["p"]}
        rows.append(r)
    out = {"runs": {"v2": "v2_noex_test", "B8": "b8_exa_test", "B7": "b7_sonnet56_test"},
           "n_items": len(ids), "rows": rows, "method": __doc__}
    (OUT / "b8_fair.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for r in rows:
        print(f"{r['subset']}: n={r['n']} v2={r['hit_v2']:.3f} B8={r['hit_B8']:.3f} B7={r['hit_B7']:.3f}")
        for a, b in pairs:
            x = r[f"{a}-{b}"]
            print(f"   {a}-{b}: {x['d_pp']:+.1f} [{x['lo_pp']:+.1f}, {x['hi_pp']:+.1f}] "
                  f"({x[f'{a}_only']} vs {x[f'{b}_only']}, p={x['mcnemar_p']:.3g})")


if __name__ == "__main__":
    main()
