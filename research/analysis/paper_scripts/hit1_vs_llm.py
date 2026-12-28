"""Hit@1 of v2 and B9 against the LLM baselines B8 (Sonnet + web search) and B7 (Sonnet alone), test split.

Free, local, reads saved predictions only. No API calls.

    PYTHONPATH=. uv run python research/analysis/paper_scripts/hit1_vs_llm.py

Hit@1 = the top code (ranked_codes[0]) equals the gold code (processed/splits/test.csv). The script checks
that _common.per_query "hit_at_1" gives the same value. Δ in points. CI: paired bootstrap (_common.paired_test,
10,000 resamples, seed 42), items in sorted pair_id order as in cluster.py. McNemar exact (_common.mcnemar_test).
Writes runs/_analysis/free_checks/hit1_vs_llm.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.analysis._common import as_float, load_run, mcnemar_test, paired_test, per_query

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs" / "_analysis" / "free_checks" / "hit1_vs_llm.json"
RUNS = {"v2": "v2_noex_test", "B9": "b9_codelist_test", "B8": "b8_exa_test", "B7": "b7_sonnet56_test"}
PAIRS = [("v2", "B8"), ("v2", "B7"), ("B9", "B8"), ("B9", "B7")]


def main() -> None:
    h1, ids = {}, None
    for k, rid in RUNS.items():
        run = load_run(rid)
        pq = per_query(run)
        own = {p.pair_id: bool(p.ranked_codes) and p.ranked_codes[0] == run.gold.get(p.pair_id) for p in run.preds}
        assert all(bool(as_float(pq.loc[[i], "hit_at_1"])[0]) == v for i, v in own.items()), k
        assert len(own) == len(run.gold), (k, len(own), len(run.gold))
        h1[k] = own
        ids = sorted(own) if ids is None else ids
        assert set(own) == set(ids), k
    arr = {k: np.array([v[i] for i in ids], dtype=float) for k, v in h1.items()}
    rows = []
    for a, b in PAIRS:
        it = paired_test(arr[a], arr[b])
        mc = mcnemar_test(arr[a] > 0, arr[b] > 0)
        rows.append({"pair": f"{a} - {b}", "hit1_a": float(arr[a].mean()), "hit1_b": float(arr[b].mean()),
                     "d_pp": round(100 * it["diff"], 2), "lo_pp": round(100 * it["lo"], 2),
                     "hi_pp": round(100 * it["hi"], 2), "a_only": mc["a_only"], "b_only": mc["b_only"],
                     "mcnemar_p": mc["p"]})
    out = {"runs": RUNS, "n": len(ids), "hit1": {k: float(v.mean()) for k, v in arr.items()}, "rows": rows,
           "method": __doc__}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(out["n"], {k: round(v, 3) for k, v in out["hit1"].items()})
    for r in rows:
        print(f"{r['pair']}: {r['d_pp']:+.1f} [{r['lo_pp']:+.1f}, {r['hi_pp']:+.1f}] "
              f"({r['a_only']} vs {r['b_only']}, p={r['mcnemar_p']:.3g})")


if __name__ == "__main__":
    main()
