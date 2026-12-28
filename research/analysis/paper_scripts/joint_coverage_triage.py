"""Free checks after panel 4 (no API calls).
1) Joint coverage (R2): compare v2 with B9, B9sh and B10 only on the test items where BOTH systems' decision
   models see the gold code. This removes the selection effect of "HitRate given coverage" per system.
   Sets at each system's own tau (Table 4) and at the matched tau (tau_match.json). Paired bootstrap, McNemar.
2) Confidence triage (R1): sort test items by the top code score; Hit@1 and set HitRate of the most confident
   x% of items, for v2, B9 and B9sh. Shows if the scores can send easy items to fast review.
Usage: PYTHONPATH=. uv run python research/analysis/paper_scripts/joint_coverage_triage.py
Output: runs/_analysis/free_checks/joint_coverage_triage.{json,md}
"""
import csv, json, sys
from math import comb
import numpy as np
sys.path.insert(0, ".")
from research.analysis.tau_match import sets_at

SEED, N_BOOT = 42, 10_000
g = {r["pair_id"]: r["code"] for r in csv.DictReader(open("processed/splits/test.csv", encoding="utf-8"))}
ids = sorted(g)


def load(run):
    out = {}
    for l in open(f"runs/{run}/predictions.jsonl", encoding="utf-8"):
        d = json.loads(l); out[d["pair_id"]] = d
    return out


def ci(a, b):
    rng = np.random.default_rng(SEED); d = a.astype(float) - b.astype(float)
    bt = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return [round(100 * float(d.mean()), 1), round(100 * float(np.percentile(bt, 2.5)), 1), round(100 * float(np.percentile(bt, 97.5)), 1)]


def mcnemar(a, b):
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum()); n = n10 + n01
    if n == 0: return n10, n01, 1.0
    k = min(n10, n01); p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n10, n01, float(f"{p:.2g}")


tm = {r["system"].split(" ")[0]: r["tau"] for r in json.load(open("runs/_analysis/tau_match/tau_match.json"))["rows"]}
v2 = load("v2_noex_test")
def v2cov(p, y): return y[:4] in {str(b.get("heading"))[:4] for b in (p.get("extras") or {}).get("beams") or []}
def prefcov(p, y): return any(y.startswith(q) for q in (p.get("extras") or {}).get("prefixes") or [])
def poolcov(p, y): return y in ((p.get("extras") or {}).get("pool") or [])
SYS = {"B9": ("b9_codelist_test", prefcov, "step2_codes"), "B9sh": ("b9sh_codelist_test", prefcov, "step2_codes"),
       "B10": ("b10_flat_test", poolcov, "codes")}

arr = lambda f: np.array([f(i) for i in ids])
v2_cov = arr(lambda i: v2cov(v2[i], g[i]))
v2_set = arr(lambda i: g[i] in (v2[i].get("selected_codes") or []))
v2_h1 = arr(lambda i: (v2[i].get("ranked_codes") or [None])[0] == g[i])
out = {"n_test": len(ids), "joint": {}, "triage": {}}
md = ["# Joint coverage and confidence triage (post hoc, no API calls)", ""]
md += ["## 1. Items where both systems see the gold code", "",
       "| Pair | Both cover | v2 only | X only | v2 set | X set (own tau) | X − v2 own | X set (matched) | X − v2 matched [95% CI] | McNemar matched (X+, v2+, p) | Hit@1 X − v2 |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]
for name, (run, cov, field) in SYS.items():
    p = load(run)
    xc = arr(lambda i: cov(p[i], g[i])); both = v2_cov & xc
    xs = arr(lambda i: g[i] in (p[i].get("selected_codes") or []))
    sm = sets_at(p, field, tm[name]); xm = arr(lambda i: g[i] in sm[i])
    xh1 = arr(lambda i: (p[i].get("ranked_codes") or [None])[0] == g[i])
    b = both
    r = {"both": int(b.sum()), "v2_only": int((v2_cov & ~xc).sum()), "x_only": int((~v2_cov & xc).sum()),
         "neither": int((~v2_cov & ~xc).sum()),
         "v2_set": round(float(v2_set[b].mean()), 3), "x_set_own": round(float(xs[b].mean()), 3),
         "diff_own": ci(xs[b], v2_set[b]), "tau_matched": tm[name], "x_set_matched": round(float(xm[b].mean()), 3),
         "diff_matched": ci(xm[b], v2_set[b]), "mcnemar_matched": mcnemar(xm[b], v2_set[b]),
         "v2_hit1": round(float(v2_h1[b].mean()), 3), "x_hit1": round(float(xh1[b].mean()), 3), "diff_hit1": ci(xh1[b], v2_h1[b])}
    out["joint"][name] = r
    md.append(f"| {name} vs v2 | {r['both']} | {r['v2_only']} | {r['x_only']} | {r['v2_set']:.3f} | {r['x_set_own']:.3f} | "
              f"{r['diff_own'][0]:+.1f} [{r['diff_own'][1]}, {r['diff_own'][2]}] | {r['x_set_matched']:.3f} (tau {tm[name]}) | "
              f"{r['diff_matched'][0]:+.1f} [{r['diff_matched'][1]}, {r['diff_matched'][2]}] | {r['mcnemar_matched']} | "
              f"{r['diff_hit1'][0]:+.1f} [{r['diff_hit1'][1]}, {r['diff_hit1'][2]}] |")

# 2) triage
def top_score(d, field):
    ex = d.get("extras") or {}
    if field == "code_scores":
        cs = ex.get("code_scores") or {}; return max(cs.values()) if cs else 0.0
    items = ex.get(field) or []; return max((float(s) for _, s in items), default=0.0)
md += ["", "## 2. Confidence triage: most confident x% of test items (by top code score)", "",
       "| System | x | n | min top score | Hit@1 | set HitRate | mean set size |", "|---|---|---|---|---|---|---|"]
for name, run, field in [("v2", "v2_noex_test", "code_scores"), ("B9", "b9_codelist_test", "step2_codes"), ("B9sh", "b9sh_codelist_test", "step2_codes")]:
    p = v2 if name == "v2" else load(run)
    conf = arr(lambda i: top_score(p[i], field)); h1 = arr(lambda i: (p[i].get("ranked_codes") or [None])[0] == g[i])
    st = arr(lambda i: g[i] in (p[i].get("selected_codes") or [])); sz = arr(lambda i: len(p[i].get("selected_codes") or []))
    order = np.argsort(-conf, kind="stable"); rows = []
    for x in (25, 50, 75, 100):
        k = int(round(len(ids) * x / 100)); sel = order[:k]
        rows.append({"x": x, "n": k, "min_conf": round(float(conf[sel].min()), 3), "hit1": round(float(h1[sel].mean()), 3),
                     "set_hit": round(float(st[sel].mean()), 3), "set_size": round(float(sz[sel].mean()), 2)})
        md.append(f"| {name} | {x}% | {k} | {rows[-1]['min_conf']} | {rows[-1]['hit1']:.3f} | {rows[-1]['set_hit']:.3f} | {rows[-1]['set_size']} |")
    lo = order[int(round(len(ids) * 0.5)):]  # the other half (least confident 50%)
    rest = {"n": int(len(lo)), "hit1": round(float(h1[lo].mean()), 3), "set_hit": round(float(st[lo].mean()), 3),
            "set_size": round(float(sz[lo].mean()), 2)}
    md.append(f"| {name} | least confident 50% | {rest['n']} | - | {rest['hit1']:.3f} | {rest['set_hit']:.3f} | {rest['set_size']} |")
    hi = conf >= 0.9
    out["triage"][name] = {"rows": rows, "rest50": rest, "n_conf_ge_0.9": int(hi.sum()), "hit1_conf_ge_0.9": round(float(h1[hi].mean()), 3) if hi.any() else None}
    md.append(f"| {name} | top score ≥ 0.9 | {int(hi.sum())} | 0.9 | {out['triage'][name]['hit1_conf_ge_0.9']} | {round(float(st[hi].mean()),3)} | {round(float(sz[hi].mean()),2)} |")
json.dump(out, open("runs/_analysis/free_checks/joint_coverage_triage.json", "w"), indent=2)
open("runs/_analysis/free_checks/joint_coverage_triage.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
