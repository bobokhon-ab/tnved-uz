"""B9sh (Sonnet step 1 + Haiku step 2) minus v2 at fixed k, test; paired bootstrap 10,000, seed 42."""
import csv, json
import numpy as np
g = {r["pair_id"]: r["code"] for r in csv.DictReader(open("processed/splits/test.csv", encoding="utf-8"))}
def load(run): return {json.loads(l)["pair_id"]: json.loads(l) for l in open(f"runs/{run}/predictions.jsonl", encoding="utf-8")}
a, b = load("b9sh_codelist_test"), load("v2_noex_test")
ids = sorted(g)
def hk(p, k): return np.array([g[i] in (p[i].get("ranked_codes") or [])[:k] for i in ids], float)
def rr(p):
    out = []
    for i in ids:
        r = p[i].get("ranked_codes") or []
        out.append(1 / (r.index(g[i]) + 1) if g[i] in r else 0.0)
    return np.array(out)
rng = np.random.default_rng(42); idx = rng.integers(0, len(ids), size=(10000, len(ids)))
res = {}
for name, x, y in [(f"hit@{k}", hk(a, k), hk(b, k)) for k in (1, 2, 3, 5, 10)] + [("mrr", rr(a), rr(b))]:
    d = x - y; bs = d[idx].mean(1)
    res[name] = [round(100 * d.mean(), 1), round(100 * np.percentile(bs, 2.5), 1), round(100 * np.percentile(bs, 97.5), 1)]
cost = json.load(open("runs/b9sh_codelist_test/metrics.json"))["cost_latency"]["cost_usd"]["mean"]
res["b9sh_cost_per_query_full_price"] = cost
json.dump(res, open("runs/_analysis/tau_match/b9sh_fixedk.json", "w"), indent=2); print(res)

# B9 (Sonnet decisions) minus B9sh (Haiku decisions): same step 1, only the decision model differs
c = load("b9_codelist_test")
res2 = {}
for name, x, y in [(f"hit@{k}", hk(c, k), hk(a, k)) for k in (1, 2, 3, 5, 10)] + [("mrr", rr(c), rr(a))]:
    d = x - y; bs = d[idx].mean(1)
    res2[name] = [round(100 * d.mean(), 1), round(100 * np.percentile(bs, 2.5), 1), round(100 * np.percentile(bs, 97.5), 1)]
json.dump(res2, open("runs/_analysis/tau_match/b9_minus_b9sh_fixedk.json", "w"), indent=2); print("B9 - B9sh", res2)
