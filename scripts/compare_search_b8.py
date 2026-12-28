"""B8 search test: Exa vs native web search on the first 50 dev queries (plan 5.5).

    --limit N runs the first N dev rows instead (e.g. 20 to save money; a later --limit 50
    run with the same --compare-id re-uses the first N answers from the cache).

    uv run python scripts/compare_search_b8.py                       # dry run: queries + cost estimate
    uv run python scripts/compare_search_b8.py --yes-spend           # real run (paid), both engines
    uv run python scripts/compare_search_b8.py --model openai/gpt-5 --engines exa native --yes-spend

Dry run makes no API call except one public GET of the OpenRouter model list (prices, no key).
Real run: one research.eval.run per engine (system b8_llm_web, split dev, --limit 50), then a
comparison: HitRate / Hit@1 / hit6, cost, domains seen, and web-leak flags (leak_flags, with
the gold code: analysis only). Output: runs/<compare_id>/compare.json and a printed table.

Price notes (estimates only, verify before use; never quote them in the paper as fact):
- Exa via OpenRouter: $0.007 per search request (up to 10 results), from
  https://openrouter.ai/docs/features/web-search (checked 2026-12-23).
- Native search: the provider's own price, passed through; give it with --native-search-price.
- Token prices: read live from https://openrouter.ai/api/v1/models for --model.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.common.paths import RUNS  # noqa: E402
from research.common.schema import read_predictions  # noqa: E402

EXA_PRICE_PER_REQUEST = 0.007   # checked 2026-12-23, see docstring
N_QUERIES = 50


def model_price(model: str) -> tuple[float, float] | None:
    """(USD per input token, USD per output token) from the public OpenRouter model list."""
    try:
        import httpx

        data = httpx.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
    except Exception as e:  # noqa: BLE001
        print(f"  (could not read the model list: {e})")
        return None
    for m in data:
        if m.get("id") == model:
            p = m.get("pricing") or {}
            return float(p.get("prompt") or 0), float(p.get("completion") or 0)
    return None


def estimate(a, queries) -> None:
    import tiktoken

    from research.systems.b8_llm_web import LLMWebSystem

    enc = tiktoken.get_encoding("cl100k_base")   # approximation: real tokenizers differ by model
    sysm = LLMWebSystem(model=a.model, search="exa", max_results=a.max_results)
    toks = [sum(len(enc.encode(m["content"])) for m in sysm.messages(q.text)) for q in queries]
    tin_prompt = sum(toks)
    tin_search = int(len(queries) * a.searches_per_query * a.max_results * a.tokens_per_result)
    tout = len(queries) * a.output_tokens
    print(f"\nEstimate for {len(queries)} queries x engine, model {a.model}:")
    print(f"  prompt tokens (cl100k approx): {tin_prompt:,}; search-result tokens (assumed): {tin_search:,}")
    print(f"  output tokens (assumed {a.output_tokens}/query): {tout:,}")
    price = model_price(a.model)
    if price is None:
        print(f"  token price for {a.model}: unknown (not in the OpenRouter list)")
        tok_cost = None
    else:
        tok_cost = (tin_prompt + tin_search) * price[0] + tout * price[1]
        print(f"  token price (live list): ${price[0] * 1e6:.2f} in / ${price[1] * 1e6:.2f} out per 1M")
        print(f"  token cost: ${tok_cost:.3f} per engine")
    n_search = round(len(queries) * a.searches_per_query)
    for e in a.engines:
        sp = EXA_PRICE_PER_REQUEST if e == "exa" else a.native_search_price
        if sp is None:
            print(f"  {e}: search price unknown (pass --native-search-price); {n_search} searches assumed")
            continue
        total = (tok_cost or 0) + n_search * sp
        print(f"  {e}: {n_search} searches x ${sp} = ${n_search * sp:.3f}; total about ${total:.3f}"
              + ("" if tok_cost is not None else " + unknown token cost"))
    print("  The model may search more than once per query: real cost can be higher. "
          "The runner logs the true cost in metrics.json.")


def compare(run_ids: dict[str, str], queries) -> dict:
    from research.systems.b8_llm_web import leak_flags

    qmap = {q.pair_id: q for q in queries}
    out = {}
    for engine, rid in run_ids.items():
        rdir = RUNS / rid
        preds = [p for p in read_predictions(rdir / "predictions.jsonl") if p.pair_id in qmap]
        m = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
        flags = [leak_flags(p, qmap[p.pair_id].text, qmap[p.pair_id].gold) for p in preds]
        doms = collections.Counter(d for f in flags for d in f["domains"])
        hits = [qmap[p.pair_id].gold in p.returned for p in preds]
        clean = [h for h, f in zip(hits, flags) if not f["leak"]]
        out[engine] = {
            "run_id": rid, "n": len(preds), "errors": sum(p.error is not None for p in preds),
            "hit_rate": sum(hits) / len(preds) if preds else None,
            "hit_rate_without_leak": (sum(clean) / len(clean)) if clean else None,
            "n_leak": sum(f["leak"] for f in flags), "n_gold_in_results": sum(f["gold_in_results"] for f in flags),
            "n_no_results": sum(f["n_results"] == 0 for f in flags),
            "cost_usd": sum(p.cost_usd for p in preds), "n_search": sum(p.n_search_calls for p in preds),
            "top_domains": doms.most_common(25), "metrics_file": str(rdir / "metrics.json"),
            "metrics": {k: m.get(k) for k in ("hit", "hit_at_1", "hit_at_10", "hit6", "mrr", "cost_latency")},
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="anthropic/claude-sonnet-4.5", help="placeholder default; choose at run time")
    ap.add_argument("--engines", nargs="+", default=["exa", "native"], choices=["exa", "native"])
    ap.add_argument("--max-results", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--yes-spend", action="store_true", help="really run (paid)")
    ap.add_argument("--native-search-price", type=float, default=None, help="USD per native search request")
    ap.add_argument("--searches-per-query", type=float, default=1.0, help="assumption for the estimate")
    ap.add_argument("--tokens-per-result", type=int, default=400, help="assumption for the estimate")
    ap.add_argument("--output-tokens", type=int, default=150, help="assumption for the estimate")
    ap.add_argument("--compare-id", default=None)
    ap.add_argument("--limit", type=int, default=N_QUERIES, help="first N dev rows (default 50)")
    a = ap.parse_args(argv)

    from research.eval.score import select_queries

    queries = select_queries("dev", a.limit)   # same rows as `run --split dev --limit N`
    print(f"{len(queries)} dev queries (first {a.limit} rows of processed/splits/dev.csv):")
    for i, q in enumerate(queries, 1):
        one = " ".join(q.text.split())
        print(f"{i:3d}. {q.pair_id}  {one[:110]}{'...' if len(one) > 110 else ''}")
    estimate(a, queries)

    if not a.yes_spend:
        print("\nDry run: nothing was spent. Add --yes-spend to run both engines.")
        return 0

    from research.eval import run as runner

    cid = a.compare_id or f"compare_search_b8_{dt.datetime.now():%Y%m%d-%H%M%S}"
    run_ids = {}
    for e in a.engines:
        rid = f"{cid}_{e}_n{a.limit}"
        args = ["--system", "b8_llm_web", "--split", "dev", "--limit", str(a.limit), "--run-id", rid,
                "--workers", str(a.workers), "--yes-spend", "--config", f"search={e}", f"model={a.model}",
                f"max_results={a.max_results}"]
        if (RUNS / rid / "predictions.jsonl").exists():
            args.append("--resume")
        code = runner.main(args)
        if code != 0:
            print(f"run for {e} failed with code {code}", file=sys.stderr)
            return code
        run_ids[e] = rid

    res = compare(run_ids, queries)
    out_dir = RUNS / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "compare.json").write_text(json.dumps(
        {"model": a.model, "max_results": a.max_results, "limit": a.limit, "queries": [q.pair_id for q in queries], "engines": res},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nengine  n  hit_rate  hit_no_leak  n_leak  gold_in_res  searches  cost_usd")
    for e, r in res.items():
        print(f"{e:7s} {r['n']:2d}  {r['hit_rate'] or 0:.3f}     {r['hit_rate_without_leak'] or 0:.3f}"
              f"        {r['n_leak']:3d}     {r['n_gold_in_results']:3d}       {r['n_search']:4d}   {r['cost_usd']:.3f}")
        print(f"        top domains: {', '.join(f'{d} ({n})' for d, n in r['top_domains'][:10])}")
    print(f"\nwritten: {out_dir / 'compare.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
