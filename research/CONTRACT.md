# Research code contract (v2 paper)

Every part of `research/` follows this file. Change it only with the owner's approval.

## Rules (from the plan, section 0)
- `data/` is read-only. Derived files go to `processed/`. Run outputs go to `runs/`.
- Seed 42. Temperature 0 where the model allows it.
- Tune on `dev` only. `test` runs once per final system.
- Never invent numbers, references or results.
- Never read `.env`. Code reads keys with `os.environ` / `python-dotenv` at run time.
- No paid call runs without `--yes-spend` (the runner asks for a cost check on 50 dev queries first).
- UTF-8 everywhere. Codes are 10-digit strings (never ints).
- Python 3.11, run with `uv run python -m research....`. Do not edit `pyproject.toml`: list new packages in your report.

## Layout
```
research/
  common/paths.py      fixed paths (done)
  common/schema.py     Query, Prediction, load_split, read_predictions (done)
  common/llm.py        OpenRouter client (Phase B)
  common/reference.py  loads codes / notes / explanations for 2022 (Phase B)
  eval/metrics.py      metrics + statistics (Phase B)
  eval/run.py          one entry point: any system x any split (Phase B)
  systems/__init__.py  registry with auto-discovery (Phase B)
  systems/b1_bm25.py ... b8_llm_web.py   baselines (Phase D)
  systems/v1.py        v1 rebuild (Phase C)
  systems/v2*.py       v2 (Phase E)
  analysis/            comparisons, ablation tables, error analysis (Phase F)
  tests/               pytest
scripts/               one-off data scripts (already there)
```

## Data
- Splits: `processed/splits/{dev,correction,test}.csv`. Columns: pair_id, group_id, code, chapter, heading, subheading, text, ...
- Code list 2022: `processed/reference/codes.csv` (code, name, full_name, unit, heading, heading_name, chapter, chapter_name, section, section_name). 12,813 codes.
- Notes: `processed/reference/notes.csv`. Explanations: `processed/reference/explanations.csv`. Read the header and `processed/reference/README.md`.
- Correction split (300 pairs) = the only allowed content of an expert-correction index.
- v1 stored predictions: `processed/v1_outputs/b6_predictions.csv` (columns: pair_id, split, true_code, codes (space-separated, in v1 order), hit, rank, ...).

## System interface
```python
class System:
    name: str                     # registry key, e.g. "b1_bm25"
    def __init__(self, **config): ...   # config is logged in config.json
    def config(self) -> dict: ...       # all settings that change results (models, k, prompts hash)
    def predict(self, q: Query) -> Prediction: ...   # must not read q.gold
```
- `ranked_codes` is the full ranking BEFORE any dynamic-k cut; `selected_codes` is the cut set. Fixed-k results (A6) are then computed from `ranked_codes` without new runs.
- Register with the decorator `@register("b1_bm25")` from `research.systems`. The registry imports every module in `research/systems/` automatically, so no one edits a shared list.
- Expensive setup (index load) happens once in `__init__`.
- A failure returns `Prediction(..., ranked_codes=[], error="...")`, never raises out of `predict`.
- Set `paid = True` both as a class attribute and in `config()` for any system that calls a paid API (the spend guard checks both).
- Fill `latency_s` (wall time of predict), cost and token fields (from `llm.usage_scope()`).

## LLM client (`research.common.llm`)
OpenRouter, OpenAI-compatible (`base_url=https://openrouter.ai/api/v1`, key `OPENROUTER_API_KEY`).
```python
res = llm.chat(messages, model="openai/gpt-4o", temperature=0, json_schema=None,
               reasoning=None, provider=None, web_search=None, max_tokens=None, seed=42)
# res: ChatResult(text, parsed (dict|None), tokens_in, tokens_out, cost_usd, latency_s,
#                 model, provider, search_results (list), raw (dict))
vecs = llm.embed(texts, model="openai/text-embedding-3-large")  # -> EmbedResult(vectors, tokens, cost_usd)
with llm.usage_scope() as u:   # sums every call inside: u.cost_usd, u.tokens_in, u.tokens_out, u.n_calls, u.n_search
    ...
```
- Disk cache keyed by the full request (`processed/cache/`), so a re-run costs nothing. `cache=False` to skip.
- Cost: from OpenRouter's `usage` (`usage: {include: true}`) when present, else from a price table.
- `provider` pins the provider (`{"order": [...], "allow_fallbacks": false}`).
- Retries with backoff on 429/5xx. JSON parse failures are counted in `raw`, not hidden.
- Without a key, a call that is not in the cache raises `MissingKeyError`. A cached answer works without a key. Unit tests use a fake transport.
- A cache hit costs 0; the first cost stays in `cost_usd_uncached`.
- `usage_scope` does not pass into new threads by itself. A system that starts its own threads uses `llm.submit_in_scope`.

## Runner (`python -m research.eval.run`)
```
--system b1_bm25 --split dev [--limit 50] [--config key=value ...] [--run-id NAME] [--yes-spend] [--workers 4]
```
Writes `runs/<run_id>/`: `config.json` (system config, git commit, split hash, date, versions), `predictions.jsonl`, `metrics.json`, `log.txt`. Resumes an interrupted run (skips pair_ids already in predictions.jsonl).

## Metrics API (`research.eval.metrics`)
```python
per_query(preds, gold: dict[str,str]) -> pandas.DataFrame
  # one row per pair_id: hit (gold in returned), rank (1-based in ranked_codes or None), rr,
  # hit_at_{1,3,5,10}, hit2/hit4/hit6 (gold prefix in returned prefixes), top1_2/4/6/10, set_size, empty, error
summarize(df) -> dict          # means + 95% bootstrap CIs (10,000 resamples, seed 42) + set size stats
bootstrap_ci(values, n=10000, seed=42, alpha=0.05) -> (mean, lo, hi)
paired_bootstrap(a, b, n=10000, seed=42) -> dict(diff, lo, hi, p)
mcnemar(a_bool, b_bool) -> dict(b01, b10, statistic, p)   # exact binomial when b01+b10 < 25
```
- HitRate = `hit` mean (dynamic-k set). Missing predictions count as misses (report the count).
- Rank, Hit@K and MRR use `ranked_codes` (v1 paper used the returned set; same result when the two lists are equal). For a system with a short selected set, Hit@10 can be above HitRate: report both.

## Prices
Never hard-code a price as fact in the paper. The price table in `llm.py` carries the date it was checked.
