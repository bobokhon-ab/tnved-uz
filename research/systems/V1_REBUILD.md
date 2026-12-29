# v1 rebuild: what it runs and how it differs from production v1

Code: `research/systems/v1.py` (system `v1`), `research/common/v1_index.py`, `scripts/build_index_v1.py`.
Tests: `research/tests/test_v1_offline.py` (no network).

## How the rebuild runs v1

- The 5 node functions are the production code in `llm/nodes/node1..node5` (imported, not copied).
- The graph has the same topology as `llm/graph/graph_builder.py`.
- The prompts are the production files in `llm/prompts/` (not changed).
- `llm/nodes/helpers.py` cannot be imported outside the bot. At import time it needs `.env`, a Telegram token, a Qdrant server and the v1 xlsx files.
- So `v1.py` puts a stand-in module named `llm.nodes.helpers` into `sys.modules` before the nodes load.
- The stand-in takes the pure helper functions and the constants from the `helpers.py` source (with `ast`) and runs them unchanged.
- Only the outside connections are replaced: the LLM, the embeddings, Qdrant, the cost function, and the data loading.
- No production file was changed.

## What production v1 really used (evidence)

| Item | Value | Evidence |
|---|---|---|
| Chat model | One `ChatOpenAI` for all nodes. The model name comes from the env variable `GPT_4O_MINI_MODEL`. Its value is in the server `.env`, which is not in the repo. | `llm/nodes/helpers.py:45`, `configs.py:23` |
| Model history | On 2025-05-14 the code changed from `GPT_4O_MODEL` to `GPT_4O_MINI_MODEL`. Before 2025-04-13 the code had `GPT_4O_MODEL = "gpt-4o-2024-11-20"`. | commits `68a45a8`, `290544c` |
| Model, owner statement | The client run used `gpt-4o`. The paper says `gpt-4o`, plus `gpt-4o-mini` for query optimization. The code has no separate Node 1 model. | plan 1.2 |
| Temperature | Env `TEMPERATURE`. Before env: 0 in `configs.py`, 0.2 in the pipeline file. | `configs.py:24`, commit `290544c` |
| Embeddings | `text-embedding-3-large`, 3072 dimensions, cosine | `tnved_products_embeddings.py:21,31,43`, `helpers.py:47` |
| Node 1 top-k | 30 | `helpers.py:39` |
| Node 5 top-k | 50 | `helpers.py:40` |
| Self-learn top-k, threshold | 5, score >= 0.65 | `helpers.py:41`, `node1_expand_and_search.py:76` |
| Explanation chunk size | 80,000 characters | `helpers.py:43` |
| JSON retries | 5 tries, 0.1 s wait | `node2...py:42`, `node3...py:48`, `node4...py:61`, `helpers.py:42` |
| Output (batch path) | All Node 5 codes (`codes_for_excel`), in Node 5 score order | `node5_final_qdrant_search.py:97-112` |
| Logged cost | The bot logged $0.0003-0.013 per query (28 queries, May-June 2025). It priced every call with the `GPT_4O_MINI_*_PRICE` env values, which are unknown. So the logged cost does not tell the model. | `data/messages.html`, `helpers.py:58-68` |

## Deviations from production v1

| # | What | Why | Effect on comparability |
|---|---|---|---|
| 1 | Calls go through OpenRouter (`research.common.llm`), not OpenAI direct. Default model `openai/gpt-4o` for all LLM nodes, temperature 0, seed 42. | One API for all models (plan 5.5). The paper names `gpt-4o`. | `openai/gpt-4o` is an alias. Its snapshot may differ from the 2025 one. `openai/gpt-4o-2024-11-20` can be set with `model=`. The paper's `gpt-4o-mini` for Node 1 can be set with `node_models={"node1": "openai/gpt-4o-mini"}`. |
| 2 | Model is set explicitly, per node if needed (`model`, `node_models`). | v1 read one env variable with a misleading name. | None. The config logs the model of every node. |
| 3 | Cost comes from OpenRouter usage, not from the mini price constants. | The v1 constants priced `gpt-4o` calls at mini prices. | v1's logged costs are not comparable to ours. |
| 4 | Index source: official 2022 list, 12,813 codes (`processed/reference/codes.csv`). v1 used a 2025 scrape of tarif.customs.uz with 13,138 codes. | The labels follow the 2022 version. The v1 xlsx is not available. | The candidate pool differs a little. The labels match the 2022 list better, so this may help the rebuild slightly. |
| 5 | Index text: `full_name` with " : " changed to ": ", then v1's cleaning (lower case, ":" to " > ", collapse spaces). Payload uses v1 field names and prefixes. | Rebuilds the v1 text from our data. | We checked the 87 distinct names that v1 showed in bot answers. 50 are equal after cleaning. 34 are shorter suffixes of ours, because the answer LLM shortened them. 3 differ. |
| 6 | Payload "Ед. изм." holds the 2022 supplementary unit (often empty). v1 held the site's basic unit (often "кг"). | Our list has only the supplementary unit. | None on codes. The unit is shown only in the chat answer, which the rebuild does not run (see 11). |
| 7 | Notes come from `processed/reference/notes.csv`, put into the v1 xlsx layout. There is one merged text per section and chapter, with the type label "Примечания". v1 had one row per note type. | v1's `tnved_notes.xlsx` is not available. The 2022 PDF is the source for the labels. | Same notes content. The note-type lines in the prompt differ. |
| 8 | Notes are cut where the code table starts (the line "Доп. / Код" or "Код Доп."). | Bug in `notes.csv`: each chapter text runs on into the full code table of the chapter. For example, chapter 84 has 146,575 characters, of which 12,622 are notes. | Without the cut, Node 2 inputs would be up to 10 times longer than in v1. After the cut, the lengths are within 25% of the client notes file for every chapter. Chapters 50 and 81 have no notes (v1: 77 and 81), so Node 2 makes no call for them. |
| 9 | Explanations come from `processed/reference/explanations.csv`: `Пояснения AI.xlsx`, plus the full chapter 39 text. Layout: section row `Номер="I"`, chapter row `"Группа 01"`, heading row `"0101"`. Empty texts become "---", as in v1. | v1's `tnved_explanations.xlsx` is not available. | Chapter 39 is longer than v1's copy, which was probably cut at 32,767 characters. Otherwise the same source. |
| 10 | Local embedded Qdrant (`processed/indexes/qdrant_v1`), exact search. v1 used a Qdrant server with HNSW, which is approximate. | No server needed. | Small rank differences are possible near ties. |
| 11 | Node 5 always uses its batch ("excel") branch. `mode="excel"` (default) also uses the batch Node 1 prompt. `mode="chat"` uses the chat Node 1 prompt, which can return `not_a_valid_query`. | The client run and the stored outputs (B6) used the batch path. The chat answer only formats the same codes. | Chat mode skips one formatting call, so its latency and cost are lower than the deployed chat bot. |
| 12 | With `correction_index="none"` the expert-correction search returns no hits. With `"correction_split"` it searches the 300 correction pairs only, with ids from `uuid5(pair_id)`. | v1's index was empty during the clean runs. A random `uuid4` would add duplicates on every rebuild. | Same as v1 with an empty index. A4 uses only the correction split. |
| 13 | A missing API key stops the query with an error. | v1's `except Exception` retry loops would hide it and return empty sets. | None on valid runs. |
| 14 | Node 5 also runs a second search with the same vector: forbidden codes removed, no permitted filter. The result is saved as `extras.backfill_codes`. | Needed for fixed-k (A6) when the dynamic set has fewer than k codes. It costs no API call. | The main output does not change. |
| 15 | Kept as in v1: an empty final permitted set gives the unfiltered top-50, minus forbidden codes. `extras.fallback_unfiltered` records it. | The plan asks to keep v1 behaviour and report it. The paper says the system then returns no codes. | Report the rate. The paper text and the code disagree here. |
| 16 | `graph_runner.run_graph` and `log_to_csv` are not used. Predictions go to `runs/<id>/predictions.jsonl`. | The log bug (`permitted_codes` key) does not matter here. | None. |
| 17 | Stand-ins with no effect: `send_msg` (only in commented-out code) and `tokenizer` (only a debug count that is never printed). The initial state has `total_cost_per_query=0.0`. | No Telegram connection and no extra download. | None. |
| 18 | The code is the repo HEAD, `5dddcf8` (2025-06-13). | The stored outputs (B6) mix versions v4.0-v5.2. | The re-run is the reference v1, not B6. |
| 19 | Calls run one after another, as in v1. Latency is measured on this machine through OpenRouter. | Same as v1. | Not comparable to the paper's 57.4 s (CPU VM, OpenAI direct). |
| 20 | Set `PYTHONHASHSEED=0` for v1 runs. The config records it (`python_hash_seed`). | `helpers.get_explanations` loops over a Python set of chapter codes. The set order changes with the hash seed of each process. So the Node 3 call order, the LLM inputs and the outputs change from process to process. Production v1 had the same random order. | A fixed seed makes the run repeatable and lets the cache work. It is one fixed draw of v1's random order, not a change of logic. Two processes without the seed gave different code lists on 24 of 50 dev queries (`pre_v1` vs `v1_mini_dev200`, 2026-12-23). |

## Ablation flags

- `skip_node2` (A1): Node 2 returns empty sets and no text.
- `skip_node3` (A2): Node 3 returns empty sets. There is no refined query, so Node 5 uses the original query, as v1 does when `improved_query` is missing.
- `skip_node4` (A3): v1 paper Table 3 in code. permitted = (notes ∪ explanations permitted) − (notes ∪ explanations forbidden). forbidden = union of the two forbidden sets.
- `no_query_norm` (A5): Node 1 makes no LLM call and retrieves with the raw text. The Node 3 refinement stays.
- `fixed_k` (A6): `selected_codes` = the dynamic set in v1 order, cut or filled up from `backfill_codes` to exactly k. A6 can also be computed offline from a normal run's extras.
- `correction_index` (A4): `"none"` or `"correction_split"`.

## Data notes for the owner

- Fixed on 2026-12-23, before all test runs: `processed/reference/notes.csv` (also used by `research/common/reference.py`) had chapter notes that ran on into the code table. The PDF parser now cuts them (`scripts/parse_nomenclature_pdf.py`). The v1 rebuild also cuts them itself.

## Fixes and measured runs (2026-12-23)

Fixes (no change to v1 logic):
- Index meta file: the build wrote its info to `META.json`. Qdrant local keeps its own `meta.json` in the same folder. macOS file names ignore case, so the build overwrote the Qdrant collection configs. Build info now goes to `v1_index_meta.json`. `scripts/build_index_v1.py --repair-meta` fixes an old folder without new embeddings.
- Worker threads: the runner shares one system across `--workers` threads. The system uses one Qdrant client behind a lock. A test checks that 4 threads give the same results as one thread.

`v1_mini_dev50` (dev, first 50, `model=openai/gpt-4o-mini`, `correction_index=none`, 4 workers):
- 0 errors, 0 empty sets, 0 `fallback_unfiltered`, 0 parse fallbacks.
- HitRate 0.680 [0.540, 0.800]; Hit@1 0.280; MRR 0.431; set size mean 6.9, median 5.
- 8.98 chat calls per query (Node 2 and Node 3 split long texts), plus 2 embedding calls.
- 49,144 tokens in and 2,549 tokens out per query. Node 3 uses the most (26,632 in).
- Cost $0.0089 per query without cache. Latency 54.7 s mean, 99 s p95 (one query).
- Wall time with 4 workers: 14.2 s per query.
- Estimate for test (739 queries): about $6.6 (bootstrap 95% CI $5.7-7.5), about 3 hours with 4 workers.

Run-to-run variation (2026-12-23):
- Without `PYTHONHASHSEED`, v1 is not repeatable: a second run of the first 50 dev queries changed the code list on 24 of 50 queries. HitRate on those 52 queries was 0.635 (first 50 in `v1_mini_dev50`: 0.680).
- With `PYTHONHASHSEED=0`, two runs of 4 queries gave the same codes, and the second run came fully from the cache.
- Test command: `PYTHONHASHSEED=0 uv run python -m research.eval.run --system v1 --split test --config model=openai/gpt-4o-mini correction_index=none --workers 4 --yes-spend`.
