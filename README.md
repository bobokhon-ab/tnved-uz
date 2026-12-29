# Valid Codes and Leaky Evaluations: LLM Customs Classification at the National Level

Code for the paper of the same name: the evaluation framework, the v2 system, the baselines and the rebuild of the earlier deployed system (v1).

- Paper: arXiv preprint (link to follow)
- Dataset: https://huggingface.co/datasets/bobokhon/tnved-uz (CC BY 4.0)
- Earlier report (v1): https://doi.org/10.36227/techrxiv.177204920.00108470/v1

The task: find the 10-digit national customs code (TN VED of Uzbekistan, 2022 version, 12,813 codes) for a free-text goods description in Russian.

## What is in this repository

| Folder | What it holds |
|---|---|
| `research/eval/` | One entry point that runs any system on any split; metrics, bootstrap CIs, McNemar |
| `research/systems/` | v2 (tree navigation), the baselines B1-B10 and the v1 rebuild |
| `research/analysis/` | The scripts behind every table and figure of the paper |
| `research/prompts/` | All prompts (Russian) |
| `research/tests/` | Tests (`pytest`) |
| `scripts/` | Data preparation: cleaning, code-list parser, reference package, splits, release |
| `llm/` | The v1 pipeline, used by the v1 rebuild |

The rules for all runs (split use, logging, leakage protocol) are in `research/CONTRACT.md`. The v2 design is in `research/V2_DESIGN.md`.

## Install

1. Install [uv](https://docs.astral.sh/uv/). The code needs Python 3.11.
2. Install the packages:
   ```
   uv sync
   ```

## Recompute the paper's tables (no API calls, no cost)

The dataset includes the predictions of all test runs (codes and scores).

1. Download the dataset into a folder, for example `release/`:
   ```
   uv run hf download bobokhon/tnved-uz --repo-type dataset --local-dir release
   ```
2. Compare any runs on the test split:
   ```
   uv run python -m research.analysis.compare \
       release/predictions/v2_noex_test \
       release/predictions/b8_exa_test \
       release/predictions/b7_sonnet56_test \
       --splits-dir release/data --out results --tag main
   ```
   The output gives HitRate with its 95% CI, Hit@k, MRR, set size and the paired tests against the first run.
   For example, v2 gives HitRate 0.778 [0.748, 0.808] on 739 test items.

## Run a system

Runs of LLM systems call paid APIs through OpenRouter.

1. Put your key in a `.env` file in the project folder: `OPENROUTER_API_KEY=...`. Never commit this file.
2. Copy the dataset files to where the code reads them:
   ```
   mkdir -p processed/reference processed/splits
   cp release/reference/*.csv processed/reference/
   cp release/data/dev.csv release/data/correction.csv release/data/test.csv processed/splits/
   ```
3. Do a small cost check on dev first:
   ```
   uv run python -m research.eval.run --system v2 --split dev --limit 50 --yes-spend
   ```
4. Results go to `runs/<run_id>/`: `config.json`, `predictions.jsonl`, `metrics.json`, `log.txt`.

Systems without paid calls (for example BM25, `--system b1_bm25`) run without `--yes-spend`.

**The explanation texts are not included** (no licence to redistribute). The dataset has only their index (keys and names). The texts are public from the Eurasian Economic Commission. To use them, build `processed/reference/explanations.csv` with the columns `level, key, name, text` (the keys are in `reference/explanations_index.csv`). Without them, run v2 with `--config use_explanations=false`. The v1 rebuild needs the texts.

A response cache (`processed/cache/`) stores every API response. A run repeated with the same settings reads the cache and costs nothing.

## Tests

```
uv run pytest -q research/tests
```

Most tests need the dataset files in `processed/` (step 2 above). Tests that need the explanation texts are skipped without them.

## License

- Code: MIT (see `LICENSE`).
- Data: CC BY 4.0 (see the dataset card).

## Citation

The arXiv link and BibTeX will be added here when the paper is posted. Until then, please cite
Bobokhon Abdurakhmanov, "Valid Codes and Leaky Evaluations: LLM Customs Classification at the National Level" (preprint).
