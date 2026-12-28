# Paper analysis scripts

Each script reads run outputs under `runs/` and writes its result to `runs/_analysis/<name>/`.
Run from the repository root: `PYTHONPATH=. uv run python research/analysis/paper_scripts/<script>.py`.
No script calls an API.

| Script | Output | Paper |
|---|---|---|
| paper_ana.py | runs/_analysis/paper_ana/paper_ana.json | subsets by rewrite, code validity, B8 subsets |
| controls.py | runs/_analysis/controls/controls.json | fixed-k comparisons of B7, B9, B9h, B10 with v2 |
| cluster.py | runs/_analysis/cluster/ | file-level intervals (Table 16) |
| b8_textleak.py | runs/_analysis/b8_textleak/ | text-leak-only analysis of B8 |
| b9sh_fixedk.py | runs/_analysis/tau_match/b9sh_fixedk.json | B9sh minus v2 at fixed k |
| coverage_and_b7valid.py | runs/_analysis/free_checks/ | gold coverage of each system's candidate codes; B7 with invalid codes removed |

`research/analysis/tau_match.py` gives the matched-set-size comparison (Table 6).
With the released predictions (`release/predictions/`), copy each file to `runs/<run_id>/predictions.jsonl` to rerun these scripts.
