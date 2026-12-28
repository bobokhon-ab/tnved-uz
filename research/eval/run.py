"""Run one system on one split. The single entry point for all experiments.

    uv run python -m research.eval.run --system b1_bm25 --split dev [--limit 50]
        [--config key=value ...] [--run-id NAME] [--yes-spend] [--workers 4] [--resume]
        [--retry-errors] [--max-consecutive-errors 10]

Writes runs/<run_id>/: config.json, predictions.jsonl (one line per query, flushed at once),
metrics.json, log.txt.

- --limit N takes the first N rows of the split file (fixed order, so runs are comparable).
- --config values are parsed as JSON when possible (5, 0.1, true, null, [1,2], {"a":1});
  True/False also work; anything else stays a string.
- Spend guard: a system whose class attribute `paid` or config()["paid"] is True does not run
  without --yes-spend. Do a cost check first: --split dev --limit 50 --yes-spend.
- --resume (with --run-id) skips pair_ids already in predictions.jsonl. Without --resume an
  existing run folder with predictions is an error, so runs never mix by accident.
  A broken last line (process killed while writing) is cut off before the run continues.
- --retry-errors (with --resume) runs again the queries whose prediction has an error. The old
  error lines move to predictions_errors_retried.jsonl, so predictions.jsonl keeps one line per query.
- --max-consecutive-errors N (default 10, 0 = off) stops the run after N errors in a row
  (a wrong model id, no credit left, provider down). No metrics are written then; fix the cause
  and continue with --resume --retry-errors.
- Systems get the query with gold=None and chapter=None (the chapter comes from the gold code).
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import logging
import os
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import metadata
from pathlib import Path

from research.common import paths
from research.common.schema import Prediction, clean_codes, read_predictions
from research.eval import metrics
from research.eval.score import score_predictions, select_queries, split_hash, write_json
from research.systems import REGISTRY, discover, get_system

log = logging.getLogger("research.run")
PACKAGES = ("numpy", "pandas", "scipy", "openai", "httpx", "python-dotenv", "rank-bm25",
            "sentence-transformers", "qdrant-client", "pymorphy3")


def parse_value(s: str):
    if s in ("True", "False"):
        return s == "True"
    if s == "None":
        return None
    try:
        return json.loads(s)
    except ValueError:
        return s


def parse_config(items: list[str] | None) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--config needs key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = parse_value(v)
    return out


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    status = run("status", "--porcelain", "--untracked-files=no")
    changed = [x for x in run("diff", "--name-only", "HEAD").splitlines() if x]
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(status), "changed_files": changed,
            "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None}


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")}  # set order (v1 iterates sets of strings)
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def _setup_logging(run_dir: Path) -> logging.Handler:
    h = logging.FileHandler(run_dir / "log.txt", encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(h)
    if not any(isinstance(x, logging.StreamHandler) and not isinstance(x, logging.FileHandler)
               for x in root.handlers):
        s = logging.StreamHandler()
        s.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        root.addHandler(s)
    root.setLevel(logging.INFO)
    return h


def safe_predict(system, q, name: str) -> Prediction:
    """Call system.predict on a copy of q without gold (and without the gold chapter). Never raises."""
    q2 = dataclasses.replace(q, gold=None, chapter=None)
    t0 = time.perf_counter()
    try:
        p = system.predict(q2)
    except Exception as e:  # noqa: BLE001 - a system bug must not stop the run
        log.exception("predict failed on %s", q.pair_id)
        p = Prediction(pair_id=q.pair_id, system=name, ranked_codes=[], error=f"{type(e).__name__}: {e}")
    wall = time.perf_counter() - t0
    if not isinstance(p, Prediction):
        p = Prediction(pair_id=q.pair_id, system=name, ranked_codes=[],
                       error=f"predict returned {type(p).__name__}, not Prediction")
    if p.pair_id != q.pair_id:
        p.extras["runner_pair_id_fixed"] = p.pair_id
        p.pair_id = q.pair_id
    p.system = p.system or name
    ranked = clean_codes(p.ranked_codes)
    selected = None if p.selected_codes is None else clean_codes(p.selected_codes)
    if ranked != list(p.ranked_codes or []) or (selected is not None and selected != list(p.selected_codes)):
        p.extras["runner_cleaned_codes"] = True
    p.ranked_codes, p.selected_codes = ranked, selected
    if not p.latency_s:
        p.latency_s = wall
    p.extras.setdefault("runner_wall_s", wall)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--split", required=True,
                    help="name of a csv in processed/splits/ (dev, correction, test, rw_raw, rw_llm, ...)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--yes-spend", action="store_true", help="allow paid API calls")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true", help="continue runs/<run-id>/")
    ap.add_argument("--retry-errors", action="store_true",
                    help="with --resume: run again the queries whose prediction has an error")
    ap.add_argument("--max-consecutive-errors", type=int, default=10,
                    help="stop after this many errors in a row (0 = never stop)")
    a = ap.parse_args(argv)

    cfg_in = parse_config(a.config)
    discover()
    cls = REGISTRY.get(a.system)
    if cls is None:
        from research.systems import FAILED
        print(f"unknown system {a.system!r}. Known: {', '.join(sorted(REGISTRY))}"
              + (f"\nModules that failed to import: {FAILED}" if FAILED else ""), file=sys.stderr)
        return 2
    if getattr(cls, "paid", False) and not a.yes_spend:
        print(_spend_msg(a.system), file=sys.stderr)
        return 2
    if a.resume and not a.run_id:
        ap.error("--resume needs --run-id")
    if a.retry_errors and not a.resume:
        ap.error("--retry-errors needs --resume")

    run_id = a.run_id or f"{a.system}_{a.split}{f'_n{a.limit}' if a.limit else ''}_{dt.datetime.now():%Y%m%d-%H%M%S}"
    run_dir = paths.RUNS / run_id
    pred_path = run_dir / "predictions.jsonl"
    if pred_path.exists() and pred_path.stat().st_size > 0 and not a.resume:
        print(f"{run_dir} already has predictions. Use --resume or another --run-id.", file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    handler = _setup_logging(run_dir)
    try:
        return _run(a, cfg_in, run_id, run_dir, pred_path)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
        if not (run_dir / "config.json").exists():   # refused before start: leave no empty folder
            (run_dir / "log.txt").unlink(missing_ok=True)
            try:
                run_dir.rmdir()
            except OSError:
                pass


def _cut_broken_tail(pred_path: Path) -> int:
    """A process killed while writing can leave a last line without a newline: cut it off.
    Returns the number of bytes cut."""
    data = pred_path.read_bytes()
    if not data or data.endswith(b"\n"):
        return 0
    keep = data.rfind(b"\n") + 1
    log.warning("cut a broken last line (%d bytes) from %s", len(data) - keep, pred_path)
    pred_path.write_bytes(data[:keep])
    return len(data) - keep


def _move_errors(pred_path: Path, errors_path: Path) -> int:
    """Move the lines whose prediction has an error to errors_path; return how many moved."""
    lines = [x for x in pred_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    bad = [x for x in lines if Prediction.from_json(x).error is not None]
    if not bad:
        return 0
    with errors_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(bad) + "\n")
    bad_set = set(bad)
    tmp = pred_path.with_name(pred_path.name + ".tmp")
    tmp.write_text("".join(x + "\n" for x in lines if x not in bad_set), encoding="utf-8")
    os.replace(tmp, pred_path)
    log.info("retry: moved %d error predictions to %s", len(bad), errors_path.name)
    return len(bad)


def _spend_msg(name: str) -> str:
    return (f"System {name!r} makes paid API calls and --yes-spend is missing.\n"
            f"First run a cost check: uv run python -m research.eval.run --system {name} "
            f"--split dev --limit 50 --yes-spend\nThen check the cost in metrics.json "
            f"(cost_latency.cost_usd) before a full run.")


def _run(a, cfg_in: dict, run_id: str, run_dir: Path, pred_path: Path) -> int:
    queries = select_queries(a.split, a.limit)
    h = split_hash(a.split)
    log.info("run %s: system=%s split=%s (%s) queries=%d", run_id, a.system, a.split, h, len(queries))

    system = get_system(a.system, **cfg_in)
    sys_cfg = system.config() if hasattr(system, "config") else dict(cfg_in)
    if sys_cfg.get("paid") and not a.yes_spend:
        print(_spend_msg(a.system), file=sys.stderr)
        return 2

    cfg_path = run_dir / "config.json"
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    if a.resume and cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        problems = [k for k, new in (("system", a.system), ("split", a.split), ("split_hash", h),
                                     ("limit", a.limit)) if cfg.get(k) != new]
        if json.dumps(cfg.get("system_config"), sort_keys=True, default=str) != json.dumps(sys_cfg, sort_keys=True, default=str):
            problems.append("system_config")
        if problems:
            print(f"cannot resume: {problems} differ from {cfg_path}", file=sys.stderr)
            return 2
        entry = {"date": now, "git": git_info()}
        if pred_path.exists():
            entry["cut_broken_tail"] = _cut_broken_tail(pred_path)
            if a.retry_errors:
                entry["retried_errors"] = _move_errors(pred_path, run_dir / "predictions_errors_retried.jsonl")
        cfg.setdefault("resumed_at", []).append(entry)
    else:
        cfg = {
            "run_id": run_id, "system": a.system, "system_config": sys_cfg, "cli_config": cfg_in,
            "split": a.split, "split_hash": h, "split_file": str((paths.SPLITS / f"{a.split}.csv").relative_to(paths.ROOT)),
            "limit": a.limit, "n_queries": len(queries), "workers": a.workers, "yes_spend": a.yes_spend,
            "seed": 42, "date": now, "git": git_info(), "versions": versions(),
            "argv": sys.argv[1:],
        }
    write_json(cfg_path, cfg)

    done = set()
    if pred_path.exists():
        done = {p.pair_id for p in read_predictions(pred_path)}
    todo = [q for q in queries if q.pair_id not in done]
    log.info("to do: %d (already done: %d)", len(todo), len(done))

    lock = threading.Lock()
    n_done, n_err, n_streak, t0 = 0, 0, 0, time.time()
    stop = threading.Event()
    max_streak = a.max_consecutive_errors
    step = max(1, len(todo) // 20)
    with pred_path.open("a", encoding="utf-8") as f:
        def write(p: Prediction):
            nonlocal n_done, n_err, n_streak
            with lock:
                f.write(p.to_json() + "\n")
                f.flush()
                n_done += 1
                n_err += p.error is not None
                n_streak = n_streak + 1 if p.error is not None else 0
                if n_done % step == 0 or n_done == len(todo):
                    log.info("%d/%d done, %d errors, %.1fs", n_done, len(todo), n_err, time.time() - t0)
                if max_streak > 0 and n_streak >= max_streak and not stop.is_set():
                    log.error("%d errors in a row, stopping. Last error: %s", n_streak, p.error)
                    stop.set()

        if a.workers <= 1:
            for q in todo:
                write(safe_predict(system, q, a.system))
                if stop.is_set():
                    break
        else:
            pool = ThreadPoolExecutor(max_workers=a.workers)
            futs = [pool.submit(safe_predict, system, q, a.system) for q in todo]
            written = set()
            try:
                for fu in as_completed(futs):
                    write(fu.result())
                    written.add(fu)
                    if stop.is_set():
                        break
            except KeyboardInterrupt:
                log.warning("interrupted: finished predictions are saved; use --resume")
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            pool.shutdown(wait=True, cancel_futures=stop.is_set())
            for fu in futs:  # after a stop: keep the predictions that finished anyway
                if fu not in written and fu.done() and not fu.cancelled():
                    write(fu.result())

    if stop.is_set():
        print(f"\nrun stopped after {max_streak} errors in a row ({n_done} of {len(todo)} written). "
              f"Fix the cause, then continue with: --run-id {run_id} --resume --retry-errors", file=sys.stderr)
        return 3
    if n_err:
        log.warning("%d predictions have an error. Run them again with --resume --retry-errors", n_err)

    preds = read_predictions(pred_path)
    _, s = score_predictions(preds, queries)
    s.update(run_id=run_id, system=a.system, split=a.split, split_hash=h, limit=a.limit)
    write_json(run_dir / "metrics.json", s)
    summary = metrics.format_summary(s)
    log.info("metrics for %s\n%s", run_id, summary)
    print(f"\nrun folder: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
