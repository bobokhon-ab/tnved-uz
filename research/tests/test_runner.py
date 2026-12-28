"""Runner end to end with a tiny dummy system and a temp runs folder."""
import json
import time

import pytest

import research.systems as systems
from research.common import paths
from research.common.schema import Prediction, load_split, read_predictions
from research.eval import run, score


class Dummy:
    """Returns the chapter prefix padded with zeros; fails on one query; checks gold is hidden."""
    paid = False

    def __init__(self, fail_every=0, paid=False, delay=0):
        self.fail_every, self.paid_cfg, self.n, self.delay = fail_every, paid, 0, delay

    def config(self):
        return {"fail_every": self.fail_every, "paid": self.paid_cfg}

    def predict(self, q):
        assert q.gold is None and q.chapter is None
        self.n += 1
        time.sleep(self.delay)
        if self.fail_every and self.n % self.fail_every == 0:
            raise RuntimeError("dummy failure")
        return Prediction(q.pair_id, "dummy", ["8471300000", "8471300000", "bad"], latency_s=0.01)


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", tmp_path)
    systems.register("_dummy")(Dummy)
    yield tmp_path
    systems.REGISTRY.pop("_dummy", None)


def test_end_to_end(runs):
    rc = run.main(["--system", "_dummy", "--split", "dev", "--limit", "6", "--run-id", "r1",
                   "--config", "fail_every=3", "--workers", "2"])
    assert rc == 0
    d = runs / "r1"
    assert {p.name for p in d.iterdir()} >= {"config.json", "predictions.jsonl", "metrics.json", "log.txt"}
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["system_config"] == {"fail_every": 3, "paid": False}
    assert cfg["split_hash"] == score.split_hash("dev") and len(cfg["split_hash"]) == 12
    assert "commit" in cfg["git"] and "python" in cfg["versions"]
    preds = read_predictions(d / "predictions.jsonl")
    assert len(preds) == 6
    assert sum(p.error is not None for p in preds) == 2
    ok = [p for p in preds if p.error is None]
    assert all(p.ranked_codes == ["8471300000"] for p in ok)        # cleaned: no dup, no junk
    m = json.loads((d / "metrics.json").read_text())
    assert m["n"] == 6 and m["n_error"] == 2 and m["n_missing"] == 0
    gold = {q.pair_id: q.gold for q in load_split("dev")[:6]}
    exp = sum(g == "8471300000" for g in gold.values()) / 6
    assert m["hit"]["mean"] == pytest.approx(exp)


def test_resume_and_refuse_overwrite(runs):
    assert run.main(["--system", "_dummy", "--split", "dev", "--limit", "3", "--run-id", "r2"]) == 0
    # same run id without --resume: refused
    assert run.main(["--system", "_dummy", "--split", "dev", "--limit", "3", "--run-id", "r2"]) == 2
    # drop one line, resume fills it again
    p = runs / "r2" / "predictions.jsonl"
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[:2]) + "\n")
    assert run.main(["--system", "_dummy", "--split", "dev", "--limit", "3", "--run-id", "r2", "--resume"]) == 0
    preds = read_predictions(p)
    assert len(preds) == 3 and len({x.pair_id for x in preds}) == 3
    cfg = json.loads((runs / "r2" / "config.json").read_text())
    assert len(cfg["resumed_at"]) == 1
    # resume with a different limit: refused
    assert run.main(["--system", "_dummy", "--split", "dev", "--limit", "4", "--run-id", "r2", "--resume"]) == 2


def test_retry_errors_and_broken_tail(runs):
    args = ["--system", "_dummy", "--split", "dev", "--limit", "6", "--run-id", "r5", "--config", "fail_every=3"]
    assert run.main(args) == 0
    p = runs / "r5" / "predictions.jsonl"
    assert sum(x.error is not None for x in read_predictions(p)) == 2
    with p.open("a") as f:
        f.write('{"pair_id": "half a li')       # killed while writing
    assert run.main(args + ["--resume", "--retry-errors"]) == 0
    preds = read_predictions(p)
    assert len(preds) == 6 and len({x.pair_id for x in preds}) == 6
    # the new Dummy fails on its 3rd call; it gets only the 2 retried queries, so none fail
    assert sum(x.error is not None for x in preds) == 0
    assert len((runs / "r5" / "predictions_errors_retried.jsonl").read_text().splitlines()) == 2
    entry = json.loads((runs / "r5" / "config.json").read_text())["resumed_at"][-1]
    assert entry["retried_errors"] == 2 and entry["cut_broken_tail"] > 0
    m = json.loads((runs / "r5" / "metrics.json").read_text())
    assert m["n"] == 6 and m["n_error"] == 0
    # --retry-errors without --resume is refused
    with pytest.raises(SystemExit):
        run.main(["--system", "_dummy", "--split", "dev", "--run-id", "r6", "--retry-errors"])


@pytest.mark.parametrize("workers", ["1", "3"])
def test_stop_after_errors_in_a_row(runs, workers):
    rid = f"r7_{workers}"
    rc = run.main(["--system", "_dummy", "--split", "dev", "--limit", "20", "--run-id", rid,
                   "--config", "fail_every=1", "delay=0.05", "--max-consecutive-errors", "4", "--workers", workers])
    assert rc == 3
    d = runs / rid
    n = len(read_predictions(d / "predictions.jsonl"))
    assert 4 <= n < 20 and not (d / "metrics.json").exists()


def test_spend_guard(runs, capsys):
    rc = run.main(["--system", "_dummy", "--split", "dev", "--limit", "2", "--run-id", "r3",
                   "--config", "paid=true"])
    assert rc == 2
    assert "--split dev --limit 50 --yes-spend" in capsys.readouterr().err
    assert not (runs / "r3").exists()
    assert run.main(["--system", "_dummy", "--split", "dev", "--limit", "2", "--run-id", "r3",
                     "--config", "paid=true", "--yes-spend"]) == 0


def test_score_cli_recomputes(runs):
    assert run.main(["--system", "_dummy", "--split", "dev", "--limit", "4", "--run-id", "r4"]) == 0
    d = runs / "r4"
    before = json.loads((d / "metrics.json").read_text())
    (d / "metrics.json").unlink()
    score.main([str(d)])
    after = json.loads((d / "metrics.json").read_text())
    assert after["hit"] == before["hit"] and after["n"] == 4
    # bare predictions file against another split: every pair missing
    out = runs / "m.json"
    score.main([str(d / "predictions.jsonl"), "--split", "test", "--out", str(out)])
    m = json.loads(out.read_text())
    assert m["n_missing"] == m["n"] and m["n_predictions_outside_split"] == 4


def test_parse_value():
    assert run.parse_value("5") == 5 and run.parse_value("0.5") == 0.5
    assert run.parse_value("true") is True and run.parse_value("False") is False
    assert run.parse_value('{"a": [1]}') == {"a": [1]} and run.parse_value("gpt-4o") == "gpt-4o"
    assert run.parse_value("openai/gpt-4o") == "openai/gpt-4o"
