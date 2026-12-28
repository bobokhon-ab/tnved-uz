"""B8 leak analysis on a synthetic run (no network, gold read only by the analysis)."""
from __future__ import annotations

from research.analysis import b8_leak
from research.analysis._common import load_run
from research.common.schema import Prediction
from research.tests.test_analysis import needs_metrics, write_run, write_split


@needs_metrics
def test_b8_leak_flags_and_summary(tmp_path):
    splits, runs = tmp_path / "splits", tmp_path / "runs"
    text = "Куртки мужские из хлопчатобумажной ткани с капюшоном на молнии для взрослых"
    write_split(splits, "syn", [("p1", "6201400000", text), ("p2", "8471300000", "ноутбук игровой"),
                                ("p3", "0101210000", "лошади чистопородные")])
    leak = [{"url": "https://ifcg.ru/a", "title": "x", "content": f"Товар: {text}. Код 6201 40 000 0"}]
    gold_only = [{"url": "https://alta.ru/b", "title": "y", "content": "код 8471300000 ноутбуки"}]
    preds = [Prediction("p1", "b8_llm_web", ["6201400000"], extras={"search_results": leak}),
             Prediction("p2", "b8_llm_web", ["8471410000"], extras={"search_results": gold_only}),
             Prediction("p3", "b8_llm_web", ["0101210000"], extras={"search_results": []})]
    write_run(runs, "b8x", "syn", preds, system="b8_llm_web")
    run = load_run(runs / "b8x", splits_dir=splits)
    df = b8_leak.flags_table(run).set_index("pair_id")
    assert df.at["p1", "text_leak"] and df.at["p1", "gold_in_results"] and df.at["p1", "gold_and_text_same_result"]
    assert not df.at["p2", "text_leak"] and df.at["p2", "gold_in_results"] and df.at["p2", "any_leak"]
    assert not df.at["p3", "any_leak"] and df.at["p3", "n_results"] == 0
    s = b8_leak.summary(df.reset_index()).set_index("group")
    assert s.at["all queries", "n"] == 3 and s.at["without any leak", "n"] == 1
    assert s.at["without any leak", "HitRate"].startswith("1.000")
