"""Parse the stored v1 bot outputs (B6) and the chat history (latency of the deployed bot).

Reads (read only):
    data/output/*.xlsx      bot result files (June 2025) and "_formatted_" input copies
    data/messages.html      Telegram chat between the owner ("bob") and the bot
    processed/labeled_clean.csv, processed/splits/*.csv
Writes: processed/v1_outputs/
    predictions_all.csv     one row per result row: run, time, leak status, pair_id, split, true code, codes
    b6_predictions.csv      B6: for each pool pair, the latest CLEAN run (before the correction index was filled)
    latency_queries.csv     typed queries: query time -> answer time
    latency_excel.csv       Excel runs: upload time -> result file time, rows, seconds per row
    REPORT.md               counts, leak timeline, raw HitRate per leak status, latency stats

Leak timeline (from messages.html):
    until 2025-06-11 11:44:25  correction ("self-learn") index empty                     -> clean
    2025-06-11 11:44:25        525 SELF_LEARN rewrites added (rewrites of the 1 - xx rows)   -> leaky after this
    2025-06-13 12:31:04        540 rows with placeholder codes added; more SELF_LEARN copies
    2025-06-28 12:32:29        43 Ozon rows added
Message IDs grow with time, so "clean" = result message ID < 632984 (the first "added 525" notice).

Run: uv run -q --no-project --with openpyxl python -I scripts/parse_v1_outputs.py
"""

from __future__ import annotations

import csv
import html
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from clean_data import apply_owner_fixes, dedup_key, norm_code, norm_text  # noqa: E402

OUT_DIR = ROOT / "data" / "output"
CHAT = ROOT / "data" / "messages.html"
CLEAN = ROOT / "processed" / "labeled_clean.csv"
SPLITS = ROOT / "processed" / "splits"
OUT = ROOT / "processed" / "v1_outputs"
FIRST_LEAK_MSG = 632984  # "✅ Успешно добавлено 525 товаров в векторную базу данных." 2025-06-11 11:44:25
CODE10 = re.compile(r"(?<!\d)\d{10}(?!\d)")


def parse_chat() -> list[dict]:
    t = CHAT.read_text(encoding="utf-8")
    out, sender = [], None
    for m in re.split(r'<div class="message ', t)[1:]:
        mid = re.search(r'id="message(-?\d+)"', m)
        date = re.search(r'title="(\d{1,2} \w+ \d{4}, \d{1,2}:\d{2}:\d{2})', m)
        fn = re.search(r'<div class="from_name">\s*(.*?)\s*</div>', m, re.S)
        if fn:
            sender = " ".join(re.sub(r"<[^>]+>", "", fn.group(1)).split())
        if not (mid and date):
            continue
        text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", " ".join(
            re.findall(r'<div class="text">(.*?)</div>', m, re.S)))).split())
        files = [" ".join(html.unescape(f).split()) for f in re.findall(r'<div class="title bold">\s*(.*?)\s*</div>', m, re.S)]
        out.append({"id": int(mid.group(1)), "time": datetime.strptime(date.group(1), "%d %B %Y, %H:%M:%S"),
                    "sender": sender, "text": text, "files": files})
    return out


def read_result(path: Path):
    """Return rows of (true_code or None, description, [codes]) if this is a result file, else None."""
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return None
    head = [str(c or "").strip() for c in rows[0]]
    if "Описание" not in head or not any(h.startswith("Коды ТН ВЭД") for h in head):
        return None
    i_desc = head.index("Описание")
    i_codes = next(i for i, h in enumerate(head) if h.startswith("Коды ТН ВЭД"))
    i_true = head.index("Исходный код") if "Исходный код" in head else None
    out = []
    for r in rows[1:]:
        r = list(r) + [None] * len(head)
        desc = r[i_desc]
        if desc is None or not str(desc).strip():
            continue
        codes = CODE10.findall(str(r[i_codes] or ""))
        true = norm_code(r[i_true]) if i_true is not None else None
        out.append((true, str(desc), codes))
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    chat = parse_chat()
    time_of = {m["id"]: m["time"] for m in chat}

    # pairs and splits
    pairs = list(csv.DictReader(CLEAN.open(encoding="utf-8")))
    split_of = {}
    for name in ("dev", "correction", "test", "excluded"):
        p = SPLITS / f"{name}.csv"
        if p.exists():
            for r in csv.DictReader(p.open(encoding="utf-8")):
                split_of[r["pair_id"]] = name
    by_key = {(dedup_key(r["text"]), r["code"]): r for r in pairs}
    by_text = defaultdict(list)
    for r in pairs:
        by_text[dedup_key(r["text"])].append(r)

    allp, n_files, n_skipped = [], 0, []
    for f in sorted(OUT_DIR.glob("*.xlsx")):
        res = read_result(f)
        if res is None:
            n_skipped.append(f.name)
            continue
        n_files += 1
        msg = int(f.name.split("_", 1)[0])
        leak = "clean" if msg < FIRST_LEAK_MSG else "leaky"
        for i, (true, desc, codes) in enumerate(res):
            text = norm_text(desc)
            if true:
                text, _ = apply_owner_fixes(true, text)
            key = dedup_key(text)
            pair = by_key.get((key, true)) if true else None
            if pair is None and not true and len(by_text.get(key, [])) == 1:
                pair = by_text[key][0]  # old 2-column files: match by text only
                true = pair["code"]
            allp.append({"result_msg": msg, "file": f.name, "row": i + 1,
                         "time": time_of.get(msg, ""), "leak": leak,
                         "pair_id": pair["pair_id"] if pair else "", "split": split_of.get(pair["pair_id"], "rewrite")
                         if pair else "", "true_code": true or "", "n_codes": len(codes),
                         "hit": (true in codes) if true else "", "rank": (codes.index(true) + 1) if true in codes else "",
                         "codes": " ".join(codes), "text": desc[:200]})
    cols = ["result_msg", "file", "row", "time", "leak", "pair_id", "split", "true_code", "n_codes", "hit", "rank",
            "codes", "text"]
    with (OUT / "predictions_all.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(allp)

    # B6: latest clean run per pool pair
    b6 = {}
    for r in allp:
        if r["leak"] == "clean" and r["pair_id"] and r["split"] in ("dev", "correction", "test"):
            if r["pair_id"] not in b6 or r["result_msg"] > b6[r["pair_id"]]["result_msg"]:
                b6[r["pair_id"]] = r
    with (OUT / "b6_predictions.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(b6.values(), key=lambda r: r["pair_id"]))

    # latency: typed queries (owner text -> next bot message with a 10-digit code)
    lat_q = []
    for i, m in enumerate(chat):
        if m["sender"] != "bob" or not m["text"] or m["text"].startswith("/") or m["files"]:
            continue
        for n in chat[i + 1: i + 15]:
            if n["sender"] == "bob":
                break
            if CODE10.search(n["text"]):
                lat_q.append({"query_msg": m["id"], "time": m["time"], "seconds": (n["time"] - m["time"]).total_seconds(),
                              "query": m["text"][:120]})
                break
    with (OUT / "latency_queries.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["query_msg", "time", "seconds", "query"])
        w.writeheader()
        w.writerows(lat_q)

    # latency: Excel runs (owner upload of a non-result file -> next bot result file)
    rows_in = Counter(r["result_msg"] for r in allp)
    lat_x = []
    for i, m in enumerate(chat):
        if m["sender"] != "bob" or not m["files"]:
            continue
        for n in chat[i + 1: i + 60]:
            if n["sender"] == "bob" and n["files"]:
                break
            if n["id"] in rows_in:
                sec = (n["time"] - m["time"]).total_seconds()
                lat_x.append({"upload_msg": m["id"], "result_msg": n["id"], "time": m["time"], "rows": rows_in[n["id"]],
                              "seconds": sec, "sec_per_row": round(sec / rows_in[n["id"]], 1), "file": m["files"][0]})
                break
    with (OUT / "latency_excel.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["upload_msg", "result_msg", "time", "rows", "seconds", "sec_per_row", "file"])
        w.writeheader()
        w.writerows(lat_x)

    # report
    def hr(rows):
        rows = [r for r in rows if r["true_code"]]
        return f"{sum(r['hit'] is True for r in rows) / len(rows):.3f} (n={len(rows)})" if rows else "-"

    def stats(xs):
        xs = sorted(xs)
        if not xs:
            return "-"
        q = statistics.quantiles(xs, n=20) if len(xs) > 1 else [xs[0]] * 19
        return f"n={len(xs)}, mean {statistics.mean(xs):.1f}, median {statistics.median(xs):.1f}, p95 {q[18]:.1f}"

    L = ["# v1 stored outputs (B6) and deployed-bot latency", "",
         f"- Result files read: {n_files}. Other files skipped (input copies): {len(n_skipped)}.",
         f"- Result rows: {len(allp):,}; linked to a clean pair: {sum(1 for r in allp if r['pair_id']):,}.",
         f"- Clean runs (result message < {FIRST_LEAK_MSG}, before 2025-06-11 11:44): "
         f"{sum(r['leak'] == 'clean' for r in allp):,} rows; leaky runs: {sum(r['leak'] == 'leaky' for r in allp):,} rows.",
         "", "## Raw HitRate of the stored outputs (not final numbers; no CI)", "",
         f"- Clean runs: {hr([r for r in allp if r['leak'] == 'clean'])}",
         f"- Leaky runs: {hr([r for r in allp if r['leak'] == 'leaky'])}",
         f"- Leaky runs, rows whose SELF_LEARN rewrite was in the index: "
         f"{hr([r for r in allp if r['leak'] == 'leaky' and r['split'] in ('dev', 'correction', 'test')])}",
         "", "## B6 (latest clean run per pool pair)", "",
         f"- Pairs covered: {len(b6)} (dev {sum(r['split'] == 'dev' for r in b6.values())}, "
         f"correction {sum(r['split'] == 'correction' for r in b6.values())}, "
         f"test {sum(r['split'] == 'test' for r in b6.values())}).",
         f"- Raw HitRate on test pairs: {hr([r for r in b6.values() if r['split'] == 'test'])}",
         f"- Run dates of B6 rows: {sorted({str(r['time'])[:10] for r in b6.values()})}",
         "- The code changed between these dates (v4.0 → v5.2, June 7–10). B6 is a mix of versions; "
         "the v1 re-run is the real v1 baseline.",
         "", "## Latency of the deployed bot", "",
         f"- Typed queries (query → first answer with a code), seconds: {stats([x['seconds'] for x in lat_q])}",
         f"- Excel runs, seconds per row: {stats([x['sec_per_row'] for x in lat_x])}",
         "- Times come from Telegram message timestamps (1 s resolution)."]
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
