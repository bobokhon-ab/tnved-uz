"""Download the current Uzbekistan TN VED code table from the customs site (Russian).

Page:  notarif.customs.uz -> Справочник -> Коды ТН ВЭД -> "ТН ВЭД (общий)"  (table id: hscode10al)
Data:  GET /notarif/spravochnik?table=hscode10al&q=&lang=ru&page=<n>&size=50
       answer: {"total": 13140, "size": 50, "columns": [...], "page": n, "rows": [...]}
       The server caps size at 50 -> about 263 requests.
Columns: KOD_2, ZNAK_2 (chapter), KOD_4, ZNAK_4 (heading), KOD_6, ZNAK_6 (subheading),
         KOD (10 digits), ZNAK_10 (name), UNIT_COMB (unit).

Polite: one request at a time, DELAY seconds apart. Every page is cached in pages/.
On a rate-limit answer the script stops at once; re-run later to continue.

Writes: processed/nomenclature/site_current/
    pages/<n>.json   raw answers
    codes.csv        all rows (code as text)
    META.json        date, source, counts
Run: uv run -q --no-project --with requests python -I scripts/download_tnved_table.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)  # the site's certificate chain fails checks

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "processed" / "nomenclature" / "site_current"
PAGES = OUT / "pages"
BASE = "https://notarif.customs.uz/notarif"
SIZE = 50
DELAY = 1.0
HEADERS = {"User-Agent": "Mozilla/5.0", "X-Requested-With": "XMLHttpRequest",
           "Referer": f"{BASE}/", "Origin": "https://notarif.customs.uz"}
COLS = ["KOD_2", "ZNAK_2", "KOD_4", "ZNAK_4", "KOD_6", "ZNAK_6", "KOD", "ZNAK_10", "UNIT_COMB"]


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    s.verify = False
    s.get(f"{BASE}/", timeout=30)
    s.post(f"{BASE}/langT", data={"lang": "RU"}, timeout=30).raise_for_status()
    return s


def get_page(s: requests.Session, n: int) -> dict:
    cache = PAGES / f"{n:04d}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    time.sleep(DELAY)
    r = s.get(f"{BASE}/spravochnik",
              params={"table": "hscode10al", "q": "", "lang": "ru", "page": n, "size": SIZE}, timeout=90)
    if r.status_code == 429 or '"rateLimited"' in r.text[:200]:
        raise RuntimeError(f"rate limited: {r.text[:200]}")
    r.raise_for_status()
    d = r.json()
    if "rows" not in d:
        raise RuntimeError(f"unexpected answer: {str(d)[:200]}")
    cache.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return d


def main() -> int:
    PAGES.mkdir(parents=True, exist_ok=True)
    s = session()
    first = get_page(s, 0)
    total, size = first["total"], first["size"]
    n_pages = -(-total // size)
    rows = []
    try:
        for n in range(n_pages):
            d = first if n == 0 else get_page(s, n)
            rows += d["rows"]
            if n % 25 == 0:
                print(f"{datetime.now():%H:%M:%S} page {n + 1}/{n_pages}, rows {len(rows):,}", flush=True)
    except RuntimeError as e:
        print(f"STOPPED at page {n}: {e}. Cached pages are kept; re-run later.", flush=True)
        return 2

    with (OUT / "codes.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else str(r.get(k)).strip()) for k in COLS})
    codes = [str(r.get("KOD", "")).strip() for r in rows]
    meta = {"downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": f"{BASE}/spravochnik?table=hscode10al&lang=ru", "total_reported": total,
            "rows": len(rows), "unique_codes": len(set(codes)),
            "code_lengths": {str(k): sum(len(c) == k for c in codes) for k in sorted({len(c) for c in codes})}}
    (OUT / "META.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
