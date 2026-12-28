"""B8 code leaks by site type: tariff / code-list page vs declaration or trade record.

Free, local, reads saved predictions and the existing leak flags only. No API calls.

    PYTHONPATH=. uv run python research/analysis/paper_scripts/b8_leak_sites.py

Reviewer question: a "code leak" (gold 10-digit code in a cited B8 search result) can be a tariff or
code-list page, which is legitimate code lookup. Only a declaration / trade record or a seller page that
lists the item with its code is a true leak of the answer.

- Code leak, text leak: runs/_analysis/b8_leak/b8_exa_test_flags.csv (made by research/analysis/b8_leak.py
  with research.systems.b8_llm_web.leak_flags). code = gold_in_results, text = text_leak.
- Gold pages: the cited results in extras["search_results"] whose URL, title or text holds the gold code
  (same test as leak_flags: b8_llm_web.gold_in_text on b8_llm_web._result_text). Domain: b8_llm_web.domain.
- Page type: DOMAIN_TYPE below (built by hand from the domains in the data), with PATH_TYPE overrides for
  domains that host both kinds of page. Types:
    tariff  (a) tariff / code-list page: nomenclature lookup, official tariff text, code reference page
    record  (b) declaration or trade record: shipment / bill-of-lading data, company trade profiles,
                conformity certificate / declaration registries, industrial product registries (GISP)
    seller  (c) marketplace, seller or product page
    other   (d) article, blog or unknown
- Item group: "record" if any gold page is (b) or (c); "tariff only" if all gold pages are (a); else "other".
- HitRate: set HitRate (gold in selected_codes), research.analysis._common.per_query, same as the paper.
- Δ = B8 − B7 in points. CI: paired bootstrap (_common.paired_test, 10,000 resamples, seed 42), items in
  flags-file order as in b8_textleak.py. McNemar exact (_common.mcnemar_test).
Writes runs/_analysis/b8_leak/b8_leak_sites.{json,md} (counts, rates and domains only, no item texts).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from research.analysis._common import as_float, load_run, mcnemar_test, paired_test, per_query
from research.systems.b8_llm_web import _result_text, domain, gold_in_text

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs" / "_analysis" / "b8_leak"
FLAGS = OUT / "b8_exa_test_flags.csv"

T, R, S, O = "tariff", "record", "seller", "other"

# domain -> (type, what the gold pages on it are)
DOMAIN_TYPE: dict[str, tuple[str, str]] = {
    # (a) tariff / code-list sites
    "ifcg.ru": (T, "TN VED code pages and explanatory notes"),
    "reglamentum.ru": (T, "TN VED code pages"),
    "kodtnved.ru": (T, "TN VED code pages and code selection"),
    "alta.ru": (T, "TN VED code pages, tariff, notes"),
    "progost.com": (T, "TN VED code pages"),
    "onefill.ru": (T, "TN VED / OKPD2 code pages"),
    "kontur.ru": (T, "TN VED code pages (marking service)"),
    "issa.ru": (T, "TN VED code pages"),
    "tks.ru": (T, "TN VED database"),
    "tws.by": (T, "TN VED tree"),
    "dopusktovara.ru": (T, "TN VED code pages with duties"),
    "tnved.info": (T, "TN VED search and tree"),
    "ved.center": (T, "TN VED code pages"),
    "catalogpro.kz": (T, "TN VED code pages"),
    "wbfox.ru": (T, "TN VED reference for marketplace categories"),
    "classifikators.ru": (T, "TN VED classifier"),
    "classinform.ru": (T, "TN VED classifier"),
    "tnvedhelper.ru": (T, "TN VED code pages"),
    "stat4market.com": (T, "TN VED code classifier"),
    "trade-tariff.service.gov.uk": (T, "UK trade tariff"),
    "forkagro.com": (T, "TN VED code pages"),
    "icustoms.org": (T, "TN VED code pages"),
    "aived.pro": (T, "TN VED code pages"),
    "lexport.io": (T, "TN VED code pages"),
    "nge.ru": (T, "TN VED group text"),
    "standartno.by": (T, "TN VED code pages"),
    "rosstandart.msk.ru": (T, "TN VED code pages"),
    "kodifikant.ru": (T, "TN VED classifier"),
    "platforma-konektor.com": (T, "HS code pages"),
    "ecofirma.su": (T, "TN VED code guide"),
    "avition.ru": (T, "TN VED code pages"),
    "ost-term.ru": (T, "TN VED code pages"),
    "boj47.uz": (T, "TN VED code pages"),
    "min.prikormrebenka.ru": (T, "copied TN VED tariff text"),
    "sertrust.ru": (T, "TN VED code pages (certification firm)"),  # /blog/podbor_kod_* -> other, see PATH_TYPE
    "torgs.ru": (T, "OKPD2 / TN VED code pages"),  # /industrial-products/ -> record, see PATH_TYPE
    "eec.eaeunion.org": (T, "official EAEU tariff (ETT) PDF"),
    "consultant.ru": (T, "legal database: EEC Council Decision 80 (TN VED / ETT)"),
    "sudact.ru": (T, "legal database: EEC Council Decision 80 (TN VED / ETT)"),
    "klerk.systems": (T, "legal database: EEC Council Decision 80 (TN VED / ETT)"),
    "zakon.uchet.kz": (T, "legal database: EEC Council Decision 80 (TN VED / ETT)"),
    "bukva.ai": (T, "legal database: EEC Council Decision 80 (TN VED / ETT)"),
    "nrm.uz": (T, "legal database: TN VED of Uzbekistan"),
    "lex.uz": (T, "legal acts with official lists of goods and codes"),
    # (b) declaration or trade-record sites
    "volza.com": (R, "shipment data: codes used for a product in shipments"),
    "data.cic-tp.com": (R, "bill-of-lading import/export data per code"),
    "tradedata.pro": (R, "bill-of-lading import/export data per code or company"),
    "en.52wmb.com": (R, "company bill-of-lading records"),
    "52wmb.com": (R, "company bill-of-lading records"),
    "eximpedia.app": (R, "shipment records per product and code"),
    "importkey.com": (R, "company customs trade records"),
    "vedzilla.ru": (R, "company shipment data"),
    "nbd.ltd": (R, "company customs trade records"),
    "en.nbd.ltd": (R, "company customs trade records"),
    "exportgenius.in": (R, "company shipment records"),
    "eximtradedata.com": (R, "import records per code"),
    "tradeimex.in": (R, "customs export records per code"),
    "m-inf.net": (R, "customs statistics per code with importers"),
    "b2b-postavki.ru": (R, "company profile: products and logistics"),
    "xn----7sbajahheyaepn1ca0aveqcb0fxl.xn--p1acf": (R, "conformity declaration registry (декларации-соответствия.рус)"),
    "xn----7sbhaldrafo0catmhegeecb4a9nme.xn--p1acf": (R, "conformity certificate registry (сертификаты-соответствия.рус)"),
    "xn--b1aaibo6aawehcb.xn--p1acf": (R, "conformity certificate/declaration registry (соответствие.рус)"),
    "reestr-tr-ts.ru": (R, "conformity declaration registry per manufacturer"),
    "s-34.ru": (R, "conformity certificate registry"),
    "reestrinform.ru": (R, "conformity certificate/declaration registry"),
    "zakupki44fz.ru": (R, "industrial product registry (GISP) record"),
    "tovarminpro.ru": (R, "industrial product registry (GISP) record"),
    "tz-lab.ru": (R, "industrial product registry (GISP) record"),
    # (c) marketplace / seller / product pages
    "listex.info": (S, "product catalog card"),
    "qarmet.kz": (S, "producer product catalog (PDF)"),
    "sales.qarmet.kz": (S, "producer product documents (PDF)"),
    "himiya-pro.ru": (S, "seller product page"),
    "redico.ru": (S, "seller product page"),
    "zhenshisteelreed.en.made-in-china.com": (S, "marketplace product page"),
    "electrodepaste.en.made-in-china.com": (S, "marketplace product page"),
    "sagri.store": (S, "seller product page"),
    "iodine.ru": (S, "seller product page"),
    "unenergo.ru": (S, "seller product page"),
    "bioamin-rus.ru": (S, "seller product page"),
    "black.vs.market.yandex.net": (S, "marketplace product card"),
    # (d) other: articles and blogs
    "1kargo.ru": (O, "logistics firm article on one code"),
    "learnimport.ru": (O, "import guide article"),
    "sbcargo.ru": (O, "logistics firm article"),
    "darwinaward.ru": (O, "article on tyre marking with a code table"),
    "med.atvlog.ru": (O, "article by a customs specialist"),
    "cartona.ru": (O, "seller blog article on codes"),
    "pro1c.kz": (O, "accounting article on TN VED changes"),
}

# domain -> [(path prefix, type, note)]: the first matching prefix wins over DOMAIN_TYPE
PATH_TYPE: dict[str, list[tuple[str, str, str]]] = {
    "xn--b1aaibo6aawehcb.xn--p1acf": [("/tnved/", T, "TN VED code page on a conformity registry site")],
    "xn----7sbajahheyaepn1ca0aveqcb0fxl.xn--p1acf": [("/tn-ved/", T, "TN VED code page on a conformity registry site")],
    "xn----7sbhaldrafo0catmhegeecb4a9nme.xn--p1acf": [("/tn-ved/", T, "TN VED code page on a conformity registry site")],
    "torgs.ru": [("/industrial-products/", R, "industrial product registry (GISP) record")],
    "sertrust.ru": [("/blog/podbor_kod", O, "code selection article for a product")],
}
LETTER = {T: "a", R: "b", S: "c", O: "d"}


def page_type(url: str) -> tuple[str, str]:
    d = domain(url)
    path = urlparse(url).path
    for prefix, t, note in PATH_TYPE.get(d, []):
        if path.startswith(prefix):
            return t, note
    return DOMAIN_TYPE.get(d, (O, "unknown (not in DOMAIN_TYPE)"))


def build() -> dict:
    """Leak flags, gold pages and item groups (b8_fair.py imports this)."""
    fl = pd.read_csv(FLAGS, dtype=str).set_index("pair_id")
    for c in ("text_leak", "gold_in_results"):
        fl[c] = fl[c] == "True"
    run8 = load_run("b8_exa_test")
    b8 = per_query(run8).set_index("pair_id")
    b7 = per_query(load_run("b7_sonnet56_test")).set_index("pair_id")
    ids = [i for i in fl.index if i in b8.index and i in b7.index]  # flags-file order (bootstrap draws)
    fl = fl.loc[ids]

    # gold pages per item, recomputed from the cited results
    pages: dict[str, list[dict]] = {}
    for p in run8.preds:
        g = run8.gold.get(p.pair_id)
        leak_urls = set(str(fl.at[p.pair_id, "leak_urls"]).split()) if p.pair_id in fl.index else set()
        rs = []
        for r in (p.extras or {}).get("search_results") or []:
            if not (g and isinstance(r, dict) and gold_in_text(g, _result_text(r))):
                continue
            u = r.get("url", "") or ""
            t, note = page_type(u)
            rs.append({"url": u, "domain": domain(u), "type": t, "note": note, "text_leak_page": u in leak_urls})
        if rs:
            pages[p.pair_id] = rs

    code = fl.gold_in_results
    text = fl.text_leak
    recomputed = pd.Series({i: i in pages for i in ids})
    mismatch = [i for i in ids if bool(code[i]) != bool(recomputed[i])]

    def item_type(i: str) -> str:
        ts = {x["type"] for x in pages.get(i, [])}
        if ts & {R, S}:
            return "record"
        if ts == {T}:
            return "tariff only"
        return "other"

    itype = pd.Series({i: item_type(i) if code[i] else "" for i in ids})
    groups = {
        "code leak: tariff only": code & (itype == "tariff only"),
        "code leak: record": code & (itype == "record"),
        "code leak: other": code & (itype == "other"),
        "text leak only (no code leak)": text & ~code,
        "no leak": ~text & ~code,
    }
    extra = {
        "code leak (all)": code,
        "code leak: record, trade/shipment data": code & pd.Series(
            {i: any(x["type"] == R and ("shipment" in x["note"] or "trade" in x["note"] or "bill-of-lading" in x["note"]
                                       or "customs statistics" in x["note"] or "company profile" in x["note"])
                    for x in pages.get(i, [])) for i in ids}),
        "code leak: record, conformity or product registry": code & pd.Series(
            {i: any(x["type"] == R and "registry" in x["note"] for x in pages.get(i, [])) for i in ids}),
        "code leak: record, seller/product page": code & pd.Series(
            {i: any(x["type"] == S for x in pages.get(i, [])) for i in ids}),
        "code leak: record, same page has the text leak": code & pd.Series(
            {i: any(x["type"] in (R, S) and x["text_leak_page"] for x in pages.get(i, [])) for i in ids}),
        "all": pd.Series(True, index=ids),
    }
    return {"ids": ids, "b8": b8, "b7": b7, "code": code, "text": text, "pages": pages,
            "recomputed": recomputed, "mismatch": mismatch, "groups": groups, "extra": extra}


def main() -> None:
    bd = build()
    ids, b8, b7, code, text, pages = bd["ids"], bd["b8"], bd["b7"], bd["code"], bd["text"], bd["pages"]
    recomputed, mismatch, groups, extra = bd["recomputed"], bd["mismatch"], bd["groups"], bd["extra"]

    def row(name: str, mask: pd.Series) -> dict:
        gid = [i for i in ids if mask[i]]
        a, b = as_float(b8.loc[gid, "hit"]), as_float(b7.loc[gid, "hit"])
        r = {"group": name, "n": len(gid), "n_with_text_leak": int(text[gid].sum()) if gid else 0}
        if not gid:
            return r
        it = paired_test(a, b)
        mc = mcnemar_test(a > 0, b > 0)
        r.update({"b8": float(a.mean()), "b7": float(b.mean()), "d": it["diff"], "lo": it["lo"], "hi": it["hi"],
                  "b8_only": mc["a_only"], "b7_only": mc["b_only"], "net": mc["a_only"] - mc["b_only"],
                  "mcnemar_p": mc["p"]})
        return r

    rows = [row(k, v) for k, v in groups.items()]
    rows_extra = [row(k, v) for k, v in extra.items()]

    # domain counts over gold pages
    dom_pages, dom_items = Counter(), Counter()
    for i, rs in pages.items():
        for x in rs:
            dom_pages[x["domain"]] += 1
        for d in {x["domain"] for x in rs}:
            dom_items[d] += 1
    dom_rows = []
    for d, k in sorted(dom_items.items(), key=lambda kv: (-kv[1], -dom_pages[kv[0]], kv[0])):
        tc = Counter(x["type"] for rs in pages.values() for x in rs if x["domain"] == d)
        dom_rows.append({"domain": d, "items": k, "pages": dom_pages[d],
                         "types": {LETTER[t] + " " + t: n for t, n in tc.most_common()},
                         "note": DOMAIN_TYPE.get(d, (O, "unknown (not in DOMAIN_TYPE)"))[1]})
    unmapped = sorted({x["domain"] for rs in pages.values() for x in rs} - set(DOMAIN_TYPE))
    page_types = Counter(x["type"] for rs in pages.values() for x in rs)

    n_groups = sum(r["n"] for r in rows)
    checks = {"n_items": len(ids), "groups_sum": n_groups, "groups_sum_ok": n_groups == len(ids),
              "code_leak_flags": int(code.sum()), "code_leak_recomputed": int(recomputed.sum()),
              "code_leak_mismatch": mismatch, "text_leak": int(text.sum()),
              "gold_pages": sum(len(v) for v in pages.values()), "domains": len(dom_items),
              "unmapped_domains": unmapped, "page_types": {LETTER[t] + " " + t: n for t, n in page_types.items()}}
    out = {"run_b8": "b8_exa_test", "run_b7": "b7_sonnet56_test", "checks": checks, "rows": rows,
           "rows_extra": rows_extra, "domains": dom_rows,
           "domain_type": {d: {"type": t, "note": n} for d, (t, n) in DOMAIN_TYPE.items()},
           "path_type": {d: [{"prefix": p, "type": t, "note": n} for p, t, n in v] for d, v in PATH_TYPE.items()},
           "method": __doc__}
    (OUT / "b8_leak_sites.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    def pp(x):
        return f"{100 * x:+.1f}"

    def table(rs):
        L = ["| group | n | with text leak | B8 | B7 | Δ pp | 95% CI | net wins (B8 only − B7 only) | McNemar p |",
             "|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            if not r["n"]:
                L.append(f"| {r['group']} | 0 | – | – | – | – | – | – | – |")
                continue
            L.append(f"| {r['group']} | {r['n']} | {r['n_with_text_leak']} | {r['b8']:.3f} | {r['b7']:.3f} | "
                     f"{pp(r['d'])} | [{pp(r['lo'])}, {pp(r['hi'])}] | {r['net']:+d} ({r['b8_only']} − {r['b7_only']}) | "
                     f"{r['mcnemar_p']:.3g} |")
        return L

    L = ["# B8 code leaks by site type (test, cited Exa results)", "",
         f"- Items: {len(ids)}. Groups sum to {n_groups}. Code leak: {checks['code_leak_flags']} in the flags file, "
         f"{checks['code_leak_recomputed']} recomputed from the cited results "
         f"({len(mismatch)} items differ). Gold pages: {checks['gold_pages']} on {checks['domains']} domains.",
         "- Page types: " + ", ".join(f"{k} {v}" for k, v in sorted(checks["page_types"].items())) + ". "
         f"Unmapped domains: {len(unmapped)}.",
         "- Item type: record if any gold page is (b) declaration/trade record or (c) seller/product page; "
         "tariff only if all gold pages are (a) tariff/code-list; else other.",
         "- HitRate = gold in the selected set. Δ = B8 − B7 in points. CI: paired bootstrap, 10,000 resamples, "
         "seed 42. McNemar exact.", "", "## Main groups (disjoint)", ""]
    L += table(rows)
    L += ["", "## Extra rows (overlap; record sub-types can share items)", ""]
    L += table(rows_extra)
    L += ["", "## Domains of gold pages (items = items with >= 1 gold page on the domain)", "",
          "| domain | items | pages | type | what the pages are |", "|---|---|---|---|---|"]
    for d in dom_rows:
        L.append(f"| {d['domain']} | {d['items']} | {d['pages']} | "
                 f"{', '.join(f'{k} {v}' for k, v in d['types'].items())} | {d['note']} |")
    (OUT / "b8_leak_sites.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
