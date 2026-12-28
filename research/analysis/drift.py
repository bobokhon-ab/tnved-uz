"""Nomenclature drift: official 2022 code list vs the current customs-site list.

    uv run python -m research.analysis.drift [--out DIR]

Reads processed/reference/codes.csv (2022), processed/nomenclature/site_current/codes.csv (current site),
processed/splits/{dev,correction,test,excluded}.csv. No runs, no paid calls.

Outputs (runs/_analysis/drift/):
    drift_summary.*       headline counts
    drift_by_chapter.*    per chapter: 2022, site, kept, added, removed, renamed among kept
    drift_labels.*        label codes no longer valid in the current list, per split
    drift_label_codes.csv every label code that is not in the current list (with same-6-digit site codes)
Name comparison (kept codes): letters and digits only, lower case, ё→е.
    full chain: 2022 full_name vs site ZNAK_10, after removing the heading name (2022 or site) from the start
    "cut on site": the site name is a strict prefix of the 2022 name (the site cuts long names)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from research.analysis._common import load_codes_2022, load_split_df, norm_name, out_dir, write_table
from research.common.paths import SITE_CODES, SPLITS

LABEL_SPLITS = ("dev", "correction", "test", "excluded")


def load_site(path: Path | None = None) -> pd.DataFrame:
    s = pd.read_csv(Path(path or SITE_CODES), dtype=str, keep_default_na=False)
    s = s.rename(columns={"KOD": "code"})
    s["code"] = s["code"].str.replace(r"\D", "", regex=True).str.zfill(10)
    return s.drop_duplicates("code")


def _strip(s: str, prefixes: list[str]) -> str:
    changed = True
    while changed:
        changed = False
        for p in prefixes:
            if p and s.startswith(p) and len(s) > len(p):
                s, changed = s[len(p):], True
    return s


def name_status(old_full: str, site_full: str, heading_names: tuple[str, ...] = ()) -> str:
    """same / cut_on_site / different, after removing the heading name from the start of both names."""
    hs = [norm_name(h) for h in heading_names]
    a, b = _strip(norm_name(old_full), hs), _strip(norm_name(site_full), hs)
    if a == b:
        return "same"
    if b and a.startswith(b):
        return "cut_on_site"
    return "different"


def compute(c22: pd.DataFrame, site: pd.DataFrame, splits: dict[str, pd.DataFrame]) -> dict:
    old, new = set(c22["code"]), set(site["code"])
    kept, added, removed = old & new, new - old, old - new
    g_old, g_new = {c[:6] for c in old}, {c[:6] for c in new}
    # names among kept codes
    o = c22.set_index("code")
    s = site.set_index("code")
    stat = {}
    for c in kept:
        heads = (o.at[c, "heading_name"], s.at[c, "ZNAK_4"] if "ZNAK_4" in s.columns else "")
        stat[c] = name_status(o.at[c, "full_name"], s.at[c, "ZNAK_10"], heads)
    summary = {
        "codes_2022": len(old), "codes_site": len(new), "kept": len(kept), "added": len(added),
        "removed": len(removed),
        "kept_name_same": sum(v == "same" for v in stat.values()),
        "kept_name_cut_on_site": sum(v == "cut_on_site" for v in stat.values()),
        "kept_name_different": sum(v == "different" for v in stat.values()),
        "groups6_2022": len(g_old), "groups6_site": len(g_new), "groups6_shared": len(g_old & g_new),
        "groups6_only_2022": len(g_old - g_new), "groups6_only_site": len(g_new - g_old),
        "headings_2022": len({c[:4] for c in old}), "headings_site": len({c[:4] for c in new}),
        "removed_with_same6_in_site": sum(c[:6] in g_new for c in removed),
    }
    summary["kept_renamed_share"] = summary["kept_name_different"] / len(kept) if kept else float("nan")
    # per chapter
    chapters = sorted({c[:2] for c in old | new})
    by_ch = []
    for ch in chapters:
        k = {c for c in kept if c[:2] == ch}
        by_ch.append({"chapter": ch, "codes_2022": sum(c[:2] == ch for c in old),
                      "codes_site": sum(c[:2] == ch for c in new), "kept": len(k),
                      "added": sum(c[:2] == ch for c in added), "removed": sum(c[:2] == ch for c in removed),
                      "renamed": sum(stat[c] == "different" for c in k),
                      "renamed_share": (sum(stat[c] == "different" for c in k) / len(k)) if k else float("nan")})
    by_ch = pd.DataFrame(by_ch)
    # labels
    lab_rows, code_rows, all_codes = [], [], set()
    site_by6: dict[str, list[str]] = {}
    for c in sorted(new):
        site_by6.setdefault(c[:6], []).append(c)
    for name, df in splits.items():
        codes = set(df["code"])
        all_codes |= codes
        bad = {c for c in codes if c not in new}
        lab_rows.append({"split": name, "pairs": len(df), "codes": len(codes),
                         "codes_not_in_2022": sum(c not in old for c in codes),
                         "codes_not_in_site": len(bad), "pairs_not_in_site": int(df["code"].isin(bad).sum()),
                         "share_pairs_not_in_site": float(df["code"].isin(bad).mean()) if len(df) else float("nan")})
    bad_all = {c for c in all_codes if c not in new}
    lab_rows.append({"split": "all labels", "pairs": sum(len(d) for d in splits.values()), "codes": len(all_codes),
                     "codes_not_in_2022": sum(c not in old for c in all_codes),
                     "codes_not_in_site": len(bad_all),
                     "pairs_not_in_site": sum(int(d["code"].isin(bad_all).sum()) for d in splits.values()),
                     "share_pairs_not_in_site": float("nan")})
    for c in sorted(bad_all):
        code_rows.append({"code": c, "in_2022": c in old, "same6_in_site": c[:6] in g_new,
                          "site_codes_same6": " ".join(site_by6.get(c[:6], [])),
                          "splits": " ".join(n for n, d in splits.items() if c in set(d["code"]))})
    test = splits.get("test")
    if test is not None:
        summary["test_pairs"] = len(test)
        summary["test_pairs_gold_not_in_site"] = int(test["code"].isin(bad_all).sum())
        summary["test_codes_not_in_site"] = len({c for c in test["code"] if c not in new})
    summary["label_codes"] = len(all_codes)
    summary["label_codes_not_in_site"] = len(bad_all)
    summary["label_codes_not_in_2022"] = sum(c not in old for c in all_codes)
    summary["label_codes_in_2022_not_in_site"] = sum(c in old and c not in new for c in all_codes)
    return {"summary": summary, "by_chapter": by_ch, "labels": pd.DataFrame(lab_rows),
            "label_codes": pd.DataFrame(code_rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--codes-2022")
    ap.add_argument("--site")
    ap.add_argument("--splits-dir", default=str(SPLITS))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    c22 = load_codes_2022(a.codes_2022)
    site = load_site(a.site)
    splits = {}
    for n in LABEL_SPLITS:
        try:
            splits[n] = load_split_df(n, a.splits_dir)
        except FileNotFoundError:
            print(f"note: split {n} not found, skipped", file=sys.stderr)
    r = compute(c22, site, splits)
    d = out_dir("drift", a.out)
    s = r["summary"]
    sdf = pd.DataFrame({"item": list(s), "value": pd.Series(list(s.values()), dtype=object)})
    notes = ["2022 = official PDF list (processed/reference/codes.csv); site = customs site list (Dec 2026).",
             "Renamed = normalized full name differs and the site name is not a cut prefix of the 2022 name."]
    write_table(sdf, d, "drift_summary", caption="Nomenclature drift, 2022 vs current site list",
                label="tab:drift", digits={"value": 3}, notes=notes)
    write_table(r["by_chapter"], d, "drift_by_chapter", caption="Drift per chapter", notes=notes)
    write_table(r["labels"], d, "drift_labels", caption="Label codes not valid in the current list", notes=notes)
    r["label_codes"].to_csv(d / "drift_label_codes.csv", index=False, encoding="utf-8")
    print(f"codes 2022 {s['codes_2022']:,}; site {s['codes_site']:,}; kept {s['kept']:,}; added {s['added']:,}; "
          f"removed {s['removed']:,}")
    print(f"6-digit groups: 2022 {s['groups6_2022']:,}, site {s['groups6_site']:,}, shared {s['groups6_shared']:,}")
    print(f"kept codes renamed: {s['kept_name_different']:,} ({100 * s['kept_renamed_share']:.1f}%); "
          f"cut on site: {s['kept_name_cut_on_site']:,}")
    print(f"label codes not in site list: {s['label_codes_not_in_site']} of {s['label_codes']} "
          f"(in 2022 but not in site: {s['label_codes_in_2022_not_in_site']}; not in 2022: {s['label_codes_not_in_2022']})")
    if "test_pairs" in s:
        print(f"test pairs with gold not in site list: {s['test_pairs_gold_not_in_site']} of {s['test_pairs']} "
              f"({s['test_codes_not_in_site']} codes)")
    print(f"wrote {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
