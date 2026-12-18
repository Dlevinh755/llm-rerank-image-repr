"""E8 / R7(e): summarise the caption / VIU error audit.

Input : results/r7/r7e_annotations_raw.txt  (one line per sampled item, scheme in results/r7/R7e_caption_viu_errors.md)
        outputs/e8/sheet.jsonl                (sample, written by scripts/e8_sheet.py)
Output: results/r7/r7e_annotations.csv        (sheet + labels, one row per item)
        results/r7/r7e_summary.json           (rates with Wilson 95% CIs, counts per error type / VIU field)
        results/r7/r7e_table.tex              (paper table)

Severity: 0 = correct, 1 = minor error only, 2 = at least one major error.
VD (what the reranker sees) = viu_structured_reduced, derived from the structured VIU; it keeps name, brand,
type, size, container and <= 3 claims, and drops category and colours. An error carries over to VD when its
field is kept (claim errors checked against the reduced string; RED_OVERRIDE lists the items whose only major
error was in a dropped field)."""
import csv, json, math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/r7/r7e_annotations_raw.txt"
SHEET = ROOT / "outputs/e8/sheet.jsonl"
OUT = ROOT / "results/r7"
DROPPED = {"category", "colour"}
# VD severity where the structured-VIU error sits (partly) in a dropped field; set by reading the reduced string.
RED_OVERRIDE = {11: 1,   # 'Hair care' category dropped; misread brand + wrong size remain (minor)
                12: 0,   # 'Cleaning supplies' category dropped; 'Wipes' is right
                47: 0,   # 'Art supplies' category dropped; 'Brush set' is right
                56: 0}   # 'Paint' category dropped; 'Liquid | 01349' left
TYPE_NAMES = {"TYPE": "wrong product type / category", "ATTR": "wrong visual attribute (colour, count, container)",
              "TEXT": "misread printed text (brand, name, size, claim)",
              "FAB": "fabricated detail (not in image, not true of the product)",
              "DEGEN": "degenerate output (repetition, no content)"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n, "ci95": [round(lo, 3), round(hi, 3)]}


def parse():
    rows = []
    for line in RAW.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        idx, cs, ct, ci, vs, vt, note = (line.split("|") + [""] * 7)[:7]
        vfields = [tuple(p.split(":")) for p in vt.split(";") if p]
        rows.append({"idx": int(idx), "cap_sev": int(cs), "cap_types": [t for t in ct.split(";") if t],
                     "cap_inf": int(ci), "viu_sev": int(vs), "viu_errors": vfields, "note": note})
    return rows


def main():
    sheet = {json.loads(l)["idx"]: json.loads(l) for l in SHEET.read_text(encoding="utf-8").splitlines()}
    rows = parse()
    assert sorted(r["idx"] for r in rows) == list(range(len(sheet))), "every sampled item must be rated once"
    n = len(rows)
    for r in rows:
        kept = [(t, f) for t, f in r["viu_errors"] if f not in DROPPED]
        r["vd_sev"] = RED_OVERRIDE.get(r["idx"], r["viu_sev"] if kept else 0)
        r["vd_errors"] = kept if r["idx"] not in RED_OVERRIDE or RED_OVERRIDE[r["idx"]] else []

    def block(sev_key, types_of):
        any_err = sum(r[sev_key] > 0 for r in rows)
        major = sum(r[sev_key] == 2 for r in rows)
        types = Counter(t for r in rows for t in set(types_of(r)))
        return {"any_error": rate(any_err, n), "major_error": rate(major, n), "minor_only": rate(any_err - major, n),
                "items_with_type": {k: rate(types.get(k, 0), n) for k in TYPE_NAMES}}

    summ = {"n_items": n, "dataset": "beauty", "sample": "random, seed 42 (scripts/export_manual_check.py)",
            "caption": block("cap_sev", lambda r: r["cap_types"]),
            "viu_structured": block("viu_sev", lambda r: [t for t, _ in r["viu_errors"]]),
            "vd_reduced": block("vd_sev", lambda r: [t for t, _ in r["vd_errors"]]),
            "viu_error_fields": dict(Counter(f for r in rows for _, f in r["viu_errors"]).most_common()),
            "caption_informativeness": {k: rate(sum(r["cap_inf"] == v for r in rows), n)
                                        for k, v in (("generic_object_only", 0), ("product_type", 1),
                                                     ("brand_or_name", 2))},
            "both_wrong_major": sum(r["cap_sev"] == 2 and r["vd_sev"] == 2 for r in rows),
            "cap_major_vd_ok": sum(r["cap_sev"] == 2 and r["vd_sev"] == 0 for r in rows),
            "vd_major_cap_ok": sum(r["vd_sev"] == 2 and r["cap_sev"] == 0 for r in rows),
            "vd_unknown_marker_leak": rate(sum("- Unknown" in sheet[r["idx"]]["viu_reduced"] for r in rows), n)}
    vd_all = json.loads((ROOT / "data/processed/beauty/features/viu_structured_reduced.json").read_text(encoding="utf-8"))
    summ["vd_unknown_marker_leak_full_corpus"] = rate(sum("- Unknown" in v for v in vd_all.values()), len(vd_all))
    (OUT / "r7e_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")

    with open(OUT / "r7e_annotations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "item_id", "asin", "title", "caption", "viu_structured", "vd_reduced",
                    "cap_severity", "cap_error_types", "cap_informativeness", "viu_severity", "viu_errors",
                    "vd_severity", "note"])
        for r in rows:
            s = sheet[r["idx"]]
            w.writerow([r["idx"], s["item_id"], s["asin"], s["title"], s["caption"], s["viu_structured"],
                        s["viu_reduced"], r["cap_sev"], ";".join(r["cap_types"]), r["cap_inf"], r["viu_sev"],
                        ";".join(f"{t}:{fl}" for t, fl in r["viu_errors"]), r["vd_sev"], r["note"]])

    def pct(x):
        return f"{100 * x['rate']:.0f}\\% \\scriptsize[{100 * x['ci95'][0]:.0f},{100 * x['ci95'][1]:.0f}]"
    cols = [("caption", "CAP (BLIP2)"), ("viu_structured", "VIU (structured)"), ("vd_reduced", "VD (reduced, used)")]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Items with ... & " + " & ".join(c for _, c in cols) + " \\\\", "\\midrule",
             "any error & " + " & ".join(pct(summ[k]["any_error"]) for k, _ in cols) + " \\\\",
             "a major error & " + " & ".join(pct(summ[k]["major_error"]) for k, _ in cols) + " \\\\",
             "\\midrule"]
    for t, name in TYPE_NAMES.items():
        lines.append(f"{name} & " + " & ".join(str(summ[k]["items_with_type"][t]["k"]) for k, _ in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              f"% {n} random Beauty items (seed 42); rows 1-2: % of items, 95% Wilson CI; type rows: number of items "
              "with at least one error of that type (an item can have several)."]
    (OUT / "r7e_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("caption", "viu_structured", "vd_reduced")}, indent=1))
    print({k: summ[k] for k in ("viu_error_fields", "caption_informativeness", "both_wrong_major", "cap_major_vd_ok",
                                "vd_major_cap_ok", "vd_unknown_marker_leak", "vd_unknown_marker_leak_full_corpus")})


if __name__ == "__main__":
    main()
