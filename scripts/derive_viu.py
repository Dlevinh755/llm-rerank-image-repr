"""CPU only. features/viu_structured_raw.json -> viu_structured.json (flattened line) and
viu_structured_reduced.json (reduce_viu_for_reranker), plus viu_structured_report.json.
Aborts (does not drop or fall back) if any item's raw output cannot be parsed; fix by regenerating those items.
Usage: python scripts/derive_viu.py --data data/processed/beauty"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank.features.viu_clean import CANON_KEYS
from llm_rerank.features.viu_reduce import reduce_viu_for_reranker
from llm_rerank.features.viu_structured import (_without_claim_bullets, clean_raw, flatten, parse_structured,
                                                render_bullets)


EMPTY_VIU = "Unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--no-salvage", action="store_true", help="disable rule D (report raw parse failures)")
    a = ap.parse_args()
    d = Path(a.data); f = d / "features"
    items = json.loads((d / "items.json").read_text(encoding="utf-8"))
    need = {v["asin"] for v in items.values()}
    raw = json.loads((f / "viu_structured_raw.json").read_text(encoding="utf-8"))
    missing = sorted(need - set(raw))
    parsed, bad, claims_dropped = {}, [], []
    for asin in sorted(need & set(raw)):
        p = parse_structured(clean_raw(raw[asin]))   # clean_raw: decision 2026-12-18 (1A)
        if p is None and "--no-salvage" not in sys.argv:
            # Decision 2026-12-18 (D): an item still unparsable AFTER the regeneration retry keeps its other
            # fields and loses its On-pack claims block (where the degenerate repetition is). Counted in the report.
            p = parse_structured(_without_claim_bullets(clean_raw(raw[asin])))
            if p is not None:
                claims_dropped.append(asin)
        (parsed.__setitem__(asin, p) if p else bad.append(asin))
    if missing or bad:
        (f / "viu_structured_failures.json").write_text(json.dumps({"missing": missing, "unparsable": bad}))
        sys.exit(f"{len(missing)} items missing, {len(bad)} unparsable -> see viu_structured_failures.json. "
                 "Delete those keys from viu_structured_raw.json and rerun build_features (resumable). "
                 "Use --no-salvage to see failures before the claims-drop rule (D).")
    flat = {k: flatten(v) for k, v in parsed.items()}
    red = {k: reduce_viu_for_reranker(render_bullets(v)) for k, v in parsed.items()}
    # Decision 2026-12-18 (A): when the model answered Unknown to (almost) everything, the flattened/reduced line
    # is empty; it is replaced by the fixed string "Unknown" (the model's own answer) so the image slot is never
    # empty (an empty slot would silently equal text mode). Counted in the report.
    empty_flat = sorted(k for k in need if not flat[k]); empty_red = sorted(k for k in need if not red[k])
    for k in empty_flat: flat[k] = EMPTY_VIU
    for k in empty_red: red[k] = EMPTY_VIU
    (f / "viu_structured.json").write_text(json.dumps(flat), encoding="utf-8")
    (f / "viu_structured_reduced.json").write_text(json.dumps(red), encoding="utf-8")
    unk = {k: float(np.mean([str(v[k]).lower() == "unknown" for v in parsed.values()])) for k in CANON_KEYS if k != "On-pack claims"}
    rep = {"n": len(parsed), "unknown_rate": unk,
           "claims_dropped": claims_dropped,
           "empty_replaced_by_unknown": {"structured": empty_flat, "structured_reduced": empty_red},
           "placeholder_leak": {n: sum("- unknown" in x.lower() for x in d_.values()) for n, d_ in
                                (("structured", flat), ("structured_reduced", red))},
           "claims_mean": float(np.mean([len(v["On-pack claims"]) for v in parsed.values()])),
           "chars_flat": {"mean": float(np.mean([len(x) for x in flat.values()])), "p95": float(np.percentile([len(x) for x in flat.values()], 95))},
           "chars_reduced": {"mean": float(np.mean([len(x) for x in red.values()])), "p95": float(np.percentile([len(x) for x in red.values()], 95))}}
    (f / "viu_structured_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
