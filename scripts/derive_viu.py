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
from llm_rerank.features.viu_structured import flatten, parse_structured, render_bullets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    d = Path(a.data); f = d / "features"
    items = json.loads((d / "items.json").read_text(encoding="utf-8"))
    need = {v["asin"] for v in items.values()}
    raw = json.loads((f / "viu_structured_raw.json").read_text(encoding="utf-8"))
    missing = sorted(need - set(raw))
    parsed, bad = {}, []
    for asin in sorted(need & set(raw)):
        p = parse_structured(raw[asin])
        (parsed.__setitem__(asin, p) if p else bad.append(asin))
    if missing or bad:
        (f / "viu_structured_failures.json").write_text(json.dumps({"missing": missing, "unparsable": bad}))
        sys.exit(f"{len(missing)} items missing, {len(bad)} unparsable -> see viu_structured_failures.json. "
                 "Delete those keys from viu_structured_raw.json and rerun build_features (resumable).")
    flat = {k: flatten(v) for k, v in parsed.items()}
    red = {k: reduce_viu_for_reranker(render_bullets(v)) for k, v in parsed.items()}
    empty = [k for k in need if not flat[k] or not red[k]]
    if empty:
        sys.exit(f"{len(empty)} items have an empty flattened/reduced VIU (e.g. {empty[:5]}); "
                 "an empty image part would silently equal text mode. Regenerate them.")
    (f / "viu_structured.json").write_text(json.dumps(flat), encoding="utf-8")
    (f / "viu_structured_reduced.json").write_text(json.dumps(red), encoding="utf-8")
    unk = {k: float(np.mean([str(v[k]).lower() == "unknown" for v in parsed.values()])) for k in CANON_KEYS if k != "On-pack claims"}
    rep = {"n": len(parsed), "unknown_rate": unk,
           "claims_mean": float(np.mean([len(v["On-pack claims"]) for v in parsed.values()])),
           "chars_flat": {"mean": float(np.mean([len(x) for x in flat.values()])), "p95": float(np.percentile([len(x) for x in flat.values()], 95))},
           "chars_reduced": {"mean": float(np.mean([len(x) for x in red.values()])), "p95": float(np.percentile([len(x) for x in red.values()], 95))}}
    (f / "viu_structured_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
