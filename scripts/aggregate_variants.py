"""E3 (and any tag-based ablation): compare tagged runs against a reference run at the same size/mode.
Usage: python scripts/aggregate_variants.py --preset e3|e2|e4        (tags read from the configs/ that exist)
       python scripts/aggregate_variants.py --dataset beauty --size 0.6B --mode viu --ref-tag "" --tags viu-sentence_v1 viu-structured_reduced
Output: LaTeX table outputs/tables/variants_<dataset>_<size>_<mode>.tex (CI by bootstrap over users; paired tests vs reference)."""
import argparse, sys
import yaml
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import load_run, fmt_ci
from llm_rerank.stats import paired_bootstrap, wilcoxon_p

COLS = ["Recall@1", "Recall@10", "NDCG@10"]
PRESET_GLOB = {"e3": "beauty_0.6B_viu_random49_*.yaml", "e2": "e2_*.yaml", "e4": "e4_*.yaml"}


def preset_tags(preset, cfg_dir="configs"):
    return [yaml.safe_load(f.read_text())["tag"] for f in sorted(Path(cfg_dir).glob(PRESET_GLOB[preset]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--dataset", default="beauty")
    ap.add_argument("--size", default="0.6B")
    ap.add_argument("--mode", default="viu")
    ap.add_argument("--cand", default="random49")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ref-tag", default="")
    ap.add_argument("--tags", nargs="+", default=None)
    ap.add_argument("--preset", choices=sorted(PRESET_GLOB), default=None, help="E2/E3/E4: 0.6B viu vs the main E1 run")
    ap.add_argument("--ref-name", default="main")
    a = ap.parse_args()
    if a.preset:
        a.tags = preset_tags(a.preset)
    assert a.tags, "give --tags or --preset (with its configs generated)"
    ref = load_run(a.outputs, a.dataset, a.size, a.mode, a.seed, a.cand, a.ref_tag)
    assert ref, "reference run missing"
    L = ["\\begin{tabular}{l" + "c" * len(COLS) + "cc}", "\\toprule",
         "Variant & " + " & ".join(COLS) + " & $p_{boot}$ vs ref & $p_{Wilcoxon}$ \\\\", "\\midrule",
         f"{a.ref_name} & " + " & ".join(fmt_ci(ref["pu"][c], a.seed) for c in COLS) + " & -- & -- \\\\"]
    for t in a.tags:
        r = load_run(a.outputs, a.dataset, a.size, a.mode, a.seed, a.cand, t)
        if r is None:
            print(f"missing run for tag {t}"); continue
        assert r["users"] == ref["users"]
        x, y = r["pu"]["NDCG@10"], ref["pu"]["NDCG@10"]
        L.append(f"{t} & " + " & ".join(fmt_ci(r["pu"][c], a.seed) for c in COLS)
                 + f" & {paired_bootstrap(x, y, 10000, a.seed)['p_bootstrap']:.4f} & {wilcoxon_p(x, y):.4f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    out = Path(a.outputs) / "tables"; out.mkdir(parents=True, exist_ok=True)
    f = out / f"variants_{a.dataset}_{a.size}_{a.mode}{'_' + a.preset if a.preset else ''}.tex"
    f.write_text("\n".join(L) + "\n% 1 seed; paired tests on NDCG@10 vs reference run.\n")
    print("written", f)


if __name__ == "__main__":
    main()
