"""E3 (and any tag-based ablation): compare tagged runs against a reference run at the same size/mode.
Usage: python scripts/aggregate_variants.py --preset e3|e2|e4|r3x1|r3x2   (tags/sizes/modes read from configs/)
       python scripts/aggregate_variants.py --dataset beauty --size 0.6B --mode viu --ref-tag "" --tags viu-sentence_v1 viu-structured_reduced
Output: LaTeX table outputs/tables/variants_<dataset>_<size>_<mode>.tex (CI by bootstrap over users; paired tests vs reference)."""
import argparse, sys
import yaml
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import extra_tex, fmt_ci, load_run
from llm_rerank.stats import paired_bootstrap, wilcoxon_p

COLS = ["Recall@1", "Recall@10", "NDCG@10"]
PRESET_GLOB = {"e3": ["beauty_0.6B_viu_random49_*.yaml"], "e2": ["e2_*.yaml"], "e4": ["e4_*.yaml"],
               "r3x1": ["opt_e4_*.yaml"], "r3x2": ["opt_e2_*.yaml", "opt_e3_*.yaml"]}


def preset_groups(preset, cfg_dir="configs"):
    """{(size, mode): [tags]} from the generated configs; each group is compared with the E1 run of that size/mode."""
    out = {}
    for g in PRESET_GLOB[preset]:
        for f in sorted(Path(cfg_dir).glob(g)):
            c = yaml.safe_load(f.read_text())
            out.setdefault((c["size"], c["mode"]), []).append(c["tag"])
    return out


def preset_tags(preset, cfg_dir="configs"):
    return [t for tags in preset_groups(preset, cfg_dir).values() for t in tags]


def table(a, size, mode, tags, suffix):
    ref = load_run(a.outputs, a.dataset, size, mode, a.seed, a.cand, a.ref_tag)
    if ref is None:
        print(f"reference run {size}/{mode} missing: no table"); return None
    L = ["\\begin{tabular}{l" + "c" * len(COLS) + "cc}", "\\toprule",
         "Variant & " + " & ".join(COLS) + " & $p_{boot}$ vs ref & $p_{Wilcoxon}$ \\\\", "\\midrule",
         f"{a.ref_name} & " + " & ".join(fmt_ci(ref["pu"][c], a.seed) for c in COLS) + " & -- & -- \\\\"]
    named = [(a.ref_name, ref["dir"])]
    for t in tags:
        r = load_run(a.outputs, a.dataset, size, mode, a.seed, a.cand, t)
        if r is None:
            print(f"missing run for tag {t} ({size}/{mode})"); continue
        assert r["users"] == ref["users"]
        named.append((t, r["dir"]))
        x, y = r["pu"]["NDCG@10"], ref["pu"]["NDCG@10"]
        L.append(f"{t} & " + " & ".join(fmt_ci(r["pu"][c], a.seed) for c in COLS)
                 + f" & {paired_bootstrap(x, y, 10000, a.seed)['p_bootstrap']:.4f} & {wilcoxon_p(x, y):.4f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    out = Path(a.outputs) / "tables"; out.mkdir(parents=True, exist_ok=True)
    f = out / f"variants_{a.dataset}_{size}_{mode}{'_' + suffix if suffix else ''}.tex"
    f.write_text("\n".join(L) + f"\n% Qwen3-{size}, {mode}; 1 seed; paired tests on NDCG@10 vs the E1 run (reference).\n")
    (out / f"extra_{f.name}").write_text(extra_tex(named, a.seed, "Variant"))
    print("written", f, "and the appendix table extra_" + f.name)
    return f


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
    ap.add_argument("--preset", choices=sorted(PRESET_GLOB), default=None, help="E2/E3/E4 (0.6B), r3x1 (0.6B text/caption fields), r3x2 (4B): vs the E1 run of the same size/mode")
    ap.add_argument("--ref-name", default="main")
    a = ap.parse_args()
    if a.preset:
        groups = preset_groups(a.preset)
        assert groups, f"no configs for preset {a.preset} (run make_configs.py)"
        for (size, mode), tags in groups.items():
            table(a, size, mode, tags, a.preset)
        return
    assert a.tags, "give --tags or --preset (with its configs generated)"
    assert table(a, a.size, a.mode, a.tags, ""), "reference run missing"


if __name__ == "__main__":
    main()
