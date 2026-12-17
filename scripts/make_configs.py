"""Generate one YAML per run into configs/. Matrix: E1 (3 sizes x 3 modes, Beauty, random49),
E5 (lrurec50, default 1.7B), Sports (0.6B x 3 modes). E3 = the two non-main VIU variants. E2/E4 configs are NOT generated
until their exact definitions are confirmed (see README 'Open questions')."""
import sys
from pathlib import Path
import yaml

SIZES, MODES = ["0.6B", "1.7B", "4B"], ["text", "caption", "viu"]


def write(name, d):
    Path("configs").mkdir(exist_ok=True)
    Path("configs", name + ".yaml").write_text(yaml.safe_dump(d, sort_keys=False))


def base(dataset, size, mode, cand="random49"):
    return {"dataset": dataset, "data_dir": f"data/processed/{dataset}", "size": size, "mode": mode,
            "seed": 42, "candidates": cand, "viu_version": "structured"}


for s in SIZES:
    for m in MODES:
        write(f"beauty_{s}_{m}_random49", base("beauty", s, m))
for m in MODES:                                   # E5: re-score the SAME adapters
    write(f"beauty_1.7B_{m}_lrurec50", base("beauty", "1.7B", m, "lrurec50"))
for m in MODES:                                   # Sports, 0.6B
    write(f"sports_0.6B_{m}_random49", base("sports", "0.6B", m))
for v in ("sentence_v1", "structured_reduced"):   # E3: VIU prompt variants (main = structured = E1 0.6B viu run)
    d = base("beauty", "0.6B", "viu"); d["viu_version"] = v; d["tag"] = f"viu-{v}"
    write(f"beauty_0.6B_viu_random49_{v}", d)
for m in MODES:                                   # smoke test (G6): ~200 users
    d = base("beauty", "0.6B", m); d["limit_users"] = 200; d["tag"] = "smoke"
    write(f"smoke_beauty_0.6B_{m}", d)
print(len(list(Path("configs").glob("*.yaml"))), "configs")
