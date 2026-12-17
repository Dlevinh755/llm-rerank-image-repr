"""Generate one YAML per run into configs/. Matrix: E1 (3 sizes x 3 modes, Beauty, random49),
E5 (lrurec50, default 1.7B), Sports (0.6B x 3 modes). E3 = the two non-main VIU variants.
E2 (R3, prompt length): 0.6B viu (main VD) with image_max_chars = mean BLIP2 caption length in characters, computed from
   data/processed/beauty/features/blip2_caption.json at generation time (skipped with a message until captions exist).
E4 (item format): 0.6B viu (main VD) with item_format "fields".
--main-viu auto (default) reads the main VD from outputs/g3_beauty.json (scripts/prompt_report.py, README "Main VD rule");
pass structured / structured_reduced explicitly only to regenerate configs before G3 has been run.
Usage: python scripts/make_configs.py [--main-viu auto|structured|structured_reduced]"""
import argparse, json, sys
from pathlib import Path
import yaml

VIU_ALL = ("structured", "structured_reduced", "sentence_v1")
ap = argparse.ArgumentParser()
ap.add_argument("--main-viu", default="auto", choices=["auto", "structured", "structured_reduced"])
ap.add_argument("--g3", default="outputs/g3_beauty.json")
ap.add_argument("--captions", default="data/processed/beauty/features/blip2_caption.json")
A = ap.parse_args()
G3 = json.loads(Path(A.g3).read_text()) if Path(A.g3).exists() else None
if A.main_viu == "auto":
    if not G3 or not G3.get("main_vd"):
        sys.exit(f"--main-viu auto needs {A.g3} with a main_vd (run scripts/prompt_report.py first) "
                 "or pass --main-viu explicitly")
    MAIN = G3["main_vd"]
else:
    MAIN = A.main_viu
    if G3 and G3.get("main_vd") and G3["main_vd"] != MAIN:
        sys.exit(f"--main-viu {MAIN} contradicts the G3 rule ({A.g3}: main_vd = {G3['main_vd']})")
E3_LEN = (G3 or {}).get("e3_max_seq_length", {})

SIZES, MODES = ["0.6B", "1.7B", "4B"], ["text", "caption", "viu"]


def write(name, d):
    Path("configs").mkdir(exist_ok=True)
    Path("configs", name + ".yaml").write_text(yaml.safe_dump(d, sort_keys=False))


def base(dataset, size, mode, cand="random49"):
    return {"dataset": dataset, "data_dir": f"data/processed/{dataset}", "size": size, "mode": mode,
            "seed": 42, "candidates": cand, "viu_version": MAIN}


for s in SIZES:
    for m in MODES:
        write(f"beauty_{s}_{m}_random49", base("beauty", s, m))
for m in MODES:                                   # E5: re-score the SAME adapters
    write(f"beauty_1.7B_{m}_lrurec50", base("beauty", "1.7B", m, "lrurec50"))
for m in MODES:                                   # Sports, 0.6B
    write(f"sports_0.6B_{m}_random49", base("sports", "0.6B", m))
for f in Path("configs").glob("beauty_0.6B_viu_random49_*.yaml"):   # E3 set depends on MAIN: drop stale ones
    f.unlink()
for v in (x for x in VIU_ALL if x != MAIN):      # E3: the two non-main variants (main = E1 0.6B viu run)
    d = base("beauty", "0.6B", "viu"); d["viu_version"] = v; d["tag"] = f"viu-{v}"
    if v in E3_LEN:                               # too long for 6144: raise the limit, never truncate
        d["train"] = {"max_seq_length": int(E3_LEN[v])}
    write(f"beauty_0.6B_viu_random49_{v}", d)
for f in list(Path("configs").glob("e2_*.yaml")) + list(Path("configs").glob("e4_*.yaml")):
    f.unlink()
if Path(A.captions).exists():                     # E2: VIU cut to the mean caption length (characters)
    caps = json.loads(Path(A.captions).read_text(encoding="utf-8"))
    mean_chars = int(round(sum(len(str(c).strip()) for c in caps.values()) / len(caps)))
    d = base("beauty", "0.6B", "viu"); d["image_max_chars"] = mean_chars; d["tag"] = "viu-len-matched"
    write("e2_beauty_0.6B_viu_random49_len-matched", d)
    print(f"E2: image_max_chars = {mean_chars} (mean of {len(caps)} BLIP2 captions)")
else:
    print(f"E2 skipped: {A.captions} not found (generate captions, then rerun make_configs)")
d = base("beauty", "0.6B", "viu"); d["item_format"] = "fields"; d["tag"] = "viu-fields"   # E4
write("e4_beauty_0.6B_viu_random49_fields", d)
for m in MODES:                                   # smoke test (G6): train on 1,000 users (~63 steps), score 200
    d = base("beauty", "0.6B", m); d["limit_users"] = 200; d["train_limit_users"] = 1000; d["tag"] = "smoke"
    write(f"smoke_beauty_0.6B_{m}", d)
print(len(list(Path("configs").glob("*.yaml"))), "configs; main VD =", MAIN)
