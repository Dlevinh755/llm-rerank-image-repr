"""Configs of the RTX 5090 session -> configs/r5090/ (a sub-folder, so no queue or test glob picks them up).
Every config is derived from the RESOLVED config.yaml of the matching H100 run (the committed configs/*.yaml still say
viu_version: structured, but every H100 main VD run used structured_reduced, the G3 rule). Only seed, tag and, for the
Sports 4B runs, the size change. Micro-batch, checkpointing and score.batch_tokens go back to their defaults here and
are set per run by tuning.py (--tuned)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank.config import ScoreCfg, TrainCfg, dump_config, load_config

SRC, OUT = Path("outputs"), Path("configs/r5090")
OUT.mkdir(parents=True, exist_ok=True)


def derive(h100_run, name, seed=42, tag="5090", size=None):
    c = load_config(SRC / h100_run / "config.yaml")
    c.seed, c.tag, c.size = seed, tag, size or c.size
    c.train.micro_batch_size, c.train.gradient_checkpointing = TrainCfg().micro_batch_size, TrainCfg().gradient_checkpointing
    c.score = ScoreCfg()
    dump_config(c, OUT / f"{name}.yaml")
    print(f"{name}: viu={c.viu_version} max_len={c.train.max_seq_length} img_chars={c.image_max_chars} -> {c.out_dir()}")


for s in (42, 43, 44):                                  # B3: 0.6B Beauty, 3 modes x 3 seeds
    for m in ("text", "caption", "viu"):
        derive(f"beauty/0.6B_{m}_s42_random49", f"b3_beauty_0.6B_{m}_s{s}", seed=s)
for m in ("text", "caption"):                           # B4 (waits for approval): Sports 4B
    derive(f"sports/0.6B_{m}_s42_random49", f"b4_sports_4B_{m}", size="4B")
derive("beauty/4B_viu_s42_random49", "b4_beauty_4B_viu_anchor")          # B4: same-machine reference for R3-x2
for t in ("viu-len-matched", "viu-sentence_v1", "viu-structured"):       # B4: R3-x2 = the 0.6B E2/E3 settings on 4B
    derive(f"beauty/0.6B_viu_s42_random49_{t}", f"b4_beauty_4B_{t}", tag=f"{t}-5090", size="4B")
# convergence check: continue the H100 1-epoch adapters (1 epoch, then trained further; ep = EXTRA epochs)
for s, m, ep in (("0.6B", "text", 2), ("0.6B", "caption", 2), ("4B", "text", 1)):
    src = SRC / f"beauty/{s}_{m}_s42_random49"
    c = load_config(src / "config.yaml")
    c.tag, c.val_each_epoch, c.train.epochs = "5090_cont", True, ep
    c.init_adapter, c.init_epochs = (src / "adapter").as_posix(), 1
    c.train.micro_batch_size, c.train.gradient_checkpointing = TrainCfg().micro_batch_size, TrainCfg().gradient_checkpointing
    c.score = ScoreCfg()
    dump_config(c, OUT / f"cont_beauty_{s}_{m}.yaml"); print("cont", s, m, ep, "->", c.out_dir())
for m in ("text", "caption"):     # epochs 4-6: continue the epoch-3 adapter of the 5090_cont run (LR restarts once more)
    c = load_config(OUT / f"cont_beauty_0.6B_{m}.yaml")
    c.tag, c.train.epochs, c.init_epochs = "5090_cont6", 3, 3
    c.init_adapter = f"outputs/beauty/0.6B_{m}_s42_random49_5090_cont/epochs/epoch3/adapter"
    dump_config(c, OUT / f"cont6_beauty_0.6B_{m}.yaml"); print("cont6", m, "->", c.out_dir())
for ep in (3, 4):                # 4B Text epochs 3 and 4: run only if the previous epoch raised val NDCG@10 by > 0.005
    c = load_config(OUT / "cont_beauty_4B_text.yaml")
    prev = "5090_cont" if ep == 3 else "5090_cont_e3"
    c.tag, c.train.epochs, c.init_epochs = f"5090_cont_e{ep}", 1, ep - 1
    c.init_adapter = f"outputs/beauty/4B_text_s42_random49_{prev}/epochs/epoch{ep - 1}/adapter"
    dump_config(c, OUT / f"cont_e{ep}_beauty_4B_text.yaml"); print("4B epoch", ep, "->", c.out_dir())
