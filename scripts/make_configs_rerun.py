"""Configs of the rerun (4 x RTX 5090, 2026-12-20) -> configs/rerun/ (a sub-folder: no older queue or test glob picks them up).
One common protocol: from scratch, one schedule over all epochs (warmup 10, cosine to 0), AdamW lr 5e-4, effective batch 16,
LoRA r8, bf16; validation after every epoch, best val NDCG@10 (earliest on a tie), test scored once with that epoch.
Everything that matters is written out in each file (viu_version, max_seq_length, epochs, micro-batch, adapter_from); run them
with --tuned none. micro_batch_size / checkpointing / batch_tokens are the settings measured on the 5090 (0.6B, 4B); 1.7B uses
the H100 measurement (22.7 GB worst case without checkpointing). They do not change the effective batch.
Usage: python scripts/make_configs_rerun.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank.config import RunCfg, ScoreCfg, TrainCfg, dump_config, load_config

OUT = Path(__file__).resolve().parents[1] / "configs" / "rerun"
MAIN_VD = "structured_reduced"
LEN_MATCHED_CHARS = 42                 # mean BLIP2 caption length on Beauty (characters), as in the H100 E2 run
FULL_STRUCTURED_LEN = 6656             # longest full-structured prompt is above 6144 tokens
CEILING = {("beauty", "0.6B"): 4, ("beauty", "1.7B"): 4, ("beauty", "4B"): 3, ("sports", "0.6B"): 3, ("sports", "4B"): 3}


def cfg(dataset, size, mode, tag="rerun", epochs=None, max_len=6144, train=True, **kw):
    t = TrainCfg(epochs=epochs or (CEILING[dataset, size] if train else 1), micro_batch_size=1,
                 gradient_checkpointing=size == "4B", max_seq_length=max_len)
    kw.setdefault("viu_version", MAIN_VD)
    return RunCfg(dataset=dataset, data_dir=f"data/processed/{dataset}", size=size, mode=mode, tag=tag,
                  val_each_epoch=train, test_selected_only=train, train=t, score=ScoreCfg(batch_tokens=65536), **kw)


def e5(mode, tag="rerun"):
    """adapter_from = <run>/adapter, the copy of the epoch selected on validation in the matching 1.7B run."""
    src = f"outputs/beauty/1.7B_{mode}_s42_random49_{tag}/adapter"
    return cfg("beauty", "1.7B", mode, tag, train=False, candidates="lrurec50", adapter_from=src)


def all_configs():
    c = {}
    for m in ("text", "caption", "viu"):
        for s in ("0.6B", "1.7B", "4B"):
            c[f"beauty_{s}_{m}"] = cfg("beauty", s, m)
        c[f"e5_beauty_1.7B_{m}"] = e5(m)
        c[f"sports_0.6B_{m}"] = cfg("sports", "0.6B", m)                                # viu: not in any queue
    for m in ("text", "caption"):                                                       # Sports 0.6B again with ceiling 5 (machine E)
        c[f"sports_0.6B_{m}_cap5"] = cfg("sports", "0.6B", m, "rerun_cap5", epochs=5)
    c["sports_4B_caption"] = cfg("sports", "4B", "caption")
    for s in (43, 44):
        for m in ("text", "caption"):
            c[f"beauty_0.6B_{m}_s{s}"] = cfg("beauty", "0.6B", m, seed=s)
    c["e3_beauty_0.6B_viu_sentence_v1"] = cfg("beauty", "0.6B", "viu", "rerun_viu-sentence_v1", viu_version="sentence_v1")
    c["e3_beauty_0.6B_viu_structured"] = cfg("beauty", "0.6B", "viu", "rerun_viu-structured", viu_version="structured",
                                             max_len=FULL_STRUCTURED_LEN)
    c["e2_beauty_0.6B_viu_len-matched"] = cfg("beauty", "0.6B", "viu", "rerun_viu-len-matched", image_max_chars=LEN_MATCHED_CHARS)
    c["e4_beauty_0.6B_viu_fields"] = cfg("beauty", "0.6B", "viu", "rerun_viu-fields", item_format="fields")
    for s in ("0.6B", "1.7B", "4B"):
        for m in ("text", "caption"):
            c[f"zeroshot_beauty_{s}_{m}"] = cfg("beauty", s, m, "rerun_zeroshot", train=False, zero_shot=True)
    c["smoke_beauty_0.6B_text"] = cfg("beauty", "0.6B", "text", "rerun_smoke", epochs=2, limit_users=200)
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.yaml"):
        f.unlink()
    for name, c in all_configs().items():
        dump_config(c, OUT / f"{name}.yaml")
        load_config(OUT / f"{name}.yaml")                                              # validates
        print(f"{name}: epochs={c.train.epochs if c.val_each_epoch else '-'} viu={c.viu_version} max_len={c.train.max_seq_length} -> {c.out_dir().as_posix()}")


if __name__ == "__main__":
    main()
