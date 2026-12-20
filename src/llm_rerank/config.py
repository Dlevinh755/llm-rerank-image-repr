"""Run config (one YAML per run). Hyper-parameter defaults are the values found in the
old repo; the ones the paper must confirm are flagged in configs/README via NEEDS_CONFIRM."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

import yaml

MODEL_IDS = {"0.6B": "Qwen/Qwen3-0.6B", "1.7B": "Qwen/Qwen3-1.7B", "4B": "Qwen/Qwen3-4B"}
NEEDS_CONFIRM = ["train.lr", "train.batch_size", "train.target_modules", "viu_version"]


@dataclass
class TrainCfg:
    epochs: int = 1
    lr: float = 5e-4               # old repo default (config.rerank_lr) -- confirm against paper
    batch_size: int = 16           # effective batch; old default -- confirm against paper
    micro_batch_size: int = 4      # per-step batch; grad-accum = batch_size / micro_batch_size
    warmup_steps: int = 10
    weight_decay: float = 0.1      # old repo
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    max_seq_length: int = 6144
    gradient_checkpointing: bool = True


@dataclass
class ScoreCfg:
    batch_tokens: int = 65536      # max (batch x padded_len) per forward; raise on H100 for 0.6B


@dataclass
class RunCfg:
    dataset: str = "beauty"
    data_dir: str = "data/processed/beauty"
    size: str = "0.6B"
    mode: str = "text"             # text | caption | viu
    seed: int = 42
    candidates: str = "random49"   # random49 | lrurec50
    viu_version: str = "structured"  # features/viu_<version>.json (main VD: see README "Main VD rule")
    item_format: str = "inline"
    image_max_chars: Optional[int] = None
    max_history: int = 5
    adapter_from: Optional[str] = None   # lrurec50: adapter dir trained on random49
    limit_users: Optional[int] = None    # smoke test (G6): seeded random subset of SCORED users
    train_limit_users: Optional[int] = None  # smoke test: users used for training (default = limit_users)
    tag: str = ""                        # suffix for ablation runs
    val_each_epoch: bool = False         # convergence check: score val after every epoch, test with the best one
    test_selected_only: bool = False     # with val_each_epoch: score test ONCE, with the selected epoch only (rerun protocol)
    zero_shot: bool = False              # score the base model: no adapter is loaded and nothing is trained
    init_adapter: Optional[str] = None   # with val_each_epoch: continue from this adapter (train.epochs = EXTRA epochs)
    init_epochs: int = 0                 # epochs init_adapter was trained for
    train: TrainCfg = field(default_factory=TrainCfg)
    score: ScoreCfg = field(default_factory=ScoreCfg)

    @property
    def model_id(self) -> str:
        return MODEL_IDS[self.size]

    @property
    def run_name(self) -> str:
        return f"{self.size}_{self.mode}_s{self.seed}_{self.candidates}{('_' + self.tag) if self.tag else ''}"

    def out_dir(self, root="outputs") -> Path:
        return Path(root) / self.dataset / self.run_name

    def candidate_file(self) -> str:
        return f"test_{self.candidates}.jsonl"


def load_config(path) -> RunCfg:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    t = TrainCfg(**raw.pop("train", {}))
    s = ScoreCfg(**raw.pop("score", {}))
    cfg = RunCfg(train=t, score=s, **raw)
    if cfg.size not in MODEL_IDS:
        raise ValueError(f"size must be one of {list(MODEL_IDS)}")
    if cfg.mode not in ("text", "caption", "viu"):
        raise ValueError("mode must be text|caption|viu")
    if cfg.candidates not in ("random49", "lrurec50"):
        raise ValueError("candidates must be random49|lrurec50")
    if cfg.init_adapter is not None and not (cfg.val_each_epoch and cfg.init_epochs >= 1):
        raise ValueError("init_adapter needs val_each_epoch: true and init_epochs >= 1")
    if cfg.zero_shot and (cfg.val_each_epoch or cfg.adapter_from or cfg.init_adapter):
        raise ValueError("zero_shot loads no adapter and trains nothing: no val_each_epoch / adapter_from / init_adapter")
    if cfg.test_selected_only and not cfg.val_each_epoch:
        raise ValueError("test_selected_only needs val_each_epoch: true")
    if cfg.candidates == "lrurec50" and cfg.tag and not (cfg.adapter_from or cfg.zero_shot):
        raise ValueError("a tagged lrurec50 run needs an explicit adapter_from (it is never guessed from the run name)")
    return cfg


def dump_config(cfg: RunCfg, path):
    d = asdict(cfg)
    for k in ("val_each_epoch", "test_selected_only", "zero_shot"):
        if not d[k]:                      # off by default: config.yaml of ordinary runs stays exactly as before
            d.pop(k)
    if d["init_adapter"] is None:
        d.pop("init_adapter"); d.pop("init_epochs")
    Path(path).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
