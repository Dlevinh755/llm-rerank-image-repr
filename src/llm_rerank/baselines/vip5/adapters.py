"""Bottleneck adapters for the paper-faithful VIP5 variant (re-written, structure of the official
src/adapters/{adapter_configuration,adapter_controller,adapter_modeling}.py, MIT licence, jeykigung/VIP5):

  Adapter:            down = Linear(d_model, d_model // reduction_factor) -> swish -> up = Linear(.., d_model)
  AdapterController:  out = adapter_for_task(x) + x          (residual inside the controller)
                      use_single_adapter=True -> ONE adapter shared by every task key (official script setting)

Insertion points are already in the vendored modeling.py (self-attention output, FFN output, decoder
cross-attention output when add_adapter_cross_attn), exactly as in the official modeling_vip5.py.
Not reproduced: the optional layer norms of AdapterLayer (unused on the path the official T5 blocks run)."""
from dataclasses import dataclass, field
from typing import List

import torch.nn as nn


@dataclass
class AdapterConfig:
    d_model: int = 512
    reduction_factor: int = 8                 # official script: 8 (param.py default 16)
    non_linearity: str = "swish"              # official AdapterConfig default
    use_single_adapter: bool = True           # official script: --use_single_adapter
    tasks: List[str] = field(default_factory=lambda: ["sequential", "direct"])
    track_z: bool = False


class Adapter(nn.Module):
    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        if cfg.non_linearity not in ("swish", "silu"):
            raise ValueError(f"unsupported non-linearity {cfg.non_linearity}")
        down = cfg.d_model // cfg.reduction_factor
        self.down_sampler = nn.Linear(cfg.d_model, down)
        self.activation = nn.SiLU()            # swish(x) = x * sigmoid(x)
        self.up_sampler = nn.Linear(down, cfg.d_model)

    def forward(self, x):
        return self.up_sampler(self.activation(self.down_sampler(x)))


class AdapterController(nn.Module):
    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.use_single_adapter:
            shared = Adapter(cfg)
            self.adapters = nn.ModuleDict({t: shared for t in cfg.tasks})
        else:
            self.adapters = nn.ModuleDict({t: Adapter(cfg) for t in cfg.tasks})

    def forward(self, inputs, task):
        if task not in self.adapters:
            raise KeyError(f"no adapter for task {task!r} (tasks: {list(self.adapters)})")
        return self.adapters[task](inputs) + inputs
