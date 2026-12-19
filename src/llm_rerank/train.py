"""LoRA SFT with a plain PyTorch loop (exact control of the loss mask).

Loss = cross-entropy over the full vocabulary at the ANSWER position only, i.e. on the
label token; every prompt token is masked. 1 epoch. bf16 base weights, LoRA (no 4-bit).
Left padding + explicit position_ids + logits_to_keep=1 => memory-cheap and exact.
"""
import math
import random
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_base(model_id: str, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    return model, tok


def collate_left(batch_ids: List[List[int]], pad_id: int, device, extra_last: List[int] = None):
    """Left-pad prompt ids (optionally + label token appended is NOT done here: the label is
    only a target, the model input ends at the last prompt token)."""
    L = max(len(x) for x in batch_ids)
    ids = torch.full((len(batch_ids), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch_ids), L), dtype=torch.long)
    for i, x in enumerate(batch_ids):
        ids[i, L - len(x):] = torch.tensor(x)
        att[i, L - len(x):] = 1
    pos = (att.cumsum(1) - 1).clamp(min=0)
    return ids.to(device), att.to(device), pos.to(device)


def answer_logits(model, ids, att, pos):
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=1, use_cache=False)
    return out.logits[:, -1, :]


def add_lora(model, tcfg):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=tcfg.lora_r, lora_alpha=tcfg.lora_alpha, lora_dropout=tcfg.lora_dropout,
                     target_modules=list(tcfg.target_modules), bias="none", task_type="CAUSAL_LM")
    if tcfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    return get_peft_model(model, cfg)


def load_adapter(model, path, device="cuda"):
    """Copy a saved LoRA adapter into an already LoRA-wrapped model; raises unless every LoRA tensor is covered."""
    from peft import set_peft_model_state_dict
    from peft.utils import load_peft_weights
    sd = load_peft_weights(str(path), device=str(device))
    n_lora = sum("lora_" in k for k, _ in model.named_parameters())
    res = set_peft_model_state_dict(model, sd)
    if len(sd) != n_lora or res.unexpected_keys:
        raise ValueError(f"adapter {path}: {len(sd)} tensors for {n_lora} LoRA parameters, unexpected {res.unexpected_keys[:3]}")


def train_lora(model, tok, examples: List[Dict], tcfg, seed: int, device="cuda", log=print, on_step=None, on_epoch_end=None,
               init_adapter=None, init_epochs=0, on_start=None):
    """examples: output of build_examples (all with a gold label_id). Returns (model, stats).
    Optional hooks (default off, the training itself is unchanged): on_step(step, epoch, loss, lr) after every optimizer
    step, on_epoch_end(epoch, model) after every epoch (1-based); the hook may call model.eval().
    init_adapter: continue from a saved LoRA adapter that was trained init_epochs epochs with the same seed. Optimizer and
    schedule are NEW (warmup + cosine over tcfg.epochs, the EXTRA epochs); the data order continues with the next
    permutation of the same generator. on_start(model) is called once before the first step."""
    from transformers import get_cosine_schedule_with_warmup
    assert all(e["label_id"] is not None for e in examples), "train examples must contain the target"
    model = add_lora(model, tcfg)
    if init_adapter is not None:
        load_adapter(model, init_adapter, device)
    if on_start is not None:
        on_start(model)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    n = len(examples)
    steps_per_epoch = math.ceil(n / tcfg.batch_size)
    total_steps = steps_per_epoch * tcfg.epochs
    sched = get_cosine_schedule_with_warmup(opt, tcfg.warmup_steps, total_steps)
    g = torch.Generator().manual_seed(seed)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for _ in range(init_epochs):
        torch.randperm(n, generator=g)          # orders already used by the epochs of init_adapter
    losses, step = [], 0
    for ep in range(tcfg.epochs):
        perm = torch.randperm(n, generator=g).tolist()
        for bs in range(0, n, tcfg.batch_size):
            batch = [examples[i] for i in perm[bs: bs + tcfg.batch_size]]
            # Same 16 samples, same gradient (sum of per-sample losses / B); sorting by length only
            # reduces padding inside each micro-batch.
            batch.sort(key=lambda e: -len(e["ids"]))
            B = len(batch)
            loss_sum = 0.0
            for ms in range(0, B, tcfg.micro_batch_size):
                mb = batch[ms: ms + tcfg.micro_batch_size]
                ids, att, pos = collate_left([e["ids"] for e in mb], pad_id, device)
                labels = torch.tensor([e["label_id"] for e in mb], device=device)
                logits = answer_logits(model, ids, att, pos).float()
                loss = F.cross_entropy(logits, labels, reduction="sum") / B
                loss.backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            losses.append(loss_sum)
            if on_step is not None:
                on_step(step, ep + 1, loss_sum, sched.get_last_lr()[0])
            if step % 20 == 0 or step == total_steps:
                log(f"step {step}/{total_steps} loss {np.mean(losses[-20:]):.4f} lr {sched.get_last_lr()[0]:.2e}")
        if on_epoch_end is not None:
            on_epoch_end(ep + 1, model)
            model.train()
    model.eval()
    return model, {"steps": step, "final_loss_mean20": float(np.mean(losses[-20:])), "losses": losses}
