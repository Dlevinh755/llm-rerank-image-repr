"""Paper-faithful VIP5 model: T5-small backbone (official train_VIP5.sh: --backbone t5-small, no --load, i.e. the
official code does NOT start from a P5 checkpoint although the paper text mentions P5-small), frozen backbone,
bottleneck adapters (single shared adapter, reduction factor 8) after self-attention, FFN and decoder
cross-attention, trainable layer norms and visual embedding (official trainer_base.freeze_whole_model +
unfreeze_parameters with --use_adapter --unfreeze_layer_norms). The LM head / shared embeddings stay frozen
(--unfreeze_language_model not set), and so do the whole-word / category embeddings (no unfreeze pattern matches
them in the official code: they keep their initial values; reproduced as-is and flagged in the README)."""
import torch
import torch.nn as nn

from . import modeling as M
from .adapters import AdapterConfig, AdapterController

NEW_MODULES = ("encoder.visual_embedding", "encoder.whole_word_embeddings", "encoder.category_embeddings")
MUST_LOAD = ("encoder.block", "decoder.block", "shared", "encoder.final_layer_norm", "decoder.final_layer_norm")


def _is_layer_norm(m):
    return isinstance(m, (nn.LayerNorm,)) or type(m).__name__ == "T5LayerNorm"


def build_vip5_paper(backbone="t5-small", feat_dim=512, n_vis_tokens=2, reduction_factor=8,
                     tasks=("sequential", "direct"), device="cpu"):
    from transformers import T5Config, T5ForConditionalGeneration
    cfg = T5Config.from_pretrained(backbone)
    cfg.feat_dim, cfg.n_vis_tokens, cfg.use_vis_layer_norm = feat_dim, n_vis_tokens, True
    cfg.use_adapter = True
    cfg.adapter_config = AdapterConfig(d_model=cfg.d_model, reduction_factor=reduction_factor,
                                       use_single_adapter=True, tasks=list(tasks))
    cfg.add_adapter_cross_attn, cfg.use_lm_head_adapter = True, False
    cfg.whole_word_embed, cfg.category_embed = True, True
    assert cfg.tie_word_embeddings, "VIP5.forward assumes tied embeddings"
    M.AdapterController = AdapterController       # the vendored module leaves this None (old variant: no adapters)
    torch.manual_seed(2022)                        # official seed, for the new modules' initial values
    model = M.VIP5(cfg)
    pre = T5ForConditionalGeneration.from_pretrained(backbone)
    res = model.load_state_dict(pre.state_dict(), strict=False)
    bad = [k for k in res.missing_keys if k.startswith(MUST_LOAD) and "adapter" not in k]
    if bad:
        raise RuntimeError(f"pretrained T5 weights not loaded for: {bad[:5]}")
    for k in ("shared.weight", "encoder.block.0.layer.0.SelfAttention.q.weight",
              "decoder.block.0.layer.0.SelfAttention.q.weight"):
        if not torch.equal(model.state_dict()[k].cpu(), pre.state_dict()[k].cpu()):
            raise RuntimeError(f"{k} differs from pretrained after loading")
    # ---- freezing exactly as the official trainer ----
    for p in model.parameters():
        p.requires_grad = False
    for n, p in model.named_parameters():
        if "visual_embedding" in n:
            p.requires_grad = True
    for m in model.modules():
        if _is_layer_norm(m) or isinstance(m, AdapterController):
            for p in m.parameters():
                p.requires_grad = True
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    info = {"missing_new": sorted(k for k in res.missing_keys if not k.startswith(MUST_LOAD) or "adapter" in k)[:6],
            "n_missing": len(res.missing_keys), "unexpected": res.unexpected_keys,
            "n_params": sum(p.numel() for p in model.parameters()),
            "n_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "trainable_groups": sorted({("adapter" if "adapter" in n else "visual_embedding" if "visual_embedding" in n
                                         else "layer_norm") for n in trainable})}
    return model.to(device), info
