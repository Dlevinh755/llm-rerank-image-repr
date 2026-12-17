"""Build VIP5 with the FULL pretrained T5 (encoder + decoder + embeddings) and verify it.

The old repo copied pretrained weights only into `shared` and `decoder`; the JointEncoder blocks stayed
randomly initialised and were then frozen (adapters on). Here every T5 weight is loaded, and loading is
asserted (no missing encoder/decoder/embedding keys, spot-checked tensor equality)."""
import torch

from .modeling import VIP5

NEW_MODULES = ("encoder.visual_embedding", "encoder.whole_word_embeddings", "encoder.category_embeddings")
MUST_LOAD = ("encoder.block", "decoder.block", "shared", "encoder.final_layer_norm", "decoder.final_layer_norm")


def build_vip5(backbone: str = "t5-base", feat_dim: int = 512, n_vis_tokens: int = 2, device="cuda"):
    from transformers import T5Config, T5ForConditionalGeneration
    cfg = T5Config.from_pretrained(backbone)
    cfg.feat_dim, cfg.n_vis_tokens, cfg.use_vis_layer_norm = feat_dim, n_vis_tokens, True
    cfg.use_adapter, cfg.adapter_config = False, None          # full fine-tuning (adapters not vendored)
    cfg.add_adapter_cross_attn, cfg.use_lm_head_adapter = False, False
    cfg.whole_word_embed, cfg.category_embed = True, True
    assert cfg.tie_word_embeddings, "VIP5.forward assumes tied embeddings (use t5-small/base, not v1.1)"
    model = VIP5(cfg)
    pre = T5ForConditionalGeneration.from_pretrained(backbone)
    res = model.load_state_dict(pre.state_dict(), strict=False)
    bad = [k for k in res.missing_keys if k.startswith(MUST_LOAD)]
    if bad:
        raise RuntimeError(f"pretrained T5 weights not loaded for: {bad[:5]} (+{max(0, len(bad) - 5)})")
    sd, psd = model.state_dict(), pre.state_dict()
    for k in ("shared.weight", "encoder.block.0.layer.0.SelfAttention.q.weight",
              "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
              "decoder.block.0.layer.0.SelfAttention.q.weight", "encoder.final_layer_norm.weight"):
        if not torch.equal(sd[k].cpu(), psd[k].cpu()):
            raise RuntimeError(f"{k} differs from pretrained after loading")
    info = {"missing": [k for k in res.missing_keys if not k.startswith(NEW_MODULES)],
            "new_modules_initialised": [k for k in res.missing_keys if k.startswith(NEW_MODULES)][:3],
            "unexpected": res.unexpected_keys,
            "n_params": sum(p.numel() for p in model.parameters())}
    return model.to(device), info
