# VIP5 rerun following the paper (Geng et al., Findings of EMNLP 2023): new variant, GPU runbook

**Status (2026-12-19):**
- Done: code, tests and a CPU smoke test.
- **Run on an RTX 5090 (2026-12-20, `base-vip5paper_s42_random49_5090`).** Test R@10 0.660, NDCG@10 0.435, prompt A-3, best epoch 9 of 10,
  39 minutes. The sanity gate passed. Caveat: item ids follow ASIN order, which alone is informative; see `results/r5090/README.md`.
- The old direct-only run (`run_vip5.py`, `base-vip5_s42_random49`) and its code are unchanged.

**New files:**

| File | Contents |
|---|---|
| `src/llm_rerank/baselines/vip5/adapters.py` | bottleneck adapters, official structure |
| `src/llm_rerank/baselines/vip5/paper_data.py` | templates, per-epoch training samples, scoring prompts |
| `src/llm_rerank/baselines/vip5/paper_model.py` | t5-small + adapters + official freezing |
| `src/llm_rerank/baselines/vip5/paper_train.py` | official optimiser and schedule; selection on validation |
| `scripts/run_vip5_paper.py` | writes `outputs/<ds>/base-vip5paper_s42_random49/` |
| `tests/test_vip5_paper.py` | 6 tests, all passing on CPU |

`scripts/aggregate_baselines.py` now labels the old run "VIP5-direct (T5-base, no history)" and the new one "VIP5"
(`--baselines … vip5paper`).

## What "following the paper" means here

The sources disagree on one point:
- The paper text says VIP5 starts from a **P5-small checkpoint**.
- The **official training script** (`scripts/train_VIP5.sh`) passes `--backbone t5-small` and no `--load`, and
  `trainer_base.create_model` calls `from_pretrained('t5-small')`.
- No VIP5 checkpoint is released.

We follow the **official code**. This also avoids two problems a P5 checkpoint would bring:
- **Leakage.** P5's Beauty checkpoint was pretrained on rating, explanation and review tasks built from a random
  80/10/10 split of all reviews. Those tasks can contain our test (user, item) pairs.
- **Mismatched ids.** P5 uses its own item-id indexing of a 12,101-item Beauty set. Our data uses different ids
  for a 2,142-item subset.

| Element | Official VIP5 | Here | Same? |
|---|---|---|---|
| Backbone | HF `t5-small`, backbone frozen | same | yes |
| Trainable parts | adapters + all layer norms + visual embedding (LM head / shared embeddings frozen) | same: 2.79M of 63.8M parameters | yes |
| Adapters | bottleneck d→d/8→d, swish, residual; after self-attention and FFN (encoder and decoder) and decoder cross-attention; one adapter shared across tasks (`--use_single_adapter`) | same (re-written; the vendored modeling already had the insertion points) | yes |
| Visual input | CLIP ViT-B/32, 2 image tokens per item, MLP + LayerNorm mapping | same model; features extracted from our images by our pipeline | yes |
| Whole-word / category embeddings | present; no unfreeze rule matches them, so they stay at initial values | same | yes (inferred from the code) |
| Tasks | sequential (A-1..A-8) + direct (B-1..B-7) + explanation (C-1..C-11); A-9 / B-8 / C-12 held out | sequential + direct, same templates and held-out prompts | **explanation dropped**: no review text in our data |
| Samples per epoch | 5 + 5 per user and task group | same: 75,460 per epoch | yes |
| Sequential training windows | last two items never used; histories of up to 4 items before the target | same (tests check no val/test item appears in any training prompt) | yes |
| Direct list training | target + 99 random non-interacted items | same | yes |
| User field | `user_<id>`, or the reviewer name for 4 templates | always `user_<id>` | no names in our data |
| Item text | integer id + `<extra_id_0>` × 2 | same; our ids 1..2,142 | the official datamaps ordering was not checked |
| Last item of a list | the code we could read leaves the last item without placeholders | every item gets its placeholders | assumption |
| Tokeniser | P5Tokenizer (T5 SentencePiece) | T5TokenizerFast | equivalent for these inputs |
| Optimisation | AdamW lr 1e-3, wd 0.01, eps 1e-6, linear warmup 10%, clip 5.0, batch 36 × 4 GPUs | same, batch 36 × 4 accumulation steps | yes |
| Epochs | paper 10; README example 20 | 10 | follows the paper |
| Text length | max 1,024 tokens, truncation | max 1,024; every train/val/test prompt fits (max 782), so nothing is truncated | yes |
| Precision | fp32 | bf16 autocast on GPU | small |
| Evaluation | 100 candidates (1 + 99), beam search (beam 20), prompts A-3 / B-5 (seen) | the **same 50 random49 candidates** as every other method; each candidate's id scored by length-normalised likelihood under A-3 (full history) and B-5 (candidate list) | needed for a shared table |
| Model selection | lowest validation loss | best validation R@10 over (epoch × {A-3, B-5}) on val_random49; the test prompt is fixed by validation | our protocol for all baselines |

## Checks done on CPU

- `tests/test_vip5_paper.py`: 6/6 pass (78 s), in a virtualenv with transformers 4.45.2.
  - No val/test item appears in any training prompt, for all 3,773 users.
  - 20 samples per user; direct lists have 100 distinct items.
  - Held-out prompts are never trained.
  - Every training prompt of one epoch and every val/test prompt encodes within 1,024 tokens, with the right
    number of image placeholders and whole-word ids below 1,024.
  - Adapters sit in 30 places (6 encoder blocks × 2, 6 decoder blocks × 3) and are shared across tasks.
  - Only the adapter, layer-norm and visual-embedding groups are trainable.
- Pretrained t5-small weights load with no missing backbone keys. Spot-checked tensors equal the HF weights.
- **Smoke run on CPU:** 24 users, 3 optimiser steps, batch 8, about 2.5 minutes. Build, training, validation
  scoring of both prompts, test scoring and output files all work, and the loss is finite (6.69).
  **The metrics of this run mean nothing** (3 steps).
- Prompt lengths (tokens):

  | Prompt | Mean | Max |
  |---|---|---|
  | sequential training | 66 | 613 |
  | direct yes/no | 21 | 30 |
  | direct 100-item list | 606 | 772 |
  | eval A-3 | 84 | 782 |
  | eval B-5 (50 candidates) | 308 | 313 |

  One epoch has 14.4M tokens before padding.

## GPU runbook

**Hardware.** One GPU with at least 16 GB is enough (T5-small, batch 36, ≤ 1,024 tokens): H100, A100, L4, A10 or
RTX 4090.

**Time estimate.**
- 10 epochs × 75,460 samples ≈ 4,200 forward/backward passes of batch 36 per epoch.
- Validation scoring of both prompts on 3,773 users runs after each epoch. The old T5-base run scored one prompt
  in 40 s on the H100.
- Estimate: **≈ 0.5–1.5 h on an H100, up to ≈ 3 h on an L4/A10**. Small batches are limited by kernel launches,
  not FLOPs.
- Budget **2 GPU-hours on the H100 (≈ 4 USD)**. Measure on the first 100 steps and stop if the projected time is
  above 3 h.

**Steps on the GPU box:**

```
git clone https://github.com/Dlevinh755/llm-rerank-image-repr && cd llm-rerank-image-repr
export HF_SYNC_REPO=Levinh755/llm-rerank-image-repr-artifacts   # private: huggingface-cli login first
python scripts/hf_sync.py pull --stage processed  --dataset beauty
python scripts/hf_sync.py pull --stage candidates --dataset beauty
python scripts/hf_sync.py pull --stage features   --dataset beauty      # clip_vitb32.npz
python -m venv /venv/vip5 && /venv/vip5/bin/pip install -r requirements-vip5.txt   # transformers 4.45.2 was used for the old run
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src /venv/vip5/bin/python -m pytest -q tests/test_vip5_paper.py
/venv/vip5/bin/python scripts/run_vip5_paper.py --limit-users 200 --epochs 1 --max-steps 100   # timing + sanity
/venv/vip5/bin/python scripts/run_vip5_paper.py --data data/processed/beauty 2>&1 | tee outputs/logs/beauty_base-vip5paper.log
python scripts/hf_sync.py push --path outputs/beauty/base-vip5paper_s42_random49
python scripts/hf_sync.py push --path outputs/logs
python scripts/aggregate_baselines.py --baselines random popularity lrurec vbpr mmgcn mgcn vip5 vip5paper
```

**Sanity gate before reporting.** Stop and investigate, without changing the recipe, if any of these fails:
- the validation R@10 of the selected prompt is above Random (0.20);
- the loss decreases over the first epoch;
- `metrics_by_prompt.json` has finite values for both prompts.

Report the test metrics of the prompt chosen on validation, in `metrics.json`. The other prompt is shown only for
transparency.

**Early stopping (RTX 5090 run).** The 5090 run uses `--patience 3`: training stops when the best validation R@10 of the two
prompts has not improved for 3 consecutive epochs, with at most 10 epochs; the learning-rate schedule is still laid out over
10 epochs. `efficiency.json` records `stop_epoch` and `best_epoch`. The flag is off by default.

## Text for the paper (to fill in after the run)

> *VIP5* follows the official implementation of Geng et al. (2023): a frozen T5-small backbone with shared
> bottleneck adapters (reduction factor 8) and trainable layer norms and visual mapping, two CLIP ViT-B/32 image
> tokens per item, and multitask training on the sequential and direct-recommendation prompt families (10 epochs,
> AdamW, learning rate 1e-3). The explanation family is omitted because our data contain no review text. Instead
> of beam search over 100 candidates, we score the same 50 candidates as all other methods by their likelihood,
> using the sequential prompt with the user's full history or the direct prompt with the candidate list,
> whichever is better on validation ([A-3/B-5]). The earlier direct-only variant (T5-base, no history) is
> reported for reference as VIP5-direct.
