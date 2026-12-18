# Baseline re-implementations vs. the original papers and official code

- **Scope:** read-only, CPU only. No code that produced results was changed and nothing was retrained.
- **Code audited:** the code that ran on the H100 (`db3f3db`). For every file below it is identical to `main`.
- **Sources:**
  - each method's paper (arXiv HTML) and its official repository;
  - for MMGCN and MGCN the paper text could not be read (ACM page blocked, wrong arXiv id, PDF extraction
    failed), so those two are compared with the **official code only**.

  The table at the end lists the exact sources and their limits.
- **Coverage:** the training protocol shared by all methods (train items only, validation item for early stopping,
  same 50 test candidates, same metric code) is covered in `VIP5_LRURec_audit.md`. This file covers each
  model's own architecture, loss and hyper-parameters.

## Overview

| Method | Faithful to | Main deviations | Effect on results | State in paper? |
|---|---|---|---|---|
| Popularity | standard definition | none | none | no |
| VBPR | paper eq. 4 except the bias terms | **no item bias β_i and no visual bias β'ᵀf_i**; CLIP instead of Caffe features; Adam, 128+128 dims, different regularisation | probably **underestimates VBPR** (item bias is the popularity term) | yes, one line, or rerun (CPU is enough) |
| MMGCN | official code structure | element-wise combination instead of concat; sum aggregation instead of mean; 2 layers instead of 3; lr/regularisation differ | unknown direction, probably small | yes, in the baseline settings |
| MGCN | official code, module by module | CLIP image / MiniLM text features; contrastive weight fixed at 0.01 (official: tuned); batch 512; no LR decay; early stopping on R@10 | small | yes, features and "no tuning" |
| LRURec | official architecture and loss | **λ/γ initialisation overwritten**; dropout 0.1 (official 0.2); weight decay 0 (official 0.01); batch 512; no gradient clipping | small; any effect weakens LRURec, so its top position is not inflated | optional (appendix) |
| VIP5 | official model code (vendored) and the direct template | **no P5 pretraining, no multitask, no adapters**: T5-base fully fine-tuned on the direct task only; 50 candidates instead of 100; likelihood scoring instead of beam search | large: this is a VIP5 *variant*, much weaker than the paper's setup | **yes, must** |
| Qwen3 rerankers | the paper's own method (no reference paper) | thinking disabled through the documented chat-template switch; LoRA settings from the old repo | (bf16 score ties, see the other audit) | already in the method section |

## VBPR (He & McAuley, AAAI 2016)

**Matches the paper**
- Latent CF term γ_uᵀγ_i plus visual term θ_uᵀ(E f_i), with E shared across items (paper eq. 3–4).
  Code: `src/llm_rerank/baselines/vbpr.py:21-24`.
- BPR loss with uniformly sampled negatives outside the user's items (paper eq. 5–7).
  Code: `vbpr.py:30-33`, `baselines/common.py:25-31`.

**Deviations**

1. **No item bias β_i and no visual bias β'ᵀf_i** (`vbpr.py:21-24`).
   - The paper's predictor (eq. 4) has α + β_u + β_i + γ_uᵀγ_i + θ_uᵀE f_i + β'ᵀf_i.
   - α and β_u cancel in BPR, but β_i and β'ᵀf_i do not.
   - β_i is how matrix factorisation captures item popularity, which is a strong signal on random-negative
     candidates (Popularity alone: R@10 0.285). Without it VBPR has to fold popularity into γ.
   - *Impact:* probably lowers VBPR (reported R@10 0.616). Size unknown without a rerun.
2. **Features.** CLIP ViT-B/32 image embeddings (512-d) instead of the paper's Caffe FC7 features (4096-d).
   Reasonable and the same for all image baselines. *Mention.*
3. **Optimisation and size.**
   - Adam, lr 1e-3, batch 512, early stopping on validation R@10.
   - Paper: SGD, λ_Θ = 10 on Amazon, λ_E = 0, 20 factors in total (≈10 + 10).
   - Here: 128 + 128 dims, reg 0.01 (`scripts/run_baseline.py`), and E is regularised with an unusual scale
     (`vbpr.py:36-37`: ‖E‖² multiplied by B/numel(E), weight 0.1). The paper sets λ_E = 0 for VBPR.
   - *Impact:* hyper-parameters were not tuned for this data. Small to moderate.
4. **Evaluation.** The paper uses AUC over all non-interacted items. We use R@k / NDCG@k on 50 candidates. Same
   for all methods; no change needed.

**Recommendation.** Either write "VBPR without bias terms" in the baseline description, or add β_i and β'ᵀf_i as
a new variant and rerun. VBPR trained in 37 s on the GPU, so a rerun on CPU takes minutes. It needs a code
change (new flag, old results kept) and your OK.

## MMGCN (Wei et al., ACM MM 2019)

The paper text was not read. Comparison is with the official code (iLearn-Lab/MM19-MMGCN: `Model_MMGCN.py`,
`BaseModel.py`, `main.py`, `Dataset.py`, `Train.py`).

**Matches the official code**
- One GCN branch per modality. The input is the concatenation [user preference; item feature], L2-normalised.
- The visual branch first goes through a Linear layer to 256-d. The ID embedding (64-d) is shared across
  branches. LeakyReLU throughout. `has_id = True`.
- The final representation is the mean of the modality outputs. Dot-product scores; BPR loss with one uniform
  negative per positive.
- Code: `src/llm_rerank/baselines/mmgcn.py:42-50, 63-69, 74`.
- Amazon has no audio, so the model uses 2 modalities (image, text) instead of the paper datasets' 3.

**Deviations**

1. **Combination layer: element-wise add instead of concat** (`mmgcn.py:47, 50`).
   - The official `main.py` passes the *string* `'False'` as `concate`, which Python treats as true, so the
     official code effectively *concatenates* h and x̂ before g_layer. The README also documents concat as the
     default.
   - The old repo, and therefore this port, uses the add variant.
   - The paper describes both options (per the official code and README; paper text not verified).
2. **Aggregation: sum instead of mean** (`mmgcn.py:26`, `index_add_`, no normalisation).
   - The official model is built with `aggr='mean'` (the argparse default is `'add'`, but the constructor call
     uses `'mean'`).
   - With sum, high-degree nodes get larger messages; inputs are L2-normalised, but layer outputs are not.
3. **2 layers instead of 3** (`mmgcn.py:45-50`). The official forward has 3 hard-coded layers.
4. **Optimisation.**
   - Here: lr 1e-3, batch 512, reg 1e-4 on (Σ‖id‖²/B + mean‖preference‖²), patience 10.
   - Official: lr 1e-4, batch 1024, reg 1e-5 on (mean id² + mean v-preference²), patience 20, up to 1,000 epochs.
   - Best epoch here: 13 of 23. Validation R@10 (full catalogue) 0.095, below VBPR's 0.105.
5. **Text feature:** the CLIP text embedding of the item text (512-d). The paper datasets use their own
   features (e.g. 100-d text on MovieLens).

*Impact.* Points 1–3 change the architecture. In which direction is unknown, but MMGCN ending below VBPR
(0.605 vs 0.616 R@10) is consistent with a non-optimal setting. *Mention* the settings ("element-wise
combination, sum aggregation, 2 layers, as in our earlier code"). Or, if a stronger MMGCN is wanted, add a
variant with concat, mean and 3 layers (CPU is enough, about 1 minute of GPU time).

## MGCN (Yu et al., ACM MM 2023)

The paper PDF could not be extracted. Comparison is with the official code (demonph10/MGCN: `src/models/mgcn.py`,
`configs/model/MGCN.yaml`, `configs/overall.yaml`, `utils/utils.py`).

**Matches the official code module by module** (`src/llm_rerank/baselines/mgcn.py`):
- **Purifier:** ID embedding ⊙ sigmoid(Linear(projected feature)). Features are trainable embeddings
  (`freeze=False`) (`:76-79, 88-89`).
- **Item-item graph:** kNN with k = 10 on cosine similarity of the raw features, symmetric normalisation, fixed
  (`:38-49, 74-75`). 1 item-item layer.
- **Behaviour view:** LightGCN with 2 layers, mean over [ego, L1, L2] (`:90-95`). User modality embeddings =
  R_norm · item embeddings (`:99-100`).
- **Fuser:** shared attention query, softmax over modalities, common / specific parts, preference gates from the
  content view, side = (spec_img + spec_txt + common)/3, final = content + side (`:101-107`).
- **Loss:** BPR (−logsigmoid) + reg_weight·½(‖u‖²+‖p‖²+‖n‖²)/B with reg_weight 1e-4 + cl·[InfoNCE(side, content)
  on batch items + users, τ = 0.2] (`:109-116`).
- Embedding size 64, Adam, lr 1e-3, xavier-uniform initialisation: all as in the official config.

**Deviations**

1. **Features.**
   - Image: CLIP ViT-B/32 (512-d). Official data: 4096-d image features.
   - Text: all-MiniLM-L6-v2 (384-d) on the 256-character item text used by the LLMs (`scripts/run_baseline.py:9,
     82`). The official repo does not name its text encoder; MiniLM is the MMRec convention and is unconfirmed
     for MGCN (as the README already says).
   - The docstring at `mgcn.py:15` still says "CLIP image + text"; the run used MiniLM text. This is a
     documentation slip only.
2. **Contrastive weight fixed at 0.01.** The official config searches {0.001, 0.01, 0.1}.
3. **Batch 512 instead of 2048.** No LR decay: the official MGCN config sets 0.96 every 50 epochs, though which
   config wins at runtime was not confirmed. Early stopping on R@10 instead of R@20, patience 10, at most 200
   epochs within a 30-minute budget. Best epoch here: 14 of 24, no timeout.

*Impact.* Small. Not tuning the contrastive weight is the main limitation. MGCN is the strongest graph baseline
here (R@10 0.658). *Mention* the features and that no hyper-parameter search was done.

## LRURec (Yue et al., WSDM 2024)

Sources: paper (arXiv HTML v2) and official code (yueqirex/LRURec: `model/lru.py`, `config.py`, `trainer/lru.py`).

**Matches the paper and official code** (`src/llm_rerank/retrieval/neural_lru.py`, `lrurec.py`):
- Embedding → dropout → LayerNorm (`neural_lru.py:93-96`).
- LRU layer with state size 2H, complex in/out projections, λ = exp(−ν + iθ), input scaled by γ, recursive
  parallel scan over log₂L passes (`:154-207`).
- Dropout on the output plus residual, then LayerNorm (post-LN). Position-wise FFN H→4H→H with GELU, dropout,
  residual and LayerNorm (`:206-221`).
- 2 blocks, H = 64. Logits = dot product with the item embedding table plus a learned bias (`:122`).
- Full-softmax cross-entropy over all items at every position, no negative sampling (`lrurec.py:88, 99`).
- AdamW, lr 1e-3, max length 50 (the official value for Beauty), early stopping on validation Recall@10
  (full ranking, history masked).
- Causal: verified empirically in `VIP5_LRURec_audit.md`.

**Deviations**

1. **λ/γ initialisation overwritten** (`neural_lru.py:50-72`).
   - `_truncated_normal_init` re-initialises every parameter except LayerNorms, *including* `params_log`.
     According to the official code, the same routine skips `params_log` as well. (This comes from the
     sub-agent's verbatim reading of `model/lru.py`; I did not open the file myself.)
   - Measured on CPU: at initialisation |λ| ≈ 0.37 (0.355–0.382) instead of the ring init 0.8–0.99, and
     γ ≈ 1.00 instead of √(1−|λ|²).
   - The trained model ended at mean |λ| 0.45–0.46 (blocks 1–2). The paper reports learned |λ| of about 0.25–0.31
     on Beauty, so the final regime is similar despite the different start.
   - *Impact:* probably small. This is a deviation, not a bug that could inflate scores.
2. **Hyper-parameters.**

   | Setting | Here | Official Beauty template |
   |---|---|---|
   | dropout / "attention" dropout | 0.1 / 0.1 | 0.2 / 0.2 (paper grid up to 0.8; best for Beauty reported as 0.6 in the paper summary, not verbatim) |
   | weight decay | 0 | 0.01 |
   | batch size | 512 | 128 |
   | gradient clipping | none | 5.0 |
   | early stopping | per epoch, patience 10 | every 1,000 iterations, patience 10 |

   Best epoch here: 50.
3. **One extra training target.** At the padded position, `_TrainDS` asks the model to predict the first item from
   a padding input (`lrurec.py:14-27`). The official labels are seq[1:] for inputs seq[:-1]. Harmless.

*Impact.* LRURec is already the strongest method (R@10 0.746). All deviations are untuned hyper-parameters,
which can only make it weaker than a tuned version, so none of them can explain its lead. *Optional:* list the
hyper-parameters in the appendix.

## VIP5 (Geng et al., Findings of EMNLP 2023)

Sources: paper (arXiv HTML v2) and official code (jeykigung/VIP5: `modeling_vip5.py`, `model.py`, `data.py`,
`all_templates.py`, `scripts/train_VIP5.sh`).

**Matches**
- **Model code** is vendored from the official `modeling_vip5.py` (`baselines/vip5/modeling.py`, unchanged except
  the adapter import). This covers the visual mapping network MLP → n·d_model with an optional LayerNorm,
  whole-word embeddings (1,024) and category embeddings (text / visual).
- **Visual features:** CLIP ViT-B/32 with 2 image tokens per item, the paper's default.
- **Prompt:** the direct-recommendation template B-5 ("Which item of the following to recommend for user_…"),
  with candidates written as `item_<id>` followed by the image placeholders, comma-separated
  (`baselines/vip5/data.py:19-22`).
- **Split:** leave-one-out. **Negatives:** uniformly sampled, never items the user interacted with.

**Deviations** (the old repo's protocol, documented in `scripts/run_vip5.py:1-5`)

1. **No P5 pretrained checkpoint and no multitask training.**
   - The paper starts from P5-small and trains all three task families together (sequential, direct,
     explanation; 29 prompts).
   - Here: HF `t5-base` weights (`model.py:23`), trained on the direct task only (`train.py:29-38`).
   - The sequential task is the only one that gives the model the user's history; it is not trained here. That
     is why this VIP5 learns mostly item priors (see the other audit).
2. **Full fine-tuning, no adapters** (`model.py:18`). The paper freezes the backbone and trains adapters (reduction
   factor 8) and the visual layers. Here lr 1e-4 instead of 1e-3; batch 32 instead of 36; early stopping on
   validation R@10, best epoch 1. Official: 10–20 epochs, warmup 0.1.
3. **50 candidates instead of 100** (1 + 49 instead of 1 + 99). This applies to all methods here, for comparability.
4. **Scoring by length-normalised log-likelihood of each candidate** (`train.py:41-63`) instead of beam search with
   beam 20. This gives a full ranking of the 50 candidates; beam search can return fewer than 50. A deliberate
   change, neutral or favourable to VIP5.
5. **Backbone T5-base instead of P5-small.** The paper reports that P5-small beats P5-base.

*Impact.* Large. This is a VIP5 *variant* ("VIP5 architecture, direct prompt, T5-base, full fine-tuning, no P5
pretraining") and should not be presented as the paper's VIP5. *Must be stated in the paper.*

## Popularity

Count of training interactions per item. Ties are broken by the already random candidate order
(`baselines/simple.py:12-16`). This is the standard definition. Nothing to state beyond "training interactions".

## Qwen3 rerankers (the paper's own method)

- There is no reference implementation to compare with.
- Thinking mode is switched off with `enable_thinking=False` in the chat template, identically at training and
  scoring time (`src/llm_rerank/prompt.py`, `render_chat`). This is the hard switch documented on the Qwen3 model
  cards (stated from knowledge; the model card was not re-fetched for this audit).
- LoRA (r 8, α 16, dropout 0.05 on q, k, v, o), lr 5e-4, batch 16, weight decay 0.1, 10 warmup steps, 1 epoch,
  bf16, as recorded in the run's `config.yaml`. These come from the old repo; the paper gives none (see README
  "Open questions"). `outputs/tuning/` only tuned throughput (micro-batch size, gradient checkpointing).
- Scores are log-softmax over the 50 letter logits computed in bf16, which produces exact ties. See the tie bounds
  in `VIP5_LRURec_audit.md`.

## Text for the paper (baseline settings, appendix)

> **Baseline implementations.** All baselines use the same leave-one-out split, the same 50 test candidates and
> the same evaluation code as the LLM rerankers. They are trained on training interactions only, with
> early stopping on validation Recall@10 (full ranking). Image features are CLIP ViT-B/32 embeddings.
> - *VBPR* uses the latent and visual factor terms of He and McAuley (2016) without the item and visual bias
>   terms (128 + 128 dimensions, BPR, Adam).
> - *MMGCN* follows the official implementation with two modalities (image and text), an element-wise
>   combination layer, sum aggregation and two graph layers.
> - *MGCN* follows the official code (k = 10 item–item graphs, two LightGCN layers, contrastive weight 0.01,
>   not tuned), with MiniLM text features.
> - *LRURec* follows the official architecture (two LRU blocks, H = 64, full-softmax cross-entropy,
>   maximum length 50) with dropout 0.1 and no weight decay.
> - *VIP5* uses the official model code and its direct-recommendation prompt with two CLIP image tokens per
>   item. It is fully fine-tuned from T5-base on this task only, without P5 multitask pretraining or adapters,
>   and candidates are ranked by their likelihood. This configuration provides no interaction history to the
>   model and should be read as a lower bound on VIP5.
>
> Baseline hyper-parameters were not tuned.

## Sources and their limits

| Method | Paper | Official code | Limits |
|---|---|---|---|
| VBPR | arXiv 1510.01784 v1 (HTML) | none (paper only) | v1, not the AAAI camera-ready; learning rate and epochs not stated in the paper |
| MMGCN | **not read** (ACM DL 403; the arXiv id tried belongs to another paper) | iLearn-Lab/MM19-MMGCN (`Model_MMGCN.py`, `BaseModel.py`, `main.py`, `Dataset.py`, `Train.py`) | paper equations and paper hyper-parameters unverified |
| MGCN | arXiv 2308.03588 abstract only (PDF text not extractable) | demonph10/MGCN (`mgcn.py`, `MGCN.yaml`, `overall.yaml`, `utils.py`) | paper text unverified; per-dataset configs not read |
| LRURec | arXiv 2310.02367 v2 (HTML; part read only as a summary) | yueqirex/LRURec (`model/lru.py`, `config.py`, `trainer/lru.py`) | dataloader and metric code not read; "best dropout 0.6 on Beauty" from a summary |
| VIP5 | arXiv 2305.14302 v2 (HTML) | jeykigung/VIP5 (`modeling_vip5.py`, `model.py`, `data.py`, `all_templates.py`, `train_VIP5.sh`) | `train.py` (freezing) and the adapter package not read |
