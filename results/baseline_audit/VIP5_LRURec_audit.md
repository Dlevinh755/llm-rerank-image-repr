# Audit of the VIP5 and LRURec rows of Table 5 (Beauty, random49, seed 42)

- **Compute:** CPU only, nothing retrained.
- **Inputs:** the H100 outputs from the private HF repo `Levinh755/llm-rerank-image-repr-artifacts`.
- **Code:** the outputs were produced by commit `db3f3db` (branch `claude/gpu-session-2026-12-18`, restored from
  `outputs/code_backup/`). The baseline, candidate, metric and LRURec code in that commit is identical to `main`.
  `env.json` marks the GPU tree as dirty, but nothing in the audit below depends on the uncommitted part.
- **Script:** `scripts/check_vip5_lrurec.py` → `audit.json` (all numbers below come from it).

## Summary

| Question | Answer |
|---|---|
| VIP5 = Popularity because of a bug? | **No bug found.** The two agree only at R@10: 1,075 vs 1,077 hits of 3,773, only 526 hits in common, same per-user rank for 3% of users. R@1 0.027 vs 0.042, R@20 0.506 vs 0.488. VIP5 is weak by design: its prompt has no user history, so it mainly learns item priors. |
| LRURec 0.746 > every LLM: leakage? | **No leakage found.** Same splits, same 50 candidates, same rank and metric code. Trained on train items only; val used only for early stopping. The LRU stack is causal. Re-scoring on CPU reproduces every H100 rank. |
| Rerun needed? | **None for correctness.** An optional VIP5 variant with history in the prompt is described below (≈15–30 min on a GPU). |

## VIP5

Checks, with the bug each one rules out:

| Check | Result |
|---|---|
| Model loads pretrained weights | `check_vip5_cpu.log`: T5-base loaded with no missing or unexpected keys. Only the 3 new VIP5 modules (visual / whole-word / category embeddings) are freshly initialised. Spot-checked tensors equal the pretrained ones. |
| The model learns | Fixed-batch loss 6.04 → 0.07. Training loss 1.09 → 0.96. Validation R@10 = 0.309 at epoch 1, then 0.287 and 0.294. Early stopping restored the epoch-1 weights. |
| Images are used per candidate | Perturbing candidate 7's CLIP feature changes the encoder at its own placeholders 3× more than at candidate 0's (0.174 vs 0.054). |
| Scores constant / NaN → default order | 0 NaN, 0 constant rows, 49.3 distinct values per user (of 50). |
| Wrong candidates / targets / item ids | The ranking file has exactly the users, candidates, target and target position of `test_random49.jsonl`. Prompt and label use the same `item_<id>`. The CLIP table is asserted to follow item-id order. |
| Metric | Same `rank_of_target` / `metrics_from_ranks` as all methods. Ties affect only 2.8% of users, and R@10 stays in [0.2847, 0.2849] under any tie-breaking. |

Recomputing ranks from the stored scores differs for 44 users. All 44 are ties created by rounding scores to
5 decimals in `rankings.jsonl`. The reported metrics were computed from the unrounded scores and are correct.

Why VIP5 lands at the popularity level:

- **No history in the prompt.** The VIP5 "direct recommendation" prompt is
  `Which item of the following to recommend for user_<id> ? item_a <img> <img>, …`. A user is identified only by
  the string `user_<id>`. Each user has on average ~10 training interactions, which is too few to learn a
  per-user representation from a sub-word id.
- **What the model learns instead is an item prior.**
  - Item identity alone explains 64% of the variance of VIP5's scores.
  - The median per-user Spearman correlation between VIP5 scores and training popularity is 0.37. For LRURec it
    is 0.01, and for the LLMs 0.05–0.09.
- **More training does not help.** Validation recall falls after the first epoch, as expected when the model
  memorises item-id strings.
- **Popularity on random negatives.** Random negatives are mostly unpopular items, so any popularity-like
  scorer reaches ≈0.28–0.29 R@10 (random: 0.20).

The exact R@10 tie is therefore a coincidence between two different scorers of similar strength.

**Optional rerun (not a fix).** VIP5 also defines sequential templates that list the user's past items. Adding
the last 5 history items (as in the LLM prompt) is a small change in `baselines/vip5/data.py` plus a GPU run
of ≈11 min of training plus scoring (`efficiency.json`: 670 s training). Do this only if a reviewer asks for a
stronger VIP5. Otherwise state the protocol in the paper (text below).

## LRURec

| Check | Result |
|---|---|
| Test item in train or val of the same user | 0 users |
| Negatives the user interacted with | 0 |
| Target appears exactly once among the 50 candidates | yes, for all 3,773 users |
| Candidate position carries signal | no: target position is uniform (mean 24.7) and LRURec has no ties |
| Same 50 candidates and targets as the LLM runs | yes, for all 16 Table 5 / E1 runs |
| Training data | `fit` uses train sequences only (33,431 next-item targets). Val is used only for early stopping (best epoch 50). The LLM training file has one example per user, built from train items only (0 contain the val or test item). |
| History at test time | train+val, the same items the LLM prompt is built from (the LLM uses the last 5) |
| Causal model (no look-ahead) | Changing positions after *t* leaves the outputs at ≤ *t* unchanged (max diff 0.0). |
| Re-score on CPU from the saved model | 100% of ranks identical to the H100 file. R@10 0.7456, NDCG@10 0.5303. |
| Same metric | Same `rank_of_target` (stable sort) and `metrics_from_ranks` |
| Candidates taken from LRURec itself? | **No.** Table 5 uses `random49` (uniform random negatives, built independently with a per-user seed). LRURec's own top-50 is used only in E5 (`lrurec50`), where LRURec is not reported as a baseline. |

LRURec does not need more history than the LLMs. Re-scored from only the last 5 items (exactly what the LLM
prompt shows), it gets R@10 0.7464 and NDCG@10 0.5308, essentially unchanged. The gap is not explained by LRURec
seeing longer histories.

**Gap to the LLMs** (paired bootstrap over the same 3,773 users, 10k resamples):

| LRURec minus | ΔR@10 [95% CI] | ΔNDCG@10 [95% CI] |
|---|---|---|
| Qwen3-4B Text | +0.029 [0.013, 0.046] | +0.064 [0.051, 0.077] |
| Qwen3-4B CAP | +0.030 [0.014, 0.046] | +0.063 [0.050, 0.076] |
| Qwen3-4B VD | +0.035 [0.019, 0.051] | +0.066 [0.054, 0.079] |
| Qwen3-1.7B Text | +0.112 [0.095, 0.130] | +0.116 [0.102, 0.129] |
| Qwen3-0.6B Text | +0.215 [0.197, 0.234] | +0.175 [0.162, 0.190] |

**Ties in the LLM scores.**
- LLM scores have many exact ties (about 25 distinct values per 50 candidates), because the per-letter log
  probabilities are coarse in bf16. 43–57% of users have the target tied with another candidate.
- Ties are broken by candidate position. Since the target's position is random, this is unbiased in
  expectation: random tie-breaking gives 4B Text R@10 0.7158 vs 0.7161 reported.
- Even if every tie were broken in the LLM's favour (4B Text 0.729), LRURec (0.746) stays ahead.
- **Worth one sentence in the paper:** the tie bounds are ±0.012 R@10 for 4B and up to ±0.02 for 0.6B, which is
  the same order as the Text/CAP/VD differences in the main table. All bounds are in `audit.json`, section C.

Why LRURec is strong here:
- It is a sequential ID model trained on every next-item position of every user. It learns co-purchase
  patterns that item text does not carry.
- Random negatives are easy. LRURec's full-catalogue R@10 is 0.25 on validation; restricted to 49 random
  negatives, that becomes 0.75.
- The LLM rerankers are fine-tuned on one example per user and see only item text.

This is a known pattern: strong ID-based sequential models beat text-only LLM rerankers on random-negative
protocols.

## Text for the paper

> **Baselines.** All baselines are evaluated on exactly the same 50 candidates per user as the LLM rerankers
> (target plus 49 random items the user never interacted with), with the same leave-one-out split, history
> (train and validation items) and metric code. LRURec is trained on the training items only, with the
> validation item used for early stopping. VIP5 follows the original direct-recommendation template, in which a
> user is represented only by an identifier and no interaction history is given. Under this template VIP5
> mainly learns an item prior (item identity explains 64% of its score variance), and its accuracy is close to
> that of Popularity (Recall@10 0.285 for both, with different per-user rankings). LRURec, a sequential
> ID-based model trained on every next-item transition, is the strongest method on this protocol (Recall@10
> 0.746 vs 0.716 for Qwen3-4B with text; paired bootstrap difference +0.029, 95% CI [0.013, 0.046]). It keeps
> this advantage when restricted to the same five most recent items shown to the LLM (Recall@10 0.746).
> Collaborative ID signals therefore remain stronger than item content on this benchmark. The question we
> study is whether image-derived text adds to item text *within* an LLM reranker, not whether LLM rerankers
> beat ID-based recommenders.

## Reply to the reviewer

> *On VIP5 matching Popularity.* We checked the VIP5 run for implementation errors: weight loading, constant or
> invalid scores, candidate and item-id alignment, and tie handling. We found none. The two methods have the
> same Recall@10 by coincidence (1,075 vs 1,077 hits out of 3,773 users) but rank differently: identical rank
> for 3% of users, R@1 0.027 vs 0.042, R@20 0.506 vs 0.488. VIP5's direct-recommendation template gives the
> model only a user identifier and no history. As a result it largely learns item priors: item identity
> explains 64% of its score variance, and its scores correlate with item popularity (median per-user Spearman
> 0.37). We now state this protocol explicitly.
>
> *On LRURec outperforming the LLM rerankers.* We verified that there is no leakage:
> - no test item appears in a user's training or validation data;
> - LRURec is trained on training items only and is causal;
> - it is scored on the same 50 random candidates with the same metric code (re-scoring from the saved model
>   reproduces every rank);
> - its candidates are not drawn from LRURec itself.
>
> LRURec's advantage persists when it sees only the five most recent items given to the LLM. We report the
> difference with a paired bootstrap CI and discuss it as evidence that collaborative signals remain strong on
> random-negative protocols. This does not affect our main comparison, which is between item representations
> within the same LLM reranker.
