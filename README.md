# llm-rerank-image-repr

Re-run of the experiments of "Revisiting Image Representations for LLM-based Recommendation
Re-ranking". Text vs. BLIP2 caption (CAP) vs. VIU (VD) item representations for a LoRA-tuned
Qwen3 re-ranker (0.6B / 1.7B / 4B), Amazon Beauty 2014 (+ Sports). One seed (42) per config.
Ported from `seqreraking4rec` @ 47bf958 (read-only; nothing is pushed there).

## Status (2026-12-18)
* Done and run: data pipeline, fixed candidates, metrics, gates **G1, G2** (CPU).
* Written but **not yet executed**: prompt/train/score/stats/bench, feature scripts, aggregate,
  LRURec candidate script. First execution is planned for the GPU session (G3-G6, pilot).
* Code review fixes (2026-12-18): VIU parser no longer rejects many-"Unknown" outputs; G3 fails on missing features and prints
  the main VD from the length rule; queue backup + live progress log; LLM runs exclusive on the GPU (`concurrent_gpu_jobs`);
  E2/E4 configs; G6 smoke trains on 1,000 users; one shared LRURec model; Table 5 = Random, Popularity, LRURec, VBPR, MMGCN
  (+ VIP5 optional), SIGMA dropped. CPU unit tests pass (`pytest`); nothing has run on a GPU.
* 2026-12-18 (later): E1-len (`prompt_tokens` in rankings + `analyze_length.py`), MGCN completed (MiniLM text features,
  30-min budget, sanity gate, in plan `baselines`), optional R3-x1/R3-x2 configs and plans.

## Re-analyses on CPU (2026-12-19)
* `results/ties/`: expected metrics under random tie-breaking (bf16 score ties), bounds, Holm-corrected tests. Use the `*_ties.tex` tables.
* `results/e5_vs_lrurec/`: E5 against LRURec's own order (the LLM re-rankers are worse), post hoc RRF.
* `results/vbpr_full/`: VBPR with item and visual bias (`run_baseline.py --method vbpr_full`), new Table 5 `*_full.tex`.
* `results/subgroups/`: post hoc subgroups (item popularity, history length); 4B beats LRURec only for tail items.

## Convergence check on the RTX 5090 (2026-12-19)
Diagnostic only: is the 1-epoch model converged? `configs/r5090/cont_*.yaml` load the H100 1-epoch adapter (Beauty, seed 42,
random49; 0.6B Text, 0.6B CAP, 4B Text), score it on validation (val item + 49 negatives, `build_val_random49`) and test, and
**train it further**: 2 extra epochs (0.6B) or 1 (4B). **This is "1 epoch, then trained further", NOT equivalent to training
2-3 epochs from scratch**: the optimizer state is new and the learning rate restarts (AdamW, lr 5e-4, 10 warmup steps, cosine to
0 over the extra epochs). The data order continues with the next permutations of seed 42. All other hyper-parameters are
unchanged. 0.6B Text and CAP then continue from their own epoch 3 to epoch 6 (`cont6_*.yaml`, `*_5090_cont6/`) with a second restart of
the same schedule. Epochs are selected on validation NDCG@10 (expected under ties); code: `convergence.py`, option `val_each_epoch`
(off by default). Runs: `outputs/beauty/*_5090_cont/`. Do not use these as main results.

## Baselines (Table 5) - rerun on the SAME fixed candidates (decision 2026-12-18)
All baselines are scored on `test_random49.jsonl` and write the same `rankings.jsonl`, so CIs and paired
tests work exactly as for the LLM runs (`scripts/run_baseline.py`, `scripts/aggregate_baselines.py`).
* Random, Popularity (train counts), LRURec (scores the 50 candidates; trained on train only, val = early stopping).
  ONE LRURec model: `build_lrurec_candidates.py` trains it, writes `test_lrurec50.jsonl` and saves `candidates/lrurec_model.pt`;
  `run_baseline.py --method lrurec` loads that file (refuses if splits/items changed), so both report the same `best_epoch`.
* VBPR, MMGCN: CLIP ViT-B/32 features (`build_features.py --clip`), BPR, Adam lr 1e-3, <=100 epochs, patience 10,
  batch 512 (old repo defaults; the paper states none). Train items only; val only for early stopping; best checkpoint deep-copied.
  Non-sequential CF models never see the val item while the LLMs see it in the prompt history: state this in the paper.
* Bugs found in the OLD baseline code (read, not run): MMGCN's `preference`/`id_embedding` were not `nn.Parameter`s
  (not registered, so not updated by the optimiser) and VBPR kept its "best" state with a shallow `state_dict().copy()`.
  Both are fixed in the rewrite, so old and new baseline numbers are expected to differ.
* NAME: Table 5 says "MGCN [35]" (Yu et al., ACM MM 2023) but the old repo implemented **MMGCN** (Wei et al., 2019).
  Code, tables and this README say "MMGCN" for it. **To do in the paper (by hand, still required even with MGCN added):**
  rename that row to MMGCN and cite Wei et al. 2019 for it.
* **MGCN** (Yu et al., ACM MM 2023; added 2026-12-18, **optional**): `src/llm_rerank/baselines/mgcn.py`.
  Source: the authors' repo github.com/demonph10/MGCN (linked from arXiv 2308.03588). That repo has **no LICENSE file**
  (README: academic research use only), so no code is copied: the model is **rewritten** from the paper and the official
  `src/models/mgcn.py` (structure, layer counts and defaults kept). Purifier gates, LightGCN behaviour view (2 layers),
  kNN-10 cosine item-item views per modality (1 layer), attention fuser + preference gates, BPR + InfoNCE (tau 0.2);
  dim 64, reg 1e-4, cl weight 0.01 (official grid 0.001/0.01/0.1, not searched).
  Features: image = CLIP ViT-B/32 (same as VBPR/MMGCN; the MGCN paper used different, 4096-d image features);
  text = `all-MiniLM-L6-v2` (384-d) on the LLM's 256-char item text (`build_features.py --text-emb` ->
  `features/text_minilm.npz`). The encoder is the one of MMRec's feature pipeline that MGCN builds on; MGCN's README does not
  name its encoder, so this is the closest documented choice, recorded in `efficiency.json` (`text_features`).
  Training: shared protocol (train items only, val for early stopping, deep-copied best checkpoint, negatives outside the
  user's set), batch 512, lr 1e-3, patience 10, **<= 200 epochs and a hard 30-minute budget** (stops and reports
  `timed_out`); it prints train time, best epoch and val Recall@10. CPU or Kaggle also work if the H100 is busy.
  Sanity gate: the lower 95% bootstrap bound of test Recall@10 must be above random (0.20); otherwise `sanity_pass=false`,
  it is treated as a bug and `aggregate_baselines.py` leaves it out of Table 5.
  Queue: part of plan `baselines`, after every core job (never next to an LLM run) and before VIP5; **deadline 2026-12-21
  23:59 Vietnam time** (`--mgcn-deadline`). Drop rule: if MGCN has no result passing the sanity gate by the end of
  2026-12-21, it is removed from Table 5 (MMGCN stays) and the reason is written here.
* Table 5: Random, Popularity, LRURec, VBPR, MMGCN, MGCN (if done by 21/12 and sane), VIP5 (if time allows), all on
  `test_random49`. **Paper notes (you edit the paper):** the old "MGCN [35]" row was MMGCN: rename it and cite Wei et al. 2019;
  keep the Yu et al. 2023 citation only if the new MGCN row is in; state why SIGMA was removed.
* **VIP5** (decided 2026-12-18: rerun; **optional**, last in the queue - `queue_runs.py` starts it only after the core jobs
  and MGCN. If the GPU time runs out it is dropped from Table 5 and the paper says why: the old VIP5 numbers come from code with
  the 5 bugs below and cannot be reused): `src/llm_rerank/baselines/vip5/` (model vendored from the old repo, i.e. from the original
  VIP5 code; adapters NOT vendored -> **full fine-tuning**), `scripts/check_vip5.py` (smoke checks, run first),
  `scripts/run_vip5.py`. Run it in its OWN virtualenv (`requirements-vip5.txt`): the vendored model targets old T5 internals and
  its compatibility with recent `transformers` is unverified.
  Bugs found in the OLD VIP5 code (read, not run), all fixed in the rewrite, so old and new VIP5 numbers are NOT comparable:
  1. only `shared` + `decoder` got pretrained T5 weights; the encoder stayed random and (adapters on) frozen;
  2. visual features were repeated `n_vis` times and then expanded again by `VisualEmbedding`, shifting later candidates'
     features onto earlier placeholders;
  3. `max_text_length=128` while a 50-candidate prompt needs ~450 tokens -> the prompt was silently truncated;
  4. ranking by beam search (<=20 returned sequences, the rest given "worst" score) -> no full ranking, R@20 meaningless;
  5. only adapter parameters were trained; the visual projector / whole-word / category embeddings stayed random and frozen.
  New design choices (the paper states none; each is a deviation to disclose): T5-base backbone (old repo: t5-small),
  trained on EVERY train interaction as a direct-task sample (1 positive + 49 negatives, resampled each epoch; same all-pairs
  recipe as VBPR/MMGCN), AdamW lr 1e-4, batch 32, early stopping on val Recall@10 (patience 2), ranking by length-normalised
  log-likelihood of `item_<id>` (full 50-way ranking), CLIP ViT-B/32 image features, 2 visual tokens per item.
* SIGMA: **dropped** (decided 2026-12-18). The old repo has no SIGMA code (its numbers cannot be reproduced) and the reported
  values are below random (Beauty R@10 0.118 < 0.20, Sports 0.038). Say in the paper that it was removed and why.

## Using the whole server (GPU/CPU) - added 2026-12-18, NOT yet run
Defaults (micro-batch 4, gradient checkpointing on, score batch 65,536 tokens, one run at a time) are conservative
guesses, not measurements. Tools, none of which changes the maths (effective batch stays 16, lr/epochs untouched):
* `scripts/pilot_tune.py --size S --mode viu`: probes micro-batch x checkpointing on the longest real prompts and scoring batch
  size, writes `outputs/tuning/<size>.json`; `scripts/run.py` applies it automatically (`--tuned none` to disable; the resolved
  values are stored in the run's `config.yaml` and `tuned.json`). Run it for the longest mode (viu) so shorter modes are safe.
* `scripts/queue_runs.py --plan e1 e5 baselines vip5 --workers 2`: skips finished runs, E5 waits for its adapter, `--dry-run` first.
  **LLM runs are exclusive** (one at a time, nothing else on the GPU) so the R7 efficiency numbers are clean; GPU baselines
  may share the GPU with each other, Random/Popularity run on a CPU lane alongside. Every run records `concurrent_gpu_jobs`
  in `efficiency.json` (1 expected for E1); `aggregate.py` warns when a run in the efficiency table has a value != 1.
  `--parallel-llm` lifts the rule (faster, efficiency then not reportable). `--backup-cmd "rclone copy {run_dir} r:bk/{run_dir}"`
  runs after every job, failed ones included (a failing backup is logged, never fatal); live log: `outputs/logs/queue_progress.log`.
* Training batches are sorted by length *inside* each effective batch (same samples, same gradient, less padding).
* `src/llm_rerank/gpumon.py`: samples GPU/CPU utilisation every 5 s into `<run>/gpu_util.csv` and per-phase means into `efficiency.json`
  (GPU numbers are for the whole GPU, so they are shared when jobs run in parallel). Low `gpu_util_mean_train` = under-used GPU.
Not done: torch.compile, flash-attn, multi-GPU, DataLoader prefetch for image/VIU generation (raise `--batch-size` of
`build_features.py` instead if VRAM is free). Expected gains are unmeasured until the pilot.

## Layout
```
configs/    one yaml per run (generated by scripts/make_configs.py)
src/llm_rerank/   data/ features/ retrieval/ baselines/ candidates prompt examples train score metrics stats bench store config
scripts/    prepare_data download_raw build_candidates build_lrurec_candidates build_features
            run_baseline aggregate_baselines import_old_features prompt_report check_labels run aggregate export_manual_check make_configs
tests/      metrics, candidates (G1/G2), prompt (G4), stats
outputs/    run directories (not committed): outputs/<dataset>/<size>_<mode>_s<seed>_<candidates>/
```

## Design decisions worth knowing
* Same item set for all modes (text + valid image). Beauty with the old filters gives exactly
  3,773 users / 2,142 items / 44,750 interactions (Table 1) **before** any image check, and every
  item has an image URL. Image download must not silently drop items: `build_features.py` aborts
  if any item has no valid image.
* Item ids are densified in sorted-asin order (the old code used `set()` order, not reproducible).
  **Features are therefore keyed by asin**, never by item id.
* Candidates (fixed once, shared by all sizes and modes): negatives are sampled from items the user
  never interacted with (train+val+test), 49 per user, seeded per (split, user); candidates are
  shuffled so the target position is uniform (checked by a chi-square test).
  Train: target = last train item, history <= 5 before it. Test: target = test item, history = last 5 of train+val.
* Prompt = old frame, no system role, user message only, `enable_thinking=False`, one builder
  (`prompt.build_prompt`) behind `examples.build_examples`, used by train and score.
  Label token is *appended as a target*, never re-tokenised with the prompt (no boundary mismatch).
* Loss only on the answer (label) token; full-vocab CE. Scoring: one forward, logits at the answer
  position restricted to the 50 label tokens, log-softmax over them, rank by log-prob.
* Missing caption/VIU raises `KeyError` (no silent fallback to text - old bug C1); prompts longer
  than 6144 tokens raise (no silent truncation - C3).
* E5 (`lrurec50`): rescoring only; reuses the adapter of the `random49` run. If the target is not
  in the LRURec top-50 it counts as a miss (`rank = -1`); Recall@50 of LRURec goes to `lrurec_info.json`.

## GPU session runbook (in order)
```powershell
pip install -r requirements.txt
huggingface-cli login                                            # you, with your own token (write access)
python scripts/hf_sync.py pull --stage all                        # NEW server only: restore everything already pushed + sha256 check
python scripts/check_labels.py                                  # G5, all 3 tokenizers
python -m pytest tests -q                                        # G1/G2/G4 + stats
python scripts/build_features.py --data data/processed/beauty --images      # needs network
python scripts/hf_sync.py push --stage images; python scripts/hf_sync.py push --stage raw; python scripts/hf_sync.py push --stage processed
python scripts/build_features.py --data data/processed/beauty --caption
python scripts/build_features.py --data data/processed/beauty --viu structured      # raw multi-line, with parse+retry
python scripts/derive_viu.py --data data/processed/beauty                          # CPU: viu_structured(.json) + _reduced + report
python scripts/build_features.py --data data/processed/beauty --viu sentence_v1     # E3 variant
python scripts/hf_sync.py push --stage features                  # captions + VIU: the most expensive artefacts, push NOW
# (import_old_features.py is optional now: only a cross-check of the old Kaggle files)
python scripts/prompt_report.py --data data/processed/beauty --viu-versions structured structured_reduced sentence_v1
#   G3: exit code 0 + 'G3: PASS' only if every mode builds (no missing file) and max tokens < 6144
#   it prints 'Main VD: <version>' and writes outputs/g3_beauty.json; then: python scripts/make_configs.py --main-viu auto
python scripts/make_configs.py --main-viu auto        # after captions exist: also writes the E2 config
python scripts/prompt_report.py --configs configs/e2_*.yaml configs/e4_*.yaml configs/beauty_0.6B_viu_random49_*.yaml   # G3 for E2/E3/E4
python scripts/run.py --config configs/smoke_beauty_0.6B_text.yaml   # G6 (+ caption, viu)
#   smoke = train on 1,000 seeded users (~63 optimizer steps at batch 16), score 200 seeded test users.
#   G6 passes when the run finishes without error AND Recall@10 >= 0.25 on the 200 users (chance = 0.20);
#   run.py prints 'G6: PASS|FAIL' and exits 1 on FAIL.
python scripts/build_lrurec_candidates.py                       # LRURec top-50 + lrurec_model.pt (before the LRURec baseline)
python scripts/build_features.py --data data/processed/beauty --clip       # CLIP for VBPR/MMGCN/MGCN
python scripts/build_features.py --data data/processed/beauty --text-emb   # all-MiniLM-L6-v2 text for MGCN
python scripts/hf_sync.py push --stage candidates; python scripts/hf_sync.py push --stage features
for m in random popularity lrurec vbpr mmgcn: python scripts/run_baseline.py --method $m   # then aggregate_baselines.py
# optional, before VIP5, only until 2026-12-21: python scripts/run_baseline.py --method mgcn
# VIP5 (separate venv with requirements-vip5.txt): python scripts/check_vip5.py && python scripts/run_vip5.py
# pilot (M3): for S in 0.6B 1.7B 4B: python scripts/pilot_tune.py --size $S --mode viu   -> s/step, VRAM, speedup vs default
#   then re-estimate hours; E1/E5/Sports/baselines can run with:
#   python scripts/queue_runs.py --plan e1 e5 baselines mgcn vip5 --workers 2 --backup-cmd "python scripts/hf_sync.py push --path {run_dir}"
#   (MGCN runs after the core jobs, before VIP5, and is dropped at 2026-12-21 23:59 +07:00; VIP5 needs --vip5-python)
# E1: for each size in 0.6B 1.7B 4B, each mode: python scripts/run.py --config configs/beauty_<size>_<mode>_random49.yaml
# E5: python scripts/run.py --config configs/beauty_1.7B_<mode>_lrurec50.yaml
# E3: python scripts/run.py --config configs/beauty_0.6B_viu_random49_sentence_v1.yaml (and ..._structured_reduced.yaml), then
#     python scripts/aggregate_variants.py --tags viu-sentence_v1 viu-structured_reduced
python scripts/aggregate.py --dataset beauty
python scripts/analyze_length.py --dataset beauty --candidates random49   # E1-len (R3.1): gains by prompt-length tertile x size
python scripts/analyze_length.py --dataset sports --candidates random49   # Sports: 0.6B only, tertiles only
python scripts/hf_sync.py push --stage all; python scripts/hf_sync.py status     # BEFORE deleting the instance
```
Delete the Vast.ai instance only after the final `push --stage all` and `status` show everything OK.

## Optional R3 experiments (lowest priority: only with money and time left)
Configs are generated by `make_configs.py` with the prefix `opt_` (never matched by the e1/e2/e3/e4 globs) and run only
when asked for: `queue_runs.py --plan r3x1` / `--plan r3x2` (the queue first prints the GPU-hour estimate from the pilot).
Order: E1, E5, Sports, main E2/E3/E4, baselines, MGCN, then **r3x1**, then **r3x2**, VIP5 always last.
* **R3-x1** (~1 h): the E4 "fields" format in text and caption mode, 0.6B (`opt_e4_beauty_0.6B_{text,caption}_random49_fields`,
  tags `text-fields` / `caption-fields`; the viu one is E4). In text mode "fields" renders `Description: <text>`
  (inline, the E1 default, is unchanged).
* **R3-x2** (~3-4 h): E2 on 4B (`opt_e2_beauty_4B_viu_random49_len-matched`, same `image_max_chars` as the 0.6B E2) and the
  two non-main VIU variants on 4B (`opt_e3_beauty_4B_viu_random49_<v>`, same max_seq_length rule as the 0.6B E3).
* Tables: `aggregate_variants.py --preset r3x1` / `--preset r3x2` (one table per size/mode, vs the E1 run).
* If they are NOT run, the response letter and the limitations must say: the ablations of prompt structure and level of
  detail exist only for 0.6B, robustness to the prompt wording only for the viu mode; the question of length versus model
  size is answered by E1-len.

## E1-len (R3.1, no GPU)
`run.py` writes `prompt_tokens` for every user in `rankings.jsonl` (runs without it are recomputed on CPU with the tokenizer
and checked against `efficiency.json`). `scripts/analyze_length.py` (M6, after `aggregate.py`) splits users into equal
tertiles by VIU-mode prompt length (same groups for every size and mode, token counts asserted identical across sizes),
reports Recall@10/NDCG@10 per tertile with bootstrap CIs, CAP-Text and VD-Text gains (paired bootstrap + Wilcoxon) and the
interaction gain(long) - gain(short) per size. Output `outputs/tables/length_<ds>_<cand>.{tex,csv,png}`. It is a descriptive
analysis (1 seed, ~1,250 users per tertile), not an intervention on length.

## Long-term storage (Hugging Face, decided 2026-12-18)
One **public** dataset repo, default `Dlevinh755/llm-rerank-image-repr-artifacts` (`--repo` / `$HF_SYNC_REPO`), mirroring
this project's paths: `data/processed/<ds>/{items,splits,stats}.json`, `candidates/` (incl. `lrurec_model.pt`), `features/`
(captions, VIU raw + derived, CLIP, `env_*.json` with the generating model's Hub revision), `images/`, `data/raw/<ds>/`,
`outputs/` (every run: config, rankings, metrics, efficiency, env, logs, LoRA adapter; tables, G3 report, tuning, queue logs).
`scripts/hf_sync.py push|pull|status`; every push uploads `manifests/<name>.json` (sha256 + size) and pull/status verify it.
Not uploaded: Hub models (Qwen3, Qwen3-VL, BLIP2, T5) - their exact revisions are in `env.json` (`hf_models`) / `features/env_*.json`
so a rerun can use `revision=<hash>`. CLIP (open_clip) weights are versioned by the library version in `env.json`.
Caveat accepted by the user: the public repo includes Amazon product images, raw review data and item text, which are
not ours to redistribute; Hugging Face may take them down on a complaint. Keep a second copy of `images/` and `data/raw/`.

## R7(e) / R7(h) (E8 and qualitative examples, CPU only, 2026-12-19)
Inputs come from the H100 session via the private HF repo `Levinh755/llm-rerank-image-repr-artifacts`
(`--repo` or `$HF_SYNC_REPO`). Results and paper/response text are in `results/r7/`:
- `R7e_caption_viu_errors.md`: error audit of CAP / VIU / VD on 100 random Beauty items (seed 42); tables
  `r7e_table.tex`, per-item ratings `r7e_annotations.csv`. The ratings were made by an LLM assistant; a
  human spot check is still needed before the paper describes them as an author's annotation.
  Scripts: `export_manual_check.py` -> `e8_sheet.py` -> `e8_summarize.py`.
- `R7h_qualitative_examples.md`: 6 Beauty users chosen by a fixed rule plus seed 42 (`r7h_examples.py`),
  table `r7h_table.tex`.
- Finding: 25.7% of Beauty VD strings contain a leaked literal `- Unknown` (the claims placeholder passes the
  reduction filter). The effect is the same in all E1 runs. Not fixed, because a fix would change the VD inputs
  of finished runs.

## Baseline audit: VIP5 and LRURec (CPU only, 2026-12-19)
`scripts/check_vip5_lrurec.py` -> `results/baseline_audit/` (`audit.json`, write-up and paper/response text in
`VIP5_LRURec_audit.md`). Result: no bug in VIP5 and no leakage in LRURec, so no rerun is needed.
- VIP5's R@10 equal to Popularity's is a coincidence: the direct template has no history, so VIP5 learns mostly
  item priors.
- LRURec beats 4B Text by +0.029 R@10 (95% CI 0.013-0.046) and keeps that lead with only the last 5 history items.
- LLM scores have many bf16 ties. Ties are broken by candidate position (unbiased); the tie bounds are in `audit.json`.
- `reimplementation_vs_papers.md`: each baseline compared with its paper / official code. Deviations to state in
  the paper: VBPR without bias terms; MMGCN add/sum/2 layers; VIP5 without P5 pretraining, multitask or adapters.

## RTX 5090 session (2026-12-19/20)
Results, limits, costs and open decisions: `results/r5090/README.md`; tables: `scripts/report_5090.py`.

## VIP5 following the paper (new variant; run on the RTX 5090 on 2026-12-20)
`scripts/run_vip5_paper.py` writes `base-vip5paper_s42_random49`. Recipe, deviations and runbook (about 2 H100-hours)
are in `results/vip5_paper/README.md`. The recipe follows the official code: t5-small, frozen backbone, shared
adapters (r=8), sequential + direct multitask, the same 50 candidates, prompt chosen on validation. The old
direct-only run is kept and is now labelled "VIP5-direct (T5-base, no history)" in `aggregate_baselines.py`.
Tests (VIP5 virtualenv): `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest tests/test_vip5_paper.py`.

## Open questions (spec section 11) - status after reading the paper (PDF, 19 pp.)
1. VIU prompt: **resolved by decision (2026-12-18)** - the paper does not give it and the old structured prompt is lost, so VIU is
   regenerated with documented prompts (no reuse of the old Kaggle file): `sentence_v1` (old one-sentence prompt),
   `structured` (NEW 7-field prompt, flattened to one line), `structured_reduced` (derived on CPU).
   The main variant is fixed before E1; E3 = the other two variants, reported as an ablation, never used to pick the main one.
   **Main VD rule** (implemented in `prompt_report.py`, applied by `make_configs.py --main-viu auto`): if the longest
   `structured` prompt over train AND test is < 6144 tokens the main VD is `structured` (E3 = sentence_v1 + structured_reduced);
   otherwise the main VD is `structured_reduced` (E3 = sentence_v1 + structured). Decided from prompt length only, never from
   a test metric; prompts are never truncated - an E3 variant longer than 6144 gets a larger `train.max_seq_length` in its config.
   The text prompt is already ~3k tokens and flattened `structured` adds ~200-250 characters per item x 55 items.
2. * Training hyper-parameters: **the paper has none** (no lr, batch, LoRA, epochs, max length; only
   "Kaggle, Tesla P100 16 GB, Python 3.10"). Defaults = old repo: lr 5e-4, batch 16, cosine, warmup 10,
   weight decay 0.1, LoRA r8/alpha16/dropout .05 on q,k,v,o, 1 epoch. Note the old runs were 4-bit/fp16 on a P100;
   the rerun is bf16 LoRA on an H100, so absolute numbers can move. State this in the revised paper.
3. Repo name: `llm-rerank-image-repr` (decided 2026-12-18). Remote: github.com/Dlevinh755/llm-rerank-image-repr (pushed 2026-12-18); visibility is the owner's choice (suggested: private until acceptance).
4. Table 5 baselines: **decided to rerun them on the new candidates** (code written for Random, Popularity, LRURec, VBPR, MMGCN).
   MGCN (Yu 2023): added as an optional row, before VIP5, dropped if not done by 2026-12-21. VIP5: rerun, optional, last in
   the queue (see Baselines). SIGMA: dropped (no code, old numbers below random).
5. E2/E4 (defined 2026-12-18 from the code review; confirm they match what the reviewers asked):
   E2 (R3, prompt length) = 0.6B, main VD cut at a word boundary to `image_max_chars` = mean BLIP2 caption length in characters
   (computed by `make_configs.py` once `blip2_caption.json` exists; config `e2_beauty_0.6B_viu_random49_len-matched`, tag
   `viu-len-matched`). E4 (item format) = 0.6B, main VD, `item_format: fields` (`e4_..._fields`, tag `viu-fields`).
   Both are compared with the E1 0.6B viu run: `aggregate_variants.py --preset e2|e4` (E3: `--preset e3`).
6. Sports: paper Table 1 gives 6,077 items / 10,217 users / 98,210 interactions (6-core, same filters assumed); a G1-style
   check is in `tests/test_candidates.py` (skipped until Sports is built). Raw files: `scripts/download_raw.py --dataset sports`.
7. `requirements.txt` has version floors only; pin exact versions after the first GPU session.
