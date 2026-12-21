# Paper scripts

Scripts that produce the figures, tables and statistics of the revised manuscript
"Revisiting Image Representations for LLM-based Recommendation Re-ranking" from the rerun results
in `results/rerun/` (CPU only; nothing here trains or scores a model).

| Script | Output (under `paper/`) |
|---|---|
| `scripts/make_figures.py --results results` | `assets/fig_scale_beauty.*`, `assets/fig_delta_cap_text.*`, `generated/tables.tex`, `generated/numbers.csv` |
| `scripts/stats_rerun.py --repo . --outputs <dir with outputs/>` | `generated/stats_rerun.csv` (paired bootstrap, Wilcoxon, Holm) |
| `scripts/caption_gain_analysis.py --repo . --outputs <dir with outputs/> --data <dir with data/processed>` | `generated/caption_gain_*.csv`, `assets/fig_caption_gain.*` |
| `scripts/make_pipeline_figure.py` | `assets/pipeline_recommend_v2.*` (Figure 1) |

Run them from the repository root. `stats_rerun.py` and `caption_gain_analysis.py` need the per-user
`rankings.jsonl` of each run (`outputs/<dataset>/<run>/rankings.jsonl`) and, for the caption analysis,
`data/processed/<dataset>/{items.json,candidates/test_random49.jsonl,features/blip2_caption.json}`;
these are stored in the Hugging Face dataset `Levinh755/llm-rerank-image-repr-artifacts`.
