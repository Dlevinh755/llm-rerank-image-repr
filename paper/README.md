# Paper scripts

Scripts that produce the figures, tables and statistics of the revised manuscript
"Revisiting Image Representations for LLM-based Recommendation Re-ranking" from the rerun results
in `results/rerun/` (CPU only; nothing here trains or scores a model).

| Script | Output (under `paper/`) |
|---|---|
| `scripts/fetch_artifacts.py --dest artifacts` | downloads the per-user rankings and processed data (see below) |
| `scripts/make_figures.py --results results` | `assets/fig_scale_beauty.*`, `assets/fig_delta_cap_text.*`, `generated/tables.tex`, `generated/numbers.csv` |
| `scripts/stats_rerun.py --repo . --outputs artifacts/outputs` | `generated/stats_rerun.csv` (paired bootstrap, Wilcoxon, Holm) |
| `scripts/caption_gain_analysis.py --repo . --outputs artifacts/outputs --data artifacts/data/processed` | `generated/caption_gain_*.csv`, `assets/fig_caption_gain.*` |
| `scripts/qualitative_examples.py --outputs artifacts/outputs --data artifacts/data/processed` | `generated/qualitative_examples.tex`, `generated/qualitative_examples.csv` (Table B1) |
| `scripts/make_baseline_figure.py` | `assets/fig_baselines.*` (Figure 4), from the Table 10 values in `data/table10_baselines.csv` |
| `scripts/make_pipeline_figure.py` | `assets/pipeline_recommend_v2.*` (Figure 1) |

Run them from the repository root. `make_figures.py` only needs `results/` in this repository.
The paired tests, the caption analysis and the qualitative examples need the per-user `rankings.jsonl` of each run and the processed data,
which are stored in the Hugging Face dataset
[`Levinh755/llm-rerank-image-repr-artifacts`](https://huggingface.co/datasets/Levinh755/llm-rerank-image-repr-artifacts);
`fetch_artifacts.py` downloads exactly those files (about 60 MB) with `huggingface_hub`.
