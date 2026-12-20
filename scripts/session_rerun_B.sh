#!/bin/bash
# Rerun, machine B: Beauty 4B Text, CAP, VD, then VIP5 (paper recipe) with shuffled item ids.
# Usage: bash scripts/session_rerun_B.sh   (after `hf auth login` and a stored GitHub credential). See rerun_lib.sh.
M=B; DATASETS="beauty"
source "$(dirname "$0")/rerun_lib.sh"
VPY=$PWD/.venv_vip5/bin/python
extra_setup() {                                                 # own environment (transformers 4.45.2), torch shared with the main one
  if ! "$VPY" -c "import torch, transformers, sentencepiece" 2> /dev/null; then
    python -m venv .venv_vip5 || die "venv for VIP5"
    python -c "import site; print(site.getsitepackages()[0])" > "$(echo .venv_vip5/lib/python3*/site-packages)/main_env.pth"
    "$VPY" -m pip install -q "transformers==4.45.2" "huggingface_hub==0.36.2" sentencepiece protobuf || die "pip install for VIP5"
  fi
  "$VPY" -c "import torch, transformers as t; assert t.__version__ == '4.45.2' and torch.cuda.is_available(); from transformers import T5TokenizerFast as T; T.from_pretrained('t5-small')" || die "VIP5 environment"
}
start_queue
for m in text caption viu; do run beauty_4B_$m outputs/beauty/4B_${m}_s42_random49_rerun; done
job vip5_shuffle_ids outputs/beauty/base-vip5paper_s42_random49_rerun-shuffle-ids "$VPY" scripts/run_vip5_paper.py \
  --data data/processed/beauty --patience 3 --shuffle-ids --tag rerun-shuffle-ids
finish "QUEUE B ALL DONE"
