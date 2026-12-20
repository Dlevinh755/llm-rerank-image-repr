#!/bin/bash
# Rerun, machine C: Beauty 1.7B Text, CAP, VD (4 epochs), E5 with the selected adapters, then Sports 0.6B Text, CAP.
# Usage: bash scripts/session_rerun_C.sh   (after `hf auth login` and a stored GitHub credential). See rerun_lib.sh.
M=C; DATASETS="beauty sports"
source "$(dirname "$0")/rerun_lib.sh"
start_queue
for m in text caption viu; do run beauty_1.7B_$m outputs/beauty/1.7B_${m}_s42_random49_rerun; done
for m in text caption viu; do run e5_beauty_1.7B_$m outputs/beauty/1.7B_${m}_s42_lrurec50_rerun; done
for m in text caption; do run sports_0.6B_$m outputs/sports/0.6B_${m}_s42_random49_rerun; done
finish "QUEUE C ALL DONE"
