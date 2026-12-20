#!/bin/bash
# Rerun, machine A: Sports 4B CAP, then E2-E4 (0.6B VD) once machine D has declared the 0.6B ceiling valid.
# Usage: bash scripts/session_rerun_A.sh   (after `hf auth login` and a stored GitHub credential). See rerun_lib.sh.
M=A; DATASETS="beauty sports"
source "$(dirname "$0")/rerun_lib.sh"
start_queue
B=outputs/beauty/0.6B_viu_s42_random49_rerun
run sports_4B_caption outputs/sports/4B_caption_s42_random49_rerun
while :; do                                                     # gate file of D on HF, asked again every 10 minutes
  g=$(python scripts/rerun_gate.py read06 2> /dev/null); rc=$?
  say "D gate (0.6B ceiling): $g"
  [ $rc -eq 0 ] && break
  [ $rc -eq 1 ] && finish "E2-E4 not run: the 0.6B ceiling was not declared valid by D"
  [ "$(budget_left)" -gt 600 ] || budget_stop "while waiting for the gate of D"
  sleep 600
done
run e3_beauty_0.6B_viu_sentence_v1 ${B}_viu-sentence_v1
run e3_beauty_0.6B_viu_structured ${B}_viu-structured
run e2_beauty_0.6B_viu_len-matched ${B}_viu-len-matched
run e4_beauty_0.6B_viu_fields ${B}_viu-fields
finish "QUEUE A ALL DONE"
