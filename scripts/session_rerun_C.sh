#!/bin/bash
# Rerun, machine C: Beauty 1.7B Text (decides the 1.7B ceiling), CAP, VD, E5 with the selected adapters, then Sports 0.6B Text, CAP.
# Ceiling raised to 4 -> all three modes are trained from scratch with ONE schedule over 4 epochs (Text again), tag rerun_ep4.
# Usage: bash scripts/session_rerun_C.sh   (after `hf auth login` and a stored GitHub credential). See rerun_lib.sh.
M=C; DATASETS="beauty sports"
source "$(dirname "$0")/rerun_lib.sh"
start_queue
T=outputs/beauty/1.7B_text_s42_random49_rerun
run beauty_1.7B_text $T
c=$(python scripts/rerun_gate.py ceiling17 $T 2>> "$JD/gate17.log" | tail -1)
case "$c" in
  3) x="";     say "1.7B ceiling stays 3: $(tail -1 "$JD/gate17.log")";;
  4) x="_ep4"; say "1.7B ceiling raised to 4 for all three modes: $(tail -1 "$JD/gate17.log")"
     run beauty_1.7B_text_ep4 ${T}_ep4;;
  *) fail "1.7B ceiling gate gave no decision";;
esac
for m in caption viu; do run beauty_1.7B_$m$x outputs/beauty/1.7B_${m}_s42_random49_rerun$x; done
for m in text caption viu; do run e5_beauty_1.7B_$m$x outputs/beauty/1.7B_${m}_s42_lrurec50_rerun$x; done
for m in text caption; do run sports_0.6B_$m outputs/sports/0.6B_${m}_s42_random49_rerun; done
finish "QUEUE C ALL DONE"
