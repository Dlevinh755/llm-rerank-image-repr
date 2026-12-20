#!/bin/bash
# Rerun, machine D: smoke test, Beauty 0.6B Text (gate of the 0.6B ceiling, read by machine A), CAP, VD, seeds 43/44, zero-shot,
# then two of the E2-E4 variants (0.6B VD: full structured, fields).
# Usage: bash scripts/session_rerun_D.sh   (after `hf auth login` and a stored GitHub credential). See rerun_lib.sh.
M=D; DATASETS="beauty"
source "$(dirname "$0")/rerun_lib.sh"
GATED=0
on_finish() { [ $GATED = 1 ] || python scripts/rerun_gate.py status failed --note "D ended before the gate" >> "$FLOG" 2>&1; }
start_queue
O=outputs/beauty/0.6B
if [ -f "$JD/done/gate06" ]; then GATED=1; else python scripts/rerun_gate.py status running 2> /dev/null; fi
S=${O}_text_s42_random49_rerun_smoke
run smoke_beauty_0.6B_text $S
s=$(python scripts/rerun_gate.py smoke $S 2>> "$JD/gate06.log"); rc=$?; say "$s"
[ $rc -eq 0 ] || fail "smoke test"
run beauty_0.6B_text ${O}_text_s42_random49_rerun
if [ $GATED = 0 ]; then
  g=$(python scripts/rerun_gate.py gate06 ${O}_text_s42_random49_rerun 2>> "$JD/gate06.log"); rc=$?
  say "0.6B ceiling gate: $g"
  [ $rc -eq 90 ] && fail "gate file could not be pushed to HF"
  GATED=1
  [ $rc -eq 0 ] || fail "0.6B ceiling gate is not valid"
  touch "$JD/done/gate06"
fi
for m in caption viu; do run beauty_0.6B_$m ${O}_${m}_s42_random49_rerun; done
for s in 43 44; do for m in text caption; do run beauty_0.6B_${m}_s$s ${O}_${m}_s${s}_random49_rerun; done; done
for z in 0.6B 1.7B 4B; do for m in text caption; do run zeroshot_beauty_${z}_$m outputs/beauty/${z}_${m}_s42_random49_rerun_zeroshot; done; done
run e3_beauty_0.6B_viu_structured ${O}_viu_s42_random49_rerun_viu-structured
run e4_beauty_0.6B_viu_fields ${O}_viu_s42_random49_rerun_viu-fields
finish "QUEUE D ALL DONE"
