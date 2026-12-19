#!/bin/bash
# Convergence check (val_each_epoch), Beauty random49, seed 42. Starts only after B3 finished without error.
# Usage: HF_SYNC_REPO=... bash scripts/session_5090_conv.sh   (status: outputs/logs_5090/conv_progress.log)
cd "$(dirname "$0")/.." || exit 1
L=outputs/logs_5090/conv_progress.log
tail -1 outputs/logs_5090/b3_progress.log | grep -q 'B3 ALL DONE' || { echo "STOPPED: B3 not finished" >> $L; exit 1; }
P=outputs/pilot_5090
job() { n=$1; c=$2; t=$3; o=$4; echo "$(date -u +%FT%TZ) start $n" >> $L
  python scripts/run_logged.py --name "$n" --push "$o" -- python scripts/run.py --config "$c" --tuned "$t"; rc=$?
  echo "$(date -u +%FT%TZ) end $n rc=$rc" >> $L; [ $rc -eq 0 ] || { echo "STOPPED at $n rc=$rc" >> $L; exit $rc; }; }
for m in text caption; do
  job conv_beauty_0.6B_$m configs/r5090/conv_beauty_0.6B_$m.yaml $P/0.6B_beauty_viu_structured/tuning/0.6B.json outputs/beauty/0.6B_${m}_s42_random49_5090_conv
done
job conv_beauty_4B_text configs/r5090/conv_beauty_4B_text.yaml $P/4B_beauty_viu_structured/tuning/4B.json outputs/beauty/4B_text_s42_random49_5090_conv
echo "$(date -u +%FT%TZ) CONV ALL DONE" >> $L
