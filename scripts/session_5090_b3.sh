#!/bin/bash
# B3 of the RTX 5090 session: one GPU job at a time, hf push after every job, stop at the first error.
# Usage: HF_SYNC_REPO=... bash scripts/session_5090_b3.sh   (status: outputs/logs_5090/b3_progress.log)
cd "$(dirname "$0")/.." || exit 1
L=outputs/logs_5090/b3_progress.log
T=outputs/pilot_5090/0.6B_beauty_viu_structured/tuning/0.6B.json
job() { n=$1; p=$2; shift 2; echo "$(date -u +%FT%TZ) start $n" >> $L
  python scripts/run_logged.py --name "$n" --push $p -- "$@"; rc=$?; echo "$(date -u +%FT%TZ) end $n rc=$rc" >> $L
  [ $rc -eq 0 ] || { echo "STOPPED at $n rc=$rc" >> $L; exit $rc; }; }
for s in 42 43 44; do for m in text caption viu; do
  job b3_beauty_0.6B_${m}_s$s outputs/beauty/0.6B_${m}_s${s}_random49_5090 python scripts/run.py --config configs/r5090/b3_beauty_0.6B_${m}_s$s.yaml --tuned $T
done; done
D=data/processed/sports
job b3_sports_lrurec_fit "$D/candidates/lrurec_model.pt $D/candidates/lrurec_info.json $D/candidates/test_lrurec50.jsonl" python scripts/build_lrurec_candidates.py --data $D
for m in random popularity lrurec vbpr vbpr_full mmgcn mgcn; do
  job b3_sports_$m outputs/sports/base-${m}_s42_random49_5090 python scripts/run_baseline.py --method $m --data $D --tag 5090
done
job b3_beauty_vip5paper outputs/beauty/base-vip5paper_s42_random49_5090 /venv/vip5/bin/python scripts/run_vip5_paper.py --data data/processed/beauty --tag 5090
echo "$(date -u +%FT%TZ) B3 ALL DONE" >> $L
