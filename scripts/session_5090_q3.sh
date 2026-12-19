#!/bin/bash
# RTX 5090 queue (replaces session_5090_q2.sh): 0.6B CAP epochs 1-3 (running) -> 0.6B Text/CAP epochs 4-6 -> 4B Text +1 epoch -> Sports baselines -> VIP5 -> stop. Seeds 43/44 wait for the user's decision on the number of epochs; B4 is not approved.
# One GPU job at a time, hf push after every job, stop at the first error. Status: outputs/logs_5090/q2_progress.log
cd "$(dirname "$0")/.." || exit 1
L=outputs/logs_5090/q2_progress.log; P=outputs/pilot_5090; D=data/processed/sports
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
job() { n=$1; p=$2; shift 2; say "start $n"
  python scripts/run_logged.py --name "$n" --push $p -- "$@"; rc=$?; say "end $n rc=$rc"
  [ $rc -eq 0 ] || { say "STOPPED at $n rc=$rc"; exit $rc; }; }
# the 0.6B CAP run (epochs 1-3) was started by session_5090_q2.sh: wait for it, then go on
n=cont_beauty_0.6B_caption
while pgrep -f "run_logged.py --name $n " > /dev/null; do sleep 5; done
grep -q "\"name\": \"$n\".*\"rc\": 0" outputs/logs_5090/runs.jsonl || { say "STOPPED: $n did not finish with rc=0"; exit 1; }
say "end $n rc=0"
for m in text caption; do      # epochs 4-6 (added by the user on 2026-12-19)
  job cont6_beauty_0.6B_$m outputs/beauty/0.6B_${m}_s42_random49_5090_cont6 python scripts/run.py --config configs/r5090/cont6_beauty_0.6B_$m.yaml --tuned $P/0.6B_beauty_viu_structured/tuning/0.6B.json
done
job cont_beauty_4B_text outputs/beauty/4B_text_s42_random49_5090_cont python scripts/run.py --config configs/r5090/cont_beauty_4B_text.yaml --tuned $P/4B_beauty_viu_structured/tuning/4B.json
say "CONVERGENCE DONE"
# Sports features are the ones pulled from HF, never regenerated: sha256 against the pushed manifests, stop if anything is off
python -c "import sys; sys.path.insert(0,'scripts'); import hf_sync as h; sys.exit(h.check(['$D/features/**','$D/candidates/**','$D/items.json','$D/splits.json']))" >> $L 2>&1 || { say "STOPPED: Sports files missing or corrupted"; exit 1; }
job b3_sports_lrurec_fit "$D/candidates/lrurec_model.pt $D/candidates/lrurec_info.json $D/candidates/test_lrurec50.jsonl" python scripts/build_lrurec_candidates.py --data $D
for m in random popularity lrurec vbpr vbpr_full mmgcn mgcn; do
  job b3_sports_$m outputs/sports/base-${m}_s42_random49_5090 python scripts/run_baseline.py --method $m --data $D --tag 5090
done
job b3_beauty_vip5paper outputs/beauty/base-vip5paper_s42_random49_5090 /venv/vip5/bin/python scripts/run_vip5_paper.py --data data/processed/beauty --tag 5090 --patience 3
say "Q2 ALL DONE"
