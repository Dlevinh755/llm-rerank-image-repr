#!/bin/bash
# RTX 5090 overnight queue (replaces session_5090_q3.sh; same jobs, same order). The user is asleep: a job that fails or exceeds
# its time limit is CANCELLED and the queue goes on (the reason goes to the report); nothing is fixed or re-run with other
# settings. Seeds 43/44 and B4 are not run. Status: outputs/logs_5090/q2_progress.log
# Failsafe: if nobody creates outputs/logs_5090/agent_awake within 60 min after the end, push the logs and STOP (not destroy) the instance.
cd "$(dirname "$0")/.." || exit 1
LD=outputs/logs_5090; L=$LD/q2_progress.log; P=outputs/pilot_5090; D=data/processed/sports
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
job() { n=$1; lim=$2; p=$3; shift 3; say "start $n"
  python scripts/run_logged.py --name "$n" --push $p -- timeout $lim "$@"; rc=$?; say "end $n rc=$rc"
  [ $rc -eq 0 ] || say "CANCELLED $n rc=$rc (124 = over the time limit $lim, 90 = run ok but HF push failed)"; return $rc; }
T06=$P/0.6B_beauty_viu_structured/tuning/0.6B.json; T4=$P/4B_beauty_viu_structured/tuning/4B.json
n=cont6_beauty_0.6B_text       # started by session_5090_q3.sh
while pgrep -f "run_logged.py --name $n " > /dev/null; do sleep 5; done
grep -q "\"name\": \"$n\".*\"rc\": 0" $LD/runs.jsonl && say "end $n rc=0" || say "CANCELLED $n: did not finish with rc=0"
job cont6_beauty_0.6B_caption 2h outputs/beauty/0.6B_caption_s42_random49_5090_cont6 python scripts/run.py --config configs/r5090/cont6_beauty_0.6B_caption.yaml --tuned $T06
job cont_beauty_4B_text 150m outputs/beauty/4B_text_s42_random49_5090_cont python scripts/run.py --config configs/r5090/cont_beauty_4B_text.yaml --tuned $T4
say "CONVERGENCE DONE"
if python -c "import sys; sys.path.insert(0,'scripts'); import hf_sync as h; sys.exit(h.check(['$D/features/**','$D/candidates/**','$D/items.json','$D/splits.json']))" >> $L 2>&1; then
  lr=0; job b3_sports_lrurec_fit 30m "$D/candidates/lrurec_model.pt $D/candidates/lrurec_info.json $D/candidates/test_lrurec50.jsonl" python scripts/build_lrurec_candidates.py --data $D || lr=1
  for m in random popularity lrurec vbpr vbpr_full mmgcn mgcn; do
    [ $m = lrurec ] && [ $lr = 1 ] && [ ! -f $D/candidates/lrurec_model.pt ] && { say "CANCELLED b3_sports_lrurec: no LRURec model"; continue; }
    job b3_sports_$m 40m outputs/sports/base-${m}_s42_random49_5090 python scripts/run_baseline.py --method $m --data $D --tag 5090
  done
else say "CANCELLED Sports baselines: files missing or corrupted"; fi
job b3_beauty_vip5paper 3h outputs/beauty/base-vip5paper_s42_random49_5090 /venv/vip5/bin/python scripts/run_vip5_paper.py --data data/processed/beauty --tag 5090 --patience 3
say "Q2 ALL DONE"
for i in $(seq 60); do [ -f $LD/agent_awake ] && exit 0; sleep 60; done
say "FAILSAFE: no report session, pushing logs and stopping the instance"
python scripts/hf_sync.py push --path $LD >> $L 2>&1
vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" > /dev/null 2>&1
