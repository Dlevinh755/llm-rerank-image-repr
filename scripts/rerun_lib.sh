# Shared part of scripts/session_rerun_{A,B,C,D}.sh (sourced; the caller sets M=A|B|C|D, then calls start_queue).
#   * first call: preflight + setup in the foreground (errors are shown, nothing is stopped), then the queue goes to the background
#   * one GPU job at a time (run_logged.py lock), HF push after every run, stop at the first error
#   * budget: BUDGET_USD (default 7) USD at 0.54 USD/h counted from the start of the script (seconds already used by an earlier attempt on this
#     machine are added); a running job is cut RESERVE_S before the limit so that the final push fits
#   * every ending (done, error, budget) runs finish(): push, git push, sha256, credentials removed, instance stopped
#   * a watchdog stops the instance at the limit even if finish() hangs
# Progress: outputs/logs_rerun/<M>_progress.log; logs of each job: outputs/logs_rerun/<M>/
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
cd "$(dirname "$SELF")/.." || exit 1
T0=$(date +%s)
command -v python > /dev/null || export PATH=/venv/main/bin:$PATH   # only when no python is found (the queue tests put stubs first)
export HF_SYNC_REPO=${HF_SYNC_REPO:-Levinh755/llm-rerank-image-repr-artifacts} TOKENIZERS_PARALLELISM=false
BRANCH=claude/rerun
BUDGET_USD=${BUDGET_USD:-7}                                     # the caller may set another limit (E: 4 USD)
BUDGET_S=$(awk -v u="$BUDGET_USD" 'BEGIN{printf "%d", u / 0.54 * 3600}')   # 7 USD: 46666 s = 12.96 h
RESERVE_S=900
LD=outputs/logs_rerun; JD=$LD/$M; L=$LD/${M}_progress.log; FLOG=$HOME/rerun_${M}_finish.log
mkdir -p "$JD/done"
FIN=0

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$L"; }
die() { say "PREFLIGHT FAILED: $*  (nothing started, machine NOT stopped)"; exit 1; }
on_finish() { :; }                                              # D overrides it

wipe_credentials() {
  rm -f "$HOME/.git-credentials"
  # `huggingface-cli` no longer works in huggingface_hub >= 1.0 (it only prints a warning), so log out through the library too
  huggingface-cli logout > /dev/null 2>&1
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN python -c "from huggingface_hub import logout; logout()" > /dev/null 2>&1
  rm -f "${HF_HOME:-$HOME/.cache/huggingface}/token" "${HF_HOME:-$HOME/.cache/huggingface}/stored_tokens"
}

stop_machine() {
  for _ in $(seq 30); do
    vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" > /dev/null 2>&1
    sleep 60
  done
}

finish() {                                                      # $1 = reason
  [ "$FIN" = 1 ] && return; FIN=1; trap - EXIT
  say "FINISH: $1"
  on_finish
  echo $(( USED0 + $(date +%s) - T0 )) > "$JD/used_seconds"
  say "machine cost so far: $(awk -v s="$(cat "$JD/used_seconds")" 'BEGIN{printf "%.2f", s / 3600 * 0.54}') USD"
  grep -h "SELECTED EPOCH = CEILING" "$L" | sort -u | sed 's/^/  ceiling: /' >> "$FLOG"
  python scripts/rerun_gate.py collect "$M" >> "$FLOG" 2>&1
  # the command output goes to $FLOG outside outputs/: a file must not change while it is uploaded
  local ok=1
  for _ in 1 2; do
    python scripts/hf_sync.py push --stage outputs --name "outputs__rerun_$M" >> "$FLOG" 2>&1 &&
      python scripts/hf_sync.py verify-remote --stage outputs --name "outputs__rerun_$M" >> "$FLOG" 2>&1 && { ok=0; break; }
  done
  [ $ok = 0 ] && say "HF push --stage outputs: OK, sha256 on the Hub verified" || say "PROBLEM: HF push or sha256 check failed (files are still on the stopped disk), see ${M}_finish.log"
  push_git && say "git push $BRANCH: OK" || say "PROBLEM: git push failed (results are on HF)"
  cp "$FLOG" "$LD/${M}_finish.log"
  python scripts/hf_sync.py push --path "$LD/${M}_finish.log" > /dev/null 2>&1
  say "removing credentials and stopping the instance"
  python scripts/hf_sync.py push --path "$L" > /dev/null 2>&1
  wipe_credentials
  stop_machine
  exit 0
}

push_git() {
  git add "results/rerun/$M" >> "$FLOG" 2>&1 || return 1
  if ! git diff --cached --quiet; then                          # author = author of the last commit (no identity stored here)
    git -c user.name="$(git log -1 --format=%an)" -c user.email="$(git log -1 --format=%ae)" \
      commit -q -m "Rerun results, machine $M" >> "$FLOG" 2>&1 || return 1
  fi
  for _ in 1 2 3 4 5; do                                        # the other machines push to the same branch
    git -c user.name="$(git log -1 --format=%an)" -c user.email="$(git log -1 --format=%ae)" \
      pull -q --rebase --autostash origin "$BRANCH" >> "$FLOG" 2>&1 &&
      git push -q origin "HEAD:$BRANCH" >> "$FLOG" 2>&1 && return 0
    sleep 20
  done
  return 1
}

fail() { finish "STOPPED at the first error: $*"; }
budget_left() { echo $(( DEADLINE - $(date +%s) )); }
budget_stop() { finish "STOPPED: budget of $BUDGET_USD USD reached ($*)"; }

# job NAME RUN_DIR command...   (runs, pushes RUN_DIR, logs the selected epoch; returns only on success)
job() {
  local n=$1 out=$2 left rc; shift 2
  [ -f "$JD/done/$n" ] && { say "skip $n (already done)"; return 0; }
  [ -e "$out" ] && mv "$out" "${out}_partial_$(date +%s)"       # left by an interrupted attempt: kept, never reused
  left=$(budget_left); [ "$left" -gt 60 ] || budget_stop "before $n"
  say "start $n"
  python scripts/run_logged.py --name "$n" --log-dir "$JD" --push "$out" -- timeout -k 60 "$left" "$@"; rc=$?
  if [ $rc -eq 90 ]; then                                       # the run is fine, the HF push failed: try the push again
    for _ in 1 2 3; do sleep 60; python scripts/hf_sync.py push --path "$out" && { rc=0; break; }; done
  fi
  if [ $rc -ne 0 ]; then
    [ "$(budget_left)" -le 0 ] && budget_stop "during $n"
    fail "$n rc=$rc (log: $JD/$n.log)"
  fi
  touch "$JD/done/$n"
  say "end $n: $(python scripts/rerun_gate.py summary "$out" 2>&1 | tail -1)"
  python scripts/hf_sync.py push --path "$L" > /dev/null 2>&1
}

run() { job "$1" "$2" python scripts/run.py --config "configs/rerun/$1.yaml" --tuned none; }     # CONFIG_NAME RUN_DIR

preflight() {
  [ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "not on branch $BRANCH"
  python -c "import torch; n = torch.cuda.get_device_name(0); print(n, torch.__version__); assert '5090' in n, n" || die "needs torch with an RTX 5090"
  python -m pip install -q -r requirements-rerun.txt || die "pip install"
  command -v vastai > /dev/null || python -m pip install -q vastai || die "vastai CLI"
  for v in CONTAINER_ID CONTAINER_API_KEY; do                   # an ssh shell does not always inherit them
    [ -n "${!v:-}" ] || export "$v=$(tr '\0' '\n' < /proc/1/environ 2> /dev/null | sed -n "s/^$v=//p")"
    [ -n "${!v:-}" ] || die "$v is not set: the machine could not stop itself"
  done
  git push -q --dry-run origin "HEAD:$BRANCH" || die "no GitHub write access (git credential store, then push once)"
  for d in $DATASETS; do for s in processed candidates features; do
    python scripts/hf_sync.py pull --stage $s --dataset $d > "$JD/pull_${d}_$s.log" 2>&1 || { tail -5 "$JD/pull_${d}_$s.log"; die "HF pull / sha256 of $d $s (hf auth login?)"; }
  done; done
  python -c "
import json, sys
for d in sys.argv[1:]:
    for n in ('structured', 'structured_reduced'):
        v = json.load(open(f'data/processed/{d}/features/viu_{n}.json', encoding='utf-8'))
        assert not [k for k in v if '- unknown' in v[k].lower()], f'{d} {n}: old VD features with a - Unknown claim'" $DATASETS || die "features are not the rebuilt ones"
  say "preflight OK on machine $M, commit $(git rev-parse --short HEAD)"
  python scripts/hf_sync.py push --path "$L" > /dev/null 2>&1 || die "no HF write access"
}

start_queue() {
  if [ -z "${RERUN_T0:-}" ]; then
    preflight; extra_setup
    RERUN_T0=$T0 setsid nohup bash "$SELF" >> "$HOME/rerun_$M.out" 2>&1 < /dev/null &
    echo "queue $M runs in the background; progress: tail -f $PWD/$L"
    exit 0
  fi
  T0=$RERUN_T0
  USED0=$(cat "$JD/used_seconds" 2> /dev/null || echo 0)
  LIMIT=$(( T0 + BUDGET_S - USED0 )); DEADLINE=$(( LIMIT - RESERVE_S ))
  trap 'finish "STOPPED: the queue script ended unexpectedly"' EXIT
  trap 'say "interrupted by hand: machine NOT stopped now; the watchdog still stops it at the budget limit"; trap - EXIT; exit 130' INT TERM
  [ -f "$JD/watchdog.pid" ] && kill "$(cat "$JD/watchdog.pid")" 2> /dev/null
  ( trap - EXIT INT TERM; s=$(( LIMIT - $(date +%s) )); [ $s -gt 0 ] && sleep $s; say "WATCHDOG: $BUDGET_USD USD reached, stopping the instance"; wipe_credentials; stop_machine ) &
  echo $! > "$JD/watchdog.pid"
  say "queue $M started; job deadline $(date -u -d "@$DEADLINE" +%FT%TZ), hard stop $(date -u -d "@$LIMIT" +%FT%TZ)"
}
extra_setup() { :; }                                            # B overrides it (VIP5 environment)
