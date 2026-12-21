#!/bin/bash
# Sports 0.6B Text and CAP again with ceiling 5 (tag rerun_cap5), on machine A of the rerun but counted as its own queue (M=E):
# its own budget of 4 USD (expected ~2.9 USD), its own logs, results in results/rerun/E (only the rerun_cap5 runs).
# Usage: M=E bash scripts/session_rerun_cap5.sh   (after `hf auth login` and a stored GitHub credential). See rerun_lib.sh.
M=${M:-E}; DATASETS="sports"; BUDGET_USD=${BUDGET_USD:-4}
export RERUN_COLLECT="*rerun_cap5*"
source "$(dirname "$0")/rerun_lib.sh"
start_queue
run sports_0.6B_text_cap5 outputs/sports/0.6B_text_s42_random49_rerun_cap5
run sports_0.6B_caption_cap5 outputs/sports/0.6B_caption_s42_random49_rerun_cap5
finish "QUEUE $M SPORTS 0.6B CAP5 DONE"
