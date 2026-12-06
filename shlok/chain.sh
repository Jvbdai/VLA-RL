#!/usr/bin/env bash
# Overnight chain: wait for the staged retrain + validation (tmux vlarl-retrain) to finish, then apply the
# pre-registered gate (valsummary.py). GATE PASSED -> launch the held-out matrix (study_staged.sh) in tmux
# vlarl-staged. Anything else (FAILED, incomplete, crash) -> do nothing to the held-out seeds.
set -uo pipefail
P=$HOME/vla-rl-dishwasher
log() { echo "- $(date '+%F %T') $*" >> "$P/RUNLOG.md"; }
log "chain: waiting for vlarl-retrain"
while tmux has-session -t vlarl-retrain 2>/dev/null; do sleep 60; done
source "$P/env.sh" >/dev/null 2>&1
python "$P/valsummary.py" > "$P/runs/dw-val-summary.md" 2>&1
if grep -q "^GATE PASSED" "$P/runs/dw-val-summary.md"; then
    log "chain: gate PASSED -> launching study_staged.sh in tmux vlarl-staged"
    TMUX= tmux new-session -d -s vlarl-staged "bash $P/study_staged.sh 2 >> $P/runs/study-staged.log 2>&1"
else
    log "chain: gate did NOT pass (runs/dw-val-summary.md); held-out seeds not touched"
fi
