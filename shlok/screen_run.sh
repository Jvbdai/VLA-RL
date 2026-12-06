#!/usr/bin/env bash
# Candidate-task competence screen: frozen SmolVLA on validation seeds 300000-300009, 4 tasks at a time.
set -uo pipefail
source "$HOME/vla-rl-dishwasher/env.sh" >/dev/null 2>&1
S=$P/runs/screen5
mkdir -p "$S"
echo "- $(date '+%F %T') [screen5] start: frozen SmolVLA, 5 candidate tasks x seeds 300000-300009 (validation range)" >> "$P/RUNLOG.md"
SEEDS=$(seq 300000 300009 | tr '\n' ' ')
printf '%s\n' CloseToasterOvenDoor TurnOnMicrowave TurnOnSinkFaucet TurnOffStove TurnOnElectricKettle |
    xargs -P 4 -I{} bash -c "python $P/screen_tasks.py {} $S/{}.jsonl $SEEDS > $S/{}.log 2>&1 || echo FAILED >> $S/{}.log"
echo "- $(date '+%F %T') [screen5] end" >> "$P/RUNLOG.md"
