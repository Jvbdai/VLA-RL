#!/usr/bin/env bash
source "$HOME/vla-rl-dishwasher/env.sh" >/dev/null 2>&1
cd "$P/repo"
R=$P/runs/rack
python scripts/audit_task_interfaces.py --task SlideDishwasherRack --seeds $(seq 0 39) --output $R/probe-train > $R/probe-train.log 2>&1 &
python scripts/audit_task_interfaces.py --task SlideDishwasherRack --seeds $(seq 300000 300029) --output $R/probe-val > $R/probe-val.log 2>&1 &
python scripts/audit_task_interfaces.py --task SlideDishwasherRack --seeds $(seq 200000 200039) --output $R/probe-heldout > $R/probe-heldout.log 2>&1 &
wait
echo "- $(date "+%F %T") rack direction probe finished" >> "$P/RUNLOG.md"
