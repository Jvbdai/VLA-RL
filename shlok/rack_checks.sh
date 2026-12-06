#!/usr/bin/env bash
source "$HOME/vla-rl-dishwasher/env.sh" >/dev/null 2>&1
cd "$P/repo"
R=$P/runs/rack
source "$R/seeds.env"
echo "- $(date "+%F %T") [rack] competence screen + perturbation audit start" >> "$P/RUNLOG.md"
python scripts/eval_study.py --task SlideDishwasherRack --method base_vla --observation-mode rack_object_centric --seeds $VAL --episodes-per-seed 1 --output $R/rk-screen-base-val > $R/rk-screen-base-val.log 2>&1 &
( for p in nominal phys_random_train heldout_high_resistance heldout_low_friction heldout_dim_lighting heldout_texture_tint; do
    python scripts/audit_task_interfaces.py --task SlideDishwasherRack --observation-mode rack_object_centric --perturbation $p --seeds 0 1 --output $R/audit-$p > $R/audit-$p.log 2>&1 || echo "AUDIT FAILED $p" >> $R/audit-failures.txt
  done ) &
wait
echo "- $(date "+%F %T") [rack] competence screen + perturbation audit finished" >> "$P/RUNLOG.md"
