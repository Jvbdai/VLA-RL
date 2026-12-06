#!/usr/bin/env bash
# Validation-seed evals (never the held-out 200000-200014). One GPU job at a time.
set -uo pipefail
source $HOME/vla-rl-dishwasher/env.sh
cd $P/repo
R=$P/runs
VAL="300000 300001 300002 300003 300004 300005 300006 300007 300008 300009"
v() { local name=$1; shift
  if [ -e "$R/$name" ]; then echo "- $(date "+%F %T") skip $name (exists)" >> $P/RUNLOG.md; return 0; fi
  echo "- $(date "+%F %T") start $name" >> $P/RUNLOG.md
  python scripts/eval_study.py --task LoadDishwasher --observation-mode dishwasher_object_centric --perturbation nominal --seeds $VAL --episodes-per-seed 1 "$@" --output "$R/$name" > "$R/$name.log" 2>&1 && echo "- $(date "+%F %T") done $name" >> $P/RUNLOG.md || echo "- $(date "+%F %T") FAILED $name" >> $P/RUNLOG.md
}
v dw-val-base --method base_vla
v dw-val-nom48k  --method confidence_gate --pose-conf-threshold 0.5 --model-path $R/oc-td3-load-dw-nom/td3_step_48000.zip
v dw-val-phys48k --method confidence_gate --pose-conf-threshold 0.5 --model-path $R/oc-td3-load-dw-phys/td3_step_48000.zip
v dw-val-nom24k  --method confidence_gate --pose-conf-threshold 0.5 --model-path $R/oc-td3-load-dw-nom/td3_step_24000.zip
