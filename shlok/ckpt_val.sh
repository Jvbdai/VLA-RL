#!/usr/bin/env bash
# Exploratory: validation-only evaluation of earlier staged-nom checkpoints (runs/dw-checkin.md section 8).
# Never touches held-out seeds. Writes runs/dw-ckpt-summary.md at the end.
set -uo pipefail
source "$HOME/vla-rl-dishwasher/env.sh"
cd "$P/repo"
R=$P/runs
VAL="300000 300001 300002 300003 300004 300005 300006 300007 300008 300009"
log() { echo "- $(date '+%F %T') $*" >> "$P/RUNLOG.md"; }
for k in 12 24 36; do
    out="$R/dw-val-staged-nom${k}k"
    model="$R/oc-td3-load-dw-staged-nom/td3_step_${k}000.zip"
    if [ -e "$out/eval_report.json" ]; then log "skip dw-val-staged-nom${k}k (done)"; continue; fi
    rm -rf "${out:?}"
    log "start dw-val-staged-nom${k}k"
    ( python scripts/eval_study.py --task LoadDishwasher --observation-mode dishwasher_object_centric --perturbation nominal --seeds $VAL --episodes-per-seed 1 \
        --method confidence_gate --pose-conf-threshold 0.5 --model-path "$model" --output "$out" > "$out.log" 2>&1 \
      && log "done dw-val-staged-nom${k}k" || log "FAILED dw-val-staged-nom${k}k (see runs/dw-val-staged-nom${k}k.log)" ) &
done
wait
python "$P/ckptsummary.py" > "$R/dw-ckpt-summary.md" 2>&1
log "checkpoint follow-up finished; runs/dw-ckpt-summary.md"
