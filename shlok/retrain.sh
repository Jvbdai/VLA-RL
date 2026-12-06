#!/usr/bin/env bash
# Staged-reward retrain + validation gate. Run ONLY after approval. Usage: bash ~/vla-rl-dishwasher/retrain.sh
#  1. trains oc-td3-load-dw-staged-{nom,phys} (identical to the original runs except --loading-reward staged)
#  2. evaluates both on VALIDATION seeds 300000-300009 (never the held-out 200000-200014)
#  3. stops. Compare with runs/dw-val-{base,nom48k,phys48k} (python ~/vla-rl-dishwasher/valsummary.py), then
#     if the pre-registered gate in runs/dw-checkin.md passes: bash ~/vla-rl-dishwasher/study_staged.sh
set -uo pipefail
source "$HOME/vla-rl-dishwasher/env.sh"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "$used" -gt 7000 ] && [ "${FORCE:-0}" != 1 ]; then
    echo "GPU already has ${used} MiB in use (is vlarl-study still running?). Two more jobs may not fit." >&2
    echo "Stop/finish other jobs first, or rerun with FORCE=1." >&2
    exit 1
fi
bash "$P/study_staged.sh" job train-nom &
bash "$P/study_staged.sh" job train-phys &
wait
VAL="300000 300001 300002 300003 300004 300005 300006 300007 300008 300009"
cd "$P/repo"
for m in nom phys; do
    out="$P/runs/dw-val-staged-${m}48k"
    model="$P/runs/oc-td3-load-dw-staged-$m/td3_step_48000.zip"
    if [ -e "$model" ] && [ ! -e "$out" ]; then
        echo "- $(date '+%F %T') start dw-val-staged-${m}48k" >> "$P/RUNLOG.md"
        python scripts/eval_study.py --task LoadDishwasher --observation-mode dishwasher_object_centric --perturbation nominal --seeds $VAL --episodes-per-seed 1 \
            --method confidence_gate --pose-conf-threshold 0.5 --model-path "$model" --output "$out" > "$out.log" 2>&1 &
    fi
done
wait
echo "- $(date '+%F %T') staged retrain + validation finished" >> "$P/RUNLOG.md"
python "$P/valsummary.py" | tee "$P/runs/dw-val-summary.md"
