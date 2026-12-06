#!/usr/bin/env bash
# LoadDishwasher study (docs/dishwasher-loading-study.md steps 3-6), bash form of the doc's commands.
# Resumable: finished runs are skipped, partial runs are redone, each job is retried once.
# Usage: study.sh [WORKERS]     (default 2 concurrent GPU jobs)
#        study.sh job <name>    (internal)
set -uo pipefail
source "$HOME/vla-rl-dishwasher/env.sh"
cd "$P/repo"
R=$P/runs
TRAIN="0 1 2 3 4 5 6 7 8 9"
SEEDS="200000 200001 200002 200003 200004 200005 200006 200007 200008 200009 200010 200011 200012 200013 200014"
VIDEO_SEEDS="200001 200003 200004"   # chosen from the frozen baseline: one dish loaded / both loaded but door open / success
PRESETS="nominal heldout_high_resistance heldout_low_friction heldout_dim_lighting heldout_texture_tint"
NOM_DIR=oc-td3-load-dw-nom
PHYS_DIR=oc-td3-load-dw-phys
NOM=$R/$NOM_DIR/td3_step_48000.zip
PHYS=$R/$PHYS_DIR/td3_step_48000.zip
OC="--scale 0.15 --learning-starts 3600 --oc-critic-warmup 2500 --oc-actor-lr 1e-5 --oc-l2-reg 1.0 --oc-explore-noise 0.05 --gradient-steps 1 --checkpoint-every 12000 --steps 48000"
TRAIN_CMD="python scripts/train_residual.py --mode train --algo oc_td3 --task LoadDishwasher --observation-mode dishwasher_object_centric --train-seeds $TRAIN $OC --seed 0"
EVAL="python scripts/eval_study.py --task LoadDishwasher --observation-mode dishwasher_object_centric --seeds $SEEDS --episodes-per-seed 1"

log() { echo "- $(date '+%F %T') $*" | tee -a "$P/RUNLOG.md"; }

# run OUTPUT_DIR DONE_FILE cmd...   (appends --output)
run() {
    local name=$1 done=$2; shift 2
    if [ -e "$R/$name/$done" ]; then log "skip $name (already done)"; return 0; fi
    for attempt in 1 2; do
        local avail; avail=$(df --output=avail -k "$P" | tail -1)
        if [ "$avail" -lt 2000000 ]; then log "STOP $name: under 2 GB free on disk"; return 1; fi
        rm -rf "${R:?}/$name"
        log "start $name (attempt $attempt)"
        if "$@" --output "$R/$name" > "$R/$name.log" 2>&1 && [ -e "$R/$name/$done" ]; then
            log "done $name"; return 0
        fi
        log "FAILED $name (attempt $attempt): runs/$name.failed$attempt.log"
        rm -rf "$R/$name.failed$attempt"
        mv "$R/$name" "$R/$name.failed$attempt" 2>/dev/null
        mv "$R/$name.log" "$R/$name.failed$attempt.log"
    done
    return 1
}

# need MODEL_DIR: block until that training finished; fail if it failed twice.
need() {
    while [ ! -e "$R/$1/report.json" ]; do
        if [ -e "$R/$1.failed2.log" ]; then log "skip (dependency $1 failed)"; return 1; fi
        sleep 60
    done
}

job() {
    local j=$1 p
    case $j in
        train-nom)  run $NOM_DIR  report.json $TRAIN_CMD ;;
        train-phys) run $PHYS_DIR report.json $TRAIN_CMD --perturbation phys_random_train ;;
        eval-base-*) p=${j#eval-base-}
            run dw-eval-base-$p eval_report.json $EVAL --perturbation $p --method base_vla ;;
        eval-nom-*) p=${j#eval-nom-}; need $NOM_DIR || return 1
            run dw-eval-nom-$p eval_report.json $EVAL --perturbation $p --method confidence_gate --model-path $NOM --pose-conf-threshold 0.5 ;;
        eval-phys-*) p=${j#eval-phys-}; need $PHYS_DIR || return 1
            run dw-eval-phys-$p eval_report.json $EVAL --perturbation $p --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 ;;
        fault-ungated) need $PHYS_DIR || return 1
            run dw-eval-phys-fault-ungated eval_report.json $EVAL --method residual_td3 --model-path $PHYS --pose-fault wrong_object --pose-conf-mode calibrated ;;
        fault-gated) need $PHYS_DIR || return 1
            run dw-eval-phys-fault-gated eval_report.json $EVAL --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --pose-fault wrong_object --pose-conf-mode calibrated ;;
        fault-silent) need $PHYS_DIR || return 1
            run dw-eval-phys-fault-silent eval_report.json $EVAL --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --pose-fault wrong_object --pose-conf-mode silent ;;
        videos-base)
            run dw-videos-base-nominal eval_report.json python scripts/eval_study.py --task LoadDishwasher --observation-mode dishwasher_object_centric --method base_vla --seeds $VIDEO_SEEDS --episodes-per-seed 1 --save-video ;;
        videos-phys) need $PHYS_DIR || return 1
            run dw-videos-phys-nominal eval_report.json python scripts/eval_study.py --task LoadDishwasher --observation-mode dishwasher_object_centric --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --seeds $VIDEO_SEEDS --episodes-per-seed 1 --save-video ;;
        *) log "unknown job $j"; return 1 ;;
    esac
}

if [ "${1:-}" = job ]; then job "$2"; exit $?; fi

# 2 workers: each job peaks at ~4.8 GB GPU memory; 3 would leave <1 GB of the 16 GB card.
WORKERS=${1:-2}
# Headline rows first, then one full condition row at a time, then the ablation and videos.
JOBS="train-nom train-phys eval-phys-nominal eval-nom-nominal"
for p in $PRESETS; do [ $p = nominal ] || JOBS="$JOBS eval-phys-$p eval-nom-$p eval-base-$p"; done
JOBS="$JOBS fault-ungated fault-gated fault-silent videos-base videos-phys"

log "study start: $WORKERS workers"
printf '%s\n' $JOBS | xargs -P "$WORKERS" -I{} bash "$0" job {}
status=$?

log "paired comparisons and learning curves"
for p in $PRESETS; do
    for m in nom phys; do
        [ -e "$R/dw-eval-$m-$p/eval_report.json" ] && [ -e "$R/dw-eval-base-$p/eval_report.json" ] &&
            python scripts/compare_paired_eval.py --base "$R/dw-eval-base-$p" --candidate "$R/dw-eval-$m-$p" --json-out "$R/dw-eval-$m-$p/vs_base.json" > "$R/dw-eval-$m-$p/vs_base.txt" 2>&1
    done
done
[ -e "$R/dw-eval-phys-fault-gated/eval_report.json" ] && [ -e "$R/dw-eval-phys-fault-ungated/eval_report.json" ] &&
    python scripts/compare_paired_eval.py --base "$R/dw-eval-phys-fault-ungated" --candidate "$R/dw-eval-phys-fault-gated" --json-out "$R/dw-eval-phys-fault-gated/vs_ungated.json" > "$R/dw-eval-phys-fault-gated/vs_ungated.txt" 2>&1
for d in $NOM_DIR $PHYS_DIR; do
    [ -e "$R/$d/report.json" ] && python scripts/plot_learning.py "$R/$d" > "$R/$d/plot.log" 2>&1
done
python "$P/summarize.py" > "$R/dw-summary.md" 2>&1
log "study end (xargs status $status); summary: runs/dw-summary.md"
