#!/usr/bin/env bash
# SlideDishwasherRack push-in study (docs/rack-push.md): nom/phys oc_td3 training with the fridge's exact
# hyperparameters, then the 3 x 5 held-out matrix, the pose-fault ablation and videos.
# Resumable: finished runs are skipped, partial runs are redone, each job is retried once.
# Seeds come from runs/rack/seeds.env (written by rack_seeds.py from the direction probe, never from outcomes).
# Usage: rack_study.sh [WORKERS]     (default 3: 2 trainings ~4.5 GB + 1 eval ~3.2 GB fit the 16 GB card)
#        rack_study.sh job <name>    (internal)
set -uo pipefail
source "$HOME/vla-rl-dishwasher/env.sh" >/dev/null 2>&1
cd "$P/repo"
R=$P/runs/rack
source "$R/seeds.env"            # TRAIN, SEEDS (held-out), VAL, VIDEO_SEEDS
PRESETS="nominal heldout_high_resistance heldout_low_friction heldout_dim_lighting heldout_texture_tint"
NOM_DIR=oc-td3-rack-nom
PHYS_DIR=oc-td3-rack-phys
NOM=$R/$NOM_DIR/td3_step_24000.zip
PHYS=$R/$PHYS_DIR/td3_step_24000.zip
# CloseFridge 1door study values, unchanged (README): network, algorithm and every hyperparameter.
OC="--scale 0.15 --learning-starts 3000 --oc-critic-warmup 2500 --oc-actor-lr 1e-5 --oc-l2-reg 1.0 --oc-explore-noise 0.05 --gradient-steps 1 --checkpoint-every 6000 --steps 24000"
TRAIN_CMD="python scripts/train_residual.py --mode train --algo oc_td3 --task SlideDishwasherRack --observation-mode rack_object_centric --train-seeds $TRAIN $OC --seed 0"
EVAL="python scripts/eval_study.py --task SlideDishwasherRack --seeds $SEEDS --episodes-per-seed 1"
BASE_OBS="--observation-mode rack_object_centric"

log() { echo "- $(date '+%F %T') [rack] $*" | tee -a "$P/RUNLOG.md"; }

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
        log "FAILED $name (attempt $attempt): runs/rack/$name.failed$attempt.log"
        rm -rf "$R/$name.failed$attempt"
        mv "$R/$name" "$R/$name.failed$attempt" 2>/dev/null
        mv "$R/$name.log" "$R/$name.failed$attempt.log"
        sleep 20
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
            run rk-eval-base-$p eval_report.json $EVAL --perturbation $p --method base_vla $BASE_OBS ;;
        eval-nom-*) p=${j#eval-nom-}; need $NOM_DIR || return 1
            run rk-eval-nom-$p eval_report.json $EVAL --perturbation $p --method confidence_gate --model-path $NOM --pose-conf-threshold 0.5 ;;
        eval-phys-*) p=${j#eval-phys-}; need $PHYS_DIR || return 1
            run rk-eval-phys-$p eval_report.json $EVAL --perturbation $p --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 ;;
        fault-ungated) need $PHYS_DIR || return 1
            run rk-eval-phys-fault-ungated eval_report.json $EVAL --method residual_td3 --model-path $PHYS --pose-fault wrong_object --pose-conf-mode calibrated ;;
        fault-gated) need $PHYS_DIR || return 1
            run rk-eval-phys-fault-gated eval_report.json $EVAL --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --pose-fault wrong_object --pose-conf-mode calibrated ;;
        fault-silent) need $PHYS_DIR || return 1
            run rk-eval-phys-fault-silent eval_report.json $EVAL --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --pose-fault wrong_object --pose-conf-mode silent ;;
        videos-base)
            run rk-videos-base-nominal eval_report.json python scripts/eval_study.py --task SlideDishwasherRack --method base_vla $BASE_OBS --seeds $VIDEO_SEEDS --episodes-per-seed 1 --save-video ;;
        videos-phys) need $PHYS_DIR || return 1
            run rk-videos-phys-nominal eval_report.json python scripts/eval_study.py --task SlideDishwasherRack --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --seeds $VIDEO_SEEDS --episodes-per-seed 1 --save-video ;;
        *) log "unknown job $j"; return 1 ;;
    esac
}

if [ "${1:-}" = job ]; then job "$2"; exit $?; fi

WORKERS=${1:-3}
# Trainings first; the third worker runs model-independent base evaluations meanwhile.
# Then the headline nominal row, one full condition row at a time, the fault ablation and videos.
JOBS="train-nom train-phys"
for p in $PRESETS; do JOBS="$JOBS eval-base-$p"; done
JOBS="$JOBS videos-base eval-phys-nominal eval-nom-nominal"
for p in $PRESETS; do [ $p = nominal ] || JOBS="$JOBS eval-phys-$p eval-nom-$p"; done
JOBS="$JOBS fault-ungated fault-gated fault-silent videos-phys"

log "study start: $WORKERS workers"
printf '%s\n' $JOBS | xargs -P "$WORKERS" -I{} bash "$0" job {}
status=$?

log "paired comparisons and learning curves"
for p in $PRESETS; do
    for m in nom phys; do
        [ -e "$R/rk-eval-$m-$p/eval_report.json" ] && [ -e "$R/rk-eval-base-$p/eval_report.json" ] &&
            python scripts/compare_paired_eval.py --base "$R/rk-eval-base-$p" --candidate "$R/rk-eval-$m-$p" --json-out "$R/rk-eval-$m-$p/vs_base.json" > "$R/rk-eval-$m-$p/vs_base.txt" 2>&1
    done
done
[ -e "$R/rk-eval-phys-fault-gated/eval_report.json" ] && [ -e "$R/rk-eval-phys-fault-ungated/eval_report.json" ] &&
    python scripts/compare_paired_eval.py --base "$R/rk-eval-phys-fault-ungated" --candidate "$R/rk-eval-phys-fault-gated" --json-out "$R/rk-eval-phys-fault-gated/vs_ungated.json" > "$R/rk-eval-phys-fault-gated/vs_ungated.txt" 2>&1
for d in $NOM_DIR $PHYS_DIR; do
    [ -e "$R/$d/report.json" ] && python scripts/plot_learning.py "$R/$d" > "$R/$d/plot.log" 2>&1
done
python "$P/rack_summarize.py" > "$R/rack-summary.md" 2>&1
log "study end (xargs status $status); summary: runs/rack/rack-summary.md"
