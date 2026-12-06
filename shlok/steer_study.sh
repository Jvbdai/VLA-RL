#!/usr/bin/env bash
# Noise-steering study (docs/noise-steering.md): train one steering policy on the rack pull-out training
# scenes, then evaluate it on the rack study's 15 held-out scenes x 5 conditions, plus videos and the
# frozen-SmolVLA noise-seed baseline. Resumable: finished jobs are skipped; each job is retried once.
# Usage: steer_study.sh            (internal: steer_study.sh job <name>)
set -uo pipefail
source "$HOME/vla-rl-dishwasher/env.sh" >/dev/null 2>&1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6   # shared machine: no thread oversubscription
cd "$P/repo"
R=$P/runs/steer
RK=$P/runs/rack
mkdir -p "$R"
source "$RK/seeds.env"            # TRAIN, SEEDS (held-out), VAL, VIDEO_SEEDS
PRESETS="nominal heldout_high_resistance heldout_low_friction heldout_dim_lighting heldout_texture_tint"
MODEL=$R/steer-train/steer_final.zip

log() { echo "- $(date '+%F %T') [steer] $*" | tee -a "$P/RUNLOG.md"; }

run() {   # run NAME DONE_FILE cmd...   (appends --output)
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
        log "FAILED $name (attempt $attempt): runs/steer/$name.failed$attempt.log"
        rm -rf "$R/$name.failed$attempt"; mv "$R/$name" "$R/$name.failed$attempt" 2>/dev/null
        mv "$R/$name.log" "$R/$name.failed$attempt.log"; sleep 20
    done
    return 1
}

job() {
    case $1 in
        steer-*) p=${1#steer-}
            run steer-eval-$p eval_report.json python scripts/eval_steering.py --model-path $MODEL --seeds $SEEDS --perturbation $p ;;
        videos) run steer-videos-nominal eval_report.json python scripts/eval_steering.py --model-path $MODEL --seeds $VIDEO_SEEDS --save-video ;;
        base-ns-*) ns=${1#base-ns-}
            run base-noise-$ns eval_report.json python scripts/eval_study.py --task SlideDishwasherRack --method base_vla \
                --observation-mode rack_object_centric --seeds $SEEDS --policy-seeds ${ns//_/ } --episodes-per-seed 1 ;;
        *) log "unknown job $1"; return 1 ;;
    esac
}
if [ "${1:-}" = job ]; then job "$2"; exit $?; fi

log "study start"
run steer-train report.json python scripts/train_steering.py --train-seeds $TRAIN --decisions 4800 --n-envs 3 \
    --learning-starts 300 --utd 4 --checkpoint-every 1200 --seed 0 || { log "training failed; stopping"; exit 1; }
JOBS="steer-nominal base-ns-1_2_3 base-ns-4_5_6 base-ns-7 videos"
for p in $PRESETS; do [ $p = nominal ] || JOBS="$JOBS steer-$p"; done
printf '%s\n' $JOBS | xargs -P 3 -I{} bash "$0" job {}
status=$?

log "paired comparisons"
for p in $PRESETS; do
    d=$R/steer-eval-$p
    [ -e "$d/eval_report.json" ] || continue
    python scripts/compare_paired_eval.py --base "$RK/rk-eval-base-$p" --candidate "$d" --json-out "$d/vs_base.json" > "$d/vs_base.txt" 2>&1
    for m in nom phys; do
        python scripts/compare_paired_eval.py --base "$RK/rk-eval-$m-$p" --candidate "$d" --json-out "$d/vs_$m.json" > "$d/vs_$m.txt" 2>&1
    done
done
python "$P/steer_summarize.py" > "$R/steer-summary.md" 2>&1
log "study end (xargs status $status); summary: runs/steer/steer-summary.md"
