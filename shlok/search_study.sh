#!/usr/bin/env bash
# Rack pull-out noise search (docs/noise-search.md): learn one fixed SmolVLA noise on the training scenes, select it on
# the validation scenes, test it on 30 fresh pull-out scenes against random noises. Resumable; each job retried once.
# Usage: PAR=3 search_study.sh          (internal: search_study.sh job <name>)
set -uo pipefail
source "$HOME/vla-rl-dishwasher/env.sh" >/dev/null 2>&1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
cd "$P/repo"
R=$P/runs/search
RK=$P/runs/rack
source "$RK/seeds.env"                       # TRAIN, VAL (SEEDS = old held-out, not used here)
[ -e "$R/fresh.env" ] && source "$R/fresh.env"
PAR=${PAR:-3}
RANDOM_ARMS="1000 1001 1002 1003"            # comparison noise seeds, never used for selection

MAXGPU=${MAXGPU:-3}   # each SmolVLA evaluation needs ~4 GB of the 16 GB GPU; the limit is shared by all overnight pipelines
gpu_slot() {   # wait until fewer than MAXGPU evaluations run on the machine; hold the lock until ours has started
    exec 9>"$P/runs/.gpu-slots.lock"; flock 9
    while [ "$(pgrep -fc 'scripts/eval_study.py')" -ge "$MAXGPU" ]; do sleep 20; done
}
log() { echo "- $(date '+%F %T') [search] $*" | tee -a "$P/RUNLOG.md"; }
run() {   # run NAME DONE_FILE cmd...   (appends --output)
    local name=$1 done=$2; shift 2
    if [ -e "$R/$name/$done" ]; then log "skip $name (already done)"; return 0; fi
    for attempt in 1 2; do
        local avail; avail=$(df --output=avail -k "$P" | tail -1)
        if [ "$avail" -lt 2000000 ]; then log "STOP $name: under 2 GB free on disk"; return 1; fi
        rm -rf "${R:?}/$name"
        log "start $name (attempt $attempt)"
        gpu_slot
        "$@" --output "$R/$name" > "$R/$name.log" 2>&1 9>&- &
        local pid=$!; sleep 5; flock -u 9; exec 9>&-
        if wait $pid && [ -e "$R/$name/$done" ]; then log "done $name"; return 0; fi
        log "FAILED $name (attempt $attempt): runs/search/$name.failed$attempt.log"
        rm -rf "$R/$name.failed$attempt"; mv "$R/$name" "$R/$name.failed$attempt" 2>/dev/null
        mv "$R/$name.log" "$R/$name.failed$attempt.log"; sleep 20
    done
    return 1
}
base() { run "$1" eval_report.json python scripts/eval_study.py --task SlideDishwasherRack --method base_vla \
    --observation-mode rack_object_centric --episodes-per-seed 1 --seeds $2 --policy-seeds ${3//_/ }; }
job() {
    case $1 in
        s1-ns*) base "$1" "$TRAIN" "${1#s1-ns}" ;;
        s2-ns*) base "$1" "$VAL" "${1#s2-ns}" ;;
        s3-ns*) base "$1" "$FRESH" "${1#s3-ns}" ;;
        *) log "unknown job $1"; return 1 ;;
    esac
}
if [ "${1:-}" = job ]; then job "$2"; exit $?; fi
pool() { printf '%s\n' "$@" | xargs -P "$PAR" -I{} bash "$0" job {}; }

log "study start (PAR=$PAR)"
while pgrep -f "probe-fresh-[ab]" >/dev/null; do sleep 30; done
python "$P/search_select.py" fresh > "$R/fresh.env" || { log "fresh-scene selection failed; stopping"; exit 1; }
source "$R/fresh.env"; log "fresh scenes: $FRESH"

S1=""; for i in $(seq 0 2 30); do S1="$S1 s1-ns${i}_$((i + 1))"; done
pool $S1
python "$P/search_select.py" top > "$R/top.env" || { log "stage 1 incomplete; stopping"; exit 1; }
source "$R/top.env"; log "stage 1 top 4 noise seeds: $TOP"

S2=""; for n in $(printf '%s\n' 0 $TOP | sort -nu); do S2="$S2 s2-ns$n"; done   # seed 0 also re-run: determinism check
pool $S2
python "$P/search_select.py" winner > "$R/winner.env" || { log "stage 2 incomplete; stopping"; exit 1; }
source "$R/winner.env"; log "selected noise seed: $WINNER"

S3=""; for n in $(printf '%s\n' $WINNER 0 $RANDOM_ARMS | awk '!seen[$0]++'); do S3="$S3 s3-ns$n"; done
pool $S3
python "$P/search_summarize.py" > "$R/search-summary.md" 2>&1
log "study end; summary: runs/search/search-summary.md"
