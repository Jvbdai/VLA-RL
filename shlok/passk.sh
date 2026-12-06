#!/usr/bin/env bash
# pass@K diagnostic: frozen SmolVLA on the 10 rack pull-out VALIDATION scenes x 8 policy (noise) seeds.
# Question: are SmolVLA's failures (wrong direction / never engaging) sampling failures that other noise seeds avoid?
set -uo pipefail
source "$HOME/vla-rl-dishwasher/env.sh" >/dev/null 2>&1
cd "$P/repo"
R=$P/runs/passk
mkdir -p "$R"
source "$P/runs/rack/seeds.env"   # VAL = 10 pull-out validation seeds
echo "- $(date '+%F %T') [passk] start: base_vla rack pull-out, VAL x policy seeds 0-7" >> "$P/RUNLOG.md"
for grp in "0 1 2" "3 4 5" "6 7"; do
    tag=p${grp// /}
    python scripts/eval_study.py --task SlideDishwasherRack --method base_vla --observation-mode rack_object_centric \
        --seeds $VAL --policy-seeds $grp --episodes-per-seed 1 --output "$R/$tag" > "$R/$tag.log" 2>&1 &
done
wait
echo "- $(date '+%F %T') [passk] end" >> "$P/RUNLOG.md"
