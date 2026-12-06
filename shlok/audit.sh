set -x
source ~/vla-rl-dishwasher/env.sh
cd $P/repo
python scripts/audit_task_interfaces.py --task LoadDishwasher --observation-mode dishwasher_object_centric --seeds 0 1 2 3 4 5 6 7 8 9 200000 200001 200002 200003 200004 200005 200006 200007 200008 200009 200010 200011 200012 200013 200014 --output $P/runs/dw-audit-nominal > $P/runs/dw-audit-nominal.log 2>&1; echo "nominal exit=$?"
for p in heldout_high_resistance heldout_low_friction heldout_dim_lighting heldout_texture_tint; do
  python scripts/audit_task_interfaces.py --task LoadDishwasher --observation-mode dishwasher_object_centric --perturbation $p --seeds 0 200000 --output $P/runs/dw-audit-$p > $P/runs/dw-audit-$p.log 2>&1; echo "$p exit=$?"
done
echo AUDIT_DONE
