#!/usr/bin/env bash
# End-to-end pipeline smoke test (tiny horizon). Outputs go to runs/smoke-*; delete after.
set -euo pipefail
source $HOME/vla-rl-dishwasher/env.sh
cd $P/repo
R=$P/runs
rm -rf $R/smoke-*
python scripts/train_residual.py --mode train --algo oc_td3 --task LoadDishwasher --perturbation phys_random_train --observation-mode dishwasher_object_centric --train-seeds 0 1 --horizon 200 --scale 0.15 --learning-starts 200 --oc-critic-warmup 100 --oc-actor-lr 1e-5 --oc-l2-reg 1.0 --oc-explore-noise 0.05 --gradient-steps 1 --checkpoint-every 250 --steps 500 --output $R/smoke-train --seed 0
ls $R/smoke-train
python scripts/plot_learning.py $R/smoke-train
M=$R/smoke-train/td3_step_500.zip
python scripts/eval_study.py --task LoadDishwasher --observation-mode dishwasher_object_centric --perturbation nominal --method base_vla --seeds 200000 200001 --episodes-per-seed 1 --horizon 200 --output $R/smoke-eval-base
python scripts/eval_study.py --task LoadDishwasher --observation-mode dishwasher_object_centric --perturbation nominal --method confidence_gate --model-path $M --pose-conf-threshold 0.5 --seeds 200000 200001 --episodes-per-seed 1 --horizon 200 --save-video --output $R/smoke-eval-gate
python scripts/eval_study.py --task LoadDishwasher --observation-mode dishwasher_object_centric --perturbation heldout_low_friction --method residual_td3 --model-path $M --pose-fault wrong_object --pose-conf-mode calibrated --seeds 200000 --episodes-per-seed 1 --horizon 200 --output $R/smoke-eval-fault
python scripts/compare_paired_eval.py --base $R/smoke-eval-base --candidate $R/smoke-eval-gate --json-out $R/smoke-eval-gate/vs_base.json
echo SMOKE_ALL_OK
