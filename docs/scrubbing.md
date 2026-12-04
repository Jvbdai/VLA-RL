# ScrubCuttingBoard residual experiment

This is a nominal-physics, simulator-state-assisted adapter. SmolVLA remains frozen;
the residual controls only arm indices 5:11, not the gripper or mobile base.
Train a fresh checkpoint. Fridge checkpoints are incompatible.

The observation has 61 values: existing 29-value proprioception/pending-action input,
two hand-relative body poses (position and rotation matrix), grasp/contact flags,
capped contact count and spread, separation flag, hand-sponge distance,
sponge-board-origin distance, and scrub-complete flag. Schema: scrubbing_ground_truth_v1.
Native history is summarized, not fully observed. No pose noise or tracker robustness
claim is made for this ground-truth adapter.

Native success requires at least five distinct grasped sponge-board contact locations,
contact spread >= 0.1 m, and hand-sponge separation > 0.15 m. Diagnostics never advance
native progress. The native predicate does not explicitly require a release flag.

Reward version scrubbing_progress_v1 uses 5 times a signed stage-score difference,
10 for first native success, and the existing executed-correction penalty. The score
is exp(-hand distance/0.10) before grasp; 1+exp(-board-origin distance/0.15) while grasped;
both add half the capped count/5 plus half the capped spread/0.1. Once native scrubbing
thresholds are met, score is 3+min(hand distance/0.15,1). Board-origin distance is a
coarse proxy, not a valid contact target. Stationary contact earns no continuing bonus.
This heuristic reward is not a claim of discounted policy-invariant shaping.

## Commands (Command Prompt, vla-rl environment)

Run from C:\Users\Joshua\PycharmProjects\VLA-RL. Use fresh output folders.

```bat
python scripts/audit_task_interfaces.py --task ScrubCuttingBoard --seeds 10 11 --output runs/scrub-interface
python scripts/train_residual.py --task ScrubCuttingBoard --horizon 900 --steps 90000 --train-seeds 10 11 12 13 14 15 16 17 --seed 0 --policy-seed 10000 --output runs/scrub-td3-s0
```

90,000 is a pilot budget, not an established sufficient budget. Do not pass --init-model
for the first run. Model output is runs/scrub-td3-s0/oc_td3.zip.

Paired development video runs (one episode per seed, no repeated trials):

```bat
for %S in (200 404729 607233 955634) do python scripts/eval_study.py --task ScrubCuttingBoard --method base_vla --horizon 900 --seeds %S --policy-seeds 0 --repeats 1 --episodes-per-seed 1 --save-video --output runs/scrub-base-seed-%S
for %S in (200 404729 607233 955634) do python scripts/eval_study.py --task ScrubCuttingBoard --method residual_td3 --model-path runs/scrub-td3-s0/oc_td3.zip --horizon 900 --seeds %S --policy-seeds 0 --repeats 1 --episodes-per-seed 1 --save-video --output runs/scrub-td3-seed-%S
```

Use %%S in a batch file. Regenerate baselines through this runner: earlier upstream
preview videos may differ in instruction and policy RNG. Reserve unseen seeds for
final evaluation. Full training is not launched during adapter implementation.


## Matched start-state diagnostic

Run this from Windows Command Prompt in a checkout with the RoboCasa and
Robosuite submodules initialized and the frozen checkpoint cached.

```cmd
python scripts\audit_scrub_starts.py --seeds 100 101 102 103 104 --policy-seed 10000 --window 350 --output "runs\scrub-starts-%RANDOM%-%RANDOM%"
```

When running this script from a separate worktree, use `--project-root` to
point to a checkout with the installed RoboCasa submodule. The default
instruction is `ScrubCuttingBoard` for all three conditions. The assisted
controller uses the PandaOmron action interface to grasp, lift, transport
and lower the sponge. Each assisted handoff requires contact on both finger
pads and 12 consecutive stable samples in the requested board-contact state.
Setup contacts are erased from native progress before resetting the VLA and
scoring. If a seed cannot be set up, the report records the failure and
excludes it from matched comparisons.

Each scored episode has a three-camera video and a row in `episodes.jsonl`.
Compare only seeds in `matched_scored_seeds`. Use verified pickup for the
counter start and examine grasped contact streaks, board-frame tangential
travel, stroke reversals, and early releases across all conditions. Pickup is
left blank for assisted starts. Native task success is recorded separately.
The results measure behavior after assisted initialization and a fresh
policy reset.
