# Dishwasher loading: team handoff

The dishwasher work package is now **LoadDishwasher with frozen SmolVLA plus
residual TD3**. Rack sliding remains available as a separate task.

## Exact task

The pinned native RoboCasa task starts with the door open and top rack extended.
It places a **cup (`dish0`) and a half-scale bowl (`dish1`)** on the counter.
Success requires both dishes to contact the top rack and the dishwasher to be
closed (native threshold 0.05). This is not a single-plate task. No simulator
source, native success predicate, object selection or task instruction was changed.

The checkpoint training metadata includes `LoadDishwasher`; this establishes
coverage, not reliable task completion. Default horizon: **1,800 steps**.
Use **Objaverse** assets: Lightwheel does not supply the cup/bowl categories in
the pinned object registry. The existing workstation has those assets installed.

## Run on the existing workstation

From PowerShell:

```powershell
cd C:\Users\Joshua\PycharmProjects\VLA-RL
$python = 'C:\Users\Joshua\miniconda3\envs\vla-rl\python.exe'
& $python scripts/audit_task_interfaces.py --task LoadDishwasher --seeds 200 201 --output runs/loading-audit-team
```

To watch the pretrained baseline through a saved rollout video:

```powershell
& $python scripts/eval_study.py --task LoadDishwasher --method base_vla --seeds 200 --policy-seeds 0 --repeats 1 --save-video --output runs/loading-base-team
```

There is no competent trained loading residual checkpoint yet. A teammate can
train a nominal pilot, then evaluate that learned residual:

```powershell
& $python scripts/train_residual.py --task LoadDishwasher --steps 9000 --scale 0.1 --seed 0 --policy-seed 10000 --train-seeds 200 201 202 203 --output runs/loading-td3-team
& $python scripts/eval_study.py --task LoadDishwasher --method residual_td3 --model-path runs/loading-td3-team/td3.zip --seeds 100 101 --policy-seeds 0 --repeats 2 --save-video --output runs/loading-residual-team
```

Nine thousand steps is a pipeline pilot, not an established adequate learning
budget. Do not use the CloseFridge BC checkpoint or TD3 checkpoint for this task.
Use fresh directories and run one GPU job at a time. For a controlled comparison,
also evaluate `base_vla` on seeds 100/101, policy seed 0, two repeats and the same
1,800-step horizon, then use `compare_study.py` on the two reports.

## Residual interface

The residual receives 85 values: the existing 29-value proprioception/pending-VLA
input, plus 56 loading features. These are the hand-relative poses of both dishes,
the moving rack and door; rack/door normalized positions and velocities; two native
rack-contact flags; and both dish distances to the rack body origin.

The shaping error is the mean of each unplaced dish's distance to the rack origin
plus 0.25 (zero for a dish in native rack contact), plus 0.25 times door openness.
Reward is `5 * (previous_error - current_error) + 10 * native_success
- 0.05 * ||executed_arm_correction||^2`. Distance is a coarse progress proxy, not
a placement pose or a substitute for success. This initial shaping is for team
experimentation and has not been shown to produce competent loading behavior.

Residual actions affect only six arm components, at scale 0.1. The VLA retains
gripper, base movement and control mode. No demonstrations, hand-coded approach
offsets, scripted grasping or guided-policy training are used. Only nominal
physics is enabled until loading-specific randomization is validated.

## Sharing

Pull the repository and initialize its pinned submodules. Follow
[team environment setup](team-environments.md) for dependencies, caches and assets;
loading additionally requires Objaverse cup and bowl models. Git contains the
integration code, tests and compact validation evidence. Downloaded models,
simulator assets, the installed Conda environment and local videos are separate.

## Validated locally on 2026-11-30

- All 46 tests passed.
- Live native task audits passed on simulator seeds 200 and 201, with four zero
  actions per reset and finite observations/rewards matching native success.
- A 16-step TD3 smoke run completed eight optimizer updates, saved its checkpoint,
  and verified SmolVLA remained frozen. Its horizon was deliberately shortened
  to eight steps; this is not a task-performance experiment.
- The checkpoint reloaded in `eval_study.py` and completed an eight-step
  VLA-plus-residual rollout with video recording on simulator seed 201.

Compact [validation evidence](results/2026-11-30-loading) is tracked in Git.
Full runs, video and the smoke checkpoint remain local under
`runs/20261130-loading-*`. This establishes that the environment and residual
pipeline execute, not that the agent can finish loading the dishwasher.
