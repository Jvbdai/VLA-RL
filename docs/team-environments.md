# Team task handoff — 2026-11-30

The main experiment remains frozen SmolVLA versus nominal residual TD3 versus
physics-randomized residual TD3. Each teammate should use a separate branch and
fresh output directories. Do not use the guided `.pt` checkpoint to initialize
or label a main-study TD3 run.

| Task | Native horizon | Residual inputs | Object registry | Current scope |
| --- | ---: | ---: | --- | --- |
| CloseFridge | 900 | 59 | lightwheel | Main study; nominal pilot completed |
| LoadDishwasher | 1800 | 85 | objaverse | Current dishwasher work package: native cup/bowl loading and closure |
| SlideDishwasherRack | 450 | 45 | lightwheel | Nominal integration and competence assessment |
| RecycleBottlesByType | 2850 | 117 | objaverse | Nominal integration and competence assessment |

The checkpoint training task metadata covers rack sliding, loading, and bottle
sorting; see [coverage evidence](checkpoint_task_coverage.json). Coverage is not
competence. **LoadDishwasher is now the dishwasher work package**; see its
[setup and residual commands](dishwasher-loading.md). It loads a cup and bowl and
closes the dishwasher. Rack sliding remains a separate task, and sorting is not
trash-lid manipulation.

## Environment setup

Use the existing `vla-rl` Conda environment on the validated workstation. From
the repository root, activate it and install this package with
`python -m pip install -e . --no-deps`. A new machine also needs:

1. `git submodule update --init --recursive` for the pinned simulator sources.
2. LeRobot cloned under `third_party/lerobot` at
   `45a0756dfda4010eef6c0bfb2a95c5dd23c03fc6`, and the three sources installed
   editable. Install RoboCasa with `--no-deps` to avoid replacing this LeRobot
   integration with its older declared dependency. See [SmolVLA notes](smolvla.md).
3. The simulator fixture/texture assets and Lightwheel objects; bottle sorting
   additionally requires Objaverse alcohol and bottled-water assets. Asset
   directories alone are insufficient: the sampler needs populated model XMLs.
   Use the pinned RoboCasa checkout's asset installation instructions.
4. CUDA-compatible PyTorch, the cached `lerobot/smolvla_robocasa` snapshot and
   its tokenizer dependencies. Main runners deliberately use offline lookup;
   provision the cache first or pass `--checkpoint /absolute/snapshot/path`.

Observed workstation versions (a reference, not a portable dependency lock):
Python 3.12 environment; torch 2.7.1+cu128, torchvision 0.22.1+cu128,
transformers 5.22.2, mujoco 3.3.1, gymnasium 1.2.3,
stable-baselines3 2.7.0, numpy 2.2.5. Editable package versions:
lerobot 0.7.1, robosuite 1.5.2, robocasa 1.0.1. Keep the recorded source revisions;
package version strings alone do not reproduce these integrations. Save the
server's `python -m pip freeze` with its run artifacts after validation.

## Start each teammate with the same checks

Commands below run from the repository root with the configured interpreter.
Replace output directory suffixes for each run. Linux runners default to EGL;
Windows defaults to GLFW. Run one GPU rollout at a time on the workstation.

```sh
python -m unittest discover -s tests -v
python scripts/audit_task_interfaces.py --task SlideDishwasherRack --obj-registries lightwheel --seeds 200 201 --output runs/rack-interface-team
python scripts/audit_task_interfaces.py --task RecycleBottlesByType --obj-registries objaverse --seeds 200 201 --output runs/sorting-interface-team
python scripts/eval_study.py --task SlideDishwasherRack --method base_vla --horizon 4 --seeds 200 --policy-seeds 0 --repeats 1 --output runs/rack-smoke-team
python scripts/eval_study.py --task RecycleBottlesByType --method base_vla --horizon 4 --seeds 200 --policy-seeds 0 --repeats 1 --output runs/sorting-smoke-team
```

The audits check finite features/rewards and agreement with native success. Four
steps only verify integration; their success rates must not enter study tables.
Loading and sorting default to `objaverse`; other tasks retain `lightwheel`. Explicit
`--obj-registries` choices are persisted in run configs and evaluation reports.
Residual evaluation rejects a different registry from its training contract;
paired outcome reports also reject different registries. Older reports without
this field retain their original Lightwheel interpretation.

## Nominal task work packages

For rack sliding, run a full-horizon baseline before allocating training:

```sh
python scripts/eval_study.py --task SlideDishwasherRack --method base_vla --seeds 100 101 --policy-seeds 0 --repeats 2 --save-video --output runs/rack-base-team
python scripts/train_residual.py --task SlideDishwasherRack --perturbation nominal --scale 0.1 --steps 9000 --seed 0 --policy-seed 10000 --train-seeds 200 201 202 203 --output runs/rack-td3-team
python scripts/eval_study.py --task SlideDishwasherRack --method residual_td3 --model-path runs/rack-td3-team/td3.zip --seeds 100 101 --policy-seeds 0 --repeats 2 --output runs/rack-residual-team
python scripts/compare_study.py --baseline runs/rack-base-team/eval_report.json --residual runs/rack-residual-team/eval_report.json --output runs/rack-paired-team
```

For the sorting teammate, replace `SlideDishwasherRack` with
`RecycleBottlesByType` and `rack-` directory prefixes with `sorting-`. The runner
selects the 2,850-step horizon, Objaverse registry, sorting features and reward.
Nine thousand steps is only a pipeline pilot for this longer task; freeze an
adequate budget before any efficacy comparison. Do not tune on held-out seeds.

Keep residual scale 0.1, native success, task horizons, checkpoint, instruction,
asset distribution, seeds and budgets matched across methods. The residual owns
only six arm components; SmolVLA retains base, gripper and control mode. Rack and
sorting (and loading) physics randomization remains blocked until their task-specific physical
parameters and feasible ranges are validated. The next work is full-horizon
baseline competence assessment and failure inspection, then matched TD3 trials.

## Guided policy update review

Commit `969974e` adds a separate human-guided residual branch; it does not replace
`train_residual.py` or its TD3 implementation. Preserve it as an auxiliary
demonstration/debugging experiment:

- `record_interventions.py` records keyboard corrections over frozen SmolVLA.
- `train_hybrid.py` uses supervised behavior cloning, optionally followed by
  advantage-weighted regression with demonstration and starting-policy anchors.
  Its default validation uses the training kitchen seed pool, not held-out
  initializations. Rollback on this validation is not a generalization result.
- The committed `bc_policy.pt` metadata identifies 120 BC epochs, 1,778 demo
  steps, all 1,778 intervention steps, 59 inputs and residual scale **0.5**.
  This differs from the main TD3 scale **0.1** and its online reward learning.
- Optional approach offsets are hand-coded corrections and must be reported as
  a separate condition. Seed-only comparisons in `eval_hybrid.py` do not check
  the full numeric initial-state/model contract of the main evaluation.

The unsupported `terminate_on_success=True` keyword has been removed from all
three new scripts. The existing wrapper already terminates on native success;
the shared study semantics are unchanged. Hybrid reports now label their method
and auxiliary role and retain checkpoint, horizon, perturbation and bias settings.
No human-guided result should be called a nominal/randomized TD3 result.

The nominal CloseFridge pilot still has **0/4 baseline and 0/4 residual successes**
on its small held-out repeated batch. See [pilot evidence](pilot-2026-11-24.md).
Neither the guided demonstration nor task smoke checks change that conclusion.

## Validation on the existing workstation

On 2026-11-30, all 42 tests passed. Rack and sorting each passed native simulator
audits on seeds 200 and 201 (four zero actions per reset), and each completed a
four-step frozen-SmolVLA rollout. The guided CloseFridge evaluator also completed
a four-step rollout using the committed BC checkpoint after the constructor fix.
Compact [validation artifacts](results/2026-11-30) are versioned. These are local
integration checks, not full-horizon competence results or a clean-server install
test. No new task training or randomized-physics performance is claimed.
