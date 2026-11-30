# Dishwasher team setup

Use `LoadDishwasher` to load a cup and bowl and close the dishwasher. Use
`SlideDishwasherRack` for the separate rack movement task. See the
[loading guide](dishwasher-loading.md) for loading commands and residual training.

## Environment setup

Use the existing `vla-rl` Conda environment on the validated workstation. From
the repository root, activate it and install this package with
`python -m pip install -e . --no-deps`. A new machine also needs:

1. `git submodule update --init --recursive` for the pinned simulator sources.
2. LeRobot cloned under `third_party/lerobot` at
   `45a0756dfda4010eef6c0bfb2a95c5dd23c03fc6`, and the three sources installed
   editable. Install RoboCasa with `--no-deps` to avoid replacing this LeRobot
   integration with its older declared dependency. See [SmolVLA notes](smolvla.md).
3. The simulator fixture/texture assets and Lightwheel objects; dishwasher loading
   additionally requires Objaverse cup and bowl assets. Asset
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

## Push the rack in

Run from the repository root with the configured interpreter. Seed 201 starts
with the rack extended and uses the native push-in target. Seed 200 is a pull-out
episode in the validated setup. Confirm `rack_target_fraction` is zero in the
audit report before using a run as a push-in example.

```sh
python scripts/audit_task_interfaces.py --task SlideDishwasherRack --seeds 201 --output runs/rack-push-audit
python scripts/eval_study.py --task SlideDishwasherRack --method base_vla --seeds 201 --policy-seeds 0 --repeats 1 --save-video --output runs/rack-push-video
```

The rack uses Lightwheel assets and a 450-step horizon. The
[rack interface audit](results/2026-11-30/rack-interface.json) records the
native direction on both seeds. The full-horizon command saves a video and
reports whether the policy completed the task.
