# Shlok's study scripts

These are the scripts that ran Shlok's studies on a Linux GPU machine (one RTX 4080 SUPER, 16 GB).
The plans and results are in the write-ups under `docs/`, which are listed in the main README.

They are kept here as they ran, with two kinds of edits:

- Two comment lines that name a doc were updated.
- LoadDishwasher evaluation commands now pass `--observation-mode dishwasher_object_centric`
  explicitly. That mode was the default when they ran; the team's default is
  `task_ground_truth`.

## How they were run

1. **Layout:** copy this folder's files into `~/vla-rl-dishwasher/` and clone this repository to
   `~/vla-rl-dishwasher/repo`.
2. **Environment:** `source ~/vla-rl-dishwasher/env.sh` keeps conda, pip, Hugging Face and other
   caches inside that folder. The scripts all expect `$P` (set by `env.sh`) and the repo at `$P/repo`.
3. **Outputs:** everything is written to `$P/runs/`, which is not in git. A shared log goes to
   `$P/RUNLOG.md`.
4. **Long runs:** studies were started in `tmux` and run unattended. Each `*_study.sh` retries a
   failed job once and stops if the disk is nearly full.

## Setup

| File | What it does |
| --- | --- |
| `env.sh` | Environment variables and cache locations; activates the conda env. |
| `install1.sh` | Conda env with Python 3.12 and CUDA 12.8 PyTorch. |
| `install2.sh` | robosuite, LeRobot (SmolVLA), RoboCasa, this repo, and the kitchen assets. |
| `install3.sh` | Downloads the `lerobot/smolvla_robocasa` checkpoint and its VLM config. |
| `install4.sh` | Retries the RoboCasa asset download. |
| `constraints.txt` | Pinned torch, torchvision, numpy and mujoco versions. |
| `smoke.sh` | End-to-end pipeline check with a tiny horizon. |
| `status.sh` | Shows running evaluations, GPU memory and load. |

## Scripts by study

| Study (write-up) | Scripts |
| --- | --- |
| LoadDishwasher residual TD3 ([dishwasher-loading-study.md](../docs/dishwasher-loading-study.md)) | `audit.sh` (perturbation isolation), `study.sh` (training, 3 × 5 matrix, pose-fault ablation), `summarize.py`; staged-reward variant: `reward_diag.py`, `retrain.sh`, `study_staged.sh`, `validate.sh`, `valsummary.py` (validation gate), `ckpt_val.sh`, `ckptsummary.py`, `chain.sh` |
| SlideDishwasherRack residual TD3 ([rack-push.md](../docs/rack-push.md)) | `screen_tasks.py`, `screen_run.sh` (competence screen); `rack_probe.sh`, `rack_seeds.py` (push direction per scene); `rack_checks.sh`, `rack_audit_check.py` (perturbation audit); `rack_study.sh`, `rack_summarize.py`, `rescue_modes.py` |
| Noise steering ([noise-steering.md](../docs/noise-steering.md)) | `passk.sh`, `passk_summary.py` (go/no-go pass@K check); `steer_study.sh`, `steer_summarize.py`, `steer_diag.py` |
| Fixed-noise search ([noise-search.md](../docs/noise-search.md)) | `search_study.sh` (all three stages), `search_select.py` (selection rules fixed before results), `search_summarize.py`, `search_extra.py` (exploratory), `exact_tests.py`, `fake_data.py` (dry run of the selection and summary code) |

The training and evaluation code these scripts call is in `scripts/` and `src/vla_rl/`:
`train_residual.py`, `eval_study.py`, `audit_task_interfaces.py`, `train_steering.py` and
`eval_steering.py`.

`python exact_tests.py` checks the exact tests against brute-force enumeration.
