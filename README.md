# VLA-RL

Simulation-only research on frozen vision-language-action policies with learned
residual control in RoboCasa, using the PandaOmron robot.

**Research question:** Does training a residual RL policy across varied physical
conditions improve unseen household interactions, and what failures remain when
the residual receives accurate object state?

The experiment compares frozen SmolVLA, SmolVLA plus nominally trained residual
TD3, and SmolVLA plus physics-randomized residual TD3. The contribution must be
a measured experimental finding. Combining these existing methods or measuring
harmful corrections is not itself a novelty claim.

## Toaster-door closing study

**Frozen-policy baseline across scenes.** In nominal physics, frozen SmolVLA closed the toaster door in **2/30 episodes (6.7%)** across scene seeds 1000–1029. Seeds 1004 and 1011 succeeded. We selected scene 1011 for single-scene residual training after observing a successful push against the door.

**Matched baseline on scene 1011.** With the initial simulator state fixed and policy seeds 210–239 varied, frozen SmolVLA closed the door in **1/30** trials and SmolVLA with nominal-trained TD3 closed it in **12/30**. Both succeeded on policy seed 226. TD3 closed the door on 11 additional trials.

**Environmental changes on scene 1011.** Each cell reports successful closures out of 15 and mean final door openness (0 is closed). Each method used the same policy seeds 210–224, target split, 450-step limit, and native RoboCasa success criterion. The nominal row reuses that subset of the matched trials for the frozen and nominal-trained policies. The frozen policy's sole success in the full matched run was outside this subset.

| Condition | Frozen SmolVLA | SmolVLA + nominal-trained TD3 | SmolVLA + physics-trained TD3 |
|---|---:|---:|---:|
| Nominal | 0/15 · 1.000 | 6/15 · 0.485 | 1/15 · 0.771 |
| High hinge resistance | 0/15 · 1.000 | 4/15 · 0.467 | 0/15 · 0.780 |
| Low contact friction | 0/15 · 1.000 | 5/15 · 0.546 | 0/15 · 0.844 |
| Dim lighting | 0/15 · 1.000 | 3/15 · 0.651 | 0/15 · 0.820 |
| Texture tint | 0/15 · 0.936 | 6/15 · 0.363 | 2/15 · 0.701 |

Across the four changed conditions, nominal-trained TD3 closed the door in **18/60** trials, physics-trained TD3 in **2/60**, and frozen SmolVLA in **0/60**. Nominal-trained TD3 also achieved the lowest mean final openness in all five conditions. These results characterize the selected checkpoints on one training scene. Generalization to other toaster placements remains untested.

The residual observes door pose relative to the hand, hinge velocity, and openness. It applies bounded corrections to the six arm-action components. Training rewards progress toward closure and native success, and penalizes large corrections and abrupt changes. The physics-trained run varies toaster-hinge damping, hinge friction loss, and contact friction on the door and gripper at reset. The single-scene tuning entry point is [tune_toaster_1011.py](scripts/tune_toaster_1011.py). The matrix uses [eval_study.py](scripts/eval_study.py) with one episode per scene seed and an explicit list of policy seeds.

## Dishwasher tasks

Use **`LoadDishwasher`** for the dishwasher experiment with frozen SmolVLA plus
bounded residual TD3. Native RoboCasa loads a **cup and bowl**, then closes the
dishwasher; it is not a single-plate task. The loading interface uses 85 residual
inputs, Objaverse assets and the native 1,800-step horizon. Native success remains
unchanged. Rack sliding remains available separately.

See [dishwasher loading setup and commands](docs/dishwasher-loading.md) for the
team handoff. This adds a runnable task integration, not a trained competent
loading policy. Loading physics randomization remains disabled pending validation.

For the rack push-in run, see the [team setup guide](docs/team-environments.md).

## Shlok's studies: dishwasher, rack and SmolVLA noise

These studies are separate from the team's studies in this README and do not change them.

- **Code:** they add new files and opt-in options only. Team defaults are unchanged.
  - `dishwasher_object_centric` and `rack_object_centric` observation modes.
  - `--loading-reward staged`.
  - An optional noise argument for frozen SmolVLA (`src/vla_rl/noise_steering.py`,
    `scripts/train_steering.py`, `scripts/eval_steering.py`).
- **Method:** each write-up states its plan before its results.

| Study | Result | Write-up |
| --- | --- | --- |
| LoadDishwasher residual TD3 (network, algorithm and hyperparameters matched to the fridge study) | No improvement over frozen SmolVLA. On 15 held-out scenes: frozen 1/15, nominal residual 2/15, physics-randomized residual 1/15 (all paired p = 1.0). The bottleneck is SmolVLA's dish grasping. | [dishwasher-loading-study.md](docs/dishwasher-loading-study.md) |
| SlideDishwasherRack pull-out residual TD3 (same setup) | No improvement. On 15 held-out scenes: frozen 5/15, nominal residual 2/15, physics-randomized residual 4/15. | [rack-push.md](docs/rack-push.md) |
| Noise steering on the rack (TD3 choosing SmolVLA's flow-matching noise) | No improvement: 2/15 vs frozen 5/15. Frozen SmolVLA's 5/15 came from a lucky noise seed; over noise seeds 0–7 it averaged 17%. | [noise-steering.md](docs/noise-steering.md) |
| One fixed noise chosen by search, rack (pre-registered) | The selected noise solved 12/30 fresh scenes vs 9.0 expected from random noise (p = 0.13, not significant). Noise quality is real: four random fixed noises solved 13%–50% of the same 30 scenes (p = 0.002). | [noise-search.md](docs/noise-search.md) |

**Main finding:** the fixed noise sequence that frozen SmolVLA samples is a large factor in its
success, and it holds across scenes. Four random noise sequences solved 13% to 50% of the same 30
rack scenes (p = 0.002), a spread as large as any residual effect measured here. Comparisons of
policies built on SmolVLA should therefore average over several noise seeds.

## What runs today

- **Pretrained policy:** `lerobot/smolvla_robocasa`, kept frozen during TD3 training.
  Running inference does not fine-tune SmolVLA.
- **Residual:** six bounded arm corrections at action indices `5:11`, with default
  scale 0.1. SmolVLA retains base movement, control mode, and gripper control.
- **Observation:** 59 values by default: proprioception, pending VLA action,
  chunk position, and simulator-ground-truth fridge geometry. Legacy 29-input
  checkpoints require explicit `--observation-mode proprio`.
- **Current task:** CloseFridge, using native success and a 900-step horizon.
- **Reproducibility:** separate simulator, policy, and learner RNG streams;
  repeated baseline evaluation; checkpoint contracts; source/version provenance;
  sampled physics logs; per-episode results and optional three-camera videos.

Ground-truth geometry is an intentional experimental condition, not evidence of
robustness to tracking errors. See [implementation and commands](docs/residual.md)
for the reward, observations, physics ranges, and validation limitations.

## Continuation status — 2026-11-24

- A 9,000-step nominal CloseFridge pilot completed 8,100 optimizer updates;
  SmolVLA remained frozen. It succeeded in 3 of 11 completed training episodes,
  all on initialization seed 201. This is not evidence of held-out improvement.
  See [training summary](docs/results/2026-11-24/learning-summary.json).
- Numeric model fingerprints and strict matched-outcome reports supplement XML
  hashes. A simulator-only replay found exact qpos/qvel and matching models,
  but repeated rendering of the same state can differ by one intensity level.
- Rack sliding and bottle sorting now have task-specific observations, rewards,
  diagnostics, and registered horizons (450 and 2,850 steps). Their physics
  randomization remains disabled until validated; live integration results are
  recorded separately from competence evaluations.
- Training saves intermediate checkpoints and learning curves. The latest suite
  contains 39 passing tests. The prior audit below is retained as history.

For a new checkout, initialize the pinned simulator dependencies with
`git submodule update --init --recursive`. Install the simulator assets separately.
The validated external LeRobot checkout is https://github.com/huggingface/lerobot.git
at revision `45a0756dfda4010eef6c0bfb2a95c5dd23c03fc6`; it remains outside Git under
`third_party/lerobot`. Full installation of the CUDA environment and model cache
is still required; submodule initialization alone is not a complete installation.

## Validation status

The 2026-11-23 audit established integration checks, not successful residual learning:

| Check | Observed result |
| --- | --- |
| Unit/integration suite | 31 tests passed |
| Same-seed reset audit after RNG fix | Exact qpos, qvel, and inspected numeric model arrays |
| Zero residual with recorded policy images | Exact actions and observed dynamics for 60 steps |
| Strict live-image zero residual | Failed on small rendering differences; end-to-end equivalence remains unresolved |
| Randomized TD3 smoke run | 128 steps, 96 optimizer updates, actor changed, SmolVLA frozen; zero complete episodes |
| Post-fix frozen baseline | 0/2 successes at 900 steps on simulator seed 100 and policy seed 0 |
| Final mean door openness in those repeats | 0.691 and 0.621 (lower is better) |

The small sample cannot establish general task competence or residual efficacy.
The recorded-image check isolates wrapper behavior; it is not an end-to-end
equivalence pass. Identical seeds alone do not guarantee identical rendered
trajectories. XML hash differences can also reflect serialization changes, so
inspect numeric model arrays before attributing a mismatch to physical state.

Compact [audit reports](docs/results/2026-11-23) are versioned for this handoff.
Full `runs/` outputs, videos, model weights, and downloaded assets remain local
and ignored by Git. Their original locations appear in the reports.

## Quick start

Use the configured `vla-rl` environment with CUDA, RoboCasa/robosuite assets,
editable LeRobot, and cached SmolVLA dependencies. This is not a standalone
standard-library project. On the validated Windows machine:

```powershell
Set-Location 'C:\Users\Joshua\PycharmProjects\VLA-RL'
$python = 'C:\Users\Joshua\miniconda3\envs\vla-rl\python.exe'
& $python -m unittest discover -s tests -v
& $python scripts/audit_resets.py --seed 100 --output runs/reset-audit-new
& $python scripts/eval_study.py --method base_vla --seeds 100 --policy-seeds 0 1 --repeats 2 --horizon 900 --save-video --output runs/base-new
```

Each invocation should use a fresh output directory. On another machine, adapt
the paths and use its configured Python interpreter. Checkpoint loading is
offline by default. Supply `--checkpoint <snapshot-directory>` when necessary.
The validated snapshot is `f7af588d11e30b0069f200792fb285904b74c80b`.
Dependency versions and source revisions from the baseline audit are included in
the versioned provenance report; assets and dependencies must be installed separately.

For a bounded training integration check:

```powershell
& $python scripts/train_residual.py --mode train --steps 128 --learning-starts 32 --batch-size 16 --horizon 900 --perturbation phys_random_train --output runs/integration-new
```

This deliberately short run tests optimizer updates and frozen weights. Use the
[full training and shared evaluation commands](docs/residual.md#training-and-shared-evaluation)
for candidate nominal/randomized experiments; their budgets are not validated
learning-quality settings. The same evaluation entry point supports `base_vla`
and `residual_td3 --model-path <td3.zip>`.

## Next research steps

1. Resolve or quantify live-rendering variability and strengthen matching checks
   before interpreting paired rescue/harm outcomes.
2. Establish full-task CloseFridge learning curves and held-out performance, with
   equal budgets and multiple independent learner seeds. Keep debugging curricula
   separate from full-task results.
3. Add task-specific dishwasher and bottle-sorting observations, rewards, and
   diagnostics. Coverage is verified for SlideDishwasherRack, LoadDishwasher,
   and RecycleBottlesByType in the checkpoint's training metadata; competence is
   not verified. These tasks are not equivalent to trash-lid manipulation.
4. Validate task-relevant physical perturbations and feasibility, then run held-out
   severity sweeps and report uncertainty across training runs.

See [checkpoint task coverage](docs/checkpoint_task_coverage.json) for source and
metadata identifiers. CloseDishwasher exists locally but is absent from that
checkpoint's task list. No environment success definition should be changed.

## Repository guide and handoff notes

| Location | Purpose |
| --- | --- |
| `src/vla_rl/` | Frozen policy, residual wrapper, rewards, physics, observations, seeding, provenance |
| `scripts/train_residual.py` | Reward/zero checks and TD3 training |
| `scripts/eval_study.py` | Frozen/residual evaluation, repeats, reports, videos |
| `scripts/audit_resets.py` | Numeric simulator reset and XML comparison |
| `scripts/summarize_audit.py` | Baseline CSV table and repeat-variability plot |
| `tests/` | Behavioral and integration regression checks |
| `docs/residual.md` | Detailed current protocol, commands, and limitations |
| `docs/results/2026-11-23/` | Small handoff evidence snapshots |

Older tracking-fault, temporal-gating, camera-corruption, and alternative-task
plans are historical, including the older configs and documents not linked as
the current protocol above. Previous README and residual instructions are
preserved in `docs/history/`.

The local RoboCasa checkout has pre-existing asset working-tree changes. They
are not part of this parent-repository commit; the pinned dependency revision
is unchanged. Downloaded LeRobot and simulator assets are also not bundled.


## What runs today

- **Pretrained policy:** `lerobot/smolvla_robocasa`, kept frozen during TD3
  training. Running inference does not fine-tune SmolVLA.
- **Algorithm:** Object-Centric Residual TD3 (`--algo oc_td3`, based on Kim et
  al., 2026) with critic warmup, 3-step TD returns, offline/online replay
  mixing, L2 residual action regularization (`--oc-l2-reg`), clipped Gaussian
  exploration noise, and training-time 6-DoF pose noise/dropout augmentation.
- **Residual:** Six bounded arm corrections at action indices `5:11`, with
  default scale `0.15`. SmolVLA retains base movement, control mode, and gripper
  control.
- **Observation (`CloseFridge`):** `--observation-mode fridge_object_centric`
  (43 values total: 16 proprioception + 12 pending VLA action + 1 chunk
  position + 14 object-centric relative 6-DoF door poses `[p_rel(3), q_rel_wxyz(4)]`
  across two door slots, zero-padded for 1-door fridges).
- **Deployment safety (Algorithm 2):** `--method confidence_gate` zeros out the
  object-pose input when pose confidence drops below `--pose-conf-threshold`
  (default `0.5`), falling back on proprioception and the frozen base VLA.
- **Reproducibility:** Separate simulator, policy, and learner RNG streams;
  checkpoint contracts (`run_config.json`); source/version provenance; numeric
  MuJoCo model fingerprints (`initial_numeric_model`); sampled physics logs;
  per-episode JSONL outputs; paired statistical comparisons; and optional
  three-camera rollout videos.

## CloseFridge 1-Door TD3 Study

### Scope and Perturbations Tested

Training and evaluation focus on **single-door fridges** to avoid opposing-hinge
gradient conflicts observed across mixed 1-door/2-door layouts. Both residual
policies were trained for 24,000 environment steps on 10 single-door seeds
(`0, 1, 4, 5, 6, 7, 8, 9, 14, 21`) and evaluated on 15 held-out single-door
seeds (`200000..202004`) across five environment conditions plus a 3-way
pose-fault ablation:

| Condition | Category | MuJoCo / Estimator Perturbation | What It Tests |
| --- | --- | --- | --- |
| `nominal` | Baseline | Unmodified physics and visuals | Held-out generalization under standard kitchen dynamics |
| `heldout_high_resistance` | Physical | `dof_damping = 3.0`, `dof_frictionloss = 2.5` on fridge hinge DOFs | Stiff/heavy hinges requiring sustained follow-through pushing force |
| `heldout_low_friction` | Physical | Scaled `geom_friction` across 120 door and gripper contact geoms | Slippery door/finger contact testing push alignment and slip recovery |
| `heldout_dim_lighting` | Visual | `light_intensity_scale = 0.35` (`light_pos`, `light_diffuse`, `light_ambient` only) | Sensitivity of frozen VLA vs. pose-conditioned residual to dark lighting |
| `heldout_texture_tint` | Visual | `color_shift_strength = 0.45` (`mat_rgba`, `geom_rgba` only) | Sensitivity to appearance/color shift with identical physics |
| `wrong_object` (on `1door-phys`) | Pose Fault | ~0.74 m pose error (`ungated`, `calibrated` gate, `silent` high-conf gate) | Algorithm 2 fallback behavior under corrupted 6-DoF object tracking |

### 3 × 5 Perturbation Matrix (15 Held-Out 1-Door Seeds)

Each cell reports **Success Rate (pass/15) | Mean Final Door Openness** (lower
openness is better; `0.0` is fully shut). Residual policies use `td3_step_24000.zip`
with `--method confidence_gate --pose-conf-threshold 0.5`.

| Condition | Type | `base_vla` | `1door-nom` | `1door-phys` |
| --- | --- | :---: | :---: | :---: |
| `nominal` | Baseline | 13.3% (2/15) \| 0.599 | 33.3% (5/15) \| 0.384 | **46.7% (7/15)** \| **0.332** |
| `heldout_high_resistance` | Physical | 13.3% (2/15) \| 0.625 | 13.3% (2/15) \| 0.496 | **40.0% (6/15)** \| **0.447** |
| `heldout_low_friction` | Physical | **46.7% (7/15)** \| 0.433 | 26.7% (4/15) \| 0.508 | 40.0% (6/15) \| **0.351** |
| `heldout_dim_lighting` | Visual | 40.0% (6/15) \| 0.454 | **46.7% (7/15)** \| **0.195** | 33.3% (5/15) \| 0.308 |
| `heldout_texture_tint` | Visual | 53.3% (8/15) \| 0.431 | **60.0% (9/15)** \| **0.276** | 46.7% (7/15) \| 0.400 |

### Algorithm 2 Pose-Fault Ablation (`1door-phys`, `nominal`, `wrong_object`)

| Variant | Success | Final Openness ↓ | Dropped Steps / Ep | Mean Conf | Mean Pos Error |
| --- | :---: | :---: | :---: | :---: | :---: |
| Clean `1door-phys` | **46.7% (7/15)** | **0.332** | 0.0 / 682.5 | 1.00 | 0.000 m |
| `residual_td3` (`ungated`) | 33.3% (5/15) | 0.468 | 0.0 / 751.9 | 0.00 | 0.734 m |
| `confidence_gate` (`silent`) | 33.3% (5/15) | 0.478 | 0.0 / 782.3 | 0.95 | 0.748 m |
| `confidence_gate` (`calibrated`) | 13.3% (2/15) | 0.536 | 836.8 / 836.8 | 0.00 | 0.746 m |
| Clean `base_vla` (floor) | 13.3% (2/15) | 0.599 | — | — | — |

### Key Findings and Verification

- **Reset and perturbation isolation verified:** All 18 evaluation runs logged
  `15/15` single-door episodes and `15/15` identical initial states
  (`initial_openness = 0.9409`). Numeric MuJoCo field diffs confirmed zero
  physics changes on visual presets (`dim_lighting` only mutated `light_*`;
  `texture_tint` only mutated `mat_rgba`/`geom_rgba`) and strict target-field
  isolation on physical presets.
- **Physics randomization prevents collapse under stiff hinges:** On
  `heldout_high_resistance`, `1door-nom` drops back to the `base_vla` floor
  (`13.3%`), whereas `1door-phys` holds `40.0%` (3× higher) with the lowest
  final openness (`0.447`).
- **Regularization and uniformity of `1door-phys`:** Even on `nominal`,
  `1door-phys` outperforms `1door-nom` (`46.7%` vs. `33.3%`, 6 rescues / 1
  near-miss regression at `0.0078` openness, zero saturation) using smaller
  corrections (`||corr|| = 0.0380` vs. `0.0641`) and fewer contact-loss events
  (`11.60` vs. `17.47`). Across all five conditions, `1door-phys` stays in a
  tight `33.3%–46.7%` band and achieves the lowest final openness on every
  physical condition (`nominal`, `high_resistance`, `low_friction`).
- **Nom vs. Phys trade-off on visual shifts:** Because physics remains nominal
  under purely visual perturbations, `1door-nom` peaks on `dim_lighting`
  (`46.7%`, openness `0.195`) and `texture_tint` (`60.0%`, openness `0.276`).
  Frozen SmolVLA itself is sensitive to lighting/color shifts (breaking stalls
  on several seeds), while both pose-conditioned residuals still close doors
  further than `base_vla` on every condition.
- **Conservative gating vs. regularized resilience:** Under 100% `wrong_object`
  corruption, `calibrated` gating drops every step (`836.8/836.8`) and
  guarantees fallback to the `base_vla` safety floor (`13.3%`). Because
  `1door-phys` is L2-regularized (`oc-l2-reg = 1.0`), `ungated` and `silent`
  do not diverge and retain `33.3%` via proprioception and the base action.

## Running Tests and TD3 Commands

Activate the configured `vla-rl` environment (CUDA, RoboCasa/robosuite assets,
editable LeRobot, and cached offline SmolVLA snapshot
`f7af588d11e30b0069f200792fb285904b74c80b`). Each training or evaluation run
requires a fresh `--output` directory.

### 1. Run the Test Suite

```powershell
pytest tests/


2. Train 1-Door Object-Centric Residual TD3
Nominal physics (1door-nom):

PowerShell
python scripts/train_residual.py --mode train --algo oc_td3 --task CloseFridge --observation-mode fridge_object_centric --train-seeds 0 1 4 5 6 7 8 9 14 21 --scale 0.15 --learning-starts 3000 --oc-critic-warmup 2500 --oc-actor-lr 1e-5 --oc-l2-reg 1.0 --oc-explore-noise 0.05 --gradient-steps 1 --checkpoint-every 6000 --steps 24000 --output runs/oc-td3-close-fridge-1door-nom --seed 0
Randomized physics (1door-phys):

PowerShell
python scripts/train_residual.py --mode train --algo oc_td3 --task CloseFridge --perturbation phys_random_train --observation-mode fridge_object_centric --train-seeds 0 1 4 5 6 7 8 9 14 21 --scale 0.15 --learning-starts 3000 --oc-critic-warmup 2500 --oc-actor-lr 1e-5 --oc-l2-reg 1.0 --oc-explore-noise 0.05 --gradient-steps 1 --checkpoint-every 6000 --steps 24000 --output runs/oc-td3-close-fridge-1door-phys --seed 0
(Optional reward/wrapper sanity checks: --mode reward-check and --mode zero-check.)

3. Evaluate the 3 × 5 Perturbation Matrix
PowerShell
$SEEDS = @(200000,200001,200007,200008,200009,200010,200012,200013,200015,200018,201000,201002,201003,201004,202004)$PRESETS = @("nominal", "heldout_high_resistance", "heldout_low_friction", "heldout_dim_lighting", "heldout_texture_tint")

foreach ($p in$PRESETS) {
    # Frozen base VLA
    python scripts/eval_study.py --task CloseFridge --perturbation $p --method base_vla --seeds $SEEDS --episodes-per-seed 1 --output "runs/eval-1door-base-$p"

    # Nominal residual TD3
    python scripts/eval_study.py --task CloseFridge --perturbation $p --method confidence_gate --model-path runs/oc-td3-close-fridge-1door-nom/td3_step_24000.zip --pose-conf-threshold 0.5 --seeds $SEEDS --episodes-per-seed 1 --output "runs/eval-1door-nom-$p"

    # Physics-randomized residual TD3
    python scripts/eval_study.py --task CloseFridge --perturbation $p --method confidence_gate --model-path runs/oc-td3-close-fridge-1door-phys/td3_step_24000.zip --pose-conf-threshold 0.5 --seeds $SEEDS --episodes-per-seed 1 --output "runs/eval-1door-phys-$p"
}
4. Evaluate Algorithm 2 Pose-Fault Ablation
PowerShell
$SEEDS = @(200000,200001,200007,200008,200009,200010,200012,200013,200015,200018,201000,201002,201003,201004,202004)$PHYS = "runs/oc-td3-close-fridge-1door-phys/td3_step_24000.zip"

# Ungated residual under wrong-object pose fault
python scripts/eval_study.py --task CloseFridge --perturbation nominal --method residual_td3 --model-path $PHYS --pose-fault wrong_object --pose-conf-mode calibrated --seeds$SEEDS --episodes-per-seed 1 --output runs/eval-1door-phys-fault-ungated

# Confidence-gated residual under calibrated fault (Algorithm 2)
python scripts/eval_study.py --task CloseFridge --perturbation nominal --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --pose-fault wrong_object --pose-conf-mode calibrated --seeds$SEEDS --episodes-per-seed 1 --output runs/eval-1door-phys-fault-gated

# Confidence-gated residual under silent fault (high-confidence bad pose)
python scripts/eval_study.py --task CloseFridge --perturbation nominal --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --pose-fault wrong_object --pose-conf-mode silent --seeds$SEEDS --episodes-per-seed 1 --output runs/eval-1door-phys-fault-silent
5. Run Paired Comparisons and Optional Rollout Videos
PowerShell
# Example paired comparisons (repeat for each perturbation preset or fault run)
python scripts/compare_paired_eval.py --base runs/eval-1door-base-nominal --candidate runs/eval-1door-nom-nominal --json-out runs/eval-1door-nom-nominal/vs_base.json
python scripts/compare_paired_eval.py --base runs/eval-1door-base-nominal --candidate runs/eval-1door-phys-nominal --json-out runs/eval-1door-phys-nominal/vs_base.json
python scripts/compare_paired_eval.py --base runs/eval-1door-phys-fault-ungated --candidate runs/eval-1door-phys-fault-gated --json-out runs/eval-1door-phys-fault-gated/vs_ungated.json

# Optional 3-camera MP4 rollout videos on rescue seeds
python scripts/eval_study.py --task CloseFridge --perturbation nominal --method base_vla --seeds 200001 200010 201003 --episodes-per-seed 1 --save-video --output runs/videos-1door-base-nominal
python scripts/eval_study.py --task CloseFridge --perturbation nominal --method confidence_gate --model-path runs/oc-td3-close-fridge-1door-phys/td3_step_24000.zip --pose-conf-threshold 0.5 --seeds 200001 200010 201003 --episodes-per-seed 1 --save-video --output runs/videos-1door-phys-nominal
