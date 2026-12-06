# LoadDishwasher: object-centric residual TD3 study

This mirrors the CloseFridge 1-door study in the README (same algorithm, same
hyperparameters, same 3 × 5 perturbation matrix, same Algorithm 2 pose-fault
ablation) on `LoadDishwasher`. Nothing about native RoboCasa success, objects,
instruction or horizon is changed.

## Exact task

The pinned native task starts with the door open and top rack extended, and
places a **cup (`dish0`) and a half-scale bowl (`dish1`)** on the counter.
Success requires both dishes to contact the top rack **and** the door to be
closed (native threshold 0.05). Horizon: **1,800 steps**. Assets: **Objaverse**
(Lightwheel lacks cup/bowl in the pinned registry). The SmolVLA checkpoint's
training metadata includes `LoadDishwasher`; that is coverage, not competence.

## Residual interface (`--observation-mode dishwasher_object_centric`, opt-in)

57 inputs = 16 proprioception + 12 pending VLA action + 1 chunk position +
**28 object-centric values**: four hand-frame 6-DoF poses `[p_rel(3), q_rel_wxyz(4)]`
in fixed order **cup, bowl, top-rack body, door body**. Pose-only, like the
fridge interface (no joint velocities or contact flags). The same Kim et al.
machinery applies unchanged: training-time hierarchical pose noise + 10% pose
dropout, evaluation-time `PoseFaultInjector`, and the Algorithm 2 confidence gate
(`--method confidence_gate`). The team's default for LoadDishwasher is still
the 85-input `task_ground_truth` interface ([team handoff](dishwasher-loading.md)), so every
command below passes `--observation-mode dishwasher_object_centric` explicitly. Evaluations
of a trained residual read the mode from the checkpoint's `run_config.json`.

Reward is unchanged (`TaskProgressReward`): `5 * (previous_error - error) +
10 * native_success - action_cost`, where `error` is the mean per-dish distance
to the rack origin + 0.25 (zero once a dish has native rack contact) plus
0.25 × door openness. It is a coarse progress proxy; success is always native.

### Opt-in staged training reward (`--loading-reward staged`)

Added after the first held-out nominal result (frozen base 1/15, nominal
residual 2/15, physics-randomized residual 1/15, no significant paired difference)
and diagnosed on training and validation seeds only:

- The residual barely moved from zero: training corrections stayed at the
  exploration-noise floor (~0.018), with 0.012 at evaluation, against 0.038–0.064
  for the fridge residuals.
- About half of the training episodes had total reward ≈ 0, and the gripper held
  a dish in only 2 of 52 training episodes. Most failures are SmolVLA grasp
  misses, which the proxy reward gives no signal for.
- On the training seeds the dishes rest about 0.5 m above the rack origin, so the
  proxy distance penalizes lifting a dish: about −0.25 reward for 10 cm.

The staged variant changes only the **training** reward:

- **Lift fix:** the distance term caps an unloaded dish's height at its resting
  height, so lifting is not penalized.
- **Stage shaping:** potential-based shaping `5·(γΦ(s')−Φ(s))` (policy-invariant,
  Ng et al. 1999), where Φ is the mean over dishes of a robosuite PickPlace-style
  stage value:
  - reach: `0.1·(1−tanh(10·d_hand))`;
  - grasped (RoboCasa `check_obj_grasped`): 0.35;
  - grasped and lifted 2 cm: 0.5;
  - touching the rack: 0.5.

Reported `task_error` and all evaluation metrics are unchanged, so runs stay
comparable. This is a **protocol deviation** from the original dishwasher reward.
Network, algorithm and every fridge-matched hyperparameter are unchanged.

**Outcome (2026-12-05): failed the pre-registered validation gate, so the held-out
seeds were not run.** The gate was fixed before any staged model existed: on
validation seeds 300000–300009, a staged model had to beat both the frozen base
and the original-reward residual of the same kind.

| Validation run | Successes | Dishes loaded (of 20) | Mean task error | Correction norm |
| --- | :---: | :---: | :---: | :---: |
| Base | 0/10 | 4 | 0.872 | — |
| Original-reward nominal residual | 0/10 | 7 | 0.735 | 0.010 |
| Original-reward physics-randomized residual | 0/10 | 7 | 0.734 | 0.012 |
| Staged nominal residual | 0/10 | 3 | 0.919 | 0.027 |
| Staged physics-randomized residual | 0/10 | 7 | 0.737 | 0.023 |

The staged reward roughly doubled the size of the residual's corrections, but did
not improve outcomes. Per-seed dish outcomes flip in both directions between
near-identical policies, so the effect is below the noise of a 10–15 seed
evaluation.

**Post-hoc follow-up (disclosed): earlier staged-nominal checkpoints.** On the
same 10 training scenes, the staged nominal run loaded 6 dishes on its first pass
and 1 on its last, which suggested training might be degrading it. So its 12k,
24k and 36k checkpoints were evaluated on the validation seeds only. The same
pass rule was written down before these evaluations ran. None passed:

| Staged nominal checkpoint | 12k | 24k | 36k | 48k |
| --- | :---: | :---: | :---: | :---: |
| Successes | 0/10 | 0/10 | 0/10 | 0/10 |
| Dishes loaded (of 20) | 6 | 7 | 6 | 3 |

Earlier checkpoints are no better than the original-reward residual (7 dishes).
The held-out seeds were not used for any of this. The validation edge over the
base (6–7 dishes vs 4) did not replicate on the held-out nominal seeds, where the
base loaded the most dishes (9, vs 8 and 6). It should therefore not be read as
a real effect.

**LoadDishwasher conclusion:** under the fridge-matched network, algorithm and
hyperparameters, the residual does not measurably improve frozen SmolVLA on
LoadDishwasher. This holds for the original reward on all five held-out
conditions (all paired p = 1.0), and for the staged reward and earlier checkpoints
on validation. The bottleneck is SmolVLA's dish grasping, which a small bounded
arm correction does not reliably fix. This contrasts with CloseFridge, a
single-contact push task, where the same residual helps.

## Physical / visual perturbations

Same presets and ranges as CloseFridge; only the targets are task-specific:

| Preset | LoadDishwasher target |
| --- | --- |
| `phys_random_train` | damping ×U(0.8, 1.8), frictionloss +U(0, 0.35), contact friction ×U(0.7, 1.4) on the targets below |
| `heldout_high_resistance` | dishwasher **door hinge and top-rack slide** DOFs: damping ×3.0, frictionloss +1.5 |
| `heldout_low_friction` | tangential friction ×0.35 on **dishwasher, cup, bowl and gripper** contact geoms |
| `heldout_dim_lighting` | `light_*` only (×0.35, position jitter 0.25) |
| `heldout_texture_tint` | `mat_rgba` / `geom_rgba` only (strength 0.45) |

Fridge targets are unchanged (dishes are only added when the task fixture is
the dishwasher). **Validate isolation and feasibility before training** (step 1).

## Commands (PowerShell, configured `vla-rl` environment, CUDA)

Use a fresh `--output` per run and one GPU job at a time.

```powershell
$TRAIN = @(0,1,2,3,4,5,6,7,8,9)
$SEEDS = @(200000,200001,200002,200003,200004,200005,200006,200007,200008,200009,200010,200011,200012,200013,200014)
$PRESETS = @("nominal","heldout_high_resistance","heldout_low_friction","heldout_dim_lighting","heldout_texture_tint")
```

### 1. Validate interface and perturbation isolation (no SmolVLA, minutes)

```powershell
pytest tests/
python scripts/audit_task_interfaces.py --task LoadDishwasher --observation-mode dishwasher_object_centric --seeds $TRAIN $SEEDS --output runs/dw-audit-nominal
foreach ($p in $PRESETS[1..4]) {
    python scripts/audit_task_interfaces.py --task LoadDishwasher --observation-mode dishwasher_object_centric --perturbation $p --seeds 0 200000 --output "runs/dw-audit-$p"
}
```

Check each `report.json`: every seed resets; `residual_observation_dim` is 57;
`hinge_joint_names` are exactly the dishwasher `door_joint` and `rack1_joint`;
`contact_geom_names` are only dishwasher, `dish0`/`dish1` and gripper geoms;
`changed_fields` lists only `dof_damping`/`dof_frictionloss` (high resistance),
only `geom_friction` (low friction), only `light_*` (dim lighting), only
`geom_rgba`/`mat_rgba` (texture tint). Drop any seed that fails to reset from
both lists before continuing, and keep train and held-out seeds disjoint.

### 2. Frozen base floor on held-out nominal (do this before training)

```powershell
python scripts/eval_study.py --task LoadDishwasher --perturbation nominal --method base_vla --observation-mode dishwasher_object_centric --seeds $SEEDS --episodes-per-seed 1 --output runs/dw-eval-base-nominal
```

If base SmolVLA succeeds on ~0/15 held-out seeds, a 0.15-scale arm residual
must create a two-object pick-and-place rather than rescue near-misses. Report
`final_task_error` and per-dish rack contacts as the continuous outcome in that case.

### 3. Train nominal and physics-randomized residuals (identical budgets)

48,000 steps ≈ 27 full-horizon episodes, the same episode count as the fridge
24,000-step runs at 900 steps; warmup is two base-VLA episodes.

```powershell
python scripts/train_residual.py --mode train --algo oc_td3 --task LoadDishwasher --observation-mode dishwasher_object_centric --train-seeds $TRAIN --scale 0.15 --learning-starts 3600 --oc-critic-warmup 2500 --oc-actor-lr 1e-5 --oc-l2-reg 1.0 --oc-explore-noise 0.05 --gradient-steps 1 --checkpoint-every 12000 --steps 48000 --output runs/oc-td3-load-dw-nom --seed 0
python scripts/train_residual.py --mode train --algo oc_td3 --task LoadDishwasher --perturbation phys_random_train --observation-mode dishwasher_object_centric --train-seeds $TRAIN --scale 0.15 --learning-starts 3600 --oc-critic-warmup 2500 --oc-actor-lr 1e-5 --oc-l2-reg 1.0 --oc-explore-noise 0.05 --gradient-steps 1 --checkpoint-every 12000 --steps 48000 --output runs/oc-td3-load-dw-phys --seed 0
python scripts/plot_learning.py runs/oc-td3-load-dw-nom
python scripts/plot_learning.py runs/oc-td3-load-dw-phys
```

Checkpoints land at `td3_step_<N>.zip`; evaluate the final one.

### 4. 3 × 5 perturbation matrix (15 held-out seeds)

```powershell
$NOM  = "runs/oc-td3-load-dw-nom/td3_step_48000.zip"
$PHYS = "runs/oc-td3-load-dw-phys/td3_step_48000.zip"
foreach ($p in $PRESETS) {
    if ($p -ne "nominal") { python scripts/eval_study.py --task LoadDishwasher --perturbation $p --method base_vla --observation-mode dishwasher_object_centric --seeds $SEEDS --episodes-per-seed 1 --output "runs/dw-eval-base-$p" }
    python scripts/eval_study.py --task LoadDishwasher --perturbation $p --method confidence_gate --model-path $NOM  --pose-conf-threshold 0.5 --seeds $SEEDS --episodes-per-seed 1 --output "runs/dw-eval-nom-$p"
    python scripts/eval_study.py --task LoadDishwasher --perturbation $p --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --seeds $SEEDS --episodes-per-seed 1 --output "runs/dw-eval-phys-$p"
}
```

### 5. Algorithm 2 pose-fault ablation (`phys`, nominal, `wrong_object`)

```powershell
python scripts/eval_study.py --task LoadDishwasher --method residual_td3    --model-path $PHYS --pose-fault wrong_object --pose-conf-mode calibrated --seeds $SEEDS --episodes-per-seed 1 --output runs/dw-eval-phys-fault-ungated
python scripts/eval_study.py --task LoadDishwasher --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --pose-fault wrong_object --pose-conf-mode calibrated --seeds $SEEDS --episodes-per-seed 1 --output runs/dw-eval-phys-fault-gated
python scripts/eval_study.py --task LoadDishwasher --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --pose-fault wrong_object --pose-conf-mode silent     --seeds $SEEDS --episodes-per-seed 1 --output runs/dw-eval-phys-fault-silent
```

### 6. Paired comparisons and videos

```powershell
foreach ($p in $PRESETS) {
    python scripts/compare_paired_eval.py --base "runs/dw-eval-base-$p" --candidate "runs/dw-eval-nom-$p"  --json-out "runs/dw-eval-nom-$p/vs_base.json"
    python scripts/compare_paired_eval.py --base "runs/dw-eval-base-$p" --candidate "runs/dw-eval-phys-$p" --json-out "runs/dw-eval-phys-$p/vs_base.json"
}
python scripts/compare_paired_eval.py --base runs/dw-eval-phys-fault-ungated --candidate runs/dw-eval-phys-fault-gated --json-out runs/dw-eval-phys-fault-gated/vs_ungated.json
python scripts/eval_study.py --task LoadDishwasher --method base_vla --observation-mode dishwasher_object_centric --seeds 200001 200003 200004 --episodes-per-seed 1 --save-video --output runs/dw-videos-base-nominal
python scripts/eval_study.py --task LoadDishwasher --method confidence_gate --model-path $PHYS --pose-conf-threshold 0.5 --seeds 200001 200003 200004 --episodes-per-seed 1 --save-video --output runs/dw-videos-phys-nominal
```

Video seeds were picked from the frozen baseline before any residual was
evaluated: 200001 (one dish loaded), 200003 (both dishes loaded, door left
open), 200004 (the only base success).

`compare_paired_eval.py` also prints an `initial_model` match count based on a
hash of MuJoCo's XML text. That hash is unstable under MuJoCo's XML cache: it
differs even between two `base_vla` runs of the same seed. Use the numeric model
identity (`initial_numeric_model.sha256` in `episodes.jsonl`) together with
`initial_state_sha256` as the pairing check.

For LoadDishwasher, `final_openness` in these reports is dishwasher door
openness; `final_task_error` and `diagnostics.dish_rack_contacts` in
`episodes.jsonl` show partial loading progress.

## Validation status

- Unit tests (mocked kitchen) cover the 28-value pose layout, augmentation,
  wrong-object faults with calibrated/silent confidence and gating on all four
  slots, observation-mode/task guards, and perturbation targets (dishwasher door
  and rack DOFs; dishwasher, dish and gripper geoms; fridge targets unchanged).
- Step 1 audit (2026-12-04, Linux, RTX 4080 SUPER): all 25 train and held-out
  seeds reset with a 57-dim residual observation and no initial success.
  `heldout_high_resistance` changed only `dof_damping`/`dof_frictionloss` on
  `door_joint` and `rack1_joint`. `heldout_low_friction` changed only
  `geom_friction` on dishwasher, `dish0`, `dish1` and gripper geoms. The two
  visual presets changed only `light_*` or `geom_rgba`/`mat_rgba`. The
  native door `frictionloss` is already 10.0 (rack 1.0), so `+1.5` is a milder
  relative increase than on the fridge hinge.
- Step 2 frozen base, held-out nominal: **1/15** (seed 200004), mean final task
  error 0.760, mean 0.60 of 2 dishes in the rack. Seed 200003 loaded both dishes
  but left the door open; six other seeds loaded one dish. The base therefore
  produces near-misses for the residual to rescue, as on CloseFridge (2/15).
- An end-to-end smoke run (200-step horizon: `phys_random_train` training, then
  checkpoint, then `base_vla`, `confidence_gate` with video, and `residual_td3`
  with `wrong_object` evaluations, then paired comparison and learning plot)
  completed without errors.
- Steps 3–6 were launched on 2026-12-04; no residual results exist until they finish.
