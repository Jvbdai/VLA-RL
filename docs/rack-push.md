# SlideDishwasherRack study (pull-out direction)

Written 2026-12-05 before any training or held-out rollout on this task. The plan
named push-in first. The competence screen below moved the study to pull-out, using
the fallback written into this plan before the screen ran.

## Why this task

The LoadDishwasher residual did not beat frozen SmolVLA (see
[dishwasher-loading-study.md](dishwasher-loading-study.md)). The diagnosis was that loading is
bottlenecked by SmolVLA's dish grasps, which a small bounded arm correction does not
reliably fix. The same residual did help on CloseFridge, a push task: a small
correction changes how far a door ends up pushed.

**SlideDishwasherRack push-in** is the closest supported push task:
- The rack starts fully out and must be pushed in to at most 5% of its travel (native success).
- It is in SmolVLA's training data (`docs/checkpoint_task_coverage.json`).
- It uses the dishwasher fixture already set up on the GPU machine.
- It has a 450-step horizon.
- Its progress signal (remaining rack travel) is dense and directly tied to the arm's pushing.

The same residual on a push task tests whether the fridge result transfers.

## Design

Everything except the task-specific interface is the CloseFridge 1-door study,
unchanged: the same network, `oc_td3` algorithm and hyperparameters, and the same 24,000
steps:

```
--scale 0.15 --learning-starts 3000 --oc-critic-warmup 2500 --oc-actor-lr 1e-5 --oc-l2-reg 1.0
--oc-explore-noise 0.05 --gradient-steps 1 --checkpoint-every 6000 --steps 24000 --seed 0
```

- **Observation:** `rack_object_centric`, with 2 hand-frame 6-DoF slots (rack body, door
  body) = 14 values. That is the same size as the fridge's 2-door observation, so the
  network input (43 values) matches CloseFridge exactly. It uses the same pose noise and
  dropout augmentation, confidence gate and pose faults.
- **Training reward:** the repo's existing `TaskProgressReward` for this task:
  `5·Δ(remaining rack travel) + 10·success − action cost`. It is unchanged.
- **Direction:** RoboCasa picks push-in or pull-out per seed. The pose-only observation
  does not encode the target, so, as with the fridge study's 1-door seeds, the study
  uses push-in seeds only.
- **Seeds:** chosen from a direction probe (initial state only, before any rollout) by
  a fixed rule (`rack_seeds.py`):
  - training: the first 10 push-in seeds in 0–39;
  - validation: the first 10 in 300000–300029;
  - held-out: the first 15 in 200000–200039.
  
  Seeds already successful at reset are excluded. Video seeds are the first 3 held-out seeds.
- **Perturbations:** the same presets as the other studies. The task uses the
  dishwasher targets (door hinge and rack slide joints; dishwasher and gripper
  contact geoms). Isolation is audited live before training.
- **Models:** nominal (`oc-td3-rack-nom`) and physics-randomized (`oc-td3-rack-phys`,
  `phys_random_train`). The **final 24k checkpoint** is used and nothing is selected.

## Competence screen (before training)

Frozen SmolVLA runs on the 10 validation push-in seeds. Proceed if it succeeds on 1–8
of them, which leaves room to help without being hopeless. If it is outside that range,
screen pull-out seeds the same way and use that direction if its rate is in range.
Otherwise proceed with push-in and report the screen.

### Screen outcome (2026-12-05, 4:40–4:57 am)

- **Push-in:** frozen SmolVLA succeeded on **0/10** validation seeds (300000, 300004,
  300005, 300007, 300009, 300010, 300011, 300014, 300015, 300020). The rack barely
  moved: final remaining travel was 0.75–1.0, despite 60–150 steps of gripper-dishwasher
  contact. On seed 300004 SmolVLA pulled a partly retracted rack fully out, apparently
  confusing the direction. The task label it is conditioned on (`SlideDishwasherRack`)
  does not name a direction.
- **Pull-out:** frozen SmolVLA succeeded on **6/10** validation seeds (300001, 300002,
  300003, 300006, 300008, 300012, 300013, 300016, 300017, 300018), in 229–316 steps.
  Of the failures, 2 never moved the rack (remaining 0.5) and 2 pushed it the wrong
  way (remaining 0.60 and 0.71).
- So the study uses **pull-out**, with seeds chosen by the same fixed rule
  (`rack_seeds.py pull`):
  - training: 2 7 12 14 15 17 20 21 22 23;
  - validation: the 10 screen seeds;
  - held-out: 200000 200003 200005 200006 200009 200010 200011 200012 200013 200016
    200017 200018 200019 200020 200022;
  - videos: 200000 200003 200005.
- Everything else in this plan is unchanged. Pull-out success is rack position ≥ 0.95
  from a 0.5 start, and the training reward is progress toward full extension.

## Pre-registered analysis

- **Primary:** native success on the 15 held-out seeds (pull-out, per the screen), nominal condition. Each
  residual is compared with frozen SmolVLA by exact McNemar on the paired outcomes.
  Pairing is checked by numeric MuJoCo model and initial-state hashes.
- **Secondary:**
  - final remaining rack travel (lower is better);
  - the 4 held-out perturbation conditions;
  - the `wrong_object` pose-fault ablation (ungated, gated calibrated, gated silent);
  - correction norms and learning curves.
- With 15 seeds, p < 0.05 needs at least 6 more rescues than regressions. Smaller
  gains are reported as estimates, not as significant.

## Running

On the GPU machine: `rack_study.sh` (resumable, 3 workers). The summary is written to
`runs/rack/rack-summary.md`.

## Results (2026-12-05; study ran 4:57–7:06 am)

All 20 jobs completed with no failures. Pairing integrity holds on every comparison:
numeric MuJoCo model and initial state identical to `base_vla` on 15/15 seeds, for all 10
model-vs-base comparisons. Models are the final 24k checkpoints; nothing was selected.

### Primary: nominal held-out pull-out (15 seeds)

| Policy | Successes | Mean final remaining travel ↓ | vs frozen SmolVLA (paired) |
| --- | :---: | :---: | --- |
| Frozen SmolVLA | 5/15 | 0.455 | — |
| Nominal residual | 2/15 | 0.474 | 1 rescue (200009), 4 regressions; exact McNemar p = 0.375 |
| Physics-randomized residual | 4/15 | 0.532 | 1 rescue (200006), 2 regressions; p = 1.0 |

**Neither residual improves on frozen SmolVLA.** Neither difference is significant: the
pre-registered bar of 6 more rescues than regressions was not approached in either
direction.

### Secondary: all five conditions

Each cell shows successes/15 and mean final remaining travel.

| Condition | Frozen SmolVLA | Nominal residual | Physics-randomized residual |
| --- | :---: | :---: | :---: |
| nominal | 5 · 0.455 | 2 · 0.474 | 4 · 0.532 |
| heldout_high_resistance | 5 · 0.416 | 4 · 0.422 | 5 · 0.372 |
| heldout_low_friction | 5 · 0.484 | 2 · 0.479 | 4 · 0.442 |
| heldout_dim_lighting | 5 · 0.485 | 3 · 0.475 | 3 · 0.527 |
| heldout_texture_tint | 3 · 0.585 | 1 · 0.576 | 6 · 0.437 |

- **No condition is significant.** The smallest p-value is 0.375.
- **Physics-randomized residual vs frozen SmolVLA:**
  - texture tint: 6 vs 3 (4 rescues, 1 regression);
  - high resistance: 5 vs 5;
  - low friction: 4 vs 5;
  - dim lighting: 3 vs 5.
- **Nominal residual:** below frozen SmolVLA in all five conditions.
- **Exploratory, not pre-registered:** pooling the five conditions gives frozen SmolVLA
  23/75, nominal 12/75 and physics-randomized 22/75.
  - Nominal vs base: 6 rescues against 17 regressions, exact McNemar p = 0.035.
  - Physics-randomized vs base: 10 against 11, p = 1.0.
  - The five conditions reuse the same 15 seeds, so these 75 pairs are not independent and
    the pooled p-value is optimistic. Read it as a hint that the nominal residual is harmful,
    not as a finding.

### Pose-fault ablation (physics-randomized residual, nominal, `wrong_object`)

| Variant | Successes | Mean final remaining travel ↓ | Mean correction norm |
| --- | :---: | :---: | :---: |
| Clean | 4/15 | 0.532 | 0.064 |
| Ungated (`residual_td3`) | 0/15 | 0.558 | 0.098 |
| Gated, calibrated confidence | 4/15 | **0.378** | 0.084 |
| Gated, silent (overconfident) | 0/15 | 0.558 | 0.098 |
| Frozen SmolVLA | 5/15 | 0.455 | — |

- **Corrupted poses make the residual harmful:** 0/15, below SmolVLA alone.
- **The calibrated gate recovers the clean result:** 4/15 against ungated, with 4 rescues and
  0 regressions. That is not significant (p = 0.125).
- **The silent gate never fires,** so it is identical to ungated, as designed.
- **Contrast with CloseFridge,** where the calibrated gate fell to the base floor and the
  ungated residual kept 33%.

### Failure analysis and learning

- **The dominant failure is a discrete direction error,** pushing the rack in instead of
  pulling it out. It accounts for about a third of episodes for every policy (pooled
  pushed-in counts: base 23, nominal 22, physics-randomized 22). A further 26–32 episodes
  leave the rack unmoved. The residuals did not reduce either failure type, and added
  "partial pull" failures (base 1, nominal 9, physics-randomized 5).
- **The residual did learn, unlike on LoadDishwasher.**
  - Training corrections grew from the 0.016 exploration-noise floor to about 0.06.
  - Evaluation corrections were 0.064 (physics-randomized) and 0.096 (nominal), at or above
    the fridge's 0.038–0.064, with zero saturation.
  - Physics-randomized training success rose by thirds of training: 2/19, 3/20, 7/20.
    Nominal stayed flat: 3/19, 2/19, 4/19.
  - Losses stayed bounded: critic spikes around step 18k recovered, and actor loss fell steadily.
- **What it learned did not transfer.** It looks like overfitting to 10 training scenes
  whose base difficulty differs from the held-out set. Larger corrections (nominal) went
  with more regressions.

### Comparison across tasks and interpretation

| Task | Frozen SmolVLA | Best residual | Residual learned? |
| --- | :---: | :---: | --- |
| CloseFridge (teammate, README) | 2/15 | 7/15 (physics-randomized) | yes |
| LoadDishwasher | 1/15 | 2/15 (nominal, p = 1.0) | no: corrections at the noise floor |
| SlideDishwasherRack pull-out | 5/15 | 4/15 (physics-randomized, p = 1.0) | yes: corrections 0.06–0.10 |

**Interpretation** (a hypothesis from three tasks, not a tested claim): the same bounded arm
residual helps when the base policy's failures are continuous shortfalls (a fridge door not
pushed far enough). It does not help when they are discrete mode errors: a missed grasp
(dishwasher), or the wrong slide direction (rack, where the task label does not name the
direction).

**Mode flips (exploratory, pooled over the five conditions; added after the results).**
- **Almost every base failure is a mode error:** 51 of 52 base failures are push-ins (25)
  or an unmoved rack (26). Only 1 is a partial pull, i.e. a shortfall.
- **The residual does change modes, but in both directions:**
  - Physics-randomized: 9 base push-ins became successes, while 7 base successes became push-ins.
  - Nominal: 4 push-ins rescued; 11 successes became push-ins.
- **So the direction is fragile:** small action changes flip it. A ±0.15 correction is
  enough to change the mode, but the residual does not pick the right one systematically.
- Computed by `rescue_modes.py` on the GPU machine. Thresholds: rack position < 0.47 counts
  as pushed in; 0.47–0.53 counts as unmoved.

### Added later: frozen SmolVLA's 5/15 is a lucky noise seed

This study evaluated every method at noise seed 0 only. A later run
([noise-steering.md](noise-steering.md)) evaluated frozen SmolVLA on the same 15 held-out
nominal scenes with noise seeds 1–7:
- **Seed 0 is the best of the 8 seeds:** successes per seed were 5, 4, 2, 1, 3, 1, 3 and 1
  (out of 15), for an average of 17%.
- **Neither residual differs from that average:** nominal 2/15 and physics-randomized 4/15
  (binomial p ≥ 0.3).
- **The regressions in the paired comparisons above are partly the loss of seed 0's luck:** a
  residual changes the trajectory, so it no longer inherits that luck.

### Deviations from this plan

- **Direction:** push-in was replaced by pull-out through the plan's own screen fallback
  (push-in base 0/10).
- **No other changes.** The seeds, hyperparameters, final checkpoint and analysis are as
  planned. A cosmetic fix to the summary script's labels does not affect results.
- **Pooled test:** the pooled McNemar above is exploratory and not part of the plan.

### Artifacts (GPU machine)

- `runs/rack/rack-summary.md`: tables, pairing checks and paired comparisons.
- `runs/rack/rk-eval-*`: per-episode outcomes.
- `runs/rack/oc-td3-rack-{nom,phys}/learning_curves.png`: learning curves.
- `runs/rack/rk-videos-{base,phys}-nominal`: videos of seeds 200000, 200003 and 200005.
- `runs/rack/seeds.json`, `audit-*`, `rk-screen-*`: probe, audit and screen records.
