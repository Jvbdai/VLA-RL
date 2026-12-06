# Steering SmolVLA's noise instead of correcting its actions

Written 2026-12-05, before any steering policy was trained or evaluated. Results go in the
Results section below; the plan above it is not changed after the fact.

## Motivation

The action residual (TD3 on bounded arm corrections) did not beat frozen SmolVLA on
SlideDishwasherRack pull-out ([rack-push.md](rack-push.md)):
- **Wrong choices, not near-misses:** 51 of 52 base failures are a wrong choice of behavior:
  pushing the rack in (25) or never moving it (26). Only 1 is a partial pull.
- **The residual flips those choices in both directions:** the physics-randomized residual
  turned 9 push-ins into successes and 7 successes into push-ins.

The direction SmolVLA takes is fragile, and a correction added to its actions cannot choose it.

SmolVLA produces each 50-step action chunk by denoising Gaussian noise (flow matching). Which
behavior it produces can depend on that noise. **Noise steering** (DSRL; Wagenmaker et al.,
2025) trains an RL policy to choose the noise instead of correcting the actions:
- Every executed action is the frozen VLA's own output.
- The policy makes one decision per chunk: 9 per 450-step rack episode.

## Go/no-go diagnostic: pass@K (validation scenes only)

Frozen SmolVLA ran on the 10 pull-out validation scenes with 8 noise (policy) seeds each
(`runs/passk`, `passk_summary.py`). Seed 0 is the setting used in every study.

**Rule, fixed before the diagnostic finished:** train only if at least 2 of the validation
scenes that fail under seed 0 succeed under some other seed. That would show the ability is
in SmolVLA and only needs choosing.

### Outcome (2026-12-05, 19:53–20:23): go

S = success, I = pushed in, U = unmoved, P = partial pull.

| Scene | Noise seeds 0–7 | Successes |
| --- | --- | :---: |
| 300001 | `SIIIUIUU` | 1/8 |
| 300002 | `UISISIII` | 2/8 |
| 300003 | `SIIIPIII` | 1/8 |
| 300006 | `SIIIIIII` | 1/8 |
| 300008 | `SSSSIIII` | 4/8 |
| 300012 | `SUIIUUII` | 1/8 |
| 300013 | `IPIPUIUU` | 0/8 |
| 300016 | `SIIUIIUI` | 1/8 |
| 300017 | `IUISPUIU` | 1/8 |
| 300018 | `USIIUIUU` | 1/8 |

- **Gate passed:** 3 of the 4 seed-0 failures (300002, 300017, 300018) succeed under another
  noise seed. Only 300013 never succeeds.
- **The noise decides the outcome:** in 9 of 10 scenes, some noise draws succeed and others
  push the rack in.
- **Seed 0 is unusually lucky:** it succeeds on 6/10 scenes, while seeds 1–7 succeed on 7/70
  (10%). Over all 80 runs the expected success is 13/80 = 16%. So the frozen-SmolVLA rates in
  the rack study (seed 0 only) overstate its typical rate. That is why this plan's fair
  baseline (held-out scenes over noise seeds 1–7) matters.

## Method

- **Steering action:** a 16-dimensional vector `a`. Its direction `u = a/‖a‖` selects the noise
  `sqrt(1600) · Qᵀu`, where:
  - `Q` is a fixed random orthonormal basis of the 50 × 32 noise space (basis seed 0);
  - every choice has exactly the squared norm of a typical N(0, I) sample, so the policy picks
    which typical noise to use, never an atypical one.
- **Observation (31 values):** proprioception (16), the rack study's pose slots for rack and door
  (14, with the same pose augmentation in training), and the elapsed fraction of the horizon.
- **Reward:** the rack study's unchanged task reward `5·Δ(remaining rack travel) + 10·success`,
  summed over each chunk. There is no correction cost, because nothing is added to the actions.
- **Algorithm:** TD3 (Stable-Baselines3), with:
  - the residual's network sizes (actor 512-512, critic 1024-1024);
  - batch 256, τ 0.005, policy delay 2;
  - γ 0.99 per decision.
- **What differs from the residual, because the action is a noise direction rather than a
  small correction near zero:**
  - learning rate 1e-4 for actor and critic (the residual used 1e-4 for the critic, 1e-5 for the actor);
  - exploration noise 0.3 and target-policy noise 0.2;
  - no L2 pull toward zero, because zero is not a "do nothing" action here;
  - 300 uniform-random decisions before learning;
  - 4 updates per decision.
- **Budget:** 4,800 decisions (about 240,000 simulator steps, 10× the residual's 24,000, because
  each decision covers 50 steps), using 3 parallel workers.
- **Training scenes:** the rack study's 10 pull-out training scenes, nominal physics.
- **Model used:** the final checkpoint; nothing is selected.

## Evaluation

- **Scenes:** the rack study's 15 held-out pull-out scenes under all five conditions (nominal and
  the four held-out perturbations). Each episode pairs with the existing frozen-SmolVLA and
  residual episodes. Identical initial states are checked by hash.
- **Primary:** nominal held-out success, steering vs frozen SmolVLA (noise seed 0), exact McNemar.
  With 15 scenes, p < 0.05 needs at least 6 more rescues than regressions.
- **Secondary:**
  - steering vs the physics-randomized and nominal residuals (paired);
  - the other four conditions;
  - final remaining rack travel;
  - outcome types (pushed in / unmoved / partial / success);
  - training curves.
- **Fair baseline:** frozen SmolVLA on the 15 held-out nominal scenes with noise seeds 1–7 (seed 0
  already exists). This is its expected success over random noise, which steering should beat
  if it is choosing noise rather than getting lucky.
- **Videos:** held-out scenes 200000, 200003 and 200005, as in the rack study.

## Results (2026-12-05; study ran 20:24–23:48)

**Outcome: null.** Steering did not beat frozen SmolVLA. On held-out scenes it succeeded about
as often as SmolVLA does with random noise. The plan above was followed with no deviations.

### Primary: nominal held-out pull-out (15 scenes)

- Steering **2/15** vs frozen SmolVLA (noise seed 0) **5/15**: 1 rescue, 4 regressions, exact
  McNemar p = 0.375.
- Identical initial states were confirmed by hash for all 15 pairs.

### Secondary: all five conditions

Cell: successes/15 · mean final remaining rack travel (lower is better).

| Condition | Frozen SmolVLA | Nominal residual | Physics-rand. residual | Noise steering |
| --- | :---: | :---: | :---: | :---: |
| `nominal` | 5 · 0.455 | 2 · 0.474 | 4 · 0.532 | 2 · 0.518 |
| `heldout_high_resistance` | 5 · 0.416 | 4 · 0.422 | 5 · 0.372 | 1 · 0.522 |
| `heldout_low_friction` | 5 · 0.484 | 2 · 0.479 | 4 · 0.442 | 2 · 0.542 |
| `heldout_dim_lighting` | 5 · 0.485 | 3 · 0.475 | 3 · 0.527 | 3 · 0.513 |
| `heldout_texture_tint` | 3 · 0.585 | 1 · 0.576 | 6 · 0.437 | 3 · 0.558 |

- **Against frozen SmolVLA:** steering never has more rescues than regressions; the best case
  is a 3–3 tie on texture tint. No paired comparison against any of the three methods reaches
  p < 0.05.
- **Pooled over the five conditions (exploratory):** steering 11/75 vs frozen SmolVLA 23/75
  (Fisher exact p = 0.031). The pooled episodes share scenes, so this p is approximate.
- **The wrong-behavior failures remain:** steering's outcomes over the five conditions were
  31 pushed in, 29 unmoved, 4 partial and 11 successes.

### Fair baseline: frozen SmolVLA over noise seeds (held-out nominal)

| Noise seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Successes / 15 | 5 | 4 | 2 | 1 | 3 | 1 | 3 | 1 |

- **Expected success over random noise:** 20/120 = 17% (seeds 1–7 alone: 15/105 = 14%).
- **12 of 15 scenes are solved by at least one noise seed.** So the right noise exists for most
  scenes, as on the validation scenes.
- **Steering (2/15 = 13%) performs at the random-noise rate.** It solved 200005 (5/8 noise seeds
  succeed there) and 200019 (2/8). It failed on 10 other scenes that some noise seed solves.

### Training

- **Success rate on the training scenes, including exploration noise:**
  - 300 random-noise decisions: 14/39 episodes (36%);
  - learning phase: 96/537 (18%), significantly worse than the random-noise phase (Fisher exact
    p = 0.010);
  - within the learning phase, success rose from 37/268 (14%) in the first half to 59/269 (22%)
    in the second (p = 0.018).
- **The policy did not collapse to a single noise.** Its noise directions in the held-out
  evaluation differ across scenes and decisions: the mean pairwise cosine is 0.11, and two
  random 16-dimensional directions have cosine 0 ± 0.25. The policy responds to its
  observation, but not in a way that picks noise that works.

### Interpretation

- **The hypothesis is not supported at this budget:** choosing SmolVLA's noise per chunk did not
  fix the wrong-behavior failures. The budget was 4,800 decisions, about 58 episodes per
  training scene.
- **Possible reasons, untested:**
  - The 31-value observation (proprioception and poses) may not contain what decides which
    noise works. That depends on SmolVLA's image-conditioned denoising.
  - Outcomes may change too abruptly with the noise for a critic to learn from this little data.
  - The budget may simply be too small.
- **Seed 0 is lucky on held-out scenes too, which changes how the rack study should be read:**
  - Frozen SmolVLA's 5/15 at seed 0 is its best of the 8 noise seeds; its average is 17%
    (binomial p = 0.09 against that average).
  - All three learned methods are within the range expected from SmolVLA with random noise:
    nominal residual 2/15, physics-randomized residual 4/15, steering 2/15 (binomial p ≥ 0.3).
  - Any method that changes the trajectory loses seed 0's luck. So regressions measured
    against frozen SmolVLA at a single noise seed can be the loss of a lucky draw rather than
    harm done by the method.
  - Future comparisons should average frozen SmolVLA, and the methods, over several noise seeds.

### Artifacts (GPU machine)

- `runs/steer/steer-summary.md`: tables, paired comparisons and the noise-seed baseline.
- `runs/steer/steer-train`: training episodes, learning metrics, checkpoints and the final model.
- `runs/steer/steer-eval-*`: per-episode outcomes with the chosen steering actions;
  `vs_{base,nom,phys}.json` hold the paired comparisons.
- `runs/steer/base-noise-*`: frozen SmolVLA on the held-out scenes with noise seeds 1–7.
- `runs/steer/steer-videos-nominal/videos`: held-out scenes 200000, 200003 and 200005.
- `runs/passk`: the validation pass@K diagnostic.
