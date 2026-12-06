# Learning one fixed noise for SmolVLA (rack pull-out)

Written 2026-12-06 at about 02:53. The selection and analysis code was fixed and launched at 02:51,
before any search episode had finished; its hashes are in `runs/overnight-scripts.sha256` on the GPU
machine. Results go in the Results section below; the plan is not changed after the fact.

## Motivation

- **Steering failed:** the TD3 noise-steering policy did not learn to choose noise per scene
  ([noise-steering.md](noise-steering.md)).
- **But one fixed noise looked good across scenes.** A noise seed fixes the whole sequence of
  9 chunk noises, the same in every scene. Noise seed 0 did well on both scene sets:

  | Scenes | Seed 0 | Seeds 1–7 | Fisher exact p |
  | --- | :---: | :---: | :---: |
  | Validation | 6/10 | 7/70 | 0.0009 |
  | Held-out | 5/15 | 15/105 | 0.08 |

- **Question:** can one fixed noise, learned on training scenes, make frozen SmolVLA succeed more
  often on new scenes than random noise does? This is far easier to learn than a per-scene policy.
- **Why a clean test is needed:** seed 0's advantage was noticed after the fact. Also, the
  pull-out direction was chosen from seed-0 runs.

## Design

- **Method:** frozen SmolVLA, nothing trained. The only thing chosen is the noise seed.
- **Stage 1, search:** noise seeds 0–31 on the 10 rack training scenes (320 episodes). Rank by:
  1. successes;
  2. then lower mean final remaining rack travel;
  3. then lower seed.

  The top 4 go on to stage 2.
- **Stage 2, selection:** the top 4 on the 10 validation scenes.
  - **Winner:** the most successes over all 20 training and validation scenes, with the same
    tie-breaks.
  - **Determinism check:** seed 0 is also re-run on the validation scenes and compared with the
    earlier pass@K episodes.
- **Stage 3, test on 30 fresh pull-out scenes.** These are the first 30 pull-out seeds of
  400000–400079, excluding scenes already successful at reset.
  - **Scene selection used no policy outcome:** the rack study's zero-action probe chose them.
  - **Arms:**
    - the selected noise;
    - seed 0;
    - 4 comparison noise seeds, 1000–1003, never used for selection.
  - **The rack study's 15 held-out scenes are not used,** since seed 0's results there are
    already known.

## Analysis (fixed before results)

- **Primary: selected noise vs random noise on the 30 fresh scenes.** The test is an exact
  one-sided conditional test.
  - **Null hypothesis:** within each scene, the selected noise's outcome is exchangeable with the
    4 random noises' outcomes.
  - **Statistic:** the selected noise's successes, with α = 0.05.
  - **Power (simulated, random noise at 15%):** 0.87 to detect a 25-point lift, which is about seed
    0's apparent advantage. It is 0.53 for a 15-point lift.
- **Secondary:**
  - Seed 0 vs random noise, with the same test. This asks whether seed 0's advantage holds on
    fresh scenes.
  - McNemar of the selected noise against each random seed; Wilson 95% intervals; outcome types.
  - Stage 1:
    - Do noise seeds differ beyond chance? Within-scene permutation test.
    - Is a seed's quality consistent across scenes? Split-half Spearman correlation.
    - For seeds 0–7, do training and validation rankings agree?
- **Reading the result:**
  - **Primary p < 0.05:** a fixed noise chosen on 20 scenes transfers to new scenes. Frozen
    SmolVLA's success on this task can then be raised by choosing its noise, with no training.
  - **Otherwise:** no evidence that a fixed noise's quality transfers, and seed 0's advantage was
    probably chance or selection.

## Results

- **Run:** 2026-12-06, 02:51–06:54, on the lab GPU machine.
- **Episodes:** all 320 stage 1 episodes, 40 stage 2 episodes and 150 stage 3 episodes finished.
  None was re-run or excluded.
- **Stage 3 had 5 arms, not 6:** the selected noise seed was 0, which was already an arm.
- **Labels:** analyses that were not pre-registered are marked *exploratory*.

### Outcome: the selected noise did not beat random noise significantly

Results on the 30 fresh pull-out scenes:

| Noise seed | Role | Successes | 95% CI | Failures: pushed in / unmoved / partial |
| --- | --- | :---: | :---: | :---: |
| 0 | selected | 12/30 (40%) | 25–58% | 11 / 6 / 1 |
| 1000 | random | 4/30 (13%) | 5–30% | 17 / 8 / 1 |
| 1001 | random | 15/30 (50%) | 33–67% | 11 / 4 / 0 |
| 1002 | random | 9/30 (30%) | 17–48% | 19 / 0 / 2 |
| 1003 | random | 5/30 (17%) | 7–34% | 17 / 7 / 1 |

- **Primary test:** the selected noise succeeded in 12 of 30 scenes. A random noise would be
  expected to succeed in 9.0. The exact one-sided p is 0.13, so by the reading fixed above this is
  no evidence that a fixed noise chosen on 20 scenes transfers to new scenes.
- **The estimate is +12.5 points** (40% vs 27.5% for random noise), about half the 25-point lift
  the study was powered for.
  - Power for a 15-point lift was 0.53, so a moderate advantage is not ruled out.
  - Random noise seed 1001 did better than seed 0.
- **Secondary, seed 0 vs random noise:** this is the same test as the primary, because seed 0 was
  selected.
- **Seed 0 against each random seed (exact McNemar):**

  | Random seed | Seed 0 rescues | Seed 0 regressions | p |
  | --- | :---: | :---: | :---: |
  | 1000 | 12 | 4 | 0.077 |
  | 1001 | 7 | 10 | 0.63 |
  | 1002 | 9 | 6 | 0.61 |
  | 1003 | 10 | 3 | 0.092 |

- **Random noise pooled:** 33/120 (27.5%). At least one random noise solved 19 of the 30 scenes.
- **Pairing check:** all arms started from identical states in 30/30 scenes.

### Noise seeds do differ in quality, consistently across scenes

- **Stage 1, pre-registered:**
  - Overall: 70/320 episodes succeeded (22%).
  - Per-seed successes out of 10 ranged from 0 (8 seeds) to 6 (seed 10).
  - The seeds differ by more than chance: within-scene permutation test, p = 0.0006.
  - A seed's quality is consistent across scenes: the Spearman correlation between training scenes
    1–5 and 6–10 is r = 0.51 (p = 0.003).
  - For seeds 0–7, training and validation successes agree: r = 0.70 (p = 0.054).
- **Stage 3, *exploratory*:** the 4 random seeds alone differ by more than chance on the fresh
  scenes (4, 15, 9 and 5 of 30; within-scene permutation p = 0.002). These seeds were never used
  for selection.
  - So on new scenes, frozen SmolVLA's success ranges from 13% to 50% depending only on which fixed
    noise sequence it gets.
  - Most of the difference is which behavior SmolVLA chooses. Failures with bad seeds are mostly
    pushing the rack in instead of pulling it out.

### Why the selection did not work

- **Choosing among 32 seeds on 10 scenes overrates the winners.**
  - The other three stage 1 finalists fell back on validation: seed 10 went from 6/10 to 2/10,
    seed 12 from 5/10 to 1/10, and seed 23 from 5/10 to 2/10.
  - Seed 0 held up best (5/10 training, 6/10 validation, 11/20 combined) and was selected.
- **Seed 0 was what prompted this study.** It was the only seed whose validation result was known
  before the plan was written. Its advantage over random noise was 50 points on the validation
  scenes and 19 points on the held-out scenes. On the fresh scenes it was 12.5 points.
- **The fresh scenes were easier for random noise.** Random noise succeeded in 27.5% of them,
  against 22/175 (13%) on the earlier validation and held-out scenes (Fisher p = 0.002,
  *exploratory*). Part of this is seed 1001. Seed 0's own rate barely changed (40% fresh vs 44%
  on validation plus held-out).
- **Determinism check:** seed 0 was re-run on the validation scenes and reproduced the earlier
  pass@K episodes exactly. Initial states, outcomes and final rack travel were identical in 10/10.

### What this means

- **By the pre-registered reading, the result is negative.** There is no evidence that choosing one
  fixed noise on 20 scenes beats random noise on new scenes.
- **The noise sequence is still a large, real factor in frozen SmolVLA's success.** It carries
  across scenes: random fixed noises ranged from 13% to 50% on the same 30 fresh scenes.
- **Implication for evaluation:** a comparison at a single noise seed can be swung by which noise
  was drawn. The original rack residual study is an example: frozen SmolVLA's 5/15 was a lucky
  draw ([noise-steering.md](noise-steering.md)).
  - Comparisons should average over several noise seeds and pair them across methods.
- **Finding a good noise reliably would need more evidence per candidate.** Options are more scenes
  per seed, or a continuous score such as final rack travel instead of success counts.

### Deviations from this plan

- **A scheduling change only.**
  - At 02:58, before any search episode had finished, the scripts were amended to share a limit of
    3 GPU evaluations at once with another study running on the same machine.
  - Selection, scenes and analysis were not changed. The amendment and the new script hashes are
    recorded in `runs/overnight-scripts.sha256`.
- **The stage 3 heterogeneity test was added after the results were seen.** It is
  [`shlok/search_extra.py`](../shlok/search_extra.py).
