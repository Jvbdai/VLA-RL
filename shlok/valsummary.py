"""Validation-seed comparison (seeds 300000-300009) and the pre-registered gate. Usage: python valsummary.py"""
import json
from pathlib import Path
R = Path.home() / "vla-rl-dishwasher" / "runs"
N = 10
RUNS = ["dw-val-base", "dw-val-nom24k", "dw-val-nom48k", "dw-val-phys48k", "dw-val-staged-nom48k", "dw-val-staged-phys48k"]


def load(d):
    f = R / d / "episodes.jsonl"
    return [json.loads(l) for l in f.open()] if f.exists() else []


def stats(eps):
    return sum(e["success"] for e in eps), sum(sum(e["diagnostics"]["dish_rack_contacts"].values()) for e in eps)


print("| Validation run | successes | mean task error | dishes in rack (total) | mean correction norm |\n| --- | :---: | :---: | :---: | :---: |")
for d in RUNS:
    eps = load(d)
    if not eps:
        print(f"| {d} | — | — | — | — |"); continue
    n = len(eps)
    succ, dishes = stats(eps)
    print(f"| {d} ({n} eps) | {succ}/{n} | {sum(e['final_task_error'] for e in eps)/n:.3f} | {dishes} | "
          f"{sum(e['diagnostics']['mean_executed_correction_norm'] for e in eps)/n:.4f} |")

# Gate (runs/dw-checkin.md section 5, tightened 2026-12-04 before any staged model existed):
# a staged model must beat BOTH the frozen base AND the original-reward residual of the same kind, where
# "beat reference r" = (successes >= r AND dishes >= r + 2) OR successes >= r + 2.
print("\n## Pre-registered gate\n")
any_pass, complete = False, True
for m in ("nom", "phys"):
    cand = load(f"dw-val-staged-{m}48k")
    if len(cand) < N:
        complete = False
        print(f"- staged {m}: incomplete ({len(cand)}/{N} episodes)"); continue
    cs, cd = stats(cand)
    verdicts = []
    for ref in ("dw-val-base", f"dw-val-{m}48k"):
        rs, rd = stats(load(ref))
        ok = (cs >= rs and cd >= rd + 2) or cs >= rs + 2
        verdicts.append(ok)
        print(f"- staged {m} ({cs} succ, {cd} dishes) vs {ref} ({rs} succ, {rd} dishes): {'beats' if ok else 'does NOT beat'}")
    passed = all(verdicts)
    any_pass |= passed
    print(f"- **staged {m}: {'PASS' if passed else 'FAIL'}**")
if not complete:
    print("\nGate not decided yet: validation incomplete.")
elif any_pass:
    print("\nGATE PASSED: run the held-out matrix with both staged models (study_staged.sh).")
else:
    print("\nGATE FAILED: do NOT run the held-out seeds again. Report the original-reward result plus the diagnosis.")
