"""Applies the section 8 rule in runs/dw-checkin.md to the earlier staged-nom checkpoints."""
import json
from pathlib import Path
R = Path.home() / "vla-rl-dishwasher" / "runs"
N = 10
def load(d):
    f = R / d / "episodes.jsonl"
    return [json.loads(l) for l in f.open()] if f.exists() else []
def stats(eps):
    return (sum(e["success"] for e in eps), sum(sum(e["diagnostics"]["dish_rack_contacts"].values()) for e in eps),
            sum(e["final_task_error"] for e in eps) / max(len(eps), 1),
            sum(e["diagnostics"]["mean_executed_correction_norm"] for e in eps) / max(len(eps), 1))
refs = {r: stats(load(r)) for r in ("dw-val-base", "dw-val-nom48k")}
print("| Validation run | successes | dishes (of 20) | mean task error | correction norm | beats base | beats orig nom48k |")
print("| --- | :---: | :---: | :---: | :---: | :---: | :---: |")
passing = []
for d in ["dw-val-base", "dw-val-nom48k", "dw-val-staged-nom12k", "dw-val-staged-nom24k", "dw-val-staged-nom36k", "dw-val-staged-nom48k"]:
    eps = load(d)
    if not eps:
        print(f"| {d} | — | — | — | — | | |"); continue
    s, x, err, c = stats(eps)
    beats = []
    if "staged" in d:
        for r in refs:
            rs, rx = refs[r][0], refs[r][1]
            beats.append((s >= rs and x >= rx + 2) or s >= rs + 2)
        if all(beats) and len(eps) == N and d != "dw-val-staged-nom48k":
            passing.append((s, x, -err, d))
    cells = [("yes" if b else "no") for b in beats] if beats else ["", ""]
    print(f"| {d} ({len(eps)} eps) | {s}/{len(eps)} | {x} | {err:.3f} | {c:.4f} | {cells[0]} | {cells[1]} |")
incomplete = [k for k in (12, 24, 36) if len(load(f"dw-val-staged-nom{k}k")) < N]
print()
if incomplete:
    print(f"INCOMPLETE: checkpoints {incomplete} did not finish all {N} episodes.")
if passing:
    best = max(passing)
    print(f"PASS: {best[3]} clears the section 8 rule (chosen by successes, then dishes, then task error). "
          "Held-out evaluation is the user's decision; disclose as post-hoc (3 checkpoints tried).")
elif not incomplete:
    print("NO CHECKPOINT PASSES: stop; report the null result plus the diagnosis.")
