"""pass@K summary: per validation scene, outcomes across 8 SmolVLA noise (policy) seeds."""
import json
from collections import defaultdict
from pathlib import Path
R = Path.home() / "vla-rl-dishwasher" / "runs" / "passk"

def kind(e):
    if e["success"]:
        return "S"
    pos = 1.0 - e["final_task_error"]
    return "I" if pos < 0.47 else ("U" if pos <= 0.53 else "P")

eps = [json.loads(l) for f in sorted(R.glob("p*/episodes.jsonl")) for l in f.open()]
by = defaultdict(dict)
for e in eps:
    by[e["seed"]][e["policy_seed"]] = kind(e)
print(f"{len(eps)} episodes; S=success I=pushed in U=unmoved P=partial pull\n")
print("scene   noise seeds 0..7   successes")
for s in sorted(by):
    row = "".join(by[s].get(p, "?") for p in range(8))
    print(f"{s}  {row}   {row.count('S')}/{len(by[s])}")
n = len(by)
k = [sum(v == "S" for v in by[s].values()) for s in by]
tot = [len(by[s]) for s in by]
print(f"\npass@1 (mean success over all noise seeds): {sum(k)}/{sum(tot)} = {sum(k)/max(sum(tot),1):.2f}")
print(f"noise seed 0 only (the study's setting): {sum(by[s].get(0) == 'S' for s in by)}/{n}")
print(f"pass@8 (scene solved by >=1 noise seed): {sum(x > 0 for x in k)}/{n}")
print(f"scenes with both a success and a push-in: {sum('S' in by[s].values() and 'I' in by[s].values() for s in by)}/{n}")
