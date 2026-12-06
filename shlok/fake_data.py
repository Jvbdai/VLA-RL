"""Build a fake runs tree under $HOME (a throwaway test HOME) to dry-run selection and summary scripts."""
import json, random, sys
from pathlib import Path
real = Path(sys.argv[1]); H = Path.home() / "vla-rl-dishwasher" / "runs"
rng = random.Random(1)
(H / "rack").mkdir(parents=True); (H / "rack" / "seeds.env").write_text((real / "rack" / "seeds.env").read_text())
env = dict(l.split("=", 1) for l in (H / "rack" / "seeds.env").read_text().splitlines())
TRAIN = [int(x) for x in env["TRAIN"].strip('"').split()]; VAL = [int(x) for x in env["VAL"].strip('"').split()]
def ep(seed, ns, p): 
    s = rng.random() < p
    return {"seed": seed, "policy_seed": ns, "success": s, "final_task_error": 0.0 if s else rng.choice([0.5, 0.9, 0.3]),
            "initial_state_sha256": f"h{seed}", "final_openness": 0.0 if s else 0.5, "initial_openness": 0.95}
def write(d, rows):
    (H / d).mkdir(parents=True, exist_ok=True); (H / d / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
for a in ("probe-fresh-a", "probe-fresh-b"):
    seeds = range(400000, 400040) if a.endswith("a") else range(400040, 400080)
    (H / "search" / a).mkdir(parents=True)
    (H / "search" / a / "report.json").write_text(json.dumps({"episodes": [{"seed": s, "initial_native_success": False,
        "initial_diagnostics": {"rack_target_fraction": float(rng.random() < .6)}} for s in seeds]}))
for i in range(0, 32, 2): write(f"search/s1-ns{i}_{i+1}", [ep(s, n, .5 if n == 5 else .15) for s in TRAIN for n in (i, i + 1)])
write("passk/p012", [ep(s, n, .2) for s in VAL for n in range(8)])
