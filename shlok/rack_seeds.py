"""Select seeds of one native direction (push-in: rack_target_fraction == 0; pull-out: == 1) from the direction probe.
Usage: python rack_seeds.py [push|pull]  (default push). Rule fixed before any rollout:
first 10 push-in seeds of 0..39 (train), first 10 of 300000..300029 (validation), first 15 of 200000..200039 (held-out).
Video seeds: the first 3 held-out push-in seeds. Writes runs/rack/seeds.env and runs/rack/seeds.json."""
import json
import sys
from pathlib import Path
DIRECTION = sys.argv[1] if len(sys.argv) > 1 else "push"
assert DIRECTION in ("push", "pull")
R = Path.home() / "vla-rl-dishwasher" / "runs" / "rack"
want = {"train": ("probe-train", 10), "val": ("probe-val", 10), "heldout": ("probe-heldout", 15)}
out, detail = {}, {}
for split, (probe, n) in want.items():
    eps = json.loads((R / probe / "report.json").read_text())["episodes"]
    push = [e["seed"] for e in eps if e["initial_diagnostics"]["rack_target_fraction"] == 0.0]
    pull = [e["seed"] for e in eps if e["initial_diagnostics"]["rack_target_fraction"] == 1.0]
    already = [e["seed"] for e in eps if e["initial_native_success"]]
    detail[split] = {"probed": len(eps), "push_in": push, "pull_out": pull, "initially_successful": already,
                     "initial_rack_position_push_in": {e["seed"]: round(e["initial_diagnostics"]["rack_position_fraction"], 3)
                                                       for e in eps if e["seed"] in push}}
    pool = push if DIRECTION == "push" else pull
    chosen = [s for s in pool if s not in already][:n]
    if len(chosen) < n:
        raise SystemExit(f"{split}: only {len(chosen)} {DIRECTION} seeds found, need {n}")
    out[split] = chosen
env = (f'DIRECTION="{DIRECTION}"\nTRAIN="{" ".join(map(str, out["train"]))}"\nVAL="{" ".join(map(str, out["val"]))}"\n'
       f'SEEDS="{" ".join(map(str, out["heldout"]))}"\nVIDEO_SEEDS="{" ".join(map(str, out["heldout"][:3]))}"\n')
(R / "seeds.env").write_text(env)
(R / "seeds.json").write_text(json.dumps({"direction": DIRECTION, "chosen": out, "probe": detail}, indent=1))
print(env)
for split, d in detail.items():
    print(split, "probed", d["probed"], "push-in", len(d["push_in"]), "pull-out", len(d["pull_out"]), "initially successful", d["initially_successful"])
