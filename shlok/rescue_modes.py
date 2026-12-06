"""Which base-failure types does the rack residual rescue or cause? Pooled over 5 conditions (exploratory)."""
import json
from collections import Counter
from pathlib import Path
R = Path.home() / "vla-rl-dishwasher" / "runs" / "rack"
PRESETS = ["nominal", "heldout_high_resistance", "heldout_low_friction", "heldout_dim_lighting", "heldout_texture_tint"]

def kind(e):
    if e["success"]:
        return "success"
    pos = 1.0 - e["final_task_error"]          # pull-out target is 1.0
    if pos < 0.47:
        return "pushed_in(mode)"
    if pos <= 0.53:
        return "unmoved(mode)"
    return "partial_pull(shortfall)"

def load(d):
    return {e["seed"]: e for e in map(json.loads, (R / d / "episodes.jsonl").open())}

for m in ("nom", "phys"):
    base_fail, rescued, broke = Counter(), Counter(), Counter()
    for p in PRESETS:
        b, c = load(f"rk-eval-base-{p}"), load(f"rk-eval-{m}-{p}")
        for s in b:
            kb, kc = kind(b[s]), kind(c[s])
            if kb != "success":
                base_fail[kb] += 1
                if kc == "success":
                    rescued[kb] += 1
            elif kc != "success":
                broke[kc] += 1
    print(f"{m}: base failures by type {dict(base_fail)}")
    print(f"   rescued (base type)   {dict(rescued)}")
    print(f"   regressions (new type) {dict(broke)}")
b = Counter(kind(e) for p in PRESETS for e in load(f"rk-eval-base-{p}").values())
print("base outcome types pooled:", dict(b))
