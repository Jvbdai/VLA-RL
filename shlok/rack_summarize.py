"""Progress + results for the SlideDishwasherRack push-in study. Usage: python rack_summarize.py"""
import json
import time
from pathlib import Path

R = Path.home() / "vla-rl-dishwasher" / "runs" / "rack"
PRESETS = ["nominal", "heldout_high_resistance", "heldout_low_friction", "heldout_dim_lighting", "heldout_texture_tint"]
STEPS = 24000
N = 15
TRAIN_DIR = {"nom": "oc-td3-rack-nom", "phys": "oc-td3-rack-phys"}
_seeds = R / "seeds.json"
DIRECTION = json.loads(_seeds.read_text()).get("direction", "push") if _seeds.exists() else "push"
DIR_LABEL = "pull-out" if DIRECTION == "pull" else "push-in"
GOAL = "fully out" if DIRECTION == "pull" else "fully in"


def jsonl(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def state(d, done_file):
    if (R / d / done_file).exists():
        return "done"
    if list(R.glob(d + ".failed2*")):
        return "FAILED x2"
    if list(R.glob(d + ".failed1*")) and not (R / d).exists():
        return "failed once"
    if (R / d).exists():
        return "running"
    return "pending"


def eval_row(d):
    eps = jsonl(R / d / "episodes.jsonl")
    if not eps:
        return None
    succ = sum(e["success"] for e in eps)
    err = sum(e["final_task_error"] for e in eps) / len(eps)
    corr = sum(e["diagnostics"].get("mean_executed_correction_norm", 0.0) for e in eps) / len(eps)
    return succ, len(eps), err, corr


def cell(d):
    row = eval_row(d)
    if row is None:
        return "—"
    succ, n, err, _ = row
    mark = "" if n == N else f" ({n}/{N} eps)"
    return f"{succ}/{n} · {err:.3f}{mark}"


print(f"# SlideDishwasherRack {DIR_LABEL} study status ({time.strftime('%Y-%m-%d %H:%M')})\n")
seeds = R / "seeds.json"
if seeds.exists():
    chosen = json.loads(seeds.read_text())["chosen"]
    print(f"Seeds: train {chosen['train']}; held-out {chosen['heldout']}\n")
print("## Training\n")
for name, d in TRAIN_DIR.items():
    st = state(d, "report.json")
    metrics = jsonl(R / d / "learning_metrics.jsonl")
    eps = jsonl(R / d / "training_episodes.jsonl")
    line = f"- **{name}**: {st}"
    if metrics:
        m = metrics[-1]
        rate = m["steps"] / max(m["elapsed_s"], 1)
        eta = (STEPS - m["steps"]) / max(rate, 1e-6) / 60
        line += f", step {m['steps']}/{STEPS} ({rate:.1f} steps/s"
        line += f", ~{eta:.0f} min left)" if st != "done" else ")"
    if eps:
        half = max(len(eps) // 2, 1)
        first, last = eps[:half], eps[half:] or eps[:half]
        rate = lambda es: f"{sum(e['success'] for e in es)}/{len(es)}"
        corr = lambda es: sum(e["mean_executed_correction_norm"] for e in es) / len(es)
        line += (f"; {len(eps)} episodes; successes first half {rate(first)}, second half {rate(last)}; "
                 f"correction norm {corr(first):.3f} → {corr(last):.3f}")
    print(line)

print(f"\n## 3 × 5 matrix (15 held-out {DIR_LABEL} seeds)\n")
print(f"Cell: successes/episodes · mean final remaining rack travel (0 = {GOAL}; lower is better)\n")
print("| Condition | base_vla | nom | phys |\n| --- | :---: | :---: | :---: |")
for p in PRESETS:
    print(f"| `{p}` | " + " | ".join(cell(f"rk-eval-{m}-{p}") for m in ("base", "nom", "phys")) + " |")

print("\n## Pose-fault ablation (phys, nominal, wrong_object)\n")
print("| Variant | Result |\n| --- | :---: |")
for v, d in [("clean phys", "rk-eval-phys-nominal"), ("ungated (residual_td3)", "rk-eval-phys-fault-ungated"),
             ("gated, calibrated", "rk-eval-phys-fault-gated"), ("gated, silent", "rk-eval-phys-fault-silent"),
             ("clean base_vla", "rk-eval-base-nominal")]:
    print(f"| {v} | {cell(d)} |")

print("\n## Pairing integrity (numeric MuJoCo model + initial qpos/qvel vs base_vla, same preset)\n")
for p in PRESETS:
    base = {e["seed"]: e for e in jsonl(R / f"rk-eval-base-{p}" / "episodes.jsonl")}
    for m in ("nom", "phys"):
        cand = jsonl(R / f"rk-eval-{m}-{p}" / "episodes.jsonl")
        pairs = [(base[e["seed"]], e) for e in cand if e["seed"] in base]
        if pairs:
            nm = sum(b["initial_numeric_model"]["sha256"] == c["initial_numeric_model"]["sha256"] for b, c in pairs)
            st = sum(b["initial_state_sha256"] == c["initial_state_sha256"] for b, c in pairs)
            print(f"- {m} vs base, `{p}`: numeric model {nm}/{len(pairs)}, initial state {st}/{len(pairs)}")

print("\n## Paired comparisons\n")
for f in sorted(R.glob("rk-eval-*/vs_*.json")):
    s = json.loads(f.read_text())
    c = s["counts"]
    lo, hi = s["bootstrap_ci_95"]
    print(f"- `{f.parent.name}/{f.name}`: Δsuccess {s['success_rate_delta']:+.3f} (95% CI {lo:+.3f}..{hi:+.3f}), "
          f"rescues {c['rescues']}, regressions {c['regressions']}, McNemar p={s['mcnemar_p_value']:.3g}, "
          f"identical initial states {s['identical_initial_state']}, correction norm {s['candidate_correction_norm']['all']}")

print("\n## Job states\n")
jobs = [f"rk-eval-{m}-{p}" for p in PRESETS for m in ("base", "nom", "phys")]
jobs += [f"rk-eval-phys-fault-{v}" for v in ("ungated", "gated", "silent")] + ["rk-videos-base-nominal", "rk-videos-phys-nominal"]
for d in jobs:
    st = state(d, "eval_report.json")
    n = len(jsonl(R / d / "episodes.jsonl"))
    print(f"- {d}: {st}" + (f" ({n} episodes)" if st == "running" else ""))
