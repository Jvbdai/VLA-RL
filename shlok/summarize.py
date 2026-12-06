"""Progress + results for the LoadDishwasher study. Usage: python summarize.py [staged]"""
import json
import sys
import time
from pathlib import Path

R = Path.home() / "vla-rl-dishwasher" / "runs"
PRESETS = ["nominal", "heldout_high_resistance", "heldout_low_friction", "heldout_dim_lighting", "heldout_texture_tint"]
STEPS = 48000
N = 15
STAGED = len(sys.argv) > 1 and sys.argv[1] == "staged"
LABEL = {"nom": "snom", "phys": "sphys"} if STAGED else {"nom": "nom", "phys": "phys"}
TRAIN_DIR = {m: f"oc-td3-load-dw-{'staged-' if STAGED else ''}{m}" for m in ("nom", "phys")}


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
    dishes = sum(sum(e["diagnostics"]["dish_rack_contacts"].values()) for e in eps) / len(eps)
    return succ, len(eps), err, dishes


def cell(d):
    row = eval_row(d)
    if row is None:
        return "—"
    succ, n, err, dishes = row
    mark = "" if n == N else f" ({n}/{N} eps)"
    return f"{succ}/{n} · {err:.3f} · {dishes:.2f}{mark}"


print(f"# LoadDishwasher study status{' (STAGED reward)' if STAGED else ''} ({time.strftime('%Y-%m-%d %H:%M')})\n")
print("## Training\n")
for name in ("nom", "phys"):
    d = TRAIN_DIR[name]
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
        for k in ("train/critic_loss", "train/actor_loss"):
            if k in m:
                line += f", {k.split('/')[1]} {m[k]:.4g}"
    if eps:
        recent = eps[-5:]
        line += (f"; {len(eps)} episodes, {sum(e['success'] for e in eps)} successes"
                 f", last-5 mean final task error {sum(e['episode']['task_error'] for e in recent) / len(recent):.3f}")
    print(line)

print("\n## 3 × 5 matrix (15 held-out seeds)\n")
print("Cell: successes/episodes · mean final task error (lower is better) · mean dishes in rack (0-2)\n")
print("| Condition | base_vla | nom | phys |\n| --- | :---: | :---: | :---: |")
for p in PRESETS:
    print(f"| `{p}` | " + " | ".join(cell(f"dw-eval-{m}-{p}") for m in ("base", LABEL["nom"], LABEL["phys"])) + " |")

print("\n## Pose-fault ablation (phys, nominal, wrong_object)\n")
print("| Variant | Result |\n| --- | :---: |")
for v, d in [("clean phys", f"dw-eval-{LABEL['phys']}-nominal"), ("ungated (residual_td3)", f"dw-eval-{LABEL['phys']}-fault-ungated"),
             ("gated, calibrated", f"dw-eval-{LABEL['phys']}-fault-gated"), ("gated, silent", f"dw-eval-{LABEL['phys']}-fault-silent"),
             ("clean base_vla", "dw-eval-base-nominal")]:
    print(f"| {v} | {cell(d)} |")

print("\n## Pairing integrity (numeric MuJoCo model + initial qpos/qvel vs base_vla, same preset)\n")
print("The XML-text hash that compare_paired_eval prints is unstable under MuJoCo's XML cache; the numeric model identity is the check.\n")
for p in PRESETS:
    base = {e["seed"]: e for e in jsonl(R / f"dw-eval-base-{p}" / "episodes.jsonl")}
    for m in ("nom", "phys"):
        cand = jsonl(R / f"dw-eval-{LABEL[m]}-{p}" / "episodes.jsonl")
        pairs = [(base[e["seed"]], e) for e in cand if e["seed"] in base]
        if pairs:
            nm = sum(b["initial_numeric_model"]["sha256"] == c["initial_numeric_model"]["sha256"] for b, c in pairs)
            st = sum(b["initial_state_sha256"] == c["initial_state_sha256"] for b, c in pairs)
            print(f"- {LABEL[m]} vs base, `{p}`: numeric model {nm}/{len(pairs)}, initial state {st}/{len(pairs)}")

print("\n## Paired comparisons\n")
for f in sorted(x for x in R.glob("dw-eval-*/vs_*.json") if x.parent.name.startswith(("dw-eval-snom", "dw-eval-sphys")) == STAGED):
    s = json.loads(f.read_text())
    c = s["counts"]
    lo, hi = s["bootstrap_ci_95"]
    print(f"- `{f.parent.name}/{f.name}`: Δsuccess {s['success_rate_delta']:+.3f} (95% CI {lo:+.3f}..{hi:+.3f}), "
          f"rescues {c['rescues']}, regressions {c['regressions']}, McNemar p={s['mcnemar_p_value']:.3g}, "
          f"identical initial states {s['identical_initial_state']}, correction norm {s['candidate_correction_norm']['all']}")

print("\n## Job states\n")
jobs = [f"dw-eval-{m}-{p}" for p in PRESETS for m in ("base", LABEL["nom"], LABEL["phys"])]
jobs += [f"dw-eval-{LABEL['phys']}-fault-{v}" for v in ("ungated", "gated", "silent")] + ["dw-videos-base-nominal", f"dw-videos-{LABEL['phys']}-nominal"]
for d in jobs:
    st = state(d, "eval_report.json")
    n = len(jsonl(R / d / "episodes.jsonl"))
    print(f"- {d}: {st}" + (f" ({n} episodes)" if st == "running" else ""))
