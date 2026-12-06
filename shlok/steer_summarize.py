"""Progress and results for the noise-steering study. Usage: python steer_summarize.py"""
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

P = Path.home() / "vla-rl-dishwasher" / "runs"
R, RK = P / "steer", P / "rack"
PRESETS = ["nominal", "heldout_high_resistance", "heldout_low_friction", "heldout_dim_lighting", "heldout_texture_tint"]
DECISIONS = 4800


def jsonl(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def kind(e):
    if e["success"]:
        return "success"
    pos = 1.0 - e["final_task_error"]
    return "pushed_in" if pos < 0.47 else ("unmoved" if pos <= 0.53 else "partial")


def cell(path):
    eps = jsonl(path / "episodes.jsonl")
    if not eps:
        return "—"
    err = sum(e["final_task_error"] for e in eps) / len(eps)
    return f"{sum(e['success'] for e in eps)}/{len(eps)} · {err:.3f}"


print(f"# Noise-steering study status ({time.strftime('%Y-%m-%d %H:%M')})\n")
print("## Training\n")
eps = jsonl(R / "steer-train" / "training_episodes.jsonl")
metrics = jsonl(R / "steer-train" / "learning_metrics.jsonl")
if metrics:
    m = metrics[-1]
    rate = m["decisions"] / max(m["elapsed_s"], 1)
    print(f"- decisions {m['decisions']}/{DECISIONS}, {m['env_steps']} simulator steps, {rate * 3600:.0f} decisions/h, "
          f"~{(DECISIONS - m['decisions']) / max(rate, 1e-6) / 60:.0f} min left"
          + "".join(f", {k.split('/')[-1]} {v:.4g}" for k, v in m.items() if k.startswith("train/")))
if eps:
    rand = [e for e in eps if e["random_phase"]]
    learned = [e for e in eps if not e["random_phase"]]
    print(f"- random-noise phase: {sum(e['success'] for e in rand)}/{len(rand)} episodes succeeded")
    if learned:
        thirds = [learned[i * len(learned) // 3:(i + 1) * len(learned) // 3] for i in range(3)]
        print("- learning phase by thirds: " + ", ".join(f"{sum(e['success'] for e in t)}/{len(t)}" for t in thirds))
        last = learned[-30:]
        print(f"- last {len(last)} episodes: {sum(e['success'] for e in last)}/{len(last)}; outcome types "
              f"{dict(Counter(kind(e) for e in last))}")
if (R / "steer-train" / "report.json").exists():
    print("- training finished:", (R / "steer-train" / "report.json").read_text().replace("\n", " "))

print("\n## 15 held-out pull-out scenes × 5 conditions\n")
print("Cell: successes/episodes · mean final remaining rack travel (lower is better)\n")
print("| Condition | Frozen SmolVLA | Nominal residual | Physics-rand. residual | Noise steering |")
print("| --- | :---: | :---: | :---: | :---: |")
for p in PRESETS:
    print(f"| `{p}` | {cell(RK / f'rk-eval-base-{p}')} | {cell(RK / f'rk-eval-nom-{p}')} | "
          f"{cell(RK / f'rk-eval-phys-{p}')} | {cell(R / f'steer-eval-{p}')} |")

print("\n## Paired comparisons (steering vs each, same scenes)\n")
for p in PRESETS:
    for ref in ("base", "nom", "phys"):
        f = R / f"steer-eval-{p}" / f"vs_{ref}.json"
        if f.exists():
            s = json.loads(f.read_text())
            c = s["counts"]
            print(f"- `{p}` vs {ref}: rescues {c['rescues']}, regressions {c['regressions']}, "
                  f"exact McNemar p={s['mcnemar_p_value']:.3g}, identical initial states {s['identical_initial_state']}")

print("\n## Outcome types (nominal and pooled over conditions)\n")
for label, root, prefix in [("Frozen SmolVLA", RK, "rk-eval-base-"), ("Physics-rand. residual", RK, "rk-eval-phys-"),
                            ("Noise steering", R, "steer-eval-")]:
    nominal = Counter(kind(e) for e in jsonl(root / f"{prefix}nominal" / "episodes.jsonl"))
    pooled = Counter(kind(e) for p in PRESETS for e in jsonl(root / f"{prefix}{p}" / "episodes.jsonl"))
    print(f"- {label}: nominal {dict(nominal)}; pooled {dict(pooled)}")

print("\n## Frozen SmolVLA over noise seeds (held-out nominal)\n")
base = defaultdict(dict)
for d in [RK / "rk-eval-base-nominal"] + sorted(R.glob("base-noise-*")):
    for e in jsonl(d / "episodes.jsonl"):
        base[e["seed"]][e["policy_seed"]] = e["success"]
if base:
    total = sum(len(v) for v in base.values())
    succ = sum(sum(v.values()) for v in base.values())
    print(f"- {succ}/{total} episodes = {succ / total:.2f} expected success per scene over noise seeds "
          f"({len(base)} scenes; seed 0 alone: {sum(v.get(0, False) for v in base.values())}/{len(base)})")
    print(f"- scenes solved by at least one noise seed: {sum(any(v.values()) for v in base.values())}/{len(base)}")
    steer = {e["seed"]: e["success"] for e in jsonl(R / "steer-eval-nominal" / "episodes.jsonl")}
    if steer:
        print(f"- noise steering (deterministic): {sum(steer.values())}/{len(steer)}")
        print("- per scene (seed: base successes over noise seeds → steering): " + ", ".join(
            f"{s}: {sum(base[s].values())}/{len(base[s])}→{'S' if steer.get(s) else 'F'}" for s in sorted(base)))

print("\n## Job states\n")
for d in ["steer-train"] + [f"steer-eval-{p}" for p in PRESETS] + ["steer-videos-nominal", "base-noise-1_2_3",
                                                                    "base-noise-4_5_6", "base-noise-7"]:
    done = (R / d / ("report.json" if d == "steer-train" else "eval_report.json")).exists()
    failed = sorted(x.name for x in R.glob(d + ".failed*.log"))
    state = "done" if done else ("running" if (R / d).exists() else "pending")
    print(f"- {d}: {state}" + (f" (failures: {', '.join(failed)})" if failed else ""))
