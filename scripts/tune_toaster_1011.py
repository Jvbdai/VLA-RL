"""Tune bounded TD3 corrections on one target-split toaster scene."""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
TASK = "CloseToasterOvenDoor"


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--task", TASK,
                    *map(str, args)], cwd=ROOT, check=True)


def evaluate(folder, policy_seeds, model=None, expected_scene=None):
    method = ["--method", "base_vla"] if model is None else [
        "--method", "residual_td3", "--model-path", model]
    run("eval_study.py", *method, "--seeds", 1011, "--episodes-per-seed", 1,
        "--policy-seeds", *policy_seeds, "--output", folder)
    episodes = json.loads((folder / "eval_report.json").read_text())["episodes"]
    if [(e["seed"], e["policy_seed"]) for e in episodes] != [(1011, s) for s in policy_seeds]:
        raise ValueError("Evaluation did not use the requested scene and policy seeds")
    scenes = {(e["initial_state_sha256"], e["initial_numeric_model"]["sha256"]) for e in episodes}
    if len(scenes) != 1:
        raise ValueError(f"Seed 1011 yielded different initial states or physics in {folder}")
    scene = list(scenes.pop())
    if expected_scene is not None and scene != expected_scene:
        raise ValueError(f"Scene differs from the development baseline in {folder}")
    wins = [e for e in episodes if e["success"]]
    return dict(scene_fingerprint=scene, model=str(model) if model else None, successes=len(wins), trials=len(episodes),
                rms_acceleration=mean(e["hand_acceleration_rms_m_s2"] for e in wins) if wins else None,
                steps_to_close=mean(e["completion_steps"] for e in wins) if wins else None)


def ranking(result):
    if not result["successes"]:
        return (0, 0, 0)
    return (result["successes"], -result["rms_acceleration"], -result["steps_to_close"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=18000, help="Training steps per candidate")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 6000:
        parser.error("Use at least 6000 steps to allow actor updates before model selection")
    out = args.output or ROOT / "runs" / datetime.now().strftime("toaster-1011-%Y%m%d-%H%M%S")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out}", flush=True)

    # Training policy seeds start at 10000 and advance each episode.
    development = range(100, 105)
    confirmation = range(200, 210)
    baseline = evaluate(out / "base-development", development)
    results = [baseline]
    for name, scale, regularization in [("small", 0.08, 1.0), ("moderate", 0.15, 0.3)]:
        folder = out / name
        run("train_residual.py", "--mode", "train", "--train-seeds", 1011,
            "--policy-seed", 10000, "--scale", scale, "--oc-l2-reg", regularization,
            "--steps", args.steps, "--checkpoint-every", args.steps // 2, "--output", folder)
        for label, filename in [("half", f"td3_step_{args.steps // 2}.zip"), ("final", "oc_td3.zip")]:
            results.append(evaluate(out / f"{name}-{label}", development, folder / filename,
                                    expected_scene=baseline["scene_fingerprint"]))

    winner = max(results, key=ranking)
    summary = dict(scene_seed=1011, development=results, selected=winner)
    summary_path = out / "selection.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    confirmed_base = evaluate(out / "base-confirmation", confirmation, expected_scene=baseline["scene_fingerprint"])
    summary["baseline_confirmation"] = confirmed_base
    summary["selected_confirmation"] = (
        evaluate(out / "selected-confirmation", confirmation, Path(winner["model"]),
                 expected_scene=baseline["scene_fingerprint"])
        if winner["model"] else confirmed_base)
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
