"""Compare frozen SmolVLA across three physically checked sponge start states."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_study import _save_rollout_video
from vla_rl.model_identity import numeric_model_identity
from vla_rl.scrub_start_diagnostics import (
    CONDITIONS, PICKUP_HOLD_STEPS, PICKUP_LIFT_M, REVERSAL_STROKE_M, SETTLE_STEPS,
    AssistedSetup, ScrubRolloutMetrics, ScrubScene, SetupError, validate_start,
)
from vla_rl.seed_schedule import seeded_reset


def run_seed(env, policy, seed, policy_seed, window, output):
    import numpy as np

    seeded_reset(env.reset, seed)
    base_scene = ScrubScene(env.unwrapped._env.env)
    matching_qpos = base_scene.data.qpos.copy()
    matching_qvel = base_scene.data.qvel.copy()
    initial_height = float(base_scene.pose(base_scene.sponge_id)[0][2])
    scene_key = hashlib.sha256(matching_qpos.tobytes() + matching_qvel.tobytes()).hexdigest()
    model_key = numeric_model_identity(base_scene.kitchen.sim.model)["sha256"]
    for condition in CONDITIONS:
        record = {
            "seed": seed, "policy_seed": policy_seed, "condition": condition,
            "scene_state_sha256": scene_key, "model_sha256": model_key,
        }
        failures = []
        handoff = None
        for attempt in range(1 if condition == "counter" else 4):
            raw, _ = seeded_reset(env.reset, seed)
            scene = ScrubScene(env.unwrapped._env.env)
            if not (
                numeric_model_identity(scene.kitchen.sim.model)["sha256"] == model_key
                and np.allclose(scene.data.qpos, matching_qpos, atol=1e-5, rtol=0)
                and np.allclose(scene.data.qvel, matching_qvel, atol=1e-5, rtol=0)
            ):
                failures.append("Reset did not match the seed's reference simulator state")
                break
            setup = None
            try:
                if condition != "counter":
                    setup = AssistedSetup(env, scene, raw)
                    raw = setup.prepare(condition, attempt)
                handoff = validate_start(scene, condition)
                break
            except SetupError as error:
                failures.append(f"Attempt {attempt + 1}: {error}")
        if handoff is None:
            yield dict(record, status="setup_failed", setup_failures=failures)
            continue

        scene.clear_native_contact_history()
        policy.reset(policy_seed)
        metrics = ScrubRolloutMetrics(initial_height, assisted=condition != "counter")
        frames = [video_frame(raw)]
        for _ in range(window):
            action, _ = policy.action(raw)
            raw, _, _, truncated, info = env.step(action)
            metrics.update(scene, action, bool(info.get("is_success", False)))
            frames.append(video_frame(raw))
            if truncated or info.get("done", False):
                break
        video = _save_rollout_video(frames, output / "videos" / f"{seed}-{condition}.mp4")
        yield dict(
            record, status="scored" if metrics.steps == window else "interrupted",
            setup_steps=0 if setup is None else setup.steps, setup_failures=failures,
            handoff=handoff, video=video, **metrics.summary(),
        )


def video_frame(raw):
    import numpy as np

    names = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
    return np.concatenate([raw["pixels"][name] for name in names], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT,
                        help="Checkout containing the installed RoboCasa submodule")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102, 103, 104])
    parser.add_argument("--policy-seed", type=int, default=10000)
    parser.add_argument("--window", type=int, default=350)
    parser.add_argument("--instruction", default="ScrubCuttingBoard")
    args = parser.parse_args()
    if args.window < 1 or min([args.policy_seed, *args.seeds]) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a positive window and distinct nonnegative scene seeds")
    args.output = args.output.resolve()
    simulator_checkout = args.project_root.resolve() / "robocasa"
    if not (simulator_checkout / "robocasa").is_dir():
        parser.error("Provide --project-root pointing to a checkout with an initialized RoboCasa submodule")
    explicit_checkpoint = str(Path(args.checkpoint).resolve()) if args.checkpoint else None
    os.chdir(simulator_checkout)
    checkout_roots = {ROOT, args.project_root.resolve()}
    sys.path[:] = [entry for entry in sys.path if Path(entry or os.getcwd()).resolve() not in checkout_roots]
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.output / "numba-cache"))

    from huggingface_hub import snapshot_download
    from lerobot.sim.integrations.robocasa import RoboCasaEnv
    from vla_rl.smolvla import FrozenSmolVLA

    checkpoint = explicit_checkpoint or snapshot_download(
        "lerobot/smolvla_robocasa", local_files_only=True, allow_patterns=["*.json", "*.safetensors"]
    )
    report = {
        "experiment": "frozen-vla assisted-initialization diagnostic",
        "instruction": args.instruction,
        "checkpoint": str(checkpoint),
        "scene_seeds": args.seeds,
        "policy_seed": args.policy_seed,
        "scored_window_steps": args.window,
        "pickup_lift_m": PICKUP_LIFT_M,
        "pickup_hold_steps": PICKUP_HOLD_STEPS,
        "assisted_settle_steps": SETTLE_STEPS,
        "reversal_stroke_m": REVERSAL_STROKE_M,
        "episodes": [],
    }
    env = RoboCasaEnv(
        task="ScrubCuttingBoard", episode_length=args.window, obj_registries=("objaverse", "lightwheel")
    )
    try:
        policy = FrozenSmolVLA(checkpoint, env, instruction=args.instruction)
        for seed in args.seeds:
            for episode in run_seed(env, policy, seed, args.policy_seed, args.window, args.output):
                report["episodes"].append(episode)
                with (args.output / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(episode) + "\n")
                print(json.dumps(episode), flush=True)
    finally:
        env.close()
        report["matched_scored_seeds"] = [
            seed for seed in args.seeds
            if {ep["condition"] for ep in report["episodes"] if ep["seed"] == seed and ep["status"] == "scored"}
            == set(CONDITIONS)
        ]
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
