"""Evaluate a trained BC/AWR hybrid residual policy (.pt) on CloseFridge and save videos."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _compare_eval_reports(baseline: Path, candidate: Path) -> None:
    def load(path: Path):
        out = {}
        for e in json.loads(path.read_text(encoding="utf-8"))["episodes"]:
            key = (e["seed"], e["policy_seed"])
            if key in out:
                raise SystemExit(f"{path}: repeated kitchen/policy seed (bias sweep report?); compare single-bias runs")
            out[key] = bool(e["success"])
        return out

    def mcnemar_exact(fixed: int, broke: int) -> float:
        n = fixed + broke
        if n == 0:
            return 1.0
        return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(fixed, broke) + 1)) * 0.5**n)

    print("Exploratory guided-policy comparison only: seed equality does not verify numeric initial states or matched study contracts.")
    a, b = load(baseline), load(candidate)
    if a.keys() != b.keys():
        raise SystemExit("The two reports cover different kitchen/policy seeds; rerun with identical --seeds and --policy-seeds")

    def line(name: str, keys: list):
        fixed = sum(b[k] and not a[k] for k in keys)
        broke = sum(a[k] and not b[k] for k in keys)
        print(
            f"{name:12s} baseline {sum(a[k] for k in keys):3d}/{len(keys):<3d} "
            f"candidate {sum(b[k] for k in keys):3d}/{len(keys):<3d} "
            f"fixed {fixed:2d} broke {broke:2d}  p={mcnemar_exact(fixed, broke):.4f}"
        )

    for seed in sorted({k[0] for k in a}):
        line(f"kitchen {seed}", [k for k in a if k[0] == seed])
    line("ALL", list(a))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"), default=None,
                        help="Run paired McNemar comparison on two eval_report.json files and exit")
    parser.add_argument("--scale", type=float, default=None, help="Auto-read from .pt checkpoint unless overridden")
    parser.add_argument("--seeds", type=int, nargs="+", default=[200])
    parser.add_argument("--policy-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--horizon", type=int, default=900)
    parser.add_argument("--perturbation", default="nominal")
    parser.add_argument("--approach-bias-y", type=float, nargs="+", default=[0.0],
                        help="Sweep constant left(+)/right(-) offsets applied until the door moves")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "eval-hybrid")
    args = parser.parse_args()

    if args.compare is not None:
        _compare_eval_reports(args.compare[0].resolve(), args.compare[1].resolve())
        return
    if args.model_path is None or not args.checkpoint:
        parser.error("--model-path and --checkpoint are required unless using --compare")

    # Resolve paths BEFORE chdir into robocasa.
    args.model_path = args.model_path.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_video:
        (args.output / "videos").mkdir(exist_ok=True)
        import imageio.v2 as imageio

    os.chdir(ROOT / "robocasa")
    sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT.resolve()]
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from lerobot.sim.integrations.robocasa import RoboCasaEnv
    from vla_rl.perturbations import PRESETS, PerturbationWrapper
    from vla_rl.residual import ResidualEnv
    from vla_rl.residual_bc_awr import apply_approach_bias, load_hybrid_checkpoint
    from vla_rl.rewards import make_reward
    from vla_rl.seed_schedule import seeded_reset
    from vla_rl.smolvla import FrozenSmolVLA
    from vla_rl.task_interfaces import task_diagnostics, task_observation

    policy, meta = load_hybrid_checkpoint(args.model_path, device="cuda")
    scale = float(args.scale) if args.scale is not None else float(meta["scale"])
    obs_mode = str(meta.get("observation_mode", "fridge_ground_truth"))

    env = RoboCasaEnv(task="CloseFridge", episode_length=args.horizon)
    if args.perturbation != "nominal":
        env = PerturbationWrapper(env, PRESETS[args.perturbation])

    try:
        base = FrozenSmolVLA(args.checkpoint, env, instruction="CloseFridge")
        reward_fn = make_reward("CloseFridge", action_weight=0.0)
        wrapped = ResidualEnv(
            env,
            base,
            reward_fn,
            scale=scale,
            horizon=args.horizon,
            object_observation=task_observation("CloseFridge", obs_mode),
            diagnostics=task_diagnostics("CloseFridge"),
        )

        episodes = []
        for bias_y, seed in [(b, s) for b in args.approach_bias_y for s in args.seeds]:
            bias = np.array([0.0, bias_y, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            for pseed in args.policy_seeds:
                obs, _ = seeded_reset(wrapped.reset, seed, options={"policy_seed": pseed})
                frames = []
                contact_steps = 0
                sats, norms = [], []
                success = False
                final_openness = 1.0
                first_openness = None
                steps = 0

                for step in range(1, args.horizon + 1):
                    action = policy.act(obs)
                    if bias_y != 0.0:
                        action = apply_approach_bias(
                            action, bias, final_openness if first_openness is not None else None, first_openness
                        )
                    obs, _, terminated, truncated, info = wrapped.step(action)
                    steps = step
                    final_openness = float(info["reward_terms"].get("door_openness", 1.0))
                    if first_openness is None:
                        first_openness = final_openness
                    diag = info.get("diagnostics", {})
                    if diag.get("gripper_fixture_contact", False) or diag.get("gripper_door_contact", False):
                        contact_steps += 1
                    sats.append(float(info.get("residual_saturation_fraction", 0.0)))
                    norms.append(float(info.get("executed_correction_norm", 0.0)))
                    if args.save_video and (step % 2 == 0):
                        cam = env.unwrapped._env.env.sim.render(
                            height=256, width=256, camera_name="robot0_agentview_left"
                        )[::-1]
                        frames.append(cam)
                    if bool(info.get("is_success", False)):
                        success = True
                        break
                    if terminated or truncated:
                        break

                ep = {
                    "seed": seed,
                    "policy_seed": pseed,
                    "bias_y": bias_y,
                    "success": success,
                    "steps": steps,
                    "final_openness": final_openness,
                    "diagnostics": {
                        "contact_steps": contact_steps,
                        "mean_residual_saturation_fraction": float(np.mean(sats)) if sats else 0.0,
                        "mean_executed_correction_norm": float(np.mean(norms)) if norms else 0.0,
                    },
                }
                episodes.append(ep)
                print(
                    (seed, pseed, bias_y, success, steps, round(final_openness, 3), contact_steps,
                     round(ep["diagnostics"]["mean_residual_saturation_fraction"], 3),
                     round(ep["diagnostics"]["mean_executed_correction_norm"], 3)),
                    flush=True,
                )
                if args.save_video and frames:
                    imageio.mimsave(
                        args.output / "videos" / f"hybrid_s{seed}_p{pseed}{'' if bias_y == 0 else f'_by{bias_y:+.2f}'}.mp4",
                        frames,
                        fps=20,
                    )

        report = {
            "method": "guided_residual_bc_awr",
            "study_role": "auxiliary; excluded from main TD3 comparison",
            "checkpoint": str(args.checkpoint),
            "task": "CloseFridge", "horizon": args.horizon,
            "perturbation": args.perturbation,
            "approach_bias_y": args.approach_bias_y,
            "training_metadata": meta.get("metadata", {}),
            "model_path": str(args.model_path),
            "scale": scale,
            "observation_mode": obs_mode,
            "success_rate": float(np.mean([e["success"] for e in episodes])),
            "episodes": episodes,
        }
        (args.output / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for b in args.approach_bias_y:
            for s in args.seeds:
                group = [e for e in episodes if e["bias_y"] == b and e["seed"] == s]
                wins = sum(e["success"] for e in group)
                print(f"bias_y={b:+.2f} kitchen {s}: {wins}/{len(group)}")
        print(f"Overall success rate: {report['success_rate']:.3f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()