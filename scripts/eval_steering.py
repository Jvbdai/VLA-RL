"""Evaluate a latent-noise steering policy (train_steering.py) on fixed seeds.

Writes episodes.jsonl records in eval_study.py's format (seed, policy_seed, repeat, success,
final_task_error, initial state/model hashes, ...) so compare_paired_eval.py pairs them with
base_vla runs on the same seeds and preset. The policy acts deterministically.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--policy-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--perturbation", default="nominal")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if (args.output / "episodes.jsonl").exists():
        parser.error("Output already contains episodes; use a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    run = json.loads((args.model_path.resolve().parent / "run_config.json").read_text())
    train = run["arguments"]

    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    from stable_baselines3 import TD3
    from vla_rl.model_identity import numeric_model_identity
    from vla_rl.noise_steering import NoiseSubspace, make_steering_env

    subspace = NoiseSubspace(train["noise_dim"], train["basis_seed"])
    if subspace.identity()["basis_sha256"] != run["noise_subspace"]["basis_sha256"]:
        raise SystemExit("Noise basis differs from the one used in training")
    frames = []
    env = make_steering_env(task=train["task"], observation_mode=train["observation_mode"], seeds=[],
                            horizon=train["horizon"], noise_dim=train["noise_dim"], basis_seed=train["basis_seed"],
                            project_root=str(ROOT), perturbation=args.perturbation, augment=False, cycle=False,
                            frame_sink=frames.append if args.save_video else None)
    model = TD3.load(str(args.model_path), device="cuda")
    if model.observation_space.shape != env.observation_space.shape:
        raise SystemExit("Checkpoint observation shape does not match the environment")
    (args.output / "run_config.json").write_text(json.dumps(
        {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
         "training_run": run}, indent=2, default=str))

    episodes = []
    for seed in args.seeds:
        for policy_seed in args.policy_seeds:
            frames.clear()
            start = time.perf_counter()
            obs, _ = env.reset(seed=seed, options={"policy_seed": policy_seed})
            sim = env.env.unwrapped._env.env.sim
            qpos, qvel = sim.data.qpos.copy(), sim.data.qvel.copy()
            record = {"seed": seed, "policy_seed": policy_seed, "repeat": 0,
                      "initial_state_sha256": hashlib.sha256(qpos.tobytes() + qvel.tobytes()).hexdigest(),
                      "initial_model_sha256": hashlib.sha256(sim.model.get_xml().encode()).hexdigest(),
                      "initial_numeric_model": numeric_model_identity(sim.model),
                      "instruction": train["task"], "method": "noise_steering", "perturbation": args.perturbation}
            actions, done, info = [], False, {}
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                actions.append([round(float(x), 4) for x in action])
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            success = bool(env.episode_success)
            record.update(success=success, steps=int(info["episode_steps"]),
                          completion_steps=int(info["episode_steps"]) if success else None,
                          final_task_error=info["reward_terms"].get("task_error"),
                          total_reward=round(float(env.episode_return), 4), decisions=len(actions),
                          steering_actions=actions, wall_time_s=time.perf_counter() - start,
                          diagnostics={k: v for k, v in info.get("diagnostics", {}).items()
                                       if isinstance(v, (bool, int, float))})
            if args.save_video and frames:
                import imageio.v2 as imageio
                path = args.output / "videos" / f"{train['task']}_noise_steering_{args.perturbation}_seed{seed}_policy{policy_seed}.mp4"
                path.parent.mkdir(parents=True, exist_ok=True)
                with imageio.get_writer(str(path), fps=20) as writer:
                    for frame in frames:
                        writer.append_data(frame)
                record["video"] = str(path)
            episodes.append(record)
            with (args.output / "episodes.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"seed {seed} policy {policy_seed}: success={success} error={record['final_task_error']:.3f} "
                  f"steps={record['steps']}", flush=True)
    n = len(episodes)
    report = {"episodes": n, "successes": sum(e["success"] for e in episodes),
              "mean_final_task_error": sum(e["final_task_error"] for e in episodes) / n,
              "model_path": str(args.model_path), "perturbation": args.perturbation}
    (args.output / "eval_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
