"""Train a latent-noise steering policy for frozen SmolVLA (DSRL-style TD3; see vla_rl.noise_steering).

One decision per 50-step SmolVLA action chunk. Workers run in parallel processes, each with its own
frozen SmolVLA, cycling through the training seeds from different offsets. The final checkpoint is
the pre-registered model; intermediate checkpoints are kept for learning curves only.
"""
import argparse
import functools
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="SlideDishwasherRack")
    parser.add_argument("--observation-mode", default="rack_object_centric")
    parser.add_argument("--train-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--perturbation", default="nominal")
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--noise-dim", type=int, default=16)
    parser.add_argument("--basis-seed", type=int, default=0)
    parser.add_argument("--decisions", type=int, default=4800, help="Total steering decisions (chunks) across workers")
    parser.add_argument("--n-envs", type=int, default=3)
    parser.add_argument("--learning-starts", type=int, default=300, help="Uniform-random decisions before learning")
    parser.add_argument("--utd", type=int, default=4, help="Gradient updates per collected decision")
    parser.add_argument("--lr", type=float, default=1e-4, help="Actor and critic learning rate (the residual's critic rate)")
    parser.add_argument("--gamma", type=float, default=0.99, help="Per-decision discount")
    parser.add_argument("--explore-noise", type=float, default=0.3)
    parser.add_argument("--target-noise", type=float, default=0.2)
    parser.add_argument("--checkpoint-every", type=int, default=1200, help="Decisions between checkpoints")
    parser.add_argument("--pose-augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "src"))
    from vla_rl.task_interfaces import TASK_HORIZONS

    args.horizon = args.horizon or TASK_HORIZONS[args.task]
    args.output = args.output.resolve()
    if (args.output / "run_config.json").exists():
        parser.error("Use a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    from stable_baselines3 import TD3
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from vla_rl.noise_steering import NoiseSubspace, make_steering_env

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    subspace = NoiseSubspace(args.noise_dim, args.basis_seed)
    config = {"arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "method": "latent_noise_steering_td3", "noise_subspace": subspace.identity(),
              "chunk_steps": 50, "net_arch": {"pi": [512, 512], "qf": [1024, 1024]}}
    (args.output / "run_config.json").write_text(json.dumps(config, indent=2))

    fns = [functools.partial(make_steering_env, task=args.task, observation_mode=args.observation_mode,
                             seeds=args.train_seeds, horizon=args.horizon, noise_dim=args.noise_dim,
                             basis_seed=args.basis_seed, project_root=str(ROOT), perturbation=args.perturbation,
                             augment=args.pose_augment, obs_seed=args.seed + i,
                             start_index=(i * len(args.train_seeds)) // args.n_envs, cycle=True)
           for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns, start_method="spawn") if args.n_envs > 1 else DummyVecEnv(fns)

    episodes_path = args.output / "training_episodes.jsonl"
    metrics_path = args.output / "learning_metrics.jsonl"

    class Logger(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t0 = time.time()
            self.env_steps = 0
            self.norms = [[] for _ in range(args.n_envs)]
            self.next_ckpt = args.checkpoint_every

        def _on_step(self):
            infos, dones = self.locals["infos"], self.locals["dones"]
            actions = self.locals["actions"]
            for i, (info, done) in enumerate(zip(infos, dones)):
                self.env_steps += int(info.get("chunk_steps", 0))
                self.norms[i].append(float(np.linalg.norm(actions[i])))
                if done:
                    terms = info.get("reward_terms", {})
                    rec = {"decisions": int(self.num_timesteps), "env_steps": self.env_steps, "worker": i,
                           "seed": info.get("episode_seed"), "success": bool(info.get("episode_success")),
                           "final_task_error": terms.get("task_error"), "episode_steps": info.get("episode_steps"),
                           "episode_return": info.get("episode_return"),
                           "mean_raw_action_norm": float(np.mean(self.norms[i])),
                           "random_phase": bool(self.num_timesteps <= args.learning_starts)}
                    with episodes_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    self.norms[i] = []
            if self.n_calls % 25 == 0:
                values = {k: float(v) for k, v in self.model.logger.name_to_value.items() if k.startswith("train/")}
                with metrics_path.open("a") as f:
                    f.write(json.dumps({"decisions": int(self.num_timesteps), "env_steps": self.env_steps,
                                        "elapsed_s": time.time() - self.t0, **values}) + "\n")
            if self.num_timesteps >= self.next_ckpt:
                self.model.save(str(args.output / f"steer_decisions_{self.next_ckpt}"))
                self.next_ckpt += args.checkpoint_every
            return True

    try:
        model = TD3(
            "MlpPolicy", venv, learning_rate=args.lr, buffer_size=max(args.decisions + 1000, 10_000),
            learning_starts=args.learning_starts, batch_size=256, tau=0.005, gamma=args.gamma,
            train_freq=(1, "step"), gradient_steps=args.utd * args.n_envs, policy_delay=2,
            target_policy_noise=args.target_noise, target_noise_clip=0.5,
            action_noise=NormalActionNoise(np.zeros(args.noise_dim), args.explore_noise * np.ones(args.noise_dim)),
            policy_kwargs={"net_arch": {"pi": [512, 512], "qf": [1024, 1024]}},
            seed=args.seed, device="cuda", verbose=0)
        t0 = time.time()
        model.learn(total_timesteps=args.decisions, callback=Logger(), progress_bar=False)
        model.save(str(args.output / "steer_final"))
        eps = [json.loads(line) for line in episodes_path.open()] if episodes_path.exists() else []
        learned = [e for e in eps if not e["random_phase"]]
        thirds = [learned[i * len(learned) // 3:(i + 1) * len(learned) // 3] for i in range(3)]
        report = {"decisions": args.decisions, "elapsed_s": time.time() - t0, "episodes": len(eps),
                  "random_phase_success": f"{sum(e['success'] for e in eps if e['random_phase'])}/"
                                          f"{sum(e['random_phase'] for e in eps)}",
                  "learned_phase_success_by_thirds": [f"{sum(e['success'] for e in t)}/{len(t)}" for t in thirds],
                  "final_model": "steer_final.zip"}
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    finally:
        venv.close()


if __name__ == "__main__":
    main()
