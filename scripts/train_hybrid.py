"""Hybrid Residual BC warm-start + AWR fine-tuning that cannot silently overwrite a better policy.

best_policy.pt starts as the BC policy and is replaced only when a candidate does better on a fixed set of
noise-free validation episodes. A candidate that does worse is rolled back.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _sample_balanced_indices(int_idx, auto_idx, batch_size: int, intervention_ratio: float, n_total: int, device: str):
    import torch

    if len(int_idx) > 0 and len(auto_idx) > 0:
        int_bs = max(1, int(round(batch_size * intervention_ratio)))
        auto_bs = max(1, batch_size - int_bs)
        b_int = int_idx[torch.randint(0, len(int_idx), (int_bs,), device=device)]
        b_auto = auto_idx[torch.randint(0, len(auto_idx), (auto_bs,), device=device)]
        return torch.cat([b_int, b_auto], dim=0)
    return torch.randint(0, n_total, (min(batch_size, n_total),), device=device)


def _draw(probs, int_idx, auto_idx, batch_size: int, intervention_ratio: float, n_total: int, device: str):
    """Demo minibatch: kitchen-balanced when probs is given, else the original intervention-ratio sampler."""
    import torch

    if probs is not None:
        return torch.multinomial(probs, batch_size, replacement=True)
    return _sample_balanced_indices(int_idx, auto_idx, batch_size, intervention_ratio, n_total, device)


def _apply_pending_action_dropout(ob, obs_mean, drop_prob: float, device: str):
    import torch

    if drop_prob > 0.0 and ob.shape[1] >= 28:
        drop_mask = (torch.rand(len(ob), 1, device=device) < drop_prob).float()
        ob[:, 16:28] = ob[:, 16:28] * (1.0 - drop_mask) + obs_mean[16:28] * drop_mask
    return ob


def train_bc_stage(
    policy,
    demo_data: dict,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    intervention_ratio: float,
    pending_action_dropout: float,
    obs_noise: float,
    device: str,
    probs_np=None,
) -> dict:
    import torch
    import torch.nn.functional as F

    obs_np = demo_data["obs"]
    act_np = demo_data["actions"]
    int_np = demo_data["intervened"]

    policy.set_obs_stats(obs_np.mean(axis=0), obs_np.std(axis=0))

    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(act_np, dtype=torch.float32, device=device)
    int_mask = torch.as_tensor(int_np, dtype=torch.bool, device=device)
    int_idx = torch.nonzero(int_mask, as_tuple=False).squeeze(-1)
    auto_idx = torch.nonzero(~int_mask, as_tuple=False).squeeze(-1)

    probs = None if probs_np is None else torch.as_tensor(probs_np, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    n = len(obs_np)
    steps_per_epoch = max(1, (n + batch_size - 1) // batch_size)
    policy.train()

    final_loss = 0.0
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for _ in range(steps_per_epoch):
            idx = _draw(probs, int_idx, auto_idx, batch_size, intervention_ratio, n, device)
            ob = obs_t[idx].clone()
            if obs_noise > 0.0:
                ob = ob + torch.randn_like(ob) * obs_noise * policy.obs_std
            ob = _apply_pending_action_dropout(ob, policy.obs_mean, pending_action_dropout, device)

            pred = policy(ob)
            loss = F.smooth_l1_loss(pred, act_t[idx], beta=0.1)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
            optimizer.step()
            epoch_loss += float(loss.item())

        final_loss = epoch_loss / steps_per_epoch
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            with torch.no_grad():
                policy.eval()
                full_pred = policy(obs_t)
                mse_all = float((full_pred - act_t).pow(2).mean().item())
                mse_int = float((full_pred[int_mask] - act_t[int_mask]).pow(2).mean().item()) if int_mask.any() else 0.0
                mse_zero = float((full_pred[~int_mask] - act_t[~int_mask]).pow(2).mean().item()) if (~int_mask).any() else 0.0
                policy.train()
            print(
                f"[BC] epoch {epoch:3d}/{epochs} | huber={final_loss:.5f} | "
                f"mse_int={mse_int:.5f} | mse_auto={mse_zero:.5f} | mse_all={mse_all:.5f}",
                flush=True,
            )

    policy.eval()
    return {
        "bc_epochs": epochs,
        "bc_final_loss": final_loss,
        "demo_steps": int(n),
        "intervention_steps": int(int_np.sum()),
        "intervention_ratio": float(intervention_ratio),
        "pending_action_dropout": float(pending_action_dropout),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-dir", type=Path, default=None, help="Directory of recorded .npz intervention demos")
    parser.add_argument("--audit-demos", action="store_true", help="Inspect label conflicts in --demo-dir and exit")
    parser.add_argument("--audit-window", type=int, default=15, help="Cleaning window used with --audit-demos")
    parser.add_argument("--init-policy", type=Path, default=None, help="Optional pretrained .pt policy to warm-start AWR")
    parser.add_argument("--checkpoint", default=None, help="Cached SmolVLA snapshot path (required if --awr-episodes > 0)")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "hybrid-safe-s200")
    parser.add_argument("--scale", type=float, default=None, help="Defaults to demo/init checkpoint scale, or 0.15 if pure AWR")
    parser.add_argument("--observation-mode", choices=["proprio", "fridge_ground_truth"], default=None)
    parser.add_argument("--perturbation", default="nominal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--net-arch", type=int, nargs="+", default=[256, 256])

    # Stage 1: BC
    parser.add_argument("--bc-epochs", type=int, default=100, help="Set 0 with --init-policy to skip Stage 1 and keep --demo-dir as BC anchor")
    parser.add_argument("--bc-batch-size", type=int, default=256)
    parser.add_argument("--bc-lr", type=float, default=3e-4)
    parser.add_argument("--intervention-weight", type=float, default=5.0, help="Deprecated alias kept for CLI compatibility")
    parser.add_argument("--intervention-ratio", type=float, default=0.70, help="Fraction of each BC minibatch sampled from intervened frames")
    parser.add_argument("--pending-action-dropout", type=float, default=0.50, help="Probability of masking obs[16:28] (SmolVLA pending action)")
    parser.add_argument("--obs-noise", type=float, default=0.005, help="Gaussian obs jitter (in std units) during BC for smoothness")

    # Demo cleaning and balancing (all off by default)
    parser.add_argument("--pre-intervention-drop", type=int, default=0, help="Drop N hands-off frames before each takeover")
    parser.add_argument("--gap-drop", type=int, default=0, help="Drop hands-off gaps of at most N frames inside a correction")
    parser.add_argument("--auto-frames", choices=["all", "none"], default="all", help="'none' trains on intervened frames only")
    parser.add_argument("--balance-kitchens", action="store_true", help="Equal sampling weight per kitchen seed (BC and AWR)")

    # Stage 2: AWR RL
    parser.add_argument("--explore-bias-y", type=float, default=0.0, help="Half-width of a per-episode left/right approach offset")
    parser.add_argument("--explore-bias-x", type=float, default=0.0, help="Half-width of a per-episode fwd/back approach offset")
    parser.add_argument("--explore-bias-prob", type=float, default=0.7, help="Fraction of online episodes that get an offset")
    parser.add_argument("--awr-episodes", type=int, default=48, help="Online RL episodes after BC (set 0 for BC-only)")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[200])
    parser.add_argument("--policy-seed-start", type=int, default=10000)
    parser.add_argument("--horizon", type=int, default=900)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--action-weight", type=float, default=0.001)
    parser.add_argument("--awr-beta", type=float, default=1.0, help="AWR temperature (lower = greedier toward fastest/highest-return steps)")
    parser.add_argument("--awr-max-weight", type=float, default=10.0)
    parser.add_argument("--awr-lr", type=float, default=2e-5)
    parser.add_argument("--awr-updates-per-ep", type=int, default=10)
    parser.add_argument("--awr-batch-size", type=int, default=256)
    parser.add_argument("--awr-success-only", action=argparse.BooleanOptionalAction, default=True, help="Sample only successful episodes for actor AWR updates")
    parser.add_argument("--critic-warmup-episodes", type=int, default=8, help="Episodes that train only V(s) before the actor moves")
    parser.add_argument("--critic-updates", type=int, default=200, help="V(s) gradient steps per episode")
    parser.add_argument("--min-successes", type=int, default=4, help="Successful episodes in the buffer before actor updates")
    parser.add_argument("--prior-weight", type=float, default=0.1, help="Pull toward the frozen starting policy on online states")
    parser.add_argument("--val-every", type=int, default=8, help="Validate (and accept or roll back) every N online episodes")
    parser.add_argument("--val-episodes", type=int, default=10, help="Noise-free episodes per validation")
    parser.add_argument("--val-seed-start", type=int, default=20000, help="First policy seed of the fixed validation set")
    parser.add_argument("--bc-anchor", type=float, default=0.3, help="Weight on demo BC loss during AWR to prevent forgetting interventions")
    parser.add_argument("--ou-sigma", type=float, default=0.025, help="Gentle OU exploration sigma during AWR rollouts")
    parser.add_argument("--ou-theta", type=float, default=0.50, help="OU mean-reversion rate (0.50 -> ~20-step correlation, no sustained drift)")
    args = parser.parse_args()

    if args.audit_demos:
        if args.demo_dir is None:
            parser.error("--audit-demos requires --demo-dir")
        from vla_rl.residual_bc_awr import audit_demo_dir

        audit_demo_dir(args.demo_dir.resolve(), window=args.audit_window)
        return

    # Resolve paths BEFORE chdir into robocasa.
    args.output = args.output.resolve()
    if args.demo_dir is not None:
        args.demo_dir = args.demo_dir.resolve()
    if args.init_policy is not None:
        args.init_policy = args.init_policy.resolve()
    if (args.output / "report.json").exists():
        parser.error("Use a fresh output directory; this directory already contains a run")
    if args.awr_episodes > 0 and not args.checkpoint:
        parser.error("--checkpoint is required when --awr-episodes > 0")
    if args.demo_dir is None and args.init_policy is None and args.awr_episodes <= 0:
        parser.error("Provide --demo-dir, --init-policy, or --awr-episodes > 0")
    if not 0.0 < args.intervention_ratio < 1.0:
        parser.error("--intervention-ratio must be in (0, 1)")
    if not 0.0 <= args.pending_action_dropout <= 1.0:
        parser.error("--pending-action-dropout must be in [0, 1]")
    if args.awr_episodes > 0 and args.init_policy is None and (args.demo_dir is None or args.bc_epochs <= 0):
        parser.error("Fine-tuning needs a starting policy: --init-policy, or --demo-dir with --bc-epochs > 0")
    if args.val_every < 1 or args.val_episodes < 1:
        parser.error("--val-every and --val-episodes must be at least 1")

    args.output.mkdir(parents=True, exist_ok=True)

    import torch
    import torch.nn.functional as F
    from vla_rl.residual_bc_awr import (
        OUExplorer,
        ResidualPolicyNet,
        ValueNet,
        apply_approach_bias,
        balanced_probs,
        compute_mc_returns,
        load_demo_dir,
        load_hybrid_checkpoint,
        save_hybrid_checkpoint,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    demo_data = None
    demo_probs = None
    if args.demo_dir is not None:
        demo_data = load_demo_dir(
            args.demo_dir, pre_drop=args.pre_intervention_drop, gap_drop=args.gap_drop, auto_frames=args.auto_frames
        )
        print(f"Demo frames: {len(demo_data['obs'])} kept, {demo_data['n_dropped']} dropped", flush=True)
        if args.balance_kitchens:
            demo_probs = balanced_probs(demo_data["intervened"], demo_data["seed"], args.intervention_ratio)
    init_meta = None
    policy = None

    if args.init_policy is not None:
        policy, init_meta = load_hybrid_checkpoint(args.init_policy, device=device)

    scale = (
        args.scale
        if args.scale is not None
        else (
            demo_data["scale"]
            if demo_data is not None and demo_data["scale"] is not None
            else (float(init_meta["scale"]) if init_meta is not None else 0.15)
        )
    )
    obs_mode = (
        args.observation_mode
        or (demo_data["observation_mode"] if demo_data is not None and demo_data["observation_mode"] else None)
        or (str(init_meta["observation_mode"]) if init_meta is not None else "fridge_ground_truth")
    )

    report = {
        "scale": float(scale),
        "observation_mode": obs_mode,
        "demo_dir": str(args.demo_dir) if args.demo_dir else None,
        "init_policy": str(args.init_policy) if args.init_policy else None,
        "awr_episodes": args.awr_episodes,
        "awr_success_only": args.awr_success_only,
        "critic_warmup_episodes": args.critic_warmup_episodes,
        "min_successes": args.min_successes,
        "prior_weight": args.prior_weight,
        "val_episodes": args.val_episodes,
        "ou_sigma": args.ou_sigma,
        "ou_theta": args.ou_theta,
        "bc_anchor": args.bc_anchor,
        "train_seeds": args.train_seeds,
        "pre_intervention_drop": args.pre_intervention_drop,
        "gap_drop": args.gap_drop,
        "auto_frames": args.auto_frames,
        "balance_kitchens": args.balance_kitchens,
        "explore_bias_x": args.explore_bias_x,
        "explore_bias_y": args.explore_bias_y,
        "explore_bias_prob": args.explore_bias_prob,
        "seed": args.seed,
    }

    # ---------------- Stage 1: Residual Behavioral Cloning ----------------
    if demo_data is not None and args.bc_epochs > 0:
        obs_dim = int(demo_data["obs"].shape[1])
        if policy is None:
            policy = ResidualPolicyNet(obs_dim=obs_dim, action_dim=6, hidden=tuple(args.net_arch)).to(device)
        elif policy.obs_dim != obs_dim:
            raise ValueError(f"Init policy obs_dim {policy.obs_dim} != demo obs_dim {obs_dim}")
        print(
            f"Stage 1 (BC): {demo_data['n_episodes']} demos ({demo_data['n_success']} successful), "
            f"{len(demo_data['obs'])} steps ({int(demo_data['intervened'].sum())} intervened), scale={scale}",
            flush=True,
        )
        bc_stats = train_bc_stage(
            policy,
            demo_data,
            epochs=args.bc_epochs,
            batch_size=args.bc_batch_size,
            lr=args.bc_lr,
            intervention_ratio=args.intervention_ratio,
            pending_action_dropout=args.pending_action_dropout,
            obs_noise=args.obs_noise,
            device=device,
            probs_np=demo_probs,
        )
        report["bc"] = bc_stats
        bc_path = args.output / "bc_policy.pt"
        save_hybrid_checkpoint(bc_path, policy, scale=scale, observation_mode=obs_mode, metadata=bc_stats)
        print(f"Saved BC checkpoint: {bc_path}", flush=True)

    # ---------------- Stage 2: Online AWR RL Fine-Tuning ----------------
    if args.awr_episodes > 0:
        os.chdir(ROOT / "robocasa")
        sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT.resolve()]
        os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("NUMBA_CACHE_DIR", str(args.output / "numba-cache"))

        from lerobot.sim.integrations.robocasa import RoboCasaEnv
        from vla_rl.perturbations import PRESETS, PerturbationWrapper
        from vla_rl.residual import ResidualEnv
        from vla_rl.rewards import make_reward
        from vla_rl.seed_schedule import EpisodeSeedSchedule, seeded_reset
        from vla_rl.smolvla import FrozenSmolVLA
        from vla_rl.task_interfaces import task_diagnostics, task_observation

        env = RoboCasaEnv(task="CloseFridge", episode_length=args.horizon)
        if args.perturbation != "nominal":
            env = PerturbationWrapper(env, PRESETS[args.perturbation])

        try:
            base = FrozenSmolVLA(args.checkpoint, env, instruction="CloseFridge")
            eff_action_weight = args.action_weight / (scale ** 2) if scale > 0 else args.action_weight
            reward_fn = make_reward(
                "CloseFridge",
                action_weight=eff_action_weight,
                max_door_weight=0.5,
                closure_power=0.5,
                gamma=args.gamma,
            )
            wrapped = ResidualEnv(
                env,
                base,
                reward_fn,
                scale=scale,
                horizon=args.horizon,
                object_observation=task_observation("CloseFridge", obs_mode),
                diagnostics=task_diagnostics("CloseFridge"),
                terminate_on_success=True,
            )

            obs_dim = int(wrapped.observation_space.shape[0])
            if policy is None:
                policy = ResidualPolicyNet(obs_dim=obs_dim, action_dim=6, hidden=tuple(args.net_arch)).to(device)
            elif policy.obs_dim != obs_dim:
                raise ValueError(f"Policy obs_dim {policy.obs_dim} != env obs_dim {obs_dim}")

            # best_policy.pt is the incumbent: it starts as BC and only changes after a better validation.
            save_hybrid_checkpoint(
                args.output / "best_policy.pt",
                policy,
                scale=scale,
                observation_mode=obs_mode,
                metadata={"episode": 0, "source": "bc_init"},
            )
            ref_policy = copy.deepcopy(policy).eval().requires_grad_(False)

            value_net = ValueNet(
                obs_dim=obs_dim,
                hidden=tuple(args.net_arch),
                mask_world_base=policy.mask_world_base,
                obs_std_min=policy.obs_std_min,
            ).to(device)
            value_net.obs_mean.copy_(policy.obs_mean)
            value_net.obs_std.copy_(policy.obs_std)

            pi_opt = torch.optim.AdamW(policy.parameters(), lr=args.awr_lr, weight_decay=1e-4)
            v_opt = torch.optim.AdamW(value_net.parameters(), lr=3e-4, weight_decay=1e-4)

            # Prepare demo anchor tensors if BC demos exist.
            demo_obs_t = demo_act_t = demo_int_idx = demo_auto_idx = None
            demo_probs_t = None
            if demo_probs is not None:
                demo_probs_t = torch.as_tensor(demo_probs, dtype=torch.float32, device=device)
            if demo_data is not None and args.bc_anchor > 0.0:
                demo_obs_t = torch.as_tensor(demo_data["obs"], dtype=torch.float32, device=device)
                demo_act_t = torch.as_tensor(demo_data["actions"], dtype=torch.float32, device=device)
                demo_int_mask = torch.as_tensor(demo_data["intervened"], dtype=torch.bool, device=device)
                demo_int_idx = torch.nonzero(demo_int_mask, as_tuple=False).squeeze(-1)
                demo_auto_idx = torch.nonzero(~demo_int_mask, as_tuple=False).squeeze(-1)

            schedule = EpisodeSeedSchedule(args.train_seeds)
            explorer = OUExplorer(dim=6, sigma=args.ou_sigma, theta=args.ou_theta, dt=0.1, seed=args.seed)

            monitor_path = args.output / "monitor.csv"
            t_start = time.time()
            monitor_path.write_text(
                f'#{{"t_start": {t_start}, "env_id": "CloseFridge"}}\nr,l,t,is_success,task_error\n',
                encoding="utf-8",
            )

            buf_obs, buf_act, buf_ret, buf_succ, buf_kitchen = [], [], [], [], []
            bias_rng = np.random.default_rng(args.seed + 1)
            bias_width = np.zeros(6, dtype=np.float32)
            bias_width[0], bias_width[1] = args.explore_bias_x, args.explore_bias_y
            ep_summaries, validations = [], []
            n_success = 0

            def rollout(env_seed, policy_seed, explore, bias=None):
                obs, _ = seeded_reset(wrapped.reset, env_seed, options={"policy_seed": policy_seed})
                explorer.reset()
                policy.eval()
                ep_o, ep_a, ep_r, success, openness = [], [], [], False, 1.0
                first_openness = None
                for _ in range(args.horizon):
                    noise = explorer.sample() if explore else 0.0
                    action = np.clip(policy.act(obs) + noise, -1.0, 1.0).astype(np.float32)
                    if bias is not None:
                        action = apply_approach_bias(action, bias, openness if ep_o else None, first_openness)
                    ep_o.append(obs.copy())
                    ep_a.append(action.copy())
                    obs, reward, terminated, truncated, info = wrapped.step(action)
                    ep_r.append(float(reward))
                    openness = float(info["reward_terms"].get("door_openness", 1.0))
                    if first_openness is None:
                        first_openness = openness
                    success = bool(info.get("is_success", False))
                    if success or terminated or truncated:
                        break
                return ep_o, ep_a, ep_r, success, openness

            def validate(episode):
                """Noise-free episodes on the same seeds every time: (successes, mean steps of successes)."""
                wins, lengths, per_kitchen = [], [], {}
                for i in range(args.val_episodes):
                    env_seed = args.train_seeds[i % len(args.train_seeds)]
                    _, _, ep_r, success, _ = rollout(env_seed, args.val_seed_start + i, explore=False)
                    wins.append(success)
                    per_kitchen.setdefault(env_seed, []).append(success)
                    if success:
                        lengths.append(len(ep_r))
                mean_len = float(np.mean(lengths)) if lengths else float(args.horizon)
                by_kitchen = {str(k): f"{sum(v)}/{len(v)}" for k, v in per_kitchen.items()}
                validations.append({"episode": episode, "successes": int(sum(wins)), "mean_success_steps": mean_len,
                                    "per_kitchen": by_kitchen})
                print(f"[VAL] after ep {episode}: {sum(wins)}/{args.val_episodes} successes, "
                      f"mean steps when successful {mean_len:.0f} | {by_kitchen}", flush=True)
                return int(sum(wins)), mean_len

            best_wins, best_len = validate(0)
            best_weights = copy.deepcopy(policy.state_dict())

            for ep in range(1, args.awr_episodes + 1):
                env_seed = schedule.next()
                policy_seed = args.policy_seed_start + ep - 1
                bias = None
                if bias_width.any() and bias_rng.random() < args.explore_bias_prob:
                    bias = (bias_rng.uniform(-1.0, 1.0, size=6) * bias_width).astype(np.float32)
                ep_o, ep_a, ep_r, success, final_openness = rollout(env_seed, policy_seed, explore=True, bias=bias)
                ep_len, ep_return = len(ep_r), float(sum(ep_r))
                n_success += int(success)
                ep_ret_to_go = compute_mc_returns(np.asarray(ep_r, dtype=np.float32), gamma=args.gamma)

                # Held-out critic check: score V(s) on this episode BEFORE training on it.
                with torch.no_grad():
                    ep_obs_t = torch.as_tensor(np.asarray(ep_o, dtype=np.float32), device=device)
                    ep_ret_t = torch.as_tensor(ep_ret_to_go, device=device)
                    resid = ep_ret_t - value_net(ep_obs_t)
                    ret_var = float(ep_ret_t.var(unbiased=False))
                    explained = float(1.0 - float(resid.var(unbiased=False)) / ret_var) if ret_var > 1e-4 else None

                buf_obs.append(np.asarray(ep_o, dtype=np.float32))
                buf_act.append(np.asarray(ep_a, dtype=np.float32))
                buf_ret.append(ep_ret_to_go)
                buf_succ.append(np.full(ep_len, success, dtype=bool))
                buf_kitchen.append(env_seed)

                elapsed = time.time() - t_start
                with monitor_path.open("a", encoding="utf-8") as f:
                    f.write(f"{ep_return:.6f},{ep_len},{elapsed:.6f},{success},{final_openness}\n")
                ep_summaries.append({
                    "episode": ep,
                    "seed": env_seed,
                    "success": success,
                    "steps": ep_len,
                    "return": ep_return,
                    "final_openness": final_openness,
                    "critic_explained_variance": explained,
                    "bias_xy": [0.0, 0.0] if bias is None else [float(bias[0]), float(bias[1])],
                })
                print(
                    f"[AWR] ep {ep:2d}/{args.awr_episodes} | seed={env_seed} | succ={str(success):5s} | "
                    f"steps={ep_len:3d} | ret={ep_return:+7.3f} | open={final_openness:.3f} | critic_ev={'n/a' if explained is None else format(explained, '+.2f')}"
                    + ("" if bias is None else f" | bias_xy=({bias[0]:+.2f},{bias[1]:+.2f})"),
                    flush=True,
                )

                all_obs = np.concatenate(buf_obs, axis=0)
                all_act = np.concatenate(buf_act, axis=0)
                all_ret = np.concatenate(buf_ret, axis=0)
                all_succ = np.concatenate(buf_succ, axis=0)

                # 1) Fit ValueNet V(s) on ALL episodes (successes + failures) so advantages stay grounded.
                obs_t = torch.as_tensor(all_obs, dtype=torch.float32, device=device)
                act_t = torch.as_tensor(all_act, dtype=torch.float32, device=device)
                ret_t = torch.as_tensor(all_ret, dtype=torch.float32, device=device)
                succ_t = torch.as_tensor(all_succ, dtype=torch.bool, device=device)
                n_buf = len(all_obs)

                value_net.train()
                for _ in range(args.critic_updates):
                    idx = torch.randint(0, n_buf, (min(args.awr_batch_size, n_buf),), device=device)
                    v_loss = (value_net(obs_t[idx]) - ret_t[idx]).pow(2).mean()
                    v_opt.zero_grad()
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(value_net.parameters(), 2.0)
                    v_opt.step()

                # 2) Actor update, only once the critic is warm and there is enough success data.
                if ep <= args.critic_warmup_episodes:
                    print(f"  -> Critic warm-up {ep}/{args.critic_warmup_episodes}; actor unchanged.", flush=True)
                elif args.awr_success_only and n_success < args.min_successes:
                    print(f"  -> Actor unchanged ({n_success}/{args.min_successes} successes collected).", flush=True)
                else:
                    valid_mask = succ_t if args.awr_success_only else torch.ones_like(succ_t, dtype=torch.bool)
                    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                    value_net.eval()
                    kitchen_t = torch.as_tensor(
                        np.concatenate([np.full(len(o), k) for o, k in zip(buf_obs, buf_kitchen)]), device=device
                    )[valid_idx]
                    per_ep_t = torch.as_tensor(
                        np.concatenate([np.full(len(o), 1.0 / len(o), dtype=np.float32) for o in buf_obs]), device=device
                    )[valid_idx]
                    with torch.no_grad():
                        adv_valid = ret_t[valid_idx] - value_net(obs_t[valid_idx])
                        awr_w_valid = torch.ones_like(adv_valid)
                        draw_p = torch.ones_like(adv_valid)
                        if args.balance_kitchens:
                            groups = [kitchen_t == k for k in kitchen_t.unique()]
                        else:
                            groups = [torch.ones_like(kitchen_t, dtype=torch.bool)]
                        for g in groups:
                            a = adv_valid[g]
                            z = (a - a.mean()) / a.std().clamp(min=1e-4)
                            awr_w_valid[g] = torch.exp(z / args.awr_beta).clamp(min=0.1, max=args.awr_max_weight)
                            if args.balance_kitchens:
                                draw_p[g] = per_ep_t[g] / per_ep_t[g].sum()

                    # Success-filtered AWR + demo BC anchor + pull toward the starting policy.
                    policy.train()
                    n_valid = len(valid_idx)
                    for _ in range(args.awr_updates_per_ep):
                        if args.balance_kitchens:
                            sub = torch.multinomial(draw_p, args.awr_batch_size, replacement=True)
                        else:
                            sub = torch.randint(0, n_valid, (min(args.awr_batch_size, n_valid),), device=device)
                        idx = valid_idx[sub]
                        ob = _apply_pending_action_dropout(
                            obs_t[idx].clone(), policy.obs_mean, args.pending_action_dropout, device
                        )
                        per_step = F.smooth_l1_loss(policy(ob), act_t[idx], beta=0.1, reduction="none").mean(dim=-1)
                        w = awr_w_valid[sub]
                        loss = (per_step * w).sum() / w.sum().clamp(min=1e-6)

                        if demo_obs_t is not None:
                            d_idx = _draw(
                                demo_probs_t, demo_int_idx, demo_auto_idx, args.awr_batch_size,
                                args.intervention_ratio, len(demo_obs_t), device,
                            )
                            d_ob = _apply_pending_action_dropout(
                                demo_obs_t[d_idx].clone(), policy.obs_mean, args.pending_action_dropout, device
                            )
                            bc_loss = F.smooth_l1_loss(policy(d_ob), demo_act_t[d_idx], beta=0.1)
                            loss = loss + args.bc_anchor * bc_loss

                        if args.prior_weight > 0.0:
                            p_idx = torch.randint(0, n_buf, (min(args.awr_batch_size, n_buf),), device=device)
                            with torch.no_grad():
                                ref = ref_policy(obs_t[p_idx])
                            loss = loss + args.prior_weight * F.smooth_l1_loss(policy(obs_t[p_idx]), ref, beta=0.1)

                        pi_opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
                        pi_opt.step()
                    policy.eval()

                # 3) Accept the candidate or roll it back.
                if ep % args.val_every == 0 or ep == args.awr_episodes:
                    changed = any(not torch.equal(v, best_weights[k]) for k, v in policy.state_dict().items())
                    if not changed:
                        print("  -> Policy identical to the incumbent; skipping validation.", flush=True)
                        continue
                    wins, mean_len = validate(ep)
                    if wins > best_wins or (wins == best_wins and wins > 0 and mean_len < 0.95 * best_len):
                        best_wins, best_len = wins, mean_len
                        best_weights = copy.deepcopy(policy.state_dict())
                        save_hybrid_checkpoint(
                            args.output / "best_policy.pt",
                            policy,
                            scale=scale,
                            observation_mode=obs_mode,
                            metadata={"episode": ep, "val_successes": wins, "val_episodes": args.val_episodes},
                        )
                        print("  -> Accepted: saved new best_policy.pt.", flush=True)
                    elif wins < best_wins:
                        policy.load_state_dict(best_weights)
                        pi_opt = torch.optim.AdamW(policy.parameters(), lr=args.awr_lr, weight_decay=1e-4)
                        print(f"  -> Rolled back to the incumbent ({best_wins}/{args.val_episodes}).", flush=True)
                    else:
                        print("  -> Tie: keep training, best_policy.pt unchanged.", flush=True)

            save_hybrid_checkpoint(
                args.output / "awr_policy.pt",
                policy,
                scale=scale,
                observation_mode=obs_mode,
                metadata={"episodes": args.awr_episodes},
            )
            report["awr"] = {
                "episodes": ep_summaries,
                "success_rate": float(np.mean([e["success"] for e in ep_summaries])),
                "total_steps": int(sum(e["steps"] for e in ep_summaries)),
                "validations": validations,
            }
        finally:
            env.close()

    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "awr"}, indent=2))
    if "awr" in report:
        print(f"AWR overall training success rate: {report['awr']['success_rate']:.3f}")
        print(f"Deploy {args.output / 'best_policy.pt'} (awr_policy.pt is just the last candidate).")


if __name__ == "__main__":
    main()