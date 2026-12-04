"""Train Object-Centric Residual TD3 (Kim et al., 2026) and run integration checks."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# StagedCloseFridgeReward has ~1.0 total return scale vs CloseFridgeReward's ~15.0.
STAGED_ACTION_WEIGHT_SCALE = 1.0 / 15.0


def main():
    from vla_rl.scrubbing import DEFAULT_PICKUP_HOLD_STEPS, DEFAULT_PICKUP_HORIZON, DEFAULT_PICKUP_LIFT_M

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "zero-check", "reward-check"), default="train")
    parser.add_argument("--algo", choices=("oc_td3",), default="oc_td3", help="Algorithm (object-centric residual TD3)")
    parser.add_argument(
        "--zero-policy-images",
        choices=["live", "recorded"],
        default="live",
        help="Recorded images isolate wrapper dynamics; not end-to-end equivalence",
    )
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "oc-td3-smoke")
    parser.add_argument("--instruction", default=None, help="Override checkpoint dataset task label; changes the policy contract")
    parser.add_argument("--checkpoint", help="Cached snapshot path; Hub lookup is offline")
    parser.add_argument("--steps", type=int, default=18000)
    parser.add_argument("--horizon", type=int, default=None, help="Defaults to task-specific registered horizon")
    parser.add_argument("--seed", type=int, default=0, help="Learner seed (zero-check simulator seed)")
    parser.add_argument("--policy-seed", type=int, default=10000)
    parser.add_argument("--scale", type=float, default=0.15)
    parser.add_argument("--include-gripper", action="store_true", help="Expand residual to 7-D arm+gripper (5:12)")
    parser.add_argument("--gripper-scale", type=float, default=2.0, help="Residual scale on gripper_close (dim 11)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=3000)
    parser.add_argument("--learning-starts", type=int, default=1800, help="Pure base-policy warmup steps before updates begin")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gradient-steps", type=int, help="Gradient updates per environment step")

    # Object-Centric Residual TD3 hyperparameters (Kim et al., Table 5 & Appendix A.6)
    parser.add_argument("--oc-actor-lr", type=float, help="Actor LR for oc_td3")
    parser.add_argument("--oc-critic-lr", type=float, default=1e-4, help="Critic LR for oc_td3")
    parser.add_argument(
        "--oc-l2-reg",
        type=float,
        help="Residual action L2 penalty weight in oc_td3 actor_loss (l2_reg * mean(delta_pi^2))",
    )
    parser.add_argument("--oc-critic-warmup", type=int, help="Critic gradient updates before actor updates")
    parser.add_argument("--oc-n-step", type=int, default=3, help="N-step TD return horizon")
    parser.add_argument("--oc-offline-fraction", type=float, help="Fraction of offline base-VLA transitions per batch")
    parser.add_argument("--oc-explore-noise", type=float, default=0.15, help="Arm exploration and TD3 target noise std")
    parser.add_argument("--oc-gripper-explore-noise", type=float,
                        help="Exploration noise std for the gripper residual dimension")
    parser.add_argument("--oc-noise-clip", type=float, default=0.5, help="Arm exploration and TD3 target noise clip")
    parser.add_argument("--oc-gripper-noise-clip", type=float,
                        help="Exploration noise clip for the gripper residual dimension")
    parser.add_argument("--oc-policy-delay", type=int, default=2, help="Critic updates per actor update")
    parser.add_argument("--pose-sigma-p", type=float, default=0.005, help="Max hierarchical uniform position noise in meters (Eq. 4)")
    parser.add_argument("--pose-sigma-q", type=float, default=0.1, help="Max hierarchical uniform orientation noise in radians (Eq. 4)")
    parser.add_argument("--pose-dropout", type=float, default=0.1, help="Stochastic object-pose dropout probability (Eq. 5)")

    # Reward configuration
    parser.add_argument("--training-phase", choices=("pickup", "full"), default="full")
    parser.add_argument("--pickup-reward", choices=("progress", "dense", "staged"), default=None)
    parser.add_argument("--pickup-progress-version", choices=("v1", "v2"), default=None,
                        help="Select an existing progress reward version for a controlled comparison")
    parser.add_argument("--pickup-lift-m", type=float, default=DEFAULT_PICKUP_LIFT_M)
    parser.add_argument("--pickup-hold-steps", type=int, default=DEFAULT_PICKUP_HOLD_STEPS)
    parser.add_argument(
        "--reward-mode",
        choices=("repo", "paper_staged"),
        default="repo",
        help="Use repo CloseFridgeReward or StagedCloseFridgeReward",
    )
    parser.add_argument(
        "--staged-potential-based",
        action="store_true",
        help="Use gamma*Phi(s')-Phi(s) clipped to [-1, 1] in paper_staged mode (safe with early termination)",
    )
    parser.add_argument("--action-weight", type=float, default=0.001, help="L2 penalty weight on normalized actor output in [-1, 1] (auto-scaled 1/15 in paper_staged)")
    parser.add_argument("--reach-weight", type=float, default=0.0, help="Potential-based hand-to-door approach shaping (CloseFridge)")
    parser.add_argument("--behind-weight", type=float, default=0.0, help="Wrap-around behind-door shaping (CloseFridge)")
    parser.add_argument("--contact-bonus", type=float, default=0.0, help="One-time bonus per episode for first gripper-door contact (CloseFridge)")
    parser.add_argument("--openness-penalty", type=float, default=0.0, help="Per-step penalty proportional to door openness (CloseFridge)")
    parser.add_argument("--max-door-weight", type=float, default=0.5, help="CloseFridge progress uses (1-w)*mean + w*max door openness")
    parser.add_argument("--closure-power", type=float, default=0.5, help="CloseFridge progress measured on openness**p (1.0 = linear)")
    parser.add_argument("--terminate-on-success", action=argparse.BooleanOptionalAction, default=True, help="End episode immediately on task success")

    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    parser.add_argument(
        "--observation-mode",
        choices=["proprio", "fridge_ground_truth", "fridge_object_centric", "task_ground_truth"],
        default=None,
    )
    parser.add_argument("--init-model", type=Path, help="Optional pretrained oc_td3.zip to fine-tune from")
    parser.add_argument("--init-actor-only", action="store_true", help="Copy only the actor from --init-model")
    parser.add_argument(
        "--task",
        choices=("CloseFridge", "OpenFridge", "OpenCabinet", "PlaceDishInSink", "SlideDishwasherRack", "LoadDishwasher", "RecycleBottlesByType", "ScrubCuttingBoard"),
        default="CloseFridge",
    )
    parser.add_argument(
        "--perturbation",
        choices=(
            "nominal",
            "phys_random_train",
            "heldout_high_resistance",
            "heldout_low_friction",
            "heldout_dim_lighting",
            "heldout_texture_tint",
            "heldout_combined",
        ),
        default="nominal",
    )

    parser.add_argument("--obj-registries", nargs="+", choices=["lightwheel", "objaverse", "aigen"], default=None,
                        help="Asset distribution: loading defaults to objaverse; other tasks to lightwheel")
    args = parser.parse_args()
    args.obj_registries = args.obj_registries or (["objaverse", "lightwheel"] if args.task == "ScrubCuttingBoard" else (["objaverse"] if args.task == "LoadDishwasher" else ["lightwheel"]))
    from vla_rl.task_interfaces import TASK_HORIZONS, task_observation, task_diagnostics

    args.pickup_reward = args.pickup_reward or "progress"
    pickup_phase = args.training_phase == "pickup"
    tuning_defaults = {
        "gradient_steps": 2 if pickup_phase else 1,
        "oc_actor_lr": 3e-5 if pickup_phase else 1e-5,
        "oc_l2_reg": 0.01 if pickup_phase else 1.0,
        "oc_critic_warmup": 1000 if pickup_phase else 2500,
        "oc_offline_fraction": 0.1 if pickup_phase else 0.3,
    }
    for option, default in tuning_defaults.items():
        if getattr(args, option) is None:
            setattr(args, option, default)
    fixed_horizon_pickup = args.pickup_reward != "progress"
    if fixed_horizon_pickup and not pickup_phase:
        parser.error("--pickup-reward dense or staged requires --training-phase pickup")
    if args.pickup_progress_version is not None and (not pickup_phase or fixed_horizon_pickup):
        parser.error("--pickup-progress-version requires progress pickup training")
    if pickup_phase:
        if args.task != "ScrubCuttingBoard":
            parser.error("--training-phase pickup requires ScrubCuttingBoard")
        if fixed_horizon_pickup:
            if args.horizon not in (None, DEFAULT_PICKUP_HORIZON):
                parser.error("Dense and staged pickup require a 350-step horizon")
            args.terminate_on_success = False
        elif not args.terminate_on_success:
            parser.error("Progress pickup training requires --terminate-on-success")
        args.include_gripper = True
    if not args.include_gripper and (args.oc_gripper_explore_noise is not None or args.oc_gripper_noise_clip is not None):
        parser.error("Gripper exploration options require gripper residual control")
    if args.include_gripper:
        if args.oc_gripper_explore_noise is None:
            args.oc_gripper_explore_noise = 0.5 if pickup_phase else args.oc_explore_noise
        if args.oc_gripper_noise_clip is None:
            args.oc_gripper_noise_clip = 1.0 if pickup_phase else args.oc_noise_clip
        if not 0 <= args.oc_gripper_explore_noise < float("inf"):
            parser.error("--oc-gripper-explore-noise must be finite and nonnegative")
        if not 0 <= args.oc_gripper_noise_clip < float("inf"):
            parser.error("--oc-gripper-noise-clip must be finite and nonnegative")
    if args.init_actor_only and args.init_model is None:
        parser.error("--init-actor-only requires --init-model")
    if args.horizon is None:
        args.horizon = DEFAULT_PICKUP_HORIZON if pickup_phase else TASK_HORIZONS.get(args.task, 900)
    if pickup_phase and (not 0 < args.pickup_lift_m < float("inf") or not 1 <= args.pickup_hold_steps <= args.horizon):
        parser.error("Pickup lift must be finite and positive, and hold steps must fit within the horizon")
    if args.task in ("SlideDishwasherRack", "LoadDishwasher", "RecycleBottlesByType", "ScrubCuttingBoard") and args.perturbation != "nominal":
        parser.error("New task physics must be validated separately; only nominal is currently supported")
    if args.reward_mode == "paper_staged" and args.task not in ("CloseFridge", "ScrubCuttingBoard"):
        parser.error("--reward-mode paper_staged currently supports CloseFridge and ScrubCuttingBoard only")
    if args.observation_mode is None:
        if args.task in ("CloseFridge", "OpenFridge"):
            args.observation_mode = "fridge_object_centric"
        elif args.task in ("SlideDishwasherRack", "LoadDishwasher", "RecycleBottlesByType", "ScrubCuttingBoard"):
            args.observation_mode = "task_ground_truth"
        else:
            args.observation_mode = "proprio"

    if args.task == "ScrubCuttingBoard":
        from vla_rl.scrubbing import (
            SCRUB_DENSE_REWARD, SCRUB_PICKUP_DENSE_REWARD, SCRUB_PICKUP_REWARD,
            SCRUB_PICKUP_REWARD_V1, SCRUB_PICKUP_STAGED_REWARD, SCRUB_REWARD, SCRUB_SCHEMA,
            validate_contract,
        )
        if args.observation_mode != "task_ground_truth":
            parser.error("ScrubCuttingBoard requires task_ground_truth")
        args.object_schema = SCRUB_SCHEMA
        if args.pickup_reward == "staged":
            args.reward_version = SCRUB_PICKUP_STAGED_REWARD
        elif args.pickup_reward == "dense":
            args.reward_version = SCRUB_PICKUP_DENSE_REWARD
        elif pickup_phase:
            args.reward_version = SCRUB_PICKUP_REWARD_V1 if args.pickup_progress_version == "v1" else SCRUB_PICKUP_REWARD
        else:
            args.reward_version = SCRUB_DENSE_REWARD if args.reward_mode == "paper_staged" else SCRUB_REWARD
        if args.init_model is not None:
            config = args.init_model.parent / "run_config.json"
            if not config.exists():
                parser.error("Scrubbing initialization requires run_config.json")
            saved = json.loads(config.read_text(encoding="utf-8"))
            args.checkpoint = args.checkpoint or saved.get("checkpoint")
            if args.checkpoint:
                args.checkpoint = str(Path(args.checkpoint).resolve())
                if saved.get("checkpoint"):
                    saved["checkpoint"] = str(Path(saved["checkpoint"]).resolve())
            try:
                validate_contract(saved, vars(args), actor_only=args.init_actor_only)
            except ValueError as error:
                parser.error(str(error))
    args.output = args.output.resolve()
    args.project_root = args.project_root.resolve()
    if args.init_model is not None:
        args.init_model = args.init_model.resolve()
        if not args.init_model.exists():
            parser.error(f"--init-model not found: {args.init_model}")
    if args.checkpoint_every < 1 or args.steps < 1 or args.horizon < 1 or args.gradient_steps < 1:
        parser.error("checkpoint-every, steps, horizon, and gradient-steps must be positive")
    if not 0 <= args.scale <= 1 or args.learning_starts < 0:
        parser.error("scale must lie in [0, 1] and learning-starts must be nonnegative")
    if (
        args.action_weight < 0
        or args.reach_weight < 0
        or args.behind_weight < 0
        or args.contact_bonus < 0
        or args.openness_penalty < 0
        or args.oc_l2_reg < 0
        or args.oc_critic_warmup < 0
        or not 0 <= args.oc_explore_noise < float("inf")
        or not 0 <= args.oc_noise_clip < float("inf")
        or args.pose_sigma_p < 0
        or args.pose_sigma_q < 0
    ):
        parser.error("Noise, regularization, pose augmentation, and reward shaping hyperparameters must be nonnegative")
    if not (0.0 <= args.oc_offline_fraction <= 1.0 and 0.0 <= args.pose_dropout <= 1.0):
        parser.error("oc-offline-fraction and pose-dropout must be in [0, 1]")
    if args.oc_actor_lr <= 0 or args.oc_critic_lr <= 0 or args.oc_n_step < 1 or args.oc_policy_delay < 1:
        parser.error("oc-actor-lr, oc-critic-lr, oc-n-step, and oc-policy-delay must be positive")
    if not 0 <= args.max_door_weight <= 1 or not 0 < args.closure_power <= 1:
        parser.error("max-door-weight must be in [0, 1] and closure-power in (0, 1]")
    if args.observation_mode in ("fridge_ground_truth", "fridge_object_centric") and args.task not in ("CloseFridge", "OpenFridge"):
        parser.error("Fridge observations require a fridge task; use --observation-mode proprio otherwise")
    if args.mode == "reward-check" and args.task != "CloseFridge":
        parser.error("reward-check currently validates CloseFridge only")
    if not 0 < args.gamma < 1 or args.batch_size < 1:
        parser.error("Invalid gamma or batch size")
    if min([args.seed, args.policy_seed] + args.train_seeds) < 0:
        parser.error("Seeds must be nonnegative")

    if args.mode == "train":
        if args.steps <= args.learning_starts + 1:
            parser.error("Training must allow updates after learning-starts warmup")
        total_updates = (args.steps - args.learning_starts) * args.gradient_steps
        if total_updates <= args.oc_critic_warmup + args.oc_policy_delay:
            parser.error(
                "oc_td3 training steps do not exceed oc-critic-warmup; increase --steps or lower --oc-critic-warmup"
            )
        if importlib.util.find_spec("stable_baselines3") is None:
            parser.error("Install stable-baselines3==2.7.0 in the vla-rl environment first")

    # Resolve fixed-horizon requirement BEFORE building envs so RoboCasaEnv & ResidualEnv match.
    if not pickup_phase and args.reward_mode == "paper_staged" and not args.staged_potential_based and args.terminate_on_success:
        print(
            "[train_residual] Disabling terminate_on_success (including RoboCasaEnv early-success "
            "termination) for state-based paper_staged reward to prevent survival bias.",
            flush=True,
        )
        args.terminate_on_success = False

    args.effective_action_weight = args.action_weight / args.scale ** 2 if args.scale > 0 else args.action_weight
    args.staged_effective_action_weight = args.effective_action_weight * STAGED_ACTION_WEIGHT_SCALE

    # Avoid outer checkout directory shadowing the editable RoboCasa package.
    os.chdir(args.project_root / "robocasa")
    sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != args.project_root.resolve()]
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "run_config.json").exists() or (args.output / "report.json").exists():
        parser.error("Use a fresh output directory; this directory already contains a run")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.output / "numba-cache"))

    import numpy as np
    import torch
    from lerobot.sim.integrations.robocasa import RoboCasaEnv
    from vla_rl.perturbations import PRESETS, PerturbationWrapper
    from vla_rl.residual import ResidualEnv
    from vla_rl.rewards import REWARD_TERM_KEYS, CloseFridgeReward, make_reward
    from vla_rl.seed_schedule import EpisodeSeedSchedule, seeded_reset

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    schedule = EpisodeSeedSchedule(args.train_seeds)

    class SeededRoboCasaEnv(RoboCasaEnv):
        def reset(self, *, seed=None, **kwargs):
            effective_seed = schedule.next() if args.mode == "train" else (args.seed if seed is None else seed)
            return seeded_reset(super().reset, effective_seed, **kwargs)

        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            # RoboCasaEnv hardcodes `terminated = done or is_success`. Mask early-success
            # termination when fixed-horizon episodes are requested.
            if not args.terminate_on_success and info.get("is_success", False):
                terminated = bool(info.get("done", False))
            return obs, reward, terminated, truncated, info

    env = SeededRoboCasaEnv(task=args.task, episode_length=args.horizon, obj_registries=tuple(args.obj_registries))
    if args.perturbation != "nominal":
        env = PerturbationWrapper(env, PRESETS[args.perturbation])

    try:
        if args.mode == "reward-check":
            env.reset(seed=args.seed)
            kitchen = env._env.env
            door_names = kitchen.fxtr._fridge_door_joint_names
            saved = kitchen.sim.data.qpos.copy()

            def set_doors(openness):
                kitchen.fxtr.set_joint_state(openness, openness, kitchen, door_names)
                kitchen.sim.forward()

            try:
                phi = lambda openness: openness ** args.closure_power
                half_step = 5.0 * (phi(1.0) - phi(0.5))
                last_step = 5.0 * (phi(0.5) - phi(0.0))
                contract = CloseFridgeReward(
                    action_weight=0.0,
                    reach_weight=0.0,
                    behind_weight=0.0,
                    contact_bonus=0.0,
                    openness_penalty=0.0,
                    gamma=args.gamma,
                    max_door_weight=args.max_door_weight,
                    closure_power=args.closure_power,
                )
                values, shaped = [], []
                for openness in (1.0, 0.5, 0.0):
                    set_doors(openness)
                    values.append(contract.openness(env))
                    if openness == 1.0:
                        contract.reset(env)
                    else:
                        shaped.append(contract.step(env, kitchen._check_success(), np.zeros(6))[0])
                np.testing.assert_allclose(values, [1, 0.5, 0], atol=1e-6)
                np.testing.assert_allclose(shaped, [half_step, last_step + 10.0], atol=1e-6)
                assert kitchen._check_success()
                stationary = contract.step(env, kitchen._check_success(), np.zeros(6))[0]
                set_doors(0.5)
                reopening = contract.step(env, kitchen._check_success(), np.zeros(6))[0]
                assert not kitchen._check_success()
                set_doors(0.0)
                reclosing = contract.step(env, kitchen._check_success(), np.zeros(6))[0]
                assert kitchen._check_success()
                np.testing.assert_allclose([stationary, reopening, reclosing], [0, -last_step, last_step], atol=1e-6)

                training = CloseFridgeReward(
                    action_weight=args.effective_action_weight,
                    reach_weight=args.reach_weight,
                    behind_weight=args.behind_weight,
                    contact_bonus=args.contact_bonus,
                    openness_penalty=args.openness_penalty,
                    gamma=args.gamma,
                    max_door_weight=args.max_door_weight,
                    closure_power=args.closure_power,
                )
                set_doors(1.0)
                training.reset(env)
                set_doors(0.5)
                assert not kitchen._check_success()
                probe = np.full(6, 0.5)
                total, terms = training.step(env, kitchen._check_success(), probe)
                assert np.isfinite(total)
                np.testing.assert_allclose(total, sum(terms[k] for k in REWARD_TERM_KEYS if k in terms), atol=1e-9)
                np.testing.assert_allclose(terms["progress"], half_step, atol=1e-6)
                np.testing.assert_allclose(terms["success_bonus"], 0.0, atol=1e-9)
                np.testing.assert_allclose(terms["residual_cost"], -args.effective_action_weight * 1.5, atol=1e-9)

                report = {
                    "mode": args.mode,
                    "normalized_openness": values,
                    "closed_success": True,
                    "closure_rewards": shaped,
                    "stationary_reward": stationary,
                    "reopening_reward": reopening,
                    "reclosing_reward": reclosing,
                    "training_config_reward": float(total),
                    "training_config_terms": {k: float(v) for k, v in terms.items()},
                }
            finally:
                kitchen.sim.data.qpos[:] = saved
                kitchen.sim.forward()
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA required for the local GPU SmolVLA run")
            from huggingface_hub import snapshot_download
            from vla_rl.object_centric_td3 import (
                ClippedGaussianActionNoise,
                ObjectCentricFridgeObservation,
                ObjectCentricResidualTD3,
                StagedCloseFridgeReward,
            )
            from vla_rl.provenance import provenance
            from vla_rl.smolvla import FrozenSmolVLA

            checkpoint = args.checkpoint or snapshot_download(
                "lerobot/smolvla_robocasa",
                local_files_only=True,
                allow_patterns=["*.json", "*.safetensors"],
            )
            (args.output / "provenance.json").write_text(
                json.dumps(provenance(ROOT, checkpoint), indent=2), encoding="utf-8"
            )
            base = FrozenSmolVLA(checkpoint, env, instruction=args.instruction or args.task)

            if args.observation_mode == "fridge_object_centric":
                object_obs = ObjectCentricFridgeObservation(
                    augment=(args.mode == "train"),
                    sigma_p_max=args.pose_sigma_p,
                    sigma_q_max=args.pose_sigma_q,
                    dropout_prob=args.pose_dropout,
                    seed=args.seed,
                )
            else:
                object_obs = task_observation(args.task, args.observation_mode)

            if pickup_phase:
                from vla_rl.scrubbing import make_pickup_reward
                reward_fn = make_pickup_reward(
                    args.reward_version,
                    action_weight=args.effective_action_weight,
                    lift_m=args.pickup_lift_m,
                    hold_steps=args.pickup_hold_steps,
                )
            elif args.reward_mode == "paper_staged":
                if args.task == "ScrubCuttingBoard":
                    from vla_rl.scrubbing import ScrubbingDenseReward
                    reward_fn = ScrubbingDenseReward(action_weight=args.effective_action_weight)
                else:
                    staged_w = (
                        args.staged_effective_action_weight
                        if args.staged_potential_based
                        else args.effective_action_weight
                    )
                    reward_fn = StagedCloseFridgeReward(
                        action_weight=staged_w,
                        potential_based=args.staged_potential_based,
                        gamma=args.gamma,
                    )
            else:
                reward_fn = make_reward(
                    args.task,
                    action_weight=args.effective_action_weight,
                    reach_weight=args.reach_weight if args.task == "CloseFridge" else 0.0,
                    behind_weight=args.behind_weight if args.task == "CloseFridge" else 0.0,
                    contact_bonus=args.contact_bonus if args.task == "CloseFridge" else 0.0,
                    openness_penalty=args.openness_penalty if args.task == "CloseFridge" else 0.0,
                    gamma=args.gamma,
                    max_door_weight=args.max_door_weight,
                    closure_power=args.closure_power,
                )

            wrapped = ResidualEnv(
                env,
                base,
                reward_fn,
                scale=args.scale,
                horizon=args.horizon,
                object_observation=object_obs,
                diagnostics=task_diagnostics(args.task),
                terminate_on_success=args.terminate_on_success,
                terminate_on_pickup=pickup_phase,
                include_gripper=args.include_gripper, gripper_scale=args.gripper_scale,
            )
            (args.output / "run_config.json").write_text(
                json.dumps(
                    dict(
                        vars(args),
                        observation_dim=wrapped.observation_space.shape[0],
                        action_dim=wrapped.action_space.shape[0],
                        checkpoint=str(checkpoint),
                    ),
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )

            if args.mode == "zero-check":
                def digest(obs):
                    return {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in obs["pixels"].items()}

                raw, _ = env.reset(seed=args.seed)
                base.reset(args.seed)
                print("Recording direct frozen-policy trajectory", flush=True)
                qpos = [env.unwrapped._env.env.sim.data.qpos.copy()]
                qvel = [env.unwrapped._env.env.sim.data.qvel.copy()]
                pixels = [digest(raw)]
                frames = [{k: v.copy() for k, v in raw["pixels"].items()}]
                actions, states, successes, sparse_rewards = [], [raw["agent_pos"].copy()], [], []
                pickup_successes = []
                if pickup_phase:
                    reward_fn.reset(env)
                for _ in range(min(args.steps, args.horizon)):
                    action, _ = base.action(raw)
                    raw, sparse, done, trunc, info = env.step(action)
                    actions.append(action.copy())
                    qpos.append(env.unwrapped._env.env.sim.data.qpos.copy())
                    qvel.append(env.unwrapped._env.env.sim.data.qvel.copy())
                    states.append(raw["agent_pos"].copy())
                    pixels.append(digest(raw))
                    frames.append({k: v.copy() for k, v in raw["pixels"].items()})
                    successes.append(bool(info["is_success"]))
                    sparse_rewards.append(sparse)
                    if pickup_phase:
                        _, terms = reward_fn.step(env, successes[-1], np.zeros(wrapped.action_space.shape))
                        pickup_successes.append(terms["pickup_success"])
                        if successes[-1]:
                            done = bool(info.get("done", False))
                        done = done or (args.terminate_on_success and terms["pickup_success"])
                    if done or trunc:
                        break
                original = wrapped._observation
                recorded_pixels, camera_differences = [], []

                def capture(raw):
                    recorded_pixels.append(digest(raw))
                    capture.frames = {k: v.copy() for k, v in raw["pixels"].items()}
                    if args.zero_policy_images == "recorded":
                        raw = dict(raw, pixels=frames[min(len(recorded_pixels) - 1, len(frames) - 1)])
                    return original(raw)

                wrapped._observation = capture
                obs, _ = wrapped.reset(seed=args.seed)
                print("Comparing zero-residual trajectory", flush=True)
                np.save(args.output / "direct-actions.npy", np.asarray(actions))
                np.testing.assert_array_equal(env.unwrapped._env.env.sim.data.qpos, qpos[0])
                np.testing.assert_array_equal(env.unwrapped._env.env.sim.data.qvel, qvel[0])
                np.testing.assert_array_equal(obs[:16], states[0])
                if recorded_pixels[-1] != pixels[0]:
                    differences = {}
                    for camera, expected in frames[0].items():
                        actual = capture.frames[camera]
                        delta = np.abs(actual.astype(int) - expected.astype(int))
                        differences[camera] = {
                            "changed_values": int(np.count_nonzero(delta)),
                            "max_difference": int(delta.max()),
                            "mean_difference": float(delta.mean()),
                        }
                    camera_differences.append({"step": 0, "cameras": differences})
                    if args.zero_policy_images == "live":
                        raise AssertionError(f"reset camera mismatch: {differences}")
                for i, action in enumerate(actions):
                    np.testing.assert_array_equal(
                        wrapped.pending_action, action, err_msg=f"pending action mismatch at step {i}"
                    )
                    obs, _, done, trunc, info = wrapped.step(np.zeros(wrapped.action_space.shape[0], np.float32))
                    np.testing.assert_array_equal(info["executed_action"], action)
                    np.testing.assert_array_equal(env.unwrapped._env.env.sim.data.qpos, qpos[i + 1])
                    np.testing.assert_array_equal(env.unwrapped._env.env.sim.data.qvel, qvel[i + 1])
                    np.testing.assert_array_equal(obs[:16], states[i + 1])
                    if recorded_pixels[-1] != pixels[i + 1]:
                        differences = {}
                        max_diff_overall = 0
                        for camera, expected in frames[i + 1].items():
                            actual = capture.frames[camera]
                            delta = np.abs(actual.astype(int) - expected.astype(int))
                            max_cam_diff = int(delta.max())
                            max_diff_overall = max(max_diff_overall, max_cam_diff)
                            differences[camera] = {
                                "changed_values": int(np.count_nonzero(delta)),
                                "max_difference": max_cam_diff,
                            }
                        camera_differences.append({"step": i + 1, "cameras": differences})
                        if max_diff_overall > 0 and args.zero_policy_images == "live":
                            raise AssertionError(f"camera mismatch at step {i + 1}: {differences}")
                    assert info["is_success"] == successes[i]
                    assert info["sparse_reward"] == sparse_rewards[i]
                    if pickup_phase:
                        assert info["pickup_success"] == pickup_successes[i]
                report = {
                    "mode": args.mode,
                    "compared_steps": len(actions),
                    "exact_actions_and_state": True,
                    "policy_images": args.zero_policy_images,
                    "end_to_end_equivalence": args.zero_policy_images == "live",
                    "camera_differences": camera_differences,
                    "seed": args.seed,
                }
            else:
                from stable_baselines3.common.buffers import ReplayBuffer
                from stable_baselines3.common.logger import configure
                from stable_baselines3.common.monitor import Monitor
                from vla_rl.training_audit import TrainingAudit

                frozen_before = {k: v.detach().cpu().clone() for k, v in base.policy.named_parameters()}

                class PolicySeedWrapper(__import__("gymnasium").Wrapper):
                    episode = 0

                    def reset(self, *, seed=None, options=None):
                        policy_seed = args.policy_seed + self.episode
                        self.episode += 1
                        obs, info = self.env.reset(seed=seed, options=dict(options or {}, policy_seed=policy_seed))
                        with (args.output / "training_resets.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(info, default=str) + "\n")
                        return obs, info

                class EpisodeLogWrapper(__import__("gymnasium").Wrapper):
                    def step(self, action):
                        obs, reward, done, trunc, info = self.env.step(action)
                        return obs, reward, done, trunc, dict(
                            info,
                            task_error=info["reward_terms"].get(
                                "task_error",
                                info["reward_terms"].get(
                                    "door_openness",
                                    info["reward_terms"].get("dish_to_sink_distance", float("nan")),
                                ),
                            ),
                        )

                monitored = Monitor(
                    EpisodeLogWrapper(PolicySeedWrapper(wrapped)),
                    str(args.output / "monitor.csv"),
                    info_keywords=("is_success", "task_error") + (("pickup_success",) if pickup_phase else ()),
                )

                exploration_sigma = np.full(wrapped.action_space.shape, args.oc_explore_noise, dtype=np.float32)
                exploration_clip = np.full(wrapped.action_space.shape, args.oc_noise_clip, dtype=np.float32)
                if args.include_gripper:
                    exploration_sigma[-1] = args.oc_gripper_explore_noise
                    exploration_clip[-1] = args.oc_gripper_noise_clip
                action_noise = (
                    ClippedGaussianActionNoise(
                        mean=np.zeros_like(exploration_sigma),
                        sigma=exploration_sigma,
                        clip_bound=exploration_clip,
                        seed=args.seed,
                    )
                    if np.any(exploration_sigma)
                    else None
                )
                model = ObjectCentricResidualTD3(
                    "MlpPolicy",
                    monitored,
                    residual_scale=wrapped.scale.tolist() if args.include_gripper else args.scale,
                    actor_lr=args.oc_actor_lr,
                    critic_lr=args.oc_critic_lr,
                    l2_reg=args.oc_l2_reg,
                    critic_warmup_steps=args.oc_critic_warmup,
                    n_step=args.oc_n_step,
                    offline_fraction=args.oc_offline_fraction,
                    arm_low=env.action_space.low[wrapped.action_slice],
                    arm_high=env.action_space.high[wrapped.action_slice],
                    buffer_size=100_000,
                    learning_starts=args.learning_starts,
                    batch_size=args.batch_size,
                    gamma=args.gamma,
                    tau=0.005,
                    train_freq=1,
                    gradient_steps=args.gradient_steps,
                    policy_delay=args.oc_policy_delay,
                    target_policy_noise=args.oc_explore_noise,
                    target_noise_clip=args.oc_noise_clip,
                    action_noise=action_noise,
                    seed=args.seed,
                    device="cuda",
                    verbose=1,
                )
                if args.init_model is not None:
                    pretrained = ObjectCentricResidualTD3.load(str(args.init_model), device="cuda")
                    if pretrained.observation_space != model.observation_space:
                        raise ValueError("Initialization checkpoint observation space differs")
                    if pretrained.action_space != model.action_space:
                        raise ValueError("Initialization checkpoint action space differs")
                    if args.init_actor_only:
                        model.actor.load_state_dict(pretrained.actor.state_dict())
                        model.actor_target.load_state_dict(model.actor.state_dict())
                    else:
                        model.policy.load_state_dict(pretrained.policy.state_dict())
                    del pretrained

                actor_before = [p.detach().clone() for p in model.actor.parameters()]
                model.set_logger(configure(str(args.output / "learner"), ["stdout", "csv"]))
                audit = TrainingAudit(args.output, args.checkpoint_every)
                model.learn(total_timesteps=args.steps, log_interval=1, callback=audit)
                assert isinstance(model.replay_buffer, ReplayBuffer)
                assert model._n_updates > 0, "run did not perform optimizer updates"
                assert any(not torch.equal(a, b) for a, b in zip(actor_before, model.actor.parameters()))
                assert all(
                    torch.equal(frozen_before[k], v.detach().cpu())
                    and v.grad is None
                    and not v.requires_grad
                    for k, v in base.policy.named_parameters()
                )
                assert np.isfinite(model.replay_buffer.rewards[: model.replay_buffer.size()]).all()
                model.save(str(args.output / "oc_td3"))

                report = {
                    "mode": args.mode,
                    "algo": args.algo,
                    "steps": model.num_timesteps,
                    "updates": model._n_updates,
                    "replay_class": type(model.replay_buffer).__name__,
                    "frozen_verified": True,
                    "checkpoint": str(checkpoint),
                    "seed": args.seed,
                    "scale": args.scale,
                    "horizon": args.horizon,
                    "oc_actor_lr": args.oc_actor_lr,
                    "oc_critic_lr": args.oc_critic_lr,
                    "oc_l2_reg": args.oc_l2_reg,
                    "oc_critic_warmup": args.oc_critic_warmup,
                    "oc_n_step": args.oc_n_step,
                    "oc_offline_fraction": args.oc_offline_fraction,
                    "oc_explore_noise": args.oc_explore_noise,
                    "oc_gripper_explore_noise": args.oc_gripper_explore_noise,
                    "oc_noise_clip": args.oc_noise_clip,
                    "oc_gripper_noise_clip": args.oc_gripper_noise_clip,
                    "oc_policy_delay": args.oc_policy_delay,
                    "pose_sigma_p": args.pose_sigma_p,
                    "pose_sigma_q": args.pose_sigma_q,
                    "pose_dropout": args.pose_dropout,
                    "reward_mode": args.reward_mode,
                    "training_phase": args.training_phase,
                    "staged_potential_based": args.staged_potential_based,
                    "action_weight": args.action_weight,
                    "effective_action_weight": args.effective_action_weight,
                    "staged_effective_action_weight": args.staged_effective_action_weight,
                    "reach_weight": args.reach_weight,
                    "behind_weight": args.behind_weight,
                    "contact_bonus": args.contact_bonus,
                    "openness_penalty": args.openness_penalty,
                    "max_door_weight": args.max_door_weight,
                    "closure_power": args.closure_power,
                    "terminate_on_success": args.terminate_on_success,
                    "gradient_steps": args.gradient_steps,
                    "observation_mode": args.observation_mode,
                    "train_seeds": args.train_seeds,
                    "episodes": len(model.ep_info_buffer),
                    "gamma": args.gamma,
                    "include_gripper": args.include_gripper,
                    "gripper_scale": args.gripper_scale,
                }
                if pickup_phase:
                    report.update(
                        pickup_reward=args.pickup_reward,
                        reward_version=args.reward_version,
                        pickup_success_rate=audit.pickup_success_rate,
                    )
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()