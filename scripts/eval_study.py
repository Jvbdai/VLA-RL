"""Evaluate frozen SmolVLA or Object-Centric Residual TD3 (ungated vs. Algorithm 2 confidence gate) across perturbations and pose faults."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

POSE_FAULT_CHOICES = (
    "none",
    "jitter",
    "bias",
    "freeze",
    "occlusion",
    "wrong_object",
    "dropout",
)

POSE_CONF_MODE_CHOICES = (
    "calibrated",
    "silent",
    "noisy",
)


def _save_rollout_video(frames, video_path: Path, fps: int = 20):
    """Write side-by-side 3-camera RGB frames to an MP4 (or GIF fallback)."""
    if frames is None or len(frames) == 0:
        return None
    video_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(str(video_path), fps=fps) as writer:
            for frame in frames:
                writer.append_data(frame)
        return str(video_path)
    except Exception:
        try:
            import torch
            import torchvision.io as tvio

            tvio.write_video(str(video_path), torch.from_numpy(frames), fps=fps)
            return str(video_path)
        except Exception:
            from PIL import Image

            gif_path = video_path.with_suffix(".gif")
            imgs = [Image.fromarray(f) for f in frames]
            imgs[0].save(
                str(gif_path),
                save_all=True,
                append_images=imgs[1:],
                duration=int(1000 / fps),
                loop=0,
            )
            return str(gif_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=("CloseFridge", "OpenFridge", "OpenCabinet", "PlaceDishInSink", "SlideDishwasherRack", "LoadDishwasher", "ScrubCuttingBoard", "CloseToasterOvenDoor"),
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
    parser.add_argument(
        "--method",
        choices=("base_vla", "residual_td3", "confidence_gate"),
        default="base_vla",
    )
    parser.add_argument("--pose-conf-threshold", type=float, default=0.5, help="Algorithm 2 pose confidence gate threshold tau_c")
    parser.add_argument(
        "--pose-fault",
        choices=POSE_FAULT_CHOICES,
        default="none",
        help="6-DoF pose estimator fault injected during evaluation",
    )
    parser.add_argument(
        "--pose-conf-mode",
        choices=POSE_CONF_MODE_CHOICES,
        default="calibrated",
        help="Confidence signal behavior: calibrated (error-driven), silent (high-conf bad pose, A.11), or noisy",
    )
    parser.add_argument("--pose-conf-noise", type=float, default=0.15, help="Gaussian std added to confidence when --pose-conf-mode noisy")
    parser.add_argument("--pose-fault-severity", type=float, default=1.0, help="Multiplier for pose fault magnitude")
    parser.add_argument("--pose-fault-prob", type=float, default=0.35, help="Per-step fault probability for occlusion/dropout modes")
    parser.add_argument("--pose-fault-freeze-after", type=int, default=30, help="Clean steps before freeze fault locks pose")
    parser.add_argument("--hinge-damping-scale", type=float, default=None)
    parser.add_argument("--hinge-frictionloss-add", type=float, default=None)
    parser.add_argument("--contact-friction-scale", type=float, default=None)
    parser.add_argument("--model-path", type=Path, help="Path to trained oc_td3.zip checkpoint")
    parser.add_argument("--instruction", default=None, help="Override checkpoint dataset task label; changes the policy contract")
    parser.add_argument("--checkpoint", help="Cached SmolVLA snapshot path")
    parser.add_argument("--seeds", type=int, nargs="+", default=[200, 201, 202])
    parser.add_argument("--policy-seeds", type=int, nargs="+", default=[0], help="Independent policy RNG seeds, crossed with simulator seeds")
    parser.add_argument("--repeats", type=int, default=1, help="Identical-seed reruns to measure nondeterminism")
    parser.add_argument("--episodes-per-seed", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=None, help="Defaults to task-specific registered horizon")
    parser.add_argument("--terminate-on-success", action=argparse.BooleanOptionalAction, default=True, help="End episode immediately on task success")
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument(
        "--observation-mode",
        choices=["proprio", "fridge_ground_truth", "fridge_object_centric", "dishwasher_object_centric", "rack_object_centric", "task_ground_truth"],
        default=None,
    )
    parser.add_argument("--save-video", action="store_true", help="Save 3-camera rollout videos")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "eval-study")
    parser.add_argument("--obj-registries", nargs="+", choices=["lightwheel", "objaverse", "aigen"], default=None,
                        help="Asset distribution: loading and scrubbing default to objaverse; other tasks to lightwheel")
    args = parser.parse_args()

    from vla_rl.perturbations import PerturbationSpec
    from vla_rl.task_interfaces import (
        OBJECT_CENTRIC_MODES,
        PERTURBABLE_TASKS,
        TASK_HORIZONS,
        task_diagnostics,
        task_observation,
    )

    args.horizon = args.horizon if args.horizon is not None else TASK_HORIZONS.get(args.task, 900)
    physical_overrides = {
        k: getattr(args, k)
        for k in ("hinge_damping_scale", "hinge_frictionloss_add", "contact_friction_scale")
        if getattr(args, k) is not None
    }
    custom_spec = None
    if physical_overrides:
        if args.task not in ("CloseFridge", "CloseToasterOvenDoor", "LoadDishwasher") or args.perturbation != "nominal":
            parser.error("Explicit physics levels require CloseFridge, CloseToasterOvenDoor or LoadDishwasher and --perturbation nominal")
        try:
            custom_spec = PerturbationSpec(name="custom_physics", **physical_overrides)
        except ValueError as error:
            parser.error(str(error))
        args.perturbation = "custom_physics"
    # Dishwasher physics targets are validated (PERTURBABLE_TASKS); other new tasks stay nominal-only.
    if (args.task in ("SlideDishwasherRack", "LoadDishwasher", "ScrubCuttingBoard") and args.task not in PERTURBABLE_TASKS
            and args.perturbation != "nominal"):
        parser.error("New task physics must be validated separately; only nominal is currently supported")

    if not 0.0 <= args.pose_conf_threshold <= 1.0:
        parser.error("pose-conf-threshold must lie in [0, 1]")
    if args.pose_fault_severity < 0.0 or args.pose_conf_noise < 0.0 or args.pose_fault_freeze_after < 0:
        parser.error("pose fault severity, confidence noise, and freeze-after must be nonnegative")
    if not 0.0 <= args.pose_fault_prob <= 1.0:
        parser.error("pose-fault-prob must lie in [0, 1]")

    uses_residual = args.method in ("residual_td3", "confidence_gate")
    if args.model_path is not None:
        args.model_path = args.model_path.resolve()
    if uses_residual and (args.model_path is None or not args.model_path.exists()):
        parser.error("--model-path pointing to a trained oc_td3.zip is required for residual evaluation")

    contract = {}
    if uses_residual:
        config_path = args.model_path.parent / "run_config.json"
        if config_path.exists():
            contract = json.loads(config_path.read_text(encoding="utf-8"))
            if contract["task"] != args.task:
                parser.error("Checkpoint was trained on a different task")
            trained_instruction = contract.get("instruction") or contract["task"]
            if (args.instruction or args.task) != trained_instruction:
                parser.error("Instruction differs from the trained checkpoint contract")
            if args.checkpoint and str(Path(args.checkpoint).resolve()) != str(Path(contract["checkpoint"]).resolve()):
                parser.error("VLA checkpoint differs from training")
            trained_registries = contract.get("obj_registries", ["lightwheel"])
            if args.obj_registries is not None and args.obj_registries != trained_registries:
                parser.error("Object registries differ from the trained checkpoint contract")
            args.obj_registries = trained_registries
            args.checkpoint = contract["checkpoint"]
            for arg in ("scale", "observation_mode"):
                value = getattr(args, arg)
                if value is not None and value != contract[arg]:
                    parser.error(f"{arg} differs from the trained checkpoint contract")
                setattr(args, arg, contract[arg])
        elif args.scale is None or args.observation_mode is None:
            parser.error("Missing run_config.json: explicitly supply --scale and --observation-mode")

    args.obj_registries = args.obj_registries or (["objaverse"] if args.task in ("LoadDishwasher", "ScrubCuttingBoard") else ["lightwheel"])
    args.scale = 0.15 if args.scale is None else args.scale
    args.observation_mode = args.observation_mode or (
        "fridge_object_centric"
        if args.task in ("CloseFridge", "OpenFridge")
        else ("task_ground_truth" if args.task in ("SlideDishwasherRack", "LoadDishwasher", "ScrubCuttingBoard", "CloseToasterOvenDoor") else "proprio")
    )
    is_oc = args.observation_mode in OBJECT_CENTRIC_MODES
    if args.repeats < 1 or min(args.seeds + args.policy_seeds) < 0:
        parser.error("repeats must be positive and seeds nonnegative")
    if args.horizon < 1 or args.episodes_per_seed < 1 or not 0 <= args.scale <= 1:
        parser.error("Invalid horizon, episodes, or scale")
    if args.observation_mode == "fridge_ground_truth" and args.task not in ("CloseFridge", "OpenFridge"):
        parser.error("Fridge observations require a fridge task")
    if is_oc and args.task not in OBJECT_CENTRIC_MODES[args.observation_mode]:
        parser.error(f"{args.observation_mode} requires one of {OBJECT_CENTRIC_MODES[args.observation_mode]}")
    if args.method == "confidence_gate" and not is_oc:
        parser.error(f"confidence_gate requires an object-centric observation mode {tuple(OBJECT_CENTRIC_MODES)}")
    if args.pose_fault != "none" and not is_oc:
        parser.error(f"--pose-fault requires an object-centric observation mode {tuple(OBJECT_CENTRIC_MODES)}")

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "episodes.jsonl").exists():
        parser.error("Output already contains episodes; use a fresh output directory")

    os.chdir(ROOT / "robocasa")
    sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT.resolve()]
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.output / "numba-cache"))

    import numpy as np
    from huggingface_hub import snapshot_download
    from lerobot.sim.integrations.robocasa import RoboCasaEnv
    from vla_rl.diagnostics import EpisodeDiagnostics
    from vla_rl.model_identity import numeric_model_identity
    from vla_rl.object_centric_td3 import (
        ObjectCentricResidualTD3,
        PoseFaultInjector,
    )
    from vla_rl.perturbations import PRESETS, PerturbationWrapper
    from vla_rl.provenance import provenance
    from vla_rl.residual import ResidualEnv
    from vla_rl.rewards import make_reward
    from vla_rl.seed_schedule import seeded_reset
    from vla_rl.smolvla import FrozenSmolVLA

    class SeededRoboCasaEnv(RoboCasaEnv):
        def reset(self, *, seed=None, **kwargs):
            return seeded_reset(super().reset, 0 if seed is None else seed, **kwargs)

        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            if not args.terminate_on_success and info.get("is_success", False):
                terminated = bool(info.get("done", False))
            return obs, reward, terminated, truncated, info

    base_env = SeededRoboCasaEnv(task=args.task, episode_length=args.horizon, obj_registries=tuple(args.obj_registries),
                            split="target" if args.task == "CloseToasterOvenDoor" else None)
    env = (
        PerturbationWrapper(base_env, custom_spec or PRESETS[args.perturbation])
        if args.perturbation != "nominal"
        else base_env
    )

    try:
        checkpoint = args.checkpoint or snapshot_download(
            "lerobot/smolvla_robocasa",
            local_files_only=True,
            allow_patterns=["*.json", "*.safetensors"],
        )
        (args.output / "run_config.json").write_text(
            json.dumps(
                {"arguments": vars(args), "provenance": provenance(ROOT, checkpoint)},
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        vla = FrozenSmolVLA(checkpoint, env, instruction=args.instruction or args.task)

        if is_oc:
            pose_fault_injector = (
                PoseFaultInjector(
                    mode=args.pose_fault,
                    severity=args.pose_fault_severity,
                    fault_prob=args.pose_fault_prob,
                    freeze_after=args.pose_fault_freeze_after,
                    confidence_mode=args.pose_conf_mode,
                    confidence_noise=args.pose_conf_noise,
                    seed=0,
                )
                if args.pose_fault != "none"
                else None
            )
            object_obs = task_observation(
                args.task,
                args.observation_mode,
                augment=False,
                use_confidence_gate=(args.method == "confidence_gate"),
                confidence_threshold=args.pose_conf_threshold,
                pose_fault_injector=pose_fault_injector,
            )
        else:
            object_obs = task_observation(args.task, args.observation_mode)

        wrapped = ResidualEnv(
            env,
            vla,
            make_reward(args.task, action_weight=contract["effective_action_weight"])
            if args.task == "CloseToasterOvenDoor" and "effective_action_weight" in contract
            else make_reward(args.task),
            scale=args.scale,
            horizon=args.horizon,
            object_observation=object_obs,
            diagnostics=task_diagnostics(args.task, args.observation_mode),
            terminate_on_success=args.terminate_on_success,
        )

        ep_frames = []
        if args.save_video:
            orig_obs_fn = wrapped._observation

            def _capture_obs(raw):
                if "pixels" in raw and isinstance(raw["pixels"], dict):
                    cams = [
                        np.asarray(raw["pixels"][k], dtype=np.uint8)
                        for k in sorted(raw["pixels"].keys())
                    ]
                    if cams:
                        ep_frames.append(np.concatenate(cams, axis=1))
                return orig_obs_fn(raw)

            wrapped._observation = _capture_obs

        model = None
        if uses_residual:
            model = ObjectCentricResidualTD3.load(str(args.model_path), device="cuda")
            if model.observation_space.shape != wrapped.observation_space.shape:
                raise ValueError("Residual checkpoint observation shape does not match evaluation")

        episodes = []
        t0 = time.time()
        for seed, policy_seed, repeat in itertools.product(args.seeds, args.policy_seeds, range(args.repeats)):
            for ep_idx in range(args.episodes_per_seed):
                ep_seed = seed * 1000 + ep_idx if args.episodes_per_seed > 1 else seed
                ep_frames.clear()
                if hasattr(object_obs, "reset"):
                    object_obs.reset(seed=ep_seed)
                episode_start = time.perf_counter()
                obs, reset_info = wrapped.reset(seed=ep_seed, options={"policy_seed": policy_seed})
                initial_qpos = env.unwrapped._env.env.sim.data.qpos.copy()
                initial_qvel = env.unwrapped._env.env.sim.data.qvel.copy()
                initial_model_hash = hashlib.sha256(env.unwrapped._env.env.sim.model.get_xml().encode()).hexdigest()
                initial_numeric_model = numeric_model_identity(env.unwrapped._env.env.sim.model)
                initial_state_hash = hashlib.sha256(initial_qpos.tobytes() + initial_qvel.tobytes()).hexdigest()
                initial_openness = (
                    wrapped.reward_provider.openness(env)
                    if hasattr(wrapped.reward_provider, "openness")
                    else None
                )
                diagnostic_summary = EpisodeDiagnostics()
                total_reward = 0.0
                total_progress = 0.0
                steps = 0
                pose_dropped_steps = 0
                pose_confidences = []
                pose_pos_errors = []
                pose_rot_errors = []
                ever_succeeded = False
                first_success_step = None
                done = False

                while not done:
                    if is_oc:
                        if getattr(object_obs, "last_dropped", False):
                            pose_dropped_steps += 1
                        pose_confidences.append(float(getattr(object_obs, "last_confidence", 1.0)))
                        pose_pos_errors.append(float(getattr(object_obs, "last_pos_error_m", 0.0)))
                        pose_rot_errors.append(float(getattr(object_obs, "last_rot_error_rad", 0.0)))

                    if args.method == "base_vla":
                        residual_action = np.zeros(6, dtype=np.float32)
                    else:
                        residual_action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = wrapped.step(residual_action)
                    diagnostic_summary.update(info)
                    total_reward += float(reward)
                    total_progress += float(info["reward_terms"]["progress"])
                    steps += 1
                    step_success = bool(info.get("is_success", False))
                    if step_success and not ever_succeeded:
                        ever_succeeded = True
                        first_success_step = steps
                    done = bool(terminated or truncated)

                saved_video = None
                if args.save_video and ep_frames:
                    fault_tag = f"_{args.pose_fault}_{args.pose_conf_mode}" if args.pose_fault != "none" else ""
                    vid_file = (
                        args.output
                        / "videos"
                        / f"{args.task}_{args.method}_{args.perturbation}{fault_tag}_seed{ep_seed}_policy{policy_seed}_repeat{repeat}.mp4"
                    )
                    saved_video = _save_rollout_video(np.stack(ep_frames, axis=0), vid_file)
                    print(f"Saved video to: {saved_video}", flush=True)

                mean_pose_conf = round(float(np.mean(pose_confidences)), 4) if is_oc and pose_confidences else None
                mean_pos_err = round(float(np.mean(pose_pos_errors)), 4) if is_oc and pose_pos_errors else None
                mean_rot_err = round(float(np.mean(pose_rot_errors)), 4) if is_oc and pose_rot_errors else None

                ep_record = {
                    "seed": ep_seed,
                    "policy_seed": policy_seed,
                    "repeat": repeat,
                    "initial_state_sha256": initial_state_hash,
                    "initial_model_sha256": initial_model_hash,
                    "initial_numeric_model": initial_numeric_model,
                    "initial_camera_sha256": reset_info.get("initial_camera_sha256"),
                    "instruction": args.instruction or args.task,
                    "wall_time_s": time.perf_counter() - episode_start,
                    "completion_steps": first_success_step,
                    "success": ever_succeeded,
                    "steps": steps,
                    "total_reward": round(total_reward, 4),
                    "total_progress": round(total_progress, 4),
                    **({"hand_acceleration_rms_m_s2": info["reward_terms"]["hand_acceleration_rms_m_s2"]}
                       if args.task == "CloseToasterOvenDoor" else {}),
                    "initial_openness": initial_openness,
                    "final_openness": info["reward_terms"].get(
                        "door_openness",
                        # dishwasher/rack object-centric runs (opt-in) report the dishwasher door instead
                        info["reward_terms"].get("dishwasher_door_openness")
                        if args.observation_mode in ("dishwasher_object_centric", "rack_object_centric") else None,
                    ),
                    "final_task_error": info["reward_terms"].get(
                        "task_error",
                        info["reward_terms"].get(
                            "door_openness", info["reward_terms"].get("dish_to_sink_distance")
                        ),
                    ),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "perturbation_parameters": reset_info.get("perturbation"),
                    "pose_fault": args.pose_fault,
                    "pose_conf_mode": args.pose_conf_mode if args.pose_fault != "none" else None,
                    "pose_dropped_steps": pose_dropped_steps if is_oc else None,
                    "mean_pose_confidence": mean_pose_conf,
                    "mean_pose_pos_error_m": mean_pos_err,
                    "mean_pose_rot_error_rad": mean_rot_err,
                    "video": saved_video,
                    "diagnostics": diagnostic_summary.summary(),
                }
                episodes.append(ep_record)
                with (args.output / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(ep_record) + "\n")
                fault_msg = (
                    f", drops={pose_dropped_steps}/{steps}, conf={mean_pose_conf:.2f}, pos_err={mean_pos_err:.3f}m"
                    if args.pose_fault != "none" and mean_pose_conf is not None
                    else ""
                )
                print(
                    f"Episode seed={ep_seed}: success={ever_succeeded}, steps={steps}, "
                    f"reward={total_reward:.3f}, progress={total_progress:.3f}{fault_msg}",
                    flush=True,
                )

        summary = {
            "task": args.task,
            "obj_registries": args.obj_registries,
            "perturbation": args.perturbation,
            "method": args.method,
            "pose_conf_threshold": args.pose_conf_threshold if args.method == "confidence_gate" else None,
            "pose_fault": args.pose_fault,
            "pose_conf_mode": args.pose_conf_mode if args.pose_fault != "none" else None,
            "pose_conf_noise": args.pose_conf_noise if args.pose_fault != "none" and args.pose_conf_mode == "noisy" else None,
            "pose_fault_severity": args.pose_fault_severity if args.pose_fault != "none" else None,
            "pose_fault_prob": args.pose_fault_prob if args.pose_fault in ("occlusion", "dropout") else None,
            "pose_fault_freeze_after": args.pose_fault_freeze_after if args.pose_fault == "freeze" else None,
            "mean_pose_dropped_steps": round(float(np.mean([e["pose_dropped_steps"] for e in episodes])), 2) if is_oc else None,
            "mean_pose_confidence": round(float(np.mean([e["mean_pose_confidence"] for e in episodes if e["mean_pose_confidence"] is not None])), 4) if is_oc else None,
            "mean_pose_pos_error_m": round(float(np.mean([e["mean_pose_pos_error_m"] for e in episodes if e["mean_pose_pos_error_m"] is not None])), 4) if is_oc else None,
            "horizon": args.horizon,
            "terminate_on_success": args.terminate_on_success,
            "scale": args.scale,
            "observation_mode": args.observation_mode,
            "checkpoint": str(checkpoint),
            "instruction_override": args.instruction,
            "policy_seeds": args.policy_seeds,
            "repeats": args.repeats,
            "failures": sum(not e["success"] for e in episodes),
            "training_seeds": contract.get("train_seeds"),
            "learner_seed": contract.get("seed"),
            "model_path": str(args.model_path) if args.model_path else None,
            "num_episodes": len(episodes),
            "success_rate": round(float(np.mean([e["success"] for e in episodes])), 4),
            "mean_reward": round(float(np.mean([e["total_reward"] for e in episodes])), 4),
            "mean_progress": round(float(np.mean([e["total_progress"] for e in episodes])), 4),
            "mean_steps": round(float(np.mean([e["steps"] for e in episodes])), 2),
            "wall_time_s": round(time.time() - t0, 2),
            "episodes": episodes,
        }
        (args.output / "eval_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()