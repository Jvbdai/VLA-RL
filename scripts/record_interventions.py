"""Record live keyboard residual interventions over FrozenSmolVLA (or an existing hybrid policy).

Controls (keep the OpenCV camera window focused):
  W / S   : arm +X / -X (forward / back in robot base frame)
  A / D   : arm +Y / -Y (left / right)
  E / Q   : arm +Z / -Z (up / down)
  I / K   : wrist pitch (+ry / -ry)
  J / L   : wrist yaw   (+rz / -rz)
  U / O   : wrist roll  (+rx / -rx)
  Shift   : hold for 0.4x fine-precision nudges
  Space   : pause / resume
  R       : discard current episode and retry same seed
  Enter   : force-save current episode and advance
  Esc     : quit and keep all saved episodes
"""

import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
import time
import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

WINDOW_NAME = "CloseFridge Residual Intervention (Focus Here)"
_USER32 = ctypes.windll.user32 if os.name == "nt" else None


def _window_is_focused() -> bool:
    if _USER32 is None:
        return True
    hwnd = _USER32.FindWindowW(None, WINDOW_NAME)
    if not hwnd:
        return True
    return _USER32.GetForegroundWindow() == hwnd


def _key_down_win(vk: int) -> bool:
    return bool(_USER32 is not None and (_USER32.GetAsyncKeyState(vk) & 0x8000))


def _poll_keyboard_residual(last_cv_key: int) -> tuple[np.ndarray, bool]:
    """Return (6D residual in [-1, 1], intervened_flag) from currently held keys."""
    vec = np.zeros(6, dtype=np.float32)
    fine = False
    if _USER32 is not None:
        if not _window_is_focused():
            return vec, False
        fine = _key_down_win(0x10)  # VK_SHIFT
        if _key_down_win(ord("W")): vec[0] += 1.0
        if _key_down_win(ord("S")): vec[0] -= 1.0
        if _key_down_win(ord("A")): vec[1] += 1.0
        if _key_down_win(ord("D")): vec[1] -= 1.0
        if _key_down_win(ord("E")): vec[2] += 1.0
        if _key_down_win(ord("Q")): vec[2] -= 1.0
        if _key_down_win(ord("U")): vec[3] += 1.0
        if _key_down_win(ord("O")): vec[3] -= 1.0
        if _key_down_win(ord("I")): vec[4] += 1.0
        if _key_down_win(ord("K")): vec[4] -= 1.0
        if _key_down_win(ord("J")): vec[5] += 1.0
        if _key_down_win(ord("L")): vec[5] -= 1.0
    else:
        ch = chr(last_cv_key).lower() if 32 <= last_cv_key < 127 else ""
        mapping = {
            "w": (0, 1.0), "s": (0, -1.0), "a": (1, 1.0), "d": (1, -1.0),
            "e": (2, 1.0), "q": (2, -1.0), "u": (3, 1.0), "o": (3, -1.0),
            "i": (4, 1.0), "k": (4, -1.0), "j": (5, 1.0), "l": (5, -1.0),
        }
        if ch in mapping:
            idx, val = mapping[ch]
            vec[idx] = val

    intervened = bool(np.any(vec != 0.0))
    if fine:
        vec *= 0.4
    return np.clip(vec, -1.0, 1.0), intervened


def _to_bgr_u8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return arr[:, :, ::-1].copy()


def _render_hud(cv2, pixels: dict, *, ep_idx: int, target_eps: int, seed: int, step: int,
                horizon: int, openness: float, residual: np.ndarray, intervened: bool,
                using_policy: bool, paused: bool, status_msg: str = "") -> np.ndarray:
    preferred = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")
    keys = [k for k in preferred if k in pixels]
    for k in pixels:
        if k not in keys:
            keys.append(k)
    chosen = keys[:2]

    tiles = []
    for k in chosen:
        tile = cv2.resize(_to_bgr_u8(pixels[k]), (480, 480), interpolation=cv2.INTER_LINEAR)
        cv2.putText(tile, k, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        tiles.append(tile)
    canvas = np.concatenate(tiles, axis=1) if tiles else np.zeros((480, 960, 3), dtype=np.uint8)

    bar_h = 92
    bar = np.full((bar_h, canvas.shape[1], 3), 24, dtype=np.uint8)
    if paused:
        mode_txt, mode_col = "PAUSED (Space to resume)", (0, 220, 255)
    elif intervened:
        mode_txt, mode_col = "MANUAL INTERVENTION", (0, 255, 100)
    elif using_policy:
        mode_txt, mode_col = "VLA + BC POLICY", (255, 200, 80)
    else:
        mode_txt, mode_col = "VLA AUTO (Hands-off)", (200, 200, 200)

    line1 = f"Demo {ep_idx}/{target_eps} | Seed {seed} | Step {step}/{horizon} | Openness: {openness:.3f} | {mode_txt}"
    line2 = f"Residual xyz:[{residual[0]:+.2f},{residual[1]:+.2f},{residual[2]:+.2f}] rot:[{residual[3]:+.2f},{residual[4]:+.2f},{residual[5]:+.2f}]"
    line3 = status_msg or "W/S:fwd-back  A/D:left-right  E/Q:up-down  Shift:fine  Space:pause  R:retry  Enter:save  Esc:quit"

    cv2.putText(bar, line1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, mode_col, 2)
    cv2.putText(bar, line2, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    cv2.putText(bar, line3, (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 210, 255), 1)
    return np.concatenate([bar, canvas], axis=0)


class FrameCaptureWrapper(gym.Wrapper):
    """Captures raw RGB camera frames underneath ResidualEnv without extra renders."""

    def __init__(self, env):
        super().__init__(env)
        self.last_pixels: dict = {}

    def reset(self, *, seed=None, options=None):
        raw, info = self.env.reset(seed=seed, options=options)
        self.last_pixels = raw.get("pixels", {})
        return raw, info

    def step(self, action):
        raw, reward, terminated, truncated, info = self.env.step(action)
        self.last_pixels = raw.get("pixels", {})
        return raw, reward, terminated, truncated, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Cached local SmolVLA snapshot path")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "demos-s200")
    parser.add_argument("--episodes", type=int, default=8, help="Number of successful episodes to save")
    parser.add_argument("--seeds", type=int, nargs="+", default=[200], help="Env seeds to cycle across demos")
    parser.add_argument("--policy-seed-start", type=int, default=500)
    parser.add_argument("--scale", type=float, default=0.50, help="Residual action scale (0.50 lets you override SmolVLA cleanly)")
    parser.add_argument("--horizon", type=int, default=900)
    parser.add_argument("--fps", type=float, default=15.0, help="Max playback speed while intervening")
    parser.add_argument("--observation-mode", choices=["proprio", "fridge_ground_truth"], default="fridge_ground_truth")
    parser.add_argument("--init-policy", type=Path, default=None, help="Optional BC/AWR .pt checkpoint for Round 2+ HG-DAgger")
    parser.add_argument("--perturbation", default="nominal")
    args = parser.parse_args()

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install opencv-python in vla-rl: pip install opencv-python") from exc

    # Resolve all paths BEFORE chdir into robocasa.
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.init_policy is not None:
        args.init_policy = args.init_policy.resolve()

    os.chdir(ROOT / "robocasa")
    sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT.resolve()]
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from lerobot.sim.integrations.robocasa import RoboCasaEnv
    from vla_rl.perturbations import PRESETS, PerturbationWrapper
    from vla_rl.residual import ResidualEnv
    from vla_rl.residual_bc_awr import load_hybrid_checkpoint
    from vla_rl.rewards import make_reward
    from vla_rl.seed_schedule import seeded_reset
    from vla_rl.smolvla import FrozenSmolVLA
    from vla_rl.task_interfaces import task_diagnostics, task_observation

    init_policy = None
    if args.init_policy is not None:
        init_policy, ckpt_meta = load_hybrid_checkpoint(args.init_policy, device="cuda")
        args.scale = float(ckpt_meta["scale"])
        args.observation_mode = str(ckpt_meta["observation_mode"])
        print(f"Loaded HG-DAgger init policy (scale={args.scale}, obs={args.observation_mode})", flush=True)

    raw_env = RoboCasaEnv(task="CloseFridge", episode_length=args.horizon)
    if args.perturbation != "nominal":
        raw_env = PerturbationWrapper(raw_env, PRESETS[args.perturbation])
    cam_env = FrameCaptureWrapper(raw_env)

    base = FrozenSmolVLA(args.checkpoint, raw_env, instruction="CloseFridge")
    reward_fn = make_reward("CloseFridge", action_weight=0.0)
    wrapped = ResidualEnv(
        cam_env,
        base,
        reward_fn,
        scale=args.scale,
        horizon=args.horizon,
        object_observation=task_observation("CloseFridge", args.observation_mode),
        diagnostics=task_diagnostics("CloseFridge"),
        terminate_on_success=True,
    )

    existing = sorted(args.output.glob("ep_*.npz"))
    next_id = len(existing)
    saved_count = 0
    attempt = 0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        while saved_count < args.episodes:
            seed = args.seeds[saved_count % len(args.seeds)]
            policy_seed = args.policy_seed_start + attempt
            attempt += 1

            obs, _ = seeded_reset(wrapped.reset, seed, options={"policy_seed": policy_seed})
            ep_obs, ep_res, ep_int, ep_open = [], [], [], []
            paused = False
            quit_all = False
            retry = False
            force_save = False
            success = False
            openness = 1.0
            step = 0

            print(f"\n--- Starting demo {saved_count + 1}/{args.episodes} (seed={seed}, policy_seed={policy_seed}) ---", flush=True)
            while step < args.horizon:
                t0 = time.perf_counter()
                cv_key = cv2.waitKey(1) & 0xFF
                if cv_key == 27:  # Esc
                    quit_all = True
                    break
                if cv_key == ord(" "):
                    paused = not paused
                if cv_key in (ord("r"), ord("R")):
                    retry = True
                    break
                if cv_key in (10, 13):  # Enter
                    force_save = True
                    break

                if paused:
                    hud = _render_hud(
                        cv2, cam_env.last_pixels, ep_idx=saved_count + 1, target_eps=args.episodes,
                        seed=seed, step=step, horizon=args.horizon, openness=openness,
                        residual=np.zeros(6), intervened=False, using_policy=init_policy is not None,
                        paused=True,
                    )
                    cv2.imshow(WINDOW_NAME, hud)
                    time.sleep(0.03)
                    continue

                manual_res, intervened = _poll_keyboard_residual(cv_key)
                if intervened:
                    residual = manual_res
                elif init_policy is not None:
                    residual = init_policy.act(obs)
                else:
                    residual = np.zeros(6, dtype=np.float32)

                ep_obs.append(obs.copy())
                ep_res.append(residual.copy())
                ep_int.append(intervened)

                obs, _, terminated, truncated, info = wrapped.step(residual)
                step += 1
                openness = float(info["reward_terms"].get("door_openness", 1.0))
                ep_open.append(openness)
                success = bool(info.get("is_success", False))

                hud = _render_hud(
                    cv2, cam_env.last_pixels, ep_idx=saved_count + 1, target_eps=args.episodes,
                    seed=seed, step=step, horizon=args.horizon, openness=openness,
                    residual=residual, intervened=intervened, using_policy=init_policy is not None,
                    paused=False,
                )
                cv2.imshow(WINDOW_NAME, hud)

                if success or terminated or truncated:
                    break

                dt = time.perf_counter() - t0
                min_dt = 1.0 / max(args.fps, 1.0)
                if dt < min_dt:
                    time.sleep(min_dt - dt)

            if quit_all:
                break
            if retry:
                print("Discarded episode — retrying same seed.", flush=True)
                continue

            should_save = success or force_save
            if not should_save:
                # Episode timed out without closing; let user decide whether to keep or discard.
                while True:
                    hud = _render_hud(
                        cv2, cam_env.last_pixels, ep_idx=saved_count + 1, target_eps=args.episodes,
                        seed=seed, step=step, horizon=args.horizon, openness=openness,
                        residual=np.zeros(6), intervened=False, using_policy=init_policy is not None,
                        paused=True, status_msg="TIMED OUT: Press Enter to SAVE anyway, R to RETRY, or Esc to QUIT",
                    )
                    cv2.imshow(WINDOW_NAME, hud)
                    k = cv2.waitKey(30) & 0xFF
                    if k in (10, 13):
                        should_save = True
                        break
                    if k in (ord("r"), ord("R")):
                        should_save = False
                        break
                    if k == 27:
                        quit_all = True
                        break

            if quit_all:
                break
            if not should_save:
                print("Discarded timed-out episode — retrying.", flush=True)
                continue

            out_file = args.output / f"ep_{next_id:03d}.npz"
            int_arr = np.asarray(ep_int, dtype=bool)
            np.savez_compressed(
                out_file,
                obs=np.asarray(ep_obs, dtype=np.float32),
                residual=np.asarray(ep_res, dtype=np.float32),
                intervened=int_arr,
                door_openness=np.asarray(ep_open, dtype=np.float32),
                success=np.array(success),
                seed=np.array(seed),
                policy_seed=np.array(policy_seed),
                scale=np.array(args.scale, dtype=np.float32),
                observation_mode=np.array(args.observation_mode),
            )
            next_id += 1
            saved_count += 1
            print(
                f"Saved {out_file.name}: steps={step}, success={success}, "
                f"intervened={int(int_arr.sum())}/{step} ({100.0 * int_arr.mean():.1f}%), final_openness={openness:.3f}",
                flush=True,
            )

        manifest = {
            "saved_this_session": saved_count,
            "total_files": len(list(args.output.glob("ep_*.npz"))),
            "scale": args.scale,
            "observation_mode": args.observation_mode,
            "seeds": args.seeds,
        }
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\nDone. Demos directory: {args.output} ({manifest['total_files']} total episodes)")
    finally:
        cv2.destroyAllWindows()
        raw_env.close()


if __name__ == "__main__":
    main()