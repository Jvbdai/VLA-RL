"""Latent-noise steering of frozen SmolVLA (DSRL-style: Wagenmaker et al., 2025).

An action residual adds a bounded correction to SmolVLA's actions. Noise steering instead lets
an RL policy choose the flow-matching noise that SmolVLA denoises into each 50-step action chunk,
so every executed action is the frozen VLA's own output. It targets mode errors (which behavior
SmolVLA samples, e.g. pushing vs pulling a rack) rather than continuous shortfalls.

The policy acts in a fixed random `dim`-dimensional subspace of the 50 x 32 noise space:
``noise = sqrt(n) * Q @ u`` with ``u = a / ||a||`` and ``Q`` a fixed orthonormal basis (columns
from the QR of an i.i.d. Gaussian matrix). Every action therefore maps to noise with exactly the
squared norm of a typical N(0, I) sample (n = 1600), whose entries are N(0, 1) in distribution
over the basis draw: the policy picks *which* typical sample, never an atypical one.
"""
import hashlib
import itertools
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

CHUNK_SHAPE = (50, 32)  # SmolVLA robocasa: chunk_size = n_action_steps = 50, max_action_dim = 32
PROPRIO_DIM = 16


class NoiseSubspace:
    def __init__(self, dim=16, seed=0, shape=CHUNK_SHAPE):
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim, self.seed, self.shape = int(dim), int(seed), tuple(shape)
        n = int(np.prod(self.shape))
        q, _ = np.linalg.qr(np.random.default_rng(self.seed).standard_normal((n, self.dim)))
        self.basis = (np.sqrt(n) * q.T).astype(np.float32)  # (dim, n): orthogonal rows of norm sqrt(n)

    def __call__(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (self.dim,) or not np.isfinite(a).all():
            raise ValueError(f"steering action must have {self.dim} finite components")
        norm = float(np.linalg.norm(a))
        u = a / norm if norm > 1e-6 else np.eye(self.dim)[0]
        return (u.astype(np.float32) @ self.basis).reshape(self.shape)

    def identity(self):
        return {"dim": self.dim, "seed": self.seed, "shape": list(self.shape),
                "basis_sha256": hashlib.sha256(self.basis.tobytes()).hexdigest()}


class NoiseSteeringEnv(gym.Env):
    """One decision per SmolVLA action chunk: the action picks the chunk's noise.

    Observation: proprioception (16) + object-centric pose slots + elapsed fraction of the horizon.
    Reward: the task reward provider summed over the chunk (no correction cost: nothing is added
    to the VLA's actions). The episode ends on native success or at the horizon.
    """

    metadata = {"render_modes": []}

    def __init__(self, env, vla, reward, subspace, *, horizon, object_observation=None,
                 diagnostics=None, chunk_steps=CHUNK_SHAPE[0], terminate_on_success=True, frame_sink=None,
                 reset_object_observation=False):
        super().__init__()
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        self.env, self.vla, self.reward, self.subspace = env, vla, reward, subspace
        self.horizon, self.chunk_steps = horizon, int(chunk_steps)
        self.object_observation, self.diagnostics = object_observation, diagnostics
        self.terminate_on_success = bool(terminate_on_success)
        self.frame_sink = frame_sink
        # Evaluation re-seeds pose augmentation/faults per episode (as eval_study does); training
        # keeps one continuing stream (as the residual's training did).
        self.reset_object_observation = bool(reset_object_observation)
        extra = 0 if object_observation is None else object_observation.size
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (PROPRIO_DIM + extra + 1,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (subspace.dim,), dtype=np.float32)
        self._done = True

    def _capture(self, raw):
        if self.frame_sink is not None and isinstance(raw.get("pixels"), dict):
            self.frame_sink(np.concatenate([np.asarray(raw["pixels"][k], dtype=np.uint8)
                                            for k in sorted(raw["pixels"])], axis=1))

    def _observation(self, raw):
        proprio = np.asarray(raw["agent_pos"], dtype=np.float32)
        if proprio.shape != (PROPRIO_DIM,) or not np.isfinite(proprio).all():
            raise ValueError("expected 16 finite proprioceptive components")
        parts = [proprio]
        if self.object_observation is not None:
            features = np.asarray(self.object_observation(self.env), dtype=np.float32)
            if features.shape != (self.object_observation.size,) or not np.isfinite(features).all():
                raise ValueError("Invalid object observation")
            parts.append(features)
        parts.append([self._steps / self.horizon])
        return np.concatenate(parts).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        raw, info = self.env.reset(seed=seed, options=options)
        policy_seed = (options or {}).get("policy_seed", info.get("episode_seed", seed))
        self.vla.reset(policy_seed)
        if self.reset_object_observation and hasattr(self.object_observation, "reset"):
            self.object_observation.reset(seed=info.get("episode_seed", seed))
        self.reward.reset(self.env)
        self._raw, self._steps, self._done = raw, 0, False
        self._capture(raw)
        self.episode_success, self.episode_return = False, 0.0
        self.episode_seed = info.get("episode_seed", seed)
        return self._observation(raw), dict(info, policy_seed=policy_seed)

    def step(self, action):
        if self._done:
            raise RuntimeError("reset required before stepping")
        if self.vla.chunk_pending():
            raise RuntimeError("decision is not aligned with a new SmolVLA action chunk")
        noise = self.subspace(action)
        total, progress, steps = 0.0, 0.0, 0
        terminated = truncated = False
        while steps < self.chunk_steps:
            vla_action, _ = self.vla.action(self._raw, noise=noise if steps == 0 else None)
            raw, _, terminated, truncated, info = self.env.step(vla_action)
            self._raw, self._steps, steps = raw, self._steps + 1, steps + 1
            self._capture(raw)
            success = bool(info.get("is_success", False))
            self.episode_success |= success
            terminated = bool(terminated or (self.terminate_on_success and success))
            truncated = bool(truncated or (self._steps >= self.horizon and not terminated))
            reward, terms = self.reward.step(self.env, success, np.zeros(6, np.float32))
            total += reward
            progress += float(terms.get("progress", 0.0))
            if terminated or truncated:
                break
        self.episode_return += total
        self._done = terminated or truncated
        # A chunk cut short by success or the horizon leaves queued actions; reset() clears them.
        if not self._done and self.vla.chunk_pending():
            raise RuntimeError("SmolVLA chunk length differs from chunk_steps")
        info = dict(info, reward_terms=terms, chunk_steps=steps, chunk_progress=progress,
                    episode_steps=self._steps, episode_success=self.episode_success,
                    episode_seed=self.episode_seed, episode_return=self.episode_return,
                    steering_action=np.asarray(action, dtype=np.float32).copy(),
                    diagnostics=self.diagnostics(self.env) if self.diagnostics is not None else {})
        return self._observation(raw), float(total), terminated, truncated, info


def make_steering_env(*, task, observation_mode, seeds, horizon, noise_dim, basis_seed, project_root,
                      perturbation="nominal", augment=False, obs_seed=0, start_index=0, cycle=True,
                      obj_registries=("lightwheel",), frame_sink=None, terminate_on_success=True):
    """Build a NoiseSteeringEnv in this process (picklable factory for SubprocVecEnv workers).

    With `cycle`, resets walk through `seeds` starting at `start_index` and ignore the seed passed
    to reset (training); otherwise reset(seed=...) is used as given (evaluation).
    """
    project_root = Path(project_root)
    os.chdir(project_root / "robocasa")
    sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != project_root.resolve()]
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from huggingface_hub import snapshot_download
    from lerobot.sim.integrations.robocasa import RoboCasaEnv
    from vla_rl.perturbations import PRESETS, PerturbationWrapper
    from vla_rl.rewards import make_reward
    from vla_rl.seed_schedule import seeded_reset
    from vla_rl.smolvla import FrozenSmolVLA
    from vla_rl.task_interfaces import OBJECT_CENTRIC_MODES, task_diagnostics, task_observation

    order = itertools.cycle(list(seeds)[start_index:] + list(seeds)[:start_index]) if cycle else None

    class SeededRoboCasaEnv(RoboCasaEnv):
        def reset(self, *, seed=None, **kwargs):
            effective = next(order) if cycle else (0 if seed is None else seed)
            return seeded_reset(super().reset, effective, **kwargs)

    env = SeededRoboCasaEnv(task=task, episode_length=horizon, obj_registries=tuple(obj_registries))
    if perturbation != "nominal":
        env = PerturbationWrapper(env, PRESETS[perturbation])
    checkpoint = snapshot_download("lerobot/smolvla_robocasa", local_files_only=True,
                                   allow_patterns=["*.json", "*.safetensors"])
    vla = FrozenSmolVLA(checkpoint, env, instruction=task)
    if observation_mode in OBJECT_CENTRIC_MODES:
        object_obs = task_observation(task, observation_mode, augment=augment, seed=obs_seed)
    else:
        object_obs = task_observation(task, observation_mode)
    return NoiseSteeringEnv(env, vla, make_reward(task), NoiseSubspace(noise_dim, basis_seed),
                            horizon=horizon, object_observation=object_obs,
                            diagnostics=task_diagnostics(task, observation_mode), frame_sink=frame_sink,
                            terminate_on_success=terminate_on_success, reset_object_observation=not cycle)
