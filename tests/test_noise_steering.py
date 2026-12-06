"""Latent-noise steering: subspace geometry, chunk alignment, rewards and termination."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vla_rl.noise_steering import CHUNK_SHAPE, NoiseSteeringEnv, NoiseSubspace  # noqa: E402


class FakeVLA:
    def __init__(self, chunk=50):
        self.chunk, self.queue, self.noises, self.calls = chunk, 0, [], 0

    def reset(self, seed=None):
        self.queue, self.noises = 0, []

    def chunk_pending(self):
        return self.queue > 0

    def action(self, obs, noise=None):
        self.calls += 1
        if self.queue == 0:
            self.noises.append(noise)
            self.queue = self.chunk
        elif noise is not None:
            raise RuntimeError("noise given mid-chunk")
        self.queue -= 1
        return np.full(12, .1, np.float32), 0.0


class FakeEnv(gym.Env):
    """Counts steps; succeeds at `success_step` (None = never)."""
    observation_space = gym.spaces.Box(-1, 1, (1,))
    action_space = gym.spaces.Box(-1, 1, (12,))

    def __init__(self, success_step=None, horizon=450):
        self.success_step, self.horizon, self.t = success_step, horizon, 0

    def raw(self):
        return {"agent_pos": np.full(16, self.t, np.float32), "pixels": {}}

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return self.raw(), {"episode_seed": seed}

    def step(self, action):
        self.t += 1
        success = self.success_step is not None and self.t >= self.success_step
        return self.raw(), 0.0, success, self.t >= self.horizon, {"is_success": success}


class StepReward:
    """Reward 1 per step, +10 on success."""
    def reset(self, env):
        pass

    def step(self, env, success, correction):
        assert np.all(correction == 0)
        return 1.0 + 10.0 * success, {"progress": 1.0, "task_error": 1.0 - success}


class PoseObs:
    size = 14

    def __call__(self, env):
        return np.zeros(14, np.float32)


def steering(success_step=None, horizon=450):
    vla = FakeVLA()
    env = NoiseSteeringEnv(FakeEnv(success_step, horizon), vla, StepReward(), NoiseSubspace(16, 0),
                           horizon=horizon, object_observation=PoseObs())
    return env, vla


class SubspaceTests(unittest.TestCase):
    def test_every_action_maps_to_typical_gaussian_norm(self):
        sub = NoiseSubspace(16, 0)
        rng = np.random.default_rng(1)
        for a in [rng.uniform(-1, 1, 16), np.ones(16), -np.eye(16)[3] * .01]:
            noise = sub(a)
            self.assertEqual(noise.shape, CHUNK_SHAPE)
            self.assertAlmostEqual(float((noise.astype(np.float64) ** 2).sum()), 1600.0, delta=0.05)
        a = rng.uniform(-1, 1, 16)
        np.testing.assert_allclose(sub(a), sub(3 * a), atol=1e-5)  # only the direction matters
        self.assertGreater(float(np.abs(sub(a) - sub(-a)).max()), 1.0)

    def test_basis_is_fixed_by_seed_and_orthogonal(self):
        a, b, c = NoiseSubspace(16, 0), NoiseSubspace(16, 0), NoiseSubspace(16, 1)
        np.testing.assert_array_equal(a.basis, b.basis)
        self.assertEqual(a.identity()["basis_sha256"], b.identity()["basis_sha256"])
        self.assertNotEqual(a.identity()["basis_sha256"], c.identity()["basis_sha256"])
        np.testing.assert_allclose(a.basis @ a.basis.T / 1600, np.eye(16), atol=1e-4)

    def test_rejects_bad_actions(self):
        sub = NoiseSubspace(16, 0)
        with self.assertRaises(ValueError):
            sub(np.zeros(15))
        with self.assertRaises(ValueError):
            sub(np.full(16, np.nan))


class SteeringEnvTests(unittest.TestCase):
    def test_one_decision_runs_one_chunk_with_the_chosen_noise(self):
        env, vla = steering()
        obs, _ = env.reset(seed=7)
        self.assertEqual(obs.shape, (31,))  # proprio 16 + pose slots 14 + elapsed fraction
        a = np.linspace(-1, 1, 16)
        obs, reward, terminated, truncated, info = env.step(a)
        self.assertEqual((info["chunk_steps"], vla.calls, reward), (50, 50, 50.0))
        np.testing.assert_allclose(vla.noises[0], NoiseSubspace(16, 0)(a))
        self.assertAlmostEqual(float(obs[-1]), 50 / 450)
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["episode_seed"], 7)

    def test_horizon_is_nine_decisions_and_success_ends_mid_chunk(self):
        env, _ = steering()
        env.reset(seed=0)
        decisions, done = 0, False
        while not done:
            _, _, terminated, truncated, info = env.step(np.ones(16))
            decisions += 1
            done = terminated or truncated
        self.assertEqual((decisions, info["episode_steps"], truncated, info["episode_success"]), (9, 450, True, False))
        env, vla = steering(success_step=120)
        env.reset(seed=0)
        env.step(np.ones(16))
        env.step(np.ones(16))
        _, reward, terminated, _, info = env.step(np.ones(16))
        self.assertEqual((terminated, info["chunk_steps"], info["episode_steps"], reward), (True, 20, 120, 30.0))
        self.assertTrue(info["episode_success"])
        with self.assertRaises(RuntimeError):
            env.step(np.ones(16))
        env.reset(seed=1)  # the cut-short chunk's queued actions are cleared
        self.assertFalse(vla.chunk_pending())

    def test_misaligned_chunk_is_rejected(self):
        env, vla = steering()
        env.reset(seed=0)
        vla.queue = 3
        with self.assertRaises(RuntimeError):
            env.step(np.ones(16))


class FrozenSmolVLANoiseTests(unittest.TestCase):
    def make(self):
        try:
            import torch
            from vla_rl.smolvla import FrozenSmolVLA
            from vla_rl.policy_rng import PolicyRNG
            import lerobot.envs.utils  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"needs torch and lerobot: {exc}")
        seen = []

        class Policy:
            config = NS(chunk_size=50, max_action_dim=32, use_amp=False, n_action_steps=50)
            _queues = {"action": []}

            def select_action(self, batch, noise=None):
                seen.append(noise)
                return torch.zeros(1, 12)

        vla = FrozenSmolVLA.__new__(FrozenSmolVLA)
        ident = lambda x: x
        vla.policy, vla.pre, vla.post, vla.env_pre, vla.device = Policy(), ident, ident, ident, "cpu"
        vla.env_post = lambda d: d
        vla.env, vla.instruction, vla.rng = None, "SlideDishwasherRack", PolicyRNG("cpu")
        obs = {"pixels": {"cam": np.zeros((8, 8, 3), np.uint8)}, "agent_pos": np.zeros(16, np.float32)}
        return vla, seen, obs, torch

    def test_default_is_unchanged_and_noise_is_forwarded(self):
        vla, seen, obs, torch = self.make()
        from unittest import mock
        patcher = mock.patch("lerobot.envs.utils.preprocess_observation", lambda o: dict(o))
        patcher.start()
        self.addCleanup(patcher.stop)
        vla.action(obs)
        self.assertIsNone(seen[-1])
        noise = np.random.default_rng(0).standard_normal((50, 32)).astype(np.float32)
        vla.action(obs, noise=noise)
        self.assertEqual(tuple(seen[-1].shape), (1, 50, 32))
        np.testing.assert_allclose(seen[-1][0].numpy(), noise)
        with self.assertRaises(ValueError):
            vla.action(obs, noise=np.zeros((50, 12), np.float32))
        vla.policy._queues["action"].append(1)
        with self.assertRaises(RuntimeError):
            vla.action(obs, noise=noise)


if __name__ == "__main__":
    unittest.main()
