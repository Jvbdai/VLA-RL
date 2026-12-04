"""Unit and regression tests for Object-Centric Residual TD3 (Kim et al., 2026)."""

from __future__ import annotations

import unittest

import gymnasium as gym
import numpy as np
import torch

from vla_rl.object_centric_td3 import (
    BASE_ARM_SLICE,
    POSE_CONF_MODES,
    POSE_FAULT_MODES,
    ClippedGaussianActionNoise,
    NStepReplayBuffer,
    ObjectCentricFridgeObservation,
    ObjectCentricResidualTD3,
    PoseFaultInjector,
    StagedCloseFridgeReward,
    quat_mul_wxyz,
    rotmat_to_quat_wxyz,
)
from vla_rl.residual import compose_action


class _DummyFridgeEnv(gym.Env):
    """Minimal 43-dim observation / 6-dim residual action env matching ResidualEnv."""

    def __init__(self, horizon: int = 12):
        super().__init__()
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(43,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )
        self._horizon = int(horizon)
        self._step = 0
        self._rng = np.random.default_rng(0)

    def _make_obs(self) -> np.ndarray:
        obs = np.zeros(43, dtype=np.float32)
        obs[:16] = self._rng.normal(0.0, 0.2, size=16).astype(np.float32)
        obs[16:28] = self._rng.uniform(-0.5, 0.5, size=12).astype(np.float32)
        obs[28] = float(self._step % 8) / 8.0
        obs[29:32] = self._rng.uniform(-0.3, 0.3, size=3).astype(np.float32)
        obs[32:36] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step = 0
        return self._make_obs(), {}

    def step(self, action):
        self._step += 1
        action = np.asarray(action, dtype=np.float32)
        reward = float(0.2 - 0.1 * np.square(action).sum())
        terminated = False
        truncated = self._step >= self._horizon
        return self._make_obs(), reward, terminated, truncated, {}


class TestObjectCentricTD3(unittest.TestCase):
    def test_quaternion_utilities_canonical_and_normalized(self):
        q_id = rotmat_to_quat_wxyz(np.eye(3, dtype=np.float64))
        np.testing.assert_allclose(q_id, [1.0, 0.0, 0.0, 0.0], atol=1e-6)

        rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        q_z = rotmat_to_quat_wxyz(rz)
        self.assertAlmostEqual(float(np.linalg.norm(q_z)), 1.0, places=6)
        self.assertGreaterEqual(float(q_z[0]), 0.0)

        q_180 = quat_mul_wxyz(q_z, q_z)
        np.testing.assert_allclose(np.abs(q_180), [0.0, 0.0, 0.0, 1.0], atol=1e-6)

    def test_pose_augmentation_noise_dropout_and_empty_slot(self):
        clean = np.array(
            [[0.25, -0.10, 0.30, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            dtype=np.float32,
        )

        noisy_obs = ObjectCentricFridgeObservation(
            augment=True, sigma_p_max=0.005, sigma_q_max=0.1, dropout_prob=0.0, seed=1
        )
        noisy_obs._raw_door_poses = lambda _env: clean.copy()
        out = noisy_obs(None).reshape(2, 7)
        self.assertFalse(noisy_obs.last_dropped)
        self.assertEqual(noisy_obs.last_confidence, 1.0)
        self.assertLessEqual(float(np.max(np.abs(out[0, :3] - clean[0, :3]))), 0.005 + 1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(out[0, 3:])), 1.0, places=5)
        self.assertGreaterEqual(float(out[0, 3]), 0.0)
        np.testing.assert_array_equal(out[1], np.zeros(7, dtype=np.float32))

        drop_obs = ObjectCentricFridgeObservation(
            augment=True, sigma_p_max=0.005, sigma_q_max=0.1, dropout_prob=1.0, seed=1
        )
        drop_obs._raw_door_poses = lambda _env: clean.copy()
        dropped = drop_obs(None)
        self.assertTrue(drop_obs.last_dropped)
        self.assertEqual(drop_obs.last_confidence, 0.0)
        np.testing.assert_array_equal(dropped, np.zeros(14, dtype=np.float32))

    def test_clipped_gaussian_action_noise(self):
        noise = ClippedGaussianActionNoise(
            mean=np.zeros(6, dtype=np.float32),
            sigma=np.full(6, 2.0, dtype=np.float32),
            clip_bound=0.5,
            seed=42,
        )
        samples = np.stack([noise() for _ in range(200)], axis=0)
        self.assertEqual(samples.shape, (200, 6))
        self.assertLessEqual(float(np.max(np.abs(samples))), 0.5 + 1e-6)
        self.assertGreater(float(np.std(samples)), 0.1)

    def test_gripper_exploration_can_exceed_arm_clip(self):
        noise = ClippedGaussianActionNoise(
            mean=np.zeros(7, dtype=np.float32),
            sigma=np.full(7, 0.5, dtype=np.float32),
            clip_bound=np.array([0.5] * 6 + [1.0], dtype=np.float32),
            seed=42,
        )
        samples = np.stack([noise() for _ in range(200)])
        self.assertLessEqual(float(np.abs(samples[:, :6]).max()), 0.5)
        self.assertGreater(float(samples[:, -1].max()), 0.75)
        self.assertLessEqual(float(np.abs(samples[:, -1]).max()), 1.0)

    def test_nstep_replay_buffer_returns_and_timeout(self):
        obs_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        buf = NStepReplayBuffer(
            buffer_size=32,
            observation_space=obs_space,
            action_space=act_space,
            device="cpu",
            n_step=3,
            gamma=0.9,
            handle_timeout_termination=True,
        )

        for i, rew in enumerate([1.0, 2.0, 3.0, 4.0]):
            done = i == 3
            buf.add(
                np.full((1, 4), float(i), dtype=np.float32),
                np.full((1, 4), float(i + 1), dtype=np.float32),
                np.zeros((1, 2), dtype=np.float32),
                np.array([rew], dtype=np.float32),
                np.array([done], dtype=np.float32),
                [{"TimeLimit.truncated": done}],
            )

        samples = buf._get_samples(np.array([0, 1, 2, 3]))
        expected_rewards = [
            1.0 + 0.9 * 2.0 + 0.81 * 3.0,
            2.0 + 0.9 * 3.0 + 0.81 * 4.0,
            3.0 + 0.9 * 4.0,
            4.0,
        ]
        np.testing.assert_allclose(samples.rewards.numpy().ravel(), expected_rewards, atol=1e-5)
        np.testing.assert_allclose(samples.discounts.numpy().ravel(), [0.9**3, 0.9**3, 0.9**2, 0.9], atol=1e-5)
        np.testing.assert_allclose(samples.dones.numpy().ravel(), [0.0, 0.0, 0.0, 0.0], atol=1e-6)

        for i, rew in enumerate([5.0, 6.0]):
            done = i == 1
            buf.add(
                np.full((1, 4), float(10 + i), dtype=np.float32),
                np.full((1, 4), float(11 + i), dtype=np.float32),
                np.zeros((1, 2), dtype=np.float32),
                np.array([rew], dtype=np.float32),
                np.array([done], dtype=np.float32),
                [{"TimeLimit.truncated": False}],
            )

        term_samples = buf._get_samples(np.array([4, 5]))
        np.testing.assert_allclose(term_samples.rewards.numpy().ravel(), [5.0 + 0.9 * 6.0, 6.0], atol=1e-5)
        np.testing.assert_allclose(term_samples.dones.numpy().ravel(), [1.0, 1.0], atol=1e-6)

    def test_oc_td3_setup_warmup_and_action_l2_updates(self):
        env = _DummyFridgeEnv(horizon=10)
        model = ObjectCentricResidualTD3(
            "MlpPolicy",
            env,
            residual_scale=0.15,
            actor_lr=1e-4,
            critic_lr=1e-3,
            l2_reg=1.0,
            critic_warmup_steps=4,
            n_step=3,
            offline_fraction=0.3,
            learning_starts=10,
            batch_size=8,
            buffer_size=200,
            train_freq=(1, "step"),
            gradient_steps=1,
            policy_delay=2,
            seed=0,
            device="cpu",
        )

        self.assertEqual(model.actor.mu[0].out_features, 512)
        self.assertEqual(model.critic.q_networks[0][0].out_features, 1024)
        self.assertEqual(model.actor.optimizer.defaults["weight_decay"], 0.0)
        self.assertEqual(model.critic.optimizer.defaults["weight_decay"], 0.0)

        act, buf_act = model._sample_action(learning_starts=10)
        np.testing.assert_array_equal(act, np.zeros((1, 6), dtype=np.float32))
        np.testing.assert_array_equal(buf_act, np.zeros((1, 6), dtype=np.float32))

        actor_before = [p.detach().clone() for p in model.actor.parameters()]
        target_before = [p.detach().clone() for p in model.actor_target.parameters()]
        model.learn(total_timesteps=22)

        self.assertGreater(model.offline_buffer.size(), 0)
        self.assertGreater(model._n_updates, 4)
        self.assertTrue(
            any(not torch.allclose(b, a) for b, a in zip(actor_before, model.actor.parameters())),
            "Actor parameters did not update after critic warmup",
        )
        self.assertTrue(
            any(not torch.allclose(b, a) for b, a in zip(target_before, model.actor_target.parameters())),
            "Actor target parameters did not polyak-update after critic warmup",
        )

        with torch.no_grad():
            acts = model.actor(torch.randn(64, 43)).numpy()
        self.assertTrue(np.all(np.isfinite(acts)))
        self.assertLessEqual(float(np.max(np.abs(acts))), 1.0 + 1e-6)
        self.assertGreater(float(acts.std()), 0.0)

    def test_residual_slice_matches_lerobot_eef_layout(self):
        from lerobot.sim.integrations.robocasa import convert_action

        base = np.zeros(12, dtype=np.float32)
        residual = np.array([0.1, 0.2, 0.3, -0.1, -0.2, -0.3], dtype=np.float32)
        out = compose_action(base, residual, scale=1.0, low=-np.ones(12), high=np.ones(12))
        converted = convert_action(out)

        np.testing.assert_allclose(converted["action.end_effector_position"], residual[:3])
        np.testing.assert_allclose(converted["action.end_effector_rotation"], residual[3:])
        np.testing.assert_allclose(converted["action.base_motion"], 0.0)
        np.testing.assert_allclose(converted["action.control_mode"], 0.0)
        np.testing.assert_allclose(converted["action.gripper_close"], 0.0)
        self.assertEqual(BASE_ARM_SLICE, slice(16 + 5, 16 + 11))

    def test_pose_fault_confidence_is_error_calibrated_plus_silent_and_noisy(self):
        clean = np.array(
            [[0.2, -0.1, 0.3, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            dtype=np.float32,
        )

        for mode in POSE_FAULT_MODES:
            for conf_mode in POSE_CONF_MODES:
                inj = PoseFaultInjector(
                    mode, severity=1.0, fault_prob=1.0, freeze_after=1, confidence_mode=conf_mode, seed=123
                )
                out, conf = inj(clean)
                self.assertEqual(out.shape, clean.shape)
                self.assertTrue(np.isfinite(out).all())
                self.assertGreaterEqual(conf, 0.0)
                self.assertLessEqual(conf, 1.0)
                np.testing.assert_array_equal(out[1], np.zeros(7, dtype=np.float32))

        # Freeze: confidence stays 1.0 while pose hasn't moved, then drops once true pose drifts
        freeze = PoseFaultInjector("freeze", freeze_after=1, confidence_mode="calibrated", seed=0)
        _, c_clean = freeze(clean)
        _, c_same = freeze(clean)
        drifted = clean.copy()
        drifted[0, 0] += 0.15
        _, c_drifted = freeze(drifted)
        self.assertAlmostEqual(c_clean, 1.0, places=5)
        self.assertAlmostEqual(c_same, 1.0, places=5)
        self.assertLess(c_drifted, 0.1)

        # Silent mode: corrupted wrong_object pose bypasses the confidence gate (Appendix A.11)
        silent_obs = ObjectCentricFridgeObservation(
            augment=False,
            use_confidence_gate=True,
            confidence_threshold=0.5,
            pose_fault_injector=PoseFaultInjector("wrong_object", confidence_mode="silent", seed=7),
        )
        silent_obs._raw_door_poses = lambda _env: clean.copy()
        obs_silent = silent_obs(None)
        self.assertGreater(silent_obs.last_confidence, 0.9)
        self.assertFalse(silent_obs.last_dropped)
        self.assertGreater(float(np.linalg.norm(obs_silent)), 0.0)

        # Calibrated mode: same wrong_object pose is caught and zeroed by the confidence gate
        gated_obs = ObjectCentricFridgeObservation(
            augment=False,
            use_confidence_gate=True,
            confidence_threshold=0.5,
            pose_fault_injector=PoseFaultInjector("wrong_object", confidence_mode="calibrated", seed=7),
        )
        gated_obs._raw_door_poses = lambda _env: clean.copy()
        obs_gated = gated_obs(None)
        self.assertLess(gated_obs.last_confidence, 0.5)
        self.assertTrue(gated_obs.last_dropped)
        np.testing.assert_array_equal(obs_gated, np.zeros(14, dtype=np.float32))

        # Noisy mode: produces variance across repeated samples on the same biased pose
        noisy = PoseFaultInjector("bias", severity=0.25, confidence_mode="noisy", confidence_noise=0.15, seed=5)
        confs = [noisy(clean)[1] for _ in range(50)]
        self.assertGreater(float(np.std(confs)), 0.05)

    def test_staged_reward_potential_based_blocks_oscillation_hacking(self):
        r_pot = StagedCloseFridgeReward(action_weight=0.0, potential_based=True, gamma=0.99)
        self.assertFalse(r_pot.requires_fixed_horizon)
        r_pot.initial_openness = 1.0
        r_pot.previous_openness = 0.5

        rewards = []
        for _ in range(4):
            r_pot.openness = lambda _env: 0.3
            rew_close, _ = r_pot.step(None, success=False, correction=np.zeros(6))
            r_pot.openness = lambda _env: 0.5
            rew_reopen, _ = r_pot.step(None, success=False, correction=np.zeros(6))
            self.assertGreater(rew_close, 0.0)
            self.assertLess(rew_reopen, 0.0)
            rewards.extend([rew_close, rew_reopen])

        undiscounted_return = sum(rewards)
        discounted_return = sum((0.99**t) * r for t, r in enumerate(rewards))
        self.assertLessEqual(undiscounted_return, 0.0)
        self.assertLessEqual(discounted_return, 0.0)

        r_pot.previous_openness = 0.1
        r_pot.openness = lambda _env: 0.1
        hover_rew, _ = r_pot.step(None, success=False, correction=np.zeros(6))
        self.assertLessEqual(hover_rew, 0.0)

        r_pot.openness = lambda _env: 0.0
        close_rew, _ = r_pot.step(None, success=True, correction=np.zeros(6))
        self.assertGreater(close_rew, 0.3)

    def test_staged_reward_rescaled_action_penalty_preserves_signal(self):
        effective_w = (0.001 / (0.15**2)) * (1.0 / 15.0)
        gamma = 0.99
        r_pot = StagedCloseFridgeReward(action_weight=effective_w, potential_based=True, gamma=gamma)
        r_pot.initial_openness = 1.0
        r_pot.previous_openness = 1.0

        correction = np.full(6, 0.5 * 0.15, dtype=np.float32)
        discounted_total = 0.0
        for step in range(1, 301):
            cur = 1.0 - step / 300.0
            r_pot.openness = lambda _env, c=cur: c
            rew, _ = r_pot.step(None, success=(step == 300), correction=correction)
            discounted_total += (gamma ** (step - 1)) * rew
        self.assertGreater(discounted_total, 0.0)


if __name__ == "__main__":
    unittest.main()