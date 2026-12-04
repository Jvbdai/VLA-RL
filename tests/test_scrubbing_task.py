from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vla_rl.scrubbing import (
    SCRUB_PICKUP_DENSE_REWARD, SCRUB_PICKUP_REWARD, SCRUB_PICKUP_REWARD_V1,
    SCRUB_PICKUP_STAGED_REWARD, SCRUB_PICKUP_STAGED_REWARD_V1,
    SCRUB_REWARD, SCRUB_SCHEMA, ScrubbingObservation,
    ScrubbingPickupDenseReward, ScrubbingPickupReward, ScrubbingPickupStagedReward,
    ScrubbingReward, make_pickup_reward, scrubbing_state, validate_contract,
)
from vla_rl.diagnostics import EpisodeDiagnostics


class ScrubbingTests(unittest.TestCase):
    def setUp(self):
        self.state = dict(sponge_grasped=False, sponge_board_contact=False, native_contact_count=0,
            contact_spread_m=0., gripper_separated=True, hand_sponge_distance_m=.3,
            sponge_board_origin_distance_m=.3, scrub_complete=False)
        data = NS(body_xpos=np.array([[.3, 0., 0.], [.6, 0., 0.]]),
                  body_xmat=np.tile(np.eye(3).ravel(), (2, 1)), site_xpos=np.zeros((1, 3)),
                  site_xmat=np.eye(3).reshape(1, 9))
        self.k = NS(sim=NS(data=data), obj_body_id={'sponge': 0, 'cutting_board': 1},
                    robots=[NS(eef_site_id={'right': 0})])
        self.env = NS(unwrapped=NS(_env=NS(env=self.k)))

    def test_observation_shape_and_nonfinite(self):
        with patch('vla_rl.scrubbing.scrubbing_state', return_value=self.state):
            self.assertEqual(ScrubbingObservation()(self.env).shape, (32,))
            self.k.sim.data.body_xpos[0, 0] = np.nan
            with self.assertRaises(ValueError): ScrubbingObservation()(self.env)

    def test_reward_cycle_stationary_cost_bonus_and_reset(self):
        with patch('vla_rl.scrubbing.scrubbing_state', return_value=self.state):
            reward = ScrubbingReward(.1)
            reward.reset(self.env)
            self.state['hand_sponge_distance_m'] = .1
            forward, _ = reward.step(self.env, False, np.zeros(6))
            self.assertGreater(forward, 0)
            self.state['hand_sponge_distance_m'] = .3
            backward, _ = reward.step(self.env, False, np.zeros(6))
            self.assertAlmostEqual(forward + backward, 0)
            self.assertAlmostEqual(reward.step(self.env, False, np.ones(6))[0], -.6)
            self.assertEqual(reward.step(self.env, True, np.zeros(6))[1]['success_bonus'], 10)
            self.assertEqual(reward.step(self.env, True, np.zeros(6))[1]['success_bonus'], 0)
            reward.reset(self.env)
            self.assertEqual(reward.step(self.env, True, np.zeros(6))[1]['success_bonus'], 10)

    def test_pickup_requires_sustained_grasp_and_lift(self):
        self.state["sponge_height_m"] = 0.6
        self.k.sim.data.body_xpos[0, 2] = 0.6
        reward = ScrubbingPickupReward()
        correction = np.zeros(7)
        with patch("vla_rl.scrubbing.scrubbing_state", return_value=self.state):
            reward.reset(self.env)

            self.state["sponge_grasped"] = True
            for _ in range(10):
                _, terms = reward.step(self.env, True, correction)
                self.assertFalse(terms["pickup_success"])

            self.state.update(sponge_grasped=False, sponge_height_m=0.64)
            for _ in range(10):
                _, terms = reward.step(self.env, False, correction)
                self.assertFalse(terms["pickup_success"])

            self.state["sponge_grasped"] = True
            for _ in range(9):
                _, terms = reward.step(self.env, False, correction)
                self.assertFalse(terms["pickup_success"])
            self.assertEqual(terms["consecutive_pickup_steps"], 9)

            self.state["sponge_height_m"] = 0.6
            _, terms = reward.step(self.env, False, correction)
            self.assertEqual(terms["consecutive_pickup_steps"], 0)

            self.state["sponge_height_m"] = 0.63
            for _ in range(9):
                _, terms = reward.step(self.env, False, correction)
                self.assertFalse(terms["pickup_success"])
            _, terms = reward.step(self.env, False, correction)
            self.assertTrue(terms["pickup_success"])
            self.assertEqual(terms["success_bonus"], 1.0)
            _, terms = reward.step(self.env, False, correction)
            self.assertEqual(terms["success_bonus"], 0.0)

    def test_stable_grasp_bonus_pays_once_before_lift(self):
        self.state["sponge_height_m"] = 0.0
        reward = ScrubbingPickupReward()
        legacy = ScrubbingPickupReward(version=SCRUB_PICKUP_REWARD_V1)
        correction = np.zeros(7)
        with patch("vla_rl.scrubbing.scrubbing_state", return_value=self.state):
            reward.reset(self.env)
            legacy.reset(self.env)
            self.state["hand_sponge_distance_m"] = 0.1
            value, _ = reward.step(self.env, False, correction)
            self.assertGreater(value, 0.0)

            self.state["sponge_grasped"] = True
            for _ in range(4):
                value, terms = reward.step(self.env, False, correction)
                self.assertFalse(terms["stable_grasp"])
                self.assertEqual(value, 0.0)
                legacy.step(self.env, False, correction)
            value, terms = reward.step(self.env, False, correction)
            _, legacy_terms = legacy.step(self.env, False, correction)
            self.assertTrue(terms["stable_grasp"])
            self.assertFalse(terms["pickup_success"])
            self.assertAlmostEqual(value, 0.2)
            self.assertEqual(legacy_terms["stable_grasp_bonus"], 0.0)
            self.assertEqual(reward.step(self.env, False, correction)[0], 0.0)

            self.state["sponge_height_m"] = 0.015
            value, _ = reward.step(self.env, False, correction)
            self.assertAlmostEqual(value, 0.15)
            self.state["sponge_grasped"] = False
            value, terms = reward.step(self.env, False, correction)
            self.assertAlmostEqual(value, -0.15)
            self.assertEqual(terms["consecutive_grasp_steps"], 0)

            self.state.update(sponge_grasped=True, sponge_height_m=0.0)
            for _ in range(5):
                _, terms = reward.step(self.env, False, correction)
                self.assertEqual(terms["stable_grasp_bonus"], 0.0)
            self.assertTrue(terms["stable_grasp"])

            reward.reset(self.env)
            for _ in range(5):
                _, terms = reward.step(self.env, False, correction)
            self.assertAlmostEqual(terms["stable_grasp_bonus"], 0.2)

    def test_dense_pickup_stages_latch_and_record_failures(self):
        self.state["sponge_height_m"] = 0.0
        reward = ScrubbingPickupDenseReward()
        correction = np.zeros(7)
        with patch("vla_rl.scrubbing.scrubbing_state", return_value=self.state):
            reward.reset(self.env)
            far, _ = reward.step(self.env, False, correction)
            self.state["hand_sponge_distance_m"] = 0.05
            reach, _ = reward.step(self.env, False, correction)
            self.state["sponge_grasped"] = True
            grasp, _ = reward.step(self.env, False, correction)
            self.state["sponge_height_m"] = 0.015
            partial_lift, _ = reward.step(self.env, False, correction)
            self.state["sponge_height_m"] = 0.04
            lift, _ = reward.step(self.env, False, correction)
            reward.step(self.env, False, correction)
            self.assertLess(far, reach)
            self.assertLess(reach, grasp)
            self.assertLess(grasp, partial_lift)
            self.assertLess(partial_lift, lift)

            self.state.update(sponge_grasped=False, sponge_height_m=0.07)
            for _ in range(2):
                drop, terms = reward.step(self.env, False, correction)
            self.assertAlmostEqual(drop, reach)
            self.assertFalse(terms["pickup_success"])
            self.assertEqual(terms["pickup_diagnostics"], dict(
                max_grasped_lift_m=0.04, longest_verified_hold_steps=2, grasp_loss_events=1,
            ))

            self.state.update(sponge_grasped=True, sponge_height_m=0.03)
            for _ in range(9):
                _, terms = reward.step(self.env, False, correction)
                self.assertFalse(terms["pickup_success"])
            completed, terms = reward.step(self.env, False, correction)
            self.assertGreater(completed, lift)
            self.assertEqual(completed, 1.0)
            self.assertTrue(terms["pickup_success"])
            self.assertEqual(terms["success_bonus"], 0.0)
            self.state.update(sponge_grasped=False, sponge_height_m=0.0)
            maintained, terms = reward.step(self.env, False, correction)
            self.assertEqual(maintained, completed)
            self.assertTrue(terms["pickup_success"])
            self.assertEqual(terms["consecutive_pickup_steps"], 0)
            self.assertEqual(terms["pickup_diagnostics"]["grasp_loss_events"], 2)

            reward.reset(self.env)
            _, terms = reward.step(self.env, False, correction)
            self.assertFalse(terms["pickup_success"])
            self.assertEqual(terms["pickup_diagnostics"]["grasp_loss_events"], 0)

    def test_staged_pickup_requires_current_stable_grasp_for_lift_and_clearance(self):
        self.state.update(hand_sponge_distance_m=0.1, sponge_height_m=0.0)
        reward = make_pickup_reward(
            SCRUB_PICKUP_STAGED_REWARD, action_weight=0.1, lift_m=0.03, hold_steps=10,
        )
        self.assertIsInstance(reward, ScrubbingPickupStagedReward)
        legacy_reward = make_pickup_reward(
            SCRUB_PICKUP_STAGED_REWARD_V1, action_weight=0.1, lift_m=0.03, hold_steps=10,
        )
        correction = np.zeros(7)
        counter_contact = NS(check_obj_any_counter_contact=lambda kitchen, name: False)
        with patch("vla_rl.scrubbing.scrubbing_state", return_value=self.state), patch.dict(
            sys.modules, {"robocasa.utils": NS(object_utils=counter_contact)},
        ):
            reward.reset(self.env)
            approach, _ = reward.step(self.env, False, correction)
            self.assertAlmostEqual(approach, 0.05 * (np.exp(-1) + np.exp(-0.10 / 0.35)))
            legacy_reward.reset(self.env)
            legacy_approach, _ = legacy_reward.step(self.env, False, correction)
            self.assertAlmostEqual(legacy_approach, 0.10 * np.exp(-1))
            self.assertGreater(approach, legacy_approach)

            self.state.update(sponge_grasped=True, sponge_height_m=0.015)
            for grasp_steps in range(1, 5):
                value, _ = reward.step(self.env, False, correction)
                self.assertAlmostEqual(value, 0.15 + 0.10 * grasp_steps / 5)
            value, _ = reward.step(self.env, False, correction)
            self.assertAlmostEqual(value, 0.60)

            self.state["sponge_board_contact"] = True
            value, _ = reward.step(self.env, False, correction)
            self.assertAlmostEqual(value, 0.50)
            self.state.update(sponge_grasped=False, sponge_board_contact=False)
            value, terms = reward.step(self.env, False, correction)
            self.assertAlmostEqual(value, approach)
            self.assertEqual(terms["consecutive_grasp_steps"], 0)

            self.state.update(sponge_grasped=True, sponge_height_m=0.03)
            for _ in range(9):
                _, terms = reward.step(self.env, False, correction)
                self.assertFalse(terms["pickup_success"])
            value, terms = reward.step(self.env, False, np.ones(7))
            self.assertTrue(terms["pickup_success"])
            self.assertEqual(value, 1.0)
            self.state["sponge_grasped"] = False
            value, terms = reward.step(self.env, False, np.ones(7))
            self.assertTrue(terms["pickup_success"])
            self.assertEqual(value, 1.0)
            self.assertEqual(terms["residual_cost"], 0.0)

    def test_actor_only_pickup_transfer_preserves_action_contract(self):
        pickup = dict(task="ScrubCuttingBoard", object_schema=SCRUB_SCHEMA,
                      observation_mode="task_ground_truth", training_phase="pickup",
                      reward_version=SCRUB_PICKUP_REWARD, scale=0.15, obj_registries=["lightwheel"],
                      horizon=350, include_gripper=True, gripper_scale=2.0,
                      pickup_lift_m=0.03, pickup_hold_steps=10)
        full = dict(pickup, training_phase="full", horizon=900, reward_version=SCRUB_REWARD)
        validate_contract(pickup, full, actor_only=True)
        dense = dict(pickup, pickup_reward="dense", reward_version=SCRUB_PICKUP_DENSE_REWARD,
                     terminate_on_success=False)
        validate_contract(dense, dense)
        validate_contract(dense, full, actor_only=True)
        staged = dict(dense, pickup_reward="staged", reward_version=SCRUB_PICKUP_STAGED_REWARD)
        validate_contract(staged, staged)
        staged_v1 = dict(staged, reward_version=SCRUB_PICKUP_STAGED_REWARD_V1)
        validate_contract(staged_v1, staged_v1)
        validate_contract(staged_v1, staged, actor_only=True)
        with self.assertRaises(ValueError):
            validate_contract(staged_v1, staged)
        with self.assertRaises(ValueError):
            validate_contract(staged, dict(staged, pickup_reward="dense"))
        with self.assertRaises(ValueError):
            validate_contract(dense, dict(dense, pickup_reward="progress"))
        with self.assertRaises(ValueError):
            validate_contract(dict(dense, horizon=349), dense)
        legacy = dict(pickup, reward_version=SCRUB_PICKUP_REWARD_V1)
        validate_contract(legacy, legacy)
        validate_contract(legacy, pickup, actor_only=True)
        with self.assertRaises(ValueError):
            validate_contract(legacy, pickup)
        with self.assertRaises(ValueError):
            validate_contract(pickup, full)
        with self.assertRaises(ValueError):
            validate_contract(pickup, dict(full, include_gripper=False), actor_only=True)

    def test_read_only_native_boundaries(self):
        k = self.k
        k.sim.model = NS(ngeom=2, geom_bodyid=[0, 1], geom_id2name=lambda i: str(i))
        k.check_contact = lambda *args: True
        k.board_contact_positions = [np.array([0., 0.]), np.array([.1, 0.])]
        k.board_contact_timer = 5
        k._check_success = lambda: k.board_contact_timer >= 5 and np.linalg.norm(np.ptp(k.board_contact_positions, axis=0)) >= .1 and np.linalg.norm(k.sim.data.body_xpos[0]) > .15
        fake = NS(check_obj_grasped=lambda *args: True)
        with patch.dict(sys.modules, {'robocasa.utils': NS(object_utils=fake)}):
            before = np.array(k.board_contact_positions).copy()
            for _ in range(3):
                self.assertTrue(scrubbing_state(k)['native_success'])
                ScrubbingObservation()(self.env)
            np.testing.assert_array_equal(before, k.board_contact_positions)
            self.assertEqual(k.board_contact_timer, 5)
            k.board_contact_timer = 4
            self.assertFalse(scrubbing_state(k)['scrub_complete'])
            k.board_contact_timer = 5
            k.board_contact_positions[-1][0] = .099
            self.assertFalse(scrubbing_state(k)['scrub_complete'])
            k.board_contact_positions[-1][0] = .1
            k.sim.data.body_xpos[0, 0] = .15
            self.assertFalse(scrubbing_state(k)['native_success'])

    def test_diagnostics_and_checkpoint_guard(self):
        d = EpisodeDiagnostics()
        info = dict(diagnostics={'stages': {'grasped': True}}, reward_terms={'progress': 0})
        d.update(info); d.update(info)
        self.assertEqual(d.summary()['first_stage_steps'], {'grasped': 1})
        with self.assertRaises(ValueError): validate_contract({'task': 'CloseFridge'}, {})


if __name__ == '__main__': unittest.main()
