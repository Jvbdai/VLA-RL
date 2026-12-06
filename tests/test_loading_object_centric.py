"""Shlok's LoadDishwasher additions: staged reward, object-centric observation, perturbation targets.

Kept separate from tests/test_loading_task.py (the team's tests), reusing its fake environment."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
from unittest import mock
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_loading_task as base  # noqa: E402  (module import, so the team's tests are not collected twice)
from vla_rl.task_interfaces import loading_state, TaskProgressReward  # noqa: E402

NOT_TOASTER = NS(_toaster=False)  # PerturbationWrapper reads self._toaster


class StagedLoadingRewardTests(unittest.TestCase):
    """Rack 0.5 m below dish0, as measured on training seeds (dishes sit ~0.1 m above it horizontally)."""

    def setup(self, gamma=1.):
        env, k, joints, contacts = base.LoadingTests().setup_env()
        k.sim.data.body_xpos[2] = [1.1, 0., -.5]
        grasped = {'dish0': False, 'dish1': False}
        patcher = mock.patch('vla_rl.task_interfaces.dish_grasped', side_effect=lambda kitchen, name: grasped[name])
        patcher.start()
        self.addCleanup(patcher.stop)
        reward = TaskProgressReward('LoadDishwasher', loading_reward='staged', gamma=gamma)
        reward.reset(env)
        return env, k, contacts, grasped, reward

    def test_proxy_penalizes_lift_but_staged_does_not(self):
        env, k, contacts, grasped, staged = self.setup()
        proxy = TaskProgressReward('LoadDishwasher')
        proxy.reset(env)
        grasped['dish0'] = True
        k.sim.data.body_xpos[0, 2] += .10
        proxy_value, _ = proxy.step(env, False, np.zeros(6))
        value, terms = staged.step(env, False, np.zeros(6))
        self.assertLess(proxy_value, -.2)
        self.assertAlmostEqual(terms['progress'], 0.)
        self.assertGreater(terms['stage_progress'], 0.)
        self.assertGreater(value, 0.)
        self.assertGreater(terms['task_error'], terms['train_error'])

    def test_lowering_toward_rack_pays_and_task_error_stays_native(self):
        env, k, contacts, grasped, reward = self.setup()
        grasped['dish0'] = True
        k.sim.data.body_xpos[0, 2] -= .3
        _, terms = reward.step(env, False, np.zeros(6))
        self.assertGreater(terms['progress'], 0.)
        self.assertAlmostEqual(terms['task_error'], loading_state(k)['loading_error'])

    def test_stage_order_and_loading_keeps_potential(self):
        env, k, contacts, grasped, reward = self.setup()
        kitchen = k
        state = lambda: loading_state(kitchen)
        reach = reward.stage_values(kitchen, state())['dish0']
        grasped['dish0'] = True
        grasp = reward.stage_values(kitchen, state())['dish0']
        k.sim.data.body_xpos[0, 2] += .05
        lift = reward.stage_values(kitchen, state())['dish0']
        reward.step(env, False, np.zeros(6))
        grasped['dish0'] = False
        contacts['dish0'] = True
        loaded = reward.stage_values(kitchen, state())['dish0']
        _, terms = reward.step(env, False, np.zeros(6))
        self.assertLess(reach, .1)
        self.assertEqual((grasp, lift, loaded), (.35, .5, .5))
        self.assertAlmostEqual(terms['stage_progress'], 0.)
        self.assertGreater(terms['progress'], 0.)

    def test_shaping_telescopes_and_drop_is_penalized(self):
        env, k, contacts, grasped, reward = self.setup()
        start = k.sim.data.body_xpos[0].copy()
        total = 0.
        grasped['dish0'] = True
        k.sim.data.body_xpos[0, 2] += .05
        total += reward.step(env, False, np.zeros(6))[1]['stage_progress']
        grasped['dish0'] = False
        k.sim.data.body_xpos[0] = start
        _, terms = reward.step(env, False, np.zeros(6))
        total += terms['stage_progress']
        self.assertLess(terms['stage_progress'], 0.)
        self.assertAlmostEqual(total, 0.)

    def test_staged_reward_is_loading_only_and_proxy_unchanged(self):
        with self.assertRaises(ValueError):
            TaskProgressReward('SlideDishwasherRack', loading_reward='staged')
        with self.assertRaises(ValueError):
            TaskProgressReward('LoadDishwasher', loading_reward='bogus')
        from vla_rl.rewards import make_reward
        with self.assertRaises(ValueError):
            make_reward('CloseFridge', loading_reward='staged')
        env, k, joints, contacts = base.LoadingTests().setup_env()
        proxy = make_reward('LoadDishwasher')
        proxy.reset(env)
        _, terms = proxy.step(env, False, np.zeros(6))
        self.assertNotIn('stage_progress', terms)
        self.assertNotIn('train_error', terms)


class DishwasherObjectCentricTests(unittest.TestCase):
    """Kim et al. 6-DoF object-centric interface for LoadDishwasher (4 slots x 7)."""

    def setUp(self):
        self.env, self.k, _, _ = base.LoadingTests.setup_env(None)

    def test_slots_are_cup_bowl_rack_door_in_hand_frame(self):
        from vla_rl.object_centric_td3 import ObjectCentricDishwasherObservation
        obs = ObjectCentricDishwasherObservation()
        flat = obs(self.env)
        self.assertEqual(flat.shape, (28,))
        self.assertEqual(obs.size, 28)
        poses = flat.reshape(4, 7)
        np.testing.assert_allclose(poses[0], [1, 0, 0, 1, 0, 0, 0], atol=1e-6)  # dish0 (cup)
        np.testing.assert_allclose(poses[1], [0, 1, 0, 1, 0, 0, 0], atol=1e-6)  # dish1 (bowl)
        np.testing.assert_allclose(poses[2:], [[0, 0, 0, 1, 0, 0, 0]] * 2, atol=1e-6)  # rack, door
        # Moving the hand shifts every relative position by the same amount.
        self.k.sim.data.site_xpos[0] = [.5, 0, 0]
        np.testing.assert_allclose(obs(self.env).reshape(4, 7)[0, :3], [.5, 0, 0], atol=1e-6)

    def test_augmentation_faults_and_gate_cover_all_four_slots(self):
        from vla_rl.object_centric_td3 import ObjectCentricDishwasherObservation, PoseFaultInjector
        noisy = ObjectCentricDishwasherObservation(augment=True, dropout_prob=0.0, seed=0)
        out = noisy(self.env).reshape(4, 7)
        self.assertTrue(np.all(np.abs(out[:, :3] - [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]]) <= .005 + 1e-6))
        np.testing.assert_allclose(np.linalg.norm(out[:, 3:], axis=1), 1, atol=1e-5)
        dropped = ObjectCentricDishwasherObservation(augment=True, dropout_prob=1.0, seed=0)
        np.testing.assert_array_equal(dropped(self.env), np.zeros(28, np.float32))

        faulty = PoseFaultInjector("wrong_object", confidence_mode="calibrated", seed=0)
        gated = ObjectCentricDishwasherObservation(use_confidence_gate=True, confidence_threshold=.5,
                                                   pose_fault_injector=faulty)
        np.testing.assert_array_equal(gated(self.env), np.zeros(28, np.float32))
        self.assertTrue(gated.last_dropped)
        self.assertGreater(gated.last_pos_error_m, 0.)

        silent = ObjectCentricDishwasherObservation(
            use_confidence_gate=True, confidence_threshold=.5,
            pose_fault_injector=PoseFaultInjector("wrong_object", confidence_mode="silent", seed=0))
        self.assertFalse(np.array_equal(silent(self.env), np.zeros(28, np.float32)))
        self.assertFalse(silent.last_dropped)

    def test_mode_factory_rejects_wrong_task(self):
        from vla_rl.task_interfaces import task_observation
        self.assertEqual(task_observation('LoadDishwasher', 'dishwasher_object_centric').size, 28)
        with self.assertRaises(ValueError):
            task_observation('CloseFridge', 'dishwasher_object_centric')
        with self.assertRaises(ValueError):
            task_observation('LoadDishwasher', 'fridge_object_centric')


class DishwasherPerturbationTargetTests(unittest.TestCase):
    def kitchen(self, with_fridge=False):
        geoms = {"dw_body": 1, "cup": 2, "bowl": 3, "finger": 4, "door": 5, "floor": 9}
        model = NS(geom_name2id=geoms.__getitem__, joint_names=["dw_door_joint", "dw_rack1_joint", "other"],
                   joint_name2id={"dw_door_joint": 0, "dw_rack1_joint": 1, "other": 2}.__getitem__,
                   jnt_dofadr=np.array([7, 8, 3]))
        k = NS(sim=NS(model=model),
               dishwasher=NS(contact_geoms=["dw_body"], _joint_names={"door": "dw_door_joint", "rack": "dw_rack1_joint"}),
               objects={"dish0": NS(contact_geoms=["cup"]), "dish1": NS(contact_geoms=["bowl"]),
                        "distractor": NS(contact_geoms=["floor"])},
               robots=[NS(gripper={"right": NS(contact_geoms=["finger"])})])
        if with_fridge:
            k.fxtr = NS(contact_geoms=["door"], _fridge_door_joint_names=["other"])
        return k

    def test_dishwasher_targets_door_rack_dishes_and_gripper_only(self):
        from vla_rl.perturbations import PerturbationWrapper
        k = self.kitchen()
        self.assertEqual(PerturbationWrapper._fixture_dof_indices(NOT_TOASTER, k), [7, 8])
        self.assertEqual(PerturbationWrapper._contact_geom_indices(NOT_TOASTER, k), [1, 2, 3, 4])

    def test_fridge_targets_unchanged_when_objects_present(self):
        from vla_rl.perturbations import PerturbationWrapper
        k = self.kitchen(with_fridge=True)
        self.assertEqual(PerturbationWrapper._fixture_dof_indices(NOT_TOASTER, k), [3])
        self.assertEqual(PerturbationWrapper._contact_geom_indices(NOT_TOASTER, k), [4, 5])


class LoadingDiagnosticsDefaultTests(unittest.TestCase):
    def test_team_default_diagnostics_are_unchanged(self):
        from vla_rl.task_interfaces import task_diagnostics
        env, k, _, _ = base.LoadingTests().setup_env()
        for mode in (None, "task_ground_truth"):
            self.assertEqual(task_diagnostics("LoadDishwasher", mode)(env), loading_state(k))
