"""SlideDishwasherRack object-centric interface and perturbation targets."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

NOT_TOASTER = NS(_toaster=False)  # PerturbationWrapper reads self._toaster


def rack_env():
    """Hand at the origin; rack body 0.3 m ahead (x), door body 0.2 m below (z)."""
    body_xpos = np.zeros((5, 3))
    body_xpos[3] = [.3, 0, 0]
    body_xpos[4] = [0, 0, -.2]
    data = NS(site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).reshape(1, 9),
              body_xpos=body_xpos, body_xmat=np.tile(np.eye(3).ravel(), (5, 1)))
    model = NS(joint_name2id={"rack_j": 0, "door_j": 1}.__getitem__, jnt_bodyid=[3, 4])
    kitchen = NS(sim=NS(model=model, data=data), robots=[NS(eef_site_id={"right": 0})],
                 dishwasher=NS(_joint_names={"rack": "rack_j", "door": "door_j"}))
    return NS(unwrapped=NS(_env=NS(env=kitchen))), kitchen


class RackObjectCentricTests(unittest.TestCase):
    def test_slots_are_rack_then_door_in_hand_frame(self):
        from vla_rl.object_centric_td3 import ObjectCentricRackObservation
        env, kitchen = rack_env()
        obs = ObjectCentricRackObservation()
        flat = obs(env)
        self.assertEqual(flat.shape, (14,))
        self.assertEqual(obs.size, 14)
        poses = flat.reshape(2, 7)
        np.testing.assert_allclose(poses[0], [.3, 0, 0, 1, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(poses[1], [0, 0, -.2, 1, 0, 0, 0], atol=1e-6)
        # Pushing the rack in moves its slot; the hand moving shifts both slots equally.
        kitchen.sim.data.body_xpos[3] = [.5, 0, 0]
        kitchen.sim.data.site_xpos[0] = [.1, 0, 0]
        poses = obs(env).reshape(2, 7)
        np.testing.assert_allclose(poses[:, :3], [[.4, 0, 0], [-.1, 0, -.2]], atol=1e-6)

    def test_augmentation_faults_and_gate(self):
        from vla_rl.object_centric_td3 import ObjectCentricRackObservation, PoseFaultInjector
        env, _ = rack_env()
        dropped = ObjectCentricRackObservation(augment=True, dropout_prob=1.0, seed=0)
        np.testing.assert_array_equal(dropped(env), np.zeros(14, np.float32))
        gated = ObjectCentricRackObservation(
            use_confidence_gate=True, confidence_threshold=.5,
            pose_fault_injector=PoseFaultInjector("wrong_object", confidence_mode="calibrated", seed=0))
        np.testing.assert_array_equal(gated(env), np.zeros(14, np.float32))
        self.assertTrue(gated.last_dropped)
        silent = ObjectCentricRackObservation(
            use_confidence_gate=True, confidence_threshold=.5,
            pose_fault_injector=PoseFaultInjector("wrong_object", confidence_mode="silent", seed=0))
        self.assertFalse(np.array_equal(silent(env), np.zeros(14, np.float32)))
        self.assertFalse(silent.last_dropped)

    def test_mode_factory_and_perturbable(self):
        from vla_rl.task_interfaces import OBJECT_CENTRIC_MODES, PERTURBABLE_TASKS, TASK_HORIZONS, task_observation
        self.assertEqual(task_observation("SlideDishwasherRack", "rack_object_centric").size, 14)
        self.assertEqual(OBJECT_CENTRIC_MODES["rack_object_centric"], ("SlideDishwasherRack",))
        self.assertIn("SlideDishwasherRack", PERTURBABLE_TASKS)
        self.assertEqual(TASK_HORIZONS["SlideDishwasherRack"], 450)
        with self.assertRaises(ValueError):
            task_observation("LoadDishwasher", "rack_object_centric")
        with self.assertRaises(ValueError):
            task_observation("SlideDishwasherRack", "dishwasher_object_centric")


class RackPerturbationTargetTests(unittest.TestCase):
    def test_rack_targets_door_rack_dishwasher_and_gripper_only(self):
        from vla_rl.perturbations import PerturbationWrapper
        geoms = {"dw_body": 1, "finger": 4, "floor": 9}
        model = NS(geom_name2id=geoms.__getitem__, joint_names=["dw_door_joint", "dw_rack1_joint", "other"],
                   joint_name2id={"dw_door_joint": 0, "dw_rack1_joint": 1, "other": 2}.__getitem__,
                   jnt_dofadr=np.array([7, 8, 3]))
        # The rack task has no dish objects and no `fxtr`.
        k = NS(sim=NS(model=model),
               dishwasher=NS(contact_geoms=["dw_body"], _joint_names={"door": "dw_door_joint", "rack": "dw_rack1_joint"}),
               objects={"distractor": NS(contact_geoms=["floor"])},
               robots=[NS(gripper={"right": NS(contact_geoms=["finger"])})])
        self.assertEqual(PerturbationWrapper._fixture_dof_indices(NOT_TOASTER, k), [7, 8])
        self.assertEqual(PerturbationWrapper._contact_geom_indices(NOT_TOASTER, k), [1, 4])


if __name__ == "__main__":
    unittest.main()
