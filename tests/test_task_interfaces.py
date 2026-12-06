from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vla_rl.task_interfaces import (
    rack_state,
    scrubbing_state,
    TaskProgressReward,
    RackObservation,
    ScrubbingObservation,
)


class TaskInterfaceTests(unittest.TestCase):
    def fixture(self):
        positions = np.array([[0.2, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=float)
        data = NS(
            body_xpos=positions,
            body_xmat=np.tile(np.eye(3).ravel(), (2, 1)),
            site_xpos=np.zeros((1, 3)),
            site_xmat=np.eye(3).reshape(1, 9),
            get_joint_qvel=lambda n: 0.1,
        )
        return NS(
            sim=NS(data=data, model=NS(joint_name2id=lambda n: 0, jnt_bodyid=[0])),
            obj_body_id={"sponge": 0, "cutting_board": 1},
            robots=[NS(eef_site_id={"right": 0})],
        )

    def env(self, kitchen):
        return NS(unwrapped=NS(_env=NS(env=kitchen)))

    def test_rack_direction_changes_error_and_observation(self):
        k = self.fixture()
        values = {"rack": 0.2, "door": 1.0}
        k.dishwasher = NS(
            _joint_names={"rack": "rack", "door": "door"},
            get_joint_state=lambda *a: values,
        )
        k.should_pull = True
        self.assertAlmostEqual(rack_state(k)["rack_remaining_fraction"], 0.8)
        reward = TaskProgressReward("SlideDishwasherRack")
        reward.reset(self.env(k))
        values["rack"] = 0.4
        self.assertAlmostEqual(reward.step(self.env(k), False, np.zeros(6))[0], 1.0)
        k.should_pull = False
        self.assertAlmostEqual(rack_state(k)["rack_remaining_fraction"], 0.4)
        self.assertEqual(RackObservation()(self.env(k)).shape, (16,))

    def test_scrubbing_staged_error_and_zero_error_is_not_success(self):
        k = self.fixture()
        grasped = False
        far = False
        contact = False
        k.board_contact_timer = 0
        k.board_contact_positions = []
        k.check_sponge_grasped = lambda: grasped
        k.check_gripper_far_from_sponge = lambda: far
        k.check_sponge_board_contact = lambda: contact
        env = self.env(k)

        obs = ScrubbingObservation()(env)
        self.assertEqual(obs.shape, (35,))
        self.assertTrue(np.isfinite(obs).all())

        e0 = scrubbing_state(k)["scrubbing_error"]

        grasped = True
        e1 = scrubbing_state(k)["scrubbing_error"]
        self.assertLess(e1, e0)

        k.sim.data.body_xpos[0] = np.array([0.5, 0.0, 0.0])
        contact = True
        k.board_contact_timer = 5
        k.board_contact_positions = [np.array([0.0, 0.0]), np.array([0.12, 0.0])]
        e2 = scrubbing_state(k)["scrubbing_error"]
        self.assertLess(e2, e1)

        grasped = False
        far = True
        self.assertEqual(scrubbing_state(k)["scrubbing_error"], 0.0)
        reward = TaskProgressReward("ScrubCuttingBoard")
        reward.reset(env)
        _, terms = reward.step(env, False, np.zeros(6))
        self.assertEqual(terms["success_bonus"], 0.0)
        _, terms_win = reward.step(env, True, np.zeros(6))
        self.assertEqual(terms_win["success_bonus"], 10.0)
        _, terms_win2 = reward.step(env, True, np.zeros(6))
        self.assertEqual(terms_win2["success_bonus"], 0.0)

        k.sim.data.body_xpos[0] = np.array([np.nan, 0.0, 0.0])
        with self.assertRaises(ValueError):
            scrubbing_state(k)