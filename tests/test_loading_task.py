from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vla_rl.task_interfaces import loading_state, LoadingObservation, TaskProgressReward, TASK_HORIZONS


class LoadingTests(unittest.TestCase):
    def setup_env(self):
        positions = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 0.], [0., 0., 0.]])
        data = NS(body_xpos=positions, body_xmat=np.tile(np.eye(3).ravel(), (4, 1)),
                  site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).reshape(1, 9),
                  get_joint_qvel=lambda name: .1)
        joints = {'rack': 1., 'door': 1.}
        contacts = {'dish0': False, 'dish1': False}
        k = NS(sim=NS(data=data, model=NS(joint_name2id=lambda name: {'rack': 0, 'door': 1}[name],
                                         jnt_bodyid=[2, 3])), obj_body_id={'dish0': 0, 'dish1': 1},
               robots=[NS(eef_site_id={'right': 0})],
               dishwasher=NS(_joint_names={'rack': 'rack', 'door': 'door'},
                             get_joint_state=lambda *args: joints,
                             check_rack_contact=lambda env, name: contacts[name]))
        return NS(unwrapped=NS(_env=NS(env=k))), k, joints, contacts

    def test_loading_schema_and_native_horizon(self):
        env, k, joints, contacts = self.setup_env()
        obs = LoadingObservation()(env)
        self.assertEqual(obs.shape, (56,))
        self.assertTrue(np.isfinite(obs).all())
        self.assertEqual(TASK_HORIZONS['LoadDishwasher'], 1800)
        k.sim.data.body_xpos[0, 0] += .2
        self.assertFalse(np.array_equal(obs, LoadingObservation()(env)))

    def test_signed_shaping_reverses_and_uses_executed_correction_cost(self):
        env, k, joints, contacts = self.setup_env()
        reward = TaskProgressReward('LoadDishwasher')
        reward.reset(env)
        k.sim.data.body_xpos[0, 0] = .5
        forward, _ = reward.step(env, False, np.zeros(6))
        k.sim.data.body_xpos[0, 0] = 1.
        backward, _ = reward.step(env, False, np.zeros(6))
        self.assertGreater(forward, 0)
        self.assertAlmostEqual(forward + backward, 0)
        value, _ = reward.step(env, False, np.ones(6) * .1)
        self.assertAlmostEqual(value, -.05 * .06)

    def test_contact_and_closed_door_do_not_override_success(self):
        env, k, joints, contacts = self.setup_env()
        contacts.update(dish0=True, dish1=True)
        self.assertGreater(loading_state(k)['loading_error'], 0)
        joints['door'] = 0.
        self.assertEqual(loading_state(k)['loading_error'], 0.)
        reward = TaskProgressReward('LoadDishwasher')
        reward.reset(env)
        self.assertEqual(reward.step(env, False, np.zeros(6))[1]['success_bonus'], 0.)
        self.assertEqual(reward.step(env, True, np.zeros(6))[1]['success_bonus'], 10.)

    def test_nonfinite_loading_state_rejected(self):
        env, k, joints, contacts = self.setup_env()
        k.sim.data.body_xpos[0, 0] = np.nan
        with self.assertRaises(ValueError): LoadingObservation()(env)
