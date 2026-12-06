"""Privileged state and progress shaping for approved non-fridge tasks.

Success is always provided by the simulator, never inferred from these errors.
"""
import numpy as np

TASK_HORIZONS = {"CloseToasterOvenDoor": 450, "LoadDishwasher": 1800, "CloseFridge": 900, "SlideDishwasherRack": 450, "RecycleBottlesByType": 2850}
BOTTLES = ("bottle_plastic1", "bottle_plastic2", "bottle_plastic_middle",
           "bottle_glass1", "bottle_glass2", "bottle_glass_middle", "mystery_middle")


def kitchen_of(env):
    return env.unwrapped._env.env


def rack_state(kitchen):
    names = kitchen.dishwasher._joint_names
    values = kitchen.dishwasher.get_joint_state(kitchen, [names["rack"], names["door"]])
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite dishwasher state")
    target = float(kitchen.should_pull)
    position = float(values[names["rack"]])
    return {"rack_position_fraction": position, "rack_target_fraction": target,
            "rack_remaining_fraction": abs(target - position),
            "dishwasher_door_openness": float(values[names["door"]])}


def sorting_state(kitchen):
    if kitchen.choice not in ("alcohol", "bottled_water"):
        raise ValueError(f"Unknown mystery bottle category: {kitchen.choice}")
    positions = {name: np.asarray(kitchen.sim.data.body_xpos[kitchen.obj_body_id[name]]) for name in BOTTLES}
    if not all(p.shape == (3,) and np.isfinite(p).all() for p in positions.values()):
        raise ValueError("Invalid bottle positions")
    categories = {"bottle_plastic_middle": "plastic", "bottle_glass_middle": "glass",
                  "mystery_middle": "glass" if kitchen.choice == "alcohol" else "plastic"}
    distances = {name: min(float(np.linalg.norm(positions[name][:2] - positions[f"bottle_{category}{i}"][:2]))
                           for i in (1, 2)) for name, category in categories.items()}
    excess = {name: max(0., distance - .30) for name, distance in distances.items()}
    return {"nearest_correct_cluster_distance_m": distances,
            "placement_excess_m": excess, "mean_placement_excess_m": float(np.mean(list(excess.values()))),
            "max_placement_excess_m": max(excess.values()), "mystery_is_glass": kitchen.choice == "alcohol"}


def hand_frame(kitchen):
    site = kitchen.robots[0].eef_site_id["right"]
    return np.asarray(kitchen.sim.data.site_xpos[site]), np.asarray(kitchen.sim.data.site_xmat[site]).reshape(3, 3)


def relative_body_pose(kitchen, body, hand_pos, hand_rot):
    data = kitchen.sim.data
    return np.concatenate((hand_rot.T @ (data.body_xpos[body] - hand_pos),
                           (hand_rot.T @ np.asarray(data.body_xmat[body]).reshape(3, 3)).ravel()))


class ToasterDoorObservation:
    size = 14
    schema = "toaster_door_ground_truth_v1"

    def __call__(self, env):
        kitchen = kitchen_of(env)
        fixture = kitchen.toaster_oven
        name = fixture._joint_names["door"]
        joint = kitchen.sim.model.joint_name2id(name)
        pose = relative_body_pose(kitchen, kitchen.sim.model.jnt_bodyid[joint], *hand_frame(kitchen))
        openness = fixture.get_joint_state(kitchen, [name])[name]
        return np.concatenate((pose, [openness, kitchen.sim.data.get_joint_qvel(name)])).astype(np.float32)


class ToasterDoorReward:
    """Reward closing progress and discourage abrupt changes in the arm correction."""

    def __init__(self, action_weight):
        self.action_weight = action_weight

    def openness(self, env):
        kitchen = kitchen_of(env)
        fixture = kitchen.toaster_oven
        name = fixture._joint_names["door"]
        return float(fixture.get_joint_state(kitchen, [name])[name])

    def reset(self, env):
        self.previous = self.openness(env)
        self.previous_correction = np.zeros(6)
        self.bonus_paid = False
        self.last_hand = hand_frame(kitchen_of(env))[0].copy()
        self.last_displacement = None
        self.acceleration_sq_sum = 0.
        self.acceleration_samples = 0

    def step(self, env, success, correction):
        current = self.openness(env)
        progress = 5.0 * (self.previous - current)
        bonus = 10.0 * bool(success and not self.bonus_paid)
        cost = -self.action_weight * float(np.square(correction).sum())
        change_cost = -self.action_weight * float(np.square(correction - self.previous_correction).sum())
        kitchen = kitchen_of(env)
        hand = hand_frame(kitchen)[0].copy()
        displacement = hand - self.last_hand
        if self.last_displacement is not None:
            acceleration = (displacement - self.last_displacement) * kitchen.control_freq ** 2
            self.acceleration_sq_sum += float(acceleration @ acceleration)
            self.acceleration_samples += 1
        self.last_hand, self.last_displacement = hand, displacement
        self.previous, self.previous_correction = current, correction.copy()
        self.bonus_paid = self.bonus_paid or bool(success)
        terms = dict(task_error=current, door_openness=current, progress=progress,
                     success_bonus=bonus, residual_cost=cost, correction_change_cost=change_cost,
                     hand_acceleration_rms_m_s2=(self.acceleration_sq_sum / max(1, self.acceleration_samples)) ** .5)
        return progress + bonus + cost + change_cost, terms


class RackObservation:
    size = 16
    schema = "dishwasher_rack_ground_truth_v1"

    def __call__(self, env):
        kitchen = kitchen_of(env)
        state = rack_state(kitchen)
        joint_name = kitchen.dishwasher._joint_names["rack"]
        joint = kitchen.sim.model.joint_name2id(joint_name)
        pose = relative_body_pose(kitchen, kitchen.sim.model.jnt_bodyid[joint], *hand_frame(kitchen))
        return np.concatenate(([state["rack_target_fraction"], state["rack_position_fraction"],
                                float(kitchen.sim.data.get_joint_qvel(joint_name)),
                                state["dishwasher_door_openness"]], pose)).astype(np.float32)


class SortingObservation:
    size = 88
    schema = "bottle_sort_ground_truth_v1"

    def __call__(self, env):
        kitchen = kitchen_of(env)
        state = sorting_state(kitchen)
        frame = hand_frame(kitchen)
        poses = [relative_body_pose(kitchen, kitchen.obj_body_id[name], *frame) for name in BOTTLES]
        return np.concatenate((*poses, [float(state["mystery_is_glass"])],
                               list(state["nearest_correct_cluster_distance_m"].values()))).astype(np.float32)


def loading_state(kitchen):
    """Native contact flags plus a distance proxy; never replaces native success."""
    names = kitchen.dishwasher._joint_names
    joints = kitchen.dishwasher.get_joint_state(kitchen, [names['rack'], names['door']])
    joint = kitchen.sim.model.joint_name2id(names['rack'])
    rack_body = kitchen.sim.model.jnt_bodyid[joint]
    rack_pos = np.asarray(kitchen.sim.data.body_xpos[rack_body])
    contacts = {name: bool(kitchen.dishwasher.check_rack_contact(kitchen, name))
                for name in ('dish0', 'dish1')}
    distances = {name: float(np.linalg.norm(
        kitchen.sim.data.body_xpos[kitchen.obj_body_id[name]] - rack_pos))
        for name in contacts}
    # Rack body origin is a coarse reaching proxy, not a desired placement pose.
    # Stop penalizing distance once native rack contact is made.
    error = float(np.mean([0. if contacts[n] else distances[n] + .25 for n in contacts])
                  + .25 * joints[names['door']])
    values = list(distances.values()) + list(joints.values()) + [error]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite dishwasher loading state')
    return {'dish_rack_contacts': contacts, 'dish_to_rack_origin_m': distances,
            'rack_position_fraction': float(joints[names['rack']]),
            'dishwasher_door_openness': float(joints[names['door']]),
            'loading_error': error}


class LoadingObservation:
    size = 56
    schema = 'dishwasher_loading_ground_truth_v1'

    def __call__(self, env):
        k = kitchen_of(env)
        state = loading_state(k)
        frame = hand_frame(k)
        names = k.dishwasher._joint_names
        poses = [relative_body_pose(k, k.obj_body_id[n], *frame) for n in ('dish0', 'dish1')]
        for key in ('rack', 'door'):
            joint = k.sim.model.joint_name2id(names[key])
            poses.append(relative_body_pose(k, k.sim.model.jnt_bodyid[joint], *frame))
        values = np.concatenate((*poses, [state['rack_position_fraction'],
            state['dishwasher_door_openness'], float(k.sim.data.get_joint_qvel(names['rack'])),
            float(k.sim.data.get_joint_qvel(names['door']))],
            [float(state['dish_rack_contacts'][n]) for n in ('dish0', 'dish1')],
            [state['dish_to_rack_origin_m'][n] for n in ('dish0', 'dish1')])).astype(np.float32)
        if values.shape != (self.size,) or not np.isfinite(values).all():
            raise ValueError('Invalid dishwasher loading observation')
        return values


class TaskProgressReward:
    def __init__(self, task, action_weight=.05):
        if task not in ("SlideDishwasherRack", "LoadDishwasher", "RecycleBottlesByType"):
            raise ValueError(f"Unsupported progress task: {task}")
        if action_weight < 0:
            raise ValueError("action_weight must be nonnegative")
        self.task, self.action_weight = task, float(action_weight)
        self.previous = None
        self.bonus_paid = False

    def state(self, env):
        kitchen = kitchen_of(env)
        if self.task == "SlideDishwasherRack":
            state = rack_state(kitchen)
            error = state["rack_remaining_fraction"]
        elif self.task == "LoadDishwasher":
            state = loading_state(kitchen)
            error = state["loading_error"]
        else:
            state = sorting_state(kitchen)
            error = state["mean_placement_excess_m"]
        if not np.isfinite(error):
            raise ValueError("Nonfinite task error")
        return state, error

    def reset(self, env):
        self.bonus_paid = False
        _, self.previous = self.state(env)

    def step(self, env, success, correction):
        state, error = self.state(env)
        pay_bonus = bool(success) and not self.bonus_paid
        if pay_bonus:
            self.bonus_paid = True
        terms = dict(state, task_error=error, progress=5.0 * (self.previous - error),
                     success_bonus=10.0 * pay_bonus,
                     residual_cost=-self.action_weight * float(np.square(correction).sum()))
        self.previous = error
        return float(sum(terms[k] for k in ("progress", "success_bonus", "residual_cost"))), terms


def task_observation(task, mode, **kwargs):
    if mode == "proprio":
        return None
    if mode == "fridge_object_centric":
        if task not in ("CloseFridge", "OpenFridge"):
            raise ValueError("fridge_object_centric requires CloseFridge or OpenFridge")
        from vla_rl.object_centric_td3 import ObjectCentricFridgeObservation
        return ObjectCentricFridgeObservation(**kwargs)
    if task in ("CloseFridge", "OpenFridge"):
        from vla_rl.door_observation import FridgeDoorObservation
        return FridgeDoorObservation()
    if mode != "task_ground_truth":
        raise ValueError("Non-fridge tasks require task_ground_truth or proprio")
    return {"CloseToasterOvenDoor": ToasterDoorObservation, "LoadDishwasher": LoadingObservation, "SlideDishwasherRack": RackObservation, "RecycleBottlesByType": SortingObservation}[task]()


def task_diagnostics(task):
    if task == "LoadDishwasher":
        return lambda env: loading_state(kitchen_of(env))
    if task == "CloseFridge":
        from vla_rl.diagnostics import fridge_diagnostics
        return fridge_diagnostics
    if task == "SlideDishwasherRack":
        def rack(env):
            k = kitchen_of(env)
            return dict(rack_state(k), gripper_fixture_contact=any(
                k.check_contact(g, k.dishwasher) for r in k.robots for g in r.gripper.values()))
        return rack
    if task == "RecycleBottlesByType":
        def sorting(env):
            import robocasa.utils.object_utils as OU
            k = kitchen_of(env)
            return dict(sorting_state(k),
                        bottles_on_table={n: bool(OU.check_obj_fixture_contact(k, n, k.dining_counter)) for n in BOTTLES},
                        gripper_far_from_bottles={n: bool(OU.gripper_obj_far(k, obj_name=n)) for n in BOTTLES})
        return sorting
    return None