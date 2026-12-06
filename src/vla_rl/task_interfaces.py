"""Privileged state and progress shaping for approved non-fridge tasks.

Success is always provided by the simulator, never inferred from these errors.
"""
import numpy as np

TASK_HORIZONS = {
    "CloseToasterOvenDoor": 450,
    "LoadDishwasher": 1800,
    "CloseFridge": 900,
    "SlideDishwasherRack": 450,
    "ScrubCuttingBoard": 1000,
}


def kitchen_of(env):
    return env.unwrapped._env.env


def rack_state(kitchen):
    names = kitchen.dishwasher._joint_names
    values = kitchen.dishwasher.get_joint_state(kitchen, [names["rack"], names["door"]])
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite dishwasher state")
    target = float(kitchen.should_pull)
    position = float(values[names["rack"]])
    return {
        "rack_position_fraction": position,
        "rack_target_fraction": target,
        "rack_remaining_fraction": abs(target - position),
        "dishwasher_door_openness": float(values[names["door"]]),
    }


def hand_frame(kitchen):
    site = kitchen.robots[0].eef_site_id["right"]
    return (
        np.asarray(kitchen.sim.data.site_xpos[site]),
        np.asarray(kitchen.sim.data.site_xmat[site]).reshape(3, 3),
    )


def relative_body_pose(kitchen, body, hand_pos, hand_rot):
    data = kitchen.sim.data
    return np.concatenate((
        hand_rot.T @ (data.body_xpos[body] - hand_pos),
        (hand_rot.T @ np.asarray(data.body_xmat[body]).reshape(3, 3)).ravel(),
    ))


def _scrub_flags(kitchen):
    if hasattr(kitchen, "check_sponge_grasped"):
        grasped = bool(kitchen.check_sponge_grasped())
    else:
        import robocasa.utils.object_utils as OU
        grasped = bool(OU.check_obj_grasped(kitchen, "sponge"))
    if hasattr(kitchen, "check_gripper_far_from_sponge"):
        gripper_far = bool(kitchen.check_gripper_far_from_sponge())
    else:
        import robocasa.utils.object_utils as OU
        gripper_far = bool(OU.gripper_obj_far(kitchen, "sponge", th=0.15))
    return grasped, gripper_far


def _sponge_board_contact(kitchen, sponge_body, board_body):
    if hasattr(kitchen, "check_sponge_board_contact"):
        return bool(kitchen.check_sponge_board_contact())
    model = kitchen.sim.model
    sponge_geoms = [
        model.geom_id2name(gid)
        for gid in range(model.ngeom)
        if model.geom_bodyid[gid] == sponge_body
    ]
    board_geoms = [
        model.geom_id2name(gid)
        for gid in range(model.ngeom)
        if model.geom_bodyid[gid] == board_body
    ]
    return bool(kitchen.check_contact(sponge_geoms, board_geoms))


def scrubbing_state(kitchen):
    """Native ScrubCuttingBoard progress signals plus a 3-stage error proxy."""
    hand_pos, _ = hand_frame(kitchen)
    sponge_body = kitchen.obj_body_id["sponge"]
    board_body = kitchen.obj_body_id["cutting_board"]
    sponge_pos = np.asarray(kitchen.sim.data.body_xpos[sponge_body], dtype=float)
    board_pos = np.asarray(kitchen.sim.data.body_xpos[board_body], dtype=float)
    if not all(p.shape == (3,) and np.isfinite(p).all() for p in (hand_pos, sponge_pos, board_pos)):
        raise ValueError("Invalid scrubbing object positions")

    hand_to_sponge = float(np.linalg.norm(hand_pos - sponge_pos))
    sponge_to_board = float(np.linalg.norm(sponge_pos - board_pos))
    timer = int(getattr(kitchen, "board_contact_timer", 0))
    positions = getattr(kitchen, "board_contact_positions", [])
    if positions:
        pts = np.asarray(positions, dtype=float)
        if not np.isfinite(pts).all():
            raise ValueError("Nonfinite board_contact_positions")
        sweep_range = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    else:
        sweep_range = 0.0

    grasped, gripper_far = _scrub_flags(kitchen)
    contact = _sponge_board_contact(kitchen, sponge_body, board_body)
    scrub_complete = (timer >= 5) and (sweep_range >= 0.1)

    scrub_rem = (
        0.5 * max(0.0, 1.0 - min(timer, 5) / 5.0)
        + 0.5 * max(0.0, 1.0 - min(sweep_range, 0.1) / 0.1)
    )
    if not scrub_complete:
        grasp_rem = 0.0 if grasped else (0.3 + min(hand_to_sponge, 0.7))
        error = (
            1.0
            + 2.0 * scrub_rem
            + 0.5 * min(sponge_to_board, 1.0)
            + 0.5 * grasp_rem
        )
    else:
        if gripper_far:
            error = 0.0
        else:
            error = (
                0.5 * float(grasped)
                + 0.5 * max(0.0, 1.0 - min(hand_to_sponge, 0.15) / 0.15)
            )

    if not np.isfinite(error):
        raise ValueError("Nonfinite scrubbing error")
    return {
        "sponge_grasped": grasped,
        "gripper_far_from_sponge": gripper_far,
        "sponge_board_contact": contact,
        "board_contact_timer": timer,
        "sweep_range_m": sweep_range,
        "scrub_complete": scrub_complete,
        "hand_to_sponge_m": hand_to_sponge,
        "sponge_to_board_m": sponge_to_board,
        "scrubbing_error": float(error),
    }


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
        return np.concatenate((
            [
                state["rack_target_fraction"],
                state["rack_position_fraction"],
                float(kitchen.sim.data.get_joint_qvel(joint_name)),
                state["dishwasher_door_openness"],
            ],
            pose,
        )).astype(np.float32)


class ScrubbingObservation:
    size = 35
    schema = "scrub_cutting_board_ground_truth_v1"

    def __call__(self, env):
        k = kitchen_of(env)
        state = scrubbing_state(k)
        hand_pos, hand_rot = hand_frame(k)
        sponge_body = k.obj_body_id["sponge"]
        board_body = k.obj_body_id["cutting_board"]
        sponge_pose = relative_body_pose(k, sponge_body, hand_pos, hand_rot)
        board_pose = relative_body_pose(k, board_body, hand_pos, hand_rot)
        sponge_to_board_hand = hand_rot.T @ (
            np.asarray(k.sim.data.body_xpos[sponge_body])
            - np.asarray(k.sim.data.body_xpos[board_body])
        )
        scalars = [
            float(state["sponge_grasped"]),
            float(state["gripper_far_from_sponge"]),
            float(state["sponge_board_contact"]),
            min(state["board_contact_timer"] / 5.0, 1.0),
            min(state["sweep_range_m"] / 0.10, 1.0),
            float(state["scrub_complete"]),
            state["hand_to_sponge_m"],
            state["sponge_to_board_m"],
        ]
        values = np.concatenate((sponge_pose, board_pose, sponge_to_board_hand, scalars)).astype(np.float32)
        if values.shape != (self.size,) or not np.isfinite(values).all():
            raise ValueError("Invalid scrubbing observation")
        return values


def loading_state(kitchen):
    """Native contact flags plus a distance proxy; never replaces native success."""
    names = kitchen.dishwasher._joint_names
    joints = kitchen.dishwasher.get_joint_state(kitchen, [names["rack"], names["door"]])
    joint = kitchen.sim.model.joint_name2id(names["rack"])
    rack_body = kitchen.sim.model.jnt_bodyid[joint]
    rack_pos = np.asarray(kitchen.sim.data.body_xpos[rack_body])
    contacts = {
        name: bool(kitchen.dishwasher.check_rack_contact(kitchen, name))
        for name in ("dish0", "dish1")
    }
    distances = {
        name: float(np.linalg.norm(kitchen.sim.data.body_xpos[kitchen.obj_body_id[name]] - rack_pos))
        for name in contacts
    }
    error = float(
        np.mean([0.0 if contacts[n] else distances[n] + 0.25 for n in contacts])
        + 0.25 * joints[names["door"]]
    )
    values = list(distances.values()) + list(joints.values()) + [error]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite dishwasher loading state")
    return {
        "dish_rack_contacts": contacts,
        "dish_to_rack_origin_m": distances,
        "rack_position_fraction": float(joints[names["rack"]]),
        "dishwasher_door_openness": float(joints[names["door"]]),
        "loading_error": error,
    }


class LoadingObservation:
    size = 56
    schema = "dishwasher_loading_ground_truth_v1"

    def __call__(self, env):
        k = kitchen_of(env)
        state = loading_state(k)
        frame = hand_frame(k)
        names = k.dishwasher._joint_names
        poses = [relative_body_pose(k, k.obj_body_id[n], *frame) for n in ("dish0", "dish1")]
        for key in ("rack", "door"):
            joint = k.sim.model.joint_name2id(names[key])
            poses.append(relative_body_pose(k, k.sim.model.jnt_bodyid[joint], *frame))
        values = np.concatenate((
            *poses,
            [
                state["rack_position_fraction"],
                state["dishwasher_door_openness"],
                float(k.sim.data.get_joint_qvel(names["rack"])),
                float(k.sim.data.get_joint_qvel(names["door"])),
            ],
            [float(state["dish_rack_contacts"][n]) for n in ("dish0", "dish1")],
            [state["dish_to_rack_origin_m"][n] for n in ("dish0", "dish1")],
        )).astype(np.float32)
        if values.shape != (self.size,) or not np.isfinite(values).all():
            raise ValueError("Invalid dishwasher loading observation")
        return values


class TaskProgressReward:
    def __init__(self, task, action_weight=0.05):
        if task not in ("SlideDishwasherRack", "LoadDishwasher", "ScrubCuttingBoard"):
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
            state = scrubbing_state(kitchen)
            error = state["scrubbing_error"]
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
        terms = dict(
            state,
            task_error=error,
            progress=5.0 * (self.previous - error),
            success_bonus=10.0 * pay_bonus,
            residual_cost=-self.action_weight * float(np.square(correction).sum()),
        )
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
    return {
        "CloseToasterOvenDoor": ToasterDoorObservation,
        "LoadDishwasher": LoadingObservation,
        "SlideDishwasherRack": RackObservation,
        "ScrubCuttingBoard": ScrubbingObservation,
    }[task]()


def task_diagnostics(task):
    if task == "LoadDishwasher":
        return lambda env: loading_state(kitchen_of(env))
    if task == "ScrubCuttingBoard":
        return lambda env: scrubbing_state(kitchen_of(env))
    if task == "CloseFridge":
        from vla_rl.diagnostics import fridge_diagnostics
        return fridge_diagnostics
    if task == "SlideDishwasherRack":
        def rack(env):
            k = kitchen_of(env)
            return dict(
                rack_state(k),
                gripper_fixture_contact=any(
                    k.check_contact(g, k.dishwasher) for r in k.robots for g in r.gripper.values()
                ),
            )
        return rack
    return None