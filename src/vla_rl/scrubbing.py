"""Simulator-state scrubbing adapter; native task bookkeeping remains read-only."""
import numpy as np

SCRUB_SCHEMA = "scrubbing_ground_truth_v1"
SCRUB_REWARD = "scrubbing_progress_v1"
SCRUB_DENSE_REWARD = "scrubbing_dense_v1"
SCRUB_PICKUP_REWARD_V1 = "scrubbing_pickup_v1"
SCRUB_PICKUP_REWARD = "scrubbing_pickup_v2"
SCRUB_PICKUP_DENSE_REWARD = "scrubbing_pickup_dense_v1"
SCRUB_PICKUP_STAGED_REWARD_V1 = "scrubbing_pickup_staged_v1"
SCRUB_PICKUP_STAGED_REWARD = "scrubbing_pickup_staged_v2"
PROGRESS_PICKUP_REWARDS = (SCRUB_PICKUP_REWARD_V1, SCRUB_PICKUP_REWARD)
PICKUP_REWARD_KINDS = {
    SCRUB_PICKUP_REWARD_V1: "progress",
    SCRUB_PICKUP_REWARD: "progress",
    SCRUB_PICKUP_DENSE_REWARD: "dense",
    SCRUB_PICKUP_STAGED_REWARD_V1: "staged",
    SCRUB_PICKUP_STAGED_REWARD: "staged",
}
VALID_SCRUB_REWARDS = (SCRUB_REWARD, SCRUB_DENSE_REWARD, *PICKUP_REWARD_KINDS)
STABLE_GRASP_HOLD_STEPS = 5
STABLE_GRASP_BONUS = 0.2
DEFAULT_PICKUP_LIFT_M = 0.03
DEFAULT_PICKUP_HOLD_STEPS = 10
DEFAULT_PICKUP_HORIZON = 350


def validate_contract(saved, requested, *, actor_only=False):
    expected = dict(task="ScrubCuttingBoard", object_schema=SCRUB_SCHEMA,
                    observation_mode="task_ground_truth")
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(f"Incompatible scrubbing checkpoint: {key}")
    if saved.get("reward_version") not in VALID_SCRUB_REWARDS:
        raise ValueError("Incompatible scrubbing checkpoint: reward_version")
    saved_phase = saved.get("training_phase", "full")
    requested_phase = requested.get("training_phase", "full")
    if saved_phase != ("pickup" if saved["reward_version"] in PICKUP_REWARD_KINDS else "full"):
        raise ValueError("Scrubbing checkpoint training phase and reward version disagree")
    if saved_phase == "pickup":
        saved_pickup_reward = PICKUP_REWARD_KINDS[saved["reward_version"]]
        if saved.get("pickup_reward", saved_pickup_reward) != saved_pickup_reward:
            raise ValueError("Scrubbing checkpoint pickup reward and reward version disagree")
        if saved_pickup_reward != "progress" and (
            saved.get("horizon") != DEFAULT_PICKUP_HORIZON or saved.get("terminate_on_success") is not False
        ):
            raise ValueError("Dense and staged pickup checkpoints require a fixed 350-step horizon")
    transferring = actor_only and saved_phase == "pickup" and requested_phase == "full"
    if not transferring:
        if saved_phase != requested_phase:
            raise ValueError("Scrubbing checkpoint training phase differs from requested run")
        requested_reward = requested.get("reward_version")
        upgrading_pickup = actor_only and (saved["reward_version"], requested_reward) in (
            (SCRUB_PICKUP_REWARD_V1, SCRUB_PICKUP_REWARD),
            (SCRUB_PICKUP_STAGED_REWARD_V1, SCRUB_PICKUP_STAGED_REWARD),
        )
        if requested_reward and saved["reward_version"] != requested_reward and not upgrading_pickup:
            raise ValueError("Scrubbing checkpoint reward_version differs from requested run")
        if saved.get("horizon") != requested.get("horizon"):
            raise ValueError("Scrubbing checkpoint horizon differs from requested run")
        if saved_phase == "pickup":
            if requested.get("pickup_reward", saved_pickup_reward) != saved_pickup_reward:
                raise ValueError("Scrubbing checkpoint pickup reward differs from requested run")
            for key in ("pickup_lift_m", "pickup_hold_steps"):
                if key not in saved or saved[key] != requested.get(key):
                    raise ValueError(f"Scrubbing checkpoint {key} differs from requested run")
    for key in ("scale", "obj_registries"):
        if saved.get(key) != requested.get(key):
            raise ValueError(f"Scrubbing checkpoint {key} differs from requested run")
    if bool(saved.get("include_gripper", False)) != bool(requested.get("include_gripper", False)):
        raise ValueError("Scrubbing checkpoint include_gripper differs from requested run")
    if bool(saved.get("include_gripper", False)) and saved.get("gripper_scale") != requested.get("gripper_scale"):
        raise ValueError("Scrubbing checkpoint gripper_scale differs from requested run")
    if (saved.get("instruction") or saved["task"]) != (requested.get("instruction") or requested["task"]):
        raise ValueError("Scrubbing checkpoint instruction differs")
    if requested.get("checkpoint") and saved.get("checkpoint") != requested["checkpoint"]:
        raise ValueError("Scrubbing checkpoint base VLA differs")


def scrubbing_state(kitchen):
    from robocasa.utils import object_utils as OU
    from vla_rl.task_interfaces import hand_frame
    data, model = kitchen.sim.data, kitchen.sim.model
    sponge, board = (kitchen.obj_body_id[n] for n in ("sponge", "cutting_board"))
    hand, _ = hand_frame(kitchen)
    sponge_pos, board_pos = np.asarray(data.body_xpos[sponge]), np.asarray(data.body_xpos[board])
    # Match the native task's direct-body geom selection exactly.
    def geoms(body):
        return [model.geom_id2name(i) for i in range(model.ngeom) if model.geom_bodyid[i] == body]
    contact = bool(kitchen.check_contact(geoms(sponge), geoms(board)))
    grasped = bool(OU.check_obj_grasped(kitchen, "sponge"))
    points = np.asarray(kitchen.board_contact_positions, dtype=float).reshape(-1, 2)
    spread = float(np.linalg.norm(np.ptp(points, axis=0))) if len(points) else 0.
    count = int(kitchen.board_contact_timer)
    hand_distance = float(np.linalg.norm(hand - sponge_pos))
    board_distance = float(np.linalg.norm(sponge_pos - board_pos))
    if not np.isfinite([*sponge_pos, *board_pos, hand_distance, board_distance, spread]).all():
        raise ValueError("Nonfinite scrubbing state")
    if count < 0:
        raise ValueError("Negative native contact count")
    scrubbed = count >= 5 and spread >= .1
    far = hand_distance > .15
    # _check_success is read-only for this task. Never call update_state here.
    success = bool(kitchen._check_success())
    return dict(sponge_height_m=float(sponge_pos[2]),
                sponge_grasped=grasped, sponge_board_contact=contact,
                native_contact_count=count, contact_spread_m=spread,
                hand_sponge_distance_m=hand_distance, sponge_board_origin_distance_m=board_distance,
                gripper_separated=far, scrub_complete=scrubbed, native_success=success,
                stages=dict(grasped=grasped, board_contact=contact and grasped,
                            scrub_complete=scrubbed, released=scrubbed and not grasped,
                            success=success))


class ScrubbingObservation:
    # Two hand-relative positions + rotation matrices (24), eight progress fields.
    size = 32
    schema = SCRUB_SCHEMA

    def __call__(self, env):
        from vla_rl.task_interfaces import kitchen_of, hand_frame, relative_body_pose
        k = kitchen_of(env)
        state = scrubbing_state(k)
        frame = hand_frame(k)
        poses = [relative_body_pose(k, k.obj_body_id[n], *frame) for n in ("sponge", "cutting_board")]
        values = np.concatenate((*poses, [state["sponge_grasped"], state["sponge_board_contact"],
            min(state["native_contact_count"] / 5., 1.), min(state["contact_spread_m"] / .1, 1.),
            state["gripper_separated"], state["hand_sponge_distance_m"],
            state["sponge_board_origin_distance_m"], state["scrub_complete"]])).astype(np.float32)
        if values.shape != (self.size,) or not np.isfinite(values).all():
            raise ValueError("Invalid scrubbing observation")
        return values


def progress_potential(state):
    """Bounded [0,4] stage score; distance to board origin is only a coarse proxy."""
    if state["scrub_complete"]:
        return 3. + min(state["hand_sponge_distance_m"] / .15, 1.)
    coverage = .5 * (min(state["native_contact_count"] / 5., 1.) + min(state["contact_spread_m"] / .1, 1.))
    if state["sponge_grasped"]:
        return 1. + np.exp(-state["sponge_board_origin_distance_m"] / .15) + coverage
    return np.exp(-state["hand_sponge_distance_m"] / .10) + coverage


class ScrubbingReward:
    version = SCRUB_REWARD

    def __init__(self, action_weight=.001):
        if not np.isfinite(action_weight) or action_weight < 0:
            raise ValueError("Invalid action weight")
        self.action_weight = float(action_weight)
        self.previous = None
        self.bonus_paid = False

    def reset(self, env):
        from vla_rl.task_interfaces import kitchen_of
        self.previous = float(progress_potential(scrubbing_state(kitchen_of(env))))
        self.bonus_paid = False

    def step(self, env, success, correction):
        from vla_rl.task_interfaces import kitchen_of
        if self.previous is None:
            raise RuntimeError("Reward reset required")
        state = scrubbing_state(kitchen_of(env))
        current = float(progress_potential(state))
        correction = np.asarray(correction)
        if correction.ndim != 1 or correction.size not in (6, 7) or not np.isfinite(correction).all():
            raise ValueError("Expected six or seven finite executed corrections")
        pay = bool(success) and not self.bonus_paid
        self.bonus_paid |= bool(success)
        terms = dict(state, task_error=4. - current, progress_potential=current,
                     progress=5. * (current - self.previous), success_bonus=10. * pay,
                     residual_cost=-self.action_weight * float(np.square(correction).sum()))
        self.previous = current
        return sum(terms[k] for k in ("progress", "success_bonus", "residual_cost")), terms



def dense_stage_reward(state):
    """Per-step [0, 1] staged reward (Kim et al., Appendix A.1)."""
    if state["native_success"]:
        return 1.0
    if state["scrub_complete"]:
        release = 0.5 * float(not state["sponge_grasped"]) + 0.5 * min(state["hand_sponge_distance_m"] / 0.15, 1.0)
        return 0.82 + 0.13 * release
    if state["sponge_grasped"]:
        carry = 0.5 * np.exp(-state["sponge_board_origin_distance_m"] / 0.15) + 0.5 * np.exp(-state["sponge_board_origin_distance_m"] / 0.40)
        coverage = 0.5 * (min(state["native_contact_count"] / 5.0, 1.0) + min(state["contact_spread_m"] / 0.1, 1.0))
        return 0.30 + 0.20 * carry + 0.05 * float(state["sponge_board_contact"]) + 0.25 * coverage
    reach = 0.5 * np.exp(-state["hand_sponge_distance_m"] / 0.10) + 0.5 * np.exp(-state["hand_sponge_distance_m"] / 0.35)
    return 0.25 * reach


class ScrubbingDenseReward:
    version = SCRUB_DENSE_REWARD

    def __init__(self, action_weight=0.0):
        if not np.isfinite(action_weight) or action_weight < 0:
            raise ValueError("Invalid action weight")
        self.action_weight = float(action_weight)
        self.succeeded = False
        self.ready = False

    def reset(self, env):
        self.succeeded = False
        self.ready = True

    def step(self, env, success, correction):
        from vla_rl.task_interfaces import kitchen_of
        if not self.ready:
            raise RuntimeError("Reward reset required")
        state = scrubbing_state(kitchen_of(env))
        correction = np.asarray(correction, dtype=float)
        if correction.ndim != 1 or correction.size not in (6, 7) or not np.isfinite(correction).all():
            raise ValueError("Expected six or seven finite executed corrections")
        self.succeeded |= bool(success) or state["native_success"]
        stage_r = 1.0 if self.succeeded else float(dense_stage_reward(state))
        cost = -self.action_weight * float(np.square(correction).sum())
        terms = dict(state, task_error=1.0 - stage_r, progress_potential=stage_r,
                     progress=stage_r, success_bonus=0.0, residual_cost=cost)
        return stage_r + cost, terms


class ScrubbingPickupTracker:
    def __init__(self, lift_m=DEFAULT_PICKUP_LIFT_M, hold_steps=DEFAULT_PICKUP_HOLD_STEPS):
        if not np.isfinite(lift_m) or lift_m <= 0:
            raise ValueError("Pickup lift threshold must be finite and positive")
        if type(hold_steps) is not int or hold_steps < 1:
            raise ValueError("Pickup hold steps must be a positive integer")
        self.lift_m = float(lift_m)
        self.hold_steps = hold_steps
        self.initial_sponge_height = None
        self._reset_stats()

    def _reset_stats(self):
        self.consecutive_grasp_steps = 0
        self.consecutive_pickup_steps = 0
        self.max_grasped_lift_m = 0.0
        self.longest_verified_hold_steps = 0
        self.grasp_loss_events = 0

    def reset(self, env):
        from vla_rl.task_interfaces import kitchen_of
        kitchen = kitchen_of(env)
        sponge = kitchen.obj_body_id["sponge"]
        height = float(kitchen.sim.data.body_xpos[sponge][2])
        if not np.isfinite(height):
            raise ValueError("Nonfinite initial sponge height")
        self.initial_sponge_height = height
        self._reset_stats()

    def step(self, state):
        if self.initial_sponge_height is None:
            raise RuntimeError("Pickup tracker reset required")
        height = state["sponge_height_m"]
        lift = height - self.initial_sponge_height
        lifted = height >= self.initial_sponge_height + self.lift_m
        grasped = state["sponge_grasped"]
        if grasped:
            self.max_grasped_lift_m = max(self.max_grasped_lift_m, lift)
        elif self.consecutive_grasp_steps:
            self.grasp_loss_events += 1
        self.consecutive_grasp_steps = self.consecutive_grasp_steps + 1 if grasped else 0
        verified_now = grasped and lifted
        self.consecutive_pickup_steps = self.consecutive_pickup_steps + 1 if verified_now else 0
        self.longest_verified_hold_steps = max(self.longest_verified_hold_steps, self.consecutive_pickup_steps)
        return dict(sponge_lift_m=lift, sponge_lifted=lifted,
                    consecutive_grasp_steps=self.consecutive_grasp_steps,
                    stable_grasp=self.consecutive_grasp_steps >= STABLE_GRASP_HOLD_STEPS,
                    consecutive_pickup_steps=self.consecutive_pickup_steps,
                    pickup_success=self.consecutive_pickup_steps >= self.hold_steps,
                    pickup_diagnostics=dict(
                        max_grasped_lift_m=self.max_grasped_lift_m,
                        longest_verified_hold_steps=self.longest_verified_hold_steps,
                        grasp_loss_events=self.grasp_loss_events,
                    ))


class ScrubbingPickupReward:
    version = SCRUB_PICKUP_REWARD

    def __init__(self, action_weight=0.0, *, lift_m=DEFAULT_PICKUP_LIFT_M,
                 hold_steps=DEFAULT_PICKUP_HOLD_STEPS, version=SCRUB_PICKUP_REWARD):
        if not np.isfinite(action_weight) or action_weight < 0:
            raise ValueError("Invalid action weight")
        if version not in PROGRESS_PICKUP_REWARDS:
            raise ValueError("Invalid pickup reward version")
        self.version = version
        self.action_weight = float(action_weight)
        self.tracker = ScrubbingPickupTracker(lift_m, hold_steps)
        self.previous = None
        self.grasp_bonus_paid = False
        self.bonus_paid = False

    def reset(self, env):
        from vla_rl.task_interfaces import kitchen_of
        self.tracker.reset(env)
        state = scrubbing_state(kitchen_of(env))
        self.previous = self._potential(state, 0.0)
        self.grasp_bonus_paid = False
        self.bonus_paid = False

    def _potential(self, state, lift):
        reach = 0.1 * np.exp(-state["hand_sponge_distance_m"] / 0.10)
        lift_progress = 0.3 * np.clip(lift / self.tracker.lift_m, 0.0, 1.0)
        return float(reach + lift_progress * state["sponge_grasped"])

    def step(self, env, success, correction):
        from vla_rl.task_interfaces import kitchen_of
        if self.previous is None:
            raise RuntimeError("Reward reset required")
        correction = np.asarray(correction, dtype=float)
        if correction.ndim != 1 or correction.size not in (6, 7) or not np.isfinite(correction).all():
            raise ValueError("Expected six or seven finite executed corrections")
        state = scrubbing_state(kitchen_of(env))
        pickup = self.tracker.step(state)
        current = self._potential(state, pickup["sponge_lift_m"])
        progress = current - self.previous
        grasp_bonus = STABLE_GRASP_BONUS * float(
            self.version == SCRUB_PICKUP_REWARD and pickup["stable_grasp"] and not self.grasp_bonus_paid
        )
        bonus = float(pickup["pickup_success"] and not self.bonus_paid)
        cost = -self.action_weight * float(np.square(correction).sum())
        self.previous = current
        self.grasp_bonus_paid |= pickup["stable_grasp"]
        self.bonus_paid |= pickup["pickup_success"]
        terms = dict(state, **pickup, task_error=0.4 - current, progress_potential=current,
                     progress=progress, stable_grasp_bonus=grasp_bonus,
                     success_bonus=bonus, residual_cost=cost)
        return progress + grasp_bonus + bonus + cost, terms


class ScrubbingPickupDenseReward:
    """Reward the current pickup stage each step, latching the verified stage."""

    version = SCRUB_PICKUP_DENSE_REWARD

    def __init__(self, action_weight=0.0, *, lift_m=DEFAULT_PICKUP_LIFT_M,
                 hold_steps=DEFAULT_PICKUP_HOLD_STEPS):
        if not np.isfinite(action_weight) or action_weight < 0:
            raise ValueError("Invalid action weight")
        self.action_weight = float(action_weight)
        self.tracker = ScrubbingPickupTracker(lift_m, hold_steps)
        self.succeeded = False

    def reset(self, env):
        self.tracker.reset(env)
        self.succeeded = False

    def step(self, env, success, correction):
        from vla_rl.task_interfaces import kitchen_of
        correction = np.asarray(correction, dtype=float)
        if correction.ndim != 1 or correction.size not in (6, 7) or not np.isfinite(correction).all():
            raise ValueError("Expected six or seven finite executed corrections")
        kitchen = kitchen_of(env)
        state = scrubbing_state(kitchen)
        pickup = self.tracker.step(state)
        self.succeeded |= pickup["pickup_success"]
        pickup["pickup_success"] = self.succeeded

        stage_reward = 1.0 if self.succeeded else self._stage_reward(kitchen, state, pickup)
        cost = self._residual_cost(correction)
        terms = dict(state, **pickup, task_error=1.0 - stage_reward, progress_potential=stage_reward,
                     progress=stage_reward, success_bonus=0.0, residual_cost=cost)
        return stage_reward + cost, terms

    def _stage_reward(self, kitchen, state, pickup):
        if state["sponge_grasped"]:
            lift_fraction = np.clip(pickup["sponge_lift_m"] / self.tracker.lift_m, 0.0, 1.0)
            return 0.40 + 0.45 * float(lift_fraction)
        return 0.20 * float(np.exp(-state["hand_sponge_distance_m"] / 0.10))

    def _residual_cost(self, correction):
        return -self.action_weight * float(np.square(correction).sum())


class ScrubbingPickupStagedReward(ScrubbingPickupDenseReward):
    version = SCRUB_PICKUP_STAGED_REWARD

    def __init__(self, action_weight=0.0, *, lift_m=DEFAULT_PICKUP_LIFT_M,
                 hold_steps=DEFAULT_PICKUP_HOLD_STEPS, version=SCRUB_PICKUP_STAGED_REWARD):
        super().__init__(action_weight=action_weight, lift_m=lift_m, hold_steps=hold_steps)
        self.version = version

    def _stage_reward(self, kitchen, state, pickup):
        from robocasa.utils import object_utils as OU

        if not state["sponge_grasped"]:
            # The Panda grip site is located between the two finger pads.
            distance = state["hand_sponge_distance_m"]
            approach_score = np.exp(-distance / 0.10)
            if self.version == SCRUB_PICKUP_STAGED_REWARD:
                approach_score = 0.5 * approach_score + 0.5 * np.exp(-distance / 0.35)
            return 0.10 * float(approach_score)
        if not pickup["stable_grasp"]:
            grasp_stability = min(pickup["consecutive_grasp_steps"] / STABLE_GRASP_HOLD_STEPS, 1.0)
            return 0.15 + 0.10 * grasp_stability
        lift = pickup["sponge_lift_m"]
        lift_fraction = float(np.clip(lift / DEFAULT_PICKUP_LIFT_M, 0.0, 1.0))
        # Require positive clearance beyond small contact and spawn-height jitter.
        clear_of_surface = (
            lift >= 0.005 and not state["sponge_board_contact"]
            and not OU.check_obj_any_counter_contact(kitchen, "sponge")
        )
        return 0.30 + 0.40 * lift_fraction + 0.10 * float(clear_of_surface)

    def _residual_cost(self, correction):
        return 0.0 if self.succeeded else super()._residual_cost(correction)


def make_pickup_reward(version, *, action_weight, lift_m, hold_steps):
    settings = dict(action_weight=action_weight, lift_m=lift_m, hold_steps=hold_steps)
    if version == SCRUB_PICKUP_DENSE_REWARD:
        return ScrubbingPickupDenseReward(**settings)
    if version in (SCRUB_PICKUP_STAGED_REWARD_V1, SCRUB_PICKUP_STAGED_REWARD):
        return ScrubbingPickupStagedReward(version=version, **settings)
    return ScrubbingPickupReward(version=version, **settings)
