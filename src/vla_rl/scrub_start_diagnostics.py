"""Physical setup and rollout metrics for the sponge-start diagnostic."""

import numpy as np
from scipy.spatial.transform import Rotation


CONDITIONS = ("counter", "above_board", "on_board")
PICKUP_LIFT_M = 0.03
PICKUP_HOLD_STEPS = 10
SETTLE_STEPS = 12
REVERSAL_STROKE_M = 0.01


class SetupError(RuntimeError):
    """The controller could not establish the requested physical state."""


class ScrubScene:
    def __init__(self, kitchen):
        self.kitchen = kitchen
        self.data = kitchen.sim.data
        self.sponge = kitchen.objects["sponge"]
        self.board = kitchen.objects["cutting_board"]
        self.sponge_id = kitchen.obj_body_id["sponge"]
        self.board_id = kitchen.obj_body_id["cutting_board"]
        model = kitchen.sim.model
        self.contact_geoms = [
            [model.geom_id2name(i) for i in range(model.ngeom) if model.geom_bodyid[i] == body]
            for body in (self.sponge_id, self.board_id)
        ]
        self.robot = kitchen.robots[0]
        self.gripper = self.robot.gripper["right"]
        self.board_bbox = np.asarray(self.board.get_bbox_points())
        self.sponge_bbox = np.asarray(self.sponge.get_bbox_points())

    def pose(self, body_id):
        return self.data.body_xpos[body_id].copy(), self.data.body_xmat[body_id].reshape(3, 3).copy()

    def hand_pose(self):
        site = self.robot.eef_site_id["right"]
        return self.data.site_xpos[site].copy(), self.data.site_xmat[site].reshape(3, 3).copy()

    def grasped(self):
        return bool(self.kitchen._check_grasp(self.gripper, self.sponge))

    def board_contact(self):
        return bool(self.kitchen.check_contact(*self.contact_geoms))

    def sponge_stationary(self):
        return (
            np.linalg.norm(self.data.get_body_xvelp(self.sponge.root_body)) <= 0.025
            and np.linalg.norm(self.data.get_body_xvelr(self.sponge.root_body)) <= 0.5
        )

    def sponge_in_board_frame(self):
        sponge, _ = self.pose(self.sponge_id)
        board, rotation = self.pose(self.board_id)
        return rotation.T @ (sponge - board)

    def board_geometry(self):
        board, rotation = self.pose(self.board_id)
        board_points = self.board_bbox @ rotation.T + board
        return board_points[:, :2].mean(axis=0), float(board_points[:, 2].max())

    def sponge_bottom(self):
        sponge, rotation = self.pose(self.sponge_id)
        return float((self.sponge_bbox @ rotation.T + sponge)[:, 2].min())

    def sponge_center(self):
        sponge, rotation = self.pose(self.sponge_id)
        return self.sponge_bbox.mean(axis=0) @ rotation.T + sponge

    def clear_native_contact_history(self):
        self.kitchen.board_contact_timer = 0
        self.kitchen.board_contact_positions.clear()


class AssistedSetup:
    """Move through the existing PandaOmron OSC and gripper action interface."""

    def __init__(self, env, scene, raw):
        self.env, self.scene, self.raw = env, scene, raw
        self.steps = 0
        self.controller = scene.robot.composite_controller.get_controller("right")
        if self.controller.input_type != "delta" or self.controller.input_ref_frame != "base":
            raise SetupError("Expected the PandaOmron base-frame delta pose controller")

    def command(self, target, rotation, close):
        hand, hand_rot = self.scene.hand_pose()
        _, base_rot = self.scene.robot.composite_controller.get_controller_base_pose("right")
        position_error = base_rot.T @ (target - hand)
        rotation_error = base_rot.T @ Rotation.from_matrix(rotation @ hand_rot.T).as_rotvec()
        command = np.concatenate((2.0 * position_error, rotation_error)) / self.controller.output_max
        action = np.zeros(12, dtype=np.float32)
        action[5:11] = np.clip(command, -0.7, 0.7)
        action[11] = float(close)
        self.raw, _, _, truncated, info = self.env.step(action)
        self.steps += 1
        if truncated or info.get("done", False):
            raise SetupError("Simulator ended during assisted setup")

    def move(self, target, rotation, close, *, stage, grasped=False, steps=110):
        for _ in range(steps):
            self.command(target, rotation, close)
            if grasped and not self.scene.grasped():
                raise SetupError(f"Lost grasp during {stage}")
            hand, hand_rot = self.scene.hand_pose()
            angle = np.linalg.norm(Rotation.from_matrix(rotation @ hand_rot.T).as_rotvec())
            if np.linalg.norm(hand - target) <= 0.010 and angle <= 0.15:
                return
        raise SetupError(f"Could not reach the pose for {stage}")

    def pinch_pose(self, attempt):
        hand, hand_rot = self.scene.hand_pose()
        pads = [
            np.mean([self.scene.data.get_geom_xpos(name) for name in self.scene.gripper.important_geoms[side]], axis=0)
            for side in ("left_fingerpad", "right_fingerpad")
        ]
        closing_axis = np.argmax(np.abs(hand_rot.T @ (pads[0] - pads[1]))[:2])
        pad_offset = hand_rot.T @ (np.mean(pads, axis=0) - hand)
        _, sponge_rot = self.scene.pose(self.scene.sponge_id)
        short_axis = int(np.argmin(np.ptp(self.scene.sponge_bbox, axis=0)[:2]))
        axis = sponge_rot[:, short_axis if attempt < 2 else 1 - short_axis].copy()
        axis[2] = 0.0
        axis /= np.linalg.norm(axis)
        down = np.array([0.0, 0.0, -1.0])
        rotations = []
        for direction in (axis, -axis):
            x, y = (direction, np.cross(down, direction)) if closing_axis == 0 else (
                np.cross(direction, down), direction
            )
            rotations.append(np.column_stack((x, y, down)))
        orientation = max(rotations, key=lambda rotation: np.trace(hand_rot.T @ rotation))
        z_offset = (0.004, -0.002, 0.004, -0.002)[attempt]
        position = self.scene.sponge_center() - orientation @ pad_offset
        position[2] += z_offset
        return position, orientation

    def settled(self, target, orientation, contact):
        consecutive = 0
        for _ in range(60):
            self.command(target, orientation, True)
            if not self.scene.grasped():
                raise SetupError("Lost grasp while settling")
            correct_contact = self.scene.board_contact() == contact
            stable = correct_contact and self.scene.sponge_stationary()
            consecutive = consecutive + 1 if stable else 0
            if consecutive >= SETTLE_STEPS:
                return
        raise SetupError("Could not maintain the requested contact and low velocity while settling")

    def prepare(self, condition, attempt):
        mode = self.controller._goal_update_mode
        self.controller.set_goal_update_mode("achieved")
        try:
            pinch, orientation = self.pinch_pose(attempt)
            up = np.array([0.0, 0.0, 1.0])
            self.move(pinch + 0.12 * up, orientation, False, stage="approach")
            self.move(pinch, orientation, False, stage="pinch alignment")
            for _ in range(20):
                self.command(pinch, orientation, True)
            if not self.scene.grasped():
                raise SetupError("The sponge did not contact both finger pads during pinch")

            hand, _ = self.scene.hand_pose()
            self.move(hand + 0.15 * up, orientation, True, stage="lift", grasped=True)
            center_xy, board_top = self.scene.board_geometry()
            hand, _ = self.scene.hand_pose()
            above = hand.copy()
            above[:2] += center_xy - self.scene.sponge_center()[:2]
            above[2] += max(0.0, board_top + 0.07 - self.scene.sponge_bottom())
            self.move(above, orientation, True, stage="transport", grasped=True)

            if condition == "above_board":
                self.settled(above, orientation, contact=False)
            else:
                target = above.copy()
                floor = above[2] - (self.scene.sponge_bottom() - board_top) - 0.025
                for _ in range(100):
                    if self.scene.board_contact():
                        hand, _ = self.scene.hand_pose()
                        self.settled(hand - 0.003 * up, orientation, contact=True)
                        break
                    target[2] = max(floor, target[2] - 0.0025)
                    self.command(target, orientation, True)
                    if not self.scene.grasped():
                        raise SetupError("Lost grasp while lowering to board contact")
                else:
                    raise SetupError("Could not establish board contact within the lowering limit")
            return self.raw
        finally:
            self.controller.set_goal_update_mode(mode)


def validate_start(scene, condition):
    grasped, contact = scene.grasped(), scene.board_contact()
    if (grasped, contact) != (condition != "counter", condition == "on_board"):
        raise SetupError(f"Invalid {condition} handoff: grasped={grasped}, board_contact={contact}")
    if not scene.sponge_stationary():
        raise SetupError("Sponge velocity was too high at handoff")
    if condition == "counter" and not scene.kitchen.check_contact(scene.sponge, scene.kitchen.counter):
        raise SetupError("The sponge is not resting on the counter at handoff")
    _, board_top = scene.board_geometry()
    clearance = scene.sponge_bottom() - board_top
    if condition != "counter":
        xy = scene.sponge_in_board_frame()[:2]
        if np.any(xy < scene.board_bbox[:, :2].min(axis=0)) or np.any(xy > scene.board_bbox[:, :2].max(axis=0)):
            raise SetupError("Sponge center is outside the board footprint at handoff")
        if condition == "above_board" and clearance < 0.03:
            raise SetupError("Above-board handoff requires at least 3 cm of board clearance")
    return dict(grasped=grasped, board_contact=contact, board_clearance_m=clearance)


class ScrubRolloutMetrics:
    def __init__(self, initial_height, assisted):
        self.initial_height = initial_height
        self.assisted = assisted
        self.steps = self.pickup_streak = self.contact_streak = self.max_contact_streak = 0
        self.contact_steps = self.direction_reversals = 0
        self.tangential_distance_m = 0.0
        self.first_open_command_step = self.first_grasp_loss_step = self.first_pickup_step = None
        self.first_native_success_step = None
        self.grasped = assisted
        self.previous_xy = self.stroke_anchor = self.stroke_direction = None

    def update(self, scene, action, native_success):
        self.steps += 1
        if action[11] < 0.5 and self.first_open_command_step is None:
            self.first_open_command_step = self.steps
        grasped = scene.grasped()
        if self.grasped and not grasped and self.first_grasp_loss_step is None:
            self.first_grasp_loss_step = self.steps
        self.grasped = grasped

        lift = scene.pose(scene.sponge_id)[0][2] - self.initial_height
        self.pickup_streak = self.pickup_streak + 1 if grasped and lift >= PICKUP_LIFT_M else 0
        if not self.assisted and self.pickup_streak >= PICKUP_HOLD_STEPS and self.first_pickup_step is None:
            self.first_pickup_step = self.steps
        if native_success and self.first_native_success_step is None:
            self.first_native_success_step = self.steps

        if grasped and scene.board_contact():
            self.contact_steps += 1
            self.contact_streak += 1
            self.max_contact_streak = max(self.max_contact_streak, self.contact_streak)
            self._track_stroke(scene.sponge_in_board_frame()[:2])
        else:
            self.contact_streak = 0
            self.previous_xy = self.stroke_anchor = self.stroke_direction = None

    def _track_stroke(self, xy):
        if self.previous_xy is None:
            self.previous_xy = self.stroke_anchor = xy.copy()
            return
        self.tangential_distance_m += float(np.linalg.norm(xy - self.previous_xy))
        self.previous_xy = xy.copy()
        vector = xy - self.stroke_anchor
        length = np.linalg.norm(vector)
        if length >= REVERSAL_STROKE_M:
            direction = vector / length
            if self.stroke_direction is not None and np.dot(self.stroke_direction, direction) <= -0.5:
                self.direction_reversals += 1
            self.stroke_anchor = xy.copy()
            self.stroke_direction = direction

    def summary(self):
        return dict(
            steps=self.steps,
            pickup_success=None if self.assisted else self.first_pickup_step is not None,
            first_pickup_step=self.first_pickup_step,
            grasped_board_contact_steps=self.contact_steps,
            longest_grasped_board_contact_streak=self.max_contact_streak,
            tangential_contact_distance_m=self.tangential_distance_m,
            stroke_direction_reversals=self.direction_reversals,
            first_open_command_step=self.first_open_command_step,
            first_grasp_loss_step=self.first_grasp_loss_step,
            early_grasp_loss=bool(self.first_grasp_loss_step is not None and self.first_grasp_loss_step <= 20),
            native_success=self.first_native_success_step is not None,
            first_native_success_step=self.first_native_success_step,
        )
