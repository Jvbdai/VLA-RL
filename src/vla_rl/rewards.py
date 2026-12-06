"""Task shaping from simulator state; privileged residual inputs are explicitly configured.

Contract shared by every reward in this file:

    reward = 5 * signed progress + 10 * success (paid ONCE per episode) - action_weight * ||correction||^2

The success bonus is latched per episode (``bonus_paid``).  Previously it was paid
on every step while ``success`` stayed true, which is only correct if the
environment terminates the episode on success.  ``ResidualEnv`` also terminates on
success by default; the latch makes the reward safe either way.

``correction`` is whatever ``ResidualEnv`` passes in, which is the EXECUTED residual
(normalized actor output times ``--scale``).  ``train_residual.py`` therefore divides
``--action-weight`` by ``scale**2`` so that the flag keeps its meaning on the
normalized [-1, 1] actor output.  The worst-case discounted cost of a sustained
full-magnitude residual is then ``action_weight * dim / (1 - gamma)``; keep it well
below the ~15 points of task reward unless you want the penalty to dominate.
"""

import numpy as np

PROGRESS_SCALE = 5.0
SUCCESS_BONUS = 10.0
DEFAULT_ACTION_WEIGHT = 0.01
OPEN_THRESHOLD = 0.05
CLOSE_THRESHOLD = 0.005

# Keys of the ``terms`` dict that are summed into the scalar reward.  Every other
# key (door_openness, shaped_openness, ...) is diagnostic only.
REWARD_TERM_KEYS = (
    "progress",
    "success_bonus",
    "residual_cost",
    "reach_progress",
    "behind_progress",
    "contact_bonus",
    "openness_penalty",
)

_GEOM_SPHERE = 2
_GEOM_BOX = 6


def _total(terms):
    return float(sum(terms[key] for key in REWARD_TERM_KEYS if key in terms))


def _joint_values(kitchen, joint_names, label="door"):
    """Normalized joint openness in [0, 1], one entry per joint."""
    if not joint_names:
        raise ValueError(f"no {label} joints found")
    states = kitchen.fxtr.get_joint_state(env=kitchen, joint_names=joint_names)
    values = np.asarray([states[name] for name in joint_names], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite {label} joint state")
    return np.clip(values, 0.0, 1.0)


def _mean_joint_openness(kitchen, joint_names, label="door"):
    return float(_joint_values(kitchen, joint_names, label).mean())


def _descendant_body_ids(model, root_body_id: int) -> set[int]:
    bodies = {int(root_body_id)}
    changed = True
    while changed:
        changed = False
        for body_id in range(int(model.nbody)):
            if body_id not in bodies and int(model.body_parentid[body_id]) in bodies:
                bodies.add(body_id)
                changed = True
    return bodies


class _ProgressReward:
    """Shared bookkeeping: action cost and the once-per-episode success bonus."""

    def __init__(self, action_weight: float = DEFAULT_ACTION_WEIGHT):
        if action_weight < 0:
            raise ValueError("action_weight must be nonnegative")
        self.action_weight = float(action_weight)
        self.previous = 0.0
        self.bonus_paid = False

    def _start_episode(self):
        self.bonus_paid = False

    def _success_bonus(self, success) -> float:
        if bool(success) and not self.bonus_paid:
            self.bonus_paid = True
            return SUCCESS_BONUS
        return 0.0

    def _residual_cost(self, correction) -> float:
        return -self.action_weight * float(np.square(correction).sum())


class CloseFridgeReward(_ProgressReward):
    """Signed closure progress + one-time success bonus - residual cost, plus optional shaping.

    Always on:
    - progress: 5 * (phi(previous) - phi(current)) with ``phi(o) = o ** closure_power``
      applied to the shaped openness ``o = (1 - w) * mean(doors) + w * max(doors)``
      (``w = max_door_weight``; library defaults are w=0 and power=1, i.e. the plain linear
      mean, and train_residual.py passes 0.5 / 0.5).
    - success_bonus: +10 the first time success is observed in an episode.
    - residual_cost: -action_weight * ||correction||^2.

    Optional shaping (all disabled when the weight is 0):
    - reach_weight: potential-based hand-to-door-surface approach shaping.
    - behind_weight: signed wrap-around progress ``behind_weight * (Phi(s') - Phi(s))``
      with ``Phi(s) = mean(1 / (1 + d_wrap / 0.30))`` in (0, 1] (closed doors = 1.0).
      Zero drift while hovering anywhere, penalizes slipping off the back face, and
      telescopes cleanly.
    - contact_bonus: ONE-TIME bonus the first time the gripper touches a door geom while open.
    - openness_penalty: per-step -w * openness (off by default).
    """

    def __init__(
        self,
        action_weight: float = DEFAULT_ACTION_WEIGHT,
        reach_weight: float = 0.0,
        behind_weight: float = 0.0,
        contact_bonus: float = 0.0,
        openness_penalty: float = 0.0,
        gamma: float = 0.99,
        max_door_weight: float = 0.0,
        closure_power: float = 1.0,
    ):
        super().__init__(action_weight)
        if not 0.0 <= max_door_weight <= 1.0:
            raise ValueError("max_door_weight must be in [0, 1]")
        if not 0.0 < closure_power <= 1.0:
            raise ValueError("closure_power must be in (0, 1]")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if min(reach_weight, behind_weight, contact_bonus, openness_penalty) < 0:
            raise ValueError("shaping weights must be nonnegative")
        self.reach_weight = float(reach_weight)
        self.behind_weight = float(behind_weight)
        self.contact_bonus = float(contact_bonus)
        self.openness_penalty = float(openness_penalty)
        self.gamma = float(gamma)
        self.max_door_weight = float(max_door_weight)
        self.closure_power = float(closure_power)
        self.previous_potential = 0.0
        self.previous_behind_potential = 0.0
        self.contact_paid = False
        self._cached_model_id = None
        self._door_geoms: dict[str, tuple[int, list[int]]] = {}
        self._door_panel_geoms: dict[str, int | None] = {}
        self._door_close_signs: dict[str, float] = {}
        self._contact_target_ids: set[int] = set()
        self._gripper_geom_ids: set[int] = set()

    # ------------------------------------------------------------------ state
    @staticmethod
    def door_values(env):
        """Per-door normalized openness in [0, 1]."""
        kitchen = env.unwrapped._env.env
        if getattr(env.unwrapped, "task", None) != "CloseFridge":
            raise ValueError("CloseFridgeReward only supports CloseFridge")
        return _joint_values(kitchen, kitchen.fxtr._fridge_door_joint_names, "fridge door")

    @staticmethod
    def openness(env):
        """Mean door openness (diagnostic / logging value)."""
        return float(CloseFridgeReward.door_values(env).mean())

    def _phi(self, openness: float) -> float:
        return float(openness) ** self.closure_power

    def _shaped_openness(self, env):
        values = self.door_values(env)
        mean, worst = float(values.mean()), float(values.max())
        shaped = (1.0 - self.max_door_weight) * mean + self.max_door_weight * worst
        return shaped, mean, worst

    # ------------------------------------------------------------- geometry
    def _ensure_geom_cache(self, kitchen, names):
        sim = kitchen.sim
        model_id = id(sim.model)
        if self._cached_model_id == model_id:
            return
        states = kitchen.fxtr.get_joint_state(env=kitchen, joint_names=names)
        door_geoms = {}
        panel_geoms = {}
        close_signs = {}
        for name in names:
            joint_id = sim.model.joint_name2id(name)
            root_body = int(sim.model.jnt_bodyid[joint_id])
            bodies = _descendant_body_ids(sim.model, root_body)
            contact_gids = [
                gid
                for gid in range(int(sim.model.ngeom))
                if int(sim.model.geom_bodyid[gid]) in bodies
                and (int(sim.model.geom_contype[gid]) != 0 or int(sim.model.geom_conaffinity[gid]) != 0)
            ]
            all_gids = contact_gids or [
                gid
                for gid in range(int(sim.model.ngeom))
                if int(sim.model.geom_bodyid[gid]) in bodies
            ]
            door_geoms[name] = (root_body, all_gids)

            # Identify the main flat door panel box geom for behind-the-door shaping.
            panel_gid = None
            best_vol = -1.0
            for gid in range(int(sim.model.ngeom)):
                if int(sim.model.geom_bodyid[gid]) not in bodies:
                    continue
                if int(sim.model.geom_type[gid]) != _GEOM_BOX:
                    continue
                gname = sim.model.geom_id2name(gid) or ""
                if "door_main" in gname:
                    panel_gid = gid
                    break
                vol = float(np.prod(sim.model.geom_size[gid]))
                if vol > best_vol:
                    best_vol, panel_gid = vol, gid
            panel_geoms[name] = panel_gid

            # Determine whether decreasing or increasing joint qpos closes the door.
            q_lo, q_hi = map(float, sim.model.jnt_range[joint_id])
            q_cur = float(sim.data.get_joint_qpos(name))
            openness = float(np.clip(states[name], 0.0, 1.0))
            span = q_hi - q_lo
            if abs(span) > 1e-6:
                err_pos = abs((q_cur - q_lo) / span - openness)
                err_neg = abs((q_hi - q_cur) / span - openness)
                close_signs[name] = -1.0 if err_pos <= err_neg else 1.0
            else:
                close_signs[name] = -1.0

        # Contact is judged against the DOOR geoms, not the whole fridge fixture:
        # touching the fridge body or shelves does not help close the door.
        door_ids = {gid for _, gids in door_geoms.values() for gid in gids}
        fixture = getattr(kitchen, "fxtr", None)
        fixture_ids = (
            {int(sim.model.geom_name2id(n)) for n in fixture.contact_geoms}
            if fixture is not None and getattr(fixture, "contact_geoms", None)
            else set()
        )
        gripper_ids = set()
        for robot in getattr(kitchen, "robots", ()):
            for gripper in robot.gripper.values():
                gripper_ids.update(
                    int(sim.model.geom_name2id(n)) for n in gripper.contact_geoms
                )

        self._door_geoms = door_geoms
        self._door_panel_geoms = panel_geoms
        self._door_close_signs = close_signs
        self._contact_target_ids = door_ids or fixture_ids
        self._gripper_geom_ids = gripper_ids
        self._cached_model_id = model_id

    @staticmethod
    def _geom_surface_distance(sim, gid: int, point) -> float:
        """Distance from ``point`` to the geom surface (exact for boxes/spheres)."""
        center = np.asarray(sim.data.geom_xpos[gid], dtype=np.float64)
        gtype = int(sim.model.geom_type[gid])
        size = np.asarray(sim.model.geom_size[gid], dtype=np.float64)
        if gtype == _GEOM_BOX:
            rot = np.asarray(sim.data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
            local = rot.T @ (point - center)
            return float(np.linalg.norm(np.maximum(np.abs(local) - size[:3], 0.0)))
        dist = float(np.linalg.norm(point - center))
        if gtype == _GEOM_SPHERE:
            return max(dist - float(size[0]), 0.0)
        return dist

    def _reach_potential(self, env) -> float:
        """Phi(s) = -mean over doors of (door is open) * hand-to-door-surface distance."""
        kitchen = env.unwrapped._env.env
        names = sorted(kitchen.fxtr._fridge_door_joint_names)
        self._ensure_geom_cache(kitchen, names)
        sim = kitchen.sim
        site = kitchen.robots[0].eef_site_id["right"]
        hand_pos = np.asarray(sim.data.site_xpos[site], dtype=np.float64)
        states = kitchen.fxtr.get_joint_state(env=kitchen, joint_names=names)
        total = 0.0
        for name in names:
            if float(np.clip(states[name], 0.0, 1.0)) <= OPEN_THRESHOLD:
                continue
            root_body, gids = self._door_geoms[name]
            if gids:
                dist = min(self._geom_surface_distance(sim, gid, hand_pos) for gid in gids)
            else:
                pt = np.asarray(sim.data.body_xpos[root_body], dtype=np.float64)
                dist = float(np.linalg.norm(pt - hand_pos))
            total += dist
        potential = -total / max(len(names), 1)
        if not np.isfinite(potential):
            raise ValueError("nonfinite reach potential")
        return float(potential)

    def _door_behind_distance(self, sim, name: str, hand_pos) -> float:
        """Continuous 2D geodesic wrap-around distance around the door's free edge to its back push face."""
        gid = self._door_panel_geoms.get(name)
        if gid is None:
            root_body, gids = self._door_geoms[name]
            if gids:
                return min(self._geom_surface_distance(sim, g, hand_pos) for g in gids)
            pt = np.asarray(sim.data.body_xpos[root_body], dtype=np.float64)
            return float(np.linalg.norm(pt - hand_pos))

        jid = sim.model.joint_name2id(name)
        anchor = np.asarray(sim.data.xanchor[jid], dtype=np.float64)
        axis = np.asarray(sim.data.xaxis[jid], dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-6)

        center = np.asarray(sim.data.geom_xpos[gid], dtype=np.float64)
        rot = np.asarray(sim.data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        half = np.asarray(sim.model.geom_size[gid], dtype=np.float64)

        r_vec = center - anchor
        r_vec = r_vec - np.dot(r_vec, axis) * axis
        r_hat = r_vec / max(float(np.linalg.norm(r_vec)), 1e-6)

        push_dir = np.cross(self._door_close_signs[name] * axis, r_hat)
        push_dir = push_dir / max(float(np.linalg.norm(push_dir)), 1e-6)

        hw = float(np.sum(np.abs(rot.T @ r_hat) * half))
        ht = float(np.sum(np.abs(rot.T @ push_dir) * half))

        rel = hand_pos - center
        r = float(np.dot(rel, r_hat))
        n = float(np.dot(rel, push_dir))
        dz = max(0.0, abs(float(rel[2])) - 0.15)

        r_target = 0.55 * hw
        n_target = -(ht + 0.06)
        r_edge = hw + 0.08

        # If the straight line from (r, n) to the back target crosses the door ray {n=0, r <= r_edge},
        # bend the path continuously around the free-edge corner (r_edge, 0).
        if n > 0.0:
            r_int = (n * r_target - n_target * r) / (n - n_target)
            if r_int <= r_edge:
                d_to_edge = float(np.hypot(r - r_edge, n))
                d_edge_to_target = float(np.hypot(r_edge - r_target, -n_target))
                return float(np.hypot(d_to_edge + d_edge_to_target, dz))
        return float(np.sqrt((r - r_target) ** 2 + (n - n_target) ** 2 + dz ** 2))

    def _behind_potential(self, env) -> float:
        """Phi(s) = mean over doors of 1 / (1 + d_wrap / 0.30) in (0, 1], with closed doors = 1.0."""
        kitchen = env.unwrapped._env.env
        names = sorted(kitchen.fxtr._fridge_door_joint_names)
        self._ensure_geom_cache(kitchen, names)
        sim = kitchen.sim
        site = kitchen.robots[0].eef_site_id["right"]
        hand_pos = np.asarray(sim.data.site_xpos[site], dtype=np.float64)
        states = kitchen.fxtr.get_joint_state(env=kitchen, joint_names=names)
        total = 0.0
        for name in names:
            if float(np.clip(states[name], 0.0, 1.0)) <= CLOSE_THRESHOLD:
                total += 1.0
                continue
            dist = self._door_behind_distance(sim, name, hand_pos)
            total += 1.0 / (1.0 + dist / 0.30)
        potential = total / max(len(names), 1)
        if not np.isfinite(potential):
            raise ValueError("nonfinite behind potential")
        return float(potential)

    def _has_gripper_door_contact(self, env) -> bool:
        kitchen = env.unwrapped._env.env
        names = sorted(kitchen.fxtr._fridge_door_joint_names)
        self._ensure_geom_cache(kitchen, names)
        sim = kitchen.sim
        for i in range(int(sim.data.ncon)):
            contact = sim.data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 in self._gripper_geom_ids and g2 in self._contact_target_ids) or (
                g2 in self._gripper_geom_ids and g1 in self._contact_target_ids
            ):
                return True
        return False

    # ------------------------------------------------------------ interface
    def reset(self, env):
        self._start_episode()
        self.contact_paid = False
        self._cached_model_id = None
        self.previous = self._shaped_openness(env)[0]
        self.previous_potential = self._reach_potential(env) if self.reach_weight > 0.0 else 0.0
        self.previous_behind_potential = (
            self._behind_potential(env) if self.behind_weight > 0.0 else 0.0
        )

    def step(self, env, success, correction):
        current, mean_open, max_open = self._shaped_openness(env)
        terms = {
            "door_openness": mean_open,
            "door_openness_max": max_open,
            "shaped_openness": current,
            "progress": PROGRESS_SCALE * (self._phi(self.previous) - self._phi(current)),
            "success_bonus": self._success_bonus(success),
            "residual_cost": self._residual_cost(correction),
        }

        if self.reach_weight > 0.0:
            potential = self._reach_potential(env)
            terms["reach_potential"] = potential
            terms["reach_progress"] = self.reach_weight * (self.gamma * potential - self.previous_potential)
            self.previous_potential = potential

        if self.behind_weight > 0.0:
            behind_pot = self._behind_potential(env)
            terms["behind_potential"] = behind_pot
            terms["behind_progress"] = self.behind_weight * (
                behind_pot - self.previous_behind_potential
            )
            self.previous_behind_potential = behind_pot

        if self.contact_bonus > 0.0:
            first_touch = (
                not self.contact_paid
                and current > OPEN_THRESHOLD
                and self._has_gripper_door_contact(env)
            )
            if first_touch:
                self.contact_paid = True
            terms["contact_bonus"] = self.contact_bonus if first_touch else 0.0

        if self.openness_penalty > 0.0:
            terms["openness_penalty"] = -self.openness_penalty * current

        self.previous = current
        return _total(terms), terms


class OpenFridgeReward(_ProgressReward):
    """5 * signed mean door opening progress + 10 * success (once) - action_weight * ||delta||^2."""

    @staticmethod
    def openness(env):
        kitchen = env.unwrapped._env.env
        if getattr(env.unwrapped, "task", None) != "OpenFridge":
            raise ValueError("OpenFridgeReward only supports OpenFridge")
        names = kitchen.fxtr._fridge_door_joint_names
        return _mean_joint_openness(kitchen, names, label="fridge door")

    def reset(self, env):
        self._start_episode()
        self.previous = self.openness(env)

    def step(self, env, success, correction):
        current = self.openness(env)
        terms = {
            "door_openness": current,
            "progress": PROGRESS_SCALE * (current - self.previous),
            "success_bonus": self._success_bonus(success),
            "residual_cost": self._residual_cost(correction),
        }
        self.previous = current
        return _total(terms), terms


class OpenCabinetReward(_ProgressReward):
    """5 * signed mean cabinet door opening progress + 10 * success (once) - action_weight * ||delta||^2."""

    @staticmethod
    def openness(env):
        kitchen = env.unwrapped._env.env
        task = getattr(env.unwrapped, "task", None)
        if task not in ("OpenCabinet", "OpenSingleDoor", "OpenDoubleDoor"):
            raise ValueError(f"OpenCabinetReward does not support {task}")
        fxtr = kitchen.fxtr
        names = (
            getattr(fxtr, "door_joint_names", None)
            or getattr(fxtr, "_door_joint_names", None)
        )
        return _mean_joint_openness(kitchen, names, label="cabinet door")

    def reset(self, env):
        self._start_episode()
        self.previous = self.openness(env)

    def step(self, env, success, correction):
        current = self.openness(env)
        terms = {
            "door_openness": current,
            "progress": PROGRESS_SCALE * (current - self.previous),
            "success_bonus": self._success_bonus(success),
            "residual_cost": self._residual_cost(correction),
        }
        self.previous = current
        return _total(terms), terms


class PlaceDishInSinkReward(_ProgressReward):
    """5 * signed dish-to-sink 3D distance reduction + 10 * success (once) - action_weight * ||delta||^2."""

    @staticmethod
    def distance(env):
        kitchen = env.unwrapped._env.env
        obj_pos = None
        for key in ("obj", "dish", "item"):
            if hasattr(kitchen, "objects") and key in kitchen.objects:
                body_id = kitchen.obj_body_id[key]
                obj_pos = np.asarray(kitchen.sim.data.body_xpos[body_id], dtype=np.float64)
                break
        if obj_pos is None and hasattr(kitchen, "obj_body_id") and kitchen.obj_body_id:
            first_key = next(iter(kitchen.obj_body_id))
            obj_pos = np.asarray(
                kitchen.sim.data.body_xpos[kitchen.obj_body_id[first_key]], dtype=np.float64
            )
        sink = getattr(kitchen, "sink", None) or getattr(kitchen, "fxtr", None)
        if obj_pos is None or sink is None or not hasattr(sink, "pos"):
            raise ValueError("unable to resolve dish and sink positions")
        sink_pos = np.asarray(sink.pos, dtype=np.float64)
        dist = float(np.linalg.norm(obj_pos - sink_pos))
        if not np.isfinite(dist):
            raise ValueError("nonfinite dish-to-sink distance")
        return dist

    def reset(self, env):
        self._start_episode()
        self.previous = self.distance(env)

    def step(self, env, success, correction):
        current = self.distance(env)
        terms = {
            "dish_to_sink_distance": current,
            "progress": PROGRESS_SCALE * (self.previous - current),
            "success_bonus": self._success_bonus(success),
            "residual_cost": self._residual_cost(correction),
        }
        self.previous = current
        return _total(terms), terms


REWARD_BY_TASK = {
    "CloseFridge": CloseFridgeReward,
    "OpenFridge": OpenFridgeReward,
    "OpenCabinet": OpenCabinetReward,
    "PlaceDishInSink": PlaceDishInSinkReward,
}


def make_reward(
    task: str,
    action_weight: float = DEFAULT_ACTION_WEIGHT,
    reach_weight: float = 0.0,
    behind_weight: float = 0.0,
    contact_bonus: float = 0.0,
    openness_penalty: float = 0.0,
    gamma: float = 0.99,
    max_door_weight: float = 0.0,
    closure_power: float = 1.0,
    loading_reward: str = "proxy",
):
    if task == "CloseToasterOvenDoor":
        from vla_rl.task_interfaces import ToasterDoorReward
        return ToasterDoorReward(action_weight)
    if task in ("SlideDishwasherRack", "LoadDishwasher", "ScrubCuttingBoard"):
        from vla_rl.task_interfaces import TaskProgressReward
        return TaskProgressReward(task, action_weight, loading_reward=loading_reward, gamma=gamma)
    if loading_reward != "proxy":
        raise ValueError("loading_reward applies to LoadDishwasher only")
    if task not in REWARD_BY_TASK:
        raise ValueError(f"Unsupported task {task!r}; expected one of {sorted(REWARD_BY_TASK)}")
    if task == "CloseFridge":
        return CloseFridgeReward(
            action_weight=action_weight,
            reach_weight=reach_weight,
            behind_weight=behind_weight,
            contact_bonus=contact_bonus,
            openness_penalty=openness_penalty,
            gamma=gamma,
            max_door_weight=max_door_weight,
            closure_power=closure_power,
        )
    return REWARD_BY_TASK[task](action_weight=action_weight)
