"""Object-Centric Residual RL (Kim et al., 2026) adapted for RoboCasa CloseFridge and LoadDishwasher.

Implements:
- PoseFaultInjector: deterministic per-episode 6-DoF pose corruption with
  error-calibrated, silent (Appendix A.11 overconfident failure), or noisy
  confidence reporting for evaluating Algorithm 2 confidence gating.
- ObjectCentricPoseObservation: shared 6-DoF [p_rel(3), q_rel_wxyz(4)] slot observation
  with hierarchical uniform pose noise + stochastic dropout (Algorithm 1, Eq. 4-5)
  and confidence-gated dropout (Algorithm 2, lines 7-9).
- ObjectCentricFridgeObservation: fridge doors (2 slots = 14 dims).
- ObjectCentricDishwasherObservation: LoadDishwasher cup, bowl, top rack, door
  (4 slots = 28 dims).
- ObjectCentricRackObservation: SlideDishwasherRack top rack, door (2 slots = 14 dims).
- ClippedGaussianActionNoise: Algorithm 1 line 11 exploration noise.
- NStepReplayBuffer: n-step TD returns (Table 5: n=3) with timeout bootstrapping.
- ObjectCentricResidualTD3: SB3 TD3 subclass with 512/1024 MLPs, separate actor/critic
  LRs, residual action L2 regularization, critic warmup, offline base-VLA rollout
  mixing, and combined action critic updates (a_t = a_base (+) delta_t).
- StagedCloseFridgeReward: optional [0, 1] state-based staged reward (fixed horizon)
  or [-1, 1] true potential-based shaping (gamma * Phi(s') - Phi(s)).
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import Any, Callable, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import TD3
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import ActionNoise
from stable_baselines3.common.utils import polyak_update

# In ResidualEnv._observation: proprio(0:16), base_action(16:28), chunk_pos(28:29).
# compose_action modifies base_action[5:11], which lives at obs[:, 21:27].
BASE_ARM_SLICE = slice(21, 27)

POSE_FAULT_MODES = (
    "none",
    "jitter",
    "bias",
    "freeze",
    "occlusion",
    "wrong_object",
    "dropout",
)

POSE_CONF_MODES = (
    "calibrated",
    "silent",
    "noisy",
)


# ---------------------------------------------------------------------------
# Quaternion & Rotation Utilities (wxyz convention, canonicalized w >= 0)
# ---------------------------------------------------------------------------
def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z] with w >= 0."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array(
            [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s],
            dtype=np.float64,
        )
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array(
            [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s],
            dtype=np.float64,
        )
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array(
            [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s],
            dtype=np.float64,
        )
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array(
            [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s],
            dtype=np.float64,
        )
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    if q[0] < 0.0:
        q = -q
    return q.astype(np.float32)


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )


def _canonical_quat_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    if q[0] < 0.0:
        q = -q
    return q.astype(np.float32)


def _quat_angle_rad(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic angular distance in radians between two unit quaternions."""
    dot = float(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0))
    return float(2.0 * np.arccos(dot))


def _random_small_quat_wxyz(rng: np.random.Generator, max_angle_rad: float) -> np.ndarray:
    """Eq. 4: sample small random rotation with magnitude drawn from U(0, sigma_q_max)."""
    sigma_q = float(rng.uniform(0.0, max_angle_rad))
    angle = float(rng.uniform(-sigma_q, sigma_q))
    axis = rng.normal(size=3)
    norm = float(np.linalg.norm(axis))
    axis = axis / norm if norm > 1e-8 else np.array([0.0, 0.0, 1.0])
    half = 0.5 * angle
    return np.array([np.cos(half), *(axis * np.sin(half))], dtype=np.float32)


def _fixed_angle_quat_wxyz(rng: np.random.Generator, angle_rad: float) -> np.ndarray:
    axis = rng.normal(size=3)
    norm = float(np.linalg.norm(axis))
    axis = axis / norm if norm > 1e-8 else np.array([0.0, 0.0, 1.0])
    half = 0.5 * float(angle_rad)
    return _canonical_quat_wxyz(np.array([np.cos(half), *(axis * np.sin(half))], dtype=np.float32))


# ---------------------------------------------------------------------------
# Evaluation Pose Fault Injector (Error-Calibrated, Silent, & Noisy Confidence)
# ---------------------------------------------------------------------------
class PoseFaultInjector:
    """Injects 6-DoF pose estimator faults and computes confidence from actual error.

    Fault modes:
    - none: clean pose.
    - jitter: high-variance per-step noise (10x training augmentation).
    - bias: persistent per-episode translation/rotation drift.
    - freeze: stale pose frozen after `freeze_after` steps (confidence drops as
      the frozen pose actually diverges from the true door pose).
    - occlusion: intermittent heavy noise with probability `fault_prob`.
    - wrong_object: persistent mis-tracked pose from another scene object.
    - dropout: intermittent estimator blank-outs returning zeros.

    Confidence modes:
    - calibrated: exp(-(pos_err / pos_scale + rot_err / rot_scale)) from realized
      physical error (0.0 on explicit estimator dropout).
    - silent: reports high confidence (0.95) even when corrupted, bypassing the
      confidence gate (models Kim et al. Appendix A.11 silent pose failures).
    - noisy: calibrated confidence + N(0, confidence_noise), clipped to [0, 1],
      producing realistic false positives and false negatives at the gate.
    """

    def __init__(
        self,
        mode: str = "none",
        *,
        severity: float = 1.0,
        fault_prob: float = 0.35,
        freeze_after: int = 30,
        confidence_mode: str = "calibrated",
        confidence_noise: float = 0.15,
        pos_conf_scale: float = 0.04,
        rot_conf_scale: float = 0.35,
        seed: int | None = None,
    ):
        if mode not in POSE_FAULT_MODES:
            raise ValueError(f"Unknown pose fault mode {mode!r}; expected one of {POSE_FAULT_MODES}")
        if confidence_mode not in POSE_CONF_MODES:
            raise ValueError(f"Unknown confidence_mode {confidence_mode!r}; expected one of {POSE_CONF_MODES}")
        if severity < 0.0 or confidence_noise < 0.0:
            raise ValueError("severity and confidence_noise must be nonnegative")
        if pos_conf_scale <= 0.0 or rot_conf_scale <= 0.0:
            raise ValueError("pos_conf_scale and rot_conf_scale must be positive")
        if not 0.0 <= fault_prob <= 1.0:
            raise ValueError("fault_prob must lie in [0, 1]")
        if freeze_after < 0:
            raise ValueError("freeze_after must be nonnegative")

        self.mode = str(mode)
        self.severity = float(severity)
        self.fault_prob = float(fault_prob)
        self.freeze_after = int(freeze_after)
        self.confidence_mode = str(confidence_mode)
        self.confidence_noise = float(confidence_noise)
        self.pos_conf_scale = float(pos_conf_scale)
        self.rot_conf_scale = float(rot_conf_scale)
        self.rng = np.random.default_rng(seed)

        self._step = 0
        self._frozen_pose: np.ndarray | None = None
        self._bias_p: np.ndarray | None = None
        self._bias_q: list[np.ndarray] | None = None
        self._wrong_pose: np.ndarray | None = None

        self.last_pos_error_m: float = 0.0
        self.last_rot_error_rad: float = 0.0
        self.last_calibrated_confidence: float = 1.0

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._step = 0
        self._frozen_pose = None
        self._bias_p = None
        self._bias_q = None
        self._wrong_pose = None
        self.last_pos_error_m = 0.0
        self.last_rot_error_rad = 0.0
        self.last_calibrated_confidence = 1.0

    @staticmethod
    def _is_active(slot: np.ndarray) -> bool:
        return float(np.linalg.norm(slot[3:])) >= 0.5

    def _corrupt_jitter(self, poses: np.ndarray, pos_scale: float, rot_scale: float) -> np.ndarray:
        out = poses.copy()
        for i in range(out.shape[0]):
            if not self._is_active(out[i]):
                continue
            out[i, :3] += self.rng.normal(0.0, pos_scale, size=3).astype(np.float32)
            eps_q = _fixed_angle_quat_wxyz(self.rng, float(self.rng.normal(0.0, rot_scale)))
            out[i, 3:] = _canonical_quat_wxyz(quat_mul_wxyz(out[i, 3:], eps_q))
        return out

    def _realized_error(self, clean: np.ndarray, corrupted: np.ndarray) -> tuple[float, float]:
        max_pos_err = 0.0
        max_rot_err = 0.0
        for i in range(clean.shape[0]):
            if not self._is_active(clean[i]):
                continue
            max_pos_err = max(max_pos_err, float(np.linalg.norm(corrupted[i, :3] - clean[i, :3])))
            if self._is_active(corrupted[i]):
                max_rot_err = max(max_rot_err, _quat_angle_rad(clean[i, 3:], corrupted[i, 3:]))
            else:
                max_rot_err = max(max_rot_err, float(np.pi))
        return max_pos_err, max_rot_err

    def _report_confidence(self, clean: np.ndarray, out: np.ndarray, *, explicit_dropout: bool) -> float:
        pos_err, rot_err = self._realized_error(clean, out)
        self.last_pos_error_m = pos_err
        self.last_rot_error_rad = rot_err

        if explicit_dropout:
            calibrated = 0.0
        else:
            calibrated = float(np.exp(-(pos_err / self.pos_conf_scale + rot_err / self.rot_conf_scale)))
        self.last_calibrated_confidence = calibrated

        if self.confidence_mode == "calibrated":
            return calibrated
        if self.confidence_mode == "silent":
            # Overconfident estimator: reports high confidence regardless of error.
            return 0.95
        if self.confidence_mode == "noisy":
            noisy = calibrated + float(self.rng.normal(0.0, self.confidence_noise))
            return float(np.clip(noisy, 0.0, 1.0))
        raise RuntimeError(f"Unhandled confidence_mode: {self.confidence_mode}")

    def __call__(self, poses: np.ndarray) -> tuple[np.ndarray, float]:
        self._step += 1
        out = poses.copy()
        explicit_dropout = False

        if self.mode == "none" or self.severity == 0.0:
            conf = self._report_confidence(poses, out, explicit_dropout=False)
            return out, conf

        if self.mode == "jitter":
            out = self._corrupt_jitter(out, 0.05 * self.severity, 0.40 * self.severity)
        elif self.mode == "bias":
            if self._bias_p is None:
                dirs = self.rng.normal(size=(out.shape[0], 3))
                norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
                self._bias_p = (dirs / norms * (0.12 * self.severity)).astype(np.float32)
                self._bias_q = [
                    _fixed_angle_quat_wxyz(self.rng, 0.50 * self.severity) for _ in range(out.shape[0])
                ]
            for i in range(out.shape[0]):
                if not self._is_active(out[i]):
                    continue
                out[i, :3] += self._bias_p[i]
                out[i, 3:] = _canonical_quat_wxyz(quat_mul_wxyz(out[i, 3:], self._bias_q[i]))
        elif self.mode == "freeze":
            if self._step > self.freeze_after:
                if self._frozen_pose is None:
                    self._frozen_pose = out.copy()
                out = self._frozen_pose.copy()
        elif self.mode == "occlusion":
            if self.rng.random() < self.fault_prob:
                out = self._corrupt_jitter(out, 0.15 * self.severity, 1.0 * self.severity)
        elif self.mode == "wrong_object":
            if self._wrong_pose is None:
                wrong = np.zeros_like(out)
                for i in range(out.shape[0]):
                    if not self._is_active(out[i]):
                        continue
                    wrong[i, :3] = self.rng.uniform(-0.6, 0.6, size=3).astype(np.float32) * self.severity
                    wrong[i, 3:] = _canonical_quat_wxyz(self.rng.normal(size=4).astype(np.float32))
                self._wrong_pose = wrong
            out = self._wrong_pose.copy()
        elif self.mode == "dropout":
            if self.rng.random() < self.fault_prob:
                out = np.zeros_like(out)
                explicit_dropout = True
        else:
            raise RuntimeError(f"Unhandled pose fault mode: {self.mode}")

        conf = self._report_confidence(poses, out, explicit_dropout=explicit_dropout)
        return out, conf


def _hand_frame(kitchen) -> tuple[np.ndarray, np.ndarray]:
    sim = kitchen.sim
    site = kitchen.robots[0].eef_site_id["right"]
    hand_pos = np.asarray(sim.data.site_xpos[site], dtype=np.float64)
    hand_rot = np.asarray(sim.data.site_xmat[site], dtype=np.float64).reshape(3, 3)
    return hand_pos, hand_rot


def _hand_relative_slot(kitchen, body: int, hand_pos: np.ndarray, hand_rot: np.ndarray) -> np.ndarray:
    """[p_rel(3), q_rel_wxyz(4)] of a MuJoCo body expressed in the right-hand frame."""
    sim = kitchen.sim
    body_pos = np.asarray(sim.data.body_xpos[body], dtype=np.float64)
    body_rot = np.asarray(sim.data.body_xmat[body], dtype=np.float64).reshape(3, 3)
    slot = np.zeros(7, dtype=np.float32)
    slot[:3] = (hand_rot.T @ (body_pos - hand_pos)).astype(np.float32)
    slot[3:] = rotmat_to_quat_wxyz(hand_rot.T @ body_rot)
    return slot


# ---------------------------------------------------------------------------
# Object-Centric 6-DoF Pose Observation (Alg. 1 POSEAUGMENT + Alg. 2 Gate)
# ---------------------------------------------------------------------------
class ObjectCentricPoseObservation:
    """Shared 6-DoF slot observation (n_slots x 7 dims); subclasses supply raw poses.

    Each slot is [p_rel(3), q_rel_wxyz(4)] expressed in the right-hand frame
    (strictly pose-only without privileged joint velocity). Missing slots are zero.

    - Training (augment=True): applies hierarchical uniform position/orientation noise
      (Eq. 4, Appendix A.6) and stochastic full-pose dropout (Eq. 5, rho_drop=0.1).
    - Deployment/Eval (augment=False): applies optional fault injection and
      confidence-gated dropout (Algorithm 2, lines 7-9: if c_t < tau_c, zero pose).
    """

    n_slots = 0
    size = 0
    schema = ""

    def __init__(
        self,
        *,
        augment: bool = False,
        sigma_p_max: float = 0.005,
        sigma_q_max: float = 0.1,
        dropout_prob: float = 0.1,
        confidence_threshold: float = 0.5,
        use_confidence_gate: bool = False,
        confidence_provider: Callable[[Any], float] | None = None,
        pose_fault_injector: Callable[[np.ndarray], tuple[np.ndarray, float]] | None = None,
        seed: int | None = None,
    ):
        if sigma_p_max < 0 or sigma_q_max < 0:
            raise ValueError("Pose noise maxima must be nonnegative")
        if not 0.0 <= dropout_prob <= 1.0:
            raise ValueError("dropout_prob must lie in [0, 1]")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must lie in [0, 1]")

        self.augment = bool(augment)
        self.sigma_p_max = float(sigma_p_max)
        self.sigma_q_max = float(sigma_q_max)
        self.dropout_prob = float(dropout_prob)
        self.confidence_threshold = float(confidence_threshold)
        self.use_confidence_gate = bool(use_confidence_gate)
        self.confidence_provider = confidence_provider
        self.pose_fault_injector = pose_fault_injector
        self.rng = np.random.default_rng(seed)

        self.last_confidence: float = 1.0
        self.last_dropped: bool = False
        self.last_pos_error_m: float = 0.0
        self.last_rot_error_rad: float = 0.0

    def reset(self, seed: int | None = None) -> None:
        """Reset episode-level state (RNG and any stateful pose fault injector)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.last_confidence = 1.0
        self.last_dropped = False
        self.last_pos_error_m = 0.0
        self.last_rot_error_rad = 0.0
        if self.pose_fault_injector is not None and hasattr(self.pose_fault_injector, "reset"):
            self.pose_fault_injector.reset(seed=seed)

    def _raw_poses(self, env) -> np.ndarray:
        raise NotImplementedError

    def _augment_poses(self, poses: np.ndarray) -> np.ndarray:
        if self.dropout_prob > 0.0 and self.rng.random() < self.dropout_prob:
            self.last_dropped = True
            return np.zeros((self.n_slots, 7), dtype=np.float32)

        self.last_dropped = False
        out = poses.copy()
        for i in range(self.n_slots):
            if float(np.linalg.norm(out[i, 3:])) < 0.5:
                continue
            if self.sigma_p_max > 0.0:
                sigma_p = float(self.rng.uniform(0.0, self.sigma_p_max))
                out[i, :3] += self.rng.uniform(-sigma_p, sigma_p, size=3).astype(np.float32)
            if self.sigma_q_max > 0.0:
                eps_q = _random_small_quat_wxyz(self.rng, self.sigma_q_max)
                out[i, 3:] = _canonical_quat_wxyz(quat_mul_wxyz(out[i, 3:], eps_q))
        return out

    def __call__(self, env) -> np.ndarray:
        poses = self._raw_poses(env)
        if poses.shape != (self.n_slots, 7):
            raise ValueError(f"Expected ({self.n_slots}, 7) object poses, got {poses.shape}")

        if self.augment:
            poses = self._augment_poses(poses)
            self.last_confidence = 0.0 if self.last_dropped else 1.0
            self.last_pos_error_m = 0.0
            self.last_rot_error_rad = 0.0
        else:
            confidence = 1.0
            if self.pose_fault_injector is not None:
                poses, confidence = self.pose_fault_injector(poses)
                self.last_pos_error_m = float(getattr(self.pose_fault_injector, "last_pos_error_m", 0.0))
                self.last_rot_error_rad = float(getattr(self.pose_fault_injector, "last_rot_error_rad", 0.0))
            elif self.confidence_provider is not None:
                confidence = float(self.confidence_provider(env))
                self.last_pos_error_m = 0.0
                self.last_rot_error_rad = 0.0
            else:
                self.last_pos_error_m = 0.0
                self.last_rot_error_rad = 0.0

            self.last_confidence = float(confidence)
            # Algorithm 2 lines 8-9: confidence-gated pose dropout
            if self.use_confidence_gate and self.last_confidence < self.confidence_threshold:
                self.last_dropped = True
                poses = np.zeros_like(poses)
            else:
                self.last_dropped = False

        flat = poses.ravel().astype(np.float32)
        if not np.isfinite(flat).all():
            raise ValueError(f"Nonfinite object-centric observations ({self.schema})")
        return flat


class ObjectCentricFridgeObservation(ObjectCentricPoseObservation):
    """6-DoF door pose observation for CloseFridge/OpenFridge (2 slots x 7 = 14 dims)."""

    n_slots = 2
    size = 14
    schema = "fridge_object_centric_6dof_v1"

    def _raw_poses(self, env) -> np.ndarray:
        return self._raw_door_poses(env)

    def _raw_door_poses(self, env) -> np.ndarray:
        kitchen = env.unwrapped._env.env
        names = sorted(kitchen.fxtr._fridge_door_joint_names)
        if not 1 <= len(names) <= 2:
            raise ValueError(f"Expected one or two fridge doors, found {names}")
        sim = kitchen.sim
        site = kitchen.robots[0].eef_site_id["right"]
        hand_pos = np.asarray(sim.data.site_xpos[site], dtype=np.float64)
        hand_rot = np.asarray(sim.data.site_xmat[site], dtype=np.float64).reshape(3, 3)

        result = np.zeros((2, 7), dtype=np.float32)
        for i, name in enumerate(names):
            joint = sim.model.joint_name2id(name)
            body = sim.model.jnt_bodyid[joint]
            body_pos = np.asarray(sim.data.body_xpos[body], dtype=np.float64)
            body_rot = np.asarray(sim.data.body_xmat[body], dtype=np.float64).reshape(3, 3)
            rel_pos = (hand_rot.T @ (body_pos - hand_pos)).astype(np.float32)
            rel_quat = rotmat_to_quat_wxyz(hand_rot.T @ body_rot)
            result[i, :3] = rel_pos
            result[i, 3:] = rel_quat
        return result


class ObjectCentricDishwasherObservation(ObjectCentricPoseObservation):
    """6-DoF observation for LoadDishwasher (4 slots x 7 = 28 dims).

    Slots, in fixed order: cup (dish0), bowl (dish1), top-rack body, door body.
    All four are always present, so no slot is zero-padded on clean observations.
    Pose-only like the fridge interface: no joint velocities or contact flags.
    """

    n_slots = 4
    size = 28
    schema = "dishwasher_object_centric_6dof_v1"
    OBJECTS = ("dish0", "dish1")
    FIXTURE_JOINTS = ("rack", "door")

    def _raw_poses(self, env) -> np.ndarray:
        kitchen = env.unwrapped._env.env
        hand_pos, hand_rot = _hand_frame(kitchen)
        bodies = [kitchen.obj_body_id[name] for name in self.OBJECTS]
        joint_names = kitchen.dishwasher._joint_names
        for key in self.FIXTURE_JOINTS:
            joint = kitchen.sim.model.joint_name2id(joint_names[key])
            bodies.append(kitchen.sim.model.jnt_bodyid[joint])
        return np.stack([_hand_relative_slot(kitchen, b, hand_pos, hand_rot) for b in bodies])


class ObjectCentricRackObservation(ObjectCentricPoseObservation):
    """6-DoF observation for SlideDishwasherRack (2 slots x 7 = 14 dims, the fridge's size).

    Slots, in fixed order: top-rack body, door body (the same fixture bodies as the
    LoadDishwasher interface). Pose-only like the fridge interface, so the push
    direction is not observed: studies restrict seeds to one native direction.
    """

    n_slots = 2
    size = 14
    schema = "rack_object_centric_6dof_v1"
    FIXTURE_JOINTS = ("rack", "door")

    def _raw_poses(self, env) -> np.ndarray:
        kitchen = env.unwrapped._env.env
        hand_pos, hand_rot = _hand_frame(kitchen)
        joint_names = kitchen.dishwasher._joint_names
        bodies = [kitchen.sim.model.jnt_bodyid[kitchen.sim.model.joint_name2id(joint_names[key])]
                  for key in self.FIXTURE_JOINTS]
        return np.stack([_hand_relative_slot(kitchen, b, hand_pos, hand_rot) for b in bodies])


OBJECT_CENTRIC_OBSERVATIONS = {
    "fridge_object_centric": (ObjectCentricFridgeObservation, ("CloseFridge", "OpenFridge")),
    "dishwasher_object_centric": (ObjectCentricDishwasherObservation, ("LoadDishwasher",)),
    "rack_object_centric": (ObjectCentricRackObservation, ("SlideDishwasherRack",)),
}


def make_object_centric_observation(mode: str, task: str, **kwargs) -> ObjectCentricPoseObservation:
    """Construct the object-centric observation for `mode`, checking task compatibility."""
    if mode not in OBJECT_CENTRIC_OBSERVATIONS:
        raise ValueError(f"Unknown object-centric mode {mode!r}")
    cls, tasks = OBJECT_CENTRIC_OBSERVATIONS[mode]
    if task not in tasks:
        raise ValueError(f"{mode} requires one of {tasks}, got {task}")
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Algorithm 1 Line 11: Clipped Gaussian Exploration Noise
# ---------------------------------------------------------------------------
class ClippedGaussianActionNoise(ActionNoise):
    """epsilon ~ clip(N(0, sigma), -clip_bound, clip_bound) (Appendix A.6: 0.05, 0.5)."""

    def __init__(self, mean: np.ndarray, sigma: np.ndarray, clip_bound: float = 0.5, seed: int | None = None):
        super().__init__()
        self._mu = np.asarray(mean, dtype=np.float32)
        self._sigma = np.asarray(sigma, dtype=np.float32)
        self._clip = float(clip_bound)
        self._rng = np.random.default_rng(seed)

    def __call__(self) -> np.ndarray:
        noise = self._rng.normal(self._mu, self._sigma).astype(np.float32)
        return np.clip(noise, -self._clip, self._clip)


# ---------------------------------------------------------------------------
# Table 5: N-Step Replay Buffer (n=3) Compatible with SB3 2.7.0
# ---------------------------------------------------------------------------
class NStepReplayBufferSamples(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor
    rewards: torch.Tensor
    discounts: torch.Tensor


class NStepReplayBuffer(ReplayBuffer):
    """SB3 ReplayBuffer computing exact n-step discounted returns with timeout support."""

    def __init__(
        self,
        buffer_size: int,
        observation_space,
        action_space,
        device="auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        n_step: int = 3,
        gamma: float = 0.99,
    ):
        if n_envs != 1:
            raise ValueError("NStepReplayBuffer currently supports n_envs == 1")
        if n_step < 1:
            raise ValueError("n_step must be >= 1")
        super().__init__(
            buffer_size,
            observation_space,
            action_space,
            device=device,
            n_envs=n_envs,
            optimize_memory_usage=optimize_memory_usage,
            handle_timeout_termination=handle_timeout_termination,
        )
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.discounts = np.full((self.buffer_size, self.n_envs), self.gamma, dtype=np.float32)
        self._nstep_queue: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = deque()

    def _commit_oldest(self) -> None:
        r_n = 0.0
        steps = len(self._nstep_queue)
        for idx, (_, _, _, r_k, _, _) in enumerate(self._nstep_queue):
            r_n += (self.gamma ** idx) * float(r_k[0])
        s0, _, a0, _, _, _ = self._nstep_queue[0]
        _, s_end, _, _, done_end, timeout_end = self._nstep_queue[-1]

        commit_pos = self.pos
        super().add(
            s0,
            s_end,
            a0,
            np.array([r_n], dtype=np.float32),
            done_end,
            [{"TimeLimit.truncated": timeout_end}],
        )
        self.discounts[commit_pos, 0] = self.gamma ** steps
        self._nstep_queue.popleft()

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        is_timeout = bool(infos[0].get("TimeLimit.truncated", False)) if infos else False
        self._nstep_queue.append(
            (obs.copy(), next_obs.copy(), action.copy(), reward.copy(), done.copy(), is_timeout)
        )
        if len(self._nstep_queue) == self.n_step:
            self._commit_oldest()
        if bool(done[0]):
            while self._nstep_queue:
                self._commit_oldest()

    def _get_samples(self, batch_inds: np.ndarray, env=None) -> NStepReplayBufferSamples:
        base = super()._get_samples(batch_inds, env=env)
        discounts = self.to_torch(self.discounts[batch_inds, 0].reshape(-1, 1))
        return NStepReplayBufferSamples(
            observations=base.observations,
            actions=base.actions,
            next_observations=base.next_observations,
            dones=base.dones,
            rewards=base.rewards,
            discounts=discounts,
        )


# ---------------------------------------------------------------------------
# Algorithm 1: Object-Centric Residual TD3 (SB3 Subclass)
# ---------------------------------------------------------------------------
class ObjectCentricResidualTD3(TD3):
    """Faithful SB3 implementation of Kim et al. Algorithm 1 & Table 5 (Close Drawer)."""

    def __init__(
        self,
        policy,
        env,
        *,
        residual_scale: float = 0.25,
        actor_lr: float = 1e-5,
        critic_lr: float = 1e-4,
        l2_reg: float = 0.01,
        critic_warmup_steps: int = 1000,
        n_step: int = 3,
        offline_fraction: float = 0.3,
        arm_low: tuple[float, ...] | np.ndarray = (-1.0,) * 6,
        arm_high: tuple[float, ...] | np.ndarray = (1.0,) * 6,
        gamma: float = 0.99,
        tau: float = 0.005,
        batch_size: int = 256,
        policy_delay: int = 2,
        target_policy_noise: float = 0.05,
        target_noise_clip: float = 0.5,
        policy_kwargs: dict[str, Any] | None = None,
        replay_buffer_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ):
        self.residual_scale = float(residual_scale)
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.l2_reg = float(l2_reg)
        self.critic_warmup_steps = int(critic_warmup_steps)
        self.n_step = int(n_step)
        self.offline_fraction = float(offline_fraction)
        self._arm_low_vals = [float(x) for x in arm_low]
        self._arm_high_vals = [float(x) for x in arm_high]
        self.offline_buffer: NStepReplayBuffer | None = None

        pk = dict(policy_kwargs or {})
        pk.setdefault("net_arch", {"pi": [512, 512], "qf": [1024, 1024]})

        rbk = dict(replay_buffer_kwargs or {})
        rbk.setdefault("n_step", self.n_step)
        rbk.setdefault("gamma", gamma)

        super().__init__(
            policy,
            env,
            learning_rate=self.critic_lr,
            gamma=gamma,
            tau=tau,
            batch_size=batch_size,
            policy_delay=policy_delay,
            target_policy_noise=target_policy_noise,
            target_noise_clip=target_noise_clip,
            policy_kwargs=pk,
            replay_buffer_class=NStepReplayBuffer,
            replay_buffer_kwargs=rbk,
            **kwargs,
        )

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params() + ["offline_buffer", "_arm_low_t", "_arm_high_t"]

    def _setup_model(self) -> None:
        super()._setup_model()
        # Separate Actor/Critic Adam optimizers (no coupled weight_decay; l2_reg penalizes actions)
        self.actor.optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic.optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr)

        # Small non-zero weight init breaks symmetry while keeping initial residuals ~0
        torch.nn.init.uniform_(self.actor.mu[-2].weight, -1e-3, 1e-3)
        torch.nn.init.zeros_(self.actor.mu[-2].bias)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self._arm_low_t = torch.tensor(self._arm_low_vals, dtype=torch.float32, device=self.device)
        self._arm_high_t = torch.tensor(self._arm_high_vals, dtype=torch.float32, device=self.device)

        if self.offline_fraction > 0.0 and self.observation_space is not None and self.action_space is not None:
            self.offline_buffer = NStepReplayBuffer(
                buffer_size=max(self.learning_starts + 1024, 20_000),
                observation_space=self.observation_space,
                action_space=self.action_space,
                device=self.device,
                n_envs=self.n_envs,
                n_step=self.n_step,
                gamma=self.gamma,
            )

    def _combine_arm_action(self, obs: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """Differentiable counterpart to residual.compose_action on arm slice 5:11."""
        base_arm = obs[:, BASE_ARM_SLICE]
        delta = residual * self.residual_scale
        lo = torch.minimum(self._arm_low_t, base_arm)
        hi = torch.maximum(self._arm_high_t, base_arm)
        return torch.clamp(base_arm + delta, lo, hi)

    def _sample_action(self, learning_starts: int, action_noise: ActionNoise | None = None, n_envs: int = 1):
        # Pure base VLA (zero residual) during warmup to seed offline buffer cleanly
        if self.num_timesteps < learning_starts:
            zeros = np.zeros((n_envs, self.action_space.shape[0]), dtype=np.float32)
            return zeros, zeros.copy()
        return super()._sample_action(0, action_noise, n_envs)

    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos) -> None:
        prev_obs = self._last_obs.copy() if self._last_obs is not None else None
        super()._store_transition(replay_buffer, buffer_action, new_obs, reward, dones, infos)
        if (
            self.offline_buffer is not None
            and prev_obs is not None
            and self.num_timesteps <= self.learning_starts
        ):
            next_obs_ = deepcopy(new_obs)
            for i, done in enumerate(dones):
                if done and infos[i].get("terminal_observation") is not None:
                    next_obs_[i] = infos[i]["terminal_observation"]
            self.offline_buffer.add(prev_obs, next_obs_, buffer_action, reward, dones, infos)

    def _sample_mixed_batch(self, batch_size: int) -> NStepReplayBufferSamples:
        if (
            self.offline_buffer is not None
            and self.offline_fraction > 0.0
            and self.offline_buffer.size() > 0
        ):
            n_off = int(round(batch_size * self.offline_fraction))
            n_on = batch_size - n_off
            b_off = self.offline_buffer.sample(n_off, env=self._vec_normalize_env)
            b_on = self.replay_buffer.sample(n_on, env=self._vec_normalize_env)
            return NStepReplayBufferSamples(
                observations=torch.cat([b_off.observations, b_on.observations], dim=0),
                actions=torch.cat([b_off.actions, b_on.actions], dim=0),
                next_observations=torch.cat([b_off.next_observations, b_on.next_observations], dim=0),
                dones=torch.cat([b_off.dones, b_on.dones], dim=0),
                rewards=torch.cat([b_off.rewards, b_on.rewards], dim=0),
                discounts=torch.cat([b_off.discounts, b_on.discounts], dim=0),
            )
        return self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

    def train(self, gradient_steps: int, batch_size: int = 256) -> None:
        self.policy.set_training_mode(True)
        actor_losses, critic_losses = [], []
        actor_q_means, actor_l2_penalties, actor_abs_means = [], [], []

        for _ in range(gradient_steps):
            self._n_updates += 1
            batch = self._sample_mixed_batch(batch_size)

            with torch.no_grad():
                noise = batch.actions.clone().data.normal_(0.0, self.target_policy_noise)
                noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)
                next_delta = (self.actor_target(batch.next_observations) + noise).clamp(-1.0, 1.0)
                next_combined = self._combine_arm_action(batch.next_observations, next_delta)
                next_q_values = torch.cat(
                    self.critic_target(batch.next_observations, next_combined), dim=1
                )
                next_q_values, _ = torch.min(next_q_values, dim=1, keepdim=True)
                target_q_values = batch.rewards + (1.0 - batch.dones) * batch.discounts * next_q_values

            combined_actions = self._combine_arm_action(batch.observations, batch.actions)
            current_q_values = self.critic(batch.observations, combined_actions)
            critic_loss = sum(F.mse_loss(q, target_q_values) for q in current_q_values)
            critic_losses.append(float(critic_loss.item()))

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            if self._n_updates % self.policy_delay == 0:
                if self._n_updates > self.critic_warmup_steps:
                    delta_pi = self.actor(batch.observations)
                    combined_pi = self._combine_arm_action(batch.observations, delta_pi)
                    q_mean = self.critic.q1_forward(batch.observations, combined_pi).mean()
                    l2_pen = self.l2_reg * delta_pi.pow(2).mean()
                    actor_loss = -q_mean + l2_pen

                    actor_losses.append(float(actor_loss.item()))
                    actor_q_means.append(float(q_mean.item()))
                    actor_l2_penalties.append(float(l2_pen.item()))
                    actor_abs_means.append(float(delta_pi.abs().mean().item()))

                    self.actor.optimizer.zero_grad()
                    actor_loss.backward()
                    self.actor.optimizer.step()

                    polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)
                    polyak_update(self.actor_batch_norm_stats, self.actor_batch_norm_stats_target, 1.0)

                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.critic_batch_norm_stats, self.critic_batch_norm_stats_target, 1.0)

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        if actor_losses:
            self.logger.record("train/actor_loss", float(np.mean(actor_losses)))
            self.logger.record("train/actor_q_mean", float(np.mean(actor_q_means)))
            self.logger.record("train/actor_l2_penalty", float(np.mean(actor_l2_penalties)))
            self.logger.record("train/actor_abs_mean", float(np.mean(actor_abs_means)))
        self.logger.record("train/critic_loss", float(np.mean(critic_losses)))


# ---------------------------------------------------------------------------
# Optional Appendix A.1 Staged Reward (Fixed-Horizon [0, 1] or Potential [-1, 1])
# ---------------------------------------------------------------------------
class StagedCloseFridgeReward:
    """Dense staged reward mirroring Kim et al. Table 3 (Close Drawer).

    - `potential_based=False`: state-based [0, 1] staged reward. Requires fixed
      horizon (`terminate_on_success=False` at both ResidualEnv and RoboCasaEnv)
      so staying closed earns 1.0/step and beats hovering near-closed.
    - `potential_based=True`: true Ng et al. potential-based shaping
      `gamma * Phi(s') - Phi(s)` clipped to [-1, 1]. Penalizes reopening so
      oscillating the door back and forth nets <= 0, and stays safe under early
      termination on success.
    """

    def __init__(
        self,
        action_weight: float = 0.0,
        *,
        potential_based: bool = False,
        gamma: float = 0.99,
    ):
        self.action_weight = float(action_weight)
        self.potential_based = bool(potential_based)
        self.gamma = float(gamma)
        self.requires_fixed_horizon = not self.potential_based
        self.initial_openness = 1.0
        self.previous_openness = 1.0

    @staticmethod
    def openness(env) -> float:
        from vla_rl.rewards import CloseFridgeReward

        return CloseFridgeReward.openness(env)

    def _phi(self, openness: float) -> float:
        return 0.7 * float(np.clip(1.0 - openness / self.initial_openness, 0.0, 1.0))

    def reset(self, env) -> None:
        self.initial_openness = max(self.openness(env), 1e-4)
        self.previous_openness = self.initial_openness

    def step(self, env, success: bool, correction: np.ndarray) -> tuple[float, dict[str, float]]:
        cur = self.openness(env)
        delta_progress = self.previous_openness - cur
        phi_cur = self._phi(cur)
        stage_close = 0.3 if success else 0.0
        residual_cost = -self.action_weight * float(np.square(correction).sum())

        if self.potential_based:
            phi_prev = self._phi(self.previous_openness)
            stage_push = float(self.gamma * phi_cur - phi_prev)
            reward = float(np.clip(stage_push + stage_close + residual_cost, -1.0, 1.0))
        else:
            stage_push = phi_cur
            reward = float(np.clip(stage_push + stage_close + residual_cost, 0.0, 1.0))

        terms = {
            "door_openness": cur,
            "progress": delta_progress,
            "stage_push": stage_push,
            "success_bonus": stage_close,
            "residual_cost": residual_cost,
        }
        self.previous_openness = cur
        return reward, terms