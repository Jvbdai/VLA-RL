"""Frozen-SmolVLA competence screen for candidate tasks (validation seeds only, before any training).

Same rollout path as eval_study.py base_vla: SeededRoboCasaEnv + ResidualEnv with a zero residual,
policy seed 0, terminate on success, the RoboCasa dataset-registry horizon. Records native success and
the task fixture's normalized joint states at reset and at the end, so failures can be classified as
near-misses (partial progress) or no/wrong progress.
Usage: python screen_tasks.py TASK OUT.jsonl SEED [SEED ...]
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path.home() / "vla-rl-dishwasher" / "repo"
HORIZONS = {"CloseToasterOvenDoor": 450, "TurnOnMicrowave": 450, "TurnOnElectricKettle": 450,
            "TurnOnSinkFaucet": 600, "TurnOffStove": 750}
FIXTURE_ATTRS = ("toaster_oven", "microwave", "electric_kettle", "sink", "stove")

task, out, seeds = sys.argv[1], Path(sys.argv[2]), [int(s) for s in sys.argv[3:]]
os.chdir(ROOT / "robocasa")
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT.resolve()]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
from huggingface_hub import snapshot_download
from lerobot.sim.integrations.robocasa import RoboCasaEnv
from vla_rl.residual import ResidualEnv
from vla_rl.seed_schedule import seeded_reset
from vla_rl.smolvla import FrozenSmolVLA


class SeededRoboCasaEnv(RoboCasaEnv):
    def reset(self, *, seed=None, **kwargs):
        return seeded_reset(super().reset, 0 if seed is None else seed, **kwargs)


class NoReward:
    def reset(self, env):
        pass

    def step(self, env, success, correction):
        return 0.0, {"progress": 0.0}


def fixture_state(k):
    state = {}
    for attr in FIXTURE_ATTRS:
        fx = getattr(k, attr, None)
        names = getattr(fx, "_joint_names", None) if fx is not None else None
        if not names:
            continue
        joints = {key: jn for key, jn in names.items() if jn in k.sim.model.joint_names}
        values = fx.get_joint_state(k, list(joints.values())) if joints else {}
        state[attr] = {key: round(float(values[jn]), 4) for key, jn in joints.items()}
        if attr == "sink":
            try:
                state["sink_handle"] = {kk: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else bool(v))
                                        for kk, v in fx.get_handle_state(env=k).items()}
            except Exception as exc:  # diagnostic only
                state["sink_handle"] = repr(exc)
    return state


def gripper_fixture_contact(k):
    fixtures = [getattr(k, a) for a in FIXTURE_ATTRS if getattr(k, a, None) is not None]
    return any(k.check_contact(g, fx) for fx in fixtures for r in k.robots for g in r.gripper.values())


horizon = HORIZONS[task]
base_env = SeededRoboCasaEnv(task=task, episode_length=horizon, obj_registries=("lightwheel",))
checkpoint = snapshot_download("lerobot/smolvla_robocasa", local_files_only=True, allow_patterns=["*.json", "*.safetensors"])
vla = FrozenSmolVLA(checkpoint, base_env, instruction=task)
env = ResidualEnv(base_env, vla, NoReward(), scale=0.15, horizon=horizon)
zero = np.zeros(6, np.float32)
out.parent.mkdir(parents=True, exist_ok=True)
for seed in seeds:
    t0 = time.time()
    env.reset(seed=seed, options={"policy_seed": 0})
    k = base_env.unwrapped._env.env
    start = fixture_state(k)
    try:
        success_at_reset = bool(k._check_success())
    except Exception as exc:
        success_at_reset = repr(exc)
    steps, success, first, contact_steps, done = 0, False, None, 0, False
    while not done:
        _, _, terminated, truncated, info = env.step(zero)
        steps += 1
        contact_steps += gripper_fixture_contact(k)
        if info.get("is_success", False) and not success:
            success, first = True, steps
        done = terminated or truncated
    rec = {"task": task, "seed": seed, "success": success, "first_success_step": first, "steps": steps,
           "success_at_reset": success_at_reset, "gripper_fixture_contact_steps": int(contact_steps),
           "lang": k.get_ep_meta().get("lang"), "start": start, "end": fixture_state(k),
           "wall_s": round(time.time() - t0, 1)}
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
