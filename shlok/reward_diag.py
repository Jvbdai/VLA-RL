"""Frozen SmolVLA (zero residual) rollouts on TRAINING seeds, logging the original proxy reward and the
staged reward side by side, to check the staged reward gives signal at grasps. Not a training run."""
import json, sys, time
from pathlib import Path
import numpy as np
P = Path.home() / "vla-rl-dishwasher"
sys.path.insert(0, str(P / "repo" / "src"))
from lerobot.sim.integrations.robocasa import RoboCasaEnv
from vla_rl.seed_schedule import seeded_reset
from vla_rl.task_interfaces import (TASK_HORIZONS, TaskProgressReward, dish_grasped, kitchen_of, task_observation,
                                    task_diagnostics, DISHES)
from vla_rl.residual import ResidualEnv
from vla_rl.smolvla import FrozenSmolVLA

CKPT = sorted((P / "cache/hf/hub/models--lerobot--smolvla_robocasa/snapshots").iterdir())[0]
SEEDS = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
OUT = P / "runs" / "dw-reward-diag"
OUT.mkdir(exist_ok=True)

class E(RoboCasaEnv):
    def reset(self, *, seed=None, **kw): return seeded_reset(super().reset, seed, **kw)

class Dual:
    def __init__(self):
        self.staged = TaskProgressReward("LoadDishwasher", action_weight=0.001 / 0.15 ** 2, loading_reward="staged", gamma=0.99)
        self.proxy = TaskProgressReward("LoadDishwasher", action_weight=0.001 / 0.15 ** 2)
    def reset(self, env):
        self.staged.reset(env); self.proxy.reset(env)
    def step(self, env, success, correction):
        rs, ts = self.staged.step(env, success, correction)
        rp, tp = self.proxy.step(env, success, correction)
        k = kitchen_of(env)
        return rs, dict(ts, proxy_reward=rp, proxy_progress=tp["progress"],
                        grasped={n: dish_grasped(k, n) for n in DISHES})

env = E(task="LoadDishwasher", episode_length=TASK_HORIZONS["LoadDishwasher"], obj_registries=("objaverse",))
base = FrozenSmolVLA(str(CKPT), env, instruction="LoadDishwasher")
wrapped = ResidualEnv(env, base, Dual(), scale=0.15, horizon=TASK_HORIZONS["LoadDishwasher"],
                      object_observation=task_observation("LoadDishwasher", "dishwasher_object_centric"),
                      diagnostics=task_diagnostics("LoadDishwasher"), terminate_on_success=True)
for seed in SEEDS:
    t0 = time.time()
    wrapped.reset(seed=seed, options={"policy_seed": 10000})
    rows, done = [], False
    while not done:
        _, r, term, trunc, info = wrapped.step(np.zeros(6, dtype=np.float32))
        t = info["reward_terms"]
        rows.append(dict(r_staged=r, r_proxy=t["proxy_reward"], prog_staged=t["progress"], prog_proxy=t["proxy_progress"],
                         stage=t["stage_progress"], pot=t["stage_potential"], grasped=any(t["grasped"].values()),
                         contacts=sum(t["dish_rack_contacts"].values()), success=bool(info.get("is_success", False))))
        done = term or trunc
    g = [x for x in rows if x["grasped"]]
    s = dict(seed=seed, steps=len(rows), success=rows[-1]["success"], final_dishes_in_rack=rows[-1]["contacts"],
             grasp_steps=len(g), grasp_onsets=sum(1 for a, b in zip(rows, rows[1:]) if b["grasped"] and not a["grasped"]),
             max_potential=max(x["pot"] for x in rows),
             return_proxy=sum(x["r_proxy"] for x in rows), return_staged=sum(x["r_staged"] for x in rows),
             proxy_progress_while_grasped=sum(x["prog_proxy"] for x in g), staged_progress_while_grasped=sum(x["prog_staged"] for x in g),
             stage_shaping_while_grasped=sum(x["stage"] for x in g),
             steps_with_abs_reward_gt_0p05={"proxy": sum(abs(x["r_proxy"]) > .05 for x in rows), "staged": sum(abs(x["r_staged"]) > .05 for x in rows)},
             wall_s=round(time.time() - t0))
    print("DIAG", json.dumps(s), flush=True)
    with (OUT / "summary.jsonl").open("a") as f: f.write(json.dumps(s) + "\n")
    np.save(OUT / f"seed{seed}_rows.npy", rows, allow_pickle=True)
