"""Live integration checks for approved tasks; not policy-quality evaluation."""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["SlideDishwasherRack", "LoadDishwasher", "ScrubCuttingBoard"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[200, 201])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observation-mode", choices=["task_ground_truth", "dishwasher_object_centric", "rack_object_centric"],
                        default="task_ground_truth")
    parser.add_argument("--perturbation", default="nominal",
                        help="Preset name from vla_rl.perturbations.PRESETS (non-nominal only for PERTURBABLE_TASKS)")
    parser.add_argument("--obj-registries", nargs="+", choices=["lightwheel", "objaverse", "aigen"], default=None,
                        help="Asset distribution: loading and scrubbing default to objaverse; other tasks to lightwheel")
    args = parser.parse_args()
    from vla_rl.task_interfaces import OBJECT_CENTRIC_MODES, PERTURBABLE_TASKS
    if args.observation_mode in OBJECT_CENTRIC_MODES and args.task not in OBJECT_CENTRIC_MODES[args.observation_mode]:
        parser.error(f"{args.observation_mode} requires one of {OBJECT_CENTRIC_MODES[args.observation_mode]}")
    if args.perturbation != "nominal" and args.task not in PERTURBABLE_TASKS:
        parser.error(f"Non-nominal perturbation audits are defined for {PERTURBABLE_TASKS} only")
    args.obj_registries = args.obj_registries or (["objaverse"] if args.task in ("LoadDishwasher", "ScrubCuttingBoard") else ["lightwheel"])
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT/'robocasa')
    sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.output/'numba-cache'))
    import numpy as np
    from lerobot.sim.integrations.robocasa import RoboCasaEnv
    from vla_rl.seed_schedule import seeded_reset
    from vla_rl.task_interfaces import TASK_HORIZONS, task_observation, task_diagnostics
    from vla_rl.rewards import make_reward
    from vla_rl.perturbations import PRESETS, PerturbationWrapper
    if args.perturbation not in PRESETS:
        parser.error(f"Unknown perturbation {args.perturbation}; expected one of {sorted(PRESETS)}")
    observation = task_observation(args.task, args.observation_mode)
    diagnostics = task_diagnostics(args.task, args.observation_mode)
    reward = make_reward(args.task)
    class SeededRoboCasaEnv(RoboCasaEnv):
        def reset(self, *, seed=None, **kwargs):
            return seeded_reset(super().reset, 0 if seed is None else seed, **kwargs)

    env = SeededRoboCasaEnv(task=args.task, episode_length=TASK_HORIZONS[args.task], obj_registries=tuple(args.obj_registries))
    if args.perturbation != "nominal":
        env = PerturbationWrapper(env, PRESETS[args.perturbation])

    def changed_model_fields(model, baseline):
        """Indices of every snapshotted MuJoCo field that differs from nominal."""
        out = {}
        for field, base in (baseline or {}).items():
            if base is None:
                continue
            current = getattr(model, field)
            rows = np.unique(np.argwhere(current != base)[:, 0]).tolist() if current.shape == base.shape else ["shape"]
            if rows:
                out[field] = {"count": len(rows), "indices": rows[:50]}
        return out
    episodes = []
    try:
        for seed in args.seeds:
            raw, reset_info = env.reset(seed=seed)
            reward.reset(env)
            perturbation = None
            if args.perturbation != "nominal":
                model = env.unwrapped._env.env.sim.model
                applied = reset_info.get("perturbation", env.last_applied)
                perturbation = dict(applied, changed_fields=changed_model_fields(model, env._baseline),
                                    hinge_joint_names=[model.joint_id2name(int(j)) for j in model.dof_jntid[applied["hinge_dofs"]]],
                                    contact_geom_names=[model.geom_id2name(int(g)) for g in applied["contact_geom_ids"]])
            features = observation(env)
            assert features.shape == (observation.size,) and np.isfinite(features).all()
            k = env.unwrapped._env.env
            initial = diagnostics(env)
            initial_native_success = bool(k._check_success())
            checks = []
            for _ in range(4):
                raw, sparse, done, truncated, info = env.step(np.zeros(12, dtype=np.float32))
                native = bool(k._check_success())
                assert info["is_success"] == native
                shaped, terms = reward.step(env, native, np.zeros(6))
                assert np.isfinite(shaped) and np.isfinite(observation(env)).all()
                assert terms["success_bonus"] == 10 * native
                checks.append({"native_success": native, "task_error": terms["task_error"], "reward": shaped})
                if done or truncated:
                    break
            episodes.append({"seed": seed, "perturbation": perturbation, "initial_native_success": initial_native_success,
                             "initial_diagnostics": initial, "final_diagnostics": diagnostics(env), "steps": checks})
        report = {"task": args.task, "perturbation_preset": args.perturbation, "observation_mode": args.observation_mode,
                  "obj_registries": args.obj_registries, "kind": "integration_only_zero_actions", "horizon": TASK_HORIZONS[args.task],
                  "object_schema": observation.schema, "residual_observation_dim": 29 + observation.size,
                  "episodes": episodes}
        (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
    finally:
        env.close()

if __name__ == '__main__':
    main()