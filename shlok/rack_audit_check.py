"""Check SlideDishwasherRack perturbation isolation from audit reports (runs/rack/audit-<preset>/report.json)."""
import json
import sys
from pathlib import Path
R = Path.home() / "vla-rl-dishwasher" / "runs" / "rack"
ALLOWED = {
    "nominal": set(),
    "phys_random_train": {"dof_damping", "dof_frictionloss", "geom_friction"},
    "heldout_high_resistance": {"dof_damping", "dof_frictionloss"},
    "heldout_low_friction": {"geom_friction"},
    "heldout_dim_lighting": {"light_diffuse", "light_ambient", "light_pos"},
    "heldout_texture_tint": {"geom_rgba", "mat_rgba"},
}
ok = True
for preset, allowed in ALLOWED.items():
    f = R / f"audit-{preset}" / "report.json"
    if not f.exists():
        print(f"FAIL {preset}: no report"); ok = False; continue
    rep = json.loads(f.read_text())
    for ep in rep["episodes"]:
        pert = ep["perturbation"] or {}
        changed = set((pert.get("changed_fields") or {}).keys())
        joints = pert.get("hinge_joint_names", [])
        geoms = pert.get("contact_geom_names", [])
        bad_fields = changed - allowed
        bad_joints = [j for j in joints if "dishwasher" not in j.lower() and "dw" not in j.lower()] if "dof_damping" in changed else []
        bad_geoms = [g for g in geoms if not any(t in g.lower() for t in ("dishwasher", "gripper", "finger", "pad"))] if "geom_friction" in changed else []
        status = "ok" if not (bad_fields or bad_joints or bad_geoms) and (preset == "nominal" or changed) else "FAIL"
        ok &= status == "ok"
        print(f"{status} {preset} seed {ep['seed']}: changed {sorted(changed)}; joints {joints}; "
              f"{len(geoms)} contact geoms{'; unexpected geoms ' + str(bad_geoms[:5]) if bad_geoms else ''}"
              f"{'; unexpected joints ' + str(bad_joints) if bad_joints else ''}; obs dim {rep['residual_observation_dim']}")
print("AUDIT PASS" if ok else "AUDIT FAIL")
sys.exit(0 if ok else 1)
