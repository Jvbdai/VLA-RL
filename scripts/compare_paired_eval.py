"""Paired statistical and diagnostic comparison of two eval_study.py runs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _resolve_episodes_path(path: Path) -> Path:
    path = path.resolve()
    if path.is_dir():
        path = path / "episodes.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Could not find episodes file: {path}")
    return path


def _load_episodes(path: Path) -> dict[tuple[int, int, int], dict]:
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        ep = json.loads(line)
        key = (int(ep["seed"]), int(ep["policy_seed"]), int(ep["repeat"]))
        records[key] = ep
    return records


def _exact_mcnemar_p(regressions: int, rescues: int) -> float:
    n = regressions + rescues
    if n == 0:
        return 1.0
    k = min(regressions, rescues)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    n_samples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    if diffs.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_samples, diffs.size))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _mean_nonnull(values: list) -> float | None:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else None


def _diag(ep: dict, key: str):
    return (ep.get("diagnostics") or {}).get(key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Baseline eval directory or episodes.jsonl")
    parser.add_argument("--candidate", type=Path, required=True, help="Residual eval directory or episodes.jsonl")
    parser.add_argument("--bootstrap", type=int, default=10_000, help="Paired bootstrap resamples for 95%% CI")
    parser.add_argument("--max-examples", type=int, default=10, help="Max rescue/regression episodes to list")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save summary JSON")
    args = parser.parse_args()

    base_path = _resolve_episodes_path(args.base)
    cand_path = _resolve_episodes_path(args.candidate)
    base_eps = _load_episodes(base_path)
    cand_eps = _load_episodes(cand_path)

    keys = sorted(set(base_eps) & set(cand_eps))
    if not keys:
        raise SystemExit(
            f"No overlapping (seed, policy_seed, repeat) episodes between {base_path} and {cand_path}"
        )

    n = len(keys)
    state_matches = sum(
        base_eps[k].get("initial_state_sha256") == cand_eps[k].get("initial_state_sha256")
        for k in keys
    )
    model_matches = sum(
        base_eps[k].get("initial_model_sha256") == cand_eps[k].get("initial_model_sha256")
        for k in keys
    )

    both_pass = [k for k in keys if base_eps[k]["success"] and cand_eps[k]["success"]]
    rescues = [k for k in keys if (not base_eps[k]["success"]) and cand_eps[k]["success"]]
    regressions = [k for k in keys if base_eps[k]["success"] and (not cand_eps[k]["success"])]
    both_fail = [k for k in keys if (not base_eps[k]["success"]) and (not cand_eps[k]["success"])]

    base_sr = sum(bool(base_eps[k]["success"]) for k in keys) / n
    cand_sr = sum(bool(cand_eps[k]["success"]) for k in keys) / n
    sr_diffs = np.array(
        [int(bool(cand_eps[k]["success"])) - int(bool(base_eps[k]["success"])) for k in keys],
        dtype=np.float64,
    )
    ci_lo, ci_hi = _paired_bootstrap_ci(sr_diffs, n_samples=args.bootstrap)
    p_mcnemar = _exact_mcnemar_p(len(regressions), len(rescues))

    # Shared-success speed comparison
    base_shared_steps = _mean_nonnull([base_eps[k].get("completion_steps") for k in both_pass])
    cand_shared_steps = _mean_nonnull([cand_eps[k].get("completion_steps") for k in both_pass])
    step_delta_pct = (
        (cand_shared_steps - base_shared_steps) / base_shared_steps
        if (base_shared_steps and cand_shared_steps is not None)
        else None
    )

    # Task progress & door diagnostics
    base_open = _mean_nonnull([base_eps[k].get("final_openness") for k in keys])
    cand_open = _mean_nonnull([cand_eps[k].get("final_openness") for k in keys])
    base_prog = _mean_nonnull([base_eps[k].get("total_progress") for k in keys])
    cand_prog = _mean_nonnull([cand_eps[k].get("total_progress") for k in keys])
    base_loss = _mean_nonnull([_diag(base_eps[k], "contact_loss_events") for k in keys])
    cand_loss = _mean_nonnull([_diag(cand_eps[k], "contact_loss_events") for k in keys])
    base_contact = _mean_nonnull([_diag(base_eps[k], "contact_steps") for k in keys])
    cand_contact = _mean_nonnull([_diag(cand_eps[k], "contact_steps") for k in keys])

    # Candidate residual discipline
    cand_sat = _mean_nonnull([_diag(cand_eps[k], "mean_residual_saturation_fraction") for k in keys])
    cand_norm = _mean_nonnull([_diag(cand_eps[k], "mean_executed_correction_norm") for k in keys])
    cand_norm_on_base_pass = _mean_nonnull(
        [_diag(cand_eps[k], "mean_executed_correction_norm") for k in (both_pass + regressions)]
    )
    cand_norm_on_base_fail = _mean_nonnull(
        [_diag(cand_eps[k], "mean_executed_correction_norm") for k in (rescues + both_fail)]
    )
    cand_pose_drops = _mean_nonnull([cand_eps[k].get("pose_dropped_steps") for k in keys])

    print("=" * 72)
    print(f"Base:      {base_path}")
    print(f"Candidate: {cand_path}")
    print(f"Paired episodes: {n} (base total={len(base_eps)}, cand total={len(cand_eps)})")
    print(f"Integrity: identical initial_state={state_matches}/{n}, initial_model={model_matches}/{n}")
    if state_matches < n:
        print("WARNING: Not all paired episodes share identical initial_state_sha256!")
    print("-" * 72)
    print(
        f"Success rate: {base_sr:.1%} -> {cand_sr:.1%} "
        f"(delta {cand_sr - base_sr:+.1%}, 95% bootstrap CI [{ci_lo:+.1%}, {ci_hi:+.1%}])"
    )
    print(
        f"2x2 flips:    both_pass={len(both_pass)}, rescues(+)={len(rescues)}, "
        f"regressions(-)={len(regressions)}, both_fail={len(both_fail)}"
    )
    print(f"Exact McNemar p-value: {p_mcnemar:.4f}")
    if base_shared_steps is not None and cand_shared_steps is not None:
        print(
            f"Shared-success steps ({len(both_pass)} eps): "
            f"{base_shared_steps:.1f} -> {cand_shared_steps:.1f} ({step_delta_pct:+.1%})"
        )
    print("-" * 72)
    if base_open is not None and cand_open is not None:
        print(f"Mean final openness:      {base_open:.3f} -> {cand_open:.3f} (lower is better)")
    if base_prog is not None and cand_prog is not None:
        print(f"Mean total progress:      {base_prog:.3f} -> {cand_prog:.3f}")
    if base_contact is not None and cand_contact is not None:
        print(f"Mean contact steps:       {base_contact:.1f} -> {cand_contact:.1f}")
    if base_loss is not None and cand_loss is not None:
        print(f"Mean contact-loss events: {base_loss:.2f} -> {cand_loss:.2f}")
    if cand_sat is not None:
        print(f"Candidate saturation:     {cand_sat:.3f}")
    if cand_norm is not None:
        detail = ""
        if cand_norm_on_base_pass is not None and cand_norm_on_base_fail is not None:
            detail = f" (base_pass={cand_norm_on_base_pass:.4f}, base_fail={cand_norm_on_base_fail:.4f})"
        print(f"Candidate ||corr|| mean:  {cand_norm:.4f}{detail}")
    if cand_pose_drops is not None:
        print(f"Candidate pose drops/ep:  {cand_pose_drops:.2f}")

    def _print_examples(label: str, group: list[tuple[int, int, int]]) -> None:
        if not group:
            print(f"{label}: none")
            return
        print(f"{label} ({len(group)} total, showing up to {args.max_examples}):")
        for k in group[: args.max_examples]:
            b_ep, c_ep = base_eps[k], cand_eps[k]
            print(
                f"  seed={k[0]} policy_seed={k[1]} repeat={k[2]} | "
                f"openness {b_ep.get('final_openness')} -> {c_ep.get('final_openness')} | "
                f"steps {b_ep['steps']} -> {c_ep['steps']}"
            )
            if b_ep.get("video") or c_ep.get("video"):
                print(f"    base video: {b_ep.get('video')}")
                print(f"    cand video: {c_ep.get('video')}")

    print("-" * 72)
    _print_examples("Rescues (+)", rescues)
    _print_examples("Regressions (-)", regressions)
    print("=" * 72)

    if args.json_out is not None:
        summary = {
            "base": str(base_path),
            "candidate": str(cand_path),
            "paired_episodes": n,
            "identical_initial_state": state_matches,
            "identical_initial_model": model_matches,
            "base_success_rate": base_sr,
            "candidate_success_rate": cand_sr,
            "success_rate_delta": cand_sr - base_sr,
            "bootstrap_ci_95": [ci_lo, ci_hi],
            "mcnemar_p_value": p_mcnemar,
            "counts": {
                "both_pass": len(both_pass),
                "rescues": len(rescues),
                "regressions": len(regressions),
                "both_fail": len(both_fail),
            },
            "shared_success_steps": {
                "base": base_shared_steps,
                "candidate": cand_shared_steps,
                "delta_fraction": step_delta_pct,
            },
            "mean_final_openness": {"base": base_open, "candidate": cand_open},
            "mean_total_progress": {"base": base_prog, "candidate": cand_prog},
            "candidate_saturation": cand_sat,
            "candidate_correction_norm": {
                "all": cand_norm,
                "on_base_pass": cand_norm_on_base_pass,
                "on_base_fail": cand_norm_on_base_fail,
            },
            "rescues": [list(k) for k in rescues],
            "regressions": [list(k) for k in regressions],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved JSON report to: {args.json_out}")


if __name__ == "__main__":
    main()