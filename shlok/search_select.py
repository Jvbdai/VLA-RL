"""Deterministic selection steps of the rack noise search (docs/noise-search.md). Rules fixed before any search rollout.

  python search_select.py fresh   -> first 30 pull-out seeds of 400000..400079 not already successful at reset
                                     (zero-action probe only); prints FRESH="..."
  python search_select.py top     -> rank noise seeds 0..31 on the 10 training scenes: most successes, then lower mean
                                     final remaining rack travel, then lower seed; prints TOP="<4 best>"
  python search_select.py winner  -> among TOP, most successes over training + validation scenes (20), then lower mean
                                     remaining travel over those 20, then lower seed; prints WINNER=<seed>
"""
import json
import sys
from pathlib import Path

R = Path.home() / "vla-rl-dishwasher" / "runs" / "search"
RK = Path.home() / "vla-rl-dishwasher" / "runs" / "rack"
SEARCH_SEEDS = list(range(32))


def env_list(name):
    for line in (RK / "seeds.env").read_text().splitlines():
        if line.startswith(name + "="):
            return [int(s) for s in line.split("=", 1)[1].strip('"').split()]
    raise KeyError(name)


def episodes(prefix):
    out = {}
    for f in sorted(R.glob(prefix + "*/episodes.jsonl")):
        for line in f.open():
            e = json.loads(line)
            key = (e["seed"], e["policy_seed"])
            if key in out:
                raise SystemExit(f"duplicate episode {key} in {f}")
            out[key] = e
    return out


def score(eps, scenes, noise):
    rows = [eps[(s, noise)] for s in scenes]
    return sum(bool(e["success"]) for e in rows), sum(e["final_task_error"] for e in rows) / len(rows)


def complete(eps, scenes, noises, stage):
    missing = [(s, n) for s in scenes for n in noises if (s, n) not in eps]
    if missing:
        raise SystemExit(f"{stage}: {len(missing)} episodes missing, e.g. {missing[:3]}")


def main(step):
    if step == "fresh":
        probe = []
        for part in ("probe-fresh-a", "probe-fresh-b"):
            probe += json.loads((R / part / "report.json").read_text())["episodes"]
        probe.sort(key=lambda e: e["seed"])
        pull = [e["seed"] for e in probe if e["initial_diagnostics"]["rack_target_fraction"] == 1.0]
        ok = [e["seed"] for e in probe if e["initial_diagnostics"]["rack_target_fraction"] == 1.0
              and not e["initial_native_success"]]
        if len(probe) != 80 or len(ok) < 30:
            raise SystemExit(f"probe incomplete or too few pull-out scenes: probed {len(probe)}, usable {len(ok)}")
        overlap = set(ok[:30]) & set(env_list("TRAIN") + env_list("VAL") + env_list("SEEDS"))
        assert not overlap, overlap
        (R / "fresh_seeds.json").write_text(json.dumps({"probed": len(probe), "pull_out": pull, "chosen": ok[:30]}, indent=1))
        print(f'FRESH="{" ".join(map(str, ok[:30]))}"')
    elif step == "top":
        eps, train = episodes("s1-"), env_list("TRAIN")
        complete(eps, train, SEARCH_SEEDS, "stage 1")
        ranked = sorted(SEARCH_SEEDS, key=lambda n: (-score(eps, train, n)[0], score(eps, train, n)[1], n))
        (R / "stage1.json").write_text(json.dumps({"ranking": [
            {"noise_seed": n, "train_successes": score(eps, train, n)[0], "train_mean_remaining": score(eps, train, n)[1]}
            for n in ranked], "top": ranked[:4]}, indent=1))
        print(f'TOP="{" ".join(map(str, ranked[:4]))}"')
    elif step == "winner":
        top = json.loads((R / "stage1.json").read_text())["top"]
        s1, s2, train, val = episodes("s1-"), episodes("s2-"), env_list("TRAIN"), env_list("VAL")
        complete(s2, val, top, "stage 2")
        rows = {}
        for n in top:
            (a, ea), (b, eb) = score(s1, train, n), score(s2, val, n)
            rows[n] = {"train_successes": a, "val_successes": b, "combined_successes": a + b,
                       "combined_mean_remaining": (ea * len(train) + eb * len(val)) / (len(train) + len(val))}
        winner = sorted(top, key=lambda n: (-rows[n]["combined_successes"], rows[n]["combined_mean_remaining"], n))[0]
        (R / "selection.json").write_text(json.dumps({"candidates": {str(k): v for k, v in rows.items()},
                                                     "winner": winner}, indent=1))
        print(f"WINNER={winner}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
