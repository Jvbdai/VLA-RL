"""Results of the rack noise search (docs/noise-search.md). Usage: python search_summarize.py"""
import json
import random
from collections import Counter
from pathlib import Path

from exact_tests import exchangeable_noise_test, mcnemar_exact, wilson

P = Path.home() / "vla-rl-dishwasher" / "runs"
R, RK = P / "search", P / "rack"
RANDOM_ARMS = [1000, 1001, 1002, 1003]


def env_list(path, name):
    for line in path.read_text().splitlines():
        if line.startswith(name + "="):
            return [int(s) for s in line.split("=", 1)[1].strip('"').split()]
    return []


def eps(glob, root=R):
    out = {}
    for f in sorted(root.glob(glob)):
        for line in f.open():
            e = json.loads(line)
            out[(e["seed"], e["policy_seed"])] = e
    return out


def kind(e):
    if e["success"]:
        return "success"
    pos = 1.0 - e["final_task_error"]
    return "pushed_in" if pos < 0.47 else ("unmoved" if pos <= 0.53 else "partial")


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


TRAIN, VAL = env_list(RK / "seeds.env", "TRAIN"), env_list(RK / "seeds.env", "VAL")
FRESH = env_list(R / "fresh.env", "FRESH") if (R / "fresh.env").exists() else []
print("# Rack noise search: results\n")
print(f"Fresh pull-out test scenes ({len(FRESH)}): {' '.join(map(str, FRESH))}\n")

s1 = eps("s1-*/episodes.jsonl")
print("## Stage 1: 32 noise seeds on the 10 training scenes\n")
if s1:
    seeds = sorted({n for _, n in s1})
    table = {n: [int(bool(s1[(s, n)]["success"])) for s in TRAIN if (s, n) in s1] for n in seeds}
    ranked = sorted(seeds, key=lambda n: (-sum(table[n]), n))
    print("Successes out of 10, best first: " + ", ".join(f"{n}: {sum(table[n])}" for n in ranked))
    total = sum(map(sum, table.values()))
    print(f"\n- Overall {total}/{sum(map(len, table.values()))} = {total / max(1, sum(map(len, table.values()))):.2f}")
    if all(len(v) == len(TRAIN) for v in table.values()):
        # Do noise seeds differ beyond chance? Permute each scene's outcomes across seeds (scenes are blocks).
        stat = lambda t: sum((sum(t[n]) - total / len(seeds)) ** 2 for n in seeds)
        obs, rng, hits = stat(table), random.Random(0), 0
        cols = [[table[n][i] for n in seeds] for i in range(len(TRAIN))]
        for _ in range(20000):
            perm = {n: [] for n in seeds}
            for col in cols:
                shuffled = col[:]
                rng.shuffle(shuffled)
                for n, v in zip(seeds, shuffled):
                    perm[n].append(v)
            hits += stat(perm) >= obs - 1e-9
        print(f"- Do noise seeds differ in quality? Within-scene permutation test of the spread of per-seed totals: "
              f"p = {(hits + 1) / 20001:.4f}")
        a = [sum(table[n][:5]) for n in seeds]
        b = [sum(table[n][5:]) for n in seeds]
        r, p = spearman(a, b)
        print(f"- Is a seed's quality consistent across scenes? Spearman between training scenes 1-5 and 6-10 over "
              f"the 32 seeds: r = {r:.2f} (p = {p:.3f})")
    passk = eps("p*/episodes.jsonl", P / "passk")
    if passk and all((s, n) in s1 for s in TRAIN for n in range(8)):
        tr = [sum(bool(s1[(s, n)]["success"]) for s in TRAIN) for n in range(8)]
        va = [sum(bool(passk[(s, n)]["success"]) for s in VAL) for n in range(8)]
        r, p = spearman(tr, va)
        print(f"- Seeds 0-7, training vs validation successes: {list(zip(range(8), tr, va))}; Spearman r = {r:.2f} (p = {p:.3f})")

print("\n## Stage 2: selection on the 10 validation scenes\n")
if (R / "selection.json").exists():
    sel = json.loads((R / "selection.json").read_text())
    for n, row in sel["candidates"].items():
        print(f"- noise seed {n}: training {row['train_successes']}/10, validation {row['val_successes']}/10, "
              f"combined {row['combined_successes']}/20, mean remaining {row['combined_mean_remaining']:.3f}")
    print(f"- **Selected noise seed: {sel['winner']}**")
s2, passk = eps("s2-*/episodes.jsonl"), eps("p*/episodes.jsonl", P / "passk")
rerun = [(k, e, passk[k]) for k, e in s2.items() if k in passk]
if rerun:
    same_state = sum(e["initial_state_sha256"] == q["initial_state_sha256"] for _, e, q in rerun)
    same_out = sum(bool(e["success"]) == bool(q["success"]) for _, e, q in rerun)
    gap = max(abs(e["final_task_error"] - q["final_task_error"]) for _, e, q in rerun)
    print(f"- Determinism check (re-run vs the earlier pass@K episodes, {len(rerun)} episodes): identical initial states "
          f"{same_state}/{len(rerun)}, same success {same_out}/{len(rerun)}, largest final-travel difference {gap:.4f}")

print("\n## Stage 3: 30 fresh pull-out scenes (primary test)\n")
s3 = eps("s3-*/episodes.jsonl")
winner = json.loads((R / "selection.json").read_text())["winner"] if (R / "selection.json").exists() else None
arms = [winner] + [n for n in [0] + RANDOM_ARMS if n != winner] if winner is not None else []
if s3 and winner is not None and all((s, n) in s3 for s in FRESH for n in arms):
    print("| Noise seed | Role | Successes / 30 | 95% CI | Mean remaining travel | Outcome types |")
    print("| --- | --- | :---: | :---: | :---: | --- |")
    for n in arms:
        rows = [s3[(s, n)] for s in FRESH]
        k = sum(bool(e["success"]) for e in rows)
        lo, hi = wilson(k, len(rows))
        role = "selected" if n == winner else ("seed 0" if n == 0 else "random")
        print(f"| {n} | {role} | {k} | {lo:.2f}-{hi:.2f} | {sum(e['final_task_error'] for e in rows) / len(rows):.3f} | "
              f"{dict(Counter(kind(e) for e in rows))} |")
    rand = [[int(bool(s3[(s, n)]["success"])) for n in RANDOM_ARMS] for s in FRESH]
    kr = sum(map(sum, rand))
    print(f"\nRandom noise (seeds {RANDOM_ARMS}) pooled: {kr}/{len(rand) * len(RANDOM_ARMS)} = "
          f"{kr / (len(rand) * len(RANDOM_ARMS)):.3f}; scenes solved by at least one random noise: "
          f"{sum(any(r) for r in rand)}/{len(rand)}")
    hashes = {s: {s3[(s, n)]["initial_state_sha256"] for n in arms} for s in FRESH}
    print(f"Pairing check: scenes with identical initial states across all arms: {sum(len(h) == 1 for h in hashes.values())}/{len(FRESH)}\n")
    for n, label in [(winner, "PRIMARY: selected noise"), (0, "Secondary: noise seed 0")]:
        if label.startswith("Secondary") and winner == 0:
            continue
        sel = [int(bool(s3[(s, n)]["success"])) for s in FRESH]
        t, exp, p = exchangeable_noise_test(sel, rand)
        print(f"- {label} ({n}) vs random noise: {t}/30 successes vs {exp:.2f} expected if it were a random noise; "
              f"exact one-sided p = {p:.4g}")
        for m in RANDOM_ARMS:
            j = RANDOM_ARMS.index(m)
            b = sum(sel[i] and not rand[i][j] for i in range(len(FRESH)))
            c = sum(rand[i][j] and not sel[i] for i in range(len(FRESH)))
            print(f"    vs noise {m}: rescues {b}, regressions {c}, exact McNemar p = {mcnemar_exact(b, c):.3g}")
    print("\nPer scene (selected / seed 0 / random 1000-1003): " + ", ".join(
        f"{s}: {''.join('S' if s3[(s, n)]['success'] else '.' for n in arms)}" for s in FRESH))
else:
    print("Not complete yet.")
