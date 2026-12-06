"""Exploratory, after the pre-registered analysis: do noise seeds differ in quality on the fresh scenes?
Within-scene permutation test of the spread of per-seed totals (as in stage 1). Usage: python search_extra.py"""
import json
import random
from pathlib import Path

R = Path.home() / "vla-rl-dishwasher" / "runs" / "search"
FRESH = [int(s) for s in (R / "fresh.env").read_text().split("=", 1)[1].strip().strip('"').split()]
eps = {}
for f in R.glob("s3-*/episodes.jsonl"):
    for line in f.open():
        e = json.loads(line)
        eps[(e["seed"], e["policy_seed"])] = int(bool(e["success"]))


def spread_test(arms, n_perm=50000):
    cols = [[eps[(s, n)] for n in arms] for s in FRESH]
    totals = lambda cs: [sum(c[j] for c in cs) for j in range(len(arms))]
    mean = sum(map(sum, cols)) / len(arms)
    stat = lambda cs: sum((t - mean) ** 2 for t in totals(cs))
    obs, rng, hits = stat(cols), random.Random(0), 0
    for _ in range(n_perm):
        perm = []
        for c in cols:
            c = c[:]
            rng.shuffle(c)
            perm.append(c)
        hits += stat(perm) >= obs - 1e-9
    return totals(cols), (hits + 1) / (n_perm + 1)


for arms, label in [([1000, 1001, 1002, 1003], "random seeds only"), ([0, 1000, 1001, 1002, 1003], "all 5 arms")]:
    t, p = spread_test(arms)
    print(f"{label} {arms}: successes {t}; within-scene permutation p = {p:.4f}")
