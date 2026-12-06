"""Exact tests used by the overnight confirmation studies (docs/noise-search.md).
Run this file to self-test against brute-force enumeration."""
from collections import defaultdict
from itertools import product
from math import comb, sqrt


def poisson_binomial_upper(ps, t):
    """P(sum of independent Bernoulli(p_i) >= t)."""
    dist = [1.0]
    for p in ps:
        new = [0.0] * (len(dist) + 1)
        for k, v in enumerate(dist):
            new[k] += v * (1 - p)
            new[k + 1] += v * p
        dist = new
    return float(sum(dist[t:]))


def exchangeable_noise_test(selected, others):
    """One-sided exact conditional test that one noise beats random noises on the same scenes.

    selected[i] is 0/1 for the selected noise on scene i; others[i] lists 0/1 outcomes of the random noises on scene i.
    H0: within each scene the selected noise's outcome is exchangeable with the random noises' outcomes. Conditional
    on each scene's total successes k_i over n_i noises, the selected noise succeeds with probability k_i / n_i,
    independently across scenes. Returns (T_obs, expected T under H0, p = P(T >= T_obs))."""
    ps = [(s + sum(o)) / (1 + len(o)) for s, o in zip(selected, others)]
    t = int(sum(selected))
    return t, float(sum(ps)), poisson_binomial_upper(ps, t)


def sign_flip_test(diffs):
    """Exact two-sided paired permutation (sign-flip) test of integer per-scene differences."""
    dist = {0: 1.0}
    for d in diffs:
        new = defaultdict(float)
        for s, v in dist.items():
            new[s + d] += v / 2
            new[s - d] += v / 2
        dist = new
    obs = abs(sum(diffs))
    return float(sum(v for s, v in dist.items() if abs(s) >= obs))


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p from discordant counts b (candidate-only successes) and c (base-only successes)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n))


def wilson(k, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _self_test():
    import random
    rng = random.Random(0)
    for _ in range(200):  # exchangeable test vs brute force over which noise is "selected" in each scene
        n_scenes, m = rng.randint(1, 5), rng.randint(1, 4)
        table = [[rng.random() < 0.4 for _ in range(m + 1)] for _ in range(n_scenes)]
        sel, oth = [r[0] for r in table], [r[1:] for r in table]
        t, _, p = exchangeable_noise_test(sel, oth)
        hits = total = 0
        for choice in product(range(m + 1), repeat=n_scenes):
            total += 1
            hits += sum(table[i][j] for i, j in enumerate(choice)) >= t
        assert abs(p - hits / total) < 1e-9, (p, hits / total)
    for _ in range(200):  # sign flip vs brute force
        diffs = [rng.randint(-3, 3) for _ in range(rng.randint(1, 8))]
        obs = abs(sum(diffs))
        hits = sum(abs(sum(s * d for s, d in zip(signs, diffs))) >= obs for signs in product((1, -1), repeat=len(diffs)))
        assert abs(sign_flip_test(diffs) - hits / 2 ** len(diffs)) < 1e-9
    assert abs(mcnemar_exact(6, 0) - 0.03125) < 1e-12 and abs(mcnemar_exact(6, 1) - 0.125) < 1e-12
    assert mcnemar_exact(1, 4) == mcnemar_exact(4, 1) and abs(mcnemar_exact(1, 4) - 0.375) < 1e-12
    lo, hi = wilson(5, 15)
    assert abs(lo - 0.1518) < 1e-3 and abs(hi - 0.5829) < 1e-3, (lo, hi)
    print("exact_tests self-test passed")


if __name__ == "__main__":
    _self_test()
