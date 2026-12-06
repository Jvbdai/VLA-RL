"""Why steering failed: action diversity, saturation, per-scene training curves."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

R = Path.home() / "vla-rl-dishwasher" / "runs" / "steer"
def jsonl(p): return [json.loads(l) for l in p.open()]

eps = jsonl(R / "steer-eval-nominal" / "episodes.jsonl")
print("keys:", sorted(eps[0].keys()))
acts = [np.asarray(e["steering_actions"], float) for e in eps]
print("decisions per episode:", [len(a) for a in acts])
A = np.concatenate(acts)
U = A / np.linalg.norm(A, axis=1, keepdims=True)
print(f"all decisions n={len(A)}; |a| mean {np.linalg.norm(A,axis=1).mean():.3f}; frac |a_i|>0.99: {(np.abs(A)>0.99).mean():.2f}")
C = U @ U.T
iu = np.triu_indices(len(U), 1)
print(f"pairwise cosine over all decisions: mean {C[iu].mean():.3f}, min {C[iu].min():.3f}, median {np.median(C[iu]):.3f}")
first = np.array([a[0] for a in acts]); first /= np.linalg.norm(first, axis=1, keepdims=True)
Cf = first @ first.T; iuf = np.triu_indices(len(first), 1)
print(f"first-decision cosine across 15 scenes: mean {Cf[iuf].mean():.3f}, min {Cf[iuf].min():.3f}")
# random directions in 16-D have cosine ~ N(0, 1/16): sd 0.25
print("signs of mean first action:", np.sign(np.mean([a[0] for a in acts], 0)).astype(int).tolist())

# training: per-seed success, first vs second half of learning phase
tr = jsonl(R / "steer-train" / "training_episodes.jsonl")
learned = [e for e in tr if not e["random_phase"]]
half = len(learned) // 2
by = defaultdict(lambda: [[0, 0], [0, 0], [0, 0]])
for e in tr:
    k = 0 if e["random_phase"] else (1 if learned.index(e) < half else 2)
    by[e["seed"]][k][0] += e["success"]; by[e["seed"]][k][1] += 1
print("\ntraining seed: random-phase | learning 1st half | learning 2nd half")
for s in sorted(by):
    print(f"  {s}: " + " | ".join(f"{a}/{b}" for a, b in by[s]))
# rolling success over learning phase, 60-episode windows
succ = np.array([e["success"] for e in learned], float)
print("rolling success (60-ep windows):", [round(succ[i:i+60].mean(), 2) for i in range(0, len(succ) - 59, 60)])
print("mean raw action norm by thirds:", [round(np.mean([e["mean_raw_action_norm"] for e in learned[i*len(learned)//3:(i+1)*len(learned)//3]]), 3) for i in range(3)])
