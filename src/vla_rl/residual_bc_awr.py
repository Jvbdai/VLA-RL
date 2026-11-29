"""Self-contained Residual Policy, Value Baseline, OU Explorer, and BC/AWR utilities."""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

WORLD_BASE_SLICE_END = 7  # agent_pos[0:7] = world base_pos(3) + world base_quat(4)


def _normalize_obs(
    obs: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    obs_std_min: float,
    mask_world_base: bool,
) -> torch.Tensor:
    x = ((obs - mean) / std.clamp(min=obs_std_min)).clamp(-10.0, 10.0)
    if mask_world_base and x.shape[-1] >= WORLD_BASE_SLICE_END:
        zeros = torch.zeros_like(x[..., :WORLD_BASE_SLICE_END])
        x = torch.cat([zeros, x[..., WORLD_BASE_SLICE_END:]], dim=-1)
    return x


class ResidualPolicyNet(nn.Module):
    """LayerNorm MLP mapping residual-env observations to bounded 6D arm residuals in [-1, 1]."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 6,
        hidden: tuple[int, ...] = (256, 256),
        *,
        mask_world_base: bool = True,
        obs_std_min: float = 5e-2,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden = tuple(int(w) for w in hidden)
        self.mask_world_base = bool(mask_world_base)
        self.obs_std_min = float(obs_std_min)

        self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(self.obs_dim, dtype=torch.float32))

        layers: list[nn.Module] = []
        in_dim = self.obs_dim
        for width in self.hidden:
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.LayerNorm(width))
            layers.append(nn.ReLU())
            in_dim = width
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, self.action_dim)

        # Start at exact zero residual (identity over frozen base policy).
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def set_obs_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.obs_mean.device)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=self.obs_std.device).clamp(min=self.obs_std_min)
        self.obs_mean.copy_(mean_t)
        self.obs_std.copy_(std_t)

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return _normalize_obs(
            obs,
            self.obs_mean,
            self.obs_std,
            obs_std_min=self.obs_std_min,
            mask_world_base=self.mask_world_base,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.normalize(obs)
        return torch.tanh(self.head(self.trunk(x)))

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        device = self.obs_mean.device
        x = torch.as_tensor(obs, dtype=torch.float32, device=device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return self.forward(x).squeeze(0).cpu().numpy().astype(np.float32)


class ValueNet(nn.Module):
    """Lightweight LayerNorm state-value baseline V(s) for AWR advantage estimation."""

    def __init__(
        self,
        obs_dim: int,
        hidden: tuple[int, ...] = (256, 256),
        *,
        mask_world_base: bool = True,
        obs_std_min: float = 5e-2,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.mask_world_base = bool(mask_world_base)
        self.obs_std_min = float(obs_std_min)
        self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(self.obs_dim, dtype=torch.float32))

        layers: list[nn.Module] = []
        in_dim = self.obs_dim
        for width in hidden:
            layers.append(nn.Linear(in_dim, int(width)))
            layers.append(nn.LayerNorm(int(width)))
            layers.append(nn.ReLU())
            in_dim = int(width)
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def set_obs_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.obs_mean.device)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=self.obs_std.device).clamp(min=self.obs_std_min)
        self.obs_mean.copy_(mean_t)
        self.obs_std.copy_(std_t)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = _normalize_obs(
            obs,
            self.obs_mean,
            self.obs_std,
            obs_std_min=self.obs_std_min,
            mask_world_base=self.mask_world_base,
        )
        return self.net(x).squeeze(-1)


class OUExplorer:
    """Temporally correlated Ornstein-Uhlenbeck noise for smooth arm exploration."""

    def __init__(self, dim: int = 6, sigma: float = 0.10, theta: float = 0.15, dt: float = 0.1, seed: int = 0):
        self.dim = int(dim)
        self.sigma = float(sigma)
        self.theta = float(theta)
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(self.dim, dtype=np.float32)

    def reset(self) -> None:
        self.state.fill(0.0)

    def sample(self) -> np.ndarray:
        if self.sigma <= 0.0:
            return np.zeros(self.dim, dtype=np.float32)
        dx = -self.theta * self.state * self.dt + self.sigma * np.sqrt(self.dt) * self.rng.standard_normal(self.dim)
        self.state = (self.state + dx).astype(np.float32)
        return self.state.copy()


def compute_mc_returns(rewards: np.ndarray, gamma: float = 0.99) -> np.ndarray:
    """Discounted Monte-Carlo return-to-go for one episode."""
    returns = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running = float(rewards[i]) + gamma * running
        returns[i] = running
    return returns


def save_hybrid_checkpoint(
    path: Path,
    policy: ResidualPolicyNet,
    *,
    scale: float,
    observation_mode: str,
    task: str = "CloseFridge",
    metadata: dict | None = None,
) -> None:
    payload = {
        "state_dict": policy.state_dict(),
        "obs_dim": policy.obs_dim,
        "action_dim": policy.action_dim,
        "hidden": list(policy.hidden),
        "mask_world_base": bool(policy.mask_world_base),
        "obs_std_min": float(policy.obs_std_min),
        "scale": float(scale),
        "observation_mode": observation_mode,
        "task": task,
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, str(path))


def load_hybrid_checkpoint(path: Path, device: str = "cuda") -> tuple[ResidualPolicyNet, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    policy = ResidualPolicyNet(
        obs_dim=int(payload["obs_dim"]),
        action_dim=int(payload.get("action_dim", 6)),
        hidden=tuple(payload.get("hidden", (256, 256))),
        mask_world_base=bool(payload.get("mask_world_base", False)),
        obs_std_min=float(payload.get("obs_std_min", 1e-3)),
    ).to(device)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, payload


def demo_keep_mask(intervened: np.ndarray, *, pre_drop: int = 0, gap_drop: int = 0, auto_frames: str = "all") -> np.ndarray:
    """Which frames of ONE episode to train on.

    gap_drop: drop hands-off runs of at most this length between two intervened frames (key re-presses).
    pre_drop: drop this many hands-off frames before each takeover (the behaviour the human was reacting to).
    auto_frames="none": keep only intervened frames (the HG-DAgger rule).
    """
    intervened = np.asarray(intervened, dtype=bool)
    if auto_frames == "none":
        return intervened.copy()
    keep = np.ones(len(intervened), dtype=bool)
    on = np.flatnonzero(intervened)
    if len(on) == 0:
        return keep
    merged = intervened.copy()
    for a, b in zip(on[:-1], on[1:]):
        if 0 < b - a - 1 <= gap_drop:
            keep[a + 1 : b] = False
            merged[a + 1 : b] = True
    onsets = np.flatnonzero(merged & ~np.concatenate([[False], merged[:-1]]))
    for start in onsets:
        lo = max(0, start - pre_drop)
        keep[lo:start] &= intervened[lo:start]
    return keep


def balanced_probs(intervened: np.ndarray, kitchen: np.ndarray, intervention_ratio: float) -> np.ndarray:
    """Per-frame sampling probability: every kitchen equal, then intervention vs hands-off at the given ratio."""
    intervened = np.asarray(intervened, dtype=bool)
    probs = np.zeros(len(intervened), dtype=np.float64)
    for k in np.unique(kitchen):
        groups = [((kitchen == k) & intervened, intervention_ratio), ((kitchen == k) & ~intervened, 1.0 - intervention_ratio)]
        total = sum(w for m, w in groups if m.any())
        for m, w in groups:
            if m.any():
                probs[m] = w / total / m.sum()
    return probs / probs.sum()


def apply_approach_bias(action: np.ndarray, bias: np.ndarray, openness: float | None, initial: float | None) -> np.ndarray:
    """Add a constant offset to the arm residual until the door has started to move."""
    moved = openness is not None and initial is not None and openness < initial - 0.05
    if moved:
        return action
    return np.clip(action + bias, -1.0, 1.0).astype(np.float32)


def load_demo_dir(demo_dir: Path, *, pre_drop: int = 0, gap_drop: int = 0, auto_frames: str = "all") -> dict:
    """Load and concatenate all saved intervention .npz episodes from a directory."""
    files = sorted(Path(demo_dir).glob("*.npz"))
    if not files:
        raise ValueError(f"No .npz demo files found in {demo_dir}")

    obs_list, act_list, int_list, seed_list = [], [], [], []
    n_dropped = 0
    scales, modes = set(), set()
    n_success = 0
    for f in files:
        data = np.load(f, allow_pickle=False)
        intervened_ep = data["intervened"].astype(bool)
        keep = demo_keep_mask(intervened_ep, pre_drop=pre_drop, gap_drop=gap_drop, auto_frames=auto_frames)
        n_dropped += int((~keep).sum())
        obs_list.append(data["obs"].astype(np.float32)[keep])
        act_list.append(data["residual"].astype(np.float32)[keep])
        int_list.append(intervened_ep[keep])
        seed_list.append(np.full(int(keep.sum()), int(data["seed"]) if "seed" in data else -1))
        if "scale" in data:
            scales.add(round(float(data["scale"]), 6))
        if "observation_mode" in data:
            modes.add(str(data["observation_mode"].item()))
        if "success" in data and bool(data["success"].item()):
            n_success += 1

    if len(scales) > 1:
        raise ValueError(f"Mixed --scale values in demo directory {demo_dir}: {sorted(scales)}")
    if len(modes) > 1:
        raise ValueError(f"Mixed observation modes in demo directory {demo_dir}: {sorted(modes)}")

    obs = np.concatenate(obs_list, axis=0)
    actions = np.concatenate(act_list, axis=0)
    intervened = np.concatenate(int_list, axis=0)
    return {
        "obs": obs,
        "actions": actions,
        "intervened": intervened,
        "seed": np.concatenate(seed_list, axis=0),
        "n_dropped": n_dropped,
        "n_episodes": len(files),
        "n_success": n_success,
        "scale": next(iter(scales), None),
        "observation_mode": next(iter(modes), None),
    }


def audit_demo_dir(
    demo_dir: Path,
    *,
    window: int = 15,
    k: int = 10,
    label_gap: float = 0.5,
    max_queries: int = 1500,
) -> None:
    """Measure hands-off and opposite-direction label conflicts across saved demos (no simulator needed)."""
    episodes = []
    for f in sorted(Path(demo_dir).glob("*.npz")):
        d = np.load(f, allow_pickle=False)
        episodes.append(
            {
                "obs": d["obs"].astype(np.float64),
                "act": d["residual"].astype(np.float64),
                "int": d["intervened"].astype(bool),
                "open": d["door_openness"] if "door_openness" in d else None,
                "seed": int(d["seed"]),
                "success": bool(d["success"]),
            }
        )
    if not episodes:
        raise ValueError(f"No .npz files in {demo_dir}")

    every = np.concatenate([e["obs"] for e in episodes])
    mean, std = every.mean(0), np.maximum(every.std(0), 0.05)
    dims = np.ones(every.shape[1], dtype=bool)
    dims[:WORLD_BASE_SLICE_END] = False  # masked world base pose
    if every.shape[1] >= 28:
        dims[16:28] = False  # SmolVLA pending action
    for e in episodes:
        e["x"] = ((e["obs"] - mean) / std).clip(-10, 10)[:, dims]

    def _conflict_rates(x, act, inter, ep_id, queries, pool):
        handsoff = opposite = 0.0
        n = 0
        for start in range(0, len(queries), 200):
            q = queries[start : start + 200]
            d2 = (x[q] ** 2).sum(1)[:, None] + (x[pool] ** 2).sum(1)[None, :] - 2.0 * x[q] @ x[pool].T
            d2[ep_id[q][:, None] == ep_id[pool][None, :]] = np.inf
            order = np.argsort(d2, axis=1)[:, :k]
            for row, i in enumerate(q):
                nb = pool[order[row][np.isfinite(d2[row, order[row]])]]
                if len(nb) == 0:
                    continue
                diff = act[nb] - act[i]
                handsoff += np.mean(~inter[nb] & (np.abs(diff).max(1) > label_gap))
                opposite += np.mean(inter[nb] & ((act[nb] * act[i] < 0) & (np.abs(diff) > label_gap)).any(1))
                n += 1
        return (100 * handsoff / n, 100 * opposite / n) if n else (float("nan"), float("nan"))

    rng = np.random.default_rng(0)
    for seed in sorted({e["seed"] for e in episodes}):
        eps = [e for e in episodes if e["seed"] == seed]
        x = np.concatenate([e["x"] for e in eps])
        act = np.concatenate([e["act"] for e in eps])
        inter = np.concatenate([e["int"] for e in eps])
        ep_id = np.concatenate([np.full(len(e["x"]), i) for i, e in enumerate(eps)])
        keep = np.concatenate([demo_keep_mask(e["int"], pre_drop=window, gap_drop=window) for e in eps])
        moved = [
            int(np.argmax(e["open"] < e["open"][0] - 0.05))
            for e in eps
            if e["open"] is not None and (e["open"] < e["open"][0] - 0.05).any()
        ]
        print(
            f"\nkitchen {seed}: {len(eps)} demos ({sum(e['success'] for e in eps)} successful), {len(x)} frames, "
            f"{100 * inter.mean():.0f}% intervened, door first moves at median step "
            f"{int(np.median(moved)) if moved else 'n/a'}"
        )
        q_idx = np.flatnonzero(inter)
        if len(q_idx) == 0:
            print("  no intervened frames")
            continue
        if len(q_idx) > max_queries:
            q_idx = rng.choice(q_idx, max_queries, replace=False)
        if len(eps) < 2:
            print("  need at least 2 demos of this kitchen to compare")
            continue
        raw = _conflict_rates(x, act, inter, ep_id, q_idx, np.arange(len(x)))
        cleaned = _conflict_rates(x, act, inter, ep_id, q_idx, np.flatnonzero(keep))
        dropped = 100 * (~keep).sum() / max(1, (~inter).sum())
        print(
            f"  hands-off conflict : {raw[0]:5.1f}%  ->  {cleaned[0]:5.1f}% after cleaning with window={window} "
            f"(drops {dropped:.0f}% of hands-off frames)"
        )
        print(f"  opposite correction: {raw[1]:5.1f}%  ->  {cleaned[1]:5.1f}%")