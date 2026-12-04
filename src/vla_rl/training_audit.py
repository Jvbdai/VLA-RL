"""Periodic training artifacts without extra simulator or VLA inference calls."""
import json
import time
from collections import deque
from stable_baselines3.common.callbacks import BaseCallback
from vla_rl.diagnostics import EpisodeDiagnostics


class TrainingAudit(BaseCallback):
    def __init__(self, output, checkpoint_every=3000):
        super().__init__()
        self.output = output
        self.checkpoint_every = checkpoint_every
        self.episode = EpisodeDiagnostics()
        self.pickup_results = deque(maxlen=100)
        self.pickup_episodes = 0
        self.pickup_successes = 0
        self.last_gripper_flip_fraction = None

    @property
    def pickup_success_rate(self):
        if self.pickup_episodes:
            return self.pickup_successes / self.pickup_episodes
        return None

    def _on_training_start(self):
        self.started = time.perf_counter()
        self.model.save(str(self.output / "td3_step_0"))

    def record(self):
        metrics = {"steps": self.num_timesteps, "updates": self.model._n_updates,
                   "elapsed_s": time.perf_counter() - self.started}
        if self.pickup_results:
            metrics["rollout/pickup_success_rate"] = sum(self.pickup_results) / len(self.pickup_results)
        if self.last_gripper_flip_fraction is not None:
            metrics["rollout/ep_gripper_flip_fraction"] = self.last_gripper_flip_fraction
        for name in ("train/actor_loss", "train/critic_loss", "train/actor_abs_mean"):
            value = self.model.logger.name_to_value.get(name)
            if value is not None:
                metrics[name] = float(value)
        with (self.output / "learning_metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(metrics, allow_nan=False) + "\n")

    def _on_step(self):
        info = self.locals["infos"][0]
        self.episode.update(info)
        if self.locals["dones"][0]:
            record = dict(self.episode.summary(), steps=self.num_timesteps,
                          success=bool(info["is_success"]), episode=info.get("episode"))
            if "gripper_command_flip_fraction" in record:
                self.last_gripper_flip_fraction = record["gripper_command_flip_fraction"]
                self.logger.record("rollout/ep_gripper_flip_fraction", self.last_gripper_flip_fraction)
            if "pickup_success" in info:
                pickup_success = bool(info["pickup_success"])
                record["pickup_success"] = pickup_success
                record.update(info["reward_terms"].get("pickup_diagnostics", {}))
                self.pickup_episodes += 1
                self.pickup_successes += pickup_success
                self.pickup_results.append(pickup_success)
                self.logger.record("rollout/pickup_success_rate", sum(self.pickup_results) / len(self.pickup_results))
            with (self.output / "training_episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            self.episode = EpisodeDiagnostics()
        if self.num_timesteps % 100 == 0:
            self.record()
        if self.num_timesteps % self.checkpoint_every == 0:
            self.model.save(str(self.output / f"td3_step_{self.num_timesteps}"))
        return True

    def _on_training_end(self):
        self.record()
