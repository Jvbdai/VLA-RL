import json
import os
import sys
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parents[1]
num_episodes = 30
out = root / "runs" / f"close-toaster-{num_episodes}-{datetime.now():%Y%m%d-%H%M%S}"
out.mkdir(parents=True, exist_ok=True)
os.chdir(root / "robocasa")
os.environ["HF_HUB_OFFLINE"] = "1"

from huggingface_hub import snapshot_download
from lerobot.sim.integrations.robocasa import RoboCasaEnv
from unittest.mock import patch
from lerobot.scripts import lerobot_eval

original_reset = RoboCasaEnv.reset

def reset_with_training_label(self, *args, **kwargs):
    result = original_reset(self, *args, **kwargs)
    self.task_description = "CloseToasterOvenDoor"
    return result

checkpoint = snapshot_download(
    "lerobot/smolvla_robocasa",
    revision="f7af588d11e30b0069f200792fb285904b74c80b",
    allow_patterns=["*.json", "*.safetensors"],
    local_files_only=True,
)
cameras = {
    "observation.images.robot0_agentview_left": "observation.images.camera1",
    "observation.images.robot0_agentview_right": "observation.images.camera2",
    "observation.images.robot0_eye_in_hand": "observation.images.camera3",
}
sys.argv = [
    "lerobot-eval",
    f"--policy.path={checkpoint}",
    "--policy.device=cuda",
    "--env.type=robocasa",
    "--env.task=CloseToasterOvenDoor",
    "--env.split=target",
        f"--eval.n_episodes={num_episodes}",
    "--eval.batch_size=1",
    "--eval.use_async_envs=false",
    "--seed=1000",
    "--rename_map=" + json.dumps(cameras),
    f"--output_dir={out}",
]

evaluate = lerobot_eval.eval_policy_all

def evaluate_without_videos(*args, **kwargs):
    kwargs["max_episodes_rendered"] = 0
    kwargs["videos_dir"] = None
    return evaluate(*args, **kwargs)

with patch.object(RoboCasaEnv, "reset", reset_with_training_label), \
     patch.object(lerobot_eval, "eval_policy_all", evaluate_without_videos):
    lerobot_eval.main()

report = json.loads((out / "eval_info.json").read_text(encoding="utf-8"))
overall = report["overall"]
successes = report["per_task"][0]["metrics"]["successes"]
winning_seeds = [seed for seed, won in enumerate(successes, start=1000) if won]

print(f"Toaster door closures: {overall['n_success']}/{overall['n_episodes']}")
print(f"Successful seeds: {winning_seeds}")
print(f"Report: {out / 'eval_info.json'}")