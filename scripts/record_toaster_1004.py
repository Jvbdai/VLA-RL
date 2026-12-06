import json
import os
import sys
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parents[1]
num_episodes = 1
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1011
out = root / "runs" / f"toaster-{seed}-video-{datetime.now():%Y%m%d-%H%M%S}"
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
    f"--seed={seed}",
    "--rename_map=" + json.dumps(cameras),
    f"--output_dir={out}",
]

with patch.object(RoboCasaEnv, "reset", reset_with_training_label):
    lerobot_eval.main()

report = json.loads((out / "eval_info.json").read_text(encoding="utf-8"))
overall = report["overall"]
print(f"Seed {seed} replay: {overall['n_success']}/{overall['n_episodes']} successful")

videos = list(out.rglob("*.mp4"))
if videos:
    print(f"Video: {videos[0]}")
    os.startfile(str(videos[0]))
else:
    print(f"No MP4 found in {out}")