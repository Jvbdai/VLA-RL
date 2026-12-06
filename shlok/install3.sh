set -ex
source ~/vla-rl-dishwasher/env.sh
python - <<'PY'
import json, os
from huggingface_hub import snapshot_download
p = snapshot_download("lerobot/smolvla_robocasa", allow_patterns=["*.json", "*.safetensors"])
print("SMOLVLA", p, os.listdir(p))
cfg = json.load(open(os.path.join(p, "config.json")))
vlm = cfg.get("vlm_model_name")
print("VLM", vlm, "load_vlm_weights", cfg.get("load_vlm_weights"))
if vlm:
    q = snapshot_download(vlm, allow_patterns=["*.json", "*.txt", "*.model", "*.jinja"] + ([] if not cfg.get("load_vlm_weights") else ["*.safetensors"]))
    print("VLM_PATH", q, os.listdir(q))
PY
du -sh $HF_HOME
echo INSTALL3_DONE
