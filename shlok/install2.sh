set -ex
source ~/vla-rl-dishwasher/env.sh
cd $P/repo
printf "torch==2.7.1\ntorchvision==0.22.1\nnumpy==2.2.5\nmujoco==3.3.1\n" > $P/constraints.txt
export PIP_CONSTRAINT=$P/constraints.txt PIP_NO_CACHE_DIR=1
pip install -e robosuite
pip install -e "third_party/lerobot[smolvla]"
pip install -e robocasa --no-deps
pip install numba==0.61.2 scipy==1.15.3 pygame Pillow opencv-python pyyaml pynput tqdm termcolor imageio imageio-ffmpeg h5py lxml "gymnasium>=1.1.1,<1.3" stable-baselines3==2.7.0 pytest
pip install -e . --no-deps
pip check || true
python -c "import torch, mujoco, numpy, gymnasium, stable_baselines3, transformers, lerobot, robosuite, robocasa; print('IMPORTS OK', torch.__version__, mujoco.__version__, numpy.__version__, gymnasium.__version__, stable_baselines3.__version__, transformers.__version__)"
python robocasa/robocasa/scripts/setup_macros.py || true
yes y | python robocasa/robocasa/scripts/download_kitchen_assets.py --type textures fixtures_lightwheel objs_objaverse objs_lightwheel
find robocasa/robocasa/models/assets -name "*.zip" -delete
du -sh robocasa/robocasa/models/assets
echo INSTALL2_DONE
