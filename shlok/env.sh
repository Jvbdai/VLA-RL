# Source this before any project command: keeps every download inside ~/vla-rl-dishwasher.
export P=$HOME/vla-rl-dishwasher
export CONDA_PKGS_DIRS=$P/cache/conda-pkgs
export PIP_CACHE_DIR=$P/cache/pip
export HF_HOME=$P/cache/hf
export TORCH_HOME=$P/cache/torch
export NUMBA_CACHE_DIR=$P/cache/numba
export XDG_CACHE_HOME=$P/cache/xdg
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
source $HOME/miniforge3/etc/profile.d/conda.sh
[ -d $P/env ] && conda activate $P/env
cd $P
