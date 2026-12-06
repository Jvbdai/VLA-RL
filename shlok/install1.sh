set -ex
source ~/vla-rl-dishwasher/env.sh
conda create -y -q --prefix $P/env python=3.12
conda activate $P/env
pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print('CUDA OK', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
conda clean -y -a -q
echo INSTALL1_DONE
