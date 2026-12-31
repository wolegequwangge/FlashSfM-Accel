#!/bin/bash
# One-time setup (Linux, NVIDIA GPU, uv installed). Creates, inside this folder:
#   toolchain/cuda  CUDA 12.6 compiler for our library      toolchain/igs  python env with InstantGS compiled in
#   .venv           benchmarks, COLMAP comparison, video preparation
# Steps whose result already exists are skipped. To put the big folders on another disk, make them symlinks first.
set -eo pipefail; cd "$(dirname "$0")/.."; ROOT=$PWD; mkdir -p toolchain; T=$ROOT/toolchain; M=$T/micromamba; export MAMBA_ROOT_PREFIX=$T/root
[ -x $M ] || { curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -O bin/micromamba > $M; chmod +x $M; }
bash setup/third_party.sh
[ -x $T/cuda/bin/nvcc ] || { C="-p $T/cuda -c nvidia/label/cuda-12.6.3 -c conda-forge"; $M create -y -q $C cuda-nvcc cuda-cudart-dev; }
if ! $T/igs/bin/python -c 'import instantgs, simplejpeg' 2>/dev/null; then
  rm -rf $T/igs; CONDA_OVERRIDE_CUDA=12.9 $M create -y -q -p $T/igs -f setup/env.yml
  (cd third_party/InstantGS; PATH=$T/igs/bin:$PATH MAX_JOBS=${MAX_JOBS:-3} $T/igs/bin/python -m pip install --no-build-isolation .); $T/igs/bin/python -m pip install simplejpeg==1.10.1
fi
# GPU JPEG decoding (optional: without it, photos are decoded on the CPU, about 40 ms slower on garden)
$T/igs/bin/python -m pip install -q --no-deps nvidia-nvimgcodec-cu12==0.10.1.12 nvidia-nvjpeg-cu12==12.4.0.76
# This fork needs e-means in both environments, including existing installs.
FAISS=$(grep '^faiss-cpu==' requirements.txt)
"$T/igs/bin/python" -m pip install -q "$FAISS"
if [ -x .venv/bin/python ]; then
  uv pip install -q --python .venv/bin/python "$FAISS"
else
  uv venv -q -p 3.12 .venv
  VIRTUAL_ENV=$ROOT/.venv uv pip install -q -r requirements.txt
fi
./build.sh; echo "setup done. Try: toolchain/igs/bin/python try_it.py"
