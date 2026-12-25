#!/usr/bin/env bash
# One-time setup of an Ubuntu 24.04 Azure VM with an NVIDIA GPU (tested on NC4as_T4_v3 / Tesla T4).
#   stage 1 (this script, first run): driver + CUDA toolkit (nvcc, Nsight Systems, Nsight Compute), reboot
#   stage 2 (second run, after reboot): Python venv with PyTorch (CUDA 12.8 wheels, Triton included)
# Run:  bash ~/gpu/scripts/setup_nvidia.sh   (twice; it tells you when to reboot)
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
CUDA_VER=12-8

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo "== stage 1: NVIDIA driver + CUDA toolkit =="
  sudo apt-get update -q
  sudo apt-get install -y -q build-essential git ninja-build python3-venv python3-dev "linux-headers-$(uname -r)"
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb
  sudo apt-get update -q
  # nvidia-open = the open-source kernel module flavour (Turing and newer); cuda-toolkit-12-8 = nvcc,
  # libraries, cuobjdump, nsight-compute (ncu) and nsight-systems (nsys).
  sudo apt-get install -y -q nvidia-open "cuda-toolkit-${CUDA_VER}"
  # Let non-root users read GPU performance counters (otherwise ncu reports ERR_NVGPUCTRPERM).
  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
  sudo update-initramfs -u
  grep -q cuda-12.8 ~/.bashrc || echo 'export PATH=/usr/local/cuda-12.8/bin:$PATH' >> ~/.bashrc
  echo "== stage 1 done: reboot now (sudo reboot), then run this script again =="
  exit 0
fi

echo "== stage 2: Python environment =="
nvidia-smi
export PATH=/usr/local/cuda-12.8/bin:$PATH
python3 -m venv ~/venv
source ~/venv/bin/activate
pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cu128
pip install -q numpy pytest ninja
python - <<'EOF'
import torch, triton
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__)
print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
EOF
# CUTLASS is header-only: clone it for lab 04.
[ -d ~/cutlass ] || git clone -q --depth 1 https://github.com/NVIDIA/cutlass.git ~/cutlass
echo "== setup complete =="
