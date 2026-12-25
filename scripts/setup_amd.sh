#!/usr/bin/env bash
# One-shot setup of an Azure NV-V710 (Radeon PRO V710, gfx1101) Ubuntu 24.04 VM for the PyTorch/Triton
# experiments. Encodes the fixes found the first time (notebook 00, rows 6-9):
#   phase 1: un-blacklist amdgpu (the Azure image blocks it) + install linux-firmware (gc_11_0_3 etc.)
#            -> reboot required
#   phase 2: python venv + PyTorch ROCm wheel (ships its own ROCm user-space and Triton, so the full
#            ROCm SDK is only needed for hipcc / rocprofv3 labs - not installed here)
# Usage:  bash scripts/setup_amd.sh phase1 ; sudo reboot ; bash scripts/setup_amd.sh phase2
set -euo pipefail
case "${1:-}" in
  phase1)
    sudo sed -i 's/^\s*blacklist amdgpu/# blacklist amdgpu/' /etc/modprobe.d/*.conf || true
    sudo apt-get update -q
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -yq linux-firmware python3-venv python3-pip
    sudo update-initramfs -u
    # /dev/kfd and /dev/dri/renderD* are root:render 0660; without this PyTorch says "No CUDA GPUs".
    sudo usermod -aG render,video "$USER"
    echo "phase1 done - reboot now"
    ;;
  phase2)
    ls /dev/kfd >/dev/null || { echo "/dev/kfd missing: amdgpu not loaded (dmesg | grep amdgpu)"; exit 1; }
    python3 -m venv ~/venv
    ~/venv/bin/pip install -q --upgrade pip
    ~/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/rocm7.2
    ~/venv/bin/pip install -q numpy pandas
    ~/venv/bin/python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))"
    ;;
  sdk)   # hipcc, rocBLAS/hipBLASLt headers, rocprofv3, rocprof-compute: needed by labs/ and the LIVE notebook cells
    sudo mkdir -p /etc/apt/keyrings
    wget -q https://stable.repo.amd.com/rocm/gpg/packages.gpg -O - | gpg --dearmor | sudo tee /etc/apt/keyrings/amdrocm.gpg >/dev/null
    printf "Types: deb\nURIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/\nSuites: stable\nComponents: main\nArchitectures: amd64\nSigned-By: /etc/apt/keyrings/amdrocm.gpg\n" \
      | sudo tee /etc/apt/sources.list.d/amdrocm-stable.sources >/dev/null
    sudo apt-get update -q
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -yq amdrocm-core-sdk10.2-gfx1101 amdrocm-developer-tools10.2
    ~/venv/bin/pip install -q jupyter nbconvert ipykernel matplotlib
    ;;
  *) echo "usage: $0 phase1|phase2|sdk"; exit 2 ;;
esac
