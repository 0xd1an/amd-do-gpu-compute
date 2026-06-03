#!/bin/bash
# AMD Dev Cloud GPU Compute Setup Script
# Usage: ./setup.sh
# Sets up a fresh AMD DO droplet with PyTorch ROCm for LLM workloads.

set -e

echo "=========================================="
echo "🟣 AMD Dev Cloud GPU Compute Setup"
echo "=========================================="

# Step 1: Verify ROCm
echo ""
echo "[1/5] Checking ROCm installation..."
if ! command -v rocm-smi &> /dev/null; then
    echo "⚠️  ROCm not detected! Make sure you selected a ROCm-enabled image when creating the droplet."
    echo "Install manually: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/"
    exit 1
fi

rocm-smi

# Step 2: Install base tools
echo ""
echo "[2/5] Installing screen + dependencies..."
if ! command -v screen &> /dev/null; then
    sudo apt update -qq && sudo apt install screen -y -qq
fi

# Step 3: Install Miniconda
echo ""
echo "[3/5] Setting up conda environment..."
if ! command -v conda &> /dev/null; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p ~/miniconda3
    ~/miniconda3/bin/conda init bash
fi

export PATH="$HOME/miniconda3/bin:$PATH"
source ~/.bashrc 2>/dev/null || true

conda create -n llm python=3.10 -y 2>/dev/null || echo "llm env already exists"

# Step 4: Install PyTorch ROCm + training libs
echo ""
echo "[4/5] Installing PyTorch ROCm + ML libraries..."
~/miniconda3/envs/llm/bin/pip install -q \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7
~/miniconda3/envs/llm/bin/pip install -q \
    transformers datasets accelerate peft bitsandbytes trl

# Step 5: Verify GPU access
echo ""
echo "[5/5] Verifying GPU access..."
~/miniconda3/envs/llm/bin/python3 -c "
import torch
print('PyTorch:', torch.__version__)
print('ROCm available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM:', torch.cuda.get_device_properties(0).total_mem / 1e9, 'GB')
else:
    print('⚠️  GPU not accessible — check ROCm install')
"

echo ""
echo "=========================================="
echo "✅ Setup complete!"
echo ""
echo "Activate env:   conda activate llm"
echo "Test GPU:       python -c 'import torch; print(torch.cuda.is_available())'"
echo "Monitor:        watch -n 1 rocm-smi"
echo ""
echo "For LLM fine-tuning examples, see README.md"
echo "=========================================="
echo "Done! 🟣🤖"
