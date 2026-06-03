# 🟣 AMD Dev Cloud → DigitalOcean → ROCm LLM Training

> **Free $100 DigitalOcean credits via AMD Developer Cloud — NO credit card required.**
> Stand up AMD Instinct GPU droplets (MI100/MI200/MI300) and run LLM training / fine-tuning / inference workloads on ROCm.

This repo is a clean walk-through for getting an AMD ROCm-enabled GPU droplet from DigitalOcean, paid for entirely by AMD's developer credit program — no card on file, no surprise charges.

---

## 📋 Prerequisites

- A Gmail account
- 2FA enabled (required for app-specific password)
- A DigitalOcean account you'll create via the AMD link below

---

## 🔗 Key Links

| Step | Link |
|------|------|
| AMD AI Dev Program | https://www.amd.com/en/developer/ai-dev-program.html |
| AMD Developer Profile | https://developer.amd.com/profile/ |
| AMD Cloud Credits Status | https://account.amd.com/en/member/ai-dev-program/cloud-credits.html |
| DO × AMD Free Credit | https://anchor.digitalocean.com/amd-cloud-free-credit.html |
| ROCm Docs | https://rocm.docs.amd.com/ |
| PyTorch ROCm | https://pytorch.org/get-started/pytorch-2.0-with-rocm/ |

---

## 🚀 Step-by-Step Guide

### Step 1: Join AMD Developer Program

1. Visit https://www.amd.com/en/developer/ai-dev-program.html
2. Click **Join Now**
3. Create an account with your email
4. Fill out the developer profile at https://developer.amd.com/profile/
5. Submit your information (be specific about your intended use case — fine-tuning, inference, research, etc.)

### Step 2: Wait for Approval (2–3 Business Days)

- AMD reviews the application manually
- You'll receive an email with a DigitalOcean free-credit link
- The link activates a **$100 free credit** on a fresh DigitalOcean account — no credit card required

### Step 3: Create the DigitalOcean Droplet

1. Open the link from the AMD email
2. Create / activate your DigitalOcean account via the AMD link
3. Click **Create → Droplets**
4. **Pick an image with ROCm pre-installed** (e.g. Ubuntu 22.04 ROCm)
5. Choose a GPU droplet tier (MI100, MI250, or MI300X)
6. Pick a region close to your data
7. SSH in once it boots

### Step 4: Verify ROCm and Run a Test

```bash
# Confirm AMD GPU is visible
rocm-smi

# Confirm PyTorch sees ROCm
python3 -c "import torch; print('CUDA available (ROCm):', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

### Step 5: Install Your Training Stack

#### Option A — Conda + PyTorch ROCm

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b
~/miniconda3/bin/conda init bash
source ~/.bashrc

conda create -n llm python=3.10 -y
conda activate llm

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7
pip install transformers datasets accelerate peft bitsandbytes trl
```

#### Option B — Docker + ROCm

```bash
# Pull the official ROCm PyTorch image
docker pull rocm/pytorch:rocm5.7_ubuntu22.04_py3.10_pytorch_2.0.1

# Test it
docker run -it --rm --device=/dev/kfd --device=/dev/dri --group-add video \
  rocm/pytorch:rocm5.7_ubuntu22.04_py3.10_pytorch_2.0.1 \
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Step 6: Start a Fine-Tuning Job (example)

```bash
# Quick LoRA fine-tune example with TRL
cat > train.py << 'EOF'
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

model_id = "meta-llama/Llama-3.2-1B"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj","k_proj","v_proj","o_proj"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
model = get_peft_model(model, lora)

ds = load_dataset("tatsu-lab/alpaca", split="train[:2000]")

args = TrainingArguments(output_dir="./out", num_train_epochs=1, per_device_train_batch_size=4, gradient_accumulation_steps=4, learning_rate=2e-4, fp16=True, logging_steps=10, save_strategy="no")
trainer = SFTTrainer(model=model, args=args, train_dataset=ds, tokenizer=tok, dataset_text_field="text", max_seq_length=512)
trainer.train()
EOF

python train.py
```

### Step 7: Serve with vLLM or TGI

```bash
# vLLM ROCm build
pip install vllm

python -m vllm.entrypoints.openai.api_server \
  --model ./out \
  --port 8000 \
  --served-model-name my-finetuned
```

Test it:
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"my-finetuned","messages":[{"role":"user","content":"Hello!"}]}'
```

---

## 🖥️ Expected GPU Performance (LLM workloads)

| GPU | VRAM | Suggested Models | Notes |
|-----|------|------------------|-------|
| MI100 | 32 GB | 7B QLoRA / 13B inference | Best entry tier |
| MI250 | 128 GB | 30B fine-tune / 70B inference | Sweet spot |
| MI300X | 192 GB | 70B fine-tune / multi-7B training | Beast mode |

> Use `bitsandbytes` 4-bit + QLoRA to fit larger models on smaller VRAM.

---

## 🔄 Multi-Account Strategy

Each AMD Developer account → $100 DO credits → 1 GPU droplet.
You can apply with multiple AMD accounts (different emails, different project descriptions) to scale compute.

Best uses for the credit window:
- Hyperparameter sweeps across many droplets
- Multi-node training (one droplet per node)
- Parallel inference benchmarks

---

## 📊 Monitoring & Persistence

```bash
# Live GPU stats
watch -n 1 rocm-smi

# Persist training logs to your local machine
rsync -avz droplet:~/out/ ./out-backup/
```

---

## 🐛 Troubleshooting

### `torch.cuda.is_available()` returns `False`
- Make sure the droplet image had ROCm pre-installed
- Run `rocm-smi` first — if the GPU isn't visible, reinstall ROCm drivers
- Confirm your user is in the `video` and `render` groups: `sudo usermod -aG video,render $USER`

### `ImportError: libhsa-runtime64.so`
```bash
sudo apt install rocm-dev -y
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
```

### Out of memory
- Enable QLoRA (`bitsandbytes` 4-bit)
- Lower `per_device_train_batch_size`
- Enable `gradient_checkpointing`
- Use `device_map="auto"` for automatic sharding

### SSH disconnect kills your job
Use `screen` or `tmux`:
```bash
screen -S train
python train.py
# Ctrl+A, D to detach
# screen -r train to reattach
```

---

## 💰 Cost Math

```
Credit: $100 free
Droplet cost: ~$2-3/hour (MI100/MI250)
Runtime on credit: ~30-50 hours
```

Plenty for a serious fine-tune + inference benchmark. For long-running training, plan to use multi-account or pay out of pocket.

---

## 📜 License

MIT — Use freely, share freely.

## 🔗 Resources

- [AMD ROCm Documentation](https://rocm.docs.amd.com/)
- [PyTorch ROCm](https://pytorch.org/get-started/pytorch-2.0-with-rocm/)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)
- [vLLM](https://docs.vllm.ai/)
- [DigitalOcean GPU Droplets](https://www.digitalocean.com/products/gpu-droplets)

---

*Built by the community. Train on! 🟣🤖*
