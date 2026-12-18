# RUNPOD.md — Step 5b: QLoRA Qwen2.5-7B-Instruct on a rented RTX 4090

This file is a runbook for the pod operator (the author). Step 5a on the Mac is already done; this
step just re-trains on the **same chat-messages JSONL files** with a 14× larger model.

## Pod spec

- **GPU:** 1× RTX 4090 24 GB (`QLoRA 7B, r=16, max_seq ≈ 1800` fits comfortably; peak VRAM ≈ 14–17 GB).
- **Template:** `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (or the latest "PyTorch 2.x + CUDA 12.x" community template). Any image with bitsandbytes build support works.
- **Disk:** container 20 GB is plenty (base model ≈ 15 GB in bf16, 4-bit quantised in memory).
- **Network:** fine on the default SSH-only pod.

## Price check before quoting

**Verify the current RunPod price for a 4090 Community Cloud spot before telling anyone a number.**
Earlier guesses ($0.35–0.70 /h and $2–4 /run) were **not** verified in this repo. Check the price
on the RunPod console at pod-creation time — include region, tier (Community vs Secure Cloud) and
whether it is a spot/interruptible or on-demand instance.

## Setup on the pod

```bash
# 1. upload the project (scp from Mac; models/ and results/dataset/ are needed; the notebook and
#    source are optional)
scp -P <PORT> -r results/dataset train_runpod.py format_chat.py score.py <pod>:~/work/

# 2. install deps (pin to known-good versions matching this file's imports)
pip install -U "torch>=2.4" transformers trl peft accelerate bitsandbytes datasets

# 3. verify GPU
python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0))"
```

## Train

```bash
cd ~/work
python train_runpod.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --train results/dataset/train.jsonl \
  --val   results/dataset/val.jsonl \
  --out   models/lora_7b \
  --epochs 2 \
  --batch-size 2 --grad-accum 8 \
  --lora-rank 16 --learning-rate 2e-4 \
  --max-seq-length 1800
```

### Time and cost estimate (checked, with explicit assumptions)

- **Dataset size (measured):** 4099 train examples, median 1321 tokens / example, ≈ **5.2 M total
  tokens / epoch** (≈ 1.8 M loss-bearing with `completion_only_loss=True`).
- **Throughput assumption (NOT measured on this pod — verify in the first few logging steps):**
  ~1200–2000 tokens / second for 7B QLoRA on a single 4090 with bf16 and gradient checkpointing.
- **Resulting time at 1500 tok/s × 2 epochs:** 10.4 M / 1500 ≈ **1.9 hours of training**, plus
  ~5 min model download and ~5 min eval. Allow **~2.5 hours total pod time** for one run.
- **Cost:** = (verified $/h) × ~2.5 h. **Do the math at pod-launch time.**

If throughput is lower than 1200 tok/s, either (a) reduce `--max-seq-length` to 1500 (p95 is 1590
tokens), (b) drop `--grad-accum` to 4, or (c) switch to Unsloth which is ~2× faster in practice.

## Pull adapters back and score locally

```bash
# on the pod
tar czf lora_7b.tar.gz -C models lora_7b

# on the Mac
scp -P <PORT> <pod>:~/work/lora_7b.tar.gz .
mkdir -p models && tar xzf lora_7b.tar.gz -C models
python scoreboard.py \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --adapter-path models/lora_7b \
  --variants lora \
  --splits val test ood
```

(Qwen2.5-7B-Instruct bf16 is big; on the Mac you'll want the 4-bit MLX port
`mlx-community/Qwen2.5-7B-Instruct-4bit`. Load it with `--base-model mlx-community/Qwen2.5-7B-Instruct-4bit`
and use the same adapter *only if* it was trained against that base — otherwise rescore on the pod.)

## **STOP THE POD WHEN TRAINING IS DONE.**

Interruptible 4090s are billed per minute. A forgotten pod can cost more than the run.

```bash
# from the RunPod CLI, or via the web console:
runpodctl stop pod <pod-id>
```

## Checklist before you leave the pod

- [ ] `models/lora_7b/adapter_config.json` and `adapter_model.safetensors` exist (both < 200 MB).
- [ ] The eval loss at the last logged step is **lower** than at step 200 (otherwise training
      collapsed — rerun with lower LR).
- [ ] You have `tar czf`'d the adapter and copied it off the pod.
- [ ] Pod is **stopped** (not just logged out of).
