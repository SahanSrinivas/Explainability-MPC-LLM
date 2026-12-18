# PROMPT.md — next session: Step 5b (QLoRA Qwen2.5-7B-Instruct on RunPod)

Paste this into the next Claude Code session, or tell it to "read CLAUDE.md and PROMPT.md and continue".

---

You are continuing the explainable-MPC project. **Read `CLAUDE.md` fully first.** Follow its working rules: step by step, no invented numbers, checks fixed before running, honest PASS/FAIL. Steps 1–5a are done; the Step 5a scoreboard on a MacBook with Qwen2.5-0.5B is in `results/step5/scoreboard.csv`. This session runs **Step 5b on a rented RunPod RTX 4090: QLoRA Qwen2.5-7B-Instruct on the same JSONL files**.

## 0. Preconditions

- The chat-messages dataset exists at `results/dataset/{train,val,test,ood}.jsonl` (4099 / 303 / 326 / 3230 examples). Do not regenerate.
- The scorer is fixed at `score.py`. **Do not change its metrics or thresholds** — the whole point is that Step 5a's `numbers_ok ≈ 0.24` be comparable with Step 5b's result.
- `train_runpod.py` and `RUNPOD.md` are written and reviewed. Read `RUNPOD.md` end to end.

## 1. Launch the pod (author action, not the agent's)

- Pick a single RTX 4090 24 GB, Community Cloud, PyTorch template (see RUNPOD.md for exact strings).
- **Verify the current $/h price before you commit.** Do not quote older estimates.
- SSH into the pod; upload `results/dataset/`, `train_runpod.py`, `format_chat.py`, `score.py`.

## 2. Train

```bash
pip install -U "torch>=2.4" transformers trl peft accelerate bitsandbytes datasets
python train_runpod.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --train results/dataset/train.jsonl \
  --val   results/dataset/val.jsonl \
  --out   models/lora_7b \
  --epochs 2 --batch-size 2 --grad-accum 8 \
  --lora-rank 16 --learning-rate 2e-4 --max-seq-length 1800
```

Watch the first 25-step log: if `tokens/s < 1200` the time estimate (≈ 2 h) will slip; drop `max_seq_length` to 1500 (p95 is 1590) or switch to Unsloth before letting it run for hours.

## 3. Pull the adapter back; score locally

```bash
# on the pod
tar czf lora_7b.tar.gz -C models lora_7b && scp -P <PORT> lora_7b.tar.gz <mac>:~/project/

# on the Mac
mkdir -p models && tar xzf lora_7b.tar.gz -C models
python scoreboard.py \
  --base-model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --adapter-path models/lora_7b \
  --variants lora --splits val test ood --limit 150
```

Caveat: HF-trained adapters are usually usable with the mlx-community 4-bit base **but it is not guaranteed**. If scores look nothing like the pod's eval loss implied, rescore on the pod against the full bf16 base and copy the predictions back; `score.py predict` will do the metrics.

## 4. Done means

- `models/lora_7b/adapter_model.safetensors` saved; weights not committed (git-ignored).
- `results/step5/scoreboard.csv` has a new row `variant=lora_7b` for val / test / OOD, printed next to the Step 5a 0.5B row.
- **`numbers_ok` on test is above Step 5a's 0.24.** If it is not, say so and investigate — do not move the metric.
- Short Step 5b addendum appended to `notebook_src/step5_cells.py`'s summary (no new cells unless a result needs a plot).
- `CLAUDE.md` updated with the Step 5b result; `PROMPT.md` updated for Step 6 (the Medium article write-up).
- Pod **stopped** (see RUNPOD.md checklist).

## Open decisions (ask before deciding silently)

1. Whether to also include a few paraphrased copies of each template explanation in the 7B training set (JSON block unchanged), to make the model less brittle on numbers. Default: **no** for Step 5b; keep the 0.5B / 7B comparison apples-to-apples.
2. Whether to train on DMC A/B records too (now: C only). Default: **no** for Step 5b, same reason.
3. Whether to expose `effects` to the model (currently hidden). Default: **no**. The faithfulness test only works while the what-if ground truth stays hidden.
