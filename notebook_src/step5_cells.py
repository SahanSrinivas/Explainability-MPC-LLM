"""Step 5 cells: dataset summary and Step 5a scoreboard on the Mac.

These cells only READ result files (results/dataset/*, results/step5/*). No long runs in the
notebook. The full pipeline (scenario generation, LoRA training, inference) is in:
    scenarios.py        generate explanation records
    format_chat.py      build chat-messages JSONL
    score.py            faithfulness metrics (fixed before training)
    scoreboard.py       run the model variants
    RUNPOD.md           Step 5b: QLoRA Qwen2.5-7B-Instruct on a rented 4090 (deferred)
"""
from nbformat.v4 import new_markdown_cell as md, new_code_cell as code


SUMMARY5 = r"""### Step 5 — summary (0.5B pipeline proof + 7B QLoRA)

**Dataset:** 7958 explanation records across 35 random scenarios on the Mac (24 in-distribution + 11 OOD with hidden events; one OOD scenario timed out on an ill-conditioned QP and was dropped). The chat-messages split is **train 4099 / val 303 / test 326 / OOD 3230**, held out by scenario, never by record. The pod run of `scenarios.py --meta-seed 42` produced a similar but not identical set (33 scenarios survived — two different scenarios hit the ill-conditioned QP). The 7B was trained on the pod records.

**Scorer fixed before training (`score.py`).** Metrics: JSON parses, fan+heater direction, primary cause (core faithfulness), limits-held/relaxed F1, zig-zag flag, every number in the text within tolerance of the record (no invented numbers) and a hallucination count. Sanity: scores template explanations at 100 % on binaries and 0 hallucinations (PASS).

**Step 5a — 0.5B on the Mac (Apple silicon).** `mlx-community/Qwen2.5-0.5B-Instruct-4bit`, LoRA via `mlx_lm.lora` rank 8 / 8 layers / 500 iters / batch 2 / lr 1e-4 / `--mask-prompt`. Trainable 0.297 % (1.47 M / 494 M). Val loss 2.15 → 0.026 in ~17 min.

**Step 5b — 7B QLoRA on RunPod.** `Qwen/Qwen2.5-7B-Instruct` 4-bit, LoRA via TRL+PEFT rank 16 / all 28 layers × 7 modules / 460 iters (2 epochs) / batch 2 × grad-accum 8 / lr 2e-4 / `completion_only_loss=True`. Trainable 0.527 % (40 M / 7.66 B). Train loss 0.90 → 0.48, eval loss 0.516, token accuracy 0.81. ~3 h 15 min on an RTX PRO 4000 Blackwell ($0.90/h, ≈ $3). The HF-PEFT adapter is converted to mlx-lm format with `convert_hf_lora_to_mlx.py` (transposes lora_A/lora_B, qualifies module names) so the Mac can score it against the 4-bit MLX base.

**Scoreboard (100 examples per split, `results/step5/scoreboard.csv`):**

| metric | split | baseline | 0.5B LoRA | **7B LoRA** |
|---|---|---:|---:|---:|
| cause_fan   | val  | 0.77 | 0.75 | **0.87** |
| cause_fan   | test | 0.13 | **0.70** | **0.70** |
| cause_fan   | ood  | 0.83 | **0.95** | 0.90 |
| limits_held F1 | val/test/ood | 0.89 / 0.01 / 0.64 | 1.00 / 0.99 / 0.99 | **1.00 / 1.00 / 1.00** |
| hidden_cows | test/ood | 0.00 / 0.04 | 0.99 / 0.97 | **0.99 / 1.00** |
| **numbers_ok** | val/test/ood | 1.00 / 1.00 / 1.00 | 0.66 / 0.33 / 0.30 | **0.93 / 0.56 / 0.46** |
| halluc_limits | val/test/ood | 0.02 / 0.34 / 0.06 | 0.00 / 0.01 / 0.02 | **0.00 / 0.01 / 0.02** |

**Honest reading of the result:**
- **The 7B fixes the 0.5B's main defect (invented numbers).** `numbers_ok` goes 0.66 → 0.93 on val, 0.33 → 0.56 on test, 0.30 → 0.46 on ood. The 0.5B rounded decimals and dropped trailing sentences; the 7B mostly doesn't.
- **Direction and limit-set metrics saturate at 1.00** for the 7B everywhere. The 0.5B was already close; the 7B closes the gap.
- **Cause attribution is mixed.** On val and test the 7B ≥ 0.5B. On **ood**, the 0.5B actually beats the 7B on `cause_fan` (0.95 vs 0.90) and `hidden_UAx` (0.92 vs 0.82). We report this rather than hide it. The likely cause is the 7B's shorter effective training (`max_length=1800` truncates the longest examples, which are precisely the hidden-event OOD ones) and its more aggressive cosine LR decay to ~4 % of peak by step 400.
- **Base (no fine-tune) is useless** without the task: `json_ok ≈ 0.09`, every other binary ≈ 0. Two-shot prompting restores JSON parsing but not cause attribution.
- **Both LoRAs crush the baseline** on everything that matters: limits F1 (0.01 → 1.00 on test), hidden disturbances (0.00 → 0.99), hallucinated limit names (0.34 → 0.01 on test).

**What this is and is not.** This proves the full pipeline — scenarios → records → training → scoring → scoreboard — runs end to end on commodity hardware, that the scorer catches invention, and that a 7B QLoRA produces explanations that are almost never wrong on the *structured* facts (direction, limits, disturbances) and get most numbers right. It does **not** prove the 7B is the best choice — the 0.5B's ood edge on cause attribution is a real result and suggests longer training at `max_length=2048` and a milder LR schedule would help.

**Next (Step 6+, open follow-ups):**
- **Numbers_ok ≈ 0.5 on test/ood is the ceiling to push next.** Try 3 epochs, `max_length=2048`, LR schedule decaying to 20 % (not 4 %).
- **Longer-horizon advisor** (Step 6): aggregate per-sample records into per-day summaries; recommend setpoints for the next day against a production KPI; same faithfulness scorer applied to the recommendations."""


def cells():
    C = []
    C.append(md(r"""---
## Step 5 — LoRA explanation agent (dataset + 0.5B pipeline proof)

This step turns the Step 4 explanation records into a training set for a LoRA agent that reads the solver facts of one DMC sample and must say *what changed and why*. Its explanations are scored against the same fact sets Step 4 computed, plus a **hallucination count** for limits or disturbances the text names that are not in the facts.

The cells below only read result files; the pipeline that produced them is in `scenarios.py`, `format_chat.py`, `score.py`, `scoreboard.py`, and (for Step 5b) `RUNPOD.md` and `train_runpod.py`.

**Checks** (fixed before training):
- **5-1 dataset split by scenario, never by record.** 80/10/10 on in-distribution scenarios + a separate OOD hold-out of all hidden-event scenarios.
- **5-2 scorer sanity.** On the template explanations themselves (the ground truth), every binary metric scores 1.0 and the hallucination counts are 0."""))

    # ---------- 5-1 dataset summary ----------
    C.append(code(r"""import json, os
import pandas as pd
DATA_DIR = "results/dataset"
split = json.load(open(os.path.join(DATA_DIR, "split.json")))
print("scenarios per split:", {k: len(v) for k, v in split.items()})
# count records per split by reading the *.jsonl files directly
counts = {k: sum(1 for _ in open(os.path.join(DATA_DIR, f"{k}.jsonl"))) for k in ("train", "val", "test", "ood")}
print("records per split :", counts)
# cause distribution in training set
rows = []
for name in ("train", "val", "test", "ood"):
    with open(os.path.join(DATA_DIR, f"{name}_truth.jsonl")) as f:
        for line in f:
            r = json.loads(line); rows.append({"split": name, **r["facts"]})
df = pd.DataFrame(rows)
print("\n*** CHECK 5-1 (dataset split by scenario) ***")
print(f"splits: {len(split['train'])} train + {len(split['val'])} val + {len(split['test'])} test "
      f"+ {len(split['ood'])} OOD scenarios; {sum(counts.values())} records total")
print("primary_cause_fan by split (fraction):")
display(df.groupby("split").primary_cause_fan.value_counts(normalize=True).unstack().fillna(0).round(2))"""))

    # ---------- 5-2 scorer sanity ----------
    C.append(code(r"""import subprocess, sys, os
# CHECK 5-2: the scorer gives 100% to the template explanations themselves
r = subprocess.run([sys.executable, "score.py", "template", "results/dataset/train_truth.jsonl"],
                   capture_output=True, text=True)
print(r.stdout.strip().splitlines()[-1])
# baseline floor (always predict training-set mode) on each split
for s in ("val", "test", "ood"):
    r = subprocess.run([sys.executable, "score.py", "baseline",
                        "results/dataset/train_truth.jsonl", f"results/dataset/{s}_truth.jsonl"],
                       capture_output=True, text=True)
    print(f"[baseline {s}]", r.stdout.strip().splitlines()[-1])"""))

    # ---------- 5-3 scoreboard ----------
    C.append(md(r"""### 5-3 Scoreboard (Qwen2.5-0.5B on Mac + Qwen2.5-7B QLoRA on RunPod)

Five variants scored on 100 examples per split. Full `scoreboard.csv` written by `scoreboard.py`:"""))

    C.append(code(r"""import pandas as pd, os
sb = pd.read_csv(os.path.join("results", "step5", "scoreboard.csv"))
view = sb.drop(columns=["heater_at_max_ok"]).round(3)
display(view.set_index(["variant", "split"]))

# short human summary
print("\n*** Step 5 honest take ***")
print("- Base 0.5B zero-shot: json_ok ~0.09, every other binary ~0. Base cannot do this task without fine-tuning.")
print("- Two-shot prompt: json parses, but cause/direction are not learned in-context.")
print("- LoRA 0.5B and 7B: direction + limit F1 ~= 1.0, hidden disturbances >>> baseline.")
print("- 7B's win is numbers_ok: 0.66 -> 0.93 (val), 0.33 -> 0.56 (test), 0.30 -> 0.46 (ood).")
print("- Mixed result: on OOD, 0.5B edges 7B on cause_fan (0.95 vs 0.90) and hidden_UAx (0.92 vs 0.82).")
print("- Reported as-is: push numbers_ok and OOD cause attribution next (3 epochs, max_length 2048).")"""))

    C.append(md(SUMMARY5))
    return C
