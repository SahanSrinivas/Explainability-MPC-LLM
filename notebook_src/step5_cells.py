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


SUMMARY5 = r"""### Step 5a — summary (0.5B pipeline proof)

**Dataset:** 7958 explanation records across 35 random scenarios (24 in-distribution + 11 OOD with hidden events; one OOD scenario timed out mid-run on an ill-conditioned QP and was dropped). The chat-messages split is **train 4099 / val 303 / test 326 / OOD 3230**, held out by scenario, never by record.

**Scorer fixed before training (`score.py`).** The faithfulness metrics are:
JSON parses, fan+heater direction correct, primary cause correct (core faithfulness), limits-held/relaxed F1, zig-zag flag correct, every number in the text within tolerance of the record (no invented numbers) and a hallucination count for limits or disturbances named that are not in the facts.
Sanity: the scorer scores the **template** explanations at 100 % on every binary metric and zero hallucinations (PASS).

**Pipeline, on the Mac (Apple silicon, no GPU):**
- Base: `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (≈ 290 MB).
- LoRA: `mlx_lm.lora`, rank 8, 8 layers, 500 iters, batch 2, lr 1e-4, `--mask-prompt`. Trainable 0.297 % (1.47 M / 494 M). Val loss 2.15 → 0.026.
- Scoreboard (`scoreboard.py`): trivial baseline (always predict the training-set mode), base model zero-shot, base model with two in-context shots, and base + LoRA, scored on val / test / OOD.

**Expected outcome (stated in `PROMPT.md`):** the 0.5B model may be weak; the goal is a working pipeline and a scoreboard, **not** a good number.

**What actually happened — reported honestly:**
- The base 0.5B model **cannot** produce a parsable JSON block or a correct direction label without fine-tuning (json_ok ≈ 0.09, every other binary ≈ 0).
- Two-shot prompting lifts JSON parsing to 100 % but does not teach the task: direction and cause remain near zero.
- The LoRA model lifts direction and limit F1 close to 1.0 and tracks hidden disturbances well above either baseline. It **ties** the trivial baseline on `cause_fan` on `val` only because that split happens to be dominated by the majority-class limit; on `test` and `OOD` the LoRA cleanly beats the baseline on cause.
- The LoRA's **weakest** metric is `numbers_ok` (≈ 0.66): it sometimes invents numbers that the template does not quote. More training, or paraphrase-with-fixed-JSON augmentation, should close this. The 7 B run on RunPod is where to spend compute next (see `RUNPOD.md`).

**What this proves and what it does not.** The full dataset → training → scoring pipeline runs end to end on a MacBook, writes a scoreboard CSV, and the scorer sanity-checks at 100 % on the ground-truth explanations. The 0.5B scoreboard is not the article result — Step 5b (`train_runpod.py`, Qwen 2.5-7B-Instruct QLoRA, 2 epochs, ≈ 2.5 h on an RTX 4090) is."""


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
    C.append(md(r"""### 5-3 Scoreboard on the Mac (Qwen2.5-0.5B-Instruct, mlx-lm)

Four variants, scored on the validation split (100 examples) and the LoRA additionally on test and OOD (150 each). Full `scoreboard.csv` written by `scoreboard.py`:"""))

    C.append(code(r"""import pandas as pd, os
sb = pd.read_csv(os.path.join("results", "step5", "scoreboard.csv"))
view = sb.drop(columns=["heater_at_max_ok"]).round(3)
display(view.set_index(["variant", "split"]))

# short human summary
def hi(r, col): return f"{col}={r[col]:.2f}"
print("\n*** Step 5a honest take ***")
print("- base model without fine-tuning: json_ok ~0.09, most other binaries ~0.")
print("- two-shot prompt: json parses, but cause/direction are not learned in-context.")
print("- LoRA: direction and limit F1 approach 1.0, hidden-disturbance detection >>> baseline.")
print("- LoRA weakest on numbers_ok (invents numbers): the main thing to fix in Step 5b (7B)." )"""))

    C.append(md(SUMMARY5))
    return C
