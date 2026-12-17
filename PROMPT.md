# PROMPT.md — next session: Step 5a (dataset + local LoRA pipeline on the Mac)

Paste this into the next Claude Code session, or tell it to "read CLAUDE.md and PROMPT.md and continue".

---

You are continuing the explainable-MPC project. **Read `CLAUDE.md` fully first.** Follow its working rules: step by step, no invented numbers, checks fixed before running, honest PASS/FAIL. Steps 1–4 are done. This session does **Step 5a on the author's MacBook (Apple silicon, no NVIDIA GPU)**: build the training dataset and prove the whole LoRA pipeline end to end with **Qwen2.5-0.5B-Instruct**. The real 7B run (Qwen2.5-7B-Instruct, QLoRA on a rented RunPod RTX 4090) is Step 5b, in a later session.

## 0. Set up and sanity-check (no long runs)
- Do the setup in `CLAUDE.md`. Rebuild the notebook into a temporary file and confirm it has 74 cells.
- Load `results/explanations_C.jsonl` and print one record, its `facts` and its `explanation`, to get familiar with the format.
- Time one DMC C run: `run_dmc(N_IIB, "ekf", ..., record=True)`, using `seeds_study.build_namespace()`. This tells you the Mac's speed. On Windows it took about 3 min for Case IIB plus the hidden-disturbance scenario.

## 1. Scenario generator → more explanation records
Goal: **5–10k records**. One Case IIB run gives about 540 records.
- Write `scenarios.py`. Each scenario is a random `scenario(t)` function, seeded and reproducible:
  - **T_out profile:** random steps within [−40, 15] °C, holding 1000–6000 s each.
  - **Cow count:** N in [60, 100].
  - **Hidden events:** 0–2 per scenario, with random onset and size. Event types are a hidden CO₂ source `q_x` (like "sick cows") and an extra heat loss `UA_x` (like "door open").
  - **Noise:** 15 ppm / 0.1 °C, with a random noise seed.
- Reuse `record()`, `events()`, `facts()` and `explain_text()` from the notebook's Step 4. Get them from `build_namespace()` (extend `KEEP_NAMES` if needed); **don't copy code**.
- Run the scenarios in parallel (`multiprocessing.Pool`, one torch thread per worker). Write `results/dataset/records_*.jsonl`. Log each scenario's parameters next to its records.
- **Split by scenario, never by record, to avoid leakage.** Use 80/10/10. Also hold out one condition entirely as an out-of-distribution test: suggest scenarios containing a T_out level below −35 °C, or a hidden event type, and ask the author which.

## 2. Training format (agree this with the author before building)
- **Recommended default:**
  - **Model input:** the solver facts only. Use the record **without** `effects`, `primary_cause_*` and `true_hidden`.
  - **Target:** a short JSON fact block (direction, primary cause, held and relaxed limits, zig-zag flag, hidden disturbance), then the explanation sentences.
  - **Why:** the agent must *infer* the cause from multipliers and the plan, and the withheld what-if effects stay as hidden ground truth. That is what makes the faithfulness test meaningful.
- Use the chat-messages JSONL format (`{"messages":[system,user,assistant]}`) so the same files work with `mlx-lm` on the Mac and with HF TRL/PEFT or Unsloth on RunPod.
- Optional, later: paraphrase the template sentences for variety. Keep the JSON fact block unchanged.

## 3. Scoring script (`score.py`), written before any training
Fix these metrics and thresholds before training:
- the JSON block parses
- direction is correct (fan and heater)
- the primary cause is correct (the core faithfulness metric)
- the held and relaxed limit sets are correct (F1)
- the zig-zag flag is correct
- every number quoted in the text is within tolerance of the record (no invented numbers)
- hallucination rate: limits or disturbances named that are not in the facts

Run it on the template explanations themselves; they must score 100 % (a sanity check on the scorer).

## 4. Local LoRA with Qwen2.5-0.5B-Instruct (pipeline proof, not the article result)
- Use `mlx-lm` (`pip install mlx-lm`; `mlx_lm.lora`) on Apple silicon. Settings: rank 8–16, about 1 epoch on a subset.
- Score three things on the validation split: (a) the base model with a few-shot prompt, (b) base + LoRA, and (c) a trivial baseline (always predict the most common cause).
- **Expected outcome:** the 0.5B model may be weak. The goal is a working pipeline and a scoreboard, **not** a good number. Report honestly.
- Save adapters under `models/` (git-ignored); don't commit weights.

## 5. Prepare Step 5b (RunPod), without running it
- Write `train_runpod.py` (TRL + PEFT QLoRA, or Unsloth) for **Qwen2.5-7B-Instruct**: 4-bit, r = 16, 2–3 epochs, reading the same JSONL.
- Write a short `RUNPOD.md`: GPU choice (RTX 4090 24 GB is enough for QLoRA 7B), template, commands, and an estimated time and cost from the token count. Include **"stop the pod when done"**.
- **Check current RunPod prices before quoting them.** Earlier estimates (about $0.35–0.70/h for a 4090, about $2–4 per training run) were not verified.

## Done means
- The dataset files and split exist, and their counts are reported.
- `score.py` passes its sanity check.
- The 0.5B scoreboard is in a new **Step 5** section of the notebook. Add it through `notebook_src/` (a new `step5_cells.py` plus one line in `build_nb.py`). Its cells only read result files; no long runs inside the notebook.
- `CLAUDE.md` status and `PROMPT.md` are updated for Step 5b. Commit.

## Open decisions to ask the author about (don't decide them silently)
1. Which condition to hold out as the out-of-distribution test.
2. Whether the agent sees the what-if effects in its input (default: **no**).
3. Whether to add some runs from DMC A/B, whose wrong-model moves make interesting explanations (default: C only for now).
