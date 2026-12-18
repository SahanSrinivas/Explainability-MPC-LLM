"""Step 5a scoreboard: score (a) base model (zero- and few-shot), (b) base + LoRA, (c) trivial
baseline on the validation set, and (optionally) on the OOD hold-out.

Writes:
    results/step5/predictions_<variant>_<split>.jsonl   one line per example: {"id","text"}
    results/step5/scoreboard.csv                        per-variant per-split aggregated metrics
"""
import argparse
import csv
import json
import os
import sys
import time

from mlx_lm import load, generate
from mlx_lm.generate import stream_generate              # noqa: F401, used implicitly by generate
from mlx_lm.sample_utils import make_sampler

from score import (score_example, aggregate, target_facts_block,
                   most_common_baseline_from_file, baseline_text, load_examples)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results", "step5")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------- data loading

def load_chat(path):
    """Yield dicts with 'messages' and 'id' (index) from a chat-JSONL."""
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            d["id"] = i
            yield d


def load_truth(path):
    """Materialize (record, facts, template_text) from a *_truth.jsonl in index order."""
    return list(load_examples(path))


# ---------------------------------------------------------------- prompt helpers

def few_shot_messages(train_truth_path, k=2):
    """Pick k representative chat-format shots from the training truth: one 'boring' and one with a
    bound limit, so the model sees both output shapes in-context.
    """
    want_bound, want_feedback = None, None
    for rec, facts, text in load_examples(train_truth_path):
        if want_feedback is None and facts["primary_cause_fan"] == "feedback on the latest measurement":
            want_feedback = (rec, facts, text)
        if want_bound is None and facts["primary_cause_fan"].startswith("limit "):
            want_bound = (rec, facts, text)
        if want_feedback is not None and want_bound is not None:
            break
    shots = [x for x in (want_feedback, want_bound) if x is not None][:k]
    from format_chat import user_message, assistant_message
    msgs = []
    for rec, facts, text in shots:
        msgs.append({"role": "user", "content": user_message(rec)})
        msgs.append({"role": "assistant", "content": assistant_message(facts, text)})
    return msgs


# ---------------------------------------------------------------- generation

def build_prompt(tokenizer, messages, few_shot_prefix=None):
    """Build a single prompt string from the system+user messages (and optional few-shot shots)."""
    sys_msg = messages[0]
    user_msg = messages[1]
    chat = [sys_msg]
    if few_shot_prefix:
        chat.extend(few_shot_prefix)
    chat.append(user_msg)
    return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def generate_for_split(model, tokenizer, chat_path, out_path, *, max_tokens=512, few_shot_prefix=None,
                       limit=None):
    """Run generation over a split's examples, write {id, text} JSONL."""
    sampler = make_sampler(temp=0.0)                         # greedy
    t0 = time.perf_counter()
    n = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for d in load_chat(chat_path):
            if limit is not None and n >= limit:
                break
            prompt = build_prompt(tokenizer, d["messages"], few_shot_prefix)
            text = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False)
            fout.write(json.dumps({"id": d["id"], "text": text}, ensure_ascii=False) + "\n")
            n += 1
            if n % 25 == 0:
                print(f"  gen {n} ({(time.perf_counter()-t0)/n:.1f} s/ex)", flush=True)
    print(f"wrote {n} predictions in {time.perf_counter()-t0:.0f} s -> {out_path}", flush=True)


# ---------------------------------------------------------------- scoring

def score_predictions(pred_path, truth_path, limit=None):
    preds = []
    with open(pred_path) as f:
        for line in f:
            if line.strip():
                preds.append(json.loads(line))
    truths = load_truth(truth_path)
    if limit is not None:
        preds = preds[:limit]
        truths = truths[:limit]
    assert len(preds) == len(truths), f"{len(preds)} vs {len(truths)}"
    rows = [score_example(p["text"], rec, tf) for p, (rec, tf, _) in zip(preds, truths)]
    return aggregate(rows), len(rows)


def score_trivial_baseline(train_truth_path, truth_path, limit=None):
    pred, _ = most_common_baseline_from_file(train_truth_path)
    text = target_facts_block(pred) + "\n\n" + baseline_text(pred)
    truths = load_truth(truth_path)
    if limit is not None:
        truths = truths[:limit]
    rows = [score_example(text, rec, tf) for (rec, tf, _) in truths]
    return aggregate(rows), len(rows)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    p.add_argument("--adapter-path", default=None, help="path to LoRA adapter directory")
    p.add_argument("--chat-dir", default=os.path.join(HERE, "results", "dataset"))
    p.add_argument("--splits", nargs="+", default=["val", "test", "ood"])
    p.add_argument("--variants", nargs="+",
                   default=["baseline", "base_zeroshot", "base_fewshot", "lora"])
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, default=None, help="only score N examples per split (for speed)")
    args = p.parse_args()

    train_truth = os.path.join(args.chat_dir, "train_truth.jsonl")
    assert os.path.isfile(train_truth), train_truth

    results = []                                             # rows for scoreboard.csv

    for split in args.splits:
        chat_p = os.path.join(args.chat_dir, f"{split}.jsonl")
        truth_p = os.path.join(args.chat_dir, f"{split}_truth.jsonl")
        if not os.path.isfile(chat_p):
            print(f"[skip] no {chat_p}"); continue

        if "baseline" in args.variants:
            print(f"\n=== baseline, {split} ===", flush=True)
            agg, n = score_trivial_baseline(train_truth, truth_p, args.limit)
            results.append({"variant": "baseline", "split": split, "n": n, **agg})
            print({k: round(v, 3) for k, v in agg.items()})

        if {"base_zeroshot", "base_fewshot", "lora"} & set(args.variants):
            if "model" not in locals():
                print(f"\nloading base model: {args.base_model}", flush=True)
                t0 = time.perf_counter()
                model, tokenizer = load(args.base_model)
                print(f"loaded in {time.perf_counter()-t0:.0f} s")

        if "base_zeroshot" in args.variants:
            print(f"\n=== base_zeroshot, {split} ===", flush=True)
            out_p = os.path.join(OUT_DIR, f"predictions_base_zeroshot_{split}.jsonl")
            generate_for_split(model, tokenizer, chat_p, out_p, max_tokens=args.max_tokens, limit=args.limit)
            agg, n = score_predictions(out_p, truth_p, args.limit)
            results.append({"variant": "base_zeroshot", "split": split, "n": n, **agg})
            print({k: round(v, 3) for k, v in agg.items()})

        if "base_fewshot" in args.variants:
            print(f"\n=== base_fewshot, {split} ===", flush=True)
            shots = few_shot_messages(train_truth, k=2)
            out_p = os.path.join(OUT_DIR, f"predictions_base_fewshot_{split}.jsonl")
            generate_for_split(model, tokenizer, chat_p, out_p, max_tokens=args.max_tokens,
                               few_shot_prefix=shots, limit=args.limit)
            agg, n = score_predictions(out_p, truth_p, args.limit)
            results.append({"variant": "base_fewshot", "split": split, "n": n, **agg})
            print({k: round(v, 3) for k, v in agg.items()})

        if "lora" in args.variants and args.adapter_path:
            print(f"\n=== lora, {split} (adapter={args.adapter_path}) ===", flush=True)
            # reload model with adapter
            t0 = time.perf_counter()
            lora_model, lora_tok = load(args.base_model, adapter_path=args.adapter_path)
            print(f"loaded lora in {time.perf_counter()-t0:.0f} s")
            out_p = os.path.join(OUT_DIR, f"predictions_lora_{split}.jsonl")
            generate_for_split(lora_model, lora_tok, chat_p, out_p, max_tokens=args.max_tokens, limit=args.limit)
            agg, n = score_predictions(out_p, truth_p, args.limit)
            results.append({"variant": "lora", "split": split, "n": n, **agg})
            print({k: round(v, 3) for k, v in agg.items()})

    # scoreboard CSV
    out_csv = os.path.join(OUT_DIR, "scoreboard.csv")
    if results:
        keys = ["variant", "split", "n"] + [k for k in results[0] if k not in ("variant", "split", "n")]
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in results:
                w.writerow(r)
        print(f"\nscoreboard -> {out_csv}")


if __name__ == "__main__":
    main()
