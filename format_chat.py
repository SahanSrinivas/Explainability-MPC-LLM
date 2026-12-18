"""Build chat-messages JSONL from the explanation records.

The model is given the solver facts (WITHOUT what-if effects, primary-cause labels or true hidden
disturbances — those are hidden ground truth used only by the scorer) and must produce:
    1) a compact JSON block whose fields mirror notebook_src/step4_cells.py::facts
    2) a blank line
    3) a short natural-language explanation that only references values present in the input

Output format: one line per example, `{"messages":[{system}, {user}, {assistant}]}`. Compatible
with mlx-lm (local Mac LoRA) and HF TRL/PEFT (RunPod QLoRA).

Usage:
    python format_chat.py --records-dir results/dataset --split split.json --out results/dataset
"""
import argparse
import json
import os
from typing import Any

from score import target_facts_block

SYSTEM = (
    "You are an APC assistant that explains each move of a 2x2 model predictive controller for a "
    "cow-barn ventilation CSTR. Given the controller's QP inputs and solution for one sample, you "
    "must say what changed and why in operator language, grounded only in the numbers provided. "
    "Output format: first a one-line compact JSON object of the facts "
    "(fan_direction, heater_direction, fan_plan_direction, heater_plan_direction, fan_plan_zigzag, "
    "primary_cause_fan, primary_cause_heater, limits_held, limits_relaxed, heater_at_max, "
    "hidden_co2_cows, hidden_heat_loss_WK, T_out_changed), then a blank line, then one short "
    "paragraph (2-6 sentences) of explanation that only quotes numbers that appear in the input."
)


# ---- fields the agent sees (everything except the hidden ground truth) --------------------------

HIDDEN_FROM_INPUT = ("effects", "primary_cause_fan", "primary_cause_heater", "true_hidden")


def sanitize_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return the agent-visible subset of a record (deep copy of the kept keys)."""
    out = {}
    for k, v in record.items():
        if k in HIDDEN_FROM_INPUT:
            continue
        out[k] = v
    return out


def user_message(record: dict[str, Any]) -> str:
    return (
        "Controller sample:\n```json\n"
        + json.dumps(sanitize_record(record), separators=(",", ":"), ensure_ascii=False)
        + "\n```\nExplain this move."
    )


def assistant_message(facts: dict[str, Any], explanation: str) -> str:
    return target_facts_block(facts) + "\n\n" + explanation


def build_example(entry: dict[str, Any]) -> dict[str, Any]:
    return {"messages": [
        {"role": "system",    "content": SYSTEM},
        {"role": "user",      "content": user_message(entry["record"])},
        {"role": "assistant", "content": assistant_message(entry["facts"], entry["explanation"])},
    ]}


# ---- writing splits -----------------------------------------------------------------------------

def iter_records(records_dir: str, scenario_ids: list[str]):
    for sid in scenario_ids:
        p = os.path.join(records_dir, f"records_{sid}.jsonl")
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def write_split(records_dir: str, scenario_ids: list[str], out_path: str) -> int:
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for entry in iter_records(records_dir, scenario_ids):
            f.write(json.dumps(build_example(entry), ensure_ascii=False) + "\n")
            n += 1
    return n


def write_truth(records_dir: str, scenario_ids: list[str], out_path: str) -> int:
    """Also write a 'truth' JSONL with the full records+facts+explanation (for the scorer)."""
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for entry in iter_records(records_dir, scenario_ids):
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            n += 1
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records-dir", default=os.path.join("results", "dataset"))
    p.add_argument("--split", default=None, help="path to split.json (default: <records-dir>/split.json)")
    p.add_argument("--out", default=None, help="output directory (default: same as records-dir)")
    args = p.parse_args()

    split_path = args.split or os.path.join(args.records_dir, "split.json")
    out_dir = args.out or args.records_dir
    os.makedirs(out_dir, exist_ok=True)
    with open(split_path) as f:
        split = json.load(f)

    counts = {}
    for name in ("train", "val", "test", "ood"):
        ids = split.get(name, [])
        if not ids:
            counts[name] = 0; continue
        chat_path = os.path.join(out_dir, f"{name}.jsonl")
        truth_path = os.path.join(out_dir, f"{name}_truth.jsonl")
        counts[name] = write_split(args.records_dir, ids, chat_path)
        write_truth(args.records_dir, ids, truth_path)
        print(f"{name:>5}: {counts[name]:5d} examples -> {chat_path}")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
