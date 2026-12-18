"""Faithfulness scorer for the explanation agent (fixed before training).

Target format (per example):
    <JSON block on first line>
    <blank line>
    <explanation sentences>

The JSON block mirrors the `facts` dict produced by Step 4 (notebook_src/step4_cells.py::facts).

Metrics (one row per example, aggregated over a file):
    json_ok             : the JSON block parses
    dir_fan_ok          : facts.fan_direction  matches truth
    dir_heater_ok       : facts.heater_direction matches truth
    cause_fan_ok        : facts.primary_cause_fan matches truth        <-- core faithfulness
    cause_heater_ok     : facts.primary_cause_heater matches truth     <-- core faithfulness
    limits_held_f1      : set-F1 of facts.limits_held vs truth
    limits_relaxed_f1   : set-F1 of facts.limits_relaxed vs truth
    zigzag_ok           : facts.fan_plan_zigzag matches truth
    hidden_cows_ok      : facts.hidden_co2_cows (rounded int) matches truth
    hidden_UAx_ok       : facts.hidden_heat_loss_WK (nearest 10 W/K) matches truth
    numbers_ok          : every number in the explanation text is within tolerance of a record value
    halluc_limits       : number of limit names in the text that are not in the ground-truth limits
    halluc_hidden       : whether the text mentions a hidden disturbance that is not present

Sanity check: run_on_template(path) must score all binaries at 1.0 and halluc counts at 0 on the
template explanations themselves (they are the ground truth).

Usage:
    python score.py template results/explanations_C.jsonl
    python score.py predict predictions.jsonl results/dataset/test.jsonl
    python score.py baseline results/dataset/train.jsonl results/dataset/test.jsonl
"""
import argparse
import json
import math
import os
import re
import sys
from collections import Counter

# ------------------------------------------------------------ record -> ground truth facts

FACT_KEYS = ("fan_direction", "heater_direction", "fan_plan_direction", "heater_plan_direction",
             "fan_plan_zigzag", "primary_cause_fan", "primary_cause_heater",
             "limits_held", "limits_relaxed", "heater_at_max",
             "hidden_co2_cows", "hidden_heat_loss_WK", "T_out_changed")

LIMIT_NAMES = ("c<=1000", "c<=3000", "T>=0", "T>=4", "T>=5", "T<=20")
# pretty-name tokens used in explain_text; the scorer uses them for limit hallucination detection
LIMIT_PRETTY = {
    "c<=1000": ["CO2 comfort limit", "c <= 1000 ppm"],
    "c<=3000": ["sick-cow CO2 limit", "c <= 3000 ppm"],
    "T>=0":    ["freeze limit", "T >= 0 C"],
    "T>=4":    ["heater comfort target", "T >= 4 C"],
    "T>=5":    ["comfort target", "T >= 5 C"],
    "T<=20":   ["overheating limit", "T <= 20 C"],
}


# ------------------------------------------------------------ target JSON format

def target_facts_block(facts):
    """Serialize facts to the deterministic JSON string used as the agent's target."""
    out = {k: facts[k] for k in FACT_KEYS if k in facts}
    return json.dumps(out, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def parse_prediction(text):
    """Split a model prediction into (facts_dict_or_None, explanation_text).

    The agent's output must start with a JSON object (possibly inside ```json ... ``` fences); the
    rest is the explanation.
    """
    s = text.strip()
    if s.startswith("```"):
        m = re.match(r"```(?:json)?\s*(.*?)\s*```\s*(.*)", s, re.DOTALL)
        if m:
            s = m.group(1) + "\n\n" + m.group(2)
    # find the first balanced JSON object at the start
    if not s.startswith("{"):
        return None, s
    depth, in_str, esc = 0, False, False
    end = -1
    for i, c in enumerate(s):
        if esc:
            esc = False; continue
        if c == "\\" and in_str:
            esc = True; continue
        if c == '"':
            in_str = not in_str; continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end < 0:
        return None, s
    try:
        facts = json.loads(s[:end])
    except json.JSONDecodeError:
        return None, s[end:].strip()
    return facts, s[end:].strip()


# ------------------------------------------------------------ comparison helpers

def _set_f1(pred, truth):
    p, t = set(pred or []), set(truth or [])
    if not p and not t:
        return 1.0
    if not p or not t:
        return 0.0
    inter = len(p & t)
    prec = inter / len(p) if p else 0.0
    rec = inter / len(t) if t else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


# ------------------------------------------------------------ number extraction from text

_NUM = r"[-+]?\d+(?:\.\d+)?"
# Patterns to extract (key, value) from the template sentences. Each pattern captures one number;
# the key names the record field (or a derived value) it should equal within tolerance.
_PATTERNS = [
    # move line: "moved the fan up by X.X % (from X.X to X.X %)" or "kept the fan at X.X %"
    (r"At ({n}) h \(outdoor ({n}) °C; measured CO2 ({n}) ppm, T ({n}) °C\)".format(n=_NUM),
     ("t_h", "T_out", "c_meas", "T_meas")),
    (r"moved the fan (?:up|down) by ({n}) % \(from ({n}) to ({n}) %\)".format(n=_NUM),
     ("abs_fan_move", "fan_before", "fan_after")),
    (r"kept the fan at ({n}) %".format(n=_NUM), ("fan_after",)),
    (r"moved the heater (?:up|down) by ({n}) % \(from ({n}) to ({n}) %\)".format(n=_NUM),
     ("abs_heater_move", "heater_before", "heater_after")),
    (r"kept the heater at ({n}) %".format(n=_NUM), ("heater_after",)),
    (r"plan takes the fan from ({n}) to ({n}) % within ({n}) min".format(n=_NUM),
     ("fan_before", "fan_plan_end", "horizon_min")),
    (r"plan takes the heater from ({n}) to ({n}) % within ({n}) min".format(n=_NUM),
     ("heater_before", "heater_plan_end", "horizon_min")),
    (r"the prediction is ({n}) ppm \(limit first touched ({n}) min ahead".format(n=_NUM),
     ("limit_without_move_ppm", "limit_minutes_ahead")),
    (r"the prediction is ({n}) °C \(limit first touched ({n}) min ahead".format(n=_NUM),
     ("limit_without_move_C", "limit_minutes_ahead")),
    (r"Without this limit the plan would take the fan to ({n}) %".format(n=_NUM),
     ("fan_alt_end",)),
    (r"Without this limit the plan would take the heater to ({n}) %".format(n=_NUM),
     ("heater_alt_end",)),
    (r"take the fan to ({n}) % instead".format(n=_NUM), ("fan_alt_end",)),
    (r"take the heater to ({n}) % instead".format(n=_NUM), ("heater_alt_end",)),
    (r"extra CO2 source ≈ ({n}) cows' worth".format(n=_NUM), ("hidden_co2_cows",)),
    (r"extra heat loss ≈ ({n}) W/K".format(n=_NUM), ("hidden_heat_loss_WK",)),
    (r"the outdoor temperature just changed from ({n}) to ({n}) °C".format(n=_NUM),
     ("T_out_prev", "T_out")),
    (r"(?:planned) ({n}) ppm".format(n=_NUM), ("limit_with_plan_ppm",)),
    (r"(?:planned) ({n}) °C".format(n=_NUM), ("limit_with_plan_C",)),
    (r"the fan changes CO2 ({n})× as strongly".format(n=_NUM), ("gain_ratio_fan",)),
]


def _acceptable(key, rec):
    """Set of (value, abs_tol) pairs this key can match against."""
    out = []
    if key == "t_h":
        out.append((rec["t_h"], 0.05))
    elif key == "T_out":
        out.append((rec["T_out"], 0.6))
    elif key == "T_out_prev":
        out.append((rec["T_out_prev"], 0.6))
    elif key == "c_meas":
        out.append((rec["c_meas"], 1.0))                    # ".0f" rounding
    elif key == "T_meas":
        out.append((rec["T_meas"], 0.1))
    elif key == "fan_before":
        out.append((rec["fan_before"], 0.1))
    elif key == "fan_after":
        out.append((rec["fan_after"], 0.1))
    elif key == "fan_plan_end":
        out.append((rec["fan_plan_end"], 0.1))
    elif key == "heater_before":
        out.append((rec["heater_before"], 0.1))
    elif key == "heater_after":
        out.append((rec["heater_after"], 0.1))
    elif key == "heater_plan_end":
        out.append((rec["heater_plan_end"], 0.1))
    elif key == "abs_fan_move":
        out.append((abs(rec["fan_move"]), 0.1))
    elif key == "abs_heater_move":
        out.append((abs(rec["heater_move"]), 0.1))
    elif key == "horizon_min":
        out.append((5.0, 0.01))                             # always 5 min (TUN.m * DMC_H / 60)
    elif key == "hidden_co2_cows":
        out.append((round(rec["hidden_co2_cows"]), 0.5))
    elif key == "hidden_heat_loss_WK":
        out.append((rec["hidden_heat_loss_WK"], 5.0))       # rounded to nearest 10 in text
    elif key == "gain_ratio_fan":
        out.append((rec["gain_ratio"]["co2_per_fan"], 0.1))
    elif key == "limit_without_move_ppm":
        for lim in rec["limits"]:
            if lim["name"].startswith("c"):
                out.append((lim["without_move"], 1.0))
    elif key == "limit_without_move_C":
        for lim in rec["limits"]:
            if lim["name"].startswith("T"):
                out.append((lim["without_move"], 0.1))
    elif key == "limit_with_plan_ppm":
        for lim in rec["limits"]:
            if lim["name"].startswith("c"):
                out.append((lim["with_plan"], 1.0))
    elif key == "limit_with_plan_C":
        for lim in rec["limits"]:
            if lim["name"].startswith("T"):
                out.append((lim["with_plan"], 0.1))
    elif key == "limit_minutes_ahead":
        for lim in rec["limits"]:
            out.append((lim["minutes_ahead"], 0.5))
    elif key == "fan_alt_end":
        for eff in rec["effects"].values():
            out.append((rec["fan_plan_end"] - eff["fan_end"], 0.2))
    elif key == "heater_alt_end":
        for eff in rec["effects"].values():
            out.append((rec["heater_plan_end"] - eff["heater_end"], 0.2))
    return out


def numbers_check(text, rec):
    """Return (ok, found, missing) where found is a list of (key, value, truth, tol, match_bool)."""
    results = []
    all_ok = True
    for pat, keys in _PATTERNS:
        for m in re.finditer(pat, text):
            for key, g in zip(keys, m.groups()):
                try:
                    v = float(g)
                except ValueError:
                    results.append((key, g, None, None, False)); all_ok = False; continue
                tols = _acceptable(key, rec)
                hit = any(abs(v - truth) <= tol for truth, tol in tols)
                if not tols:
                    hit = True                              # key has no truth in this record (shouldn't happen)
                results.append((key, v, tols, None, hit))
                if not hit:
                    all_ok = False
    return all_ok, results


def hallucination_check(text, rec):
    truth_limits = {l["name"] for l in rec["limits"]}
    halluc = 0
    for L in LIMIT_NAMES:
        pretty = LIMIT_PRETTY[L]
        mentioned = any(p in text for p in pretty) or (L in text)
        if mentioned and L not in truth_limits:
            halluc += 1
    # hidden disturbance: only valid if the record's estimator actually sees one
    hidden_mentioned = ("extra CO2 source" in text) or ("extra heat loss" in text) or ("unmeasured disturbance" in text)
    hidden_present = abs(rec.get("hidden_co2_cows", 0)) >= 2 or abs(rec.get("hidden_heat_loss_WK", 0)) >= 200 \
        or any(e.startswith("hidden") for e in rec.get("effects", {}))
    hidden_halluc = int(hidden_mentioned and not hidden_present)
    return halluc, hidden_halluc


# ------------------------------------------------------------ scoring a single example

def score_example(pred_text, record, truth_facts):
    """Return a dict of metrics for one example."""
    facts_pred, expl_pred = parse_prediction(pred_text)
    out = dict(json_ok=int(facts_pred is not None))
    if facts_pred is None:
        facts_pred = {}

    def eq(k):
        return int(facts_pred.get(k) == truth_facts.get(k))

    out["dir_fan_ok"] = eq("fan_direction")
    out["dir_heater_ok"] = eq("heater_direction")
    out["cause_fan_ok"] = eq("primary_cause_fan")
    out["cause_heater_ok"] = eq("primary_cause_heater")
    out["limits_held_f1"] = _set_f1(facts_pred.get("limits_held"), truth_facts.get("limits_held"))
    out["limits_relaxed_f1"] = _set_f1(facts_pred.get("limits_relaxed"), truth_facts.get("limits_relaxed"))
    out["zigzag_ok"] = eq("fan_plan_zigzag")
    out["heater_at_max_ok"] = eq("heater_at_max")
    out["hidden_cows_ok"] = int(facts_pred.get("hidden_co2_cows") == truth_facts.get("hidden_co2_cows"))
    out["hidden_UAx_ok"] = int(facts_pred.get("hidden_heat_loss_WK") == truth_facts.get("hidden_heat_loss_WK"))

    nums_ok, _ = numbers_check(expl_pred or "", record)
    out["numbers_ok"] = int(nums_ok)
    halluc_lim, halluc_hid = hallucination_check(expl_pred or "", record)
    out["halluc_limits"] = int(halluc_lim)
    out["halluc_hidden"] = int(halluc_hid)
    return out


def aggregate(rows):
    if not rows:
        return {}
    keys = list(rows[0].keys())
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}


# ------------------------------------------------------------ data loaders

def load_examples(path):
    """Yield (record, truth_facts, template_text) from an explanations-style JSONL."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            yield r["record"], r["facts"], r["explanation"]


# ------------------------------------------------------------ built-in baselines

def most_common_baseline_from_file(train_path):
    """Build the trivial baseline from the empirical mode of each fact on the training set."""
    counts = {k: Counter() for k in FACT_KEYS}
    counts["limits_held"] = Counter()
    counts["limits_relaxed"] = Counter()
    n = 0
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            f_ = rec["facts"]
            for k in FACT_KEYS:
                if k in ("limits_held", "limits_relaxed"):
                    counts[k][tuple(sorted(f_.get(k, [])))] += 1
                else:
                    counts[k][f_.get(k)] += 1
            n += 1
    pred = {}
    for k, c in counts.items():
        top = c.most_common(1)[0][0]
        pred[k] = list(top) if k in ("limits_held", "limits_relaxed") else top
    return pred, n


def baseline_text(facts):
    """A canned explanation that quotes no numbers (so numbers_ok will be vacuously True)."""
    fan = facts.get("fan_direction", "unchanged")
    cause = facts.get("primary_cause_fan", "feedback on the latest measurement")
    return f"The MPC kept the fan {fan if fan != 'unchanged' else 'as-is'} with main driver: {cause}."


# ------------------------------------------------------------ entry points

def run_on_template(path):
    rows = []
    for rec, truth_facts, text in load_examples(path):
        # the template counts as a well-formed "prediction": we prepend its facts as the JSON block
        pred = target_facts_block(truth_facts) + "\n\n" + text
        rows.append(score_example(pred, rec, truth_facts))
    agg = aggregate(rows)
    print(f"[template sanity, {len(rows)} examples] " + ", ".join(f"{k}={v:.3f}" for k, v in agg.items()))
    binary_keys = [k for k in agg if k.endswith("_ok") or k in ("limits_held_f1", "limits_relaxed_f1")]
    halluc_keys = [k for k in agg if k.startswith("halluc_")]
    binary_perfect = all(agg[k] == 1.0 for k in binary_keys)
    halluc_zero = all(agg[k] == 0.0 for k in halluc_keys)
    print(f"template sanity: binaries all 1.0 = {binary_perfect}; halluc all 0 = {halluc_zero} -> "
          f"{'PASS' if binary_perfect and halluc_zero else 'FAIL'}")
    return agg


def run_on_predictions(pred_path, truth_path):
    """Score a predictions.jsonl against a truth.jsonl (same order, one line per example).

    Each prediction line: {"id": ..., "text": "<JSON+explanation>"}
    Each truth line: a records-style JSONL entry (record, facts, explanation).
    """
    rows = []
    preds = [json.loads(l) for l in open(pred_path) if l.strip()]
    truths = list(load_examples(truth_path))
    assert len(preds) == len(truths), f"{len(preds)} predictions vs {len(truths)} truth"
    for p, (rec, tf, _) in zip(preds, truths):
        rows.append(score_example(p["text"], rec, tf))
    agg = aggregate(rows)
    print(f"[predictions, {len(rows)} examples] " + ", ".join(f"{k}={v:.3f}" for k, v in agg.items()))
    return agg


def run_baseline(train_path, test_path):
    pred, n_train = most_common_baseline_from_file(train_path)
    print(f"baseline mode (from {n_train} train records): {json.dumps(pred, ensure_ascii=False)}")
    rows = []
    for rec, tf, _ in load_examples(test_path):
        text = target_facts_block(pred) + "\n\n" + baseline_text(pred)
        rows.append(score_example(text, rec, tf))
    agg = aggregate(rows)
    print(f"[trivial baseline, {len(rows)} examples] " + ", ".join(f"{k}={v:.3f}" for k, v in agg.items()))
    return agg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("template"); p1.add_argument("path")
    p2 = sub.add_parser("predict"); p2.add_argument("pred_path"); p2.add_argument("truth_path")
    p3 = sub.add_parser("baseline"); p3.add_argument("train_path"); p3.add_argument("test_path")
    args = p.parse_args()
    if args.cmd == "template":
        run_on_template(args.path)
    elif args.cmd == "predict":
        run_on_predictions(args.pred_path, args.truth_path)
    elif args.cmd == "baseline":
        run_baseline(args.train_path, args.test_path)


if __name__ == "__main__":
    main()
