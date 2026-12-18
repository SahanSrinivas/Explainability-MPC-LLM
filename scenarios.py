"""Scenario generator: run DMC C over many random scenarios, record explanation records.

Reuses the notebook's own definitions via seeds_study.build_namespace() — no code is copied.
Each scenario is a seeded, reproducible function scenario(t) -> (T_out, N, qx, UAx), reconstructed in
the worker from a pickled params dict.

Writes:
    results/dataset/records_<id>.jsonl        one JSON record per line (same schema as results/explanations_C.jsonl)
    results/dataset/scenarios_meta.jsonl      one line per scenario with its params, record count and timing
    results/dataset/split.json                80/10/10 by scenario on in-distribution; all hidden-event scenarios -> OOD

Usage:
    python scenarios.py --n-id 24 --n-ood 12 --t-end-mean 24000 --workers 4 --out results/dataset
"""
import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import seeds_study                                                   # for build_namespace

HERE = os.path.dirname(os.path.abspath(__file__))

# The Step 4 cells define PRETTY, G_COW and TWIN at module level; seeds_study's allow-list strips
# them. Extend the allow-list in-place before build_namespace() parses the notebook.
EXTRA_KEEP = {"PRETTY", "G_COW", "TWIN"}


def build_namespace():
    seeds_study.KEEP_NAMES = seeds_study.KEEP_NAMES | EXTRA_KEEP
    return seeds_study.build_namespace()


# ------------------------------------------------------------------ scenario sampler

def sample_scenario(rng, *, has_hidden, t_end_mean):
    """Return a dict of scenario parameters; reconstruct the scenario(t) closure in make_scenario_fn()."""
    # T_out profile: 5-10 segments, each 1000-6000 s, random levels in [-40, +15] C quantised to 2.5 C
    n_seg = rng.randint(5, 10)
    levels = [-40, -30, -20, -10, -5, -2.5, 0, 2.5, 5, 10, 15]
    segs, t = [], 0.0
    for _ in range(n_seg):
        dur = rng.randint(1000, 6000)
        Tout = levels[rng.randrange(len(levels))]
        t += dur
        segs.append({"end_s": float(t), "T_out": float(Tout)})
    t_end = segs[-1]["end_s"]

    # cow count N in [60, 100]
    N = float(rng.randint(60, 100))

    events = []
    if has_hidden:
        n_ev = rng.choice([1, 1, 2])                                 # bias toward 1
        for _ in range(n_ev):
            onset = float(rng.uniform(1800, max(t_end - 1800, 1800)))
            if rng.random() < 0.5:
                # extra CO2 source: 4-40 "extra cows"
                extra_cows = rng.randint(4, 40)
                events.append({"type": "co2_source", "onset_s": onset,
                               "qx_m3s": extra_cows * 5e-5, "extra_cows": extra_cows})
            else:
                # extra heat loss: 200-2000 W/K (both positive=loss and negative=insulation)
                UAx = float(rng.choice([-1, 1]) * rng.randint(200, 2000))
                events.append({"type": "heat_loss", "onset_s": onset, "UAx_WK": UAx})

    # noise seed independent of scenario shape
    noise_seed = rng.randint(1, 10_000_000)
    return dict(t_end_s=t_end, T_out_segments=segs, cow_count_N=N,
                hidden_events=events, noise_seed=noise_seed)


def make_scenario_fn(params):
    """Reconstruct a scenario(t) -> (T_out, N, qx, UAx) closure from the params dict."""
    segs = params["T_out_segments"]
    N = float(params["cow_count_N"])
    events = params["hidden_events"]

    def scen(t):
        T_out = segs[-1]["T_out"]
        for s in segs:
            if t < s["end_s"]:
                T_out = s["T_out"]
                break
        qx = sum(e["qx_m3s"] for e in events if e["type"] == "co2_source" and t >= e["onset_s"])
        UAx = sum(e["UAx_WK"] for e in events if e["type"] == "heat_loss" and t >= e["onset_s"])
        return float(T_out), N, float(qx), float(UAx)
    return scen


# ------------------------------------------------------------------ worker

NS = None


def _init():
    global NS
    NS = build_namespace()
    NS["torch"].set_num_threads(1)


def job(task):
    """Run one scenario end to end; write its records file; return a meta dict."""
    scenario_id, params, out_dir = task
    t0 = time.perf_counter()
    scen = make_scenario_fn(params)
    sim, log, trace = NS["run_dmc"](NS["N_IIB"], "ekf", scenario=scen, t_end=params["t_end_s"],
                                    sigma_c=15.0, sigma_T=0.1, seed=params["noise_seed"], record=True)
    ev = NS["events"](trace)
    recs = [NS["record"](trace[i]) for i in ev]
    out_path = os.path.join(out_dir, f"records_{scenario_id}.jsonl")
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for r in recs:
            facts = NS["facts"](r)
            text = NS["explain_text"](r)
            f.write(json.dumps(dict(scenario=scenario_id, record=r, facts=facts, explanation=text)) + "\n")
            n += 1
    dt = time.perf_counter() - t0
    return dict(scenario_id=scenario_id, params=params, n_samples=len(trace), n_records=n,
                run_s=dt, out_path=out_path)


# ------------------------------------------------------------------ split

def split_by_scenario(meta, seed=0):
    """80/10/10 by scenario_id over in-distribution (id_*). All ood_* scenarios go to the OOD hold-out."""
    rng = random.Random(seed)
    id_scenarios = sorted(m["scenario_id"] for m in meta if m["scenario_id"].startswith("id_"))
    ood_scenarios = sorted(m["scenario_id"] for m in meta if m["scenario_id"].startswith("ood_"))
    rng.shuffle(id_scenarios)
    n = len(id_scenarios)
    n_train = int(round(0.8 * n))
    n_val = int(round(0.1 * n))
    return dict(train=id_scenarios[:n_train],
                val=id_scenarios[n_train:n_train + n_val],
                test=id_scenarios[n_train + n_val:],
                ood=ood_scenarios)


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-id", type=int, default=24, help="number of in-distribution scenarios (no hidden events)")
    p.add_argument("--n-ood", type=int, default=12, help="number of OOD scenarios (1-2 hidden events)")
    p.add_argument("--t-end-mean", type=float, default=24000.0, help="target length per scenario (s)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--meta-seed", type=int, default=42, help="seed for scenario sampling")
    p.add_argument("--out", default=os.path.join(HERE, "results", "dataset"))
    p.add_argument("--split-seed", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.meta_seed)

    tasks = []
    for i in range(args.n_id):
        params = sample_scenario(rng, has_hidden=False, t_end_mean=args.t_end_mean)
        tasks.append((f"id_{i:03d}", params, args.out))
    for i in range(args.n_ood):
        params = sample_scenario(rng, has_hidden=True, t_end_mean=args.t_end_mean)
        tasks.append((f"ood_{i:03d}", params, args.out))

    print(f"scenarios: {args.n_id} in-distribution + {args.n_ood} OOD -> {args.out}")
    print(f"workers: {args.workers}")

    t_start = time.perf_counter()
    metas = []
    with Pool(args.workers, initializer=_init) as pool:
        for i, meta in enumerate(pool.imap_unordered(job, tasks), 1):
            metas.append(meta)
            el = time.perf_counter() - t_start
            print(f"[{el:6.0f} s] {i:3d}/{len(tasks)} {meta['scenario_id']} -> "
                  f"{meta['n_records']:4d} records ({meta['n_samples']} DMC samples, {meta['run_s']:.0f} s)",
                  flush=True)
            # write meta file incrementally
            with open(os.path.join(args.out, "scenarios_meta.jsonl"), "w", encoding="utf-8") as f:
                for m in sorted(metas, key=lambda x: x["scenario_id"]):
                    f.write(json.dumps(m) + "\n")

    split = split_by_scenario(metas, seed=args.split_seed)
    with open(os.path.join(args.out, "split.json"), "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)

    tot = sum(m["n_records"] for m in metas)
    tot_id = sum(m["n_records"] for m in metas if m["scenario_id"].startswith("id_"))
    tot_ood = sum(m["n_records"] for m in metas if m["scenario_id"].startswith("ood_"))
    print(f"\ndone in {time.perf_counter()-t_start:.0f} s: {tot} records total "
          f"({tot_id} in-distribution + {tot_ood} OOD)")
    print(f"split: train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])} "
          f"scenarios; ood {len(split['ood'])}")


if __name__ == "__main__":
    main()
