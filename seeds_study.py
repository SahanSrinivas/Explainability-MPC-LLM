"""Monte-Carlo over measurement-noise seeds: Case IIB with [N] imperfections, ARC and DMC A/B/C.

Uses the definitions in barn_mpc_explainability.ipynb (no copy of the code): the notebook's code cells are
parsed and only imports, function/class definitions and an allow-list of constant assignments are executed.
Results go to results/seeds_case_IIB.csv (one row per controller and seed).

Usage:  python seeds_study.py [n_seeds] [n_workers]
"""
import ast
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
NB_PATH = os.path.join(HERE, "barn_mpc_explainability.ipynb")
KEEP_NAMES = {"SKOG_IIB", "NTNU", "N_IIB", "plant_S", "ARC_S_TABLE4", "TOUT_LEVELS", "T_STEP", "T_END",
              "DMC_H", "DMC_N", "NB", "V6", "V6_NOM", "V6_STEP", "S6", "base6", "step6", "Y_SCALE", "SOFT",
              "SOFT_NAMES", "ARC_EQUIV", "TUN", "LAB", "WINNER_NAMES"}
KEEP_CALLS = {"set_default_dtype", "set_num_threads"}
SKIP_DEFS = {"open_loop_test"}          # 3a diagnostics, default argument needs 3a data


def _keep(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name not in SKIP_DEFS
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return True
    if isinstance(node, ast.Assign):
        names = set()
        for t in node.targets:
            for n in ast.walk(t):
                if isinstance(n, ast.Name):
                    names.add(n.id)
        return bool(names) and names <= KEEP_NAMES
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        f = node.value.func
        return isinstance(f, ast.Attribute) and f.attr in KEEP_CALLS
    return False


def build_namespace():
    import nbformat
    import matplotlib
    matplotlib.use("Agg")
    nb = nbformat.read(NB_PATH, as_version=4)
    ns = {"display": print, "__name__": "barn_lib"}
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        src = "\n".join(l for l in cell.source.splitlines() if not l.lstrip().startswith(("%", "!")))
        tree = ast.parse(src)
        body = [n for n in tree.body if _keep(n)]
        if body:
            exec(compile(ast.Module(body=body, type_ignores=[]), "<nb>", "exec"), ns)
    return ns


NS = None


def _init():
    global NS
    NS = build_namespace()
    NS["torch"].set_num_threads(1)


def _measured_metrics(t_s, c_m, T_m):
    import numpy as np
    dt = float(np.median(np.diff(t_s)))
    return dict(T_min_meas=float(T_m.min()), t_T_below_0_h_meas=float((T_m < 0).sum() * dt / 3600),
                t_C_above_1000_h_meas=float((c_m > 1000).sum() * dt / 3600),
                t_C_above_3000_h_meas=float((c_m > 3000).sum() * dt / 3600))


def job(args):
    ctrl, seed = args
    import numpy as np
    t0 = time.perf_counter()
    N_IIB = NS["N_IIB"]
    if ctrl == "ARC":
        sim = NS["run_case_IIB"](N_IIB, NS["ARC_S_TABLE4"], sigma_c=15.0, sigma_T=0.1, seed=seed)
        m = NS["metrics"](sim, N_IIB, dt=2.0)
        m.update(_measured_metrics(sim.t.values, sim.c_meas.values, sim.T_meas.values))
        m["c_max"] = float(sim.c.max())
        m["fan_travel_pct"] = float(np.abs(np.diff(sim.u1_cmd)).sum())
    else:
        sim, log = NS["run_dmc"](N_IIB, ctrl, sigma_c=15.0, sigma_T=0.1, seed=seed)
        m = NS["metrics"](sim, N_IIB, dt=20.0)
        m.update(_measured_metrics(log.t.values, log.c_meas.values, log.T_meas.values))
        m["c_max"] = float(sim.c.max())
        m["fan_travel_pct"] = float(np.abs(np.diff(sim.u1_cmd)).sum())
    m.update(controller=ctrl, seed=seed, run_s=time.perf_counter() - t0)
    return m


if __name__ == "__main__":
    import pandas as pd
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    seeds = list(range(1, n_seeds + 1))                    # includes seed 11 = the notebook's run (consistency check)
    jobs = [(c, s) for c in ("ekf", "kf", "bias", "ARC") for s in seeds]   # longest jobs first
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", "seeds_case_IIB.csv")
    t0 = time.perf_counter()
    rows = []
    with Pool(n_workers, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            rows.append(r)
            print(f"[{time.perf_counter()-t0:6.0f} s] {i:3d}/{len(jobs)} {r['controller']:>4} seed {r['seed']:2d} "
                  f"({r['run_s']:.0f} s): T_min {r['T_min']:.2f}, c>3000 {r['t_C_above_3000_h']:.2f} h", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)        # save as we go
    print("done ->", out, flush=True)
