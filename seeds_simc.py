"""ARC with the [N] SIMC tunings ([N] Table 5) instead of the [S] Table 4 tunings, same 20 noise seeds.

[N] Sec. 2.5.4: one SIMC PI per loop type, computed at the nominal point of [N]'s own Table 1 plant:
CO2-fan Kc = -0.173 %/ppm, Ti = 387 s;  T-fan Kc = -14.02 %/K, Ti = 334 s;  T-heater Kc = +18.08 %/K, Ti = 334 s.
Set-points and the selector chain are unchanged ([S]); the heater set-point is kept at [S]'s 4 C (not stated in [N]).
Usage: python seeds_simc.py [n_seeds] [n_workers]
"""
import os
import sys
import time
from multiprocessing import Pool

import seeds_study as base

NS = None


def _init():
    global NS
    base._init()
    NS = base.NS
    P = NS["PILoop"]
    NS["ARC_N_SIMC"] = [
        P("TC5",    0, 1,    5.0, -14.02, 334.0),
        P("CC1000", 0, 0, 1000.0, -0.173, 387.0),
        P("TC20",   0, 1,   20.0, -14.02, 334.0),
        P("TC0",    0, 1,    0.0, -14.02, 334.0),
        P("CC3000", 0, 0, 3000.0, -0.173, 387.0),
        P("TCheat", 1, 1,    4.0,  18.08, 334.0),
    ]


def job(seed):
    import numpy as np
    t0 = time.perf_counter()
    N_IIB = NS["N_IIB"]
    sim = NS["run_case_IIB"](N_IIB, NS["ARC_N_SIMC"], sigma_c=15.0, sigma_T=0.1, seed=seed)
    m = NS["metrics"](sim, N_IIB, dt=2.0)
    m.update(base._measured_metrics(sim.t.values, sim.c_meas.values, sim.T_meas.values))
    m.update(c_max=float(sim.c.max()), fan_travel_pct=float(np.abs(np.diff(sim.u1_cmd)).sum()),
             controller="ARC_SIMC", seed=seed, run_s=time.perf_counter() - t0)
    return m


if __name__ == "__main__":
    import pandas as pd
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    out = os.path.join(base.HERE, "results", "seeds_case_IIB_arc_simc.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows, t0 = [], time.perf_counter()
    with Pool(n_workers, initializer=_init) as pool:
        for r in pool.imap_unordered(job, range(1, n_seeds + 1)):
            rows.append(r)
            print(f"[{time.perf_counter()-t0:5.0f} s] seed {r['seed']:2d}: T_min {r['T_min']:.2f}, "
                  f"c>3000 {r['t_C_above_3000_h']:.2f} h (measured {r['t_C_above_3000_h_meas']:.2f} h)", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    print("done ->", out, flush=True)
