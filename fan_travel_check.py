"""Is the 9-19x lower fan travel of DMC C real?  Compare travel on a common basis (seed 11, [N] imperfections).

(a) command travel at each controller's own rate (what the seed study reported: ARC 2 s, DMC 60 s)
(b) travel of the actual actuator position (after the 20 s lag) at the plant logging rate
(c) actuator position resampled every 60 s for both (same sampling)
(d) fan reversals larger than 1 %, on the 60 s resampled actuator position
"""
import sys
import numpy as np
from multiprocessing import Pool
import seeds_study as base
import seeds_simc as simc


def run(which):
    simc._init()
    NS = simc.NS
    if which == "DMC C":
        sim, _ = NS["run_dmc"](NS["N_IIB"], "ekf", sigma_c=15.0, sigma_T=0.1, seed=11)
    else:
        loops = NS["ARC_S_TABLE4"] if which == "ARC [S]" else NS["ARC_N_SIMC"]
        sim = NS["run_case_IIB"](NS["N_IIB"], loops, sigma_c=15.0, sigma_T=0.1, seed=11)
    t, cmd, act = sim.t.values, sim.u1_cmd.values, sim.u1_act.values
    grid = np.arange(0, t[-1], 60.0)
    a60 = np.interp(grid, t, act)
    d60 = np.diff(a60)
    big = d60[np.abs(d60) > 1.0]
    return dict(controller=which, a_command_travel=np.abs(np.diff(cmd)).sum(),
                b_actuator_travel=np.abs(np.diff(act)).sum(), c_actuator_travel_60s=np.abs(d60).sum(),
                d_reversals_gt1pct=int((big[1:] * big[:-1] < 0).sum()))


if __name__ == "__main__":
    import pandas as pd
    with Pool(3) as pool:
        rows = pool.map(run, ["ARC [S]", "ARC [N]", "DMC C"])
    df = pd.DataFrame(rows).set_index("controller")
    print(df.round(0).to_string())
    print("\nratio ARC / DMC C:")
    print((df.loc[["ARC [S]", "ARC [N]"]] / df.loc["DMC C"]).round(1).to_string())
