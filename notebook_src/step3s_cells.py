"""Noise-seed study cells (results produced by barn_apc/seeds_study.py and seeds_simc.py)."""
from nbformat.v4 import new_markdown_cell as md, new_code_cell as code


def cells():
    C = []
    C.append(md(r"""---
### Noise-seed study (20 seeds), and a correction to the ARC baseline

Every closed-loop number above comes from **one** noise realisation (seed 11), and so does [N] Table 8 ([N] §2.6: "the reported metrics represent a single run, and the variance of these metrics across repeated runs has not been assessed"). Here every controller is run with seeds 1–20 under the [N] imperfections, and each metric is reported as mean and min–max.

The runs are long (DMC C ≈ 8 min each), so they are made outside the notebook by `seeds_study.py` and `seeds_simc.py` (same folder). Those scripts execute **this notebook's own definitions**: they parse its code cells and run only the imports, function/class definitions and model constants, so nothing is copied. They run 16 in parallel. Seed 11 reproduces the numbers above exactly. This cell only loads their results.

**Re-reading [N] (§2.3, §2.5.4, §2.6.4, Table 8):**
- **Plant:** confirmed: for Case IIB [N] uses the [S] Table 2 parameters and the 4000 s $T_{out}$ steps.
- **Imperfections:** confirmed: 15 ppm / 0.1 °C noise and a 20 s actuator lag. [N]'s seed is also 11, but with a different random-number generator, so it is not the same noise sequence.
- **Tunings: correction.** [N]'s Architecture A is *not* tuned with [S] Table 4. It uses SIMC tunings ([N] Table 5), one per loop type:
  - CO₂–fan: $K_c=-0.173$ %/ppm, $T_i=387$ s
  - T–fan: $-14.02$ %/K, $T_i=334$ s
  - T–heater: $+18.08$ %/K, $T_i=334$ s

  Step 2B therefore compared [S]-tuned ARC with [N]'s SIMC-tuned ARC. Below, both are run: **ARC [S]** (Table 4) and **ARC [N]** (SIMC; the heater set-point is kept at [S]'s 4 °C because [N] does not state it).
- **Metric definitions:** [N] only says "time below the freeze limit / above the CO₂ limits". We compute the metrics on the true states and, as a test, also on the measured (noisy) signals."""))

    C.append(code(r"""import os
res = pd.concat([pd.read_csv(os.path.join("results", "seeds_case_IIB.csv")),
                 pd.read_csv(os.path.join("results", "seeds_case_IIB_arc_simc.csv"))], ignore_index=True)
NAME = {"ARC": "ARC [S] tunings", "ARC_SIMC": "ARC [N] SIMC tunings", "bias": "DMC A: fixed + bias",
        "kf": "DMC B: fixed + Kalman", "ekf": "DMC C: re-identified + EKF"}
res["controller"] = res.controller.map(NAME)
METRICS = ["T_min", "t_T_below_0_h", "t_C_above_1000_h", "t_C_above_3000_h", "heater_kWh", "fan_h", "fan_travel_pct", "c_max"]
print("runs per controller:", res.groupby("controller").size().to_dict())

def mean_range(s, nd=2):
    return f"{s.mean():.{nd}f} [{s.min():.{nd}f}, {s.max():.{nd}f}]"
tab = pd.DataFrame({c: {m: mean_range(g[m], 0 if m in ("fan_travel_pct", "c_max") else 2) for m in METRICS}
                    for c, g in res.groupby("controller")})[list(NAME.values())]
tab.insert(0, "[N] Table 8, ARC", [pub_A.get(m, "") for m in METRICS])
display(tab)"""))

    C.append(code(r"""# Which reading of [N] Table 8 is consistent with 20 seeds?  (published value inside our min-max range)
rows = []
for ctrl in ("ARC [S] tunings", "ARC [N] SIMC tunings"):
    g = res[res.controller == ctrl]
    for sig, suffix in (("true states", ""), ("measured signals", "_meas")):
        r = {"controller": ctrl, "metrics on": sig}
        for m in ("T_min", "t_T_below_0_h", "t_C_above_1000_h", "t_C_above_3000_h"):
            v = g[m + suffix]
            r[m] = f"{pub_A[m]} in [{v.min():.2f}, {v.max():.2f}]: " + ("yes" if v.min() - 1e-9 <= pub_A[m] <= v.max() + 1e-9 else "NO")
        rows.append(r)
consistency = pd.DataFrame(rows).set_index(["controller", "metrics on"])
display(consistency)
n_ok = {k: sum(str(x).endswith("yes") for x in row) for k, row in consistency.iterrows()}
print("published values inside our 20-seed range (of 4):", n_ok)
same11 = res[(res.seed == 11) & (res.controller == "DMC C: re-identified + EKF")].T_min.item()
print(f"consistency with the notebook: DMC C, seed 11, T_min = {same11:.2f} C "
      f"(notebook: {metrics(RUNS[('N', 'ekf')][0], N_IIB, dt=20.0)['T_min']:.2f} C)")"""))

    C.append(md(r"""### Noise-seed study — summary

**The ARC reproduction is now complete.** With [N]'s own SIMC tunings, all four constraint metrics of [N] Table 8 lie inside our 20-seed range when they are computed on the true states, including **0.61 h above 3000 ppm** (ours 0.60–0.78 h). Heater energy (419.5 vs 418 kWh, 0.3 %) and fan hours (8.446 vs 8.44) agree to rounding. On the measured signals, the times below 0 °C and above 1000 ppm fall outside the range, so [N] almost certainly counted on the true states, as we do. The earlier 0.00 vs 0.61 h gap came from the tunings ([S] Table 4's gentle CC3000 vs [N]'s SIMC), not from the plant or the metric.

**What is significant and what is not (20 seeds):**
- **Coldest moment:** both ARC variants keep −6.1 °C. Every DMC is colder, and the ranges do not overlap: C −7.6, A −9.7, B −13.3 °C.
- **Time above 3000 ppm:** ARC [S] 0.00 h, C 0.12 h, B 0.37 h, A 0.46 h, ARC [N] 0.68 h. All ranges are disjoint, so C beats the [N] baseline here and loses to the [S] one.
- **Time below 0 °C and above 1000 ppm:** C's mean is the lowest, but its ranges overlap both ARCs, so this is **not significant**.
- **Fan travel:** the `fan_travel_pct` column sums *commanded* moves (ARC every 2 s, DMC every 60 s) and is **not** a fair wear comparison. On the actual fan position (seed 11, `fan_travel_check.py`): ARC [S] 1 593 %, ARC [N] 3 486 %, C 2 359 %; reversals > 1 %: 2, 74, **266**. C is not gentler on the fan.

So the article's honest headline: a re-identified DMC with an EKF matches a well-tuned ARC on constraint time, but it dips deeper at the coldest step and reverses the fan more often. A fixed-model DMC is clearly worse than ARC on this nonlinear barn."""))
    return C
