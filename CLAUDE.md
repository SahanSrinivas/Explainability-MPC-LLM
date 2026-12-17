# CLAUDE.md — Explainable MPC for the Skogestad barn

Read this first in every session. Then read `PROMPT.md` for the current task.

## What this project is

Material for a Medium article: **"My MPC moved the fan — why?"**. A LoRA-fine-tuned LLM agent should explain each move of a model predictive controller (MPC), grounded only in what the optimiser actually computed:
- active constraints and their Lagrange multipliers
- slacks
- the move plan
- disturbance estimates
- what-if re-solves

The baseline is Skogestad's advanced regulatory control (ARC: PI controllers plus MIN/MAX selectors).

- **Plant:** Skogestad's cow-barn ventilation CSTR. It is 2×2: CO₂ `c` [ppm] and temperature `T` [°C], with fan `u1` [%] and heater `u2` [%]. It runs on PyTorch float64 with RK4 under zero-order hold.
- **MPC:** DMC as taught in Prof. Niket Kaisare's course (step-response model, `quadprog` QP), extended to 2×2 with soft output constraints in priority order.
- **Sources:**
  - **[S]** Skogestad, arXiv:2605.18463 (plant, Tables 2–4).
  - **[N]** Nogueira & Skogestad, arXiv:2606.30877 (multi-agent paper; Table 5 SIMC tunings; Table 8 Case IIB metrics).
  - **[K]** Kaisare DMC course notes.
  - The PDFs are **not** in the repo; they sit outside it on the author's Windows machine.

## Working rules (the author asked for these explicitly)

- **Work step by step, like an experienced APC engineer.** Don't hallucinate. Every number either comes from [S], [N] or [K] with its table or equation cited, or is computed in the notebook.
- **Fix checks and thresholds before running.** Report PASS or FAIL honestly, and never move a threshold after seeing the result. Example: check 3b-3 for Kalman variant B stays a FAIL at its −10.5 % / −30 % errors.
- **When a result looks too good or physically odd, investigate before reporting it.** This has caught real errors twice already (see "Lessons" below).
- **Keep assumptions explicit.** List them at the end of each step's summary.
- **Use the controller C configuration as frozen for the article.** Do not retune it; its known defects are reported, not fixed.
- **The author's personal details stay private.** Never put them in requests to outside services.

## Repository layout

| Path | What it is |
|---|---|
| `barn_mpc_explainability.ipynb` | **The deliverable.** One notebook containing Steps 1–4, fully executed (74 cells). |
| `notebook_src/build_nb.py` + `step*_cells.py` | **Source of the notebook.** Edit these, then rebuild with `python notebook_src/build_nb.py out.ipynb`. The builder reproduces every cell source of the notebook exactly (verified). |
| `seeds_study.py` | 20-noise-seed study, run in parallel. It **executes the notebook's own definitions**: it parses the code cells and keeps imports, defs, classes and an allow-list of constants, so there is no copied code. `build_namespace()` is reusable; Step 4 uses it. |
| `seeds_simc.py` | The same study for ARC with [N]'s SIMC tunings. |
| `fan_travel_check.py` | Compares fan wear on the actual fan position (corrects an earlier wrong claim). |
| `run_nb.py` | Executes a notebook headless with kernel `barn-apc-py312`. |
| `results/` | `seeds_case_IIB*.csv` (seed study) and `explanations_C.jsonl` (736 Step 4 explanation records). |
| `docs/mpc_kf_lqr_diagram.html` | Block diagram of MPC + Kalman + LQR. |

## Setup (macOS, Apple silicon)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt           # quadprog needs Xcode command-line tools if no wheel exists
python -m ipykernel install --user --name barn-apc-py312   # the notebook and run_nb.py use this kernel name
python notebook_src/build_nb.py /tmp/check.ipynb           # quick sanity check: must print "wrote ... 74 cells"
```

**Re-executing the whole notebook takes about 25–40 min** (the Step 3b EKF runs and Step 4 recording dominate). The seed studies take hours on one core. Don't rerun them unless a step needs it; read the CSVs instead.

## Status and key results (everything verified in the notebook)

1. **Step 1 — plant:** verified against the exact solution and [S] steady states.
2. **Step 2 — ARC reproduction:** [N] Table 8 ARC is reproduced. All four constraint metrics fall inside our 20-seed range, provided we use **[N]'s SIMC tunings (Table 5)** and compute the metrics on **true states**. [S] Table 4 tunings give 0.00 h above 3000 ppm instead of 0.61 h.
3. **Step 3a — FSR model:** step-response model with h = 60 s and n = 40. The gain mismatch along Case IIB ranges from 0.47× to 26× (dc/du1).
4. **Step 3b — three DMC variants:**
   - A: fixed model + bias
   - B: fixed model + Kalman filter on the step-response state
   - **C: model re-identified every sample + EKF** (the chosen controller)

   The LQR equivalence check passes. A limit-cycles in deep cold; the cause is proven to be the model gain. B is unstable at the T_out steps. C passes all checks.
5. **Noise-seed study (20 seeds):**
   - Every DMC is colder at the coldest moment than either ARC (C −7.6 °C vs −6.1 °C).
   - On time above 3000 ppm, C (0.12 h) sits between the two ARC tunings ([S] 0.00 h, [N] 0.68 h).
   - Time below 0 °C and above 1000 ppm are not significantly different.
   - The "fan travel" column counts commanded moves (ARC acts every 2 s, DMC every 60 s), so it is **not** a wear measure. On the actual fan position, C moves the fan about as much as ARC and **reverses it far more often** (266 vs 2 reversals larger than 1 %, seed 11).
6. **Step 4 — explanation layer:**
   - For each DMC move it builds a structured record: binding limits, multipliers, slacks, plan, disturbance estimates and a model-gain ratio.
   - It **re-solves the QP with each cause removed** to get each cause's effect.
   - A template explainer turns this into ground-truth sentences.
   - Checks 4-1 (reproducibility), 4-2 (multiplier = cost sensitivity) and 4-3 (removing a limit lowers the cost) all pass.
   - **Causes are attributed on where the plan takes the input (end of the control horizon), not on the first move.** When the limits cannot all be met, each soft constraint is penalised on its worst point over the horizon and the move penalty is tiny (1e-4). Many move orders then cost the same, so the first move is close to arbitrary. These "zig-zag" plans explain C's fan reversals. The explainer flags them.

## Lessons (mistakes made and caught; don't repeat them)

- **"9–19× less fan wear" was wrong.** It summed commanded moves at different sampling rates. Compare actuators on the actual position, on the same time grid.
- **A first-move what-if gave physically wrong causes** ("removing a CO₂ limit raises the fan"). Always attribute on the plan, and sanity-check the sign of every what-if.
- **The first Kalman disturbance estimate was wrong.** It summed one-step innovations instead of using the filtered estimate.
- **Builder files must be written with LF endings and stay valid Python.** A `'` inside a single-quoted `md('...')` broke the build once. `.gitattributes` enforces LF.
- **[N] Table 8 is a single noise realisation** ([N] says so). Compare against seed ranges, never against a single run.

## Article storyline (agreed so far)

- A fixed linear MPC is **worse** than good PID-selector logic on this nonlinear barn.
- A re-identified MPC is roughly a draw on time spent past the limits, but colder at the extreme step and busier on the fan.
- Its real advantage is **explainability**: what binds, by how much, what it predicts and which hidden disturbance it sees.
- A **checkable** explanation layer (the what-if re-solves) exposed a controller-design defect that the performance metrics hid.
- The LoRA agent turns these facts into operator language. Its explanations are scored for **faithfulness** against the what-if ground truth.
