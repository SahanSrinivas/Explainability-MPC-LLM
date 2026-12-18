"""Builds barn_mpc_explainability.ipynb (Step 1: plant model + verification)."""
import sys
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell as md, new_code_cell as code

OUT = sys.argv[1]
cells = []

# ---------------------------------------------------------------- title
cells.append(md(r"""# Explainable MPC for the Skogestad barn (CSTR) — one notebook, all steps

**Goal of the project:** when the MPC moves a manipulated variable (MV), an agent should be able to say *why*, grounded in what the optimizer actually computed (active constraints, multipliers, cost terms, disturbance estimates).

**Roadmap (this notebook grows step by step):**

| Step | Content | Status |
|---|---|---|
| 1 | Plant model in PyTorch + verification against published numbers | **this step** |
| 2 | Skogestad ARC baseline (PI + MIN/MAX selectors, split-parallel heater) — reproduce Case IIB | next |
| 3 | DMC (Kaisare course formulation) extended to 2×2 with output constraints, logging active set / multipliers | later |
| 4 | Scenario sweep → simulation dataset ("simulation twin") | later |
| 5 | LoRA explanation agent + faithfulness evaluation | later |

**Sources used (and only these):**
- [S] S. Skogestad, *Advanced PID architectures for tracking changing active constraints*, arXiv:2605.18463 (2026) — Appendix, Eqs. (1)–(6), Tables 2, 3, 4.
- [N] I. B. R. Nogueira & S. Skogestad, *A Systematic Approach to Multi-Agent AI from Advanced Regulatory Control*, arXiv:2606.30877 (2026) — Eqs. (1)–(4), Tables 1, 5, Section 2.3.

Rule for this notebook: every number is either taken from [S]/[N] with its table/equation cited, or computed here. Assumptions are listed explicitly at the end of each step."""))

# ---------------------------------------------------------------- step 1 intro
cells.append(md(r"""---
## Step 1 — Plant model and verification

An APC engineer does not trust a simulator because the code "looks right". We accept the model only if it passes these checks:

| Check | What it proves | Acceptance criterion |
|---|---|---|
| **1A** Steady states vs [S] Table 3 (10 operating points, −40 °C … +15 °C) | equations, units (ppm ×10⁶), heater/fan maps, signs | error within the rounding band of the published table |
| **1B** Linearised gains & time constants (via `torch.autograd`) vs [S] Eqs. 4–6 and [N] Table 5 | local dynamics are right (these feed DMC and SIMC later) | agree to the digits published |
| **1C** Long simulation converges to analytic steady state; RK4 vs SciPy LSODA | the ODE right-hand side and the integrator are consistent and accurate | max error < 1e-3 ppm / 1e-4 °C |
| **1D** Open-loop step tests | physical sanity: decoupling (heater does not change CO₂), first-order responses | qualitative + steady-state gain check |"""))

cells.append(code(r"""import math, time
from dataclasses import dataclass, asdict, replace

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

torch.set_default_dtype(torch.float64)   # process simulation: always double precision
pd.set_option("display.precision", 4)
pd.set_option("display.width", 140)

print("torch", torch.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)"""))

# ---------------------------------------------------------------- 1.1 params
cells.append(md(r"""### 1.1 Parameters and provenance

Two parameter sets exist in the literature for the same barn. We keep both because each paper's published numbers can only be checked with its own set.

| Symbol | [S] Case IIB (Table 2) | [N] (Table 1) | Meaning |
|---|---|---|---|
| $V$ | 3000 m³ | 3000 m³ | air volume |
| $N_{cows}$ | 80 | 80 | occupancy (nominal) |
| $G_{CO_2}$ | 5×10⁻⁵ m³/s/cow | 5×10⁻⁵ | CO₂ generation per cow |
| $Q_{cow}$ | 1000 W/cow | 1000 | metabolic heat per cow |
| $q_{max}, q_{min}$ | 15, **0.1** m³/s | 15, **0.5** | fan airflow at 100 % / 0 % |
| $Q_{h,max}$ | **50 kW** | **100 kW** | heater rating |
| $UA$ | **2000 W/K** | **1500 W/K** | heat-loss coefficient |
| $c_{out}$ | 420 ppm | 420 | outdoor CO₂ |
| $T_{out}$ nominal | **0 °C** | **5 °C** | outdoor temperature |
| $\rho, c_p$ | 1.2 kg/m³, 1005 J/kg/K | same | air |
| actuator lag $\tau_{act}$ | none | **20 s** ([N] §2.3) | VFD / contactor dynamics |

**Primary set = [S] Case IIB** (the original benchmark; Step 2 reproduces it)."""))

cells.append(code(r"""@dataclass(frozen=True)
class BarnParams:
    name: str
    V: float = 3000.0          # m3
    N_cows: float = 80.0       # -
    G_CO2: float = 5e-5        # m3 CO2 / s / cow
    Q_cow: float = 1000.0      # W / cow
    q_max: float = 15.0        # m3/s at u1 = 100 %
    q_min: float = 0.1         # m3/s at u1 = 0 %
    Q_h_max: float = 50_000.0  # W at u2 = 100 %
    UA: float = 2000.0         # W/K
    c_out: float = 420.0       # ppm
    T_out: float = 0.0         # degC (nominal)
    rho: float = 1.2           # kg/m3
    cp: float = 1005.0         # J/kg/K
    tau_act: float = 0.0       # s, first-order actuator lag (0 = none)

SKOG_IIB = BarnParams(name="[S] Case IIB")
NTNU     = BarnParams(name="[N] Table 1", q_min=0.5, Q_h_max=100_000.0, UA=1500.0,
                      T_out=5.0, tau_act=20.0)

pd.DataFrame([asdict(SKOG_IIB), asdict(NTNU)]).set_index("name").T"""))

# ---------------------------------------------------------------- 1.2 model
cells.append(md(r"""### 1.2 Model equations

Well-mixed barn = CSTR with two process states, from [S] Eqs. (1)–(3) and [N] Eqs. (1)–(3):

$$V\,\frac{dc}{dt} = \big(N_{cows}\,G_{CO_2} + q^{extra}_{CO_2}(t)\big)\cdot 10^{6} + q_{air}(u_1)\,\big(c_{out}-c\big)$$

$$\rho c_p V\,\frac{dT}{dt} = N_{cows}Q_{cow} + Q_{h,max}\frac{u_2}{100} - \big(\rho c_p\, q_{air}(u_1) + UA + UA^{extra}(t)\big)\big(T-T_{out}\big)$$

$$q_{air}(u_1) = q_{min} + (q_{max}-q_{min})\frac{u_1}{100}$$

**Units note (important):** $c$ is in ppm, while $N_{cows}G_{CO_2}$ is a volumetric flow of CO₂ in m³/s. [S] states that $c$ "is usually given in ppm (so multiplied by 10⁶)". [N] Eq. (1) omits the factor in print. We include it explicitly — check 1A confirms it is required (without it the barn would sit at ≈420 ppm).

**State vector** used in code: $x = [c,\; T,\; u_1^{act},\; u_2^{act}]$. The last two are actuator states:
$\tau_{act}\,\dot u_i^{act} = u_i^{cmd}-u_i^{act}$ ([N] §2.3). If $\tau_{act}=0$ the actuator is ideal and $u^{act}=u^{cmd}$.

**Disturbance vector:** $d = [T_{out},\; N_{cows},\; q^{extra}_{CO_2}\,(\text{m}^3/\text{s}),\; UA^{extra}\,(\text{W/K})]$ — the first two are measured, the last two unmeasured ([N] Fig. 1).

**Inputs:** $u^{cmd} = [u_1, u_2]$ in %, physically clipped to [0, 100].

**Integration:** fixed-step RK4 with sub-steps ≤ 1 s inside each control interval, inputs held constant (zero-order hold). Everything is batched (`x` can be `(n_scenarios, 4)`), which is what makes Step 4 (thousands of scenarios) cheap."""))

cells.append(code(r"""class BarnPlant:
    # Well-mixed barn (CSTR). Batched torch implementation.
    # x: (..., 4) = [c ppm, T degC, u1_act %, u2_act %]
    # u: (..., 2) = [u1_cmd %, u2_cmd %]
    # d: (..., 4) = [T_out degC, N_cows, q_extra_CO2 m3/s, UA_extra W/K]

    def __init__(self, p: BarnParams):
        self.p = p
        self.rcp = p.rho * p.cp                       # J/m3/K

    def q_air(self, u1):
        p = self.p
        return p.q_min + (p.q_max - p.q_min) * u1 / 100.0

    def f(self, x, u, d):
        # dx/dt. u is assumed already clipped to [0, 100].
        p = self.p
        c, T, u1a, u2a = x.unbind(-1)
        T_out, N, q_x, UA_x = d.unbind(-1)
        if p.tau_act > 0:
            u1, u2 = u1a, u2a                             # plant sees lagged actuators
            du1 = (u[..., 0] - u1a) / p.tau_act
            du2 = (u[..., 1] - u2a) / p.tau_act
        else:
            u1, u2 = u[..., 0], u[..., 1]
            du1 = torch.zeros_like(c)
            du2 = torch.zeros_like(c)
        q = self.q_air(u1)
        dc = ((N * p.G_CO2 + q_x) * 1e6 + q * (p.c_out - c)) / p.V
        dT = (N * p.Q_cow + p.Q_h_max * u2 / 100.0
              - (self.rcp * q + p.UA + UA_x) * (T - T_out)) / (self.rcp * p.V)
        return torch.stack([dc, dT, du1, du2], dim=-1)

    def step(self, x, u_cmd, d, dt, h_max=1.0):
        # Advance one control interval dt [s] with ZOH inputs, RK4 sub-steps <= h_max.
        u = u_cmd.clamp(0.0, 100.0)
        n = max(1, math.ceil(dt / h_max - 1e-12))
        h = dt / n
        for _ in range(n):
            k1 = self.f(x, u, d)
            k2 = self.f(x + 0.5 * h * k1, u, d)
            k3 = self.f(x + 0.5 * h * k2, u, d)
            k4 = self.f(x + h * k3, u, d)
            x = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if self.p.tau_act == 0:                           # ideal actuator: log applied input
            x = torch.cat([x[..., :2], u], dim=-1)
        return x

    def steady_state(self, u1, u2, T_out, N=None, q_x=0.0, UA_x=0.0):
        # Analytic steady state (balances are decoupled, so closed form exists).
        p = self.p
        N = p.N_cows if N is None else N
        q = self.q_air(u1)
        c = p.c_out + (N * p.G_CO2 + q_x) * 1e6 / q
        T = T_out + (N * p.Q_cow + p.Q_h_max * u2 / 100.0) / (self.rcp * q + p.UA + UA_x)
        return c, T

    def measure(self, x, gen=None, sigma_c=0.0, sigma_T=0.0):
        # Measurement y = [c, T] + Gaussian noise ([N] sec. 2.3 uses 15 ppm / 0.1 degC).
        y = x[..., :2].clone()
        if gen is not None and (sigma_c > 0 or sigma_T > 0):
            noise = torch.randn(y.shape, generator=gen)
            y = y + noise * torch.tensor([sigma_c, sigma_T])
        return y

plant_S = BarnPlant(SKOG_IIB)
plant_N = BarnPlant(NTNU)
print("Nominal [S] steady state (u1=50, u2=0, Tout=0):",
      [round(float(v), 3) for v in plant_S.steady_state(torch.tensor(50.0), torch.tensor(0.0), torch.tensor(0.0))])"""))

# ---------------------------------------------------------------- 1A
cells.append(md(r"""### 1A — Steady states vs [S] Table 3

[S] Table 3 lists, for 10 outdoor temperatures, the steady-state $(T, c)$ reached by the ARC controllers and the MV values $(u_1, u_2)$ at that point. We feed the **published MVs** into our model and compare the predicted $(T, c)$ with the **published CVs**.

The published $u_1$ is rounded to 0.1 %, $u_2$ to 0.1 %, $T$ to 0.1 °C and $c$ to 1 ppm. A fair tolerance is therefore the **rounding band**:

$$\text{band}_c = \Big|\tfrac{\partial c}{\partial u_1}\Big|\,0.05 + \Big|\tfrac{\partial c}{\partial u_2}\Big|\,0.05 + 0.5,\qquad \text{band}_T = \Big|\tfrac{\partial T}{\partial u_1}\Big|\,0.05 + \Big|\tfrac{\partial T}{\partial u_2}\Big|\,0.05 + 0.05$$

The sensitivities are computed exactly with `torch.autograd` at each operating point. Note that at low fan speed $\partial c/\partial u_1$ is large (≈ −250 ppm/% at 9.7 %), so the band widens there — the process is strongly nonlinear in $u_1$."""))

cells.append(code(r"""table3 = pd.DataFrame(
    [  # T_out, T,    c,    u1,   u2      ([S] Table 3)
        (15.0, 20.0,  765, 77.2,   0.0),
        (10.0, 17.2,  950, 50.0,   0.0),
        ( 5.0, 12.2,  950, 50.0,   0.0),
        ( 0.0,  7.2,  950, 50.0,   0.0),
        (-2.5,  5.0,  977, 47.6,   0.0),
        (-5.0,  4.0, 1000, 45.6,  25.7),
        (-10.0, 2.6, 1000, 45.6, 100.0),
        (-20.0, 0.0, 1492, 24.4, 100.0),
        (-30.0, 0.0, 2487, 12.3, 100.0),
        (-40.0,-6.4, 3000,  9.7, 100.0),
    ], columns=["T_out", "T_pub", "c_pub", "u1", "u2"])

rows = []
for r in table3.itertuples():
    u = torch.tensor([r.u1, r.u2], requires_grad=True)
    c, T = plant_S.steady_state(u[0], u[1], torch.tensor(r.T_out))
    dc = torch.autograd.grad(c, u, retain_graph=True)[0]
    dT = torch.autograd.grad(T, u)[0]
    band_c = abs(dc[0].item()) * 0.05 + abs(dc[1].item()) * 0.05 + 0.5
    band_T = abs(dT[0].item()) * 0.05 + abs(dT[1].item()) * 0.05 + 0.05
    rows.append(dict(T_out=r.T_out, u1=r.u1, u2=r.u2,
                     c_pub=r.c_pub, c_model=c.item(), err_c=c.item() - r.c_pub, band_c=band_c,
                     T_pub=r.T_pub, T_model=T.item(), err_T=T.item() - r.T_pub, band_T=band_T,
                     dc_du1=dc[0].item()))
chk1A = pd.DataFrame(rows)
chk1A["pass"] = (chk1A.err_c.abs() <= chk1A.band_c) & (chk1A.err_T.abs() <= chk1A.band_T)
display(chk1A.round(3))
print("CHECK 1A:", "PASS" if chk1A["pass"].all() else "FAIL",
      f"({chk1A['pass'].sum()}/{len(chk1A)} operating points within rounding band)")

# Negative control: the same check WITHOUT the 1e6 ppm factor must fail badly.
c_wrong = SKOG_IIB.c_out + SKOG_IIB.N_cows * SKOG_IIB.G_CO2 / plant_S.q_air(50.0)
print(f"Negative control, nominal point without x1e6: c = {c_wrong:.4f} ppm (published 950) -> factor is required")"""))

# ---------------------------------------------------------------- 1B
cells.append(md(r"""### 1B — Linearisation with `torch.autograd` vs published gains and time constants

The MPC in Step 3 and the SIMC tunings in [N] are based on the linearised plant, so the local model must be right. We compute the Jacobians exactly (no finite differences):

$$\dot x \approx A\,\delta x + B\,\delta u,\qquad G(0) = -A^{-1}B,\qquad \tau_i = -1/A_{ii}\;\;(A\text{ is diagonal: the balances are decoupled})$$

Published references:
- [S] Eqs. (5)–(6), nominal $u_1=50\%,\,u_2=0,\,T_{out}=0$: $k_{c,u_1}\approx-10.5$ ppm/%, $k_{T,u_1}\approx-0.12$ °C/%, $k_{T,u_2}\approx0.045$ °C/%; and Eq. (4): $\tau_c\approx387$ s, $\tau_T\approx334$ s.
- [N] Table 5, nominal $u_1=50\%$, $N=80$ (with $T_{out}=5$): $K_p = -9.66$ ppm/%, $-0.119$ K/%, $+0.092$ K/%; $\tau = 387$ s, $334$ s; and [N] §3.4: at $u_2=50\%$, $g_{21}\approx-0.19$ °C/%."""))

cells.append(code(r"""def linearise(plant, u1, u2, T_out, N=None):
    # A, B of the 2-state process model (actuators excluded) at the analytic steady state.
    p = plant.p
    N = p.N_cows if N is None else N
    c0, T0 = plant.steady_state(torch.tensor(u1), torch.tensor(u2), torch.tensor(T_out), N)
    d = torch.tensor([T_out, N, 0.0, 0.0])
    ideal = BarnPlant(replace(p, tau_act=0.0))
    def f_xu(x2, u):
        x = torch.cat([x2, u])
        return ideal.f(x, u, d)[:2]
    x0, u0 = torch.stack([c0, T0]), torch.tensor([u1, u2])
    A, B = torch.autograd.functional.jacobian(f_xu, (x0, u0))
    G0 = -torch.linalg.solve(A, B)
    tau = -1.0 / torch.diagonal(A)
    return dict(x0=x0, A=A, B=B, G0=G0, tau=tau)

L_S = linearise(plant_S, 50.0, 0.0, 0.0)
L_N = linearise(plant_N, 50.0, 0.0, 5.0)
L_N50 = linearise(plant_N, 50.0, 50.0, 5.0)

print("A ([S] nominal) =\n", L_S["A"].numpy().round(6))
print("off-diagonal of A is exactly zero -> decoupled balances:", bool(L_S["A"][0, 1] == 0 and L_S["A"][1, 0] == 0))
print("B[0,1] = dc'/du2 =", L_S["B"][0, 1].item(), "-> heater cannot affect CO2 (lower-triangular G)")

def row(name, model, printed):
    # 'printed' = the number exactly as it appears in the paper (its digits define the tolerance)
    pub = float(printed)
    return dict(quantity=name, model=model, printed=printed, published=pub,
                rel_err_pct=100 * (model - pub) / abs(pub))

chk1B = pd.DataFrame([
    row("[S] k_c,u1  ppm/%",   L_S["G0"][0, 0].item(), "-10.5"),
    row("[S] k_T,u1  C/%",     L_S["G0"][1, 0].item(), "-0.12"),
    row("[S] k_T,u2  C/%",     L_S["G0"][1, 1].item(), "0.045"),
    row("[S] tau_c  s (own params)", L_S["tau"][0].item(), "387"),
    row("[S] tau_T  s (own params)", L_S["tau"][1].item(), "334"),
    row("[N] Kp C<-fan  ppm/%",  L_N["G0"][0, 0].item(), "-9.66"),
    row("[N] Kp T<-fan  K/%",    L_N["G0"][1, 0].item(), "-0.119"),
    row("[N] Kp T<-heater K/%",  L_N["G0"][1, 1].item(), "0.092"),
    row("[N] tau_C  s",          L_N["tau"][0].item(), "387"),
    row("[N] tau_T  s",          L_N["tau"][1].item(), "334"),
    row("[N] g21 at u2=50%  C/%", L_N50["G0"][1, 0].item(), "-0.19"),
])
display(chk1B.round(4))"""))

cells.append(md(r"""**How to read 1B.** Gains are checked to the number of digits each paper prints (e.g. −10.5 means "−10.45…−10.55").

One discrepancy is expected and is **in the source, not in our model**: [S] quotes $\tau_c\approx387$ s and $\tau_T\approx334$ s, but with its own Table 2 values ($q=7.55$ m³/s, $UA=2000$) the formulas of [S] Eq. (4) give ≈397 s and ≈326 s. The values 387/334 are exactly what the [N] parameter set gives ($q=7.75$, $UA=1500$) — see the [N] rows. So [S] Eq. (4) was evidently evaluated with the [N]-style parameters. The cell below makes this explicit with pure arithmetic (no model involved)."""))

cells.append(code(r"""rcp = 1.2 * 1005
for label, q, UA in [("[S] own params (q=7.55, UA=2000)", 0.1 + 14.9 * 0.5, 2000.0),
                     ("[N] params     (q=7.75, UA=1500)", 0.5 + 14.5 * 0.5, 1500.0)]:
    print(f"{label}: tau_c = V/q = {3000 / q:6.1f} s,  tau_T = rho*cp*V/(rho*cp*q+UA) = {rcp * 3000 / (rcp * q + UA):6.1f} s")

# Automated verdict for 1B: gains within published rounding, tau checks only where parameters are consistent.
def within_digits(model, printed):
    dec = len(printed.split(".")[1]) if "." in printed else 0
    return abs(model - float(printed)) <= 0.5 * 10 ** (-dec) + 1e-12

gain_rows = chk1B[~chk1B.quantity.str.contains(r"\[S\] tau")]
gain_rows = gain_rows.assign(within_printed_digits=[within_digits(m, p) for m, p in zip(gain_rows.model, gain_rows.printed)])
display(gain_rows[["quantity", "model", "printed", "within_printed_digits"]].round(4))
ok = list(gain_rows.within_printed_digits)
print("\nCHECK 1B:", "PASS" if all(ok) else "FAIL",
      f"({sum(ok)}/{len(ok)} published gains/time constants reproduced to the printed digits; "
      "[S] tau rows excluded because the source mixes parameter sets)")"""))

# ---------------------------------------------------------------- 1C
cells.append(md(r"""### 1C — Dynamic consistency and integrator accuracy

Two separate questions:
1. **Is the ODE consistent with the steady-state formula?** Simulate long enough from an arbitrary initial state; the trajectory must land on the analytic steady state. (A sign error in a dynamic term would show up here even if 1A passed.)
2. **Is fixed-step RK4 accurate enough?** Compare against SciPy LSODA with the tolerances [N] used (rtol = 1e-7, atol = 1e-10), on a demanding test: actuator lag on ([N] params), fan step, heater step, outdoor-temperature step, an unmeasured CO₂ burst and a door-open $UA$ spike, sampled every 2 s (the ARC sample time in [N])."""))

cells.append(code(r"""# (1) long simulation -> analytic steady state, batched over several operating points
ops = torch.tensor([[50.0, 0.0, 0.0], [45.6, 100.0, -10.0], [9.7, 100.0, -40.0], [77.2, 0.0, 15.0]])  # u1,u2,Tout
n_ops = ops.shape[0]
x = torch.tensor([[2000.0, 15.0, 0.0, 0.0]]).repeat(n_ops, 1)      # far-away initial state
u = ops[:, :2]
d = torch.stack([ops[:, 2], torch.full((n_ops,), 80.0), torch.zeros(n_ops), torch.zeros(n_ops)], -1)
for _ in range(2000):                                               # 2000 x 20 s = 40000 s >> 100*tau
    x = plant_S.step(x, u, d, dt=20.0)
c_ss, T_ss = plant_S.steady_state(u[:, 0], u[:, 1], ops[:, 2])
err_c = (x[:, 0] - c_ss).abs().max().item()
err_T = (x[:, 1] - T_ss).abs().max().item()
print(f"long-run vs analytic steady state: max|dc| = {err_c:.2e} ppm, max|dT| = {err_T:.2e} C")
ok_ss = err_c < 1e-3 and err_T < 1e-4
print("CHECK 1C-1:", "PASS" if ok_ss else "FAIL")"""))

cells.append(code(r"""# (2) RK4 (torch) vs LSODA (scipy) on a multi-event test, [N] parameters with 20 s actuator lag
def test_inputs(t):
    # Piecewise-constant inputs/disturbances; all event times are multiples of 2 s.
    u1 = 50.0 if t < 1000 else 80.0
    u2 = 0.0 if t < 3000 else 60.0
    T_out = 5.0 if t < 5000 else -10.0
    q_x = 2e-3 if 6000 <= t < 7000 else 0.0           # unmeasured CO2 burst (m3/s)
    UA_x = 3000.0 if 7600 <= t < 8200 else 0.0         # door propped open (W/K)
    return np.array([u1, u2]), np.array([T_out, 80.0, q_x, UA_x])

dt, t_end = 2.0, 9000.0
events = [0.0, 1000.0, 3000.0, 5000.0, 6000.0, 7000.0, 7600.0, 8200.0, t_end]
c0, T0 = plant_N.steady_state(torch.tensor(50.0), torch.tensor(0.0), torch.tensor(5.0))
x0 = np.array([c0.item(), T0.item(), 50.0, 0.0])

# torch RK4, ZOH every dt
t0 = time.perf_counter()
xs = [torch.tensor(x0)]
for k in range(int(t_end / dt)):
    uk, dk = test_inputs(k * dt)
    xs.append(plant_N.step(xs[-1], torch.tensor(uk), torch.tensor(dk), dt))
X_rk4 = torch.stack(xs).numpy()
t_rk4 = time.perf_counter() - t0

# scipy LSODA, integrating each constant-input segment separately (no discontinuity inside a segment)
def rhs(t, xx, uk, dk):
    return plant_N.f(torch.tensor(xx), torch.tensor(uk), torch.tensor(dk)).numpy()
t_grid = np.arange(0.0, t_end + dt / 2, dt)
X_ref = np.zeros((len(t_grid), 4)); X_ref[0] = x0
xx = x0.copy()
for a, b in zip(events[:-1], events[1:]):
    uk, dk = test_inputs(a)
    idx = np.where((t_grid > a - 1e-9) & (t_grid <= b + 1e-9))[0]
    sol = solve_ivp(rhs, (a, b), xx, method="LSODA", t_eval=t_grid[idx], rtol=1e-7, atol=1e-10, args=(uk, dk))
    X_ref[idx] = sol.y.T
    xx = sol.y[:, -1]

err = np.abs(X_rk4 - X_ref).max(axis=0)
print(f"RK4 vs LSODA max abs error:  c {err[0]:.2e} ppm | T {err[1]:.2e} C | u1_act {err[2]:.2e} % | u2_act {err[3]:.2e} %")
print(f"RK4 wall time for {int(t_end/dt)} steps: {t_rk4:.2f} s (single scenario)")
ok_int = err[0] < 1e-3 and err[1] < 1e-4
print("CHECK 1C-2:", "PASS" if ok_int else "FAIL")

fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
ax[0].plot(t_grid / 3600, X_ref[:, 0], lw=3, alpha=0.35, label="LSODA (reference)")
ax[0].plot(t_grid / 3600, X_rk4[:, 0], "k--", lw=1, label="torch RK4")
ax[0].set_ylabel("CO$_2$ [ppm]"); ax[0].legend()
ax[1].plot(t_grid / 3600, X_ref[:, 1], lw=3, alpha=0.35)
ax[1].plot(t_grid / 3600, X_rk4[:, 1], "k--", lw=1)
ax[1].set_ylabel("T [°C]"); ax[1].set_xlabel("time [h]")
for a, lab in [(1000, "fan 50→80"), (3000, "heater 0→60"), (5000, "T_out 5→−10"), (6000, "CO₂ burst"), (7600, "door open")]:
    for axi in ax: axi.axvline(a / 3600, color="grey", lw=0.6, ls=":")
    ax[0].text(a / 3600, ax[0].get_ylim()[1], lab, fontsize=8, rotation=90, va="top", ha="right")
fig.suptitle("1C: integrator check, [N] parameters with 20 s actuator lag"); fig.tight_layout(); plt.show()"""))

# ---------------------------------------------------------------- 1D
cells.append(md(r"""### 1D — Open-loop step tests (what an APC engineer would do on the real plant first)

From the [S] nominal point ($u_1=50\%$, $u_2=0$, $T_{out}=0$ °C), apply separately a +5 % fan step and a +20 % heater step, in **one batched simulation**. Expected, from the structure of the equations:
- fan step: $c$ and $T$ both fall, first-order, settling to $k_{c,u_1}\cdot5$ and $k_{T,u_1}\cdot5$ (approximately — the gain changes slightly over a 5 % step because the plant is nonlinear in $u_1$);
- heater step: $T$ rises by $k_{T,u_2}\cdot20$; **$c$ does not move at all** (decoupling, $g_{12}=0$)."""))

cells.append(code(r"""c0, T0 = plant_S.steady_state(torch.tensor(50.0), torch.tensor(0.0), torch.tensor(0.0))
x = torch.tensor([[c0.item(), T0.item(), 50.0, 0.0]]).repeat(2, 1)
u_after = torch.tensor([[55.0, 0.0],      # case 0: fan +5 %
                        [50.0, 20.0]])    # case 1: heater +20 %
d = torch.tensor([[0.0, 80.0, 0.0, 0.0]]).repeat(2, 1)
dt, n = 10.0, 1500       # 14500 s after the step = ~36 time constants
traj = [x]
for k in range(n):
    u = torch.tensor([[50.0, 0.0]]).repeat(2, 1) if k * dt < 500 else u_after
    traj.append(plant_S.step(traj[-1], u, d, dt))
traj = torch.stack(traj)                       # (n+1, 2, 4)
t = np.arange(n + 1) * dt

dc_fan, dT_fan = (traj[-1, 0, :2] - traj[0, 0, :2]).tolist()
dc_ht, dT_ht = (traj[-1, 1, :2] - traj[0, 1, :2]).tolist()
c_new, T_new = plant_S.steady_state(torch.tensor(55.0), torch.tensor(0.0), torch.tensor(0.0))
print(f"fan +5%:     dc = {dc_fan:8.3f} ppm (linear est. {L_S['G0'][0,0].item()*5:8.3f}, exact nonlinear {c_new.item()-c0.item():8.3f})")
print(f"             dT = {dT_fan:8.4f} C   (linear est. {L_S['G0'][1,0].item()*5:8.4f}, exact nonlinear {T_new.item()-T0.item():8.4f})")
print(f"heater +20%: dc = {dc_ht:8.3e} ppm (must be exactly 0)")
print(f"             dT = {dT_ht:8.4f} C   (linear = exact here, heater enters linearly: {L_S['G0'][1,1].item()*20:8.4f})")
ok_1D = abs(dc_ht) < 1e-9 and abs(dc_fan - (c_new.item() - c0.item())) < 1e-3 and abs(dT_ht - L_S['G0'][1,1].item()*20) < 1e-4
print("CHECK 1D:", "PASS" if ok_1D else "FAIL")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(t / 60, traj[:, 0, 0], label="fan +5 %"); ax[0].plot(t / 60, traj[:, 1, 0], label="heater +20 %")
ax[0].set_title("CO$_2$ [ppm]"); ax[0].set_xlabel("time [min]"); ax[0].legend()
ax[1].plot(t / 60, traj[:, 0, 1], label="fan +5 %"); ax[1].plot(t / 60, traj[:, 1, 1], label="heater +20 %")
ax[1].set_title("T [°C]"); ax[1].set_xlabel("time [min]")
for a in ax: a.axvline(500 / 60, color="grey", ls=":", lw=0.8)
fig.suptitle("1D: open-loop step tests at the [S] nominal point (steps at t = 8.3 min)"); fig.tight_layout(); plt.show()"""))

# ---------------------------------------------------------------- 1E batch
cells.append(md(r"""### 1E — Batched throughput (why PyTorch)

Step 4 will need thousands of closed-loop runs. Because the plant is written on tensors with a leading batch dimension, N scenarios cost roughly one vectorised simulation. Quick measurement: 1000 random scenarios × 20.5 h (the [S] Case IIB horizon, 74 000 s) at a 10 s step."""))

cells.append(code(r"""gen = torch.Generator().manual_seed(0)
B = 1000
x = torch.zeros(B, 4)
u = torch.rand(B, 2, generator=gen) * 100
d = torch.stack([torch.rand(B, generator=gen) * 55 - 40,          # T_out in [-40, 15]
                 60 + torch.rand(B, generator=gen) * 40,            # N_cows in [60, 100]
                 torch.zeros(B), torch.zeros(B)], -1)
c_init, T_init = plant_S.steady_state(torch.full((B,), 50.0), torch.zeros(B), d[:, 0], d[:, 1])
x[:, 0], x[:, 1] = c_init, T_init
t0 = time.perf_counter()
for _ in range(7400):
    x = plant_S.step(x, u, d, dt=10.0)
el = time.perf_counter() - t0
print(f"{B} scenarios x 74000 s simulated in {el:.1f} s on CPU")

# Sanity check against the EXACT solution. With constant inputs both balances are linear first-order ODEs:
#   c(t) = c_ss + (c0 - c_ss) exp(-t/tau_c),  tau_c = V/q
#   T(t) = T_ss + (T0 - T_ss) exp(-t/tau_T),  tau_T = rho cp V / (rho cp q + UA)
# (Comparing with c_ss alone is wrong: at u1 -> 0 %, tau_c = V/q_min = 30000 s, so 74000 s is only ~2.5 tau_c.)
t_end = 7400 * 10.0
q = plant_S.q_air(u[:, 0].clamp(0, 100))
c_ss, T_ss = plant_S.steady_state(u[:, 0], u[:, 1], d[:, 0], d[:, 1])
tau_c = SKOG_IIB.V / q
tau_T = plant_S.rcp * SKOG_IIB.V / (plant_S.rcp * q + SKOG_IIB.UA)
c_exact = c_ss + (c_init - c_ss) * torch.exp(-t_end / tau_c)
T_exact = T_ss + (T_init - T_ss) * torch.exp(-t_end / tau_T)
e_c = (x[:, 0] - c_exact).abs().max().item(); e_T = (x[:, 1] - T_exact).abs().max().item()
print(f"vs exact solution: max|dc| = {e_c:.2e} ppm, max|dT| = {e_T:.2e} C")
print(f"tau_c range over these scenarios: {tau_c.min():.0f} s ... {tau_c.max():.0f} s  "
      f"(fan-dependent dynamics: ratio {(tau_c.max()/tau_c.min()):.0f}x -> matters for MPC model choice)")
print("CHECK 1E:", "PASS" if (e_c < 1e-3 and e_T < 1e-4) else "FAIL")"""))

# ---------------------------------------------------------------- summary placeholder
sys.path.insert(0, __import__("os").path.dirname(__file__))
import step2_cells
cells.extend(step2_cells.cells())
import step3_cells
cells.extend(step3_cells.cells())
import step3b_cells
cells.extend(step3b_cells.cells())
import step3s_cells
cells.extend(step3s_cells.cells())
import step4_cells
cells.extend(step4_cells.cells())
import step5_cells
cells.extend(step5_cells.cells())

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "barn-apc-py312", "display_name": "barn-apc (Python 3.12 venv)", "language": "python"}})
nbf.write(nb, OUT)
print("wrote", OUT, "with", len(cells), "cells")
