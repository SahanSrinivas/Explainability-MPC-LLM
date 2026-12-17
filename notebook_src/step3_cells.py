"""Step 3a cells: DMC step-response model (Kaisare formulation) + verification."""
from nbformat.v4 import new_markdown_cell as md, new_code_cell as code

def cells():
    C = []
    C.append(md(r"""---
## Step 3 — Dynamic Matrix Control (Prof. N. S. Kaisare's formulation), extended to the 2×2 barn

**Sources (course material in this folder):**
- [K1] `Monday/M3_SISO_DMC.rtf` — SISO DMC MATLAB code: FSR model, `Hess = Su'ΓySu + Γu`, `grad = Su'Γy(Ŷ − R)`, `quadprog`, move and input constraints.
- [K2] `Monday/L2b - DMC.pdf` — implementation steps: state $\tilde Y(k)$, prediction $\mathcal Y_p = \mathcal M\tilde Y + \mathcal S^u\Delta U_m + \mathcal S^d\Delta d + I_p e(k)$, bias $e(k)=y_{plant}(k)-y_0(k)$, MIMO block form.
- [K3] `Week-2-4 GIAN_Course_DMC.pdf` (J. H. Lee & N. S. Kaisare) — FSR assumptions (p. 5), multivariable step-response matrices (pp. 17–18), **output constraints** $y_{min}\le y(k+j|k)\le y_{max}$ (p. 10), **soft constraints** with slack penalty $\lambda\epsilon^2$ (p. 13), state update (pp. 15–17).

| Sub-step | Content | Status |
|---|---|---|
| 3a | Identify the FSR model by step tests; verify it | **this step** |
| 3b | DMC controller: QP with input/move/output (soft) constraints, measured-DV feedforward; log active set & multipliers | next (after review) |
| 3c | DMC vs ARC on Case IIB | later |"""))

    C.append(md(r"""### 3a — Finite step response (FSR) model by plant step tests

**Model inputs** $v=[u_1,\;u_2,\;T_{out},\;N_{cows}]$: two MVs plus two **measured** disturbances, which DMC uses as feedforward ([K2] $\mathcal S^d\Delta d$; [N] Fig. 1 lists $T_{out}$ and $N_{cows}$ as measured). Outputs $y=[c,\;T]$. So each coefficient $S_i$ is a 2×4 matrix ([K3] p. 18).

**Design choices (APC judgement, stated so they can be challenged):**
- Sample time $h=60$ s: ≈ $\tau/6$ at the nominal point ($\tau_c\approx397$ s, $\tau_T\approx326$ s), a usual DMC choice; also the operator-cadence used for the LLM controllers in [N] §2.6.4.
- $n=40$ coefficients → $nh=2400$ s. [K3] p. 5 assumes the response has settled at $S_n$; at the nominal point $1-e^{-nh/\tau_c}=99.76\,\%$, so the truncation error is 0.24 %.
- Identification point: the [S] nominal point ($u_1=50\,\%$, $u_2=0$, $T_{out}=0$ °C, $N=80$), noise-free, by **step tests**, exactly as an engineer would do on the plant: fan +5 %, heater +10 %, $T_{out}$ +1 °C, +1 cow. A −5 % fan step is run as well, only to expose the nonlinearity (it is not used in the model).

**Exact reference for verification.** For each of these step tests the barn equations stay linear in the state with constant coefficients after the step, so every response is *exactly* first order: $S_k = \Delta y_{ss}\,(1-e^{-kh/\tau'})/\Delta v$ with $\tau'$ evaluated **after** the step (for a fan step, $\tau_c'=V/q(u_1+\Delta u_1)$). This lets us check all 40 coefficients, not just the gain."""))

    C.append(code(r"""DMC_H, DMC_N = 60.0, 40
V_NOM = dict(u1=50.0, u2=0.0, T_out=0.0, N=80.0)
STEP_TESTS = [("u1", 0, +5.0), ("u2", 1, +10.0), ("T_out", 2, +1.0), ("N", 3, +1.0), ("u1 (neg)", 0, -5.0)]
V_NAMES = ["u1 fan %", "u2 heater %", "T_out C", "N_cows"]

def run_step_tests(plant, v0, tests, h=DMC_H, n=DMC_N):
    # One batched simulation: batch element b applies test b at t=0. Returns y(k), k=0..n, shape (n+1, B, 2).
    B = len(tests)
    v_base = torch.tensor([[v0["u1"], v0["u2"], v0["T_out"], v0["N"]]]).repeat(B, 1)
    v_step = v_base.clone()
    for b, (_, j, dv) in enumerate(tests):
        v_step[b, j] += dv
    c0, T0 = plant.steady_state(v_base[:, 0], v_base[:, 1], v_base[:, 2], v_base[:, 3])
    x = torch.stack([c0, T0, v_base[:, 0], v_base[:, 1]], -1)
    zeros = torch.zeros(B)
    d = torch.stack([v_step[:, 2], v_step[:, 3], zeros, zeros], -1)
    ys = [x[:, :2]]
    for _ in range(n):
        x = plant.step(x, v_step[:, :2], d, h)
        ys.append(x[:, :2])
    return torch.stack(ys), v_base, v_step

Y_st, v_base, v_step = run_step_tests(plant_S, V_NOM, STEP_TESTS)
# FSR coefficients S[k-1] = (y(k) - y(0)) / dv,  k = 1..n   -> shape (n, ny=2, nv=4)
S_fsr = torch.zeros(DMC_N, 2, 4)
for b, (_, j, dv) in enumerate(STEP_TESTS[:4]):
    S_fsr[:, :, j] = (Y_st[1:, b, :] - Y_st[0, b, :]) / dv
print("FSR model S: shape", tuple(S_fsr.shape), "(n, ny, nv)")
print("S_n (final coefficient = model steady-state gain):")
print(pd.DataFrame(S_fsr[-1].numpy(), index=["c ppm", "T C"], columns=V_NAMES).round(4))"""))

    C.append(code(r"""# Verification of every coefficient against the exact first-order solution
p = SKOG_IIB
rows, max_err = [], 0.0
for b, (name, j, dv) in enumerate(STEP_TESTS):
    v0 = v_base[b]; v1 = v_step[b]
    c_a, T_a = plant_S.steady_state(v0[0], v0[1], v0[2], v0[3])
    c_b, T_b = plant_S.steady_state(v1[0], v1[1], v1[2], v1[3])
    q1 = plant_S.q_air(v1[0])
    tau_c1 = p.V / q1
    tau_T1 = plant_S.rcp * p.V / (plant_S.rcp * q1 + p.UA)
    k = torch.arange(1, DMC_N + 1) * DMC_H
    exact_c = (c_b - c_a) * (1 - torch.exp(-k / tau_c1)) / dv
    exact_T = (T_b - T_a) * (1 - torch.exp(-k / tau_T1)) / dv
    sim_c = (Y_st[1:, b, 0] - Y_st[0, b, 0]) / dv
    sim_T = (Y_st[1:, b, 1] - Y_st[0, b, 1]) / dv
    err = max((sim_c - exact_c).abs().max().item(), (sim_T - exact_T).abs().max().item())
    max_err = max(max_err, err)
    rows.append(dict(test=f"{name} {dv:+g}", gain_c_ppm=sim_c[-1].item(), gain_T_C=sim_T[-1].item(),
                     tau_c_after_s=tau_c1.item(), tau_T_after_s=tau_T1.item(),
                     settled_c_pct=100 * (1 - math.exp(-DMC_N * DMC_H / tau_c1.item())),
                     max_coeff_err=err))
chk3a = pd.DataFrame(rows)
display(chk3a.round(5))
print(f"CHECK 3a-1 (all 40 coefficients of all tests vs exact solution): "
      f"{'PASS' if max_err < 1e-6 else 'FAIL'}  (max error {max_err:.1e} per unit input)")

# Cross-check the identified gains against the exact secant steady-state gains of Step 1 (independent formula)
sec = []
for (name, j, dv) in STEP_TESTS[:4]:
    v1 = dict(V_NOM); key = ["u1", "u2", "T_out", "N"][j]; v1[key] += dv
    ca, Ta = plant_S.steady_state(torch.tensor(V_NOM["u1"]), torch.tensor(V_NOM["u2"]), torch.tensor(V_NOM["T_out"]), V_NOM["N"])
    cb, Tb = plant_S.steady_state(torch.tensor(v1["u1"]), torch.tensor(v1["u2"]), torch.tensor(v1["T_out"]), v1["N"])
    sec.append([((cb - ca) / dv).item(), ((Tb - Ta) / dv).item()])
sec = torch.tensor(sec).T                                   # (2, 4)
ratio = S_fsr[-1] / torch.where(sec.abs() > 1e-12, sec, torch.ones_like(sec))
print("\nS_n / exact steady-state secant gain (should equal the settled fraction, ~0.998-1.000; 1 where gain is 0):")
print(pd.DataFrame(torch.where(sec.abs() > 1e-12, ratio, torch.ones_like(ratio)).numpy(),
                   index=["c", "T"], columns=V_NAMES).round(4))"""))

    C.append(md(r"""### 3a — How good is a *linear* model of this plant? (model–plant mismatch)

DMC assumes superposition ([K3] p. 5–6). The barn is nonlinear in the fan ($q(u_1)$ multiplies the states), so the FSR model is only exact near where it was identified. Three tests:
1. **Asymmetry** of the fan step: +5 % vs −5 %.
2. **Local gains along Case IIB:** the true local gain $\partial y/\partial u$ at every [S] Table 3 operating point, divided by the DMC model gain. Ratio 1 = perfect model.
3. **Open-loop prediction** ([K1]/[K3] state update $\tilde Y(k+1)=M\tilde Y(k)+S\,\Delta v(k)$, no bias correction): DMC model vs plant for (i) small moves around the nominal point and (ii) a large excursion to deep-cold conditions."""))

    C.append(code(r"""# (1) asymmetry
gp = (Y_st[-1, 0, 0] - Y_st[0, 0, 0]).item() / 5.0
gm = (Y_st[-1, 4, 0] - Y_st[0, 4, 0]).item() / -5.0
print(f"(1) fan -> CO2 gain: +5 % step {gp:.2f} ppm/%,  -5 % step {gm:.2f} ppm/%  -> {100*(gm/gp-1):.0f} % different")

# (2) local gains along the Case IIB operating points vs the DMC model
rows = []
for r in table3.itertuples():
    u = torch.tensor([r.u1, r.u2], requires_grad=True)
    c, T = plant_S.steady_state(u[0], u[1], torch.tensor(r.T_out))
    dc = torch.autograd.grad(c, u, retain_graph=True)[0]; dT = torch.autograd.grad(T, u)[0]
    rows.append(dict(T_out=r.T_out, u1=r.u1, u2=r.u2,
                     true_dc_du1=dc[0].item(), ratio_dc_du1=dc[0].item() / S_fsr[-1, 0, 0].item(),
                     true_dT_du1=dT[0].item(), ratio_dT_du1=dT[0].item() / S_fsr[-1, 1, 0].item(),
                     true_dT_du2=dT[1].item(), ratio_dT_du2=dT[1].item() / S_fsr[-1, 1, 1].item()))
gain_map = pd.DataFrame(rows)
print("(2) true local gain / DMC model gain along Case IIB (1.0 = model exact):")
display(gain_map.round(3))"""))

    C.append(code(r"""class FSRModel:
    # Kaisare's DMC model state: Y~(k) = [y0(k); y1(k); ...; y_{n-1}(k)] (n, ny), y_i(k) = prediction of y(k+i)
    # given inputs up to k-1.  Update ([K1], [K3] p.15-18):  Y~(k+1) = M Y~(k) + S dv(k).
    def __init__(self, S, y_init):
        self.S = S                                   # (n, ny, nv)
        self.Y = y_init.reshape(1, -1).repeat(S.shape[0], 1).clone()
    def update(self, dv):
        shifted = torch.cat([self.Y[1:], self.Y[-1:]], 0)          # M: shift up, repeat last row
        self.Y = shifted + torch.einsum("nyv,v->ny", self.S, dv)
        return self.Y[0]                                            # y0(k+1): model prediction of y(k+1)

def open_loop_test(v_seq, plant=plant_S, S=S_fsr):
    # v_seq: (K, 4) piecewise-constant inputs, held for one DMC sample each. Returns plant y and model y0.
    v0 = v_seq[0]
    c0, T0 = plant.steady_state(v0[0], v0[1], v0[2], v0[3])
    x = torch.stack([c0, T0, v0[0], v0[1]]).reshape(1, 4)
    model = FSRModel(S, torch.stack([c0, T0]))
    y_pl, y_md, v_prev = [x[0, :2]], [model.Y[0].clone()], v0
    for k in range(1, len(v_seq)):
        vk = v_seq[k]
        y_md.append(model.update(vk - v_prev).clone())
        d = torch.tensor([[vk[2], vk[3], 0.0, 0.0]])
        x = plant.step(x, vk[:2].reshape(1, 2), d, DMC_H)
        y_pl.append(x[0, :2]); v_prev = vk
    # note: v_seq[k] is applied over [k-1, k] -> compare y at k with model y0 after update with dv(k)
    return torch.stack(y_pl), torch.stack(y_md)

g = torch.Generator().manual_seed(3)
K = 240                                                   # 4 h
def piecewise(K, every, lo, hi):
    vals = lo + (hi - lo) * torch.rand(K // every + 1, generator=g)
    return vals.repeat_interleave(every)[:K]
small = torch.stack([piecewise(K, 10, 45, 55), piecewise(K, 15, 0, 20), piecewise(K, 20, -2, 2), piecewise(K, 30, 78, 82)], -1)
small[0] = torch.tensor([50.0, 0.0, 0.0, 80.0])
large = torch.tensor([50.0, 0.0, 0.0, 80.0]).repeat(K, 1)
large[20:, 2] = -10.0; large[20:, 1] = 100.0             # deep-cold excursion, heater full
large[60:, 2] = -20.0; large[60:, 0] = 25.0
large[120:, 2] = -40.0; large[120:, 0] = 10.0

fig, ax = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
res = []
for col, (lab, seq) in enumerate([("small moves around nominal", small), ("large excursion to deep cold", large)]):
    ypl, ymd = open_loop_test(seq)
    e = (ymd - ypl)
    res.append(dict(case=lab, rms_c_ppm=e[:, 0].pow(2).mean().sqrt().item(), max_c_ppm=e[:, 0].abs().max().item(),
                    rms_T_C=e[:, 1].pow(2).mean().sqrt().item(), max_T_C=e[:, 1].abs().max().item()))
    t = np.arange(K) * DMC_H / 3600
    ax[0, col].plot(t, ypl[:, 0], lw=2, alpha=0.5, label="plant"); ax[0, col].plot(t, ymd[:, 0], "k--", lw=1, label="DMC FSR model")
    ax[1, col].plot(t, ypl[:, 1], lw=2, alpha=0.5); ax[1, col].plot(t, ymd[:, 1], "k--", lw=1)
    ax[0, col].set_title(lab); ax[1, col].set_xlabel("time [h]")
ax[0, 0].set_ylabel("CO$_2$ [ppm]"); ax[1, 0].set_ylabel("T [°C]"); ax[0, 0].legend()
fig.suptitle("3a: open-loop prediction of the DMC step-response model (no bias correction)"); fig.tight_layout(); plt.show()
display(pd.DataFrame(res).set_index("case").round(3))"""))

    C.append(md('### Step 3a — summary: the DMC model\n\n**Model:** finite step response, $h=60$ s, $n=40$ coefficients, 2 outputs ($c$, $T$) × 4 inputs ($u_1$, $u_2$ as MVs; $T_{out}$, $N_{cows}$ as measured disturbances for feedforward). It was identified by plant step tests at the [S] nominal point ($u_1=50\\%$, $T_{out}=0$ °C).\n\n| Check | Result |\n|---|---|\n| 3a-1: all 40 coefficients of every step test vs the exact first-order solution | **PASS**, max error 1.8e-12 |\n| Model gains vs exact steady-state gains | ratio 0.998–1.000, which is exactly the settled fraction at $nh=2400$ s, so truncation is the only error |\n| Open-loop prediction, small moves around the nominal point (4 h) | RMS 1.7 ppm, 0.03 °C: the model is good here |\n| Open-loop prediction, excursion to deep cold | errors up to 1573 ppm and 18 °C: the model is badly wrong here |\n\n**Why it matters (APC view).** Along the Case IIB operating line, the true local fan→CO₂ gain differs from the DMC model gain by a factor of **0.47 at +15 °C up to 26 at −40 °C**. The fan→T gain differs by a factor of up to 15. Even a ±5 % fan step from the identification point gives gains 22 % apart. This is not a modelling error we introduced. It is the physics: the fan sets the air flow $q$, which multiplies the states. Consequences for the next sub-steps:\n1. DMC\'s bias correction $e(k)=y_{plant}-y_0$ ([K2]) removes **offset**, not **gain** error, so DMC predictions will be most wrong in deep cold. That is also when the active constraints (T ≥ 0, CO₂ ≤ 3000) matter most.\n2. For the explanation agent this is a feature, not a bug. Every MPC move can be tagged with a "model trust" index (local true gain / model gain), so the agent can say "the MPC moved the fan because its model predicted X, but at this operating point its model under-predicts the fan effect by 17×".\n3. A design option to test in 3c: one fixed model (the classic industrial DMC) vs re-identifying the model at the current operating point (a gain-scheduled DMC). This is a decision for us to make together, not to hide.\n\n**Assumptions:** identification is noise-free and uses step tests on the simulator (in a real plant they would be noisy and fitted); $h=60$ s and $n=40$ are stated design choices.'))
    return C
