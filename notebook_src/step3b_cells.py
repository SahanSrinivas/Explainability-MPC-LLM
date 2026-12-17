"""Step 3b cells: DMC controller (Kaisare), LQR check, Kalman filter, re-identified model."""
from nbformat.v4 import new_markdown_cell as md, new_code_cell as code


def cells():
    C = []
    # ------------------------------------------------------------------ 3b intro
    C.append(md(r"""---
### 3b — The DMC controller

| Sub-step | Feedback / estimator | Model | Purpose |
|---|---|---|---|
| **3b-1** | DMC bias $e(k)=y_{meas}(k)-y_0(k)$ ([K2]) | fixed FSR (nominal point) | Kaisare's DMC, faithfully |
| **3b-2** | — | — | verification: unconstrained DMC ⇒ LQR |
| **3b-3** | Kalman filter on the FSR state, unmeasured-disturbance model ([K3] p. 19) | fixed FSR | estimate the hidden disturbances |
| **3b-4** | Extended Kalman filter on the PyTorch barn model | re-identified every sample by a "virtual step test" on the model | remove the gain mismatch found in 3a |

**Objective: zone control with priorities, not set-point tracking.** The barn has no set-points in the usual sense: [S] defines an operating *policy*, implemented by the selectors. We write the same policy as **soft output constraints** ([K3] p. 13) with priority-ordered penalties, plus input targets:

| Priority | Soft constraint | Meaning ([S]) | ARC loop it replaces |
|---|---|---|---|
| 1 (highest) | $c \le 3000$ ppm | sick-cow / safety limit | CC3000 |
| 2 | $T \ge 0$ °C | no freezing | TC0 |
| 3 | $c \le 1000$ ppm, $T \le 20$ °C | air quality, no overheating | CC1000, TC20 |
| 4 | $T \ge 4$ °C | comfort, reached with the heater | TCheat |
| 5 | $T \ge 5$ °C | comfort, reached by throttling the fan | TC5 |
| — | heater energy cost (linear) | save energy | — |
| — (lowest) | fan target 50 % | nominal ventilation | $u_0$ |

Penalty for a violation $\epsilon$: $w\,\epsilon+\rho\,\epsilon^2$. The quadratic part is [K3]'s $\lambda\epsilon^2$; the linear part is our addition (an *exact penalty*: with it the constraint is held exactly whenever it can be, so the slack is zero and the Lagrange multiplier is meaningful — essential for explanations). One slack per constraint over the horizon, as in [K3] p. 13. Weights differ by ×10 between priorities; the heater cost $c_h$ is placed between the $T\ge4$ and $T\ge5$ penalties, so the heater works for 4 °C but not for 5 °C, as in [S].

Hard constraints: $0\le u\le100$ %, $|\Delta u|\le 25$ %/min ([K1] form). Outputs are scaled (CO₂ in 100 ppm, T in °C) inside the QP. QP solver: `quadprog` (Goldfarb–Idnani active set — the same family as MATLAB's `quadprog` used in [K1]); it returns the **active set and the Lagrange multipliers** of every constraint, which are logged every sample."""))

    # ------------------------------------------------------------------ models for 3b
    C.append(code(r"""torch.set_num_threads(1)                   # tiny tensors: one thread is faster than many
NB = 120                                   # model length for 3b: 2 h (deep-cold time constants are up to ~30 min)
V6 = ["u1", "u2", "T_out", "N", "q_x", "UA_x"]
V6_NOM = dict(u1=50.0, u2=0.0, T_out=0.0, N=80.0, q_x=0.0, UA_x=0.0)
V6_STEP = [5.0, 10.0, 1.0, 1.0, 1e-3, 100.0]

def fsr_by_step_tests(plant, v0=V6_NOM, dv=V6_STEP, h=DMC_H, n=NB):
    # One step test per input (batched). Returns S (n, ny=2, nv=6) and the step-test data for checking.
    base = torch.tensor([[v0[k] for k in V6]]).repeat(6, 1)
    stepd = base + torch.diag(torch.tensor(dv))
    c0, T0 = plant.steady_state(base[:, 0], base[:, 1], base[:, 2], base[:, 3], base[:, 4], base[:, 5])
    x = torch.stack([c0, T0, base[:, 0], base[:, 1]], -1)
    ys = [x[:, :2]]
    for _ in range(n):
        x = plant.step(x, stepd[:, :2], stepd[:, 2:], h)
        ys.append(x[:, :2])
    Y = torch.stack(ys)                                                   # (n+1, 6, 2)
    S = (Y[1:] - Y[0]) / torch.tensor(dv)[None, :, None]
    return S.permute(0, 2, 1).contiguous(), base, stepd

S6, base6, step6 = fsr_by_step_tests(plant_S)

# check: (i) same numbers as the verified 3a model, (ii) the two new columns (q_x, UA_x) vs the exact solution
err_3a = (S6[:DMC_N, :, :4] - S_fsr).abs().max().item()
k = torch.arange(1, NB + 1) * DMC_H
err_new = 0.0
for j in (4, 5):
    v0, v1 = base6[j], step6[j]
    ca, Ta = plant_S.steady_state(v0[0], v0[1], v0[2], v0[3], v0[4], v0[5])
    cb, Tb = plant_S.steady_state(v1[0], v1[1], v1[2], v1[3], v1[4], v1[5])
    q1 = plant_S.q_air(v1[0])
    tc = SKOG_IIB.V / q1
    tT = plant_S.rcp * SKOG_IIB.V / (plant_S.rcp * q1 + SKOG_IIB.UA + v1[5])
    ex_c = (cb - ca) * (1 - torch.exp(-k / tc)) / V6_STEP[j]
    ex_T = (Tb - Ta) * (1 - torch.exp(-k / tT)) / V6_STEP[j]
    err_new = max(err_new, ((S6[:, 0, j] - ex_c).abs().max() / ex_c.abs().max().clamp(min=1e-12)).item(),
                  ((S6[:, 1, j] - ex_T).abs().max() / ex_T.abs().max().clamp(min=1e-12)).item() if ex_T.abs().max() > 0 else 0.0)
print("S_n (steady-state gains of the 2 h model):")
print(pd.DataFrame(S6[-1].numpy(), index=["c ppm", "T C"], columns=V6).round(4))
print(f"CHECK 3b-0: first 40 coefficients identical to the verified 3a model (max diff {err_3a:.1e}); "
      f"q_x and UA_x columns vs exact solution (max rel. error {err_new:.1e}) -> "
      f"{'PASS' if err_3a < 1e-12 and err_new < 1e-9 else 'FAIL'}")"""))

    # ------------------------------------------------------------------ QP
    C.append(md(r"""#### The DMC quadratic program (Kaisare's structure, [K1]/[K2])

Decision vector $z=[\Delta U_m;\ \epsilon]$. Prediction $\mathcal Y = \mathcal Y_{free} + \mathcal S^u\Delta U_m$ with $\mathcal S^u$ built exactly as `bigSu` in [K1]. Objective (minimised, `quadprog` form $\tfrac12 z^TGz - a^Tz$):

$$J=\underbrace{\Delta U^T\Gamma^u\Delta U}_{\text{move suppression}}+\underbrace{(\mathcal Y-\mathcal R)^T\Gamma^y(\mathcal Y-\mathcal R)}_{\text{tracking (0 for the barn)}}+\underbrace{\tfrac{q_f}{p}\sum_i (u_1(k{+}i)-50)^2}_{\text{fan target}}+\underbrace{\tfrac{c_h}{p}\sum_i u_2(k{+}i)}_{\text{heater energy}}+\sum_s (w_s\epsilon_s+\rho_s\epsilon_s^2)$$

Constraints: $|\Delta u|\le\Delta u_{max}$, $u_{min}\le u_{k-1}+\mathcal I_M\Delta U\le u_{max}$ ([K2] step 4.2), and for each soft constraint $s$ and each $j=1..p$: $y_s(k+j|k)\le b_s+\epsilon_s$ (or $\ge b_s-\epsilon_s$), $\epsilon_s\ge0$. The tracking term is kept in the code so that the same QP can be checked against LQR in 3b-2."""))

    C.append(code(r"""import quadprog

Y_SCALE = np.array([100.0, 1.0])          # QP works in 100 ppm and degC
SOFT = [  # name,      output, sense(+1 upper/-1 lower), bound, linear weight (per scaled unit)
    ("c<=3000", 0, +1, 3000.0, 1e4),
    ("T>=0",    1, -1,    0.0, 1e3),
    ("c<=1000", 0, +1, 1000.0, 1e2),
    ("T<=20",   1, +1,   20.0, 1e2),
    ("T>=4",    1, -1,    4.0, 1e1),
    ("T>=5",    1, -1,    5.0, 1e0),
]
SOFT_NAMES = [s[0] for s in SOFT]
ARC_EQUIV = {"c<=3000": "CC3000", "T>=0": "TC0", "c<=1000": "CC1000", "T<=20": "TC20", "T>=5": "TC5", None: "u0"}

@dataclass
class DMCTuning:
    p: int = 60                  # prediction horizon (samples of 60 s) = 1 h
    m: int = 5                   # control horizon
    r_move: tuple = (1e-4, 1e-4) # move suppression, per %^2
    fan_target: float = 50.0
    q_fan: float = 2e-3          # fan-target weight (horizon-averaged)
    c_heat: float = 0.15         # heater cost per % (horizon-averaged); 1e0*0.045 < c_h < 1e1*0.045
    du_max: float = 25.0         # % per sample
    rho_frac: float = 0.1        # quadratic slack weight rho = rho_frac * w

TUN = DMCTuning()

class DMCQP:
    def __init__(self, tun=TUN, soft=SOFT, Qy=(0.0, 0.0), u_lo=(0.0, 0.0), u_hi=(100.0, 100.0)):
        self.t, self.soft = tun, soft
        p, m, nu = tun.p, tun.m, 2
        self.p, self.m, self.nu, self.ny, self.ns = p, m, nu, 2, len(soft)
        self.u_lo, self.u_hi = np.array(u_lo), np.array(u_hi)
        self.L = np.kron(np.tril(np.ones((m, m))), np.eye(nu))          # I_M of [K2]: u(k+i) = u(k-1) + L dU
        mult = np.ones(m); mult[-1] = p - m + 1                           # input held after the control horizon
        self.W = np.diag(mult / p)
        self.T1, self.T2 = self.L[0::nu], self.L[1::nu]
        self.Qy = np.tile(np.asarray(Qy, float), p)
        self.w = np.array([s[4] for s in soft]); self.rho = tun.rho_frac * self.w
        self.Su = None

    def set_model(self, S_u):
        # S_u: (>=p, ny, nu) step-response coefficients S_1..S_p in physical units -> scaled bigSu ([K1])
        p, m, nu, ny = self.p, self.m, self.nu, self.ny
        S = np.asarray(S_u[:p], float) / Y_SCALE[None, :, None]
        Su = np.zeros((p * ny, m * nu))
        for i in range(m):
            for j in range(i, p):
                Su[j * ny:(j + 1) * ny, i * nu:(i + 1) * nu] = S[j - i]
        self.Su = Su
        t = self.t
        Hu = (2 * np.diag(np.tile(t.r_move, m)) + 2 * t.q_fan * self.T1.T @ self.W @ self.T1
              + 2 * Su.T @ (self.Qy[:, None] * Su))
        self.G = np.block([[Hu, np.zeros((m * nu, self.ns))],
                           [np.zeros((self.ns, m * nu)), 2 * np.diag(self.rho)]])
        # constraint matrix (quadprog: C^T z >= b), rows grouped and labelled
        nz = m * nu + self.ns
        rows, self.labels = [], []
        I = np.eye(m * nu)
        for sgn, tag in ((+1, "du>=-max"), (-1, "du<=max")):
            for r in range(m * nu):
                rows.append(np.r_[sgn * I[r], np.zeros(self.ns)]); self.labels.append((tag, r % nu, r // nu))
        for sgn, tag in ((+1, "u>=min"), (-1, "u<=max")):
            for r in range(m * nu):
                rows.append(np.r_[sgn * self.L[r], np.zeros(self.ns)]); self.labels.append((tag, r % nu, r // nu))
        for si, (name, o, sense, b, w) in enumerate(self.soft):
            for j in range(p):
                e = np.zeros(self.ns); e[si] = 1.0
                rows.append(np.r_[-sense * Su[j * ny + o], e]); self.labels.append((name, o, j + 1))
        for si in range(self.ns):
            e = np.zeros(nz); e[m * nu + si] = 1.0
            rows.append(e); self.labels.append(("eps>=0", si, 0))
        self.Cmat = np.array(rows).T
        self.lab_kind = np.array([l[0] for l in self.labels])

    def solve(self, Yf, u_prev, r_sp=None):
        # Yf: (p, ny) free response in physical units (already including feedback). Returns du(k) and diagnostics.
        t, p, m, nu, ny = self.t, self.p, self.m, self.nu, self.ny
        Yfs = (np.asarray(Yf, float) / Y_SCALE).reshape(-1)
        u_prev = np.asarray(u_prev, float)
        f_u = (2 * t.q_fan * self.T1.T @ self.W @ np.full(m, u_prev[0] - t.fan_target)
               + t.c_heat * self.T2.T @ self.W @ np.ones(m))
        if r_sp is not None:
            Rs = (np.asarray(r_sp, float) / Y_SCALE).reshape(-1)
            f_u = f_u + 2 * self.Su.T @ (self.Qy * (Yfs - Rs))
        a = -np.r_[f_u, self.w]
        b = [np.full(m * nu, -t.du_max), np.full(m * nu, -t.du_max),
             np.tile(self.u_lo - u_prev, m), np.tile(u_prev - self.u_hi, m)]
        for (name, o, sense, bnd, w) in self.soft:
            b.append(sense * (Yfs[o::ny] - bnd / Y_SCALE[o]))
        b.append(np.zeros(self.ns))
        b = np.concatenate(b)
        z, fval, _, _, lag, iact = quadprog.solve_qp(self.G, a, self.Cmat, b)
        dU, eps = z[:m * nu], z[m * nu:]
        Y = Yfs + self.Su @ dU
        u_traj = np.tile(u_prev, m) + self.L @ dU
        out = dict(du=dU[:nu].copy(), dU=dU, eps=eps, lag=lag, fval=float(fval), Ypred=(Y.reshape(p, ny) * Y_SCALE),
                   J_move=float(dU @ (np.tile(t.r_move, m) * dU)),
                   J_fan=float(t.q_fan * (u_traj[0::nu] - t.fan_target) @ self.W @ (u_traj[0::nu] - t.fan_target)),
                   J_heat=float(t.c_heat * np.ones(m) @ self.W @ u_traj[1::nu]),
                   J_soft_lin=float(self.w @ eps), J_soft_quad=float(self.rho @ eps ** 2))
        # per-soft-constraint summary: sum of multipliers over the horizon, number of active rows, first active j
        mult, nact, first = np.zeros(self.ns), np.zeros(self.ns, int), np.zeros(self.ns, int)
        names = [sd[0] for sd in self.soft]
        for si, name in enumerate(names):
            idx = np.where(self.lab_kind == name)[0]
            lam = lag[idx]
            mult[si], nact[si] = lam.sum(), (lam > 1e-9).sum()
            first[si] = (np.argmax(lam > 1e-9) + 1) if nact[si] else 0
        out.update(mult=mult, nact=nact, first=first)
        # input bounds active on the first move
        ub = {}
        for tag in ("u>=min", "u<=max"):
            idx = [i for i, l in enumerate(self.labels) if l[0] == tag and l[2] == 0]
            ub[tag] = [bool(lag[i] > 1e-9) for i in idx]
        out["u_at_min"], out["u_at_max"] = ub["u>=min"], ub["u<=max"]
        # controlling constraint for the fan: highest-priority soft constraint that is binding and held (slack ~ 0)
        ctrl = None
        for si, name in enumerate(names):
            if nact[si] > 0 and eps[si] < 1e-6 and name not in ("T>=4",):   # T>=4 is the heater's constraint
                ctrl = name; break
        out["fan_by"] = ARC_EQUIV.get(ctrl, ctrl)
        return out

qp_demo = DMCQP(); qp_demo.set_model(S6[:, :, :2].numpy())
print(f"QP size: {qp_demo.G.shape[0]} variables ({qp_demo.m * qp_demo.nu} moves + {qp_demo.ns} slacks), "
      f"{qp_demo.Cmat.shape[1]} inequality constraints")"""))

    # ------------------------------------------------------------------ 3b-2 LQR check
    C.append(md(r"""#### 3b-2 — Verification: unconstrained DMC with long horizons equals LQR

A known result: with no active constraints and $m=p\to\infty$, the first DMC move equals the infinite-horizon LQR move on the same model, in velocity form (state $[\Delta x;\,y-r]$, input $\Delta u$, cost $\sum (y-r)^TQ(y-r)+\Delta u^TR\Delta u$). This tests the whole QP path (`bigSu`, Hessian, gradient, `quadprog`) against an independent solution (Riccati equation).

The LQR needs a state-space model. Each non-zero channel of our FSR is exactly first order (3a), so it has an exact realisation: $a=S_2/S_1-1$, gain $g=S_n/(1-a^n)$. Test: set-point step of −50 ppm (CO₂) and +1 °C (T) from the nominal steady state, $Q=I$ (scaled), $R=0.01\,I$."""))

    C.append(code(r"""from scipy.linalg import solve_discrete_are

def first_order_realisation(S):            # S (n, ny, nu) -> A, B, Cm with one state per non-zero channel
    n, ny, nu = S.shape
    ch = [(o, j) for o in range(ny) for j in range(nu) if abs(S[-1, o, j]) > 1e-12]
    A = np.zeros((len(ch), len(ch))); B = np.zeros((len(ch), nu)); Cm = np.zeros((ny, len(ch)))
    for i, (o, j) in enumerate(ch):
        a = S[1, o, j] / S[0, o, j] - 1.0
        g = S[-1, o, j] / (1.0 - a ** n)
        A[i, i] = a; B[i, j] = (1.0 - a) * g; Cm[o, i] = 1.0
    return A, B, Cm, ch

Su_phys = S6[:, :, :2].numpy()
Su_sc = Su_phys / Y_SCALE[None, :, None]
A, B, Cm, ch = first_order_realisation(Su_sc)
# realisation reproduces the FSR?
x = np.zeros(len(ch)); real = []
for _ in range(NB):
    x = A @ x + B @ np.ones(2); real.append(Cm @ x)          # unit step in both inputs
real_err = np.abs(np.array(real) - Su_sc.sum(2)).max()
print("channels:", [("c" if o == 0 else "T") + "<-u" + str(j + 1) for o, j in ch], f"| realisation error {real_err:.1e}")

# LQR in velocity form
Qy, Ru = np.eye(2), 0.01 * np.eye(2)
nx = A.shape[0]
Ax = np.block([[A, np.zeros((nx, 2))], [Cm @ A, np.eye(2)]])
Bx = np.vstack([B, Cm @ B])
Qx = np.block([[np.zeros((nx, nx)), np.zeros((nx, 2))], [np.zeros((2, nx)), Qy]])
P = solve_discrete_are(Ax, Bx, Qx, Ru)
K = np.linalg.solve(Ru + Bx.T @ P @ Bx, Bx.T @ P @ Ax)
dr = np.array([-50.0, 1.0])                                 # set-point change, physical units
xi0 = np.r_[np.zeros(nx), -dr / Y_SCALE]
du_lqr = -K @ xi0

y0 = np.array([v.item() for v in plant_S.steady_state(torch.tensor(50.0), torch.tensor(0.0), torch.tensor(0.0))])
rows = []
for N in (5, 15, 40, 120, 300):
    tun = DMCTuning(p=N, m=N, r_move=(0.01, 0.01), q_fan=0.0, c_heat=0.0, du_max=1e6)
    qp = DMCQP(tun, soft=[], Qy=(1.0, 1.0), u_lo=(-1e6, -1e6), u_hi=(1e6, 1e6))
    S_ext = np.concatenate([Su_phys, np.repeat(Su_phys[-1:], max(0, N - NB), 0)])[:N]
    qp.set_model(S_ext)
    sol = qp.solve(np.tile(y0, (N, 1)), np.array([50.0, 0.0]), r_sp=np.tile(y0 + dr, (N, 1)))
    rows.append(dict(m_eq_p=N, du1_dmc=sol["du"][0], du2_dmc=sol["du"][1],
                     rel_diff=np.abs(sol["du"] - du_lqr).max() / np.abs(du_lqr).max()))
lqr_tab = pd.DataFrame(rows)
display(lqr_tab)
print(f"LQR first move: du1 = {du_lqr[0]:.6f} %, du2 = {du_lqr[1]:.6f} %")
ok = lqr_tab.rel_diff.iloc[-1] < 1e-6 and real_err < 1e-9
print(f"CHECK 3b-2 (DMC -> LQR as m = p grows; rel. diff {lqr_tab.rel_diff.iloc[-1]:.1e} at m=p=300): {'PASS' if ok else 'FAIL'}")"""))

    # ------------------------------------------------------------------ estimators
    C.append(md(r"""#### Feedback: three ways to close the loop

**(A) DMC bias** ([K2]): $\mathcal Y_{free}=\mathcal M\tilde Y(k)+\mathcal S^d\Delta d(k)+[I;\dots;I]\,e(k)$, $e(k)=y_{meas}(k)-y_0(k)$. Every model error is treated as a constant step on the output.

**(B) Kalman filter on the FSR state** ([K3] p. 19: $x(k+1)=Mx+S^u\Delta u+S^d\Delta d+K(y_m-Cx)$). The unmeasured disturbances are modelled *physically*: an extra CO₂ source $q_x$ (e.g. sick cows) and an extra heat loss $UA_x$ (e.g. an open door), both random walks, entering through their own step responses $S^w$ (the $q_x$, $UA_x$ columns identified above):
$\tilde Y(k+1)=M\tilde Y(k)+S^u\Delta u+S^d\Delta d+S^w\xi(k)$, $w(k+1)=w(k)+\xi(k)$, $y=\tilde Y_0+v$.
Steady-state gain from the Riccati equation; the disturbance estimate $\hat w=[\hat q_x,\widehat{UA}_x]$ is read from the filter's long-range prediction: the last row of $\tilde Y$ is the settled response to everything that happened, so $\hat w=(S^w_n)^{-1}(\tilde Y_{KF,n}-\tilde Y_{open,n})$, where $\tilde Y_{open}$ is the same model driven by the known inputs only. (A first version summed the one-step estimates $\hat\xi(k-1|k)$; that is not the filtered estimate of $w$, because later measurements also carry information about earlier steps. It under-estimated by 84–97 % and was replaced; control was unaffected, the estimate is only logged.) Noise covariance $R$ = sensor specification of [N] (15 ppm, 0.1 °C). $Q_\xi$ is a tuning choice: σ = 2·10⁻⁴ m³/s and 50 W/K per minute.

**(C) Extended Kalman filter on the PyTorch barn model**, state $[c, T, q_x, UA_x]$, Jacobians by autograd. The prediction model is re-identified **every sample** at the estimated operating point: the free response is the nonlinear model simulated over the horizon with $u(k-1)$ held, and $\mathcal S^u$ is its sensitivity $\partial y(k+j)/\partial u$ — a *virtual step test* on the digital twin: two small held-input steps ($\delta=10^{-3}$ %), simulated in one batch with the base trajectory. (A first version used forward-mode autograd for this; it gave the same numbers but took 25 min per Case IIB run, so it was replaced.)"""))

    C.append(code(r"""def shift_free(Ytil, p):
    # rows 1..p of M*Ytil (M = shift up, repeat last row) -> predictions y(k+1..k+p) with inputs held
    idx = torch.clamp(torch.arange(1, p + 1), max=Ytil.shape[0] - 1)
    return Ytil[idx]

class FeedbackBias:                       # (A) Kaisare DMC
    name = "DMC fixed model + bias"
    def __init__(self, S, y_init):
        self.S = S; self.Y = y_init.reshape(1, -1).repeat(S.shape[0], 1).clone(); self.w_hat = None
    def free(self, y_meas, dd, p):
        e = y_meas - self.Y[0]
        Yf = shift_free(self.Y, p) + torch.einsum("pyv,v->py", self.S[:p, :, 2:4], dd) + e
        return Yf, e
    def after_move(self, du, dd):
        self.Y = shift_free(self.Y, self.Y.shape[0]) + torch.einsum("nyv,v->ny", self.S, torch.cat([du, dd, torch.zeros(2)]))

class FeedbackKF(FeedbackBias):           # (B) Kalman filter on the FSR state
    name = "DMC fixed model + Kalman filter"
    def __init__(self, S, y_init, sig_xi=(2e-4, 50.0), R=(15.0 ** 2, 0.1 ** 2)):
        super().__init__(S, y_init)
        n, ny = S.shape[0], 2
        Mm = np.zeros((n * ny, n * ny))
        for i in range(n):
            src = min(i + 1, n - 1)
            Mm[i * ny:(i + 1) * ny, src * ny:(src + 1) * ny] = np.eye(ny)
        G = S[:, :, 4:6].reshape(n * ny, 2).numpy()
        Qxi = np.diag(np.square(sig_xi)); Rm = np.diag(R)
        Cc = np.zeros((ny, n * ny)); Cc[:, :ny] = np.eye(ny)
        P = G @ Qxi @ G.T
        for it in range(20000):                                   # Riccati iteration (a priori covariance)
            Sinv = np.linalg.inv(Cc @ P @ Cc.T + Rm)
            Pn = Mm @ (P - P @ Cc.T @ Sinv @ Cc @ P) @ Mm.T + G @ Qxi @ G.T
            if np.abs(Pn - P).max() < 1e-10 * np.abs(P).max():
                P = Pn; break
            P = Pn
        Sinv = np.linalg.inv(Cc @ P @ Cc.T + Rm)
        self.Lk = torch.tensor(P @ Cc.T @ Sinv)                 # posterior gain on Ytil
        self.SnW = S[-1, :, 4:6]                                 # settled gains of q_x, UA_x
        self.Yopen = self.Y.clone()                              # same model, known inputs only
        self.w_hat = torch.zeros(2); self.riccati_iters = it
    def free(self, y_meas, dd, p):
        e = y_meas - self.Y[0]
        self.Y = self.Y + (self.Lk @ e).reshape(self.Y.shape)
        self.w_hat = torch.linalg.solve(self.SnW, self.Y[-1] - self.Yopen[-1])
        Yf = shift_free(self.Y, p) + torch.einsum("pyv,v->py", self.S[:p, :, 2:4], dd)
        return Yf, e
    def after_move(self, du, dd):
        dv = torch.cat([du, dd, torch.zeros(2)])
        self.Y = shift_free(self.Y, self.Y.shape[0]) + torch.einsum("nyv,v->ny", self.S, dv)
        self.Yopen = shift_free(self.Yopen, self.Yopen.shape[0]) + torch.einsum("nyv,v->ny", self.S, dv)

class FeedbackEKF:                        # (C) EKF on the physical model, re-identified prediction model
    name = "DMC re-identified model + EKF"
    def __init__(self, params, x0, u0, sig_xi=(2e-4, 50.0), sig_x=(2.0, 0.02), R=(15.0 ** 2, 0.1 ** 2), nsub=3):
        self.model = BarnPlant(replace(params, tau_act=0.0))   # the controller's model: no actuator lag
        self.N = params.N_cows; self.nsub = nsub
        self.x = torch.tensor([x0[0], x0[1], 0.0, 0.0])
        self.P = torch.diag(torch.tensor([25.0, 0.01, 1e-6, 1e4]))
        self.Q = torch.diag(torch.tensor([sig_x[0] ** 2, sig_x[1] ** 2, sig_xi[0] ** 2, sig_xi[1] ** 2]))
        self.R = torch.diag(torch.tensor(R)); self.u_prev = torch.as_tensor(u0, dtype=torch.float64)
        self.w_hat = self.x[2:]
    def _rk4(self, x2, u, d):                # one 60 s step of [c, T], u not clipped (for clean derivatives)
        h = DMC_H / self.nsub
        x = torch.cat([x2, u], -1)
        for _ in range(self.nsub):
            k1 = self.model.f(x, u, d); k2 = self.model.f(x + 0.5 * h * k1, u, d)
            k3 = self.model.f(x + 0.5 * h * k2, u, d); k4 = self.model.f(x + h * k3, u, d)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x[..., :2]
    def _f(self, xe, u, Tout):
        d = torch.stack([torch.as_tensor(Tout, dtype=torch.float64), torch.tensor(self.N, dtype=torch.float64), xe[2], xe[3]])
        return torch.cat([self._rk4(xe[:2], u, d), xe[2:]])
    def free(self, y_meas, Tout, p):
        # measurement update
        Hm = torch.zeros(2, 4); Hm[0, 0] = Hm[1, 1] = 1.0
        e = y_meas - self.x[:2]
        Sm = Hm @ self.P @ Hm.T + self.R
        Kg = self.P @ Hm.T @ torch.linalg.inv(Sm)
        self.x = self.x + Kg @ e
        self.P = (torch.eye(4) - Kg @ Hm) @ self.P
        self.w_hat = self.x[2:].clone(); self.Tout = Tout
        # re-identification: virtual step test on the model = base trajectory + two small held-input steps (one batch)
        d = torch.stack([torch.tensor(float(Tout)), torch.tensor(self.N, dtype=torch.float64), self.x[2], self.x[3]])
        delta = 1e-3
        U = self.u_prev.repeat(3, 1); U[1, 0] += delta; U[2, 1] += delta
        x2, D, ys = self.x[:2].repeat(3, 1), d.repeat(3, 1), []
        for _ in range(p):
            x2 = self._rk4(x2, U, D); ys.append(x2)
        Y = torch.stack(ys)                                                  # (p, 3, 2)
        Yf = Y[:, 0]
        self.S_now = torch.stack([(Y[:, 1] - Y[:, 0]) / delta, (Y[:, 2] - Y[:, 0]) / delta], -1)   # (p, ny, nu)
        return Yf, e
    def after_move(self, u_new, Tout):
        F = torch.autograd.functional.jacobian(lambda xe: self._f(xe, u_new, Tout), self.x)
        self.x = self._f(self.x, u_new, Tout)
        self.P = F @ self.P @ F.T + self.Q
        self.u_prev = u_new.clone()
print("feedback schemes defined")"""))

    # ------------------------------------------------------------------ simulator
    C.append(code(r"""def scenario_IIB(t):
    return T_out_profile(t), 80.0, 0.0, 0.0

def scenario_hidden(t):
    # unmeasured disturbances at constant T_out = 0 C: +0.001 m3/s CO2 (= 20 extra cows) at 1 h, +1500 W/K at 3 h
    return 0.0, 80.0, (1e-3 if t >= 3600 else 0.0), (1500.0 if t >= 3 * 3600 else 0.0)

def qp_S_of(qp, fb, kind):
    return (fb.S_now.detach().numpy().copy() if kind == "ekf" else None)

def run_dmc(params, kind, scenario=scenario_IIB, t_end=T_END, sigma_c=0.0, sigma_T=0.0, seed=11, tun=TUN,
            S=None, u_init=(50.0, 0.0), record=False):
    # record=True also returns a trace: every QP input and result, for explanations and what-if re-solves (Step 4)
    trace = []
    S = S6 if S is None else S                                       # step-response model for kinds 'bias' and 'kf'
    plant = BarnPlant(params)
    gen = torch.Generator().manual_seed(seed)
    dt_sim, every = 20.0, int(DMC_H / 20.0)
    Tout0, N0, _, _ = scenario(0.0)
    c0, T0 = plant.steady_state(torch.tensor(u_init[0]), torch.tensor(u_init[1]), torch.tensor(Tout0))
    x = torch.tensor([[c0.item(), T0.item(), u_init[0], u_init[1]]])
    u = torch.tensor([float(u_init[0]), float(u_init[1])])
    qp = DMCQP(tun)
    if kind == "bias":
        fb = FeedbackBias(S, torch.stack([c0, T0])); qp.set_model(S[:, :, :2].numpy())
    elif kind == "kf":
        fb = FeedbackKF(S, torch.stack([c0, T0])); qp.set_model(S[:, :, :2].numpy())
    else:
        fb = FeedbackEKF(params, (c0.item(), T0.item()), u)
    d_prev = torch.tensor([Tout0, N0])
    sim_log, dmc_log = [], []
    n = int(t_end / dt_sim)
    for k in range(n):
        t = k * dt_sim
        Tout, Nc, qx, UAx = scenario(t)
        if k % every == 0:                                         # ---- DMC sample
            y = plant.measure(x, gen, sigma_c, sigma_T)[0]
            d_now = torch.tensor([Tout, Nc]); dd = d_now - d_prev
            t0 = time.perf_counter()
            if kind == "ekf":
                Yf, e = fb.free(y, Tout, tun.p); qp.set_model(fb.S_now.detach().numpy())
            else:
                Yf, e = fb.free(y, dd, tun.p)
            sol = qp.solve(Yf.detach().numpy(), u.numpy())
            if record:
                trace.append(dict(t=t, Tout=Tout, Tout_prev=d_prev[0].item(), N=Nc, y_meas=y.numpy().copy(),
                                  u_prev=u.numpy().copy(), Yf=Yf.detach().numpy().copy(), S=qp_S_of(qp, fb, kind),
                                  xhat=(fb.x.detach().numpy().copy() if kind == "ekf" else None),
                                  w_hat=(fb.w_hat.detach().numpy().copy() if fb.w_hat is not None else None),
                                  sol={k_: sol[k_] for k_ in ("du", "eps", "mult", "nact", "first", "fval", "Ypred",
                                                              "u_at_max", "u_at_min", "fan_by")},
                                  true_w=(qx, UAx)))
            du = torch.tensor(sol["du"])
            u = (u + du).clamp(0.0, 100.0)
            if kind == "ekf":
                fb.after_move(u, Tout)
            else:
                fb.after_move(du, dd)
            d_prev = d_now
            w_hat = fb.w_hat.detach().numpy() if fb.w_hat is not None else (np.nan, np.nan)
            dmc_log.append(dict(t=t, T_out=Tout, c=x[0, 0].item(), T=x[0, 1].item(), c_meas=y[0].item(), T_meas=y[1].item(),
                                e_c=e[0].item(), e_T=e[1].item(), u1=u[0].item(), u2=u[1].item(),
                                du1=sol["du"][0], du2=sol["du"][1], qx_true=qx, UAx_true=UAx,
                                qx_hat=float(w_hat[0]), UAx_hat=float(w_hat[1]),
                                c_pred1=sol["Ypred"][0, 0], T_pred1=sol["Ypred"][0, 1],
                                c_pred_max=sol["Ypred"][:, 0].max(), T_pred_min=sol["Ypred"][:, 1].min(),
                                fan_by=sol["fan_by"], u1_at_max=sol["u_at_max"][0], u1_at_min=sol["u_at_min"][0],
                                u2_at_max=sol["u_at_max"][1], u2_at_min=sol["u_at_min"][1],
                                J_move=sol["J_move"], J_fan=sol["J_fan"], J_heat=sol["J_heat"],
                                J_soft_lin=sol["J_soft_lin"], J_soft_quad=sol["J_soft_quad"],
                                solve_ms=1e3 * (time.perf_counter() - t0),
                                **{f"eps[{s}]": sol["eps"][i] * Y_SCALE[SOFT[i][1]] for i, s in enumerate(SOFT_NAMES)},
                                **{f"lam[{s}]": sol["mult"][i] for i, s in enumerate(SOFT_NAMES)},
                                **{f"first_j[{s}]": sol["first"][i] for i, s in enumerate(SOFT_NAMES)}))
        ua = (x[0, 2].item(), x[0, 3].item()) if params.tau_act > 0 else (u[0].item(), u[1].item())
        sim_log.append((t, Tout, x[0, 0].item(), x[0, 1].item(), u[0].item(), u[1].item(), ua[0], ua[1]))
        x = plant.step(x, u.reshape(1, 2), torch.tensor([[Tout, Nc, qx, UAx]]), dt_sim, h_max=2.0)
    sim = pd.DataFrame(sim_log, columns=["t", "T_out", "c", "T", "u1_cmd", "u2_cmd", "u1_act", "u2_act"])
    return (sim, pd.DataFrame(dmc_log), trace) if record else (sim, pd.DataFrame(dmc_log))

t0 = time.perf_counter()
_sim, _log = run_dmc(SKOG_IIB, "bias", t_end=1800.0)
print(f"smoke test (30 min, bias DMC): {time.perf_counter()-t0:.1f} s, mean QP solve {_log.solve_ms.mean():.1f} ms, "
      f"final c = {_sim.c.iloc[-1]:.1f} ppm, T = {_sim['T'].iloc[-1]:.2f} C, u = ({_sim.u1_cmd.iloc[-1]:.1f}, {_sim.u2_cmd.iloc[-1]:.1f}) %")"""))

    # ------------------------------------------------------------------ 3b-1 check vs Table 3
    C.append(md(r"""#### Check 3b-1 — Does the DMC implement the same operating policy as [S]?

Same test as 2A, noise-free [S] conditions: at the end of each $T_{out}$ level, compare $(T, c, u_1, u_2)$ with [S] Table 3 (settled levels) and compare the **controlling constraint read from the QP's Lagrange multipliers** (highest-priority soft constraint that is binding and held) with the active loop implied by Table 3. If they agree, the multipliers identify *why* the fan is where it is — the core of the explanation layer."""))

    C.append(code(r"""def end_of_level_check(sim, log, label):
    rows = []
    for i, lev in enumerate(TOUT_LEVELS):
        t_end_lev = min((i + 1) * T_STEP, T_END) - 20.0
        if t_end_lev - i * T_STEP < 3000:
            continue
        r_end = sim.loc[(sim.t - t_end_lev).abs().idxmin()]
        r_10m = sim.loc[(sim.t - (t_end_lev - 600)).abs().idxmin()]
        lg = log.loc[log.t[log.t <= t_end_lev].idxmax()]
        settled = abs(r_end["T"] - r_10m["T"]) < 0.05 and abs(r_end["c"] - r_10m["c"]) < 5.0
        pub = table3_idx.loc[float(lev)]
        rows.append(dict(level=i, T_out=lev, T=r_end["T"], T_pub=pub.T_pub, c=r_end["c"], c_pub=pub.c_pub,
                         u1=r_end.u1_cmd, u1_pub=pub.u1, u2=r_end.u2_cmd, u2_pub=pub.u2,
                         fan_by=lg.fan_by, expected=EXPECTED_WINNER[float(lev)], settled=settled))
    df = pd.DataFrame(rows)
    df["values_ok"] = ((df["T"] - df.T_pub).abs() <= 0.2) & ((df.c - df.c_pub).abs() <= 20) & \
                      ((df.u1 - df.u1_pub).abs() <= 1.0) & ((df.u2 - df.u2_pub).abs() <= 2.0)
    df["active_ok"] = df.fan_by == df.expected
    s = df[df.settled]
    print(f"{label}: settled {len(s)}/{len(df)}, values OK on settled {s.values_ok.sum()}/{len(s)}, "
          f"controlling constraint = Table 3 at {df.active_ok.sum()}/{len(df)} levels")
    return df

RUNS = {}
RUN_TIME = {}
for kind in ("bias", "kf", "ekf"):
    t0 = time.perf_counter()
    RUNS[("S", kind)] = run_dmc(SKOG_IIB, kind)
    RUN_TIME[kind] = time.perf_counter() - t0
    print(f"  {kind}: simulated in {RUN_TIME[kind]:.0f} s")
chk3b1 = {kind: end_of_level_check(*RUNS[("S", kind)], kind) for kind in ("bias", "kf", "ekf")}
display(chk3b1["ekf"].round(2))"""))

    C.append(code(r"""summ = pd.DataFrame({k: dict(settled=int(v.settled.sum()), values_ok_settled=int(v[v.settled].values_ok.sum()),
                            active_ok=int(v.active_ok.sum()), levels=len(v)) for k, v in chk3b1.items()}).T
display(summ)
ok = all((v[v.settled].values_ok.all() and v.active_ok.all()) for v in chk3b1.values())
print("CHECK 3b-1:", "PASS" if ok else "SEE TABLES (mismatches listed below)")
for k, v in chk3b1.items():
    bad = v[(v.settled & ~v.values_ok) | ~v.active_ok]
    if len(bad):
        print(f"--- {k}: mismatches"); display(bad.round(2))"""))

    # ------------------------------------------------------------------ diagnosis of A in deep cold
    C.append(md(r"""#### Diagnosis — why plain DMC (A) fails in deep cold

**Hypothesis:** in deep cold the true fan gains are 4–26× the gains of the fixed model (3a). The DMC bias correction feeds the full model error back every sample, so each fan move overshoots and the loop oscillates. The Kalman filter (B) feeds back a filtered estimate, so B tolerates the same wrong model.

**Test 1:** look at the fan and CO₂ in the deep-cold part of the noise-free Case IIB runs.
**Test 2 (isolates the cause):** run A at a constant −30 °C twice: once with the nominal model, and once with a model identified by step tests *at the −30 °C operating point* (fan 12.3 %, heater 100 %). If the gain mismatch is the cause, the second run must be smooth."""))

    C.append(code(r"""def fan_activity(log, t0=0.0, t1=1e9):
    w = log[(log.t >= t0) & (log.t < t1)]
    du = w.du1.values
    rev = int(((du[1:] * du[:-1]) < 0).sum() if len(du) > 1 else 0)
    big = du[np.abs(du) > 1.0]
    big_rev = int((big[1:] * big[:-1] < 0).sum()) if len(big) > 1 else 0
    hours = (w.t.iloc[-1] - w.t.iloc[0] + DMC_H) / 3600
    return dict(fan_travel_pct_per_h=np.abs(du).sum() / hours, big_reversals_per_h=big_rev / hours,
                time_fan_at_0_pct=100 * (w.u1 <= 1e-6).mean(), std_u1=w.u1.std())

t0w, t1w = 3 * T_STEP, 10 * T_STEP                     # T_out = -10 ... -40 ... -10 C
fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
rows = []
for kind, lab in [("bias", "A: fixed model + bias"), ("kf", "B: fixed model + Kalman"), ("ekf", "C: re-identified + EKF")]:
    sim, log = RUNS[("S", kind)]
    w = sim[(sim.t >= t0w) & (sim.t < t1w)]
    ax[0].plot(w.t / 3600, w.u1_cmd, lw=1, label=lab); ax[1].plot(w.t / 3600, w.c, lw=1); ax[2].plot(w.t / 3600, w["T"], lw=1)
    rows.append(dict(controller=lab, **fan_activity(log, t0w, t1w)))
ax[0].set_ylabel("fan u$_1$ [%]"); ax[1].set_ylabel("CO$_2$ [ppm]"); ax[2].set_ylabel("T [°C]"); ax[2].set_xlabel("time [h]")
ax[1].axhline(1000, ls="--", c="grey", lw=0.8); ax[1].axhline(3000, ls=":", c="red", lw=0.8); ax[2].axhline(0, ls=":", c="red", lw=0.8)
for i in range(3, 10):
    ax[0].text((i + 0.05) * T_STEP / 3600, 102, f"{TOUT_LEVELS[i]:g} °C", fontsize=8)
ax[0].legend(loc="lower left", fontsize=8); fig.suptitle("Deep-cold part of Case IIB, noise-free"); fig.tight_layout(); plt.show()
diag1 = pd.DataFrame(rows).set_index("controller")
display(diag1.round(2))"""))

    C.append(code(r"""def scenario_cold(t):
    return -30.0, 80.0, 0.0, 0.0

V_COLD = dict(u1=12.3, u2=100.0, T_out=-30.0, N=80.0, q_x=0.0, UA_x=0.0)
S_cold, _, _ = fsr_by_step_tests(plant_S, v0=V_COLD, dv=[1.0, -10.0, 1.0, 1.0, 1e-4, 100.0])
print("model gains at -30 C / nominal model gains (c<-u1, T<-u1, T<-u2):",
      np.round([S_cold[-1, 0, 0].item() / S6[-1, 0, 0].item(), S_cold[-1, 1, 0].item() / S6[-1, 1, 0].item(),
                S_cold[-1, 1, 1].item() / S6[-1, 1, 1].item()], 2))
rows, cold = [], {}
for lab, Sm in [("A, nominal model", S6), ("A, model identified at -30 C", S_cold)]:
    sim, log = run_dmc(SKOG_IIB, "bias", scenario=scenario_cold, t_end=4 * 3600, S=Sm, u_init=(12.3, 100.0))
    cold[lab] = (sim, log)
    rows.append(dict(run=lab, **fan_activity(log, 3600, 4 * 3600), T_end=sim["T"].iloc[-1], c_end=sim.c.iloc[-1]))
diag2 = pd.DataFrame(rows).set_index("run")
display(diag2.round(2))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
for lab, (sim, log) in cold.items():
    ax[0].plot(sim.t / 3600, sim.u1_cmd, lw=1, label=lab); ax[1].plot(sim.t / 3600, sim.c, lw=1)
ax[0].set_ylabel("fan u$_1$ [%]"); ax[1].set_ylabel("CO$_2$ [ppm]"); ax[0].legend(fontsize=8)
for a in ax: a.set_xlabel("time [h]")
fig.suptitle("Plain DMC (A) at constant -30 °C, starting at the Table 3 point"); fig.tight_layout(); plt.show()
osc_nom = diag2.iloc[0].big_reversals_per_h; osc_cold = diag2.iloc[1].big_reversals_per_h
print(f"DIAGNOSIS: large fan reversals per hour, nominal model {osc_nom:.1f} vs local model {osc_cold:.1f} -> "
      f"{'gain mismatch CONFIRMED as the cause' if osc_nom > 5 and osc_cold < 1 else 'hypothesis NOT confirmed, see table'}")"""))

    # ------------------------------------------------------------------ imperfections
    C.append(md(r"""#### Case IIB with the [N] imperfections — ARC vs the three DMCs

Same conditions as 2B: measurement noise 15 ppm / 0.1 °C (seed 11) and a 20 s actuator lag that none of the DMC models knows about. Metrics as [N] Table 8, plus fan **travel** (sum of |Δu₁| of the command, a wear indicator)."""))

    C.append(code(r"""for kind in ("bias", "kf", "ekf"):
    t0 = time.perf_counter()
    RUNS[("N", kind)] = run_dmc(N_IIB, kind, sigma_c=15.0, sigma_T=0.1, seed=11)
    print(f"  {kind}: {time.perf_counter()-t0:.0f} s")

def travel(sim):
    return dict(fan_travel_pct=np.abs(np.diff(sim.u1_cmd)).sum(), heater_travel_pct=np.abs(np.diff(sim.u2_cmd)).sum())

LAB = {"bias": "DMC A: fixed + bias", "kf": "DMC B: fixed + Kalman", "ekf": "DMC C: re-identified + EKF"}
cmp = {"[N] Table 8, ARC": pub_A, "ARC (ours, Step 2B)": {**metrics(sim_N, N_IIB), **travel(sim_N)}}
for kind in ("bias", "kf", "ekf"):
    sim, log = RUNS[("N", kind)]
    cmp[LAB[kind]] = {**metrics(sim, N_IIB, dt=20.0), **travel(sim)}
cmp3b = pd.DataFrame(cmp)
display(cmp3b.round(2))"""))

    C.append(code(r"""fig, ax = plt.subplots(5, 1, figsize=(11, 12), sharex=True)
th = sim_N.t / 3600
ax[0].plot(th, sim_N.T_out, c="k", lw=1); ax[0].set_ylabel("T$_{out}$ [°C]")
ax[1].plot(th, sim_N.c, lw=0.8, c="grey", label="ARC")
ax[2].plot(th, sim_N["T"], lw=0.8, c="grey"); ax[3].plot(th, sim_N.u1_cmd, lw=0.5, c="grey"); ax[4].plot(th, sim_N.u2_cmd, lw=0.5, c="grey")
for kind in ("bias", "kf", "ekf"):
    sim, _ = RUNS[("N", kind)]
    t = sim.t / 3600
    ax[1].plot(t, sim.c, lw=1, label=LAB[kind]); ax[2].plot(t, sim["T"], lw=1); ax[3].plot(t, sim.u1_cmd, lw=0.8); ax[4].plot(t, sim.u2_cmd, lw=0.8)
ax[1].axhline(1000, ls="--", c="grey", lw=0.8); ax[1].axhline(3000, ls=":", c="red", lw=0.8); ax[2].axhline(0, ls=":", c="red", lw=0.8)
ax[1].set_ylabel("CO$_2$ [ppm]"); ax[2].set_ylabel("T [°C]"); ax[3].set_ylabel("fan u$_1$ [%]"); ax[4].set_ylabel("heater u$_2$ [%]")
ax[4].set_xlabel("time [h]"); ax[1].legend(fontsize=8, loc="upper left")
fig.suptitle("Case IIB with [N] imperfections: ARC vs DMC A/B/C"); fig.tight_layout(); plt.show()"""))

    # ------------------------------------------------------------------ hidden disturbances
    C.append(md(r"""#### 3b-3 — Hidden disturbances: do the estimators find them?

$T_{out}=0$ °C for 5 h. At 1 h an unmeasured extra CO₂ source $q_x=0.001$ m³/s appears (= 20 cows' worth of CO₂, e.g. sick animals); at 3 h an unmeasured extra heat loss $UA_x=1500$ W/K (e.g. a door left open). Neither is measured or known to the controllers.

**Check 3b-3 (fixed in advance):** noise-free, ideal actuators; the mean estimate over the last 30 min before the next event must be within **10 %** of the true value, for both B and C. A (bias) has no disturbance estimate by design: it only knows the output offsets $e$."""))

    C.append(code(r"""HID = {kind: run_dmc(SKOG_IIB, kind, scenario=scenario_hidden, t_end=5 * 3600) for kind in ("bias", "kf", "ekf")}
rows = []
for kind in ("kf", "ekf"):
    log = HID[kind][1]
    w1 = log[(log.t >= 2.5 * 3600) & (log.t < 3 * 3600)]
    w2 = log[(log.t >= 4.5 * 3600) & (log.t < 5 * 3600)]
    rows.append(dict(controller=LAB[kind], qx_hat_at_3h=w1.qx_hat.mean(), qx_err_pct=100 * (w1.qx_hat.mean() / 1e-3 - 1),
                     qx_hat_at_5h=w2.qx_hat.mean(), qx_err5_pct=100 * (w2.qx_hat.mean() / 1e-3 - 1),
                     UAx_hat_at_5h=w2.UAx_hat.mean(), UAx_err_pct=100 * (w2.UAx_hat.mean() / 1500 - 1)))
est = pd.DataFrame(rows).set_index("controller")
display(est.round(4))
logA = HID["bias"][1]
print(f"A (bias) at 5 h only knows output offsets: e_c = {logA.e_c.iloc[-1]:.1f} ppm, e_T = {logA.e_T.iloc[-1]:.3f} C")
ok = (est[["qx_err_pct", "qx_err5_pct", "UAx_err_pct"]].abs() <= 10).all().all()
print("CHECK 3b-3 (B and C estimate both hidden disturbances within 10 %):", "PASS" if ok else "FAIL")

# the same scenario with noise and actuator lag, for the plot
HIDN = {kind: run_dmc(N_IIB, kind, scenario=scenario_hidden, t_end=5 * 3600, sigma_c=15.0, sigma_T=0.1, seed=11)
        for kind in ("bias", "kf", "ekf")}
fig, ax = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
for kind in ("bias", "kf", "ekf"):
    sim, log = HIDN[kind]; t = sim.t / 3600; tl = log.t / 3600
    ax[0, 0].plot(t, sim.c, lw=0.9, label=LAB[kind]); ax[1, 0].plot(t, sim["T"], lw=0.9); ax[2, 0].plot(t, sim.u1_cmd, lw=0.8)
    if kind != "bias":
        ax[0, 1].plot(tl, log.qx_hat * 1e3, lw=1, label=LAB[kind]); ax[1, 1].plot(tl, log.UAx_hat, lw=1)
    ax[2, 1].plot(t, sim.u2_cmd, lw=0.8)
tt = np.linspace(0, 5, 501)
ax[0, 1].plot(tt, np.where(tt >= 1, 1.0, 0.0), "k--", lw=1, label="true"); ax[1, 1].plot(tt, np.where(tt >= 3, 1500, 0), "k--", lw=1)
ax[0, 0].axhline(1000, ls="--", c="grey", lw=0.8)
ax[0, 0].set_ylabel("CO$_2$ [ppm]"); ax[1, 0].set_ylabel("T [°C]"); ax[2, 0].set_ylabel("fan u$_1$ [%]")
ax[0, 1].set_ylabel("$\\hat q_x$ [10$^{-3}$ m$^3$/s]"); ax[1, 1].set_ylabel("$\\widehat{UA}_x$ [W/K]"); ax[2, 1].set_ylabel("heater u$_2$ [%]")
ax[0, 0].legend(fontsize=8); ax[0, 1].legend(fontsize=8)
for a in ax[2]: a.set_xlabel("time [h]")
fig.suptitle("Hidden CO$_2$ source at 1 h, hidden heat loss at 3 h (with noise and actuator lag)"); fig.tight_layout(); plt.show()"""))

    C.append(md('#### Step 3b — results\n\n| Check | A: fixed + bias | B: fixed + Kalman | C: re-identified + EKF |\n|---|---|---|---|\n| 3b-0 model (2 h, 6 inputs) vs exact solution | **PASS** (shared model) | ← | ← |\n| 3b-2 unconstrained DMC → LQR (rel. diff 6e-14 at m=p=300) | **PASS** (shared QP) | ← | ← |\n| 3b-1 settled values = [S] Table 3 | 13/14 | **14/14** | **14/14** |\n| 3b-1 controlling constraint from the multipliers = Table 3 | 15/18 | **18/18** | **18/18** |\n| 3b-3 hidden CO₂ source estimated within 10 % | no estimate (only offsets) | −10.5 % ✗ | **0.0 %** |\n| 3b-3 hidden heat loss estimated within 10 % | no estimate | −30 % ✗ | **0.0 %** |\n\n**1. Plain DMC with a fixed model (A) limit-cycles in deep cold, and the cause is the model gain.** At a constant −30 °C, the same controller with the nominal model makes 59.7 large fan reversals per hour (fan at 0 % half of the time). With a model identified at −30 °C it makes none and settles exactly on Table 3 (2487 ppm, 0.00 °C). The true gains there are 15×, 11× and 2.6× the nominal ones.\n\n**2. The Kalman filter (B) stabilises the fixed model between steps, but not at the steps.** When $T_{out}$ changes, the wrong gains give large excursions (T down to −14.5 °C at the −40 °C step, noise-free). Its disturbance estimates are biased by the same linear model: for the heat loss, ≥12 % of the error follows from linearity alone (the gain $\\partial T/\\partial UA_x$ at $UA_x=0$ is 1/0.88 of the secant gain at 1500 W/K), the rest from the fan having moved away from the identification point. The 10 % threshold was set before the run and is not changed: **B fails 3b-3**. (A first version of B\'s estimate was also wrong for a separate reason, a coding error, and was fixed, see the markdown above.)\n\n**3. Re-identifying the model every sample (C) fixes both.** It is the only DMC that passes every check; its hidden-disturbance estimates are exact (noise-free).\n\n**4. Case IIB with [N] imperfections (noise, 20 s actuator lag; one noise realisation, seed 11):**\n\n| | ARC | A | B | C |\n|---|---|---|---|---|\n| T_min [°C] | −6.10 | −10.70 | −13.52 | −7.45 |\n| time T < 0 [h] | 3.56 | 3.74 | 3.56 | 3.28 |\n| time c > 1000 [h] | 7.49 | 7.06 | 7.29 | 7.23 |\n| time c > 3000 [h] | 0.00 | 0.47 | 0.39 | 0.12 |\n| heater [kWh] | 419 | 412 | 408 | 419 |\n| fan travel [%] | 21 940 | 8 634 | 3 611 | 2 506 |\n\nA fixed-model DMC is **worse** than Skogestad\'s ARC on this barn, with or without a Kalman filter. The re-identified DMC is roughly on par: better on time below 0 °C and above 1000 ppm, worse on the coldest moment (−7.45 vs −6.10 °C) and 0.12 h above 3000 ppm. **Correction (fan wear):** the travel row sums the *commanded* moves, and ARC commands every 2 s against DMC\'s 60 s, so it compares sampling rates rather than controllers. On the actual fan position after the 20 s lag (seed 11, `fan_travel_check.py`): ARC [S] 1 593 %, ARC [N] 3 486 %, C 2 359 %. Fan reversals > 1 % (60 s grid): 2, 74 and **266**. So C is *not* gentler on the fan: it moves it more than ARC [S] and reverses it far more often. Step 4 finds the cause. Single noise realisation: differences of a few tenths of an hour are not yet significant.\n\n**For the explanation layer:** in B and C, the soft constraint that carries the multiplier identifies *why* the fan sits where it does, at 18/18 levels, the same answer as Skogestad\'s selector logic. C additionally explains hidden causes in physical units ("extra CO₂ source ≈ 0.001 m³/s"). A can only say "the model was off by 119 ppm".\n\n**Assumptions / choices:** priority weights (×10 per level), heater cost placed between the T ≥ 4 and T ≥ 5 penalties, $p=60$, $m=5$, move limit 25 %/min, Kalman noise $Q_\\xi$ (tuning), EKF model without actuator lag. Re-identification uses small-step finite differences on the model (δ = 0.001 %), not autograd, for speed.'))
    return C
