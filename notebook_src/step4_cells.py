"""Step 4 cells: explanation records, what-if re-solves, template explainer (ground truth). Controller: DMC C."""
from nbformat.v4 import new_markdown_cell as md, new_code_cell as code


SUMMARY4 = r"""### Step 4 — summary

**Checks (fixed before running):** 4-1 reproducibility **PASS** (re-solved move and rebuilt free response match to 0.0); 4-2 multipliers = sensitivity of the optimal cost **PASS** (40 binding limits, max rel. error 1.8e-7); 4-3 removing a binding limit always lowers the optimal cost **PASS** (1835 removals).

**Dataset:** 736 explanation records (541 events out of 1234 DMC samples in Case IIB, 195 in the hidden-disturbance scenario), each with the structured facts, the what-if effects, the fact set used for scoring and the template explanation: `results/explanations_C.jsonl`.

**Finding 1: the first move is often not what the MPC "decided".** The first version attributed causes on the first move only. At −40 °C it claimed that removing the CO₂ ≤ 1000 limit would raise the fan by 25 %, which is physically wrong. Solving both versions showed the two plans end at the same place (fan 35.7 → 0 % in 5 min, same predicted T and CO₂); only the *order* of the five moves differs (−16, +25, +5, −25, −25 vs +25, −11, −25, −4, −21). When the limits cannot be met, each soft constraint is penalised on its worst point over the horizon, the move penalty is small ($r=10^{-4}$), and many move orders cost almost the same. Attributing on where the plan takes the input (end of the control horizon) is robust: 175 of 736 records name a different cause under the two methods.

**Finding 2: this degeneracy is why C reverses the fan so often** (266 reversals > 1 % vs 2 for ARC [S]). 60 of 541 Case IIB records have a zig-zag fan plan (moves ≥ 5 % in both directions), concentrated at −40 °C (28 of 63) and −10 °C (26 of 118). The explanation layer exposed a controller-design defect. A fix would be larger move suppression or a per-step slack; it is **not applied** here because the controller is frozen for the article, and the explanations now say when the first move is not well determined.

**What drives the fan plan (Case IIB):** CO₂ ≤ 1000 from −30 to −5 °C (326 events), the freeze limit at −40 °C (35), overheating at 15 °C (39), T ≥ 5 at −2.5 °C (45), feedforward on $T_{out}$ steps (4) and the hidden-disturbance estimate (11 in total, both scenarios). 65 records are labelled "feedback on the latest measurement": no single cause explains at least half the planned change. These match the selector logic of Skogestad's ARC at each level, which is what Step 3b's check 3b-1 found from the multipliers alone.

**Choices that affect the labels:** a cause is primary if removing it changes the plan end by ≥ 0.5 % and by at least half the planned change; "zig-zag" means planned moves of ≥ 5 % in both directions; events are moves ≥ 1 % (fan) or ≥ 2 % (heater), a change in binding limits, or a $T_{out}$ step. One noise realisation (seed 11).

**Next (Step 5):** generate many such scenarios, train the LoRA agent on (facts → explanation), and score its explanations against the fact sets and the what-if effects (faithfulness)."""


def cells():
    C = []
    C.append(md(r"""---
## Step 4 — Why did the MPC move the fan? Explanation records and what-if re-solves

Controller: **DMC C** (re-identified model + EKF), chosen for the article; its colder dip at −40 °C is kept and reported.

For every DMC sample we keep the full QP input (free response $\mathcal Y_{free}$, step-response matrix $\mathcal S^u$, previous input) and its solution (moves, slacks, Lagrange multipliers). From these:

1. **Explanation record** (structured facts): the move; which soft limits bind, held or relaxed, how far ahead, with what multiplier; what the plant would do *without* the move; hidden-disturbance estimates; saturated actuators; and a **model-gain ratio** (local gain ÷ gain of the nominal textbook model).
2. **What-if re-solves** (counterfactuals): the same QP solved again with one cause removed — each binding limit in turn, the hidden-disturbance estimate set to zero, the latest $T_{out}$ change undone. *Effect of a cause* = where the plan takes the input (end of the control horizon) minus where it would take it without that cause; the effect on the first move is logged too. A cause is named only if removing it changes the plan. (A first version used the first move only. It named physically wrong causes: see the summary.) This is what will make LLM explanations checkable later (faithfulness).
3. **Template explainer**: deterministic sentences built only from 1 and 2. They are the ground truth for the LoRA agent in Step 5.

**Checks** (fixed before running):
- **4-1 reproducibility:** re-solving a recorded QP reproduces the recorded move (|Δ| < 1e-9 %), and the free response rebuilt from the recorded estimate reproduces the recorded one (< 1e-8).
- **4-2 multipliers mean what we say:** for binding limits, the multiplier equals the sensitivity of the optimal cost to the limit, $\partial J^*/\partial b = -\sigma\sum_j\lambda_j$, checked by central finite differences (rel. error < 1e-3).
- **4-3 removing a binding limit never makes the optimum worse**, and strictly improves it when its multiplier is positive."""))

    C.append(code(r"""t0 = time.perf_counter()
simC, logC, trC = run_dmc(N_IIB, "ekf", sigma_c=15.0, sigma_T=0.1, seed=11, record=True)
simH, logH, trH = run_dmc(N_IIB, "ekf", scenario=scenario_hidden, t_end=5 * 3600, sigma_c=15.0, sigma_T=0.1, seed=11,
                          record=True)
print(f"recorded {len(trC)} + {len(trH)} DMC samples (Case IIB + hidden disturbances) in {time.perf_counter()-t0:.0f} s")

TWIN = FeedbackEKF(N_IIB, (1000.0, 0.0), torch.tensor([50.0, 0.0]))     # only its model integrator is used
def free_from(xhat, u_prev, Tout, N, qx, UAx, p=TUN.p):
    # free response of the controller's model (inputs held), as inside FeedbackEKF.free
    x2 = torch.as_tensor(xhat[:2]).reshape(1, 2); U = torch.as_tensor(u_prev).reshape(1, 2)
    D = torch.tensor([[float(Tout), float(N), float(qx), float(UAx)]]); ys = []
    for _ in range(p):
        x2 = TWIN._rk4(x2, U, D); ys.append(x2)
    return torch.cat(ys).numpy()

def solve_with(tr, soft=SOFT, Yf=None):
    qp = DMCQP(TUN, soft=soft); qp.set_model(tr["S"])
    return qp.solve(tr["Yf"] if Yf is None else Yf, tr["u_prev"])

# CHECK 4-1
idx = np.linspace(0, len(trC) - 1, 60).astype(int)
err_du = max(np.abs(solve_with(trC[i])["du"] - trC[i]["sol"]["du"]).max() for i in idx)
err_yf = max(np.abs(free_from(trC[i]["xhat"], trC[i]["u_prev"], trC[i]["Tout"], trC[i]["N"], *trC[i]["xhat"][2:]) - trC[i]["Yf"]).max()
             for i in idx)
print(f"CHECK 4-1 (60 recorded samples): re-solved move error {err_du:.1e} %, rebuilt free response error {err_yf:.1e} -> "
      f"{'PASS' if err_du < 1e-9 and err_yf < 1e-8 else 'FAIL'}")"""))

    C.append(code(r"""PRETTY = {"c<=3000": "sick-cow CO2 limit (c <= 3000 ppm)", "T>=0": "freeze limit (T >= 0 C)",
          "c<=1000": "CO2 comfort limit (c <= 1000 ppm)", "T<=20": "overheating limit (T <= 20 C)",
          "T>=4": "heater comfort target (T >= 4 C)", "T>=5": "comfort target (T >= 5 C)"}
G_COW = N_IIB.G_CO2                               # m3/s of CO2 per cow

def plan_end(s, u_prev):
    # input at the end of the control horizon (where the plan takes each MV), from the full move plan dU
    return np.asarray(u_prev) + s["dU"].reshape(-1, 2).sum(0)

def what_if(tr):
    # effect of each removable cause, actual minus without that cause (% per MV), on
    #   'effect'     : the first move (the one applied), and
    #   'effect_end' : where the plan takes the input by the end of the control horizon.
    # The plan end is the robust one: when the limits cannot all be met, the cost only sees the worst point of the
    # forecast, many move orders give (almost) the same cost and the first move alone is not well determined.
    du = tr["sol"]["du"]; sol = tr["sol"]; eff = {}
    end = plan_end(solve_with(tr), tr["u_prev"])
    def E(alt, dJ=np.nan):
        return dict(effect=du - alt["du"], effect_end=end - plan_end(alt, tr["u_prev"]), dJ=dJ)
    for i, sd in enumerate(SOFT):
        if sol["nact"][i] > 0:
            alt = solve_with(tr, soft=[x for x in SOFT if x[0] != sd[0]])
            eff["limit " + sd[0]] = E(alt, sol["fval"] - alt["fval"])
    xh = tr["xhat"]
    if abs(xh[2]) > 0 or abs(xh[3]) > 0:
        alt = solve_with(tr, Yf=free_from(xh, tr["u_prev"], tr["Tout"], tr["N"], 0.0, 0.0))
        eff["hidden disturbance estimate"] = E(alt)
    if tr["Tout"] != tr["Tout_prev"]:
        alt = solve_with(tr, Yf=free_from(xh, tr["u_prev"], tr["Tout_prev"], tr["N"], xh[2], xh[3]))
        eff["outdoor temperature change"] = E(alt)
    return eff

def record(tr):
    sol, du, up = tr["sol"], tr["sol"]["du"], tr["u_prev"]
    Yf, Yp, p = tr["Yf"], sol["Ypred"], TUN.p
    lim = []
    for i, (name, o, sense, b, w) in enumerate(SOFT):
        if sol["nact"][i] > 0:
            free_ext = Yf[:, o].max() if sense > 0 else Yf[:, o].min()
            plan_ext = Yp[:, o].max() if sense > 0 else Yp[:, o].min()
            lim.append(dict(name=name, held=bool(sol["eps"][i] < 1e-6), multiplier=float(sol["mult"][i]),
                            minutes_ahead=int(sol["first"][i]) * DMC_H / 60, without_move=float(free_ext),
                            with_plan=float(plan_ext), priority=i + 1))
    eff = what_if(tr)
    base = solve_with(tr); end = plan_end(base, up); fan_plan = base["dU"][0::2]
    S_loc, S_nom = tr["S"][p - 1], S6[p - 1, :, :2].numpy()          # gains over the horizon, local vs nominal model
    ratio = np.array([[S_loc[0, 0] / S_nom[0, 0], np.nan], [S_loc[1, 0] / S_nom[1, 0], S_loc[1, 1] / S_nom[1, 1]]])
    rec = dict(t_h=tr["t"] / 3600, T_out=tr["Tout"], T_out_prev=tr["Tout_prev"], c_meas=float(tr["y_meas"][0]),
               T_meas=float(tr["y_meas"][1]), fan_before=float(up[0]), heater_before=float(up[1]),
               fan_move=float(du[0]), heater_move=float(du[1]),
               fan_after=float(np.clip(up[0] + du[0], 0, 100)), heater_after=float(np.clip(up[1] + du[1], 0, 100)),
               fan_plan_end=float(end[0]), heater_plan_end=float(end[1]),
               fan_plan_moves=[round(float(x), 2) for x in fan_plan],
               fan_plan_zigzag=bool(fan_plan.max() >= 5.0 and fan_plan.min() <= -5.0),
               limits=lim, effects={k: dict(fan=float(v["effect"][0]), heater=float(v["effect"][1]),
                                            fan_end=float(v["effect_end"][0]), heater_end=float(v["effect_end"][1]),
                                            cost_gain=float(v["dJ"])) for k, v in eff.items()},
               hidden_co2_cows=float(tr["xhat"][2] / G_COW), hidden_heat_loss_WK=float(tr["xhat"][3]),
               true_hidden=dict(co2_cows=tr["true_w"][0] / G_COW, heat_loss_WK=tr["true_w"][1]),
               heater_at_max=bool(sol["u_at_max"][1]), fan_at_min=bool(sol["u_at_min"][0]), fan_at_max=bool(sol["u_at_max"][0]),
               gain_ratio=dict(co2_per_fan=float(ratio[0, 0]), T_per_fan=float(ratio[1, 0]), T_per_heater=float(ratio[1, 1])),
               fan_controlled_by=sol["fan_by"])
    # primary cause per MV, judged on the plan end: the cause whose removal changes the plan end most, if that change is
    # at least half the planned change; otherwise the plan is a feedback correction on the latest measurement
    for j, mv in enumerate(("fan", "heater")):
        change = end[j] - up[j]
        best = max(eff.items(), key=lambda kv: abs(kv[1]["effect_end"][j]), default=None)
        val = best[1]["effect_end"][j] if best else 0.0
        rec[f"primary_cause_{mv}"] = (best[0] if best and abs(val) >= 0.5 * abs(change) and abs(val) > 0.5
                                      else "feedback on the latest measurement")
    return rec
print("record builder defined")"""))

    C.append(code(r"""def explain_text(r):
    def mv_phrase(name, before, move, after, unit="%"):
        if abs(move) < 0.05:
            return f"kept the {name} at {after:.1f} %"
        return f"moved the {name} {'up' if move > 0 else 'down'} by {abs(move):.1f} % (from {before:.1f} to {after:.1f} %)"
    s = [f"At {r['t_h']:.2f} h (outdoor {r['T_out']:g} °C; measured CO2 {r['c_meas']:.0f} ppm, T {r['T_meas']:.1f} °C) "
         f"the MPC {mv_phrase('fan', r['fan_before'], r['fan_move'], r['fan_after'])} and "
         f"{mv_phrase('heater', r['heater_before'], r['heater_move'], r['heater_after'])}."]
    for mv in ("fan", "heater"):
        cause = r[f"primary_cause_{mv}"]
        start, end = r[f"{mv}_before"], r[f"{mv}_plan_end"]
        if abs(end - start) < 0.5 and abs(r[f"{mv}_move"]) < 0.5:
            continue
        s.append(f"The plan takes the {mv} from {start:.1f} to {end:.1f} % within {TUN.m * DMC_H / 60:.0f} min.")
        alt_end = lambda: end - r["effects"][cause][f"{mv}_end"]
        if cause.startswith("limit "):
            L = next(l for l in r["limits"] if "limit " + l["name"] == cause)
            unit = "ppm" if L["name"].startswith("c") else "°C"
            s.append(f"Main reason for the {mv} plan: the {PRETTY[L['name']]}. With inputs held, the prediction is "
                     + (f"{L['without_move']:.0f} ppm" if unit == "ppm" else f"{L['without_move']:.1f} °C")
                     + f" (limit first touched {L['minutes_ahead']:.0f} min ahead in the plan). Without this limit the plan would "
                     f"take the {mv} to {alt_end():.1f} % instead.")
        elif cause == "hidden disturbance estimate":
            s.append(f"Main reason for the {mv} plan: an unmeasured disturbance seen by the estimator "
                     f"(extra CO2 source ≈ {r['hidden_co2_cows']:.0f} cows' worth, extra heat loss ≈ {r['hidden_heat_loss_WK']:.0f} W/K); "
                     f"without it the plan would take the {mv} to {alt_end():.1f} %.")
        elif cause == "outdoor temperature change":
            s.append(f"Main reason for the {mv} plan: the outdoor temperature just changed from {r['T_out_prev']:g} to "
                     f"{r['T_out']:g} °C (feedforward); without that change the plan would take the {mv} to {alt_end():.1f} %.")
        else:
            s.append(f"This {mv} plan is a feedback correction on the latest measurement; no single limit or disturbance explains it.")
    relaxed = [l for l in r["limits"] if not l["held"]]
    held = [l for l in r["limits"] if l["held"]]
    for l in relaxed:
        higher = [h for h in held if h["priority"] < l["priority"]]
        val = f"{l['with_plan']:.0f} ppm" if l["name"].startswith("c") else f"{l['with_plan']:.1f} °C"
        why = f" because the {PRETTY[higher[0]['name']]} has higher priority" if higher else " because it cannot be met with the actuators available"
        s.append(f"The {PRETTY[l['name']]} is deliberately relaxed (planned {val}){why}.")
    if r["fan_plan_zigzag"]:
        s.append(f"Caution: the planned fan moves reverse direction ({', '.join(f'{x:+.0f}' for x in r['fan_plan_moves'])} %). "
                 f"The order of these moves barely changes the predicted outcome, so the first move is not well determined; "
                 f"this is why the fan reverses often in this regime.")
    if r["heater_at_max"]:
        s.append("The heater is at its maximum, so the fan is the only remaining handle on temperature.")
    if abs(r["hidden_co2_cows"]) >= 2 or abs(r["hidden_heat_loss_WK"]) >= 200:
        if r["primary_cause_fan"] != "hidden disturbance estimate":
            s.append(f"The estimator currently sees an extra CO2 source ≈ {r['hidden_co2_cows']:.0f} cows' worth and an extra "
                     f"heat loss ≈ {r['hidden_heat_loss_WK']:.0f} W/K.")
    g = r["gain_ratio"]["co2_per_fan"]
    if g > 2 or g < 0.5:
        s.append(f"Model note: at this operating point the fan changes CO2 {g:.1f}× as strongly as at the nominal point; "
                 f"the MPC uses this local model.")
    return " ".join(s)

def facts(r):
    # compact fact set against which any explanation (e.g. from the LoRA agent) can be scored
    d = lambda m: "up" if m > 0.05 else ("down" if m < -0.05 else "unchanged")
    return dict(fan_direction=d(r["fan_move"]), heater_direction=d(r["heater_move"]),
                fan_plan_direction=d(r["fan_plan_end"] - r["fan_before"]),
                heater_plan_direction=d(r["heater_plan_end"] - r["heater_before"]), fan_plan_zigzag=r["fan_plan_zigzag"],
                primary_cause_fan=r["primary_cause_fan"], primary_cause_heater=r["primary_cause_heater"],
                limits_held=[l["name"] for l in r["limits"] if l["held"]],
                limits_relaxed=[l["name"] for l in r["limits"] if not l["held"]],
                heater_at_max=r["heater_at_max"], hidden_co2_cows=round(r["hidden_co2_cows"]),
                hidden_heat_loss_WK=round(r["hidden_heat_loss_WK"], -1), T_out_changed=r["T_out"] != r["T_out_prev"])
print("explainer defined")"""))

    C.append(code(r"""# events: a real move, or a change in which limits bind
def events(trace):
    out, prev = [], None
    for i, tr in enumerate(trace):
        sol = tr["sol"]; bind = tuple(n for n, a in zip(SOFT_NAMES, sol["nact"]) if a > 0)
        if abs(sol["du"][0]) >= 1.0 or abs(sol["du"][1]) >= 2.0 or bind != prev or tr["Tout"] != tr["Tout_prev"]:
            out.append(i)
        prev = bind
    return out

t0 = time.perf_counter()
EV = {"caseIIB": events(trC), "hidden": events(trH)}
REC = {"caseIIB": [record(trC[i]) for i in EV["caseIIB"]], "hidden": [record(trH[i]) for i in EV["hidden"]]}
print(f"explanation records: {len(REC['caseIIB'])} (Case IIB, of {len(trC)} samples) + {len(REC['hidden'])} (hidden) "
      f"in {time.perf_counter()-t0:.0f} s")
allrec = REC["caseIIB"] + REC["hidden"]
print("primary cause of the fan plan:", pd.Series([r["primary_cause_fan"] for r in allrec]).value_counts().to_dict())
zz = [r for r in REC["caseIIB"]]
print(f"zig-zag fan plans: {sum(r['fan_plan_zigzag'] for r in zz)} of {len(zz)} Case IIB records; by outdoor temperature:",
      pd.Series({T: f"{sum(r['fan_plan_zigzag'] for r in zz if r['T_out'] == T)}/{sum(r['T_out'] == T for r in zz)}"
                 for T in sorted({r['T_out'] for r in zz})}).to_dict())
# first move vs plan end: how often would a first-move-based attribution name a different cause?
def cause_first(r):
    b = max(r["effects"].items(), key=lambda kv: abs(kv[1]["fan"]), default=None)
    return b[0] if b and abs(b[1]["fan"]) >= 0.5 * abs(r["fan_move"]) and abs(b[1]["fan"]) > 0.05 else "feedback on the latest measurement"
diff = sum(cause_first(r) != r["primary_cause_fan"] for r in allrec)
print(f"records where a first-move attribution names a different fan cause than the plan-end attribution: {diff} of {len(allrec)}")

# showcase: first sample after selected outdoor steps, and after each hidden event
def at(trace, t):
    return min(range(len(trace)), key=lambda i: abs(trace[i]["t"] - t))
show = [("caseIIB", at(trC, 4 * T_STEP + 60)), ("caseIIB", at(trC, 6 * T_STEP + 60)), ("caseIIB", at(trC, 6 * T_STEP + 1800)),
        ("caseIIB", at(trC, 15 * T_STEP + 60)), ("hidden", at(trH, 3600 + 600)), ("hidden", at(trH, 3 * 3600 + 600))]
for k, i in show:
    r = record((trC if k == "caseIIB" else trH)[i])
    print(f"\n[{k}] " + explain_text(r))
    print("   facts:", facts(r))"""))

    C.append(code(r"""# CHECK 4-2: multipliers = sensitivity of the optimal cost to each binding limit (central differences)
rng = np.random.default_rng(0)
cand = [(tr, i) for tr in (trC + trH) for i in range(len(SOFT)) if tr["sol"]["mult"][i] > 1e-6]
pick = [cand[j] for j in rng.choice(len(cand), size=min(40, len(cand)), replace=False)]
errs = []
for tr, i in pick:
    name, o, sense, b, w = SOFT[i]
    h = 1e-4 * Y_SCALE[o]                                     # 1e-4 in scaled units
    J = []
    for sgn in (+1, -1):
        soft2 = [(n_, o_, s_, (b_ + sgn * h) if n_ == name else b_, w_) for (n_, o_, s_, b_, w_) in SOFT]
        J.append(solve_with(tr, soft=soft2)["fval"])
    fd = (J[0] - J[1]) / (2 * h / Y_SCALE[o])
    pred = -sense * tr["sol"]["mult"][i]
    errs.append(abs(fd - pred) / max(abs(pred), 1e-9))
errs = np.array(errs)
print(f"CHECK 4-2 ({len(pick)} binding limits): median rel. error {np.median(errs):.1e}, max {errs.max():.1e} -> "
      f"{'PASS' if errs.max() < 1e-3 else 'FAIL'}")

# CHECK 4-3: removing a binding limit never makes the optimum worse; strictly better when its multiplier > 0
gains = [(v["cost_gain"], r) for r in allrec for k, v in r["effects"].items() if k.startswith("limit ")]
g = np.array([x[0] for x in gains])
strict = all(gv > 0 for gv, r in gains)
print(f"CHECK 4-3 ({len(g)} removals): min cost improvement {g.min():.2e}, all strictly positive: {strict} -> "
      f"{'PASS' if (g >= -1e-10).all() and strict else 'FAIL'}")"""))

    C.append(code(r"""import json
os.makedirs("results", exist_ok=True)
with open(os.path.join("results", "explanations_C.jsonl"), "w", encoding="utf-8") as f:
    for k in ("caseIIB", "hidden"):
        for r in REC[k]:
            f.write(json.dumps(dict(scenario=k, record=r, facts=facts(r), explanation=explain_text(r))) + "\n")
print("saved", sum(len(v) for v in REC.values()), "explanation records -> results/explanations_C.jsonl")

# how often does each cause matter? (Case IIB events)
tab = pd.DataFrame([dict(T_out=r["T_out"], cause=r["primary_cause_fan"]) for r in REC["caseIIB"]])   # fan plan causes
display(pd.crosstab(tab.T_out, tab.cause))"""))

    C.append(md(SUMMARY4))
    return C
