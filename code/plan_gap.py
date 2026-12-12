"""Plan versus outcome, 2023-2025: what did the misses of the plan-based inputs do to R and to own use + losses?

For each year the input vector of the plan path (plan_inputs.csv) is compared with the realised one
(TEIAS generation by source, World Bank WDI GDP, merchandise trade and population, official gross production).
The change of the model's R between the two vectors is split exactly over the ten inputs by integrated
gradients along the straight line plan -> outcome (as in loss_attribution.py). L = EP*(1-R) then changes by
    dL = (EP_a - EP_p)*(1 - R_p)  [volume: less or more generation]  -  EP_a*(R_a - R_p)  [ratio, split by input].

Usage: python plan_gap.py <models_dir> <dataset.csv> <plan_inputs.csv> <actual_inputs.csv> <actuals_official.csv> <out.json>
"""
import os, sys, json, io, contextlib, runpy
import numpy as np, pandas as pd

mdir, data_csv, plan_csv, act_csv, off_csv, outj = sys.argv[1:7]
here = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["loss_attribution.py", mdir, data_csv, plan_csv, os.devnull]
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path(os.path.join(here, "loss_attribution.py"))
X, IN, SH, ann, LR, SYM, NAME = G["X"], G["IN"], G["SH"], G["ann_val_grad"], G["LR"], G["SYM"], G["NAME"]
EPc = "Gross Production (MWh)"

A = pd.read_csv(act_csv); off = pd.read_csv(off_csv).set_index("year")
grp = {"EGCoalRatio": ["Imported coal", "Hard coal + asphaltite", "Lignite"], "EGNaturalGasRatio": ["Natural gas"],
       "EGPetrolRatio": ["Liquid fuels"], "EGHydroelectricEnergyRatio": ["Hydro (dam)", "Hydro (lake and run-of-river)"],
       "EGRenewableRatio": ["Wind", "Solar", "Geothermal", "Renewables + waste + waste heat"]}
res = {}
for y, ep_src in ((2023, "official"), (2024, "official"), (2025, "official"), (2025, "teias_sum")):
    a = A[A.year == y].set_index("source_item")["value"]
    gen = {k: float(a[v].sum()) for k, v in grp.items()}; tot = sum(gen.values())
    xa = X.loc[y].values.astype(float).copy(); xp = xa.copy()
    for k in SH:
        xa[IN.index(k)] = gen[k] / tot
    for c in ("GDP", "Import", "Export", "Population"):
        xa[IN.index(c)] = float(a[c])
    # 2025 gross production: MENR announcement (official file) or the sum of the TEIAS 2025 table by source
    xa[IN.index(EPc)] = (off.loc[y, "gross_production_GWh"] if ep_src == "official" else tot) * 1e3
    m = 64; al = (np.arange(m) + 0.5) / m
    Z = xp[None, :] + al[:, None] * (xa - xp)[None, :]
    _, Gr = ann(Z); ca = Gr.mean(1) * (xa - xp)[None, :]                 # seeds x inputs
    va = ann(np.vstack([xp, xa]))[0]                                       # seeds x 2
    Rp, Ra = va.mean(0); cl = np.asarray(LR.coef_) * (xa - xp)
    lp, la = LR.predict(np.vstack([xp, xa]))
    EPp, EPa = xp[IN.index(EPc)] / 1e6, xa[IN.index(EPc)] / 1e6
    obs = off.loc[y, "net_consumption_GWh"] / off.loc[y, "gross_production_GWh"] if pd.notna(off.loc[y, "net_consumption_GWh"]) else None
    r = {"EP_plan_TWh": EPp, "EP_actual_TWh": EPa, "gen_sum_TWh": tot / 1e3,
         "R_ANN_plan": float(Rp), "R_ANN_actual_inputs": float(Ra), "R_ANN_sd_actual": float(va[:, 1].std(ddof=1)),
         "R_LR_plan": float(lp), "R_LR_actual_inputs": float(la), "R_observed": obs,
         "completeness_err": float(np.max(np.abs(ca.sum(1) - (va[:, 1] - va[:, 0])))),
         "L_plan_TWh": EPp * (1 - Rp), "L_actual_inputs_TWh": EPa * (1 - Ra),
         "L_observed_TWh": None if obs is None else EPa * (1 - obs),
         "dL_volume_TWh": (EPa - EPp) * (1 - Rp), "inputs": {}}
    for k, c in enumerate(IN):
        r["inputs"][c] = {"plan": float(xp[k]), "actual": float(xa[k]),
                          "gap_pct": float(100 * (xa[k] / xp[k] - 1)) if c not in SH else None,
                          "gap_pp": float(100 * (xa[k] - xp[k])) if c in SH else None,
                          "dR_ANN": float(ca[:, k].mean()), "dR_ANN_sd": float(ca[:, k].std(ddof=1)), "dR_LR": float(cl[k]),
                          "dL_TWh_ANN": float(-EPa * ca[:, k].mean())}
    r["EP_source"] = ep_src
    res[f"{y}" if ep_src == "official" else f"{y}_teias"] = r
json.dump(res, open(outj, "w"), indent=1)

pd.set_option("display.width", 220)
for y, r in res.items():
    print(f"\n== {y} [{r['EP_source']}]: EP plan {r['EP_plan_TWh']:.1f} actual {r['EP_actual_TWh']:.1f} TWh (sum of TEIAS sources {r['gen_sum_TWh']:.1f})")
    print(f"   R ANN plan {r['R_ANN_plan']:.4f} -> actual inputs {r['R_ANN_actual_inputs']:.4f} (sd {r['R_ANN_sd_actual']:.4f});"
          f" LR {r['R_LR_plan']:.4f} -> {r['R_LR_actual_inputs']:.4f}; observed {r['R_observed']}")
    print(f"   L plan {r['L_plan_TWh']:.2f}  actual-input model {r['L_actual_inputs_TWh']:.2f}  observed {r['L_observed_TWh']}"
          f"  volume part {r['dL_volume_TWh']:+.2f} TWh; completeness err {r['completeness_err']:.1e}")
    t = pd.DataFrame({f"{SYM[c]} {NAME[c]}": v for c, v in r["inputs"].items()}).T
    print(t.drop(columns=["plan", "actual"]).round(4).to_string())
