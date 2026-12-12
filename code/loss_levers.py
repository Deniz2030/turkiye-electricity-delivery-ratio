"""Which inputs move the ratio R (and hence own use + losses)? Two complementary views:
(1) one-at-a-time sensitivity of the saved R models: each input is raised by 10% in a single year (2030), generation
    shifts are made at constant total generation; dR and the implied change of losses+own use (TWh) are reported;
(2) correlation of R with each input in levels (as in the heatmap) and in first differences, 1975-2022.
Usage: python loss_levers.py <models_dir> <plan_inputs.csv> <dataset.csv> <out.json>
"""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import what_if as W

mdir, plan_csv, data_csv, outj = sys.argv[1:5]
W.mdir = __import__("pathlib").Path(mdir)
P = pd.read_csv(plan_csv, index_col="year")
Y = 2030
EP = "Gross Production (MWh)"
GEN = {"Coal": "Coal (TWh)", "Natural gas": "Natural gas (TWh)", "Hydro": "Hydro (TWh)",
       "Wind, solar and other renewables": "Wind, solar and other renewables (TWh)", "Liquid fuels": "Liquid fuels (TWh)"}
cases = {"Plan": P}
for lab, col in [("Gross production", EP), ("Population", "Population"), ("GDP", "GDP"), ("Imports", "Import"), ("Exports", "Export")]:
    Q = P.copy(); Q.loc[Y, col] *= 1.10; cases[lab + " +10%"] = Q
for lab, col in GEN.items():
    if lab == "Liquid fuels":
        continue
    Q = P.copy(); add = 0.10 * Q.loc[Y, col]
    others = [c for c in GEN.values() if c != col]; tot = Q.loc[Y, others].sum()
    for c in others:
        Q.loc[Y, c] -= add * Q.loc[Y, c] / tot
    Q.loc[Y, col] += add; cases[lab + " generation +10% (others less)"] = Q
res = {}
for k, Q in cases.items():
    f = W.forecast(Q, models=("R",)).loc[Y]
    res[k] = {"R LR": float(f["R LR"]), "R ANN": float(f["R ANN"]), "R ANN sd": float(f["R ANN sd"])}
base = res["Plan"]; ep_twh = P.loc[Y, EP] / 1e6
out = {"year": Y, "EP_TWh": ep_twh, "cases": {}}
for k, v in res.items():
    if k == "Plan":
        continue
    d = {m: v[m] - base[m] for m in ("R LR", "R ANN")}
    out["cases"][k] = {"dR_LR": d["R LR"], "dR_ANN": d["R ANN"], "dLoss_TWh_ANN": -d["R ANN"] * ep_twh, "dLoss_TWh_LR": -d["R LR"] * ep_twh}
out["plan"] = base
# correlations 1975-2022
df = pd.read_csv(data_csv).set_index("Years")
EC = "Net Consumption (MWh)"
df["R"] = df[EC] / df[EP]
src = {"Coal": "EG- Coal and Derivatives (MWh)", "Natural gas": "EG- Natural Gas (MWh)", "Hydro": "EG- Hydroelectric Energy (MWh)",
       "Wind, solar and other renewables": "EG- Renewable Energy and Waste (MWh)", "Liquid fuels": "EG- Liquid Fuel (MWh)"}
tot = sum(df[c] for c in src.values())
X = pd.DataFrame({"Gross production": df[EP], "Population": df["Population"], "GDP": df["GDP"], "Imports": df["Import"], "Exports": df["Export"],
                  **{k + " share": df[c] / tot for k, c in src.items()}})
out["corr_level"] = {k: float(np.corrcoef(X[k], df["R"])[0, 1]) for k in X}
out["corr_diff"] = {k: float(np.corrcoef(X[k].diff().dropna(), df["R"].diff().dropna())[0, 1]) for k in X}
X80 = X[X.index >= 1980]; R80 = df.loc[df.index >= 1980, "R"]
out["corr_level_1980"] = {k: float(np.corrcoef(X80[k], R80)[0, 1]) for k in X}
json.dump(out, open(outj, "w"), indent=1)
pd.set_option("display.width", 200)
print(pd.DataFrame(out["cases"]).T.round(4).to_string())
print(pd.DataFrame({"level": out["corr_level"], "level80": out["corr_level_1980"], "diff": out["corr_diff"]}).round(2).to_string())
