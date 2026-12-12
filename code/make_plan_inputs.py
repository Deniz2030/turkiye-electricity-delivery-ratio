"""Write the plan-based input path 2023-2035 in user-editable form (generation by source in TWh rather than shares).
This is the scenario of the article (TUEP anchors, TUEP-implied GDP growth, 2012-2022 growth of the other inputs).

Usage: python make_plan_inputs.py <dataset.csv> <out.csv>
"""
import sys
import numpy as np, pandas as pd

df = pd.read_csv(sys.argv[1]).set_index("Years").astype(float)
EP = "Gross Production (MWh)"
LAST, FUT = 2022, np.arange(2023, 2036)
SECT = [c for c in df.columns if c.startswith("EC- ")]


def path(v0, anchors):
    xs = [LAST] + sorted(anchors); ys = [v0] + [anchors[k] for k in sorted(anchors)]
    return np.interp(FUT, xs, ys)


TUEP = {"Installed Power (MW)": {2025: 116200, 2030: 149100, 2035: 189700},
        EP: {2025: 380.2e6, 2030: 452.7e6, 2035: 507.7e6},
        "Coal (TWh)": {2025: 117.61, 2030: 120.48, 2035: 104.02},
        "Natural gas (TWh)": {2025: 78.75, 2030: 80.67, 2035: 69.64},
        "Hydro (TWh)": {2025: 81.9, 2030: 87.9, 2035: 87.9},
        "Wind, solar and other renewables (TWh)": {2025: 83.3, 2030: 126.4, 2035: 190.3},
        "Nuclear (TWh)": {2025: 18.6, 2030: 37.2, 2035: 55.8}}
col22 = {"Coal (TWh)": "EG- Coal and Derivatives (MWh)", "Natural gas (TWh)": "EG- Natural Gas (MWh)",
         "Hydro (TWh)": "EG- Hydroelectric Energy (MWh)", "Wind, solar and other renewables (TWh)": "EG- Renewable Energy and Waste (MWh)"}
P = pd.DataFrame(index=pd.Index(FUT, name="year"))
P["Installed Power (MW)"] = path(df.loc[LAST, "Installed Power (MW)"], TUEP["Installed Power (MW)"])
P[EP] = path(df.loc[LAST, EP], TUEP[EP])
for k, c in col22.items():
    P[k] = path(df.loc[LAST, c] / 1e6, TUEP[k])
P["Liquid fuels (TWh)"] = df.loc[LAST, "EG- Liquid Fuel (MWh)"] / 1e6
P["Nuclear (TWh)"] = path(0.0, TUEP["Nuclear (TWh)"])
for c in ["Population", "Import", "Export"] + SECT:
    g = (df.loc[LAST, c] / df.loc[2012, c]) ** 0.1 - 1
    P[c] = df.loc[LAST, c] * (1 + g) ** (FUT - LAST)
rate = {**{y: 0.0608 for y in range(2023, 2026)}, **{y: 0.0505 for y in range(2026, 2031)}, **{y: 0.0463 for y in range(2031, 2036)}}
P["GDP"] = df.loc[LAST, "GDP"] * np.cumprod([1 + rate[int(y)] for y in FUT])
P.to_csv(sys.argv[2])
print(P.loc[[2025, 2030, 2035]].T.to_string())
