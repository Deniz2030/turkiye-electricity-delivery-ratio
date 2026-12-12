"""Why the linear model leaves the feasible range (Section 4.2 of the article).
LR is additive in its inputs, so the change of its R between 2022 and 2035 splits exactly into one term per input
(the five generation shares are reported as one sum, because only their sum is identified). The same specification
fitted to 1975-2012 is evaluated for comparison.

Usage: python lr_extrapolation.py <dataset.csv> <scenario.csv> <out.json>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from lr_scaled import ScaledLR

d = pd.read_csv(sys.argv[1]).set_index("Years")
sc = pd.read_csv(sys.argv[2], index_col=0)
EP, EC = "Gross Production (MWh)", "Net Consumption (MWh)"
X = [EP, "Population", "EGNaturalGasRatio", "EGHydroelectricEnergyRatio", "EGCoalRatio", "EGPetrolRatio",
     "EGRenewableRatio", "GDP", "Import", "Export"]
R = (d[EC] / d[EP]).values
Xa = d[X].values.astype(float)
x22 = d.loc[2022, X].values.astype(float)
x35 = sc.loc[2035, X].values.astype(float)

out = {}
for label, last in (("fit_1975_2022", 2022), ("fit_1975_2012", 2012)):
    m = d.index <= last
    lr = ScaledLR().fit(Xa[m], R[m])
    p22, p35 = lr.predict(np.vstack([x22, x35]))
    base = lr.predict(np.zeros((1, len(X))))[0]
    coef = np.array([lr.predict(np.eye(len(X))[[i]])[0] - base for i in range(len(X))])
    term = coef * (x35 - x22)
    out[label] = {"R2022": float(p22), "R2035": float(p35), "change": float(p35 - p22),
                  "terms": {"gross_production": float(term[0]), "population": float(term[1]),
                            "generation_mix": float(term[2:7].sum()), "gdp": float(term[7]),
                            "imports": float(term[8]), "exports": float(term[9])},
                  "train_mape_pct": float(np.mean(np.abs(lr.predict(Xa[m]) - R[m]) / R[m]) * 100)}
z = (x35 - Xa.mean(0)) / Xa.std(0)
out["sd_above_1975_2022_mean_in_2035"] = {"gdp": float(z[7]), "imports": float(z[8]), "exports": float(z[9])}
out["renewable_share"] = {"planned_2035": float(x35[6]), "max_observed_1975_2022": float(Xa[:, 6].max())}
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(json.dumps(out["fit_1975_2022"]))
