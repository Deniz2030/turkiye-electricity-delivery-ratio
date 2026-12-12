"""Build the sourced dataset (1975-2022) with a per-value provenance table.

Consumption: TEDAS (2024) Table 6 for 1980-2022 (total and sectors, taken as published);
1975 net consumption TEIAS (as reported by Sekerci Oztura & Polat, EMO Bilimsel Dergi, Table 1);
1976-1979 net consumption estimated = TEIAS gross demand x net/gross-demand ratio interpolated linearly 1975-1980;
1975-1979 sectoral values estimated with the 1980 TEDAS sector shares.
Production side (installed capacity, gross production, generation by source): TEIAS, unchanged (verified).
GDP, imports, exports, population: World Bank WDI, all years (population from one source).

Usage: python build_dataset.py <teias_production_side_1975_2022.csv> <tedas_table6.csv> <wdi.csv> <outdir>
(the first file holds the TEIAS installed capacity, gross production and generation by source, 1975-2022)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

prod, ted, wdi, out = (Path(a) for a in sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(prod).set_index("Years")
T = pd.read_csv(ted).set_index("year").fillna(0.0)
W = pd.read_csv(wdi, index_col=0)
Y = np.arange(1975, 2023)

# TEIAS 1975-1980 balance (Sekerci Oztura & Polat, EMO Bilimsel Dergi YEKSEM 2019, Table 3, p.51; source TEIAS)
gross_demand = {1975: 15719.0, 1976: 18615.0, 1977: 21056.8, 1978: 22347.1, 1979: 23564.8, 1980: 24616.5}
NET_1975 = 13491.7  # GWh, TEIAS (Table 1, p.50 of the same article)

SECT = {"EC- Residential incl. Village (MWh)": ["residential", "village"],
        "EC- Commerce and Public Services (MWh)": ["commerce_public"],
        "EC- Industry (MWh)": ["industry"],
        "EC- Agricultural Activities (MWh)": ["agriculture"],
        "EC- Lighting (MWh)": ["lighting"]}

o = pd.DataFrame(index=Y)
o.index.name = "Years"
prov = pd.DataFrame(index=Y)
prov.index.name = "Years"

keep = ["Installed Power (MW)", "Gross Production (MWh)", "EG- Natural Gas (MWh)", "EG- Hydroelectric Energy (MWh)",
        "EG- Coal and Derivatives (MWh)", "EG- Liquid Fuel (MWh)", "EG- Renewable Energy and Waste (MWh)"]
for c in keep:
    o[c] = d.loc[Y, c]
    prov[c] = "TEIAS"

# consumption
r75 = NET_1975 / gross_demand[1975]
r80 = T.loc[1980, "total"] / gross_demand[1980]
ec = {}
for y in Y:
    if y == 1975:
        ec[y], src = NET_1975, "TEIAS"
    elif y <= 1979:
        ec[y], src = gross_demand[y] * (r75 + (r80 - r75) * (y - 1975) / 5), "ESTIMATE_gross_demand_x_interpolated_ratio"
    else:
        ec[y], src = T.loc[y, "total"], "TEDAS_Table6"
    prov.loc[y, "Net Consumption (MWh)"] = src
o["Net Consumption (MWh)"] = pd.Series(ec) * 1e3
share80 = {c: sum(T.loc[1980, k] for k in ks) / T.loc[1980, "total"] for c, ks in SECT.items()}
for c, ks in SECT.items():
    vals = {}
    for y in Y:
        if y >= 1980:
            vals[y] = sum(T.loc[y, k] for k in ks) * 1e3
            prov.loc[y, c] = "TEDAS_Table6"
        else:
            vals[y] = o.loc[y, "Net Consumption (MWh)"] * share80[c]
            prov.loc[y, c] = "ESTIMATE_1980_TEDAS_share"
    o[c] = pd.Series(vals)

# macro (World Bank WDI, all years)
o["Population"] = W.loc[Y, "Population"].values
o["GDP"] = W.loc[Y, "GDP"].values
o["Import"] = W.loc[Y, "Import"].values
o["Export"] = W.loc[Y, "Export"].values
for c in ["Population", "GDP", "Import", "Export"]:
    prov[c] = "WorldBank_WDI"

# derived ratios at full precision
EP = "Gross Production (MWh)"
o["EGNaturalGasRatio"] = o["EG- Natural Gas (MWh)"] / o[EP]
o["EGHydroelectricEnergyRatio"] = o["EG- Hydroelectric Energy (MWh)"] / o[EP]
o["EGCoalRatio"] = o["EG- Coal and Derivatives (MWh)"] / o[EP]
o["EGPetrolRatio"] = o["EG- Liquid Fuel (MWh)"] / o[EP]
o["EGRenewableRatio"] = o["EG- Renewable Energy and Waste (MWh)"] / o[EP]
o["NetConsumptionOverGrossProduction"] = o["Net Consumption (MWh)"] / o[EP]
for c in ["EGNaturalGasRatio", "EGHydroelectricEnergyRatio", "EGCoalRatio", "EGPetrolRatio", "EGRenewableRatio",
          "NetConsumptionOverGrossProduction"]:
    prov[c] = "DERIVED"

# checks
sec_sum = o[list(SECT)].sum(axis=1)
# TEDAS publishes rounded values: sector sum and published total differ by at most 0.2 GWh
assert (sec_sum - o["Net Consumption (MWh)"]).abs().max() <= 250, "sector sum != total"
print("max |sector sum - total| (MWh):", round((sec_sum - o["Net Consumption (MWh)"]).abs().max(), 1))
src_sum = o[keep[2:]].sum(axis=1)
assert np.allclose(src_sum, o[EP], rtol=1e-6), "source sum != gross production"
o.to_csv(out / "electricity_dataset.csv")
prov.to_csv(out / "provenance.csv")
print("ratio 1975, 1980:", round(r75, 5), round(r80, 5))
print(o.loc[[1975, 1976, 1979, 1980, 1995, 2022], ["Net Consumption (MWh)", "EC- Industry (MWh)", "Population"]].round(0))
print("estimated cells:", int((prov == "ESTIMATE_gross_demand_x_interpolated_ratio").sum().sum()),
      int((prov == "ESTIMATE_1980_TEDAS_share").sum().sum()))
print("R range", o.NetConsumptionOverGrossProduction.min().round(4), o.NetConsumptionOverGrossProduction.max().round(4))
