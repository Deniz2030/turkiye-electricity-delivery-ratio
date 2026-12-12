"""Section 4.6 of the article: distribution losses implied by the 2035 forecasts of R (Eq. 6, Table 5) and the energy and
peak-load relief of lower distribution losses (Eq. 7, Table 6).

Usage: python coherence_scenarios.py <teias_balance.csv> <forecast_R.csv> <out.json>
"""
import json
import sys
from pathlib import Path

import pandas as pd

PEAK_2024_GW = 58.71      # ELDER, Electricity distribution sector report 2025
EP_2035_TWH = 507.7       # Turkiye National Energy Plan
K = 0.3                   # loss-factor coefficient (Buller and Woodrow, discussed in Gustafson et al. 1988)
HOURS = 8760

balance, forecasts, out = sys.argv[1:4]
b = pd.read_csv(balance).set_index("year").loc[2024]
EP, EC = b.gross_production_GWh, b.net_consumption_GWh
net_trade = (b.imports_GWh - b.exports_GWh) / EP
tl, dl = b.transmission_loss_GWh / EP, b.distribution_loss_GWh / EP
ou = 1 + net_trade - tl - dl - EC / EP          # own use: residual of Eq. (2)

f = pd.read_csv(forecasts).set_index("year").loc[2035]
names = {"LR": "LR", "ANN": "ANN", "ARIMA": "ARIMA", "Naive": "Naive", "Indirect ratio": "Indirect ARIMA/ARIMA",
         "ARIMA 95% low": "ARIMA_lo95", "ARIMA 95% high": "ARIMA_hi95"}
implied = {n: {"R_2035": float(f[c]), "distribution_loss_pct": float(100 * (1 - ou - tl - f[c]))}   # n = 0
           for n, c in names.items()}

gross_consumption = EP + b.imports_GWh - b.exports_GWh      # peak load is measured on gross consumption
load_factor = gross_consumption / (PEAK_2024_GW * HOURS)          # GWh / (GW x h = GWh)
loss_load_factor = K * load_factor + (1 - K) * load_factor ** 2
relief = []
for target in (0.05, 0.04):
    cut = dl - target
    energy = cut * EP_2035_TWH                                  # TWh
    peak = energy * 1000 / (HOURS * loss_load_factor)           # GW, technical share s = 1
    relief.append({"distribution_loss_pct": 100 * target, "reduction_points": float(100 * cut),
                   "energy_TWh": float(energy), "average_GW": float(energy * 1000 / HOURS),
                   "peak_GW_s1": float(peak), "peak_GW_s05": float(0.5 * peak)})

result = {"shares_2024": {"own_use": float(ou), "transmission_loss": float(tl), "distribution_loss": float(dl)},
          "implied_2035": implied, "load_factor": float(load_factor), "loss_load_factor": float(loss_load_factor),
          "relief_2035": relief}
Path(out).parent.mkdir(parents=True, exist_ok=True)
Path(out).write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
