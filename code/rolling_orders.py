"""ARIMA orders selected at each rolling origin for R (Section 4.3 of the article). Usage: python rolling_orders.py <data.csv> <out.json>"""
import sys, json, itertools, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from statsmodels.tsa.arima.model import ARIMA
def aicc(r):
    k = len(r.params); return r.aic + 2 * k * (k + 1) / max(r.nobs - k - 1, 1)
def sel(y):  # same rule as ratio_pipeline.arima_select
    rows = []
    for p, d, q in itertools.product(range(4), (0, 1, 2), range(4)):
        try:
            r = ARIMA(y, order=(p, d, q), trend="c" if d == 0 else ("t" if d == 1 else "n")).fit(); rows.append(((p, d, q), aicc(r)))
        except Exception: pass
    amin = min(a for _, a in rows)
    return sorted([r for r in rows if r[1] - amin <= 2], key=lambda r: (r[0][0] + r[0][2], r[1]))[0][0]
df = pd.read_csv(sys.argv[1]).set_index("Years"); R = df["Net Consumption (MWh)"] / df["Gross Production (MWh)"]
out = {o: sel(R.loc[:o].values) for o in range(2008, 2016)}
json.dump({str(k): v for k, v in out.items()}, open(sys.argv[2], "w")); print(out)
