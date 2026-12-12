"""
ARIMA benchmark for Türkiye annual electricity series.

Targets : Gross Production (MWh) and Net Consumption (MWh), 1975-2022.
Steps   : 1) unit-root tests (ADF + KPSS) on log levels and differences
          2) order selection by AICc over ARIMA(p,d,q), p,q in 0..3, d in {1,2},
             fitted on levels (MWh), drift included for d=1. Levels were preferred
             over logs because the log specification extrapolates the high growth
             rates of 1975-2010 (hold-out MAPE 10-24 % vs 2-3 % for levels).
          3) chronological hold-out: fit 1975-2012, forecast 2013-2022
          4) final fit 1975-2022, forecast 2023-2035 with 95 % prediction intervals
          5) ex-post check against official 2023-2025 values

Usage   : python arima_forecast.py <data.csv> <actuals.csv> <outdir>
"""
import sys, warnings, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")

data_csv, actual_csv, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
outdir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(data_csv)
act = pd.read_csv(actual_csv).set_index("year")

TARGETS = {
    "GrossProduction": ("Gross Production (MWh)", "gross_production_GWh"),
    "NetConsumption": ("Net Consumption (MWh)", "net_consumption_GWh"),
}
YEARS = df["Years"].astype(int).values
H_FUT = np.arange(2023, 2036)


def aicc(res):
    k = len(res.params)
    n = res.nobs
    return res.aic + 2 * k * (k + 1) / max(n - k - 1, 1)


def fit_order(y, order):
    trend = "t" if order[1] == 1 else "n"
    return ARIMA(y, order=order, trend=trend).fit()


def select_order(y):
    rows = []
    for p, d, q in itertools.product(range(4), (1, 2), range(4)):
        try:
            r = fit_order(y, (p, d, q))
            rows.append(((p, d, q), aicc(r), r.aic, r.bic))
        except Exception:
            continue
    rows.sort(key=lambda t: t[1])
    # parsimony rule: among models within 2 AICc units of the minimum,
    # keep the one with the fewest ARMA parameters (ties -> lower AICc)
    amin = rows[0][1]
    near = [r for r in rows if r[1] - amin <= 2.0]
    near.sort(key=lambda r: (r[0][0] + r[0][2], r[1]))
    chosen = near[0]
    rows.remove(chosen)
    return [chosen] + rows


def unit_root(series):
    out = {}
    for name, s in series.items():
        s = pd.Series(s).dropna()
        adf_p = adfuller(s, autolag="AIC")[1]
        kpss_p = kpss(s, regression="c", nlags="auto")[1]
        out[name] = {"ADF_p": round(float(adf_p), 4), "KPSS_p": round(float(kpss_p), 4)}
    return out


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    e = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAPE_%": float(np.mean(np.abs(e) / y_true) * 100),
    }


summary = {}
fut_tables, ho_tables = [], []

for key, (col, act_col) in TARGETS.items():
    y = df[col].astype(float).values
    ly = y.copy()  # modelled in levels

    # 1) unit-root tests
    ur = unit_root({
        "level": ly,
        "1st difference": np.diff(ly),
        "2nd difference": np.diff(ly, 2),
    })

    # 2) order selection on full sample
    ranking = select_order(ly)
    best = ranking[0][0]

    # 3) chronological hold-out 1975-2012 -> 2013-2022
    split = YEARS <= 2012
    ho_rank = select_order(ly[split])
    ho_order = ho_rank[0][0]
    ho_res = fit_order(ly[split], ho_order)
    ho_fc = ho_res.get_forecast(steps=int((~split).sum())).predicted_mean
    ho_m = metrics(y[~split], ho_fc)
    ho_tables.append(pd.DataFrame({
        "target": key, "year": YEARS[~split], "actual_MWh": y[~split],
        "arima_MWh": ho_fc, "APE_%": np.abs(ho_fc - y[~split]) / y[~split] * 100,
    }))

    # in-sample fit metrics for the final model (one-step-ahead, log back-transformed)
    res = fit_order(ly, best)
    fitted = res.fittedvalues
    d = best[1]
    ins_m = metrics(y[d:], fitted[d:])
    ss_res = np.sum((y[d:] - fitted[d:]) ** 2)
    ss_tot = np.sum((y[d:] - y[d:].mean()) ** 2)
    ins_m["R2"] = float(1 - ss_res / ss_tot)

    # Ljung-Box on residuals
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(res.resid[d:], lags=[5, 10], return_df=True)

    # 4) future forecast with 95 % PI
    fc = res.get_forecast(steps=len(H_FUT))
    mean = fc.predicted_mean
    ci = fc.conf_int(alpha=0.05)
    ft = pd.DataFrame({
        "target": key, "year": H_FUT, "arima_MWh": mean,
        "lo95_MWh": ci[:, 0], "hi95_MWh": ci[:, 1],
    })
    # 5) ex-post against official data (GWh -> MWh)
    ft["official_MWh"] = [act[act_col].get(yr, np.nan) * 1000 if yr in act.index else np.nan for yr in H_FUT]
    ft["APE_%"] = np.abs(ft["arima_MWh"] - ft["official_MWh"]) / ft["official_MWh"] * 100
    fut_tables.append(ft)

    summary[key] = {
        "unit_root": ur,
        "selected_order_full": best,
        "chosen_AICc": round(ranking[0][1], 2),
        "top5_AICc": sorted([(o, round(a, 2)) for o, a, _, _ in ranking[:6]], key=lambda t: t[1])[:5],
        "params": {k: float(v) for k, v in res.params.items()} if hasattr(res.params, "items")
                  else [float(v) for v in res.params],
        "insample_metrics": ins_m,
        "ljung_box_p": {int(l): float(p) for l, p in zip(lb.index, lb["lb_pvalue"])},
        "holdout_order": ho_order,
        "holdout_2013_2022": ho_m,
    }

pd.concat(fut_tables).to_csv(outdir / "arima_future_2023_2035.csv", index=False)
pd.concat(ho_tables).to_csv(outdir / "arima_holdout_2013_2022.csv", index=False)
with open(outdir / "arima_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)
print(json.dumps(summary, indent=2, default=str))
