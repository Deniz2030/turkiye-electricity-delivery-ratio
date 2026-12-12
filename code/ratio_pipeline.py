"""
Ratio R = net electricity consumption / gross electricity production (Türkiye, 1975-2022).

Direct models: [Gross Production, Population, 5 generation shares, GDP, Import, Export] -> R
  LR (inputs standardised, lr_scaled.py) and ANN (tanh, linear, tanh, tanh, linear; 256-128-64-32-16; 235 epochs,
  batch 16); chronological split (train 1975-2012 / test 2013-2022), min-max scaling fitted on training years, ten seeds.
Benchmarks: ARIMA (order by AICc with parsimony rule), naive no-change, naive drift.
Indirect ratio: ARIMA(net consumption) / ARIMA(gross production) from arima_forecast.py.
  (If multivariate EC/EP model outputs are present in <scenario_dir>, their ratios are also computed; optional.)
Rolling origin 2008-2015, horizons 1-7. Ex-ante 2023-2035 under the input scenario; ex-post 2023-2024.

Usage: python ratio_pipeline.py <data.csv> <scenario_dir> <arima_out> <outdir> [n_seeds]
  <scenario_dir> must contain scenario_2023_2035.csv.
"""
import os, sys, json, warnings, itertools
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from lr_scaled import ScaledLR as LinearRegression
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox

data_csv, p1, p1ar, outdir = map(Path, sys.argv[1:5])
N_SEEDS = int(sys.argv[5]) if len(sys.argv) > 5 else 10
outdir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(data_csv).rename(columns={"EU- Natural Gas (MWh)": "EG- Natural Gas (MWh)"})
df["Years"] = df["Years"].astype(int); df = df.set_index("Years").astype(float)
EP, EC = "Gross Production (MWh)", "Net Consumption (MWh)"
src = {"EGNaturalGasRatio": "EG- Natural Gas (MWh)", "EGHydroelectricEnergyRatio": "EG- Hydroelectric Energy (MWh)",
       "EGCoalRatio": "EG- Coal and Derivatives (MWh)", "EGPetrolRatio": "EG- Liquid Fuel (MWh)",
       "EGRenewableRatio": "EG- Renewable Energy and Waste (MWh)"}
for r, c in src.items():
    df[r] = df[c] / df[EP]
df["R"] = df[EC] / df[EP]
XCOLS = [EP, "Population"] + list(src) + ["GDP", "Import", "Export"]
ACTS = ["tanh", "linear", "tanh", "tanh", "linear"]; UNITS = [256, 128, 64, 32, 16]; EPOCHS, BATCH = 235, 16
YEARS = df.index.values; TR = YEARS <= 2012; FUT = np.arange(2023, 2036)
ACT_R = {2023: 289371.7 / 331148.9, 2024: 308673.9 / 354570.2}


def fit_ann(X, y, seed):
    import tensorflow as tf
    from keras.models import Sequential
    from keras.layers import Dense, Input
    tf.keras.utils.set_random_seed(seed)
    sx, sy = MinMaxScaler().fit(X), MinMaxScaler().fit(y.reshape(-1, 1))
    m = Sequential([Input((X.shape[1],))] + [Dense(u, activation=a) for u, a in zip(UNITS, ACTS)] + [Dense(1)])
    m.compile(optimizer="adam", loss="mean_squared_error")
    m.fit(sx.transform(X), sy.transform(y.reshape(-1, 1)), epochs=EPOCHS, batch_size=BATCH, verbose=0)
    return lambda Z: sy.inverse_transform(m.predict(sx.transform(Z), verbose=0)).ravel()


def aicc(r):
    k = len(r.params); return r.aic + 2 * k * (k + 1) / max(r.nobs - k - 1, 1)


def arima_select(y, ds=(0, 1, 2)):
    rows = []
    for p, d, q in itertools.product(range(4), ds, range(4)):
        try:
            trend = "c" if d == 0 else ("t" if d == 1 else "n")
            r = ARIMA(y, order=(p, d, q), trend=trend).fit()
            rows.append(((p, d, q), aicc(r), r))
        except Exception:
            pass
    amin = min(r[1] for r in rows)
    near = sorted([r for r in rows if r[1] - amin <= 2.0], key=lambda r: (r[0][0] + r[0][2], r[1]))
    return near[0], sorted([(o, a) for o, a, _ in rows], key=lambda t: t[1])[:5]


def metr(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float); e = p - y
    return {"MAE_pp": float(np.mean(np.abs(e)) * 100), "RMSE_pp": float(np.sqrt(np.mean(e ** 2)) * 100),
            "MAPE": float(np.mean(np.abs(e) / y) * 100), "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))}


R = df["R"].values; X = df[XCOLS].values
res = {"descr": {"R_min": float(R.min()), "R_max": float(R.max()), "R_1975": R[0], "R_2001": float(df.loc[2001, "R"]),
                 "R_2022": R[-1], "argmin": int(YEARS[R.argmin()])}}

# ---- unit roots on R
res["unit_root"] = {k: {"ADF_p": float(adfuller(s, autolag="AIC")[1]), "KPSS_p": float(kpss(s, regression="c", nlags="auto")[1])}
                    for k, s in {"level": R, "diff1": np.diff(R), "diff2": np.diff(R, 2)}.items()}

# ---- hold-out 2013-2022
ho = {}
lr = LinearRegression().fit(X[TR], R[TR]); ho["LR"] = lr.predict(X[~TR]); tr_fit = {"LR": lr.predict(X[TR])}
P = [];  Ptr = []
for s in range(N_SEEDS):
    f = fit_ann(X[TR], R[TR], 42 + s); P.append(f(X[~TR])); Ptr.append(f(X[TR]))
P = np.array(P); ho["ANN"] = P.mean(0); tr_fit["ANN"] = np.mean(Ptr, 0)
seed_mape = [metr(R[~TR], p)["MAPE"] for p in P]
(sel_ho, _), _ = arima_select(R[TR]), None
ho_order = sel_ho[0]; ho["ARIMA"] = sel_ho[2].forecast(10)
ho["Naive"] = np.repeat(R[TR][-1], 10)
ho["Naive drift"] = R[TR][-1] + np.arange(1, 11) * (R[TR][-1] - R[TR][0]) / (TR.sum() - 1)
# indirect ratio in the hold-out: ARIMA/ARIMA
ha = pd.read_csv(p1ar / "arima_holdout_2013_2022.csv")
ho["Indirect ARIMA/ARIMA"] = (ha[ha.target == "NetConsumption"].sort_values("year").arima_MWh.values /
                              ha[ha.target == "GrossProduction"].sort_values("year").arima_MWh.values)
res["holdout"] = {k: metr(R[~TR], v) for k, v in ho.items()}
res["holdout_train_MAPE"] = {k: metr(R[TR], v)["MAPE"] for k, v in tr_fit.items()}
res["holdout_arima_order"] = ho_order
res["ann_seed_test_MAPE"] = [float(np.mean(seed_mape)), float(np.std(seed_mape, ddof=1))]
pd.DataFrame({"year": YEARS[~TR], "actual": R[~TR], **{k: v for k, v in ho.items()}}).to_csv(outdir / "holdout_R.csv", index=False)

# ---- full-sample fits and ARIMA
lr_full = LinearRegression().fit(X, R)
res["lr_coef"] = dict(zip(XCOLS, map(float, lr_full.coef_))); res["lr_int"] = float(lr_full.intercept_)
res["lr_full_R2"] = float(lr_full.score(X, R))
(sel, top5) = arima_select(R)
res["arima_order"] = sel[0]; res["arima_top5"] = [(o, round(a, 2)) for o, a in top5]
ar = sel[2]; res["arima_params"] = [float(v) for v in np.ravel(ar.params)]
res["arima_lb_p10"] = float(acorr_ljungbox(ar.resid[sel[0][1]:], lags=[10], return_df=True).lb_pvalue.iloc[0])
fc = ar.get_forecast(len(FUT)); ar_mean = fc.predicted_mean; ar_ci = fc.conf_int(alpha=0.05)

# ---- future: input scenario (and partial-information variant)
scen = pd.read_csv(p1 / "scenario_2023_2035.csv", index_col=0)
known = scen.copy()
for c, d in {"Population": {2023: 85325965, 2024: 85518661, 2025: 85878556},
             EP: {2023: 331148.9e3, 2024: 354570.2e3, 2025: 362992e3}}.items():
    for y, v in d.items(): known.loc[y, c] = v
fut = {"LR": lr_full.predict(scen[XCOLS].values)}; futk = {"LR": lr_full.predict(known[XCOLS].values)}
PF, PK, PFIT = [], [], []
for s in range(N_SEEDS):
    f = fit_ann(X, R, 42 + s); PF.append(f(scen[XCOLS].values)); PK.append(f(known[XCOLS].values)); PFIT.append(f(X))
PF = np.array(PF); fut["ANN"] = PF.mean(0); futk["ANN"] = np.mean(PK, 0)
res["ann_full_R2"] = metr(R, np.mean(PFIT, 0))["R2"]; res["ann_fut_sd2035"] = float(PF[:, -1].std(ddof=1))
fut["ARIMA"] = ar_mean; fut["Naive"] = np.repeat(R[-1], len(FUT))
fut["Naive drift"] = R[-1] + np.arange(1, len(FUT) + 1) * (R[-1] - R[0]) / (len(R) - 1)
a1 = pd.read_csv(p1ar / "arima_future_2023_2035.csv")
fut["Indirect ARIMA/ARIMA"] = (a1[a1.target == "NetConsumption"].sort_values("year").arima_MWh.values /
                               a1[a1.target == "GrossProduction"].sort_values("year").arima_MWh.values)
tuep_ratio = None
F = pd.DataFrame({"year": FUT, **fut, "ARIMA_lo95": ar_ci[:, 0], "ARIMA_hi95": ar_ci[:, 1],
                  "LR_known": futk["LR"], "ANN_known": futk["ANN"], "ANN_sd": PF.std(0, ddof=1)})
F.to_csv(outdir / "forecast_R_2023_2035.csv", index=False)
res["expost"] = {k: {int(y): float((F.loc[F.year == y, k].item() - a) / a * 100) for y, a in ACT_R.items()}
                 for k in list(fut) + ["LR_known", "ANN_known"]}
res["expost_pp"] = {k: {int(y): float((F.loc[F.year == y, k].item() - a) * 100) for y, a in ACT_R.items()}
                    for k in list(fut) + ["LR_known", "ANN_known"]}
res["actual_R"] = {int(k): v for k, v in ACT_R.items()}

# ---- rolling origin 2008-2015, h = 1..7 (direct models with observed inputs, ARIMA re-selected, naive)
rows = []
for o in range(2008, 2016):
    tr = YEARS <= o; te_y = list(range(o + 1, o + 8)); te = np.isin(YEARS, te_y)
    preds = {"LR": LinearRegression().fit(X[tr], R[tr]).predict(X[te]),
             "ANN": np.mean([fit_ann(X[tr], R[tr], 42 + s)(X[te]) for s in range(5)], 0),
             "ARIMA": arima_select(R[tr])[0][2].forecast(7),
             "Naive": np.repeat(R[tr][-1], 7),
             "Naive drift": R[tr][-1] + np.arange(1, 8) * (R[tr][-1] - R[tr][0]) / (tr.sum() - 1)}
    for k, v in preds.items():
        for h, (yy, pv) in enumerate(zip(te_y, v)):
            rows.append(dict(origin=o, h=h + 1, year=yy, method=k, pred=pv, actual=df.loc[yy, "R"]))
    print("origin", o, flush=True)
ro = pd.DataFrame(rows); ro["ape"] = (ro.pred - ro.actual).abs() / ro.actual * 100; ro["ae_pp"] = (ro.pred - ro.actual).abs() * 100
ro.to_csv(outdir / "rolling_R.csv", index=False)
res["rolling"] = {m: {"mean": float(g.ape.mean()), "median": float(g.ape.median()), "mean_pp": float(g.ae_pp.mean()),
                      "by_h": [float(g[g.h == h].ape.mean()) for h in range(1, 8)]} for m, g in ro.groupby("method")}
json.dump(res, open(outdir / "results_R.json", "w"), indent=1, default=lambda x: x if not isinstance(x, (np.integer, np.floating)) else float(x))
print(json.dumps({k: res[k] for k in ("descr", "unit_root", "holdout", "holdout_arima_order", "arima_order", "arima_top5", "ann_seed_test_MAPE", "expost", "rolling")}, indent=1, default=str))
print(F.round(4).to_string())
