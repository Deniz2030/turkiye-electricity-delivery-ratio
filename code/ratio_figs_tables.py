"""Figures, tables and robustness summary of the article (ratio R = net consumption / gross production).
Usage: python ratio_figs_tables.py <dataset.csv> <out3_dir> <figdir> <tables.json> <robustness.json>
<out3_dir> must contain ratio/, ratio_lo/, ratio_hi/ and ratio_1980/ from ratio_pipeline.py."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

data_csv, O, figdir, out_t, out_r = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
figdir.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(data_csv).set_index("Years")
EP, EC = "Gross Production (MWh)", "Net Consumption (MWh)"
R = df[EC] / df[EP]
ACT = {2023: 289371.7 / 331148.9, 2024: 308673.9 / 354570.2}

# ---- accounting decomposition (GWh): TEDAŞ distribution sector reports 2021-2025 (TEİAŞ balance data);
#      own use 2024 derived as residual of Eq. (1)
D = pd.DataFrame({
    "EP": [306703.1, 334723.1, 328379.3, 331148.9, 354570.2],
    "Imp": [1889.5, 2334.5, 6438.8, 6094.4, 2681.6],
    "Exp": [2483.6, 4186.4, 3713.0, 2075.8, 3671.9],
    "Own": [14039.0, 15183.1, 15461.8, 16201.9, np.nan],
    "TL": [4956.5, 5368.8, 5417.1, 5600.9, 6024.6],
    "DL": [24411.4, 25627.8, 23650.0, 23993.0, 22062.1],
    "Net": [262702.1, 286691.5, 286576.3, 289371.7, 308673.9]}, index=[2020, 2021, 2022, 2023, 2024])
D.loc[2024, "Own"] = D.loc[2024, "EP"] + D.loc[2024, "Imp"] - D.loc[2024, "Exp"] - D.loc[2024, "TL"] - D.loc[2024, "DL"] - D.loc[2024, "Net"]
D["check"] = D.EP + D.Imp - D.Exp - D.Own - D.TL - D.DL - D.Net
dec = [[int(y), (r.Imp - r.Exp) / r.EP * 100, -r.Own / r.EP * 100, -r.TL / r.EP * 100, -r.DL / r.EP * 100, r.Net / r.EP]
       for y, r in D.iterrows()]
T = {"decomp": dec, "decomp_check_max_GWh": float(D.check.abs().max())}

# ---- results of the four runs
def load(tag):
    p = O / tag
    return json.load(open(p / "results_R.json")), pd.read_csv(p / "forecast_R_2023_2035.csv")
RES = {k: load(t) for k, t in [("base", "ratio"), ("lo", "ratio_lo"), ("hi", "ratio_hi"), ("s1980", "ratio_1980")]}
res, F = RES["base"]

def cross(series, years):
    a = np.where(np.asarray(series) > 1)[0]
    return int(years[a[0]]) if len(a) else None

T["fc"] = [[int(r.year), r.LR, r.ANN, r.ARIMA, r.ARIMA_lo95, r.ARIMA_hi95, r.Naive, r["Indirect ARIMA/ARIMA"]] for _, r in F.iterrows()]
T["cross"] = {k: cross(F[k], F.year.values) for k in ("LR", "ANN", "ARIMA", "Indirect ARIMA/ARIMA")}
T["R_series"] = {int(y): float(v) for y, v in R.items()}
T["R_actual"] = {int(k): v for k, v in ACT.items()}
T["ho_years"] = list(range(2013, 2023))
_as = json.load(open(O / "arima" / "arima_summary.json"))
T["arima_levels"] = {"EP": _as["GrossProduction"]["selected_order_full"], "EC": _as["NetConsumption"]["selected_order_full"]}
_ro = pd.read_csv(O / "ratio" / "rolling_R.csv")
_ho = pd.read_csv(O / "ratio" / "holdout_R.csv")
T["ho_pe"] = {m: [float(v) for v in (_ho[m] - _ho.actual) / _ho.actual * 100] for m in ("LR", "ANN", "ARIMA")}
T["ro_by_origin"] = {m: {int(o): float(v) for o, v in g.groupby("origin").ape.mean().items()} for m, g in _ro.groupby("method")}

# ---- style
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = {"LR": "#2a78d6", "ANN": "#eb6834", "ARIMA": "#1baf7a", "Naive": "#8a8984", "Naive drift": "#8a8984"}
LS = {"LR": "-", "ANN": "--", "ARIMA": "-.", "Naive": ":", "Naive drift": (0, (1, 3))}
MK = {"LR": "o", "ANN": "s", "ARIMA": "^", "Naive": "D", "Naive drift": "x"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

# Fig 1: R 1975-2022 + official 2023-2024; 1976-1979 estimated
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.axvspan(1975.5, 1979.5, color=GRID, alpha=0.8, lw=0)
ax.text(1977.5, 0.775, "1976–1979\nestimated", ha="center", fontsize=8, color=INK2)
ax.plot(R.index, R.values, color=INK, lw=2, label="Ratio R, 1975–2022")
ax.plot(list(ACT), list(ACT.values()), lw=0, marker="D", ms=6, color=INK, markerfacecolor="white", markeredgewidth=1.6, label="Official 2023–2024")
ax.set_xlabel("Year"); ax.set_ylabel("Net consumption / gross production")
ax.set_xlim(1974, 2025.5); ax.set_ylim(0.76, 0.92); ax.legend(loc="upper right", fontsize=8.5)
fig.tight_layout(); fig.savefig(figdir / "fig_ratio.png", dpi=300); plt.close(fig)

# Fig 4: rolling-origin MAPE by horizon
fig, ax = plt.subplots(figsize=(6.0, 3.6))
for m in ("LR", "ANN", "ARIMA", "Naive", "Naive drift"):
    ax.plot(range(1, 8), res["rolling"][m]["by_h"], color=C[m], ls=LS[m], marker=MK[m], ms=4, lw=2,
            label={"Naive": "Naive (no change)"}.get(m, m))
ax.set_xlabel("Forecast horizon (years)"); ax.set_ylabel("Mean absolute percentage error (%)")
ax.set_xticks(range(1, 8)); ax.legend(loc="upper left", fontsize=8.5)
fig.tight_layout(); fig.savefig(figdir / "fig_rolling.png", dpi=300); plt.close(fig)

# Fig 5: forecasts 2023-2035 (direct models + indirect ARIMA/ARIMA)
fig, ax = plt.subplots(figsize=(7.2, 4.0))
h = R.loc[2005:]
ax.plot(h.index, h.values, color=INK, lw=2, label="Observed 2005–2022")
ax.plot(list(ACT), list(ACT.values()), lw=0, marker="D", ms=6, color=INK, markerfacecolor="white", markeredgewidth=1.6, label="Official 2023–2024")
ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.text(2012, 1.003, "R = 1", fontsize=7.5, color=INK2, va="bottom", ha="center")
ax.axvline(2022.5, color=INK2, lw=0.8, ls=(0, (2, 3)))
ax.fill_between(F.year, F.ARIMA_lo95, F.ARIMA_hi95, color=C["ARIMA"], alpha=0.13, lw=0, label="ARIMA 95% PI")
for m in ("LR", "ANN", "ARIMA"):
    ax.plot(F.year, F[m], color=C[m], ls=LS[m], marker=MK[m], ms=4, lw=2, label=m)
ax.plot(F.year, F["Naive"], color=C["Naive"], ls=LS["Naive"], lw=2, label="Naive (no change)")
ax.plot(F.year, F["Indirect ARIMA/ARIMA"], color="#7a4fc4", ls=(0, (5, 1.5, 1, 1.5)), marker="v", ms=4, lw=1.8,
        label="Indirect: ARIMA(EC) / ARIMA(EP)")
ax.set_xlabel("Year"); ax.set_ylabel("Net consumption / gross production"); ax.set_xlim(2004.5, 2035.5)
ymax = max(1.02, float(np.nanmax(F[["LR", "ANN", "ARIMA_hi95", "Indirect ARIMA/ARIMA"]].values)) + 0.01)
ax.set_ylim(0.70, ymax)
ax.legend(loc="lower left", fontsize=7.6, ncol=2)
fig.tight_layout(); fig.savefig(figdir / "fig_forecasts.png", dpi=300); plt.close(fig)

# ---- back-test of the interpolation used for 1976-1979, on years with official values (1980-2022)
bt = []
for s in range(1980, 2018):
    e = s + 5
    for k in range(1, 5):
        y = s + k
        est = R[s] + (R[e] - R[s]) * k / 5
        bt.append(dict(start=s, year=y, err=(est - R[y]) * 100, ape=abs(est - R[y]) / R[y] * 100))
bt = pd.DataFrame(bt)
BT = {"n": int(len(bt)), "mae": float(bt.err.abs().mean()), "median": float(bt.err.abs().median()),
      "p90": float(bt.err.abs().quantile(0.9)), "max": float(bt.err.abs().max()), "mape": float(bt.ape.mean()),
      "mae_1980s": float(bt[bt.start < 1990].err.abs().mean()), "mae_after": float(bt[bt.start >= 1990].err.abs().mean()),
      "bias": float(bt.err.mean()), "R7679": [round(float(R[y]), 4) for y in range(1975, 1981)]}

# ---- correlations: lower triangle 1975-2022, upper 1980-2022
src = {"Gas sh.": "EG- Natural Gas (MWh)", "Hydro sh.": "EG- Hydroelectric Energy (MWh)", "Coal sh.": "EG- Coal and Derivatives (MWh)",
       "Liquid sh.": "EG- Liquid Fuel (MWh)", "Renew. sh.": "EG- Renewable Energy and Waste (MWh)"}
V = pd.DataFrame({"EP": df[EP], "Pop": df["Population"], **{k: df[c] / df[EP] for k, c in src.items()},
                  "GDP": df["GDP"], "Import": df["Import"], "Export": df["Export"], "R": R})
C75, C80 = V.corr(), V.loc[1980:].corr()
lab = list(V.columns); n = len(lab)
trend = ["EP", "Pop", "GDP", "Import", "Export"]
pairs = [(a, b) for i, a in enumerate(lab) for b in lab[i + 1:]]
diffs = {f"{a} with {b}": abs(C80.loc[a, b] - C75.loc[a, b]) for a, b in pairs}
tp = [(a, b) for i, a in enumerate(trend) for b in trend[i + 1:]]
rR75 = C75["R"].drop("R")
CORR = {"mean_absdiff": float(np.mean(list(diffs.values()))), "max_absdiff": float(max(diffs.values())),
        "max_pair": max(diffs, key=diffs.get),
        "trend_min_pair": float(min(min(C75.loc[a, b], C80.loc[a, b]) for a, b in tp)),
        "trend_R_absmax": float(max(C75.loc[trend, "R"].abs().max(), C80.loc[trend, "R"].abs().max())),
        "trend_R_absmax75": float(C75.loc[trend, "R"].abs().max()),
        "R_top2": [(k, round(float(rR75[k]), 3)) for k in rR75.abs().sort_values(ascending=False).index[:3]],
        "gas75": float(C75.loc["Gas sh.", "R"]), "liq75": float(C75.loc["Liquid sh.", "R"]),
        "trend_shift": {t: float(C80.loc[t, "R"] - C75.loc[t, "R"]) for t in trend}}
CORR["trend_shift_min"] = min(CORR["trend_shift"].values()); CORR["trend_shift_max"] = max(CORR["trend_shift"].values())

M = np.full((n, n), np.nan)
for i in range(n):
    for j in range(n):
        if i > j: M[i, j] = C75.iloc[i, j]
        elif i < j: M[i, j] = C80.iloc[i, j]
        else: M[i, j] = 1.0   # diagonal: r of a variable with itself
fig, ax = plt.subplots(figsize=(6.6, 6.0))
ax.grid(False)
im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(0, -1, 1))
for i in range(n):
    for j in range(n):
        v = M[i, j]; s = "1.00" if i == j else "1.0" if v >= 0.995 else ("−1.0" if v <= -0.995 else f"{v:.2f}".replace("-", "−"))
        ax.text(j, i, s, ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else INK)
SYM = {"EP": "Gross production (x$_{1}$)", "Pop": "Population (x$_{2}$)", "Gas sh.": "Natural gas share (x$_{3}$)",
       "Hydro sh.": "Hydro share (x$_{4}$)", "Coal sh.": "Coal share (x$_{5}$)", "Liquid sh.": "Liquid fuel share (x$_{6}$)",
       "Renew. sh.": "Renewable share (x$_{7}$)", "GDP": "GDP (x$_{8}$)", "Import": "Imports (x$_{9}$)",
       "Export": "Exports (x$_{10}$)", "R": "R (y)"}   # symbols of the model table in the article
ax.set_xticks(range(n)); ax.set_yticks(range(n))
ax.set_xticklabels([SYM[c] for c in lab], rotation=50, ha="right", fontsize=7.5); ax.set_yticklabels([SYM[c] for c in lab], fontsize=7.5)
ax.get_xticklabels()[-1].set_fontweight("bold"); ax.get_yticklabels()[-1].set_fontweight("bold")
for sp in ax.spines.values(): sp.set_visible(False)
ax.text(-.5, -.8, "lower triangle: 1975–2022", ha="left", fontsize=8, color=INK2)
ax.text(n - .5, -.8, "upper triangle: 1980–2022", ha="right", fontsize=8, color=INK2)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Pearson r", fontsize=8); cb.ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(figdir / "fig_heatmap.png", dpi=300, bbox_inches="tight", pad_inches=0.04); fig.savefig(figdir / "fig_heatmap.pdf", bbox_inches="tight", pad_inches=0.04); plt.close(fig)

# ---- robustness summary of the four runs
def summ(rj, Fx):
    ab = lambda k: (abs(rj["expost"][k]["2023"]) + abs(rj["expost"][k]["2024"])) / 2
    f35 = Fx[Fx.year == 2035].iloc[0]
    return {"arima_order": rj["arima_order"], "ho_order": rj["holdout_arima_order"],
            "ho": {k: rj["holdout"][k]["MAPE"] for k in ("ARIMA", "LR", "ANN", "Naive", "Naive drift")},
            "ro": {k: rj["rolling"][k]["mean"] for k in ("ARIMA", "LR", "ANN", "Naive", "Naive drift")},
            "ep": {k: ab(k) for k in ("ARIMA", "LR", "ANN", "Naive")},
            "a35": float(f35.ARIMA), "lo35": float(f35.ARIMA_lo95), "hi35": float(f35.ARIMA_hi95),
            "lr35": float(f35.LR), "ann35": float(f35.ANN), "lrcross": cross(Fx.LR, Fx.year.values),
            "anncross": cross(Fx.ANN, Fx.year.values)}
SC = {k: summ(*v) for k, v in RES.items()}
ha = [s["ho"]["ARIMA"] for s in SC.values()]; a35 = [s["a35"] for s in SC.values()]
CORR.update({"ho_arima_spread": float(max(ha) - min(ha)), "a35_min": float(min(a35)), "a35_max": float(max(a35))})
json.dump(T, open(out_t, "w"), indent=1)
json.dump({"sc": SC, "corr": CORR, "bt": BT}, open(out_r, "w"), indent=1, default=str)
print(pd.DataFrame(dec, columns=["year", "net_trade_%", "own_use_%", "trans_loss_%", "dist_loss_%", "R"]).round(3).to_string(index=False))
print("BT", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in BT.items()})
print("CORR", json.dumps(CORR, default=str))
for k, s in SC.items(): print(k, json.dumps(s, default=lambda x: round(x, 4) if isinstance(x, float) else x))
print("cross", T["cross"])
