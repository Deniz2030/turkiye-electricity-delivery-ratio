"""Exact decomposition of R into own use, transmission losses, distribution losses and net trade (Eq. 2), 1993-2024,
and Fig. 1 of the article: (a) R 1975-2022 with the official 2023-2024 values, (b) the components of 1 - R, 1993-2024.

Because R = 1 - OU/EP - TL/EP - DL/EP - (EX - IM)/EP holds year by year, the change of R between two years is the
sum of the changes of the four shares, with no residual. Long-run elasticities of each component with respect to
gross production are slopes of log(component) on log(EP), 1993-2024.

Usage: python balance_decomposition.py <teias_balance.csv> <dataset.csv> <figdir> <out.json>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

bal_csv, data_csv, figdir, outj = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
figdir.mkdir(parents=True, exist_ok=True)
b = pd.read_csv(bal_csv).set_index("year")
EP = b.gross_production_GWh
resid = EP + b.imports_GWh - b.exports_GWh - b.transmission_loss_GWh - b.distribution_loss_GWh - b.net_consumption_GWh
closure = float((resid - b.internal_consumption_GWh).abs().dropna().max())
b["internal_consumption_GWh"] = b.internal_consumption_GWh.fillna(resid)      # 2023-2024: own use from Eq. (1)
S = pd.DataFrame({"OU": b.internal_consumption_GWh / EP, "TL": b.transmission_loss_GWh / EP,
                  "DL": b.distribution_loss_GWh / EP, "NX": (b.exports_GWh - b.imports_GWh) / EP})
S["R"] = b.net_consumption_GWh / EP
assert np.allclose(1 - S[["OU", "TL", "DL", "NX"]].sum(axis=1), S["R"], atol=1e-6)

PER = [(1993, 2000), (2000, 2022), (2012, 2022), (2022, 2024), (2023, 2024)]
dec = {f"{a}-{c}": {"dR": float(S.loc[c, "R"] - S.loc[a, "R"]),
                    **{k: float(-(S.loc[c, k] - S.loc[a, k])) for k in ("OU", "TL", "DL", "NX")}} for a, c in PER}
el = {k: float(np.polyfit(np.log(EP), np.log(b[col]), 1)[0]) for k, col in
      [("OU", "internal_consumption_GWh"), ("TL", "transmission_loss_GWh"), ("DL", "distribution_loss_GWh")]}
L = EP - b.net_consumption_GWh
el["L"] = float(np.polyfit(np.log(EP), np.log(L), 1)[0])
lev = {int(y): {k: float(100 * S.loc[y, k]) for k in S.columns} for y in S.index}
out = {"closure_max_GWh": closure, "periods": dec, "elasticity_vs_EP_1993_2024": el, "levels_pct": lev,
       "DL_max": {"year": int(S.DL.idxmax()), "pct": float(100 * S.DL.max())},
       "imports_GWh": {int(y): float(b.loc[y, "imports_GWh"]) for y in (2022, 2023, 2024)},
       "exports_GWh": {int(y): float(b.loc[y, "exports_GWh"]) for y in (2022, 2023, 2024)}}
json.dump(out, open(outj, "w"), indent=1)

# ---- Fig. 1 (two panels)
df = pd.read_csv(data_csv).set_index("Years")
R = df["Net Consumption (MWh)"] / df["Gross Production (MWh)"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.2, 6.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.15]})
ax.axvspan(1975.5, 1979.5, color=GRID, alpha=0.8, lw=0)
ax.text(1977.5, 0.775, "1976–1979\nestimated", ha="center", fontsize=8, color=INK2)
ax.plot(R.index, R.values, color=INK, lw=2, label="Ratio R, 1975–2022")
ax.plot([2023, 2024], S.loc[[2023, 2024], "R"], lw=0, marker="D", ms=6, color=INK, markerfacecolor="white",
        markeredgewidth=1.6, label="Official 2023–2024")
ax.set_ylabel("Net consumption /\ngross production"); ax.set_ylim(0.76, 0.92); ax.legend(loc="upper right", fontsize=8.5)
ax.text(-0.11, 1.02, "(a)", transform=ax.transAxes, fontsize=11, fontweight="bold")
COL = {"DL": ("#c0392b", "-", "Distribution losses DL/EP"), "OU": ("#2a78d6", "--", "Own use OU/EP"),
       "TL": ("#1baf7a", "-.", "Transmission losses TL/EP"), "NX": ("#8a8984", ":", "Net exports (EX − IM)/EP")}
for k, (c, ls, lab) in COL.items():
    bx.plot(S.index, 100 * S[k], color=c, ls=ls, lw=1.8, label=lab)
bx.plot(S.index, 100 * (1 - S["R"]), color=INK, lw=2.2, label="Total 1 − R")
bx.axhline(0, color=INK2, lw=0.8)
bx.set_ylabel("Percentage of gross production"); bx.set_xlabel("Year")
bx.set_xlim(1974, 2025.5); bx.set_ylim(-4, 27)
bx.legend(loc="upper left", fontsize=8, ncol=1, bbox_to_anchor=(0.0, 1.0))
bx.text(-0.11, 1.02, "(b)", transform=bx.transAxes, fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(figdir / "fig_ratio_components.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
fig.savefig(figdir / "fig_ratio_components.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)
print("closure", closure); print(pd.DataFrame(dec).T.round(4).to_string()); print("elasticities", {k: round(v, 2) for k, v in el.items()})
