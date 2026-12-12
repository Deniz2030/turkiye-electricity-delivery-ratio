"""Which input is responsible for own use + losses, according to the trained R models?

R = EC/EP, so L = EP*(1 - R) is the part of gross production that does not reach consumers
(own use of plants, transmission and distribution losses, and net electricity exports).
The trained models are explicit functions R = f(x1..x10): LR is linear, each ANN is a fixed composition
of its weights and biases, so derivatives are exact (automatic differentiation through the scalers).

(1) Local sensitivity at a point x: dR/dx_k, the elasticity (dR/R)/(dx_k/x_k) and the change of L in TWh
    for a 1% rise of x_k (for EP this includes the direct effect, L = EP*(1-R)). Generation shares sum to one,
    so a share is moved by +1 percentage point taken from the other sources in proportion to their shares.
(2) Path attribution (integrated gradients): the change of R between two input vectors a -> b, along a path
    of observed or planned years, is split exactly into one term per input: dR = sum_k int dR/dx_k dx_k.
    Following the real (or planned) path keeps the inputs on combinations that occurred together, which
    one-at-a-time changes of correlated inputs do not.

Usage: python loss_attribution.py <models_dir> <dataset.csv> <plan_inputs.csv> <out.json>
"""
import os, sys, json, pickle, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_scaled  # noqa: F401
import what_if as W
import tensorflow as tf, keras
tf.get_logger().setLevel("ERROR")

mdir, data_csv, plan_csv, outj = Path(sys.argv[1]) / "R", sys.argv[2], sys.argv[3], sys.argv[4]
spec = json.load(open(mdir / "spec.json")); IN = spec["inputs"]
SYM = dict(zip(IN, [f"x{i}" for i in range(1, 11)]))
NAME = dict(zip(IN, ["Gross production", "Population", "Natural gas share", "Hydro share", "Coal share",
                     "Liquid fuel share", "Renewable share", "GDP", "Imports", "Exports"]))
SH = ["EGNaturalGasRatio", "EGHydroelectricEnergyRatio", "EGCoalRatio", "EGPetrolRatio", "EGRenewableRatio"]
EPc = "Gross Production (MWh)"
LR = pickle.load(open(mdir / "lr.pkl", "rb"))
NETS = []
for s in spec["seeds"]:
    sx, sy = pickle.load(open(mdir / f"scalers_seed{s}.pkl", "rb"))
    NETS.append((keras.models.load_model(mdir / f"ann_seed{s}.keras", compile=False), sx, sy))


def ann_val_grad(Z):
    """Values (n_seeds, n) and gradients (n_seeds, n, 10) of R with respect to the raw inputs."""
    Z = np.atleast_2d(np.asarray(Z, float)); V, G = [], []
    for net, sx, sy in NETS:
        Xs = tf.constant(sx.transform(Z).astype("float32"))
        with tf.GradientTape() as t:
            t.watch(Xs); y = net(Xs, training=False)
        g = t.gradient(y, Xs).numpy().astype(float)                    # d y_scaled / d x_scaled
        V.append(sy.inverse_transform(y.numpy()).ravel())
        G.append(g * sx.scale_[None, :] / sy.scale_[0])                 # chain rule through both MinMax scalers
    return np.array(V), np.array(G)


def lr_grad():
    return np.asarray(LR.coef_, float)


# ---------- input vectors: observed 1975-2022 and plan path 2023-2035
df = pd.read_csv(data_csv).set_index("Years").astype(float)
df["R"] = df["Net Consumption (MWh)"] / df[EPc]
plan = pd.read_csv(plan_csv, index_col="year")
Xp = W.model_inputs(plan)
X = pd.concat([df[IN], Xp[IN]]); X.index = X.index.astype(int)

# check: autodiff gradient against a central difference at 2030 (steps large enough for float32 networks)
x30 = X.loc[2030].values.astype(float); _, g0 = ann_val_grad(x30); ad = g0.mean(0)[0]
fd = np.zeros(10)
for k in range(10):
    h = 0.005 if IN[k] in SH else 0.01 * abs(x30[k])
    a = x30.copy(); b = x30.copy(); a[k] += h; b[k] -= h
    fd[k] = (ann_val_grad(a)[0].mean() - ann_val_grad(b)[0].mean()) / (2 * h)
step = np.array([0.005 if c in SH else 0.01 * abs(x30[k]) for k, c in enumerate(IN)])
grad_check = float(np.max(np.abs((fd - ad) * step)))            # largest discrepancy in R units for the test step


# ---------- (1) local sensitivities
def local(year):
    x = X.loc[year].values.astype(float)
    v, g = ann_val_grad(x); v, g = v[:, 0], g[:, 0, :]                   # per seed
    gl = lr_grad(); rl = float(LR.predict(x[None, :])[0])
    ep = x[IN.index(EPc)] / 1e6                                          # TWh
    rows = {}
    for k, c in enumerate(IN):
        if c in SH:
            continue
        d = 0.01 * x[k]                                                  # +1 % of the input
        dR_a, dR_l = g[:, k] * d, gl[k] * d
        direct = 0.01 * ep * (1 - v) if c == EPc else 0.0               # L = EP(1-R): EP itself rises
        dL_a = direct - ep * (1.01 if c == EPc else 1.0) * dR_a
        dL_l = (0.01 * ep * (1 - rl) if c == EPc else 0.0) - ep * (1.01 if c == EPc else 1.0) * dR_l
        rows[c] = {"elast_ANN": float(np.mean(g[:, k] * x[k] / v)), "elast_ANN_sd": float(np.std(g[:, k] * x[k] / v, ddof=1)),
                   "elast_LR": float(gl[k] * x[k] / rl),
                   "dL_TWh_ANN": float(np.mean(dL_a)), "dL_TWh_ANN_sd": float(np.std(dL_a, ddof=1)), "dL_TWh_LR": float(dL_l),
                   "dL_indirect_TWh_ANN": float(np.mean(-ep * dR_a)), "dL_indirect_TWh_LR": float(-ep * dR_l)}
    s = np.array([x[IN.index(c)] for c in SH])
    for i, c in enumerate(SH):                                           # +1 pp to source i, others pay pro rata
        dirv = np.zeros(10); rest = s.sum() - s[i]
        for j, cj in enumerate(SH):
            dirv[IN.index(cj)] = 0.01 if j == i else -0.01 * s[j] / rest
        dR_a, dR_l = g @ dirv, gl @ dirv
        rows[c] = {"share": float(s[i]), "dR_ANN": float(np.mean(dR_a)), "dR_ANN_sd": float(np.std(dR_a, ddof=1)), "dR_LR": float(dR_l),
                   "dL_TWh_ANN": float(np.mean(-ep * dR_a)), "dL_TWh_ANN_sd": float(np.std(-ep * dR_a, ddof=1)), "dL_TWh_LR": float(-ep * dR_l)}
    return {"R_ANN": float(v.mean()), "R_LR": rl, "EP_TWh": ep, "L_TWh_ANN": float(ep * (1 - v.mean())), "inputs": rows}


LOCAL = {y: local(y) for y in (2022, 2025, 2030, 2035)}


# ---------- (2) path attribution (integrated gradients along consecutive years)
def attribute(years, m=64):
    tot_a = np.zeros((len(NETS), 10)); tot_l = np.zeros(10)
    for y0, y1 in zip(years[:-1], years[1:]):
        a, b = X.loc[y0].values.astype(float), X.loc[y1].values.astype(float)
        al = (np.arange(m) + 0.5) / m                                    # midpoint rule
        Z = a[None, :] + al[:, None] * (b - a)[None, :]
        _, G = ann_val_grad(Z)                                           # seeds x m x 10
        tot_a += G.mean(1) * (b - a)[None, :]
        tot_l += lr_grad() * (b - a)
    fa = ann_val_grad(X.loc[[years[0], years[-1]]].values)[0]
    dRa = fa[:, 1] - fa[:, 0]
    dRl = float(LR.predict(X.loc[[years[-1]]].values)[0] - LR.predict(X.loc[[years[0]]].values)[0])
    out = {"from": int(years[0]), "to": int(years[-1]), "dR_ANN": float(dRa.mean()), "dR_LR": dRl,
           "completeness_err_ANN": float(np.max(np.abs(tot_a.sum(1) - dRa))), "completeness_err_LR": float(abs(tot_l.sum() - dRl)),
           "contrib": {c: {"ANN": float(tot_a[:, k].mean()), "ANN_sd": float(tot_a[:, k].std(ddof=1)), "LR": float(tot_l[k])}
                       for k, c in enumerate(IN)}}
    out["contrib_mix"] = {m_: float(sum(out["contrib"][c][m_] for c in SH)) for m_ in ("ANN", "LR")}
    return out


PATHS = {"history_1975_2022": attribute(list(range(1975, 2023))),
         "history_2012_2022": attribute(list(range(2012, 2023))),
         "plan_2022_2035": attribute(list(range(2022, 2036)))}

out = {"grad_check_max_rel_err": grad_check, "symbols": SYM, "names": NAME, "local": LOCAL, "paths": PATHS,
       "observed_R": {"1975": float(df.loc[1975, "R"]), "2012": float(df.loc[2012, "R"]), "2022": float(df.loc[2022, "R"])}}
json.dump(out, open(outj, "w"), indent=1)

pd.set_option("display.width", 220)
print("gradient check: max |autodiff - central difference| x step, in R units:", f"{grad_check:.1e}")
for y, L in LOCAL.items():
    print(f"\n== {y}: R_ANN={L['R_ANN']:.4f} R_LR={L['R_LR']:.4f} EP={L['EP_TWh']:.1f} TWh L={L['L_TWh_ANN']:.1f} TWh")
    t = pd.DataFrame({f"{SYM[c]} {NAME[c]}": v for c, v in L["inputs"].items()}).T
    print(t.round(4).to_string())
for k, P in PATHS.items():
    print(f"\n== {k}: dR ANN {P['dR_ANN']:+.4f} LR {P['dR_LR']:+.4f}  (completeness err ANN {P['completeness_err_ANN']:.1e}, LR {P['completeness_err_LR']:.1e})")
    t = pd.DataFrame({f"{SYM[c]} {NAME[c]}": v for c, v in P["contrib"].items()}).T
    print(t.round(4).to_string()); print("generation mix total:", {k2: round(v, 4) for k2, v in P["contrib_mix"].items()})
