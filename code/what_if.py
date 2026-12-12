"""What-if forecasts with the trained models: change any input for any year and get the forecasts at once.

Usage:
  python what_if.py <models_dir> <plan_inputs.csv> [changes.csv] [out.csv]

plan_inputs.csv  the plan-based input path 2023-2035 (from make_plan_inputs.py).
changes.csv      optional; columns: year, variable, value. Each row replaces one value of plan_inputs.csv, e.g.
                     year,variable,value
                     2029,Population,87500000
                     2029,Nuclear (TWh),20
                 `variable` is a column name of plan_inputs.csv. Generation by source is given in TWh; the models use
                 the shares of coal, natural gas, hydro, liquid fuels and wind/solar/other renewables in non-nuclear
                 generation, so changing a source in TWh changes these shares (nuclear output itself is not a model
                 input, as Türkiye had no nuclear generation in 1975-2022).

Prints and optionally saves, for every year, the forecasts of the models found in <models_dir>
(R: net consumption / gross production), LR and ten-seed ANN mean.
"""
import os, sys, json, pickle, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_scaled  # noqa: F401  (needed to unpickle the LR models)

mdir = None


def model_inputs(P):
    X = P.copy()
    src = {"EGCoalRatio": "Coal (TWh)", "EGNaturalGasRatio": "Natural gas (TWh)", "EGHydroelectricEnergyRatio": "Hydro (TWh)",
           "EGPetrolRatio": "Liquid fuels (TWh)", "EGRenewableRatio": "Wind, solar and other renewables (TWh)"}
    tot = sum(X[c] for c in src.values())
    for r, c in src.items():
        X[r] = X[c] / tot
    return X


def forecast(P, models=("R",)):
    import tensorflow as tf, keras
    tf.get_logger().setLevel("ERROR")
    X = model_inputs(P); out = pd.DataFrame(index=P.index)
    for m in models:
        d = mdir / m
        if not d.exists():
            continue
        spec = json.load(open(d / "spec.json")); Z = X[spec["inputs"]].values
        k = 1.0
        out[f"{m} LR"] = pickle.load(open(d / "lr.pkl", "rb")).predict(Z) / k
        preds = []
        for s in spec["seeds"]:
            sx, sy = pickle.load(open(d / f"scalers_seed{s}.pkl", "rb"))
            net = keras.models.load_model(d / f"ann_seed{s}.keras", compile=False)
            preds.append(sy.inverse_transform(np.asarray(net(sx.transform(Z).astype('float32'), training=False))).ravel() / k)
        out[f"{m} ANN"] = np.mean(preds, axis=0); out[f"{m} ANN sd"] = np.std(preds, axis=0, ddof=1)
    return out


def load(plan_csv, changes_csv=None):
    plan = pd.read_csv(plan_csv, index_col="year")
    if changes_csv not in (None, "", "-"):
        for _, r in pd.read_csv(changes_csv).iterrows():
            assert r["variable"] in plan.columns, f"unknown variable: {r['variable']}"
            assert int(r["year"]) in plan.index, f"year outside 2023-2035: {r['year']}"
            plan.loc[int(r["year"]), r["variable"]] = float(r["value"])
    return plan


if __name__ == "__main__":
    mdir = Path(sys.argv[1])
    plan = load(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    res = forecast(plan)
    pd.set_option("display.width", 200)
    print("Ratio R\n" + res.round(3).to_string())
    if len(sys.argv) > 4:
        res.to_csv(sys.argv[4])
