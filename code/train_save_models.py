"""Train the full-sample (1975-2022) LR models and ten-seed ANN ensembles exactly as in the forecasting pipeline
(seeds 42..51) and save them, so that forecasts for user-defined inputs can be computed without retraining.

Usage: python train_save_models.py <dataset.csv> <models_dir> [R]
Writes <models_dir>/<model>/lr.pkl, ann_seed<k>.keras, scalers_seed<k>.pkl and spec.json.
"""
import os, sys, json, pickle, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_scaled import ScaledLR
from sklearn.preprocessing import MinMaxScaler

data_csv, out = Path(sys.argv[1]), Path(sys.argv[2])
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else None
df = pd.read_csv(data_csv).set_index("Years").astype(float)
EP, EC = "Gross Production (MWh)", "Net Consumption (MWh)"
SRC = {"EGNaturalGasRatio": "EG- Natural Gas (MWh)", "EGHydroelectricEnergyRatio": "EG- Hydroelectric Energy (MWh)",
       "EGCoalRatio": "EG- Coal and Derivatives (MWh)", "EGPetrolRatio": "EG- Liquid Fuel (MWh)",
       "EGRenewableRatio": "EG- Renewable Energy and Waste (MWh)"}
for r, c in SRC.items():
    df[r] = df[c] / df[EP]
df["R"] = df[EC] / df[EP]
SECT = [c for c in df.columns if c.startswith("EC- ")]
SH = list(SRC)
UNITS = [256, 128, 64, 32, 16]
MODELS = {"R": dict(X=[EP, "Population"] + SH + ["GDP", "Import", "Export"], y="R",
                    acts=["tanh", "linear", "tanh", "tanh", "linear"], epochs=235, batch=16)}
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Input
for name, spec in MODELS.items():
    if ONLY and name not in ONLY:
        continue
    d = out / name; d.mkdir(parents=True, exist_ok=True)
    X, y = df[spec["X"]].values, df[spec["y"]].values
    pickle.dump(ScaledLR().fit(X, y), open(d / "lr.pkl", "wb"))
    for k in range(10):
        seed = 42 + k
        tf.keras.utils.set_random_seed(seed)
        sx, sy = MinMaxScaler().fit(X), MinMaxScaler().fit(y.reshape(-1, 1))
        m = Sequential([Input((X.shape[1],))] + [Dense(u, activation=a) for u, a in zip(UNITS, spec["acts"])] + [Dense(1)])
        m.compile(optimizer="adam", loss="mean_squared_error")
        m.fit(sx.transform(X), sy.transform(y.reshape(-1, 1)), epochs=spec["epochs"], batch_size=spec["batch"], verbose=0)
        m.save(d / f"ann_seed{seed}.keras"); pickle.dump((sx, sy), open(d / f"scalers_seed{seed}.pkl", "wb"))
    json.dump({"inputs": spec["X"], "target": spec["y"], "train_years": [int(df.index.min()), int(df.index.max())],
               "seeds": list(range(42, 52))}, open(d / "spec.json", "w"), indent=1)
    print(name, "saved", flush=True)
