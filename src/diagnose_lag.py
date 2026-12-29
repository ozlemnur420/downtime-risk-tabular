import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

df = pd.read_csv("data/processed/features_full.csv", parse_dates=["datetime"])
fail = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
df = pd.get_dummies(df, columns=["model"], dtype=int)

REF = pd.Timestamp("2015-01-01")
HORIZON = 24
LAGS = [0, 24, 72, 168]
MAXLAG = max(LAGS)

df["t_h"] = ((df["datetime"] - REF).dt.total_seconds() // 3600).astype(int)
fail["t_h"] = ((fail["datetime"] - REF).dt.total_seconds() // 3600).astype(int)
events = {m: np.sort(g["t_h"].unique()) for m, g in fail.groupby("machineID")}

def make_y(lag):
    y = np.zeros(len(df), dtype=int)
    for m, idx in df.groupby("machineID").indices.items():
        ev = events.get(m, np.array([], dtype=int))
        t = df["t_h"].values[idx]
        lo = np.searchsorted(ev, t + lag, side="right")
        hi = np.searchsorted(ev, t + lag + HORIZON, side="right")
        y[idx] = (hi > lo).astype(int)
    return y

for lag in LAGS:
    df[f"y_lag{lag}"] = make_y(lag)

# Tüm denemelerde aynı satırlar kullanılsın
df = df[df["t_h"] + MAXLAG + HORIZON <= df["t_h"].max()].copy()

GAP = pd.Timedelta(hours=MAXLAG + HORIZON)
train_end = pd.Timestamp("2015-09-01")
val_end = pd.Timestamp("2015-11-01")
train = df[df["datetime"] < train_end - GAP]
val = df[(df["datetime"] >= train_end) & (df["datetime"] < val_end - GAP)]

all_cols = [c for c in df.columns
            if c not in ["datetime", "machineID", "y", "t_h"] and not c.startswith("y_lag")]
err_cols = [c for c in all_cols if c.startswith("error")]
days_cols = [c for c in all_cols if c.startswith("days_since")]
tele_cols = [c for c in all_cols
             if c.split("_")[0] in ("volt", "rotate", "pressure", "vibration")]
no_err = [c for c in all_cols if c not in err_cols]

def run(cols, target):
    m = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=42)
    m.fit(train[cols], train[target])
    p = m.predict_proba(val[cols])[:, 1]
    return average_precision_score(val[target], p)

print("Pozitif oran (doğrulama): %.2f%%\n" % (100 * val["y_lag24"].mean()))

print("1) Uyarı süresi taraması (hata özellikleri OLMADAN):")
for lag in LAGS:
    print("   %3d saat ileriden başlayan 24 saatlik pencere -> PR-AUC: %.4f"
          % (lag, run(no_err, f"y_lag{lag}")))

print("\n2) 24 saat uyarı süresinde özellik grupları:")
for name, cols in {
    "Sadece telemetri": tele_cols,
    "Sadece days_since": days_cols,
    "Telemetri + days_since": tele_cols + days_cols,
}.items():
    print("   %-24s PR-AUC: %.4f" % (name, run(cols, "y_lag24")))