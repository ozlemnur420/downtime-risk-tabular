import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

df = pd.read_csv("data/processed/features_full.csv", parse_dates=["datetime"])
fail = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
df = pd.get_dummies(df, columns=["model"], dtype=int)

REF = pd.Timestamp("2015-01-01")
LAG, HORIZON = 24, 24  # hedef pencere: (t+LAG, t+LAG+HORIZON] saat

df["t_h"] = ((df["datetime"] - REF).dt.total_seconds() // 3600).astype(int)
fail["t_h"] = ((fail["datetime"] - REF).dt.total_seconds() // 3600).astype(int)
events = {m: np.sort(g["t_h"].unique()) for m, g in fail.groupby("machineID")}

y = np.zeros(len(df), dtype=int)
for m, idx in df.groupby("machineID").indices.items():
    ev = events.get(m, np.array([], dtype=int))
    t = df["t_h"].values[idx]
    lo = np.searchsorted(ev, t + LAG, side="right")
    hi = np.searchsorted(ev, t + LAG + HORIZON, side="right")
    y[idx] = (hi > lo).astype(int)
df["y_lead"] = y

# Penceresi verinin sonunu aşan satırlar eksik etiketlidir, at
last_h = df["t_h"].max()
df = df[df["t_h"] + LAG + HORIZON <= last_h].copy()

GAP = pd.Timedelta(hours=LAG + HORIZON)
train_end = pd.Timestamp("2015-09-01")
val_end = pd.Timestamp("2015-11-01")
train = df[df["datetime"] < train_end - GAP]
val = df[(df["datetime"] >= train_end) & (df["datetime"] < val_end - GAP)]

all_cols = [c for c in df.columns if c not in ["datetime", "machineID", "y", "y_lead", "t_h"]]
err_cols = [c for c in all_cols if "count_24h" in c and c.startswith("error")]
no_err = [c for c in all_cols if c not in err_cols]

print("Pozitif oran (eğitim): %.2f%%  (doğrulama): %.2f%%"
      % (100 * train["y_lead"].mean(), 100 * val["y_lead"].mean()))
print("Rastgele referans PR-AUC: %.4f\n" % val["y_lead"].mean())

for name, cols in {"Tüm özellikler": all_cols, "Hata özellikleri OLMADAN": no_err}.items():
    m = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=42)
    m.fit(train[cols], train["y_lead"])
    p = m.predict_proba(val[cols])[:, 1]
    print("%-26s PR-AUC: %.4f" % (name, average_precision_score(val["y_lead"], p)))