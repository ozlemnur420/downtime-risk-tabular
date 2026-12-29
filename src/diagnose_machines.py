import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

df = pd.read_csv("data/processed/features_full.csv", parse_dates=["datetime"])
fail = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
df = pd.get_dummies(df, columns=["model"], dtype=int)

REF = pd.Timestamp("2015-01-01")
LAG, HORIZON = 24, 24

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
df = df[df["t_h"] + LAG + HORIZON <= df["t_h"].max()].copy()

# Makineleri rastgele ikiye böl: 70 "tanıdık", 30 "yeni"
rng = np.random.RandomState(42)
ids = rng.permutation(df["machineID"].unique())
seen, new = set(ids[:70]), set(ids[70:])

GAP = pd.Timedelta(hours=LAG + HORIZON)
train_end = pd.Timestamp("2015-09-01")
val_end = pd.Timestamp("2015-11-01")
is_train_time = df["datetime"] < train_end - GAP
is_val_time = (df["datetime"] >= train_end) & (df["datetime"] < val_end - GAP)

train = df[is_train_time & df["machineID"].isin(seen)]
sets = {
    "A) tanıdık makine, gelecek dönem": df[is_val_time & df["machineID"].isin(seen)],
    "B) YENİ makine, gelecek dönem": df[is_val_time & df["machineID"].isin(new)],
    "C) YENİ makine, eğitimle aynı dönem": df[is_train_time & df["machineID"].isin(new)],
}

base = [c for c in df.columns
        if c not in ["datetime", "machineID", "y", "y_lead", "t_h"]
        and not c.startswith("error")]
meta = [c for c in base if c == "age" or c.startswith("model_")]
variants = {
    "Tüm özellikler (hata özellikleri hariç)": base,
    "age/model OLMADAN": [c for c in base if c not in meta],
}

print("Eğitim: %d tanıdık makine, %d satır, pozitif oran %.2f%%\n"
      % (len(seen), len(train), 100 * train["y_lead"].mean()))

for vname, cols in variants.items():
    m = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=42)
    m.fit(train[cols], train["y_lead"])
    print(vname)
    for sname, s in sets.items():
        p = m.predict_proba(s[cols])[:, 1]
        print("   %-36s PR-AUC: %.4f  (rastgele: %.4f)"
              % (sname, average_precision_score(s["y_lead"], p), s["y_lead"].mean()))
    print()