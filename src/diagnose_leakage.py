import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

df = pd.read_csv("data/processed/features_full.csv", parse_dates=["datetime"])
df = pd.get_dummies(df, columns=["model"], dtype=int)

GAP = pd.Timedelta(hours=24)
train_end = pd.Timestamp("2015-09-01")
val_end = pd.Timestamp("2015-11-01")
train = df[df["datetime"] < train_end - GAP]
val = df[(df["datetime"] >= train_end) & (df["datetime"] < val_end - GAP)]

all_cols = [c for c in df.columns if c not in ["datetime", "machineID", "y"]]
days_cols = [c for c in all_cols if c.startswith("days_since")]
err_cols = [c for c in all_cols if "count_24h" in c]
tele_cols = [c for c in all_cols
             if c.split("_")[0] in ("volt", "rotate", "pressure", "vibration")]
meta_cols = [c for c in all_cols if c == "age" or c.startswith("model_")]

experiments = {
    "Hepsi": all_cols,
    "days_since OLMADAN": [c for c in all_cols if c not in days_cols],
    "Sadece days_since": days_cols,
    "Sadece telemetri": tele_cols,
    "Sadece hata sayıları": err_cols,
    "Sadece makine bilgisi": meta_cols,
}

print("Rastgele referans (pozitif oran): %.4f\n" % val["y"].mean())
for name, cols in experiments.items():
    m = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=42)
    m.fit(train[cols], train["y"])
    p = m.predict_proba(val[cols])[:, 1]
    print("%-24s PR-AUC: %.4f  (özellik sayısı: %d)"
          % (name, average_precision_score(val["y"], p), len(cols)))

print("\ndays_since ortalaması, y'ye göre:")
print(df.groupby("y")[days_cols].mean().round(1))