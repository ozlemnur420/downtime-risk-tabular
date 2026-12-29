import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

df = pd.read_csv("data/processed/features_full.csv", parse_dates=["datetime"])
fail = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
df = pd.get_dummies(df, columns=["model"], dtype=int)

GAP = pd.Timedelta(hours=24)
train_end = pd.Timestamp("2015-09-01")
val_end = pd.Timestamp("2015-11-01")
train = df[df["datetime"] < train_end - GAP]
val = df[(df["datetime"] >= train_end) & (df["datetime"] < val_end - GAP)].copy()

features = [c for c in df.columns if c not in ["datetime", "machineID", "y"]]

m = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=42)
m.fit(train[features], train["y"])
val["p"] = m.predict_proba(val[features])[:, 1]

# Her satır için bir sonraki arızaya kaç saat var?
events = (
    fail[["machineID", "datetime"]].drop_duplicates()
    .rename(columns={"datetime": "next_fail"})
    .assign(datetime=lambda d: d["next_fail"])
    .sort_values("datetime")
)
val = val.sort_values("datetime")
val = pd.merge_asof(val, events, on="datetime", by="machineID",
                    direction="forward", allow_exact_matches=False)
val["hours_to_fail"] = (val["next_fail"] - val["datetime"]).dt.total_seconds() / 3600

bins = [0, 6, 12, 18, 24, 36, 48, 96, np.inf]
labels = ["1-6", "7-12", "13-18", "19-24", "25-36", "37-48", "49-96", "96+"]
val["bucket"] = pd.cut(val["hours_to_fail"], bins=bins, labels=labels)

summary = val.groupby("bucket", observed=True).agg(
    satir=("p", "size"),
    ort_olasilik=("p", "mean"),
    alarm_orani=("p", lambda s: (s > 0.5).mean()),
)
print("Arızaya kalan saate göre model çıktısı (y=1 olması gereken: 1-24 saat):")
print(summary.round(3))

# Hangi özellikler sonucu taşıyor?
s = val.sample(40000, random_state=42)
r = permutation_importance(m, s[features], s["y"], scoring="average_precision",
                           n_repeats=3, random_state=42, n_jobs=1)
imp = pd.Series(r.importances_mean, index=features).sort_values(ascending=False)
print("\nPermütasyon önemi (ilk 10, PR-AUC düşüşü):")
print(imp.head(10).round(4))