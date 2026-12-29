import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")

df = pd.read_csv(OUT / "features.csv", parse_dates=["datetime"])
errors = pd.read_csv(RAW / "PdM_errors.csv", parse_dates=["datetime"])
maint = pd.read_csv(RAW / "PdM_maint.csv", parse_dates=["datetime"])

# --- 1) Son 24 saatteki hata sayıları ---
err_hourly = (
    pd.get_dummies(errors["errorID"])
    .astype(int)
    .assign(machineID=errors["machineID"], datetime=errors["datetime"])
    .groupby(["machineID", "datetime"], as_index=False)
    .sum()
)
error_cols = [c for c in err_hourly.columns if c.startswith("error")]

df = df.sort_values(["machineID", "datetime"]).reset_index(drop=True)
df = df.merge(err_hourly, on=["machineID", "datetime"], how="left")
df[error_cols] = df[error_cols].fillna(0)

g = df.groupby("machineID")
for c in error_cols:
    df[f"{c}_count_24h"] = g[c].transform(
        lambda x: x.rolling(24, min_periods=1).sum()
    )
df = df.drop(columns=error_cols)

# --- 2) Her bileşen için son değişimden bu yana geçen gün ---
df = df.sort_values("datetime").reset_index(drop=True)
for comp in sorted(maint["comp"].unique()):
    m = (
        maint.loc[maint["comp"] == comp, ["machineID", "datetime"]]
        .rename(columns={"datetime": "last_time"})
        .assign(datetime=lambda d: d["last_time"])
        .sort_values("datetime")
    )
    df = pd.merge_asof(df, m, on="datetime", by="machineID", direction="backward")
    df[f"days_since_{comp}"] = (
        (df["datetime"] - df["last_time"]).dt.total_seconds() / 86400
    )
    df = df.drop(columns="last_time")

df = df.sort_values(["machineID", "datetime"]).reset_index(drop=True)
df.to_csv(OUT / "features_full.csv", index=False)

print("Şekil:", df.shape)
print("Pozitif oran: %.2f%%" % (100 * df["y"].mean()))
print("\nYeni sütunlar:")
print([c for c in df.columns if "count_24h" in c or "days_since" in c])
print("\nEksik değerler (yeni sütunlar):")
print(df[[c for c in df.columns if "days_since" in c]].isna().sum())
print("\ndays_since özeti:")
print(df[[c for c in df.columns if "days_since" in c]].describe().round(1))