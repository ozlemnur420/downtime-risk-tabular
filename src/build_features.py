import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")

tele = pd.read_csv(RAW / "PdM_telemetry.csv", parse_dates=["datetime"])
target = pd.read_csv(OUT / "target.csv", parse_dates=["datetime"])
machines = pd.read_csv(RAW / "PdM_machines.csv")

tele = tele.sort_values(["machineID", "datetime"]).reset_index(drop=True)
sensors = ["volt", "rotate", "pressure", "vibration"]

# Pencereler satır sayısıyla çalışır; her makinede saatlik ve kesintisiz veri olduğu için bu doğru
g = tele.groupby("machineID")
for s in sensors:
    for w in (3, 24):
        tele[f"{s}_mean_{w}h"] = g[s].transform(
            lambda x: x.rolling(w, min_periods=w).mean()
        )
    tele[f"{s}_std_24h"] = g[s].transform(
        lambda x: x.rolling(24, min_periods=24).std()
    )

# Hedef ve makine bilgisiyle birleştir
df = tele.merge(target, on=["machineID", "datetime"], how="inner")
df = df.merge(machines, on="machineID", how="left")

# İlk 23 saatte 24 saatlik pencere dolmaz, bu satırları at
df = df.dropna().reset_index(drop=True)

df.to_csv(OUT / "features.csv", index=False)

print("Şekil:", df.shape)
print("Pozitif oran: %.2f%%" % (100 * df["y"].mean()))
print("\nSütunlar:")
print(list(df.columns))