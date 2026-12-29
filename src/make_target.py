import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
HORIZON = 24  # saat

tele = pd.read_csv(RAW / "PdM_telemetry.csv", parse_dates=["datetime"])
fail = pd.read_csv(RAW / "PdM_failures.csv", parse_dates=["datetime"])

# Aynı makinede aynı saatteki çoklu bileşen arızalarını tek olay say
events = (
    fail[["machineID", "datetime"]]
    .drop_duplicates()
    .assign(event=1)
)
print("Arıza satırı:", len(fail), "-> tekil arıza olayı:", len(events))

# Telemetri tablosuna olayları ekle
df = tele.sort_values(["machineID", "datetime"]).reset_index(drop=True)
df = df.merge(events, on=["machineID", "datetime"], how="left")
df["event"] = df["event"].fillna(0).astype(int)

# t+1 ... t+24 saatleri arasında arıza var mı?
def future_failures(s, h=HORIZON):
    return s[::-1].rolling(h, min_periods=1).sum()[::-1].shift(-1)

df["future_fail_count"] = df.groupby("machineID")["event"].transform(future_failures)

# Verinin son 24 saatinde gelecek penceresi eksik, o satırları at
keep = df.groupby("machineID").cumcount(ascending=False) >= HORIZON
df = df[keep].copy()

df["y"] = (df["future_fail_count"] > 0).astype(int)

print("\nToplam satır:", len(df))
print("Pozitif (y=1) satır:", df["y"].sum())
print("Pozitif oran: %.2f%%" % (100 * df["y"].mean()))
print("\nAylara göre pozitif oran (%):")
print((100 * df.groupby(df["datetime"].dt.to_period("M"))["y"].mean()).round(2))

Path("data/processed").mkdir(parents=True, exist_ok=True)
df[["machineID", "datetime", "y"]].to_csv("data/processed/target.csv", index=False)
print("\nKaydedildi: data/processed/target.csv")