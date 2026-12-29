import pandas as pd
from pathlib import Path

RAW = Path("data/raw")

fail = pd.read_csv(RAW / "PdM_failures.csv", parse_dates=["datetime"])
tele = pd.read_csv(RAW / "PdM_telemetry.csv", parse_dates=["datetime"])

print("Telemetri tarih aralığı:", tele["datetime"].min(), "->", tele["datetime"].max())
print("Arıza tarih aralığı:   ", fail["datetime"].min(), "->", fail["datetime"].max())

print("\nBileşene göre arıza sayısı:")
print(fail["failure"].value_counts())

print("\nMakine başına arıza sayısı (özet):")
print(fail.groupby("machineID").size().describe())

print("\nArızası hiç olmayan makine sayısı:",
      100 - fail["machineID"].nunique())

dups = fail.duplicated(subset=["machineID", "datetime"], keep=False).sum()
print("\nAynı makinede aynı saatte birden fazla bileşen arızası (satır):", dups)

print("\nAylara göre arıza sayısı:")
print(fail.groupby(fail["datetime"].dt.to_period("M")).size())