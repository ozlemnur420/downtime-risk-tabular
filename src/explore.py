import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
files = [
    "PdM_telemetry.csv",
    "PdM_errors.csv",
    "PdM_maint.csv",
    "PdM_failures.csv",
    "PdM_machines.csv",
]

for f in files:
    df = pd.read_csv(RAW / f)
    print("=" * 60)
    print(f, "-> satır, sütun:", df.shape)
    print(df.head(3))
    print("Toplam eksik değer:", df.isna().sum().sum())