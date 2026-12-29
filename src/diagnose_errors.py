import pandas as pd
import numpy as np

errors = pd.read_csv("data/raw/PdM_errors.csv", parse_dates=["datetime"])
fail = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])

nxt = (
    fail[["machineID", "datetime"]].drop_duplicates()
    .rename(columns={"datetime": "next_fail"})
    .assign(datetime=lambda d: d["next_fail"])
    .sort_values("datetime")
)
errors = errors.sort_values("datetime")
e = pd.merge_asof(errors, nxt, on="datetime", by="machineID", direction="forward")
e["hours_to_fail"] = (e["next_fail"] - e["datetime"]).dt.total_seconds() / 3600

print("Toplam hata kaydı:", len(e))
print("Sonrasında hiç arıza olmayan hata kaydı:", e["next_fail"].isna().sum())

bins = [-1, 6, 12, 18, 24, 36, 48, 96, np.inf]
labels = ["0-6", "7-12", "13-18", "19-24", "25-36", "37-48", "49-96", "96+"]
e["bucket"] = pd.cut(e["hours_to_fail"], bins=bins, labels=labels)
print("\nHata kaydı sayısı, bir sonraki arızaya kalan saate göre:")
print(e["bucket"].value_counts().reindex(labels))

within24 = (e["hours_to_fail"] <= 24).mean()
print("\nBir sonraki 24 saatte arıza gelen hata oranı: %.1f%%" % (100 * within24))
print("Rastgele olsaydı beklenen: yaklaşık %%2")

print("\nHata tipine göre aynı oran (%):")
print((100 * e.groupby("errorID")["hours_to_fail"].apply(lambda s: (s <= 24).mean())).round(1))