import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from common import load_lead_data, REF, LAG, HORIZON

THRESHOLDS = [0.03, 0.07, 0.20, 0.50, 0.70, 0.80, 0.90, 0.95, 0.98]
MERGE = 24         # bu kadar saatten yakın alarmlar tek alarm olayı sayılır
COST_MISS = 50.0   # kaçırılan arıza (varsayım)
COST_FALSE = 1.0   # yanlış alarm olayı (varsayım)

train, val, features = load_lead_data()
m = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=42)
m.fit(train[features], train["y_lead"])
val = val.copy()
val["p"] = m.predict_proba(val[features])[:, 1]

fail = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
fail["t_h"] = ((fail["datetime"] - REF).dt.total_seconds() // 3600).astype(int)
ev = fail[["machineID", "t_h"]].drop_duplicates()

# Sadece alarm penceresinin tamamı doğrulama içinde kalan arızaları değerlendir
vmin, vmax = val["t_h"].min(), val["t_h"].max()
ev = ev[(ev["t_h"] - (LAG + HORIZON) >= vmin) & (ev["t_h"] - LAG - 1 <= vmax)]

n_machines = val["machineID"].nunique()
machine_days = n_machines * (vmax - vmin + 1) / 24

print("Değerlendirilen arıza olayı: %d | makine: %d | makine-gün: %.0f"
      % (len(ev), n_machines, machine_days))
print("Maliyet varsayımı: kaçırılan arıza=%g, yanlış alarm olayı=%g\n" % (COST_MISS, COST_FALSE))
print("%-6s %-20s %-8s %-8s %-10s %-9s"
      % ("Eşik", "Yakalanan arıza", "Alarm", "Yanlış", "Yanlış/100", "Maliyet"))

best = (None, np.inf)
for thr in THRESHOLDS:
    alarm = (val[val["p"] >= thr][["machineID", "t_h", "y_lead"]]
             .sort_values(["machineID", "t_h"]).copy())
    by_machine = {k: g["t_h"].values for k, g in alarm.groupby("machineID")}

    detected = 0
    for mid, F in zip(ev["machineID"], ev["t_h"]):
        arr = by_machine.get(mid, np.array([], dtype=int))
        if ((arr >= F - (LAG + HORIZON)) & (arr <= F - LAG - 1)).any():
            detected += 1

    if len(alarm):
        alarm["new"] = alarm.groupby("machineID")["t_h"].diff().fillna(np.inf) > MERGE
        alarm["ep"] = alarm["new"].cumsum()
        ep = alarm.groupby("ep")["y_lead"].max()
        n_ep, false_ep = len(ep), int((ep == 0).sum())
    else:
        n_ep, false_ep = 0, 0

    missed = len(ev) - detected
    cost = COST_MISS * missed + COST_FALSE * false_ep
    if cost < best[1]:
        best = (thr, cost)

    print("%-6.2f %3d / %-3d (%5.1f%%)   %-8d %-8d %-10.2f %-9.0f"
          % (thr, detected, len(ev), 100 * detected / len(ev),
             n_ep, false_ep, 100 * false_ep / machine_days, cost))

print("\nEn düşük olay maliyetli eşik (doğrulama): %.2f  maliyet: %.0f" % best)
print("Hiç alarm vermeme maliyeti: %.0f" % (COST_MISS * len(ev)))