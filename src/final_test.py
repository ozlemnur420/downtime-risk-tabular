import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from common import load_lead_test, REF, LAG, HORIZON

THRESHOLD = 0.50   # doğrulamada seçildi ve donduruldu
MERGE = 24
COST_MISS, COST_FALSE = 50.0, 1.0

train, test, features = load_lead_test()
m = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=42)
m.fit(train[features], train["y_lead"])
test = test.copy()
test["p"] = m.predict_proba(test[features])[:, 1]

print("Test dönemi: %d satır, pozitif oran %.2f%%"
      % (len(test), 100 * test["y_lead"].mean()))
print("PR-AUC (satır bazlı): %.4f  (rastgele: %.4f)"
      % (average_precision_score(test["y_lead"], test["p"]), test["y_lead"].mean()))

fail = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
fail["t_h"] = ((fail["datetime"] - REF).dt.total_seconds() // 3600).astype(int)
ev = fail[["machineID", "t_h"]].drop_duplicates()
tmin, tmax = test["t_h"].min(), test["t_h"].max()
ev = ev[(ev["t_h"] - (LAG + HORIZON) >= tmin) & (ev["t_h"] - LAG - 1 <= tmax)]

n_machines = test["machineID"].nunique()
machine_days = n_machines * (tmax - tmin + 1) / 24

alarm = (test[test["p"] >= THRESHOLD][["machineID", "t_h", "y_lead"]]
         .sort_values(["machineID", "t_h"]).copy())
by_machine = {k: g["t_h"].values for k, g in alarm.groupby("machineID")}

detected = 0
for mid, F in zip(ev["machineID"], ev["t_h"]):
    arr = by_machine.get(mid, np.array([], dtype=int))
    if ((arr >= F - (LAG + HORIZON)) & (arr <= F - LAG - 1)).any():
        detected += 1

alarm["new"] = alarm.groupby("machineID")["t_h"].diff().fillna(np.inf) > MERGE
alarm["ep"] = alarm["new"].cumsum()
ep = alarm.groupby("ep")["y_lead"].max()
n_ep, false_ep = len(ep), int((ep == 0).sum())

missed = len(ev) - detected
cost = COST_MISS * missed + COST_FALSE * false_ep

print("\n--- Kilitli test, eşik %.2f (dondurulmuş) ---" % THRESHOLD)
print("Değerlendirilen arıza olayı: %d | makine-gün: %.0f" % (len(ev), machine_days))
print("Yakalanan arıza: %d / %d (%.1f%%)" % (detected, len(ev), 100 * detected / len(ev)))
print("Alarm olayı: %d | yanlış alarm olayı: %d | yanlış alarm /100 makine-gün: %.2f"
      % (n_ep, false_ep, 100 * false_ep / machine_days))
print("Maliyet: %.0f | hiç alarm vermeme maliyeti: %.0f"
      % (cost, COST_MISS * len(ev)))