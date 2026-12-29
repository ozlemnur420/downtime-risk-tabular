import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from common import load_lead_data, GAP

COST_FN, COST_FP = 10.0, 1.0

train, val, features = load_lead_data()

# Doğrulamayı ikiye böl: Eylül (kalibratörü öğren), Ekim (ölç)
split = pd.Timestamp("2015-10-01")
val_a = val[val["datetime"] < split - GAP]
val_b = val[val["datetime"] >= split]
print("Kalibratör verisi (Eylül): %d satır, pozitif oran %.2f%%"
      % (len(val_a), 100 * val_a["y_lead"].mean()))
print("Ölçüm verisi (Ekim):       %d satır, pozitif oran %.2f%%\n"
      % (len(val_b), 100 * val_b["y_lead"].mean()))

m = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=42)
m.fit(train[features], train["y_lead"])
pa = m.predict_proba(val_a[features])[:, 1]
pb = m.predict_proba(val_b[features])[:, 1]
ya, yb = val_a["y_lead"].values, val_b["y_lead"].values


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


platt = LogisticRegression().fit(logit(pa), ya)
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pa, ya)

variants = {
    "Ham model": pb,
    "Platt (sigmoid)": platt.predict_proba(logit(pb))[:, 1],
    "Isotonic": iso.predict(pb),
}


def best_cost(p, y):
    best = (None, np.inf)
    for t in np.linspace(0.01, 0.99, 99):
        pred = p >= t
        cost = COST_FP * ((pred) & (y == 0)).sum() + COST_FN * ((~pred) & (y == 1)).sum()
        if cost < best[1]:
            best = (t, cost)
    return best


def cal_table(p, y):
    idx = np.digitize(p, np.linspace(0, 1, 11)[1:-1])
    out = []
    for b in range(10):
        mk = idx == b
        if mk.sum() > 0:
            out.append((p[mk].mean(), y[mk].mean(), int(mk.sum())))
    return out


print("Hiç alarm vermeme maliyeti (Ekim): %.0f\n" % (COST_FN * yb.sum()))
print("%-18s %-9s %-9s %-10s %-10s" % ("Varyant", "Brier", "PR-AUC", "En iyi eşik", "Maliyet"))
for name, p in variants.items():
    t, c = best_cost(p, yb)
    print("%-18s %-9.5f %-9.4f %-10.2f %-10.0f"
          % (name, brier_score_loss(yb, p), average_precision_score(yb, p), t, c))

for name in ["Ham model", "Isotonic"]:
    print("\nKalibrasyon (%s): tahmin -> gerçek (n)" % name)
    for a, b, n in cal_table(variants[name], yb):
        print("  %.3f -> %.3f  (n=%d)" % (a, b, n))