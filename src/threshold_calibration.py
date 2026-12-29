import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

COST_FN = 10.0  # kaçırılan arıza (varsayım)
COST_FP = 1.0   # yanlış alarm (varsayım)

df = pd.read_csv("data/processed/features_full.csv", parse_dates=["datetime"])
fail = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
df = pd.get_dummies(df, columns=["model"], dtype=int)

REF = pd.Timestamp("2015-01-01")
LAG, HORIZON = 24, 24
df["t_h"] = ((df["datetime"] - REF).dt.total_seconds() // 3600).astype(int)
fail["t_h"] = ((fail["datetime"] - REF).dt.total_seconds() // 3600).astype(int)
events = {m: np.sort(g["t_h"].unique()) for m, g in fail.groupby("machineID")}

y = np.zeros(len(df), dtype=int)
for m, idx in df.groupby("machineID").indices.items():
    ev = events.get(m, np.array([], dtype=int))
    t = df["t_h"].values[idx]
    lo = np.searchsorted(ev, t + LAG, side="right")
    hi = np.searchsorted(ev, t + LAG + HORIZON, side="right")
    y[idx] = (hi > lo).astype(int)
df["y_lead"] = y
df = df[df["t_h"] + LAG + HORIZON <= df["t_h"].max()].copy()

GAP = pd.Timedelta(hours=LAG + HORIZON)
train_end = pd.Timestamp("2015-09-01")
val_end = pd.Timestamp("2015-11-01")
train = df[df["datetime"] < train_end - GAP]
val = df[(df["datetime"] >= train_end) & (df["datetime"] < val_end - GAP)]
# test dönemi (>= val_end) bu betikte KULLANILMIYOR

features = [c for c in df.columns if c not in ["datetime", "machineID", "y", "y_lead", "t_h"]]

m = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=42)
m.fit(train[features], train["y_lead"])
p = m.predict_proba(val[features])[:, 1]
yv = val["y_lead"].values

print("Doğrulama PR-AUC: %.4f (rastgele: %.4f)" % (average_precision_score(yv, p), yv.mean()))

# --- Maliyet eğrisi ---
thr = np.linspace(0.01, 0.99, 99)
rows = []
for t in thr:
    pred = p >= t
    fp = int(((pred) & (yv == 0)).sum())
    fn = int(((~pred) & (yv == 1)).sum())
    tp = int(((pred) & (yv == 1)).sum())
    cost = COST_FP * fp + COST_FN * fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    rows.append((t, fp, fn, tp, prec, rec, cost))
res = pd.DataFrame(rows, columns=["esik", "FP", "FN", "TP", "precision", "recall", "maliyet"])

best = res.loc[res["maliyet"].idxmin()]
all_negative_cost = COST_FN * yv.sum()  # hiç alarm vermesek
print("\nHiç alarm vermeme maliyeti: %.0f" % all_negative_cost)
print("En düşük maliyetli eşik: %.2f  maliyet: %.0f" % (best["esik"], best["maliyet"]))
print("  precision: %.3f  recall: %.3f  FP: %d  FN: %d  TP: %d"
      % (best["precision"], best["recall"], best["FP"], best["FN"], best["TP"]))

# --- Grafikler ---
Path("reports").mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(res["esik"], res["maliyet"])
ax.axvline(best["esik"], color="red", linestyle="--", label="en iyi eşik %.2f" % best["esik"])
ax.set_xlabel("Alarm eşiği"); ax.set_ylabel("Toplam maliyet (FN=%g, FP=%g)" % (COST_FN, COST_FP))
ax.set_title("Eşik seçimi (doğrulama dönemi)"); ax.legend()
fig.tight_layout(); fig.savefig("reports/cost_curve.png", dpi=150); plt.close(fig)

prec, rec, _ = precision_recall_curve(yv, p)
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(rec, prec)
ax.axhline(yv.mean(), color="gray", linestyle=":", label="rastgele")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend()
ax.set_title("Precision-Recall (doğrulama)")
fig.tight_layout(); fig.savefig("reports/pr_curve.png", dpi=150); plt.close(fig)

# --- Kalibrasyon: 0-1 aralığı eşit genişlikli 10 kovaya bölünür ---
edges = np.linspace(0, 1, 11)
bin_idx = np.digitize(p, edges[1:-1])  # 0..9
mean_pred, frac_pos, counts = [], [], []
for b in range(10):
    mask = bin_idx == b
    if mask.sum() > 0:
        mean_pred.append(p[mask].mean())
        frac_pos.append(yv[mask].mean())
        counts.append(int(mask.sum()))

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(mean_pred, frac_pos, marker="o", label="model")
ax.plot([0, 1], [0, 1], linestyle=":", color="gray", label="ideal")
for a, b, n in zip(mean_pred, frac_pos, counts):
    ax.annotate("n=%d" % n, (a, b), textcoords="offset points", xytext=(5, -10), fontsize=7)
ax.set_xlabel("Tahmin edilen olasılık"); ax.set_ylabel("Gerçek arıza oranı")
ax.set_title("Kalibrasyon eğrisi (doğrulama)"); ax.legend()
fig.tight_layout(); fig.savefig("reports/calibration.png", dpi=150); plt.close(fig)

print("\nKaydedildi: reports/cost_curve.png, pr_curve.png, calibration.png")
print("\nKalibrasyon noktaları (tahmin -> gerçek, satır sayısı):")
for a, b, n in zip(mean_pred, frac_pos, counts):
    print("  %.3f -> %.3f   (n=%d)" % (a, b, n))