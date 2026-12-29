import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from common import load_lead_data

train, val, features = load_lead_data()

m = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=42)
m.fit(train[features], train["y_lead"])

# Açıklanacak örnek: doğrulamadan 200 pozitif + 200 negatif satır
# (dengeli örnek; SHAP büyüklükleri "pozitifler ağırlıklı" okunmalı)
rng = np.random.RandomState(42)
pos = val[val["y_lead"] == 1].sample(200, random_state=42)
neg = val[val["y_lead"] == 0].sample(200, random_state=42)
X_explain = pd.concat([pos, neg])[features].reset_index(drop=True)

# Arka plan: eğitimden rastgele 50 satır
background = train[features].sample(50, random_state=42).reset_index(drop=True)


def predict_pos(X):
    return m.predict_proba(pd.DataFrame(X, columns=features))[:, 1]


masker = shap.maskers.Independent(background, max_samples=50)
explainer = shap.Explainer(predict_pos, masker, algorithm="permutation",
                           feature_names=features)

print("SHAP hesaplanıyor (birkaç dakika sürebilir)...")
sv = explainer(X_explain, max_evals=6 * len(features) + 1)

# Ortalama |SHAP| tablosu
mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=features).sort_values(ascending=False)
print("\nOrtalama |SHAP| (ilk 12):")
print(mean_abs.head(12).round(4))

Path("reports").mkdir(exist_ok=True)

plt.figure()
shap.plots.bar(sv, max_display=15, show=False)
plt.title("Ortalama |SHAP| (24 saat uyarı süreli hedef)")
plt.tight_layout()
plt.savefig("reports/shap_bar.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure()
shap.plots.beeswarm(sv, max_display=15, show=False)
plt.tight_layout()
plt.savefig("reports/shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nKaydedildi: reports/shap_bar.png, reports/shap_beeswarm.png")