import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

df = pd.read_csv("data/processed/features_full.csv", parse_dates=["datetime"])

# Makine tipini one-hot'a çevir
df = pd.get_dummies(df, columns=["model"], dtype=int)

# Zamana göre ayırma (24 saat boşlukla)
GAP = pd.Timedelta(hours=24)
train_end = pd.Timestamp("2015-09-01")
val_end = pd.Timestamp("2015-11-01")

train = df[df["datetime"] < train_end - GAP]
val = df[(df["datetime"] >= train_end) & (df["datetime"] < val_end - GAP)]
test = df[df["datetime"] >= val_end]  # şimdilik kullanmıyoruz

drop_cols = ["datetime", "machineID", "y"]
features = [c for c in df.columns if c not in drop_cols]

X_train, y_train = train[features], train["y"]
X_val, y_val = val[features], val["y"]

print("Eğitim:", X_train.shape, "pozitif oran: %.2f%%" % (100 * y_train.mean()))
print("Doğrulama:", X_val.shape, "pozitif oran: %.2f%%" % (100 * y_val.mean()))
print("Test (kilitli):", test.shape)

model = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.1,
    early_stopping=False,  # otomatik early stopping rastgele bölme yapar, bizde istemiyoruz
    random_state=42,
)
model.fit(X_train, y_train)

p_val = model.predict_proba(X_val)[:, 1]

print("\n--- Doğrulama sonuçları ---")
print("Rastgele tahmin PR-AUC (= pozitif oran): %.4f" % y_val.mean())
print("Model PR-AUC:  %.4f" % average_precision_score(y_val, p_val))
print("Model ROC-AUC: %.4f" % roc_auc_score(y_val, p_val))