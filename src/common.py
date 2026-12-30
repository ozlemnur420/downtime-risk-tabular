import numpy as np
import pandas as pd

LAG, HORIZON = 24, 24
REF = pd.Timestamp("2015-01-01")
TRAIN_END = pd.Timestamp("2015-09-01")
VAL_END = pd.Timestamp("2015-11-01")
GAP = pd.Timedelta(hours=LAG + HORIZON)


def _build():
    """Hedef: arıza (t+LAG, t+LAG+HORIZON] saat penceresinde mi?"""
    df = pd.read_csv("data/processed/features_full.csv", parse_dates=["datetime"])
    fail = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
    df = pd.get_dummies(df, columns=["model"], dtype=int)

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

    features = [c for c in df.columns
                if c not in ["datetime", "machineID", "y", "y_lead", "t_h"]]
    return df, features


def load_lead_data():
    """Eğitim ve doğrulama. Test dönemi döndürülmez."""
    df, features = _build()
    train = df[df["datetime"] < TRAIN_END - GAP]
    val = df[(df["datetime"] >= TRAIN_END) & (df["datetime"] < VAL_END - GAP)]
    return train, val, features


def load_lead_test():
    """Yalnızca final_test.py kullanır: eğitim + kilitli test dönemi."""
    df, features = _build()
    train = df[df["datetime"] < TRAIN_END - GAP]
    test = df[df["datetime"] >= VAL_END]
    return train, test, features