
import json
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier
from sklift.metrics import qini_auc_score, uplift_at_k
from sklift.viz import plot_qini_curve, plot_uplift_curve
import matplotlib.pyplot as plt

from .utils import read_dataset

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
REPORTS.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

def two_models_uplift(df: pd.DataFrame, features: list, target: str, treatment: str):
    # train/test split, stratify by treatment to keep share stable
    train_df, valid_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df[treatment]
    )

    X_tr, y_tr, w_tr = train_df[features], train_df[target].astype(int), train_df[treatment].astype(int)
    X_va, y_va, w_va = valid_df[features], valid_df[target].astype(int), valid_df[treatment].astype(int)

    # fit two LightGBM models: one per group
    model_t = LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model_c = LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model_t.fit(X_tr[w_tr == 1], y_tr[w_tr == 1])
    model_c.fit(X_tr[w_tr == 0], y_tr[w_tr == 0])

    # predict uplift = p1 - p0
    p1 = model_t.predict_proba(X_va)[:, 1]
    p0 = model_c.predict_proba(X_va)[:, 1]
    uplift_pred = p1 - p0

    # metrics
    qini = qini_auc_score(y_true=y_va.values, uplift=uplift_pred, treatment=w_va.values)
    u_at_30 = uplift_at_k(y_true=y_va.values, uplift=uplift_pred, treatment=w_va.values, strategy='overall', k=0.3)

    # plots
    plt.figure()
    plot_qini_curve(y_true=y_va.values, uplift=uplift_pred, treatment=w_va.values)
    plt.title("Qini Curve (validation)")
    plt.tight_layout()
    plt.savefig(FIG / "qini_curve.png", dpi=120)
    plt.close()

    plt.figure()
    plot_uplift_curve(y_true=y_va.values, uplift=uplift_pred, treatment=w_va.values)
    plt.title("Uplift Curve (validation)")
    plt.tight_layout()
    plt.savefig(FIG / "uplift_curve.png", dpi=120)
    plt.close()

    return {
        "qini_auc": float(qini),
        "uplift_at_30pct_overall": float(u_at_30),
        "n_train": int(len(train_df)),
        "n_valid": int(len(valid_df)),
        "treatment_share_train": float(w_tr.mean()),
        "treatment_share_valid": float(w_va.mean())
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True, help="Path to CSV (Criteo uplift or similar)")
    ap.add_argument("--target", type=str, default="conversion", help="Target column (0/1)")
    ap.add_argument("--treatment", type=str, default="treatment", help="Treatment flag (0/1)")
    ap.add_argument("--sample_frac", type=float, default=0.1, help="Sampling fraction (0..1)")
    args = ap.parse_args()

    df = read_dataset(args.csv)

    # sampling for speed
    if 0 < args.sample_frac < 1.0 and len(df) > 100000:
        df = df.sample(frac=args.sample_frac, random_state=42)

    # select features: numeric columns except targets
    drop_cols = {args.target, args.treatment}
    features = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]

    metrics = two_models_uplift(df, features, args.target, args.treatment)

    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[uplift] metrics:", metrics)

if __name__ == "__main__":
    main()
