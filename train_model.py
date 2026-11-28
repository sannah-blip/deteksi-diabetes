"""
Train the best model (Random Forest) and save it + optimal threshold.
Run once: python train_model.py
Then start the web app: python app.py

Menggunakan fungsi & konstanta dari diabetes_pipeline.py agar tidak duplikasi.
"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score, recall_score

# Import dari pipeline utama (satu sumber kebenaran)
from diabetes_pipeline import RANDOM_STATE, ZERO_INVALID_COLS, build_pipelines


def main():
    # Load & clean
    df = pd.read_csv("diabetes.csv")
    df[ZERO_INVALID_COLS] = df[ZERO_INVALID_COLS].replace(0, np.nan)

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    feature_names = X.columns.tolist()  # dari data, bukan hardcode

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # Validation split dari training set untuk threshold tuning
    # (agar evaluasi pada test set tidak bias)
    X_tr_fit, X_val, y_tr_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )

    # Build pipeline (import dari diabetes_pipeline, bukan duplikasi)
    pipe = build_pipelines()["Random Forest"]

    # Fit pada training tanpa validation, lalu tuning threshold pada val set
    pipe.fit(X_tr_fit, y_tr_fit)
    y_val_proba = pipe.predict_proba(X_val)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_val, y_val_proba)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    threshold = float(thresholds[best_idx])

    # Re-fit pada SELURUH training set (termasuk val) untuk model final
    pipe.fit(X_train, y_train)

    # Evaluasi pada test set (tidak dipakai untuk tuning)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    recall = recall_score(y_test, (y_proba >= threshold).astype(int))

    print(f"ROC-AUC: {auc:.4f}")
    print(f"Optimal threshold (dari val set): {threshold:.3f}")
    print(f"Recall @tuned (test set): {recall:.3f}")

    # Feature importance
    importances = pipe.named_steps["model"].feature_importances_
    top_idx = np.argsort(importances)[::-1]
    print("\nFeature importance:")
    for i in top_idx:
        print(f"  {feature_names[i]:30s} {importances[i]:.4f}")

    # Save
    joblib.dump({
        "pipeline": pipe,
        "threshold": threshold,
        "feature_names": feature_names,
        "auc": auc,
        "recall": recall,
        "feature_importances": dict(zip(feature_names, importances.tolist())),
    }, "model.joblib")
    print("\n[OK] Saved: model.joblib")

if __name__ == "__main__":
    main()
