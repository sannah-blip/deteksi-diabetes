"""
Melatih model terbaik (Random Forest) lalu menyimpannya ke model.joblib.
Instal dulu dependency training: pip install -r requirements-train.txt
Cukup dijalankan sekali: python train_model.py
Setelah itu jalankan web app: python app.py

Semua fungsi & konstanta diambil dari diabetes_pipeline.py agar logika
preprocessing tidak ditulis dua kali (single source of truth).
"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)  # sembunyikan warning versi library

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score, recall_score

# Import dari pipeline utama (satu sumber kebenaran)
from diabetes_pipeline import RANDOM_STATE, build_pipelines
from config import ZERO_INVALID_COLS


def main():
    # ── 1. Load data ────────────────────────────────────────────────
    df = pd.read_csv("diabetes.csv")

    # Nilai 0 pada kolom medis tertentu bukan angka nyata, melainkan data hilang.
    # Ganti menjadi NaN agar diimputasi median oleh pipeline.
    df[ZERO_INVALID_COLS] = df[ZERO_INVALID_COLS].replace(0, np.nan)

    # Fitur (X) = semua kolom kecuali target, label (y) = Outcome.
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    feature_names = X.columns.tolist()  # dari data, bukan hardcode

    # ── 2. Split data ───────────────────────────────────────────────
    # 80% training, 20% test. stratify=y menjaga proporsi kelas tetap sama.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # Validation split dari training set untuk mencari threshold optimal.
    # Test set tetap "bersih" dan tidak dipakai saat tuning (anti bias).
    X_tr_fit, X_val, y_tr_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )

    # ── 3. Bangun pipeline ──────────────────────────────────────────
    # Pipeline = SimpleImputer(median) -> StandardScaler -> Random Forest.
    # Diambil dari diabetes_pipeline.py, bukan duplikasi kode.
    pipe = build_pipelines()["Random Forest"]

    # ── 4. Cari threshold optimal ───────────────────────────────────
    # Fit dulu pada data training tanpa validation, lalu prediksi validation set.
    pipe.fit(X_tr_fit, y_tr_fit)
    y_val_proba = pipe.predict_proba(X_val)[:, 1]  # probabilitas kelas diabetes
    fpr, tpr, thresholds = roc_curve(y_val, y_val_proba)

    # Youden's J = TPR - FPR -> threshold yang memaksimalkan sensitivitas
    # tanpa terlalu banyak false positive.
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    threshold = float(thresholds[best_idx])

    # ── 5. Latih ulang model final ──────────────────────────────────
    # Re-fit pada SELURUH training set (termasuk validation) setelah threshold didapat.
    pipe.fit(X_train, y_train)

    # ── 6. Evaluasi pada test set ───────────────────────────────────
    # Test set tidak pernah dipakai untuk tuning, jadi hasilnya jujur.
    y_proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    recall = recall_score(y_test, (y_proba >= threshold).astype(int))

    print(f"ROC-AUC: {auc:.4f}")
    print(f"Optimal threshold (dari val set): {threshold:.3f}")
    print(f"Recall @tuned (test set): {recall:.3f}")

    # ── 7. Feature importance ───────────────────────────────────────
    # Seberapa besar kontribusi tiap fitur menurut Random Forest.
    importances = pipe.named_steps["model"].feature_importances_
    top_idx = np.argsort(importances)[::-1]  # urutkan dari yang terpenting
    print("\nFeature importance:")
    for i in top_idx:
        print(f"  {feature_names[i]:30s} {importances[i]:.4f}")

    # ── 8. Simpan model + metadata ──────────────────────────────────
    # Semua yang dibutuhkan app.py disimpan dalam satu file:
    # pipeline, threshold, nama fitur, metrik, dan feature importance.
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
