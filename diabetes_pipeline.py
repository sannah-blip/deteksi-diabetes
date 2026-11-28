"""
Pipeline Klasifikasi Risiko Diabetes — Pima Indians Diabetes Database
=====================================================================
Target: Outcome (0 = Tidak Diabetes, 1 = Diabetes)

Keputusan teknis utama:
1. PREPROCESSING
   - Kolom Glucose, BloodPressure, SkinThickness, Insulin, BMI memiliki nilai 0
     yang secara medis tidak mungkin (tekanan darah 0? glukosa 0?).
     -> Diganti NaN, lalu diimputasi median *setelah* train-test split
       agar statistik imputasi hanya dari training set (bebas data leakage).
   - StandardScaler diterapkan setelah imputasi agar Logistic Regression
     dan model lain bekerja pada skala seragam.

2. CLASS IMBALANCE
   - Dataset Pima ~65% negatif, ~35% positif -> imbalance moderat.
   - Logistic Regression & Random Forest: class_weight='balanced'
     (penalti lebih besar untuk salah prediksi kelas minoritas).
   - LightGBM: is_unbalance=True (efek serupa).
   - SMOTE *tidak* dipakai sebagai default karena dataset kecil (768 baris);
     oversampling sintetis pada data sekecil ini sering overfitting.
     Namun kode SMOTE disediakan sebagai opsi (lihat flag USE_SMOTE).

3. VALIDASI
   - Stratified K-Fold (k=5) pada training set untuk cross-validation
     -> menjaga proporsi kelas di setiap fold.
   - Final evaluation pada held-out test set (20%) yang tidak pernah
     disentuh selama training/tuning.

4. METRIK
   - Fokus Recall: dalam screening diabetes, false negative (pasien sakit
     dinyatakan sehat) jauh lebih berbahaya daripada false positive.
   - ROC-AUC: mengukur kemampuan diskriminasi model secara keseluruhan.
   - Threshold tuning: default 0.5 sering terlalu konservatif untuk kasus
     medis; kita cari threshold yang memaksimalkan Recall sambil menjaga
     Precision di atas batas wajar (via F-beta atau Youden's J).

5. FEATURE IMPORTANCE
   - Logistic Regression: koefisien (setelah scaling, bisa dibandingkan langsung).
   - Random Forest / LightGBM: feature_importances_ bawaan.
"""

# -- Imports ---------------------------------------------------------
import warnings
# Hanya suppress FutureWarning agar warning penting (convergence, dll) tetap terlihat
warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, no GUI window

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, ConfusionMatrixDisplay,
    recall_score, precision_score, f1_score
)

import lightgbm as lgb

# -- Config ----------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
USE_SMOTE = False  # Ubah ke True untuk mengaktifkan SMOTE

# Kolom yang nilai 0-nya tidak masuk akal secara medis
ZERO_INVALID_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


# ════════════════════════════════════════════════════════════════════
# 1. LOAD & INSPECT DATA
# ════════════════════════════════════════════════════════════════════
def load_data(path: str = "diabetes.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    print("=" * 60)
    print("DATASET INFO")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nDistribusi Target (Outcome):\n{df['Outcome'].value_counts()}")
    print(f"Rasio positif: {df['Outcome'].mean():.2%}")
    print(f"\nJumlah nilai 0 pada kolom yang seharusnya > 0:")
    for col in ZERO_INVALID_COLS:
        n_zero = (df[col] == 0).sum()
        print(f"  {col:30s}: {n_zero:3d} ({n_zero/len(df):.1%})")
    return df


# ════════════════════════════════════════════════════════════════════
# 2. PREPROCESSING: REPLACE INVALID ZEROS -> NaN
# ════════════════════════════════════════════════════════════════════
def replace_zeros_with_nan(df: pd.DataFrame) -> pd.DataFrame:
    """
    Alasan: Nilai 0 pada Glucose/BloodPressure/BMI/dll adalah placeholder
    missing value, bukan pengukuran nyata. Mengganti ke NaN memungkinkan
    SimpleImputer menanganinya secara eksplisit.
    """
    df = df.copy()
    df[ZERO_INVALID_COLS] = df[ZERO_INVALID_COLS].replace(0, np.nan)
    print(f"\nSetelah replace 0 -> NaN, total missing:\n{df.isnull().sum()}")
    return df


# ════════════════════════════════════════════════════════════════════
# 3. SPLIT DATA (sebelum imputasi -> bebas data leakage)
# ════════════════════════════════════════════════════════════════════
def split_data(df: pd.DataFrame):
    """
    Alasan: Imputasi dan scaling HARUS di-fit hanya pada training set.
    Jika di-fit pada seluruh dataset, statistik test set "bocor" ke model
    -> evaluasi terlalu optimis (data leakage).
    """
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTrain: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    print(f"Train positif: {y_train.mean():.2%} | Test positif: {y_test.mean():.2%}")
    return X_train, X_test, y_train, y_test


# ════════════════════════════════════════════════════════════════════
# 4. BUILD PIPELINES
# ════════════════════════════════════════════════════════════════════
def build_pipelines() -> dict:
    """
    Setiap pipeline: Imputer(median) -> Scaler -> Model.
    Median dipilih karena distribusi fitur cenderung skewed (Insulin, BMI).
    Mean akan terpengaruh outlier.

    class_weight='balanced': otomatis menyesuaikan bobot kelas
    berdasarkan frekuensi -> kelas minoritas (diabetes) mendapat
    penalti lebih besar jika salah klasifikasi.
    """
    # Setiap pipeline HARUS punya instance imputer/scaler sendiri,
    # agar .fit() pada satu pipeline tidak menimpa statistik pipeline lain.
    def _make_steps():
        return [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]

    pipelines = {
        "Logistic Regression": Pipeline(
            _make_steps() + [
                ("model", LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE
                ))
            ]
        ),
        "Random Forest": Pipeline(
            _make_steps() + [
                ("model", RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                ))
            ]
        ),
        "LightGBM": Pipeline(
            _make_steps() + [
                ("model", lgb.LGBMClassifier(
                    is_unbalance=True,
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=RANDOM_STATE,
                    verbose=-1
                ))
            ]
        ),
    }
    return pipelines


# ════════════════════════════════════════════════════════════════════
# 5. OPTIONAL: SMOTE (hanya pada training set di tiap fold)
# ════════════════════════════════════════════════════════════════════
def apply_smote_if_enabled(X_train, y_train):
    """
    SMOTE menghasilkan sampel sintetis kelas minoritas.
    Hanya diterapkan pada training fold agar test fold tetap "bersih".

    Alasan tidak default: dataset Pima hanya 768 baris; SMOTE pada
    data sekecil ini bisa overfitting karena sampel sintetis terlalu
    mirip dengan aslinya.
    """
    if not USE_SMOTE:
        return X_train, y_train
    from imblearn.over_sampling import SMOTE
    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"  SMOTE: {len(X_train)} -> {len(X_res)} sampel")
    return X_res, y_res


# ════════════════════════════════════════════════════════════════════
# 6. CROSS-VALIDATION
# ════════════════════════════════════════════════════════════════════
def cross_validate_models(pipelines: dict, X_train, y_train) -> pd.DataFrame:
    """
    Stratified K-Fold menjaga rasio kelas di setiap fold.
    Alasan: pada dataset imbalanced, random fold bisa menghasilkan
    fold tanpa kelas positif -> evaluasi menyesatkan.

    Metrik: recall (target utama), roc_auc, precision, f1.
    """
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION (Stratified 5-Fold)")
    print("=" * 60)

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["recall", "precision", "f1", "roc_auc"]
    results = []

    for name, pipe in pipelines.items():
        cv_results = cross_validate(
            pipe, X_train, y_train,
            cv=skf, scoring=scoring, return_train_score=False, n_jobs=-1
        )
        row = {
            "Model": name,
            "Recall (CV)": f"{cv_results['test_recall'].mean():.3f} ± {cv_results['test_recall'].std():.3f}",
            "ROC-AUC (CV)": f"{cv_results['test_roc_auc'].mean():.3f} ± {cv_results['test_roc_auc'].std():.3f}",
            "Precision (CV)": f"{cv_results['test_precision'].mean():.3f} ± {cv_results['test_precision'].std():.3f}",
            "F1 (CV)": f"{cv_results['test_f1'].mean():.3f} ± {cv_results['test_f1'].std():.3f}",
        }
        results.append(row)
        print(f"\n{name}:")
        for k, v in row.items():
            if k != "Model":
                print(f"  {k}: {v}")

    return pd.DataFrame(results)


# ════════════════════════════════════════════════════════════════════
# 7. THRESHOLD TUNING
# ════════════════════════════════════════════════════════════════════
def find_optimal_threshold(pipe, X_val, y_val, model_name: str) -> float:
    """
    Alasan: threshold default 0.5 memperlakukan false positive dan
    false negative sama. Dalam screening diabetes, false negative
    (pasien sakit lolos) jauh lebih berbahaya.

    Strategi: Youden's J statistic (sensitivity + specificity - 1)
    dari kurva ROC -> threshold yang memaksimalkan keseimbangan antara
    menangkap kasus positif dan tidak terlalu banyak false alarm.

    PENTING: threshold dihitung pada validation set (bukan test set)
    agar evaluasi final pada test set tetap tidak bias.
    """
    y_proba = pipe.predict_proba(X_val)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_val, y_proba)

    # Youden's J = TPR - FPR -> titik terjauh dari garis diagonal ROC
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_threshold = thresholds[best_idx]

    print(f"\n  Optimal threshold ({model_name}): {best_threshold:.3f}")
    print(f"  (Youden's J = {j_scores[best_idx]:.3f})")
    return best_threshold


# ════════════════════════════════════════════════════════════════════
# 8. FINAL EVALUATION ON TEST SET
# ════════════════════════════════════════════════════════════════════
def evaluate_on_test(pipelines: dict, X_train, y_train, X_test, y_test):
    """
    Evaluasi final pada held-out test set.
    Model di-fit pada seluruh training set (bukan fold).
    Threshold dituning pada validation split dari training set (bukan test set)
    agar evaluasi pada test set tidak bias.
    """
    print("\n" + "=" * 60)
    print("EVALUASI PADA TEST SET")
    print("=" * 60)

    # Pisahkan validation set dari training untuk threshold tuning
    X_tr_fit, X_val, y_tr_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )

    trained = {}
    fig_cm, axes_cm = plt.subplots(1, 3, figsize=(16, 4))
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))

    for idx, (name, pipe) in enumerate(pipelines.items()):
        # Fit pada training set (tanpa validation)
        X_tr, y_tr = X_tr_fit.copy(), y_tr_fit.copy()
        if USE_SMOTE:
            X_tr, y_tr = apply_smote_if_enabled(X_tr, y_tr)
        pipe.fit(X_tr, y_tr)

        # Threshold tuning pada validation set (BUKAN test set)
        threshold = find_optimal_threshold(pipe, X_val, y_val, name)

        # Re-fit pada SELURUH training set untuk evaluasi final
        X_tr_full, y_tr_full = X_train.copy(), y_train.copy()
        if USE_SMOTE:
            X_tr_full, y_tr_full = apply_smote_if_enabled(X_tr_full, y_tr_full)
        pipe.fit(X_tr_full, y_tr_full)
        trained[name] = pipe

        # Probabilitas pada test set (evaluasi final)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        # Prediksi dengan threshold optimal
        y_pred_default = pipe.predict(X_test)
        y_pred_tuned = (y_proba >= threshold).astype(int)

        # Metrik
        roc_auc = roc_auc_score(y_test, y_proba)
        print(f"\n{'-' * 50}")
        print(f"MODEL: {name}")
        print(f"{'-' * 50}")
        print(f"ROC-AUC: {roc_auc:.4f}")

        print(f"\n--- Threshold = 0.50 (default) ---")
        print(classification_report(y_test, y_pred_default,
              target_names=["Tidak Diabetes", "Diabetes"]))

        print(f"--- Threshold = {threshold:.3f} (tuned) ---")
        print(classification_report(y_test, y_pred_tuned,
              target_names=["Tidak Diabetes", "Diabetes"]))

        recall_default = recall_score(y_test, y_pred_default)
        recall_tuned = recall_score(y_test, y_pred_tuned)
        print(f"  Recall improvement: {recall_default:.3f} -> {recall_tuned:.3f} "
              f"(+{recall_tuned - recall_default:.3f})")

        # Confusion matrix (threshold tuned)
        cm = confusion_matrix(y_test, y_pred_tuned)
        ConfusionMatrixDisplay(cm, display_labels=["Tidak\nDiabetes", "Diabetes"]).plot(
            ax=axes_cm[idx], cmap="Blues", colorbar=False
        )
        axes_cm[idx].set_title(f"{name}\n(threshold={threshold:.2f})")

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random (AUC=0.500)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("ROC Curve — Perbandingan Model")
    ax_roc.legend()
    ax_roc.grid(alpha=0.3)

    fig_cm.suptitle("Confusion Matrix (Threshold Tuned)", fontsize=14)
    fig_cm.tight_layout()
    fig_cm.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig_cm)
    fig_roc.savefig("roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig_roc)
    print("\n[OK] Grafik disimpan: confusion_matrices.png, roc_curves.png")

    return trained


# ════════════════════════════════════════════════════════════════════
# 9. FEATURE IMPORTANCE
# ════════════════════════════════════════════════════════════════════
def plot_feature_importance(trained: dict, feature_names: list):
    """
    - Logistic Regression: koefisien model (sudah di-scale, comparable).
    - Random Forest: impurity-based feature importance.
    - LightGBM: gain-based feature importance.

    Alasan: mengetahui fitur mana yang paling berpengaruh membantu
    interpretasi medis dan validasi bahwa model belajar pola yang masuk akal
    (misal: Glucose dan BMI seharusnya penting secara klinis).
    """
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE")
    print("=" * 60)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for idx, (name, pipe) in enumerate(trained.items()):
        model = pipe.named_steps["model"]

        if hasattr(model, "coef_"):
            # Logistic Regression — koefisien
            importance = model.coef_[0]
            label = "Coefficient (scaled)"
        else:
            # Tree-based — feature importance
            importance = model.feature_importances_
            label = "Importance"

        # Sort by absolute value
        sorted_idx = np.argsort(np.abs(importance))
        sorted_names = [feature_names[i] for i in sorted_idx]
        sorted_imp = importance[sorted_idx]

        colors = ["#e74c3c" if v > 0 else "#3498db" for v in sorted_imp]
        axes[idx].barh(sorted_names, sorted_imp, color=colors)
        axes[idx].set_xlabel(label)
        axes[idx].set_title(name)
        axes[idx].axvline(0, color="black", linewidth=0.5)

        # Print top 3
        top3_idx = np.argsort(np.abs(importance))[::-1][:3]
        print(f"\n{name} — Top 3 fitur:")
        for rank, i in enumerate(top3_idx, 1):
            print(f"  {rank}. {feature_names[i]:30s} = {importance[i]:+.4f}")

    fig.suptitle("Feature Importance per Model", fontsize=14)
    fig.tight_layout()
    fig.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\n[OK] Grafik disimpan: feature_importance.png")


# ════════════════════════════════════════════════════════════════════
# 10. EDA RINGKAS (bonus)
# ════════════════════════════════════════════════════════════════════
def quick_eda(df: pd.DataFrame):
    """EDA singkat: distribusi fitur & korelasi."""
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    for i, col in enumerate(df.columns):
        if i >= 9:
            break
        ax = axes[i]
        df.groupby("Outcome")[col].hist(alpha=0.6, ax=ax, bins=25, legend=True)
        ax.set_title(col)
        ax.set_xlabel("")
    fig.suptitle("Distribusi Fitur per Kelas", fontsize=14)
    fig.tight_layout()
    fig.savefig("eda_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Correlation heatmap
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax2)
    ax2.set_title("Correlation Heatmap")
    fig2.tight_layout()
    fig2.savefig("eda_correlation.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print("[OK] Grafik EDA disimpan: eda_distributions.png, eda_correlation.png")


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════
def main():
    # 1. Load
    df = load_data("diabetes.csv")

    # 2. EDA
    quick_eda(df)

    # 3. Replace invalid zeros
    df = replace_zeros_with_nan(df)

    # 4. Split SEBELUM imputasi (anti data leakage)
    X_train, X_test, y_train, y_test = split_data(df)

    # 5. Build pipelines (imputer + scaler + model)
    pipelines = build_pipelines()

    # 6. Cross-validation pada training set
    cv_results = cross_validate_models(pipelines, X_train, y_train)

    # 7. Final evaluation + threshold tuning pada test set
    trained = evaluate_on_test(pipelines, X_train, y_train, X_test, y_test)

    # 8. Feature importance
    feature_names = X_train.columns.tolist()
    plot_feature_importance(trained, feature_names)

    # 9. Simpan ringkasan CV
    cv_results.to_csv("cv_results.csv", index=False)
    print(f"\n[OK] Hasil CV disimpan: cv_results.csv")

    print("\n" + "=" * 60)
    print("PIPELINE SELESAI")
    print("=" * 60)


if __name__ == "__main__":
    main()
