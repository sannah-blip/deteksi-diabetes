"""
Flask web app for diabetes risk prediction.
Uses the trained model from train_model.py.
Run: python app.py
"""
import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

# Import dari pipeline utama (satu sumber kebenaran)
from diabetes_pipeline import ZERO_INVALID_COLS

app = Flask(__name__)

# Load model (lazy: hanya saat pertama kali dibutuhkan atau saat __main__)
_model_data = None

def _load_model():
    global _model_data
    if _model_data is None:
        model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
        _model_data = joblib.load(model_path)
    return _model_data

# Kolom invalid-zero sebagai set untuk lookup cepat
_ZERO_INVALID_SET = set(ZERO_INVALID_COLS)

# Reference ranges for input validation hints
FEATURE_INFO = {
    "Pregnancies":              {"label": "Jumlah Kehamilan",             "min": 0,   "max": 20,   "step": 1,     "unit": "kali",   "placeholder": "0-17"},
    "Glucose":                  {"label": "Kadar Glukosa",               "min": 44,  "max": 300,  "step": 1,     "unit": "mg/dL",  "placeholder": "70-200"},
    "BloodPressure":            {"label": "Tekanan Darah (Diastolik)",   "min": 24,  "max": 200,  "step": 1,     "unit": "mmHg",   "placeholder": "40-130"},
    "SkinThickness":            {"label": "Ketebalan Kulit Trisep",      "min": 0,   "max": 100,  "step": 1,     "unit": "mm",     "placeholder": "0 jika tidak tahu"},
    "Insulin":                  {"label": "Insulin Serum (2 Jam)",       "min": 0,   "max": 900,  "step": 1,     "unit": "mu U/ml","placeholder": "0 jika tidak tahu"},
    "BMI":                      {"label": "Body Mass Index (BMI)",       "min": 10,  "max": 70,   "step": 0.1,   "unit": "kg/m2",  "placeholder": "18.5-50"},
    "DiabetesPedigreeFunction": {"label": "Diabetes Pedigree Function",  "min": 0,   "max": 3,    "step": 0.001, "unit": "",       "placeholder": "0.08-2.42"},
    "Age":                      {"label": "Usia",                        "min": 15,  "max": 100,  "step": 1,     "unit": "tahun",  "placeholder": "21-81"},
}


@app.route("/")
def index():
    md = _load_model()
    return render_template(
        "index.html",
        features=md["feature_names"],
        feature_info=FEATURE_INFO,
        model_auc=f"{md['auc']:.3f}",
        model_recall=f"{md['recall']:.1%}",
        threshold=f"{md['threshold']:.3f}",
        feature_importances=md["feature_importances"],
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)
        if data is None:
            return jsonify({"error": "Input tidak valid (bukan JSON)"}), 400

        md = _load_model()
        feature_names = md["feature_names"]
        pipeline = md["pipeline"]
        thresh = md["threshold"]

        values = {f: float(data[f]) for f in feature_names}

        # Ganti 0 -> NaN pada kolom yang secara medis mustahil nol,
        # agar SimpleImputer dalam pipeline mengisi median (sama seperti training)
        for col in _ZERO_INVALID_SET:
            if values[col] == 0:
                values[col] = np.nan

        X = pd.DataFrame([values], columns=feature_names)

        proba = pipeline.predict_proba(X)[0, 1]
        is_diabetic = int(proba >= thresh)

        # Risk level
        if proba < 0.25:
            risk = "Rendah"
            risk_color = "#22c55e"
        elif proba < thresh:
            risk = "Sedang"
            risk_color = "#f59e0b"
        elif proba < 0.65:
            risk = "Tinggi"
            risk_color = "#ef4444"
        else:
            risk = "Sangat Tinggi"
            risk_color = "#dc2626"

        return jsonify({
            "probability": round(proba * 100, 1),
            "prediction": is_diabetic,
            "label": "Positif Diabetes" if is_diabetic else "Negatif Diabetes",
            "risk": risk,
            "risk_color": risk_color,
            "threshold": round(thresh * 100, 1),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    md = _load_model()
    print(f"Model loaded: AUC={md['auc']:.3f}, Recall={md['recall']:.1%}, Threshold={md['threshold']:.3f}")
    print("Open http://127.0.0.1:5000")
    app.run(debug=False, port=5000)
