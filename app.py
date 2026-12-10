"""
Flask web app untuk prediksi risiko diabetes.
Menggunakan model hasil train_model.py.

Alur singkat:
1. User membuka halaman "/" -> form ditampilkan.
2. User mengisi data klinis -> JavaScript mengirim POST ke "/predict".
3. Server mengubah input menjadi DataFrame, lalu memanggil pipeline model.
4. Model mengembalikan probabilitas -> dikirim balik sebagai JSON ke browser.

Jalankan: python app.py
"""
import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

# Import konstanta dari config.py (bukan diabetes_pipeline.py) agar web app
# tidak ikut memuat library training yang berat seperti lightgbm/matplotlib.
from config import ZERO_INVALID_COLS

# Membuat instance aplikasi Flask.
app = Flask(__name__)

# Model disimpan di variabel global dan hanya dimuat sekali (lazy loading).
# Tujuannya agar file model.joblib tidak dibaca ulang di setiap request.
_model_data = None


def _load_model():
    """Memuat model dari model.joblib saat pertama kali dibutuhkan."""
    global _model_data
    if _model_data is None:
        # Path dibuat relatif terhadap lokasi app.py agar aman dijalankan dari folder mana pun.
        model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
        _model_data = joblib.load(model_path)
    return _model_data


# Set dipakai agar pengecekan "kolom ini invalid jika 0?" menjadi cepat (O(1)).
_ZERO_INVALID_SET = set(ZERO_INVALID_COLS)

# Info setiap fitur untuk ditampilkan di form:
# label, batas min/max (validasi HTML), step input, satuan, dan placeholder.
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
    """Halaman utama: menampilkan form + edukasi + performa model."""
    md = _load_model()
    # Data model dikirim ke template agar angka AUC, recall, threshold,
    # dan feature importance bisa ditampilkan tanpa hardcode di HTML.
    return render_template(
        "index.html",
        features=md["feature_names"],          # urutan kolom sesuai saat training
        feature_info=FEATURE_INFO,             # label & batas input per fitur
        model_auc=f"{md['auc']:.3f}",          # contoh: 0.812
        model_recall=f"{md['recall']:.1%}",    # contoh: 74.5%
        threshold=f"{md['threshold']:.3f}",    # contoh: 0.340
        feature_importances=md["feature_importances"],
    )


@app.route("/__diag")
def __diag():
    """Route sementara untuk mengecek versi library di server deploy."""
    import sys
    import sklearn
    info = {
        "python": sys.version,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }
    try:
        _load_model()
        info["model"] = "ok"
    except Exception as e:
        info["model"] = f"{type(e).__name__}: {e}"
    return jsonify(info)


@app.route("/predict", methods=["POST"])
def predict():
    """Menerima data form (JSON), mengembalikan probabilitas & kategori risiko."""
    try:
        # 1. Ambil body request sebagai JSON.
        data = request.get_json(silent=True)
        if data is None:
            return jsonify({"error": "Input tidak valid (bukan JSON)"}), 400

        # 2. Ambil komponen model yang sudah dilatih.
        md = _load_model()
        feature_names = md["feature_names"]
        pipeline = md["pipeline"]
        thresh = md["threshold"]

        # 3. Ubah input JSON menjadi dictionary {nama_fitur: float}.
        values = {f: float(data[f]) for f in feature_names}

        # 4. Nilai 0 pada kolom medis tertentu dianggap "tidak diketahui",
        #    lalu diganti NaN agar SimpleImputer di dalam pipeline mengisi median.
        #    Ini harus sama persis dengan perlakuan saat training.
        for col in _ZERO_INVALID_SET:
            if values[col] == 0:
                values[col] = np.nan

        # 5. Bentuk satu baris DataFrame dengan urutan kolom yang benar.
        X = pd.DataFrame([values], columns=feature_names)

        # 6. Prediksi probabilitas kelas diabetes (kolom ke-1).
        proba = pipeline.predict_proba(X)[0, 1]
        is_diabetic = int(proba >= thresh)

        # 7. Tentukan kategori risiko untuk tampilan (warna & label).
        if proba < 0.25:
            risk = "Rendah"
            risk_color = "#22c55e"    # hijau
        elif proba < thresh:
            risk = "Sedang"
            risk_color = "#f59e0b"    # oranye
        elif proba < 0.65:
            risk = "Tinggi"
            risk_color = "#ef4444"    # merah
        else:
            risk = "Sangat Tinggi"
            risk_color = "#dc2626"    # merah tua

        # 8. Kirim hasil ke browser dalam format JSON.
        return jsonify({
            "probability": round(proba * 100, 1),   # persen, 1 desimal
            "prediction": is_diabetic,              # 1 = diabetes, 0 = tidak
            "label": "Positif Diabetes" if is_diabetic else "Negatif Diabetes",
            "risk": risk,
            "risk_color": risk_color,
            "threshold": round(thresh * 100, 1),
        })
    except Exception as e:
        # Jika ada input yang hilang/bermasalah, kembalikan pesan error yang jelas.
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    # Mode lokal: cetak info model lalu jalankan server.
    md = _load_model()
    print(f"Model loaded: AUC={md['auc']:.3f}, Recall={md['recall']:.1%}, Threshold={md['threshold']:.3f}")

    # Platform deploy (Render/Railway/Heroku) memberi port lewat environment
    # variable PORT dan mewajibkan bind ke 0.0.0.0, bukan 127.0.0.1.
    port = int(os.environ.get("PORT", 5000))
    print(f"Open http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", debug=False, port=port)
