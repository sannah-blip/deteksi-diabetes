"""
Konstanta bersama antara proses training dan web app.

Dipisah dari diabetes_pipeline.py agar app.py tidak perlu meng-import
lightgbm/matplotlib/seaborn (library training yang berat) saat deploy.
"""

# Nilai 0 pada kolom ini tidak mungkin secara medis -> dianggap data hilang.
ZERO_INVALID_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
