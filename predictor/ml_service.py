"""
Layanan Inferensi & Pembacaan Metrik Machine Learning
=====================================================
Modul ini menghubungkan aplikasi web Django dengan artefak model hasil
pelatihan (`artifacts/pdm_model.pkl` dan `artifacts/metrics.json`).

Fitur utama:
1. Lazy-loading + caching model satu kali di memori (`@lru_cache`).
2. Penyusunan DataFrame input agar urutan kolom persis sama seperti saat training.
3. Perhitungan kelas prediksi (0 = Normal, 1 = Berisiko Gagal), probabilitas risiko (%),
   tingkat risiko (Rendah / Sedang / Tinggi), dan rekomendasi tindakan teknis.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "pdm_model.pkl"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"

TYPE_DISPLAY_LABELS = {
    "L": "L (Kualitas Rendah)",
    "M": "M (Kualitas Menengah)",
    "H": "H (Kualitas Tinggi)",
}


@lru_cache(maxsize=1)
def get_model_bundle() -> dict[str, Any]:
    """
    Memuat bundle model terbaik dari `artifacts/pdm_model.pkl` sekali saja (cached).
    Jika berkas belum ada, arahkan pengguna menjalankan `python ml/train.py`.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Artefak model belum ditemukan di {MODEL_PATH}. "
            "Jalankan `python ml/train.py` terlebih dahulu."
        )
    return joblib.load(MODEL_PATH)


def get_evaluation_metrics() -> dict[str, Any]:
    """Membaca hasil evaluasi aktual kedua model dari `artifacts/metrics.json`."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Berkas metrik belum ditemukan di {METRICS_PATH}. "
            "Jalankan `python ml/train.py` terlebih dahulu."
        )
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _build_recommendation(
    prediction: int,
    failure_prob_pct: float,
    cleaned_data: dict[str, Any],
) -> tuple[str, str]:
    """
    Menentukan kategori ambang risiko (Rendah / Sedang / Tinggi) dan menyusun
    rekomendasi perawatan teknis berdasarkan probabilitas serta parameter fisik.
    """
    air_temp = float(cleaned_data["air_temperature"])
    process_temp = float(cleaned_data["process_temperature"])
    rotational_speed = float(cleaned_data["rotational_speed"])
    torque = float(cleaned_data["torque"])
    tool_wear = float(cleaned_data["tool_wear"])
    temp_diff = process_temp - air_temp

    # Identifikasi indikator teknis yang perlu dicek oleh teknisi lapangan.
    technical_notes: list[str] = []
    if tool_wear >= 180:
        technical_notes.append(
            f"keausan alat tinggi ({int(tool_wear)} menit) — periksa dan jadwalkan penggantian pahat potong"
        )
    if torque >= 55.0:
        technical_notes.append(
            f"beban torsi tinggi ({torque:.1f} Nm) — cek potensi kelebihan beban atau kemacetan mekanis"
        )
    if rotational_speed < 1350 or rotational_speed > 2400:
        technical_notes.append(
            f"kecepatan putar di area ekstrem ({int(rotational_speed)} rpm) — evaluasi stabilitas putaran spindel"
        )
    if temp_diff <= 8.6:
        technical_notes.append(
            f"selisih suhu proses-udara sempit ({temp_diff:.1f} K) — periksa sistem pendingin & disipasi panas"
        )

    if prediction == 1 or failure_prob_pct >= 50.0:
        risk_level = "Tinggi"
        base_msg = (
            "Segera lakukan inspeksi terencana dan hentikan mesin pada jeda aman terdekat "
            "untuk mencegah downtime tak terduga."
        )
        if technical_notes:
            return risk_level, f"{base_msg} Fokus pemeriksaan: {'; '.join(technical_notes)}."
        return risk_level, f"{base_msg} Lakukan inspeksi menyeluruh pada pahat, torsi penggerak, dan pendinginan."

    if failure_prob_pct >= 25.0:
        risk_level = "Sedang"
        base_msg = (
            "Kondisi mesin masih beroperasi normal, namun probabilitas risiko mulai meningkat. "
            "Jadwalkan inspeksi preventif pada pergantian shift berikutnya."
        )
        if technical_notes:
            return risk_level, f"{base_msg} Catatan parameter: {'; '.join(technical_notes)}."
        return risk_level, base_msg

    risk_level = "Rendah"
    return (
        risk_level,
        "Mesin berada dalam kondisi kerja optimal. Lanjutkan pemantauan sensor berkala "
        "dan ikuti jadwal perawatan preventif standar.",
    )


def predict_machine_failure(cleaned_data: dict[str, Any]) -> dict[str, Any]:
    """
    Menjalankan inferensi machine learning untuk 1 set input parameter mesin.

    Parameter `cleaned_data` berasal dari `MachineParameterForm.cleaned_data`
    atau dictionary dengan kunci: `machine_type`, `air_temperature`,
    `process_temperature`, `rotational_speed`, `torque`, dan `tool_wear`.
    """
    bundle = get_model_bundle()
    pipeline = bundle["pipeline"]
    feature_columns: list[str] = bundle["feature_columns"]

    # Petakan input aplikasi ke nama kolom asli dataset AI4I 2020.
    row_dict = {
        "Type": str(cleaned_data["machine_type"]),
        "Air temperature [K]": float(cleaned_data["air_temperature"]),
        "Process temperature [K]": float(cleaned_data["process_temperature"]),
        "Rotational speed [rpm]": float(cleaned_data["rotational_speed"]),
        "Torque [Nm]": float(cleaned_data["torque"]),
        "Tool wear [min]": float(cleaned_data["tool_wear"]),
    }

    # Susun DataFrame sesuai urutan kolom yang dipakai saat training.
    input_df = pd.DataFrame([row_dict], columns=feature_columns)

    predicted_class = int(pipeline.predict(input_df)[0])
    probabilities = pipeline.predict_proba(input_df)[0]

    # Pastikan probabilitas selalu berada di rentang 0.0 - 100.0%.
    failure_prob_pct = round(min(max(float(probabilities[1]) * 100.0, 0.0), 100.0), 2)
    normal_prob_pct = round(100.0 - failure_prob_pct, 2)

    is_failure_risk = predicted_class == 1
    status_label = "BERISIKO GAGAL" if is_failure_risk else "NORMAL"
    risk_level, recommendation = _build_recommendation(
        predicted_class, failure_prob_pct, cleaned_data
    )

    input_summary = [
        {
            "label": "Tipe Mesin / Kualitas",
            "value": TYPE_DISPLAY_LABELS.get(row_dict["Type"], row_dict["Type"]),
            "unit": "-",
        },
        {
            "label": "Suhu Udara",
            "value": f"{row_dict['Air temperature [K]']:.1f}",
            "unit": "K",
        },
        {
            "label": "Suhu Proses",
            "value": f"{row_dict['Process temperature [K]']:.1f}",
            "unit": "K",
        },
        {
            "label": "Kecepatan Putar",
            "value": f"{int(round(row_dict['Rotational speed [rpm]']))}",
            "unit": "rpm",
        },
        {
            "label": "Torsi",
            "value": f"{row_dict['Torque [Nm]']:.1f}",
            "unit": "Nm",
        },
        {
            "label": "Tingkat Keausan Alat",
            "value": f"{int(round(row_dict['Tool wear [min]']))}",
            "unit": "menit",
        },
    ]

    return {
        "prediction": predicted_class,
        "status_label": status_label,
        "is_failure_risk": is_failure_risk,
        "failure_probability_pct": failure_prob_pct,
        "normal_probability_pct": normal_prob_pct,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "input_summary": input_summary,
        "model_name": bundle.get("model_name", "Gradient Boosting Classifier"),
    }
