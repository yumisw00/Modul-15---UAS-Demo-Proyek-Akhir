"""
Skrip Pelatihan & Evaluasi Model Predictive Maintenance (AI4I 2020)
==================================================================
Modul ini dijalankan secara mandiri (`python ml/train.py`) untuk:
1. Memuat dan memvalidasi dataset asli `data/ai4i2020.csv`.
2. Menghapus kolom identitas dan kolom sub-kegagalan (mencegah data leakage).
3. Membagi data secara stratified 80:20 sebelum tahap fitting preprocessing.
4. Melatih model utama GradientBoostingClassifier (dengan sample_weight seimbang)
   dan model pembanding LogisticRegression (class_weight='balanced').
5. Mengevaluasi kedua model pada data uji, menyimpan metrik aktual ke
   `artifacts/metrics.json`, menyimpan grafik ke `predictor/static/predictor/`,
   serta menyimpan pipeline model terbaik ke `artifacts/pdm_model.pkl`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

# Gunakan backend non-interaktif agar skrip aman dijalankan di server/terminal tanpa GUI.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

# ==============================================================================
# KONFIGURASI PATH & SKEMA FITUR DATASET
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "pdm_model.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
STATIC_DIR = BASE_DIR / "predictor" / "static" / "predictor"
CONFUSION_MATRIX_PATH = STATIC_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PATH = STATIC_DIR / "feature_importance.png"

# Kolom identitas tidak memiliki makna fisis untuk generalisasi prediksi.
ID_COLUMNS = ["UDI", "Product ID"]

# Kolom sub-kegagalan wajib dihapus karena menjadi data leakage langsung
# terhadap target (`Machine failure` bernilai 1 jika minimal satu sub-mode bernilai 1).
LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# Enam fitur operasional yang tersedia sebelum kegagalan terjadi.
CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "Machine failure"

# Pemetaan nama fitur ke label Bahasa Indonesia untuk grafik & antarmuka.
FEATURE_LABELS_ID = {
    "Type": "Tipe Produk/Mesin (Type)",
    "Air temperature [K]": "Suhu Udara [K]",
    "Process temperature [K]": "Suhu Proses [K]",
    "Rotational speed [rpm]": "Kecepatan Putar [rpm]",
    "Torque [Nm]": "Torsi [Nm]",
    "Tool wear [min]": "Keausan Alat [menit]",
}

RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_and_validate_data(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Membaca CSV dataset dan memvalidasi kelengkapan kolom serta missing values."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {csv_path}. Pastikan file data/ai4i2020.csv tersedia."
        )

    # Gunakan encoding utf-8-sig untuk membersihkan BOM (\ufeff) bila ada di header CSV.
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    expected_columns = set(ID_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN] + LEAKAGE_COLUMNS)
    missing_columns = sorted(expected_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak lengkap pada dataset: {missing_columns}")

    # Validasi nilai kosong (missing values) per kolom.
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing = sum(missing_counts.values())

    if total_missing > 0:
        # Jika ada baris kosong pada dataset hasil unduhan, bersihkan baris tanpa target/fitur.
        df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)

    target_counts = df[TARGET_COLUMN].value_counts().to_dict()
    total_rows = int(len(df))
    failure_rows = int(target_counts.get(1, 0))
    normal_rows = int(target_counts.get(0, 0))

    dataset_summary = {
        "total_rows": total_rows,
        "total_columns_raw": int(df.shape[1]),
        "missing_values_total": int(total_missing),
        "normal_count": normal_rows,
        "failure_count": failure_rows,
        "failure_rate_pct": round((failure_rows / total_rows) * 100.0, 2) if total_rows else 0.0,
    }
    return df, dataset_summary


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Menghapus kolom ID & leakage, lalu memisahkan matriks fitur X dan target y."""
    df_clean = df.drop(columns=ID_COLUMNS + LEAKAGE_COLUMNS).copy()
    X = df_clean[FEATURE_COLUMNS].copy()
    y = df_clean[TARGET_COLUMN].astype(int).copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """
    Membuat instance baru ColumnTransformer untuk preprocessing fitur.
    Setiap model harus mendapat instance baru agar proses fit tidak saling menimpa.
    """
    categorical_transformer = OneHotEncoder(
        categories=[["L", "M", "H"]],
        handle_unknown="ignore",
        sparse_output=False,
    )
    numeric_transformer = StandardScaler()

    return ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
            ("num", numeric_transformer, NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, Pipeline]:
    """
    Melatih dua model klasifikasi pada data latih:
    1. Model utama: GradientBoostingClassifier dengan bobot sampel seimbang.
    2. Model pembanding (baseline): LogisticRegression dengan class_weight='balanced'.
    """
    # Hitung bobot tiap sampel latih untuk mengatasi ketimpangan kelas (~3,4% gagal).
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    gb_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                GradientBoostingClassifier(
                    n_estimators=150,
                    learning_rate=0.1,
                    max_depth=4,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    gb_pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)

    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    lr_pipeline.fit(X_train, y_train)

    return {
        "gradient_boosting": gb_pipeline,
        "logistic_regression": lr_pipeline,
    }


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_key: str,
    display_name: str,
) -> dict[str, Any]:
    """Menghitung seluruh metrik klasifikasi biner & Confusion Matrix pada data uji."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_test, y_prob))

    return {
        "model_key": model_key,
        "model_name": display_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "f1_score_pct": round(f1 * 100.0, 2),
        "roc_auc_pct": round(auc * 100.0, 2),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def extract_feature_importances(gb_pipeline: Pipeline) -> list[dict[str, Any]]:
    """
    Mengambil bobot fitur dari GradientBoostingClassifier dan menggabungkan
    kolom one-hot `Type` kembali ke 6 fitur asli agar mudah diinterpretasikan.
    """
    preprocessor: ColumnTransformer = gb_pipeline.named_steps["preprocessor"]
    classifier: GradientBoostingClassifier = gb_pipeline.named_steps["classifier"]

    transformed_names = preprocessor.get_feature_names_out()
    raw_importances = classifier.feature_importances_

    aggregated: dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    for feat_name, importance in zip(transformed_names, raw_importances):
        if feat_name.startswith("cat__Type"):
            aggregated["Type"] += float(importance)
        elif feat_name.startswith("num__"):
            original_col = feat_name.replace("num__", "", 1)
            if original_col in aggregated:
                aggregated[original_col] += float(importance)

    sorted_items = sorted(aggregated.items(), key=lambda item: item[1], reverse=True)
    return [
        {
            "feature": col,
            "label_id": FEATURE_LABELS_ID.get(col, col),
            "importance": round(val, 4),
            "importance_pct": round(val * 100.0, 2),
        }
        for col, val in sorted_items
    ]


def save_confusion_matrix_plot(
    cm_matrix: list[list[int]],
    model_name: str,
    output_path: Path,
) -> None:
    """Membuat dan menyimpan visualisasi heatmap Confusion Matrix ke file PNG."""
    cm_array = np.array(cm_matrix)
    cell_tags = [["TN", "FP"], ["FN", "TP"]]

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(cm_array, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Normal (0)", "Berisiko Gagal (1)"]
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Prediksi Model",
        ylabel="Kondisi Aktual",
        title=f"Confusion Matrix — {model_name}\n(Data Uji 20%, n = {int(cm_array.sum())})",
    )
    plt.setp(ax.get_xticklabels(), fontsize=10, fontweight="normal")
    plt.setp(ax.get_yticklabels(), fontsize=10, fontweight="normal")

    threshold = cm_array.max() / 2.0
    for i in range(cm_array.shape[0]):
        for j in range(cm_array.shape[1]):
            value = int(cm_array[i, j])
            color = "white" if value > threshold else "#0f172a"
            ax.text(
                j,
                i,
                f"{cell_tags[i][j]}\n{value}",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_plot(
    feature_importances: list[dict[str, Any]],
    model_name: str,
    output_path: Path,
) -> None:
    """Membuat dan menyimpan grafik batang horizontal Feature Importance."""
    # Balik urutan agar fitur terpenting muncul di posisi paling atas.
    ordered = list(reversed(feature_importances))
    labels = [item["label_id"] for item in ordered]
    values_pct = [item["importance_pct"] for item in ordered]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    colors = ["#94a3b8" if v < 10 else "#2563eb" for v in values_pct]
    if colors:
        colors[-1] = "#1d4ed8"

    bars = ax.barh(labels, values_pct, color=colors, height=0.58)
    ax.set_xlabel("Kontribusi Fitur (%)", fontsize=10, fontweight="normal")
    ax.set_title(
        f"Tingkat Kepentingan Fitur — {model_name}",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlim(0, max(values_pct) * 1.22 if values_pct else 100)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values_pct):
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color="#0f172a",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Alur utama pelatihan, evaluasi, penyimpanan grafik, dan serialisasi model."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PELATIHAN MODEL PREDICTIVE MAINTENANCE (AI4I 2020)")
    print("=" * 70)

    # 1. Muat & validasi dataset asli
    df, dataset_summary = load_and_validate_data(DATA_PATH)
    print(
        f"[1/6] Dataset termuat: {dataset_summary['total_rows']} baris, "
        f"{dataset_summary['total_columns_raw']} kolom | "
        f"Missing values: {dataset_summary['missing_values_total']} | "
        f"Gagal: {dataset_summary['failure_count']} ({dataset_summary['failure_rate_pct']}%)"
    )

    # 2. Hapus ID & kolom leakage, lalu pisahkan fitur dan target
    X, y = prepare_features_and_target(df)
    print(f"[2/6] Fitur bersih (tanpa ID & leakage): {FEATURE_COLUMNS}")

    # 3. Stratified Train/Test Split 80:20 sebelum fitting preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(
        f"[3/6] Split 80:20 stratified selesai -> "
        f"Train: {len(X_train)} (gagal={int(y_train.sum())}), "
        f"Test: {len(X_test)} (gagal={int(y_test.sum())})"
    )

    # 4. Latih model utama dan model pembanding
    models = train_models(X_train, y_train)
    print("[4/6] Pelatihan GradientBoostingClassifier & LogisticRegression selesai.")

    # 5. Evaluasi objektif kedua model pada data uji
    gb_metrics = evaluate_model(
        models["gradient_boosting"],
        X_test,
        y_test,
        model_key="gradient_boosting",
        display_name="Gradient Boosting Classifier",
    )
    lr_metrics = evaluate_model(
        models["logistic_regression"],
        X_test,
        y_test,
        model_key="logistic_regression",
        display_name="Logistic Regression (Baseline)",
    )

    # Pilih model terbaik berdasarkan F1-Score pada kelas minoritas kegagalan.
    best_key = (
        "gradient_boosting"
        if gb_metrics["f1_score"] >= lr_metrics["f1_score"]
        else "logistic_regression"
    )
    best_pipeline = models[best_key]
    best_metrics = gb_metrics if best_key == "gradient_boosting" else lr_metrics

    feature_importances = extract_feature_importances(models["gradient_boosting"])

    print("[5/6] Hasil Evaluasi Test Set (2.000 data):")
    for m in (gb_metrics, lr_metrics):
        cm = m["confusion_matrix"]
        print(
            f"  - {m['model_name']}: "
            f"Acc={m['accuracy_pct']}% | Prec={m['precision_pct']}% | "
            f"Rec={m['recall_pct']}% | F1={m['f1_score_pct']}% | "
            f"ROC-AUC={m['roc_auc_pct']}% | "
            f"CM(TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']})"
        )

    # Simpan grafik evaluasi ke folder static Django
    save_confusion_matrix_plot(
        best_metrics["confusion_matrix"]["matrix"],
        best_metrics["model_name"],
        CONFUSION_MATRIX_PATH,
    )
    save_feature_importance_plot(
        feature_importances,
        "Gradient Boosting Classifier",
        FEATURE_IMPORTANCE_PATH,
    )

    # 6. Simpan metrik aktual ke JSON dan pipeline model terbaik ke PKL
    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            **dataset_summary,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_failures": int(y_train.sum()),
            "test_failures": int(y_test.sum()),
            "features_used": FEATURE_COLUMNS,
            "dropped_id_columns": ID_COLUMNS,
            "dropped_leakage_columns": LEAKAGE_COLUMNS,
        },
        "best_model_key": best_key,
        "best_model_name": best_metrics["model_name"],
        "models": {
            "gradient_boosting": gb_metrics,
            "logistic_regression": lr_metrics,
        },
        "feature_importances": feature_importances,
    }
    METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    model_bundle = {
        "pipeline": best_pipeline,
        "model_key": best_key,
        "model_name": best_metrics["model_name"],
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "target_column": TARGET_COLUMN,
        "metrics": best_metrics,
    }
    joblib.dump(model_bundle, MODEL_PATH)

    print(f"[6/6] Artefak tersimpan: {MODEL_PATH}, {METRICS_PATH}")
    print(f"      Grafik tersimpan: {CONFUSION_MATRIX_PATH}, {FEATURE_IMPORTANCE_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
