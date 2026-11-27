"""
Views Aplikasi Web Predictive Maintenance (PrediMaint)
======================================================
Menangani halaman utama single-page (`/`), penyimpanan & penghapusan riwayat
analisis (`PredictionHistory`), serta halaman evaluasi lengkap (`/evaluasi/`).
"""

from __future__ import annotations

from django.http import HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .forms import MachineParameterForm
from .ml_service import get_evaluation_metrics, predict_machine_failure
from .models import PredictionHistory


def index_view(request: HttpRequest) -> HttpResponse:
    """
    Halaman utama single-page (`/`):
    1. Hero & 3 kartu statistik ringkas.
    2. Seksi 01/03: Form input parameter mesin + hasil prediksi instan.
    3. Seksi 02/03: Perbandingan model aktual + grafik interaktif.
    4. Seksi 03/03: Tabel riwayat deteksi dari database dengan pencarian & hapus.
    """
    prediction_result = None

    if request.method == "POST":
        form = MachineParameterForm(request.POST)
        if form.is_valid():
            cleaned = form.cleaned_data
            prediction_result = predict_machine_failure(cleaned)
            machine_name = cleaned["machine_name"]
            prediction_result["machine_name"] = machine_name

            # Simpan hasil analisis valid ke database riwayat.
            saved_entry = PredictionHistory.objects.create(
                machine_name=machine_name,
                machine_type=cleaned["machine_type"],
                air_temperature=cleaned["air_temperature"],
                process_temperature=cleaned["process_temperature"],
                rotational_speed=cleaned["rotational_speed"],
                torque=cleaned["torque"],
                tool_wear=cleaned["tool_wear"],
                prediction=prediction_result["prediction"],
                status_label=prediction_result["status_label"],
                failure_probability_pct=prediction_result["failure_probability_pct"],
                risk_level=prediction_result["risk_level"],
                recommendation=prediction_result["recommendation"],
            )
            prediction_result["created_at"] = saved_entry.created_at
    else:
        form = MachineParameterForm()

    search_query = request.GET.get("q", "").strip()
    total_history_count = PredictionHistory.objects.count()
    history_qs = PredictionHistory.objects.all()
    if search_query:
        history_qs = history_qs.filter(machine_name__icontains=search_query)

    metrics_data = get_evaluation_metrics()
    best_key = metrics_data["best_model_key"]

    context = {
        "active_page": "index",
        "form": form,
        "result": prediction_result,
        "metrics_data": metrics_data,
        "best_model_metrics": metrics_data["models"][best_key],
        "gb_metrics": metrics_data["models"]["gradient_boosting"],
        "lr_metrics": metrics_data["models"]["logistic_regression"],
        "feature_importances": metrics_data["feature_importances"],
        "dataset_info": metrics_data["dataset"],
        "history_list": list(history_qs),
        "total_history_count": total_history_count,
        "search_query": search_query,
    }
    return render(request, "predictor/index.html", context)


@require_POST
def delete_history_view(request: HttpRequest, pk: int) -> HttpResponse:
    """Menghapus satu entri riwayat deteksi dari database melalui POST ber-CSRF."""
    entry = get_object_or_404(PredictionHistory, pk=pk)
    entry.delete()
    return redirect("predictor:index")


def evaluation_view(request: HttpRequest) -> HttpResponse:
    """
    Halaman evaluasi (`/evaluasi/`): mempertahankan rute terpisah dengan gaya
    visual PrediMaint untuk menampilkan metrik aktual dan visualisasi model.
    """
    metrics_data = get_evaluation_metrics()
    best_key = metrics_data["best_model_key"]

    context = {
        "active_page": "evaluation",
        "metrics_data": metrics_data,
        "dataset_info": metrics_data["dataset"],
        "best_model_metrics": metrics_data["models"][best_key],
        "gb_metrics": metrics_data["models"]["gradient_boosting"],
        "lr_metrics": metrics_data["models"]["logistic_regression"],
        "feature_importances": metrics_data["feature_importances"],
        "total_history_count": PredictionHistory.objects.count(),
    }
    return render(request, "predictor/evaluation.html", context)
