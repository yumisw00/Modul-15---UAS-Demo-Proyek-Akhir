"""Registrasi admin Django untuk model riwayat deteksi mesin."""

from __future__ import annotations

from django.contrib import admin

from .models import PredictionHistory


@admin.register(PredictionHistory)
class PredictionHistoryAdmin(admin.ModelAdmin):
    """Tampilan daftar riwayat analisis pada panel admin Django."""

    list_display = (
        "machine_name",
        "machine_type",
        "status_label",
        "failure_probability_pct",
        "risk_level",
        "created_at",
    )
    list_filter = ("machine_type", "status_label", "risk_level", "created_at")
    search_fields = ("machine_name", "status_label", "recommendation")
    readonly_fields = ("created_at",)
