"""
Model Database Aplikasi Predictive Maintenance
==============================================
Menyimpan riwayat analisis kegagalan mesin (`PredictionHistory`) agar
pengguna dapat melacak histori inspeksi, mencari berdasarkan kode/nama mesin,
serta menghapus entri riwayat dari halaman utama.
"""

from __future__ import annotations

from django.db import models


class PredictionHistory(models.Model):
    """Menyimpan hasil prediksi dan parameter sensor setiap kali analisis dijalankan."""

    MACHINE_TYPE_CHOICES = [
        ("L", "Low"),
        ("M", "Medium"),
        ("H", "High"),
    ]

    machine_name = models.CharField(
        "Nama / Kode Mesin",
        max_length=120,
        default="CNC-Milling-01",
    )
    machine_type = models.CharField(
        "Tipe Mesin",
        max_length=2,
        choices=MACHINE_TYPE_CHOICES,
    )
    air_temperature = models.FloatField("Suhu Udara (K)")
    process_temperature = models.FloatField("Suhu Proses (K)")
    rotational_speed = models.IntegerField("Kecepatan Putar (rpm)")
    torque = models.FloatField("Torsi (Nm)")
    tool_wear = models.IntegerField("Keausan Alat (menit)")

    prediction = models.IntegerField("Kelas Prediksi")
    status_label = models.CharField("Status Prediksi", max_length=32)
    failure_probability_pct = models.FloatField("Probabilitas Risiko (%)")
    risk_level = models.CharField("Tingkat Risiko", max_length=16)
    recommendation = models.TextField("Rekomendasi Perawatan", blank=True, default="")
    created_at = models.DateTimeField("Waktu Analisis", auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        verbose_name = "Riwayat Deteksi Mesin"
        verbose_name_plural = "Riwayat Deteksi Mesin"

    def __str__(self) -> str:
        return f"{self.machine_name} ({self.machine_type}) - {self.status_label} [{self.failure_probability_pct:.2f}%]"

    @property
    def avatar_initial(self) -> str:
        """Mengambil huruf/karakter alfanumerik pertama kode mesin untuk avatar tabel."""
        for char in self.machine_name.strip():
            if char.isalnum():
                return char.upper()
        return "M"
