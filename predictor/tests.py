"""
Pengujian Otomatis Aplikasi Predictive Maintenance (PrediMaint)
===============================================================
Mencakup:
1. Pengujian render halaman single-page GET `/` dan GET `/evaluasi/` (offline-safe).
2. Pengujian POST `/` untuk kasus valid normal dan berisiko gagal + penyimpanan
   ke model `PredictionHistory`.
3. Pengujian POST `/` untuk kasus input tidak valid (form validation menolak
   tanpa menyimpan ke database).
4. Pengujian pencarian riwayat (`?q=...`) serta penghapusan entri via POST
   `/riwayat/<id>/hapus/` dan penolakan GET pada endpoint hapus.
5. Pengujian unit `ml_service.py` memastikan probabilitas di rentang 0-100%.
"""

from __future__ import annotations

from django.test import Client, TestCase
from django.urls import reverse
from django.utils.formats import localize

from predictor.ml_service import get_evaluation_metrics, predict_machine_failure
from predictor.models import PredictionHistory


class PredictorViewTests(TestCase):
    """Menguji alur HTTP GET, POST prediksi, dan manajemen riwayat pada Django."""

    def setUp(self) -> None:
        self.client = Client()
        self.index_url = reverse("predictor:index")
        self.evaluation_url = reverse("predictor:evaluation")

        self.valid_normal_payload = {
            "machine_name": "",  # menguji fallback default CNC-Milling-01
            "machine_type": "M",
            "air_temperature": "298.1",
            "process_temperature": "308.6",
            "rotational_speed": "1551",
            "torque": "42.8",
            "tool_wear": "15",
        }
        self.valid_failure_payload = {
            "machine_name": "Press-Hydraulic-07",
            "machine_type": "L",
            "air_temperature": "298.9",
            "process_temperature": "309.0",
            "rotational_speed": "1410",
            "torque": "65.7",
            "tool_wear": "191",
        }

    def test_index_get_returns_200_single_page_sections_and_offline_safe(self) -> None:
        """Halaman utama `/` merender hero PrediMaint, 3 seksi bernomor, dan bebas CDN."""
        response = self.client.get(self.index_url)
        html = response.content.decode("utf-8")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Predi", html)
        self.assertIn("MACHINE INSIGHT", html)
        self.assertIn("Isi Contoh Mesin Normal", html)
        self.assertIn("Isi Contoh Mesin Berisiko Gagal", html)
        self.assertIn("Analisis mesin", html)
        self.assertIn("Confusion Matrix", html)
        self.assertIn("Feature Importance", html)
        self.assertIn("Riwayat deteksi mesin", html)
        self.assertIn("style.css", html)
        self.assertIn("app.js", html)

        # Pastikan halaman 100% bebas ketergantungan CDN eksternal
        self.assertNotIn("cdn.jsdelivr.net", html)
        self.assertNotIn("fonts.googleapis.com", html)
        self.assertNotIn("cdnjs.cloudflare.com", html)

    def test_evaluation_get_returns_200_and_actual_metrics(self) -> None:
        """Halaman `/evaluasi/` harus merender metrik aktual dan kedua gambar grafik."""
        metrics = get_evaluation_metrics()
        gb = metrics["models"]["gradient_boosting"]
        lr = metrics["models"]["logistic_regression"]

        response = self.client.get(self.evaluation_url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, gb["model_name"])
        self.assertContains(response, lr["model_name"])
        self.assertContains(response, f"{localize(gb['roc_auc_pct'])}%")
        self.assertContains(response, f"{localize(gb['f1_score_pct'])}%")
        self.assertContains(response, "confusion_matrix.png")
        self.assertContains(response, "feature_importance.png")

    def test_index_post_valid_normal_case_saves_history_with_default_name(self) -> None:
        """Input valid kondisi normal menghasilkan prediksi 0 dan tersimpan ke database."""
        self.assertEqual(PredictionHistory.objects.count(), 0)

        response = self.client.post(self.index_url, data=self.valid_normal_payload)
        self.assertEqual(response.status_code, 200)

        result = response.context["result"]
        self.assertIsNotNone(result)
        self.assertEqual(result["prediction"], 0)
        self.assertEqual(result["status_label"], "NORMAL")
        self.assertEqual(result["machine_name"], "CNC-Milling-01")

        self.assertEqual(PredictionHistory.objects.count(), 1)
        entry = PredictionHistory.objects.first()
        self.assertIsNotNone(entry)
        self.assertEqual(entry.machine_name, "CNC-Milling-01")
        self.assertEqual(entry.prediction, 0)
        self.assertEqual(entry.status_label, "NORMAL")
        self.assertContains(response, "Rekomendasi Tindakan Perawatan")

    def test_index_post_valid_failure_case_saves_history_and_renders_css_width(self) -> None:
        """Input valid kondisi kritis menghasilkan BERISIKO GAGAL dan tersimpan di riwayat."""
        response = self.client.post(self.index_url, data=self.valid_failure_payload)
        self.assertEqual(response.status_code, 200)

        result = response.context["result"]
        self.assertIsNotNone(result)
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["status_label"], "BERISIKO GAGAL")
        self.assertContains(response, "Press-Hydraulic-07")
        self.assertContains(response, "BERISIKO GAGAL")
        self.assertContains(response, "Risiko Tinggi")
        self.assertContains(response, f'style="width: {result["failure_probability_pct"]}%;"')

        self.assertEqual(PredictionHistory.objects.count(), 1)
        entry = PredictionHistory.objects.first()
        self.assertEqual(entry.machine_name, "Press-Hydraulic-07")
        self.assertEqual(entry.risk_level, "Tinggi")

    def test_index_post_invalid_input_rejected_without_saving_history(self) -> None:
        """Input di luar rentang realistis wajib ditolak form dan tidak masuk database."""
        invalid_payload = {
            "machine_name": "Mesin-Rusak-Test",
            "machine_type": "X",
            "air_temperature": "150.0",
            "process_temperature": "500.0",
            "rotational_speed": "100",
            "torque": "-5.0",
            "tool_wear": "-10",
        }
        response = self.client.post(self.index_url, data=invalid_payload)
        self.assertEqual(response.status_code, 200)

        form = response.context["form"]
        self.assertFalse(form.is_valid())
        self.assertIsNone(response.context["result"])
        self.assertEqual(PredictionHistory.objects.count(), 0)
        self.assertIn("machine_type", form.errors)
        self.assertIn("air_temperature", form.errors)
        self.assertIn("process_temperature", form.errors)
        self.assertIn("rotational_speed", form.errors)
        self.assertIn("torque", form.errors)
        self.assertIn("tool_wear", form.errors)

    def test_delete_history_via_post_and_reject_get(self) -> None:
        """Endpoint `/riwayat/<id>/hapus/` menghapus entri lewat POST dan menolak GET."""
        entry = PredictionHistory.objects.create(
            machine_name="Lathe-Test-09",
            machine_type="M",
            air_temperature=298.5,
            process_temperature=309.0,
            rotational_speed=1500,
            torque=40.0,
            tool_wear=20,
            prediction=0,
            status_label="NORMAL",
            failure_probability_pct=0.45,
            risk_level="Rendah",
            recommendation="Pemantauan rutin.",
        )
        delete_url = reverse("predictor:delete_history", kwargs={"pk": entry.pk})

        # GET harus ditolak (405 Method Not Allowed)
        get_resp = self.client.get(delete_url)
        self.assertEqual(get_resp.status_code, 405)
        self.assertEqual(PredictionHistory.objects.count(), 1)

        # POST harus menghapus record dan redirect ke '/'
        post_resp = self.client.post(delete_url)
        self.assertRedirects(post_resp, self.index_url)
        self.assertEqual(PredictionHistory.objects.count(), 0)

    def test_history_search_query_filters_records(self) -> None:
        """Parameter GET `?q=...` menyaring riwayat berdasarkan nama/kode mesin."""
        PredictionHistory.objects.create(
            machine_name="CNC-Alpha-01",
            machine_type="M",
            air_temperature=298.1,
            process_temperature=308.6,
            rotational_speed=1551,
            torque=42.8,
            tool_wear=15,
            prediction=0,
            status_label="NORMAL",
            failure_probability_pct=0.22,
            risk_level="Rendah",
        )
        PredictionHistory.objects.create(
            machine_name="Press-Beta-02",
            machine_type="L",
            air_temperature=298.9,
            process_temperature=309.0,
            rotational_speed=1410,
            torque=65.7,
            tool_wear=191,
            prediction=1,
            status_label="BERISIKO GAGAL",
            failure_probability_pct=99.85,
            risk_level="Tinggi",
        )

        resp = self.client.get(self.index_url, {"q": "Alpha"})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "CNC-Alpha-01")
        self.assertNotContains(resp, "Press-Beta-02")


class MLServiceUnitTests(TestCase):
    """Menguji kontrak keluaran fungsi inferensi pada `predictor/ml_service.py`."""

    def test_probability_always_within_0_to_100_percent(self) -> None:
        """Probabilitas risiko wajib bertipe float dan berada di rentang 0-100%."""
        samples = [
            {
                "machine_type": "H",
                "air_temperature": 296.0,
                "process_temperature": 307.0,
                "rotational_speed": 1500,
                "torque": 35.0,
                "tool_wear": 10,
            },
            {
                "machine_type": "M",
                "air_temperature": 300.0,
                "process_temperature": 310.0,
                "rotational_speed": 1480,
                "torque": 45.0,
                "tool_wear": 120,
            },
            {
                "machine_type": "L",
                "air_temperature": 303.5,
                "process_temperature": 312.0,
                "rotational_speed": 1250,
                "torque": 70.0,
                "tool_wear": 230,
            },
        ]

        for sample in samples:
            output = predict_machine_failure(sample)
            self.assertIn(output["prediction"], (0, 1))
            self.assertIsInstance(output["failure_probability_pct"], float)
            self.assertGreaterEqual(output["failure_probability_pct"], 0.0)
            self.assertLessEqual(output["failure_probability_pct"], 100.0)
            self.assertAlmostEqual(
                output["failure_probability_pct"] + output["normal_probability_pct"],
                100.0,
                places=2,
            )
            self.assertIn(output["risk_level"], ("Rendah", "Sedang", "Tinggi"))
            self.assertTrue(len(output["recommendation"]) > 10)
            self.assertEqual(len(output["input_summary"]), 6)
