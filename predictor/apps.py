from django.apps import AppConfig


class PredictorConfig(AppConfig):
    """Konfigurasi utama aplikasi predictor."""

    default_auto_field = "django.db.models.BigAutoField"
    name = "predictor"
    verbose_name = "Prediksi Kegagalan Mesin"
