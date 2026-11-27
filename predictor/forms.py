"""
Formulir Input Parameter Mesin Industri
======================================
Menangani validasi nama/kode mesin (opsional) serta rentang realistis untuk
ke-6 parameter operasional mesin dengan label Bahasa Indonesia dan satuan jelas.
"""

from __future__ import annotations

from django import forms


class MachineParameterForm(forms.Form):
    """Form validasi identitas mesin dan 6 fitur sensor AI4I 2020."""

    MACHINE_TYPE_CHOICES = [
        ("L", "Tipe L — Kualitas Rendah (Low, 60% populasi)"),
        ("M", "Tipe M — Kualitas Menengah (Medium, 30% populasi)"),
        ("H", "Tipe H — Kualitas Tinggi (High, 10% populasi)"),
    ]

    machine_name = forms.CharField(
        label="Nama / Kode Mesin",
        max_length=120,
        required=False,
        help_text="Opsional — kosongkan untuk menggunakan kode default CNC-Milling-01.",
        error_messages={
            "max_length": "Nama / kode mesin maksimal 120 karakter.",
        },
        widget=forms.TextInput(
            attrs={
                "class": "form-control",
                "id": "id_machine_name",
                "placeholder": "Contoh: CNC-Milling-01",
                "autocomplete": "off",
            }
        ),
    )

    machine_type = forms.ChoiceField(
        label="Tipe Kualitas Mesin / Produk (Type)",
        choices=MACHINE_TYPE_CHOICES,
        initial="M",
        help_text="Kategori kualitas produk yang diproses mesin (L, M, atau H).",
        error_messages={
            "required": "Pilih tipe kualitas mesin terlebih dahulu.",
            "invalid_choice": "Tipe mesin harus salah satu dari L, M, atau H.",
        },
        widget=forms.Select(attrs={"class": "form-control", "id": "id_machine_type"}),
    )

    air_temperature = forms.FloatField(
        label="Suhu Udara / Air Temperature (K)",
        min_value=280.0,
        max_value=330.0,
        help_text="Rentang realistis operasional: 280,0 – 330,0 K (dataset: 295,3 – 304,5 K).",
        error_messages={
            "required": "Suhu udara wajib diisi.",
            "invalid": "Masukkan angka suhu udara yang valid (dalam Kelvin).",
            "min_value": "Suhu udara terlalu rendah (minimal 280,0 K).",
            "max_value": "Suhu udara terlalu tinggi (maksimal 330,0 K).",
        },
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "id": "id_air_temperature",
                "step": "0.1",
                "placeholder": "Contoh: 298.1",
                "data-min": "280",
                "data-max": "330",
                "data-unit": "K",
            }
        ),
    )

    process_temperature = forms.FloatField(
        label="Suhu Proses / Process Temperature (K)",
        min_value=290.0,
        max_value=350.0,
        help_text="Rentang realistis operasional: 290,0 – 350,0 K (dataset: 305,7 – 313,8 K).",
        error_messages={
            "required": "Suhu proses wajib diisi.",
            "invalid": "Masukkan angka suhu proses yang valid (dalam Kelvin).",
            "min_value": "Suhu proses terlalu rendah (minimal 290,0 K).",
            "max_value": "Suhu proses terlalu tinggi (maksimal 350,0 K).",
        },
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "id": "id_process_temperature",
                "step": "0.1",
                "placeholder": "Contoh: 308.6",
                "data-min": "290",
                "data-max": "350",
                "data-unit": "K",
            }
        ),
    )

    rotational_speed = forms.IntegerField(
        label="Kecepatan Putar / Rotational Speed (rpm)",
        min_value=500,
        max_value=5000,
        help_text="Rentang realistis operasional: 500 – 5000 rpm (dataset: 1168 – 2886 rpm).",
        error_messages={
            "required": "Kecepatan putar wajib diisi.",
            "invalid": "Masukkan bilangan bulat kecepatan putar yang valid (rpm).",
            "min_value": "Kecepatan putar terlalu rendah (minimal 500 rpm).",
            "max_value": "Kecepatan putar terlalu tinggi (maksimal 5000 rpm).",
        },
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "id": "id_rotational_speed",
                "step": "1",
                "placeholder": "Contoh: 1551",
                "data-min": "500",
                "data-max": "5000",
                "data-unit": "rpm",
            }
        ),
    )

    torque = forms.FloatField(
        label="Torsi / Torque (Nm)",
        min_value=0.5,
        max_value=120.0,
        help_text="Rentang realistis operasional: 0,5 – 120,0 Nm (dataset: 3,8 – 76,6 Nm).",
        error_messages={
            "required": "Nilai torsi wajib diisi.",
            "invalid": "Masukkan angka torsi yang valid (dalam Nm).",
            "min_value": "Nilai torsi terlalu kecil (minimal 0,5 Nm).",
            "max_value": "Nilai torsi melebihi batas aman (maksimal 120,0 Nm).",
        },
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "id": "id_torque",
                "step": "0.1",
                "placeholder": "Contoh: 42.8",
                "data-min": "0.5",
                "data-max": "120",
                "data-unit": "Nm",
            }
        ),
    )

    tool_wear = forms.IntegerField(
        label="Tingkat Keausan Alat / Tool Wear (menit)",
        min_value=0,
        max_value=400,
        help_text="Rentang realistis operasional: 0 – 400 menit (dataset: 0 – 253 menit).",
        error_messages={
            "required": "Tingkat keausan alat wajib diisi.",
            "invalid": "Masukkan bilangan bulat lama keausan alat (menit).",
            "min_value": "Tingkat keausan alat tidak boleh negatif (minimal 0 menit).",
            "max_value": "Tingkat keausan alat melebihi batas input (maksimal 400 menit).",
        },
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "id": "id_tool_wear",
                "step": "1",
                "placeholder": "Contoh: 15",
                "data-min": "0",
                "data-max": "400",
                "data-unit": "menit",
            }
        ),
    )

    def clean_machine_name(self) -> str:
        """Membersihkan spasi nama mesin dan memberi nilai default jika kosong."""
        name = (self.cleaned_data.get("machine_name") or "").strip()
        return name or "CNC-Milling-01"
