/**
 * Interaksi UI Lokal PrediMaint (100% Vanilla JS, Tanpa CDN)
 * ============================================================
 * Menangani:
 * 1. Tombol preset demo cepat (Contoh Mesin Normal & Contoh Mesin Berisiko Gagal).
 * 2. Pembaruan badge status ("Menunggu nilai" -> "Terisi") & progress meter input sensor.
 * 3. Modal lightbox pembesaran grafik (klik kartu grafik / tombol Esc).
 * 4. Pencarian langsung (live filter) pada tabel riwayat deteksi.
 * 5. Scroll otomatis halus ke hasil prediksi setelah submit form.
 */

(function () {
  "use strict";

  /**
   * Mengupdate badge status dan progress bar pada tiap field sensor berdasarkan
   * nilai input aktual dibandingkan rentang validasi (data-min dan data-max).
   */
  function updateFieldIndicator(inputEl) {
    if (!inputEl) {
      return;
    }

    var fieldName = inputEl.name;
    var badge = document.querySelector('[data-field-badge="' + fieldName + '"]');
    var meter = document.querySelector('[data-field-meter="' + fieldName + '"]');
    var rawVal = (inputEl.value || "").trim();

    if (!rawVal) {
      if (badge) {
        badge.textContent = "Menunggu nilai";
        badge.className = "live-badge";
      }
      if (meter) {
        meter.style.width = "0%";
      }
      return;
    }

    // Jika input bertipe teks/select (mis. nama atau tipe mesin)
    if (!inputEl.dataset.min || !inputEl.dataset.max) {
      if (badge) {
        badge.textContent = "Terisi";
        badge.className = "live-badge is-filled";
      }
      return;
    }

    var num = parseFloat(rawVal);
    var min = parseFloat(inputEl.dataset.min);
    var max = parseFloat(inputEl.dataset.max);
    var unit = inputEl.dataset.unit || "";

    if (isNaN(num)) {
      if (badge) {
        badge.textContent = "Tidak valid";
        badge.className = "live-badge is-invalid";
      }
      if (meter) {
        meter.style.width = "0%";
      }
      return;
    }

    var ratio = ((num - min) / (max - min)) * 100;
    var clamped = Math.max(0, Math.min(100, ratio));

    if (meter) {
      meter.style.width = clamped.toFixed(1) + "%";
    }

    if (badge) {
      if (num < min || num > max) {
        badge.textContent = "Di luar rentang";
        badge.className = "live-badge is-invalid";
      } else if (clamped >= 80) {
        badge.textContent = "Terisi (" + rawVal + " " + unit + ")";
        badge.className = "live-badge is-warn";
      } else {
        badge.textContent = "Terisi (" + rawVal + " " + unit + ")";
        badge.className = "live-badge is-filled";
      }
    }
  }

  /**
   * Mendaftarkan listener input & menginisialisasi semua indikator saat load halaman.
   */
  function initFormIndicators() {
    var form = document.getElementById("pdm-analysis-form");
    if (!form) {
      return;
    }

    var controls = form.querySelectorAll(".form-control");
    controls.forEach(function (el) {
      updateFieldIndicator(el);
      el.addEventListener("input", function () {
        updateFieldIndicator(el);
      });
      el.addEventListener("change", function () {
        updateFieldIndicator(el);
      });
    });
  }

  /**
   * Menghubungkan dua tombol preset cepat untuk demo UAS tanpa mengetik manual.
   */
  function initPresetButtons() {
    var presets = {
      normal: {
        id_machine_name: "CNC-Milling-01",
        id_machine_type: "M",
        id_air_temperature: "298.1",
        id_process_temperature: "308.6",
        id_rotational_speed: "1551",
        id_torque: "42.8",
        id_tool_wear: "15"
      },
      fail: {
        id_machine_name: "Press-Hydraulic-07",
        id_machine_type: "L",
        id_air_temperature: "298.9",
        id_process_temperature: "309.0",
        id_rotational_speed: "1410",
        id_torque: "65.7",
        id_tool_wear: "191"
      }
    };

    function applyPreset(values) {
      Object.keys(values).forEach(function (id) {
        var el = document.getElementById(id);
        if (el) {
          el.value = values[id];
          updateFieldIndicator(el);
        }
      });
    }

    var btnNormal = document.getElementById("btn-preset-normal");
    var btnFail = document.getElementById("btn-preset-fail");

    if (btnNormal) {
      btnNormal.addEventListener("click", function () {
        applyPreset(presets.normal);
      });
    }

    if (btnFail) {
      btnFail.addEventListener("click", function () {
        applyPreset(presets.fail);
      });
    }
  }

  /**
   * Mengelola modal lightbox saat kartu grafik di Seksi 02/03 atau /evaluasi/ diklik.
   */
  function initChartLightbox() {
    var modal = document.getElementById("chart-lightbox");
    var modalImg = document.getElementById("lightbox-img");
    var modalTitle = document.getElementById("lightbox-title");
    var closeBtn = document.getElementById("lightbox-close");
    var triggers = document.querySelectorAll(".chart-zoom-trigger");

    if (!modal || !modalImg || !modalTitle || !triggers.length) {
      return;
    }

    function openModal(src, alt, caption) {
      modalImg.src = src;
      modalImg.alt = alt || caption;
      modalTitle.textContent = caption || "Detail Visualisasi Model";
      modal.hidden = false;
      document.body.style.overflow = "hidden";
    }

    function closeModal() {
      modal.hidden = true;
      modalImg.src = "";
      document.body.style.overflow = "";
    }

    triggers.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var img = btn.querySelector("img");
        if (img) {
          openModal(
            img.getAttribute("src"),
            img.getAttribute("alt"),
            btn.getAttribute("data-lightbox-caption")
          );
        }
      });
    });

    if (closeBtn) {
      closeBtn.addEventListener("click", closeModal);
    }

    modal.addEventListener("click", function (event) {
      if (event.target === modal) {
        closeModal();
      }
    });

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && !modal.hidden) {
        closeModal();
      }
    });
  }

  /**
   * Menyaring baris riwayat deteksi secara langsung saat pengguna mengetik di kotak cari.
   */
  function initHistorySearch() {
    var searchInput = document.getElementById("history-search");
    var rows = document.querySelectorAll("[data-history-row]");
    var countEl = document.getElementById("history-count");
    var emptyFilteredEl = document.getElementById("history-empty-filtered");

    if (!searchInput || !rows.length) {
      return;
    }

    searchInput.addEventListener("input", function () {
      var keyword = (searchInput.value || "").trim().toLowerCase();
      var visibleCount = 0;

      rows.forEach(function (row) {
        var text = (row.getAttribute("data-search-text") || row.textContent || "").toLowerCase();
        var match = !keyword || text.indexOf(keyword) !== -1;
        row.hidden = !match;
        if (match) {
          visibleCount += 1;
        }
      });

      if (countEl) {
        countEl.textContent = visibleCount + " analisis";
      }
      if (emptyFilteredEl) {
        emptyFilteredEl.hidden = visibleCount > 0;
      }
    });
  }

  /**
   * Menggulir halus ke hasil prediksi atau error form setelah halaman dimuat ulang pasca-POST.
   */
  function scrollAfterPost() {
    var resultEl = document.getElementById("hasil-prediksi");
    var errorEl = document.getElementById("form-error-banner");
    var target = resultEl || errorEl;

    if (target) {
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    initFormIndicators();
    initPresetButtons();
    initChartLightbox();
    initHistorySearch();
    scrollAfterPost();
  });
})();
