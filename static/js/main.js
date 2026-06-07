"use strict";
/**
 * Sistem Monitoring dan Prediksi Kebutuhan Hidrogel
 * Frontend TypeScript — main.ts
 *
 * Compile: .\node_modules\.bin\tsc  →  static/js/main.js
 */
// ── App State ─────────────────────────────────────────────────────────────────
let currentFilename = "";
let isAnalyzingImage = false;
let isCalculating = false;
// ── DOM Helpers ───────────────────────────────────────────────────────────────
/** Generic getElementById — returns typed element or null. */
function getEl(id) {
    return document.getElementById(id);
}
function setHTML(id, html) {
    const el = getEl(id);
    if (el)
        el.innerHTML = html;
}
function setValue(id, value) {
    const el = getEl(id);
    if (el)
        el.value = value;
}
function showEl(id) {
    const el = getEl(id);
    if (el)
        el.classList.remove("hidden");
}
function hideEl(id) {
    const el = getEl(id);
    if (el)
        el.classList.add("hidden");
}
// ── Toast Notification ────────────────────────────────────────────────────────
function showToast(message, type = "success") {
    const toast = getEl("toast");
    if (!toast)
        return;
    toast.textContent = message;
    toast.className = `show ${type}`;
    setTimeout(() => {
        toast.classList.remove("show");
    }, 3500);
}
// ── Upload Zone: Drag & Drop + File Input ─────────────────────────────────────
function initUploadZone() {
    const zone = getEl("upload-zone");
    const fileInput = getEl("file-input");
    if (!zone || !fileInput)
        return;
    // Click opens file dialog
    zone.addEventListener("click", () => fileInput.click());
    // Keyboard accessibility
    zone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ")
            fileInput.click();
    });
    // Drag events
    zone.addEventListener("dragover", (e) => {
        e.preventDefault();
        zone.classList.add("drag-over");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", (e) => {
        var _a;
        e.preventDefault();
        zone.classList.remove("drag-over");
        const file = (_a = e.dataTransfer) === null || _a === void 0 ? void 0 : _a.files[0];
        if (file)
            handleFileSelected(file);
    });
    // File input change
    fileInput.addEventListener("change", () => {
        var _a;
        const file = (_a = fileInput.files) === null || _a === void 0 ? void 0 : _a[0];
        if (file)
            handleFileSelected(file);
    });
}
function handleFileSelected(file) {
    const allowed = ["image/png", "image/jpeg", "image/webp", "image/bmp"];
    if (!allowed.includes(file.type)) {
        showToast("❌ Format tidak didukung. Gunakan PNG, JPG, atau WEBP.", "error");
        return;
    }
    if (file.size > 16 * 1024 * 1024) {
        showToast("❌ Ukuran file melebihi batas 16 MB.", "error");
        return;
    }
    // Local preview before upload
    const reader = new FileReader();
    reader.onload = (e) => {
        var _a;
        const preview = getEl("image-preview");
        if (preview && ((_a = e.target) === null || _a === void 0 ? void 0 : _a.result)) {
            preview.src = e.target.result;
            showEl("image-preview-wrap");
            hideEl("upload-placeholder");
        }
    };
    reader.readAsDataURL(file);
    void uploadImage(file);
}
// ── TAHAP 1: Upload & AI Prediction ──────────────────────────────────────────
async function uploadImage(file) {
    var _a;
    if (isAnalyzingImage)
        return;
    isAnalyzingImage = true;
    showEl("ai-loading");
    hideEl("ai-result");
    hideEl("result-section");
    clearAIFields();
    const formData = new FormData();
    formData.append("image", file);
    try {
        const response = await fetch("/predict-image", { method: "POST", body: formData });
        const data = await response.json();
        if (!data.success) {
            showToast(`❌ ${(_a = data.error) !== null && _a !== void 0 ? _a : "Gagal menganalisis gambar."}`, "error");
            return;
        }
        // Replace local blob preview with server-hosted URL
        const preview = getEl("image-preview");
        if (preview)
            preview.src = data.image_url;
        currentFilename = data.filename;
        autofillForm(data);
        renderAIResult(data);
        showToast("✅ Analisis gambar selesai! Silakan lengkapi form.", "success");
    }
    catch (err) {
        console.error("Upload error:", err);
        showToast("❌ Koneksi ke server gagal. Pastikan Flask berjalan.", "error");
    }
    finally {
        isAnalyzingImage = false;
        hideEl("ai-loading");
    }
}
// ── Autofill Form dari Hasil AI ───────────────────────────────────────────────
function autofillForm(data) {
    setValue("jenis_tanah", data.jenis_tanah);
    setValue("kelembapan_tanah", data.kelembapan_tanah);
    // Isi field tanaman AI jika terdeteksi
    if (data.jenis_tanaman && data.jenis_tanaman !== "Tidak Terdeteksi") {
        setValue("jenis_tanaman_ai", data.jenis_tanaman);
    }
    else {
        setValue("jenis_tanaman_ai", "");
    }
    // Brief glow animation on readonly fields to signal autofill
    ["jenis_tanah", "kelembapan_tanah", "jenis_tanaman_ai"].forEach((id) => {
        const el = getEl(id);
        if (!el)
            return;
        el.classList.add("ring-2", "ring-emerald-400");
        setTimeout(() => el.classList.remove("ring-2", "ring-emerald-400"), 1800);
    });
}
function clearAIFields() {
    setValue("jenis_tanah", "");
    setValue("kelembapan_tanah", "");
    currentFilename = "";
}
// ── Render AI Result Panel ────────────────────────────────────────────────────
function renderAIResult(data) {
    var _a;
    const jenisTanahEl = getEl("res-jenis-tanah");
    const kelembapanEl = getEl("res-kelembapan");
    const jenisTanamanEl = getEl("res-jenis-tanaman");
    const confJenisEl = getEl("conf-jenis");
    const confJenisBarEl = getEl("conf-jenis-bar");
    const confKelEl = getEl("conf-kelembapan");
    const confKelBarEl = getEl("conf-kelembapan-bar");
    const confTanamanEl = getEl("conf-tanaman");
    const confTanamanBarEl = getEl("conf-tanaman-bar");
    if (jenisTanahEl)
        jenisTanahEl.textContent = data.jenis_tanah;
    if (kelembapanEl)
        kelembapanEl.textContent = data.kelembapan_tanah;
    // Tampilkan jenis tanaman — jika tidak terdeteksi beri label khusus
    const tidakTerdeteksi = !data.jenis_tanaman ||
        data.jenis_tanaman === "Tidak Terdeteksi" ||
        (data.confidence_tanaman !== undefined && data.confidence_tanaman < 0.1);
    if (jenisTanamanEl) {
        jenisTanamanEl.textContent = tidakTerdeteksi ? "Tidak Ada Tanaman" : data.jenis_tanaman;
        // Ubah warna badge jika tidak terdeteksi
        if (tidakTerdeteksi) {
            jenisTanamanEl.style.opacity = "0.5";
        }
        else {
            jenisTanamanEl.style.opacity = "1";
        }
    }
    const confTanamanVal = (_a = data.confidence_tanaman) !== null && _a !== void 0 ? _a : 0;
    if (confJenisEl)
        confJenisEl.textContent = `${data.confidence_jenis.toFixed(1)}%`;
    if (confKelEl)
        confKelEl.textContent = `${data.confidence_kelembapan.toFixed(1)}%`;
    if (confTanamanEl)
        confTanamanEl.textContent = tidakTerdeteksi
            ? "0.0% — Tidak Terdeteksi"
            : `${confTanamanVal.toFixed(1)}%`;
    // Animate progress bars on next frame
    requestAnimationFrame(() => {
        if (confJenisBarEl)
            confJenisBarEl.style.width = `${data.confidence_jenis}%`;
        if (confKelBarEl)
            confKelBarEl.style.width = `${data.confidence_kelembapan}%`;
        if (confTanamanBarEl)
            confTanamanBarEl.style.width = tidakTerdeteksi ? "0%" : `${confTanamanVal}%`;
    });
    showEl("ai-result");
    showEl("form-section");
}
// ── TAHAP 2: Hydrogel Prediction Form ────────────────────────────────────────
function initHydrogelForm() {
    const form = getEl("hydrogel-form");
    if (!form)
        return;
    form.addEventListener("submit", async (e) => {
        var _a, _b;
        e.preventDefault();
        if (isCalculating)
            return;
        const jenisTanah = (_b = (_a = getEl("jenis_tanah")) === null || _a === void 0 ? void 0 : _a.value) !== null && _b !== void 0 ? _b : "";
        if (!jenisTanah) {
            showToast("⚠️ Upload dan analisis gambar tanah terlebih dahulu.", "error");
            return;
        }
        await calculateHydrogel();
    });
}
async function calculateHydrogel() {
    var _a, _b, _c, _d, _e, _f, _g, _h, _j, _k, _l, _m, _o, _p, _q, _r, _s;
    isCalculating = true;
    const submitBtn = getEl("submit-btn");
    if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.innerHTML = `
      <svg class="animate-spin h-5 w-5" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
        <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
        <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"></path>
      </svg>
      Menghitung…
    `;
    }
    const payload = {
        filename: currentFilename,
        jenis_tanah: (_b = (_a = getEl("jenis_tanah")) === null || _a === void 0 ? void 0 : _a.value) !== null && _b !== void 0 ? _b : "",
        kelembapan_tanah: (_d = (_c = getEl("kelembapan_tanah")) === null || _c === void 0 ? void 0 : _c.value) !== null && _d !== void 0 ? _d : "",
        luas_lahan: (_f = (_e = getEl("luas_lahan")) === null || _e === void 0 ? void 0 : _e.value) !== null && _f !== void 0 ? _f : "",
        jenis_tanaman: (_h = (_g = getEl("jenis_tanaman")) === null || _g === void 0 ? void 0 : _g.value) !== null && _h !== void 0 ? _h : "",
        suhu_udara: (_k = (_j = getEl("suhu_udara")) === null || _j === void 0 ? void 0 : _j.value) !== null && _k !== void 0 ? _k : "",
        ph_tanah: (_m = (_l = getEl("ph_tanah")) === null || _l === void 0 ? void 0 : _l.value) !== null && _m !== void 0 ? _m : "",
        curah_hujan: (_p = (_o = getEl("curah_hujan")) === null || _o === void 0 ? void 0 : _o.value) !== null && _p !== void 0 ? _p : "",
        intensitas_penyiraman: (_r = (_q = getEl("intensitas_penyiraman")) === null || _q === void 0 ? void 0 : _q.value) !== null && _r !== void 0 ? _r : "",
    };
    try {
        const response = await fetch("/predict-hydrogel", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await response.json();
        if (!data.success) {
            showToast(`❌ ${(_s = data.error) !== null && _s !== void 0 ? _s : "Gagal menghitung kebutuhan hidrogel."}`, "error");
            return;
        }
        renderHydrogelResult(data, payload);
        showToast("✅ Analisis kebutuhan hidrogel berhasil!", "success");
    }
    catch (err) {
        console.error("Hydrogel calc error:", err);
        showToast("❌ Koneksi ke server gagal.", "error");
    }
    finally {
        isCalculating = false;
        if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.innerHTML = `
        <svg xmlns="http://www.w3.org/2000/svg" class="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2"
            d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0
               002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2
               2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2
               2 0 01-2-2z" />
        </svg>
        Analisis Kebutuhan Hidrogel
      `;
        }
    }
}
// ── Render Hasil Hidrogel ─────────────────────────────────────────────────────
function renderHydrogelResult(data, payload) {
    var _a;
    const section = getEl("result-section");
    if (!section)
        return;
    const level = data.level;
    const levelLow = level.toLowerCase();
    const scoreNorm = Math.min(100, Math.round((data.skor / 115) * 100));
    const colorMap = {
        Rendah: { text: "text-emerald-400", icon: "🌿" },
        Sedang: { text: "text-amber-400", icon: "⚡" },
        Tinggi: { text: "text-rose-400", icon: "🔴" },
    };
    const col = (_a = colorMap[level]) !== null && _a !== void 0 ? _a : colorMap["Sedang"];
    section.innerHTML = `
    <div class="flex items-center gap-2 mb-4">
      <div class="w-2 h-6 rounded-full bg-gradient-to-b from-emerald-400 to-emerald-600"></div>
      <h3 class="text-lg font-bold text-white">Hasil Analisis Kebutuhan Hidrogel</h3>
    </div>

    <!-- Level Card -->
    <div class="result-card level-${levelLow} mb-3">
      <div class="flex items-center justify-between flex-wrap gap-3">
        <div>
          <p class="text-xs font-semibold uppercase tracking-widest text-slate-400 mb-2">
            Tingkat Kebutuhan Hidrogel
          </p>
          <span class="level-badge ${levelLow}">
            ${col.icon}&nbsp;${level}
          </span>
        </div>
        <div class="text-center">
          <div class="score-ring" style="--score-pct: ${scoreNorm}%">
            <span class="${col.text} text-sm font-bold">${data.skor}</span>
          </div>
          <p class="text-xs text-slate-500 mt-1">Skor Risiko</p>
        </div>
      </div>
    </div>

    <!-- Stats Row -->
    <div class="grid grid-cols-2 gap-3 mb-3">
      <div class="glass-card p-4">
        <p class="text-xs text-slate-400 uppercase tracking-wider mb-1">Lahan &amp; Tanaman</p>
        <p class="text-white font-semibold">${payload.luas_lahan} Ha</p>
        <p class="text-emerald-400 text-sm">${payload.jenis_tanaman}</p>
      </div>
      <div class="glass-card p-4">
        <p class="text-xs text-slate-400 uppercase tracking-wider mb-1">Estimasi Hidrogel</p>
        <p class="${col.text} font-bold text-2xl">${data.estimasi_volume_kg} kg</p>
        <p class="text-slate-500 text-xs">Total kebutuhan lahan</p>
      </div>
    </div>

    <!-- Kondisi Lahan -->
    <div class="glass-card p-4 mb-3">
      <div class="flex items-start gap-3">
        <div class="flex-shrink-0 w-8 h-8 rounded-lg bg-sky-500/20 flex items-center justify-center text-lg">🏔</div>
        <div>
          <p class="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1">Kondisi Lahan</p>
          <p class="text-slate-300 text-sm leading-relaxed">${data.kondisi_lahan}</p>
        </div>
      </div>
    </div>

    <!-- Rekomendasi -->
    <div class="glass-card p-4 mb-3">
      <div class="flex items-start gap-3">
        <div class="flex-shrink-0 w-8 h-8 rounded-lg bg-emerald-500/20 flex items-center justify-center text-lg">💡</div>
        <div>
          <p class="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1">Rekomendasi Penggunaan</p>
          <p class="text-slate-300 text-sm leading-relaxed">${data.rekomendasi}</p>
        </div>
      </div>
    </div>

    <!-- Actions -->
    <div class="flex gap-2">
      <a href="/history"
         class="flex-1 text-center py-2.5 rounded-xl text-sm font-semibold
                bg-white/5 border border-white/10 text-slate-300
                hover:bg-white/10 hover:text-white transition-all">
        📋 Lihat Riwayat
      </a>
      <button onclick="window.print()"
              class="flex-1 py-2.5 rounded-xl text-sm font-semibold
                     bg-white/5 border border-white/10 text-slate-300
                     hover:bg-white/10 hover:text-white transition-all">
        🖨 Cetak Laporan
      </button>
    </div>
  `;
    showEl("result-section");
    // Smooth scroll to results
    setTimeout(() => section.scrollIntoView({ behavior: "smooth", block: "start" }), 120);
}
// ── History: Delete Record ────────────────────────────────────────────────────
async function deleteRecord(id, rowEl) {
    if (!confirm(`Hapus riwayat analisis #${id}?`))
        return;
    try {
        const res = await fetch(`/history/delete/${id}`, { method: "POST" });
        const data = (await res.json());
        if (data.success) {
            rowEl.style.transition = "opacity .3s ease, transform .3s ease";
            rowEl.style.opacity = "0";
            rowEl.style.transform = "translateX(24px)";
            setTimeout(() => rowEl.remove(), 320);
            showToast("✅ Riwayat berhasil dihapus.", "success");
        }
    }
    catch (_a) {
        showToast("❌ Gagal menghapus riwayat.", "error");
    }
}
// ── Bootstrap ─────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    initUploadZone();
    initHydrogelForm();
    // Expose deleteRecord globally so Jinja2-rendered onclick handlers in
    // history.html can call it without ES-module imports.
    window.deleteRecord = deleteRecord;
});
//# sourceMappingURL=main.js.map