/**
 * Sistem Monitoring dan Prediksi Kebutuhan Hidrogel
 * Frontend TypeScript — main.ts
 *
 * Compile: .\node_modules\.bin\tsc  →  static/js/main.js
 */

// ── Type Definitions ──────────────────────────────────────────────────────────

interface PredictImageResponse {
  success:               boolean;
  jenis_tanah:           string;
  kelembapan_tanah:      string;
  jenis_tanaman:         string;
  confidence_jenis:      number;
  confidence_kelembapan: number;
  confidence_tanaman:    number;
  image_url:             string;
  filename:              string;
  error?:                string;
}

interface PredictHydrogelResponse {
  success:            boolean;
  level:              "Rendah" | "Sedang" | "Tinggi";
  skor:               number;
  kondisi_lahan:      string;
  rekomendasi:        string;
  estimasi_volume_kg: number;
  error?:             string;
}

interface HydrogelFormPayload {
  filename:              string;
  jenis_tanah:           string;
  kelembapan_tanah:      string;
  luas_lahan:            string;
  jenis_tanaman:         string;
  suhu_udara:            string;
  ph_tanah:              string;
  curah_hujan:           string;
  intensitas_penyiraman: string;
}

// ── App State ─────────────────────────────────────────────────────────────────

let currentFilename: string  = "";
let isAnalyzingImage: boolean = false;
let isCalculating: boolean    = false;

// ── DOM Helpers ───────────────────────────────────────────────────────────────

/** Generic getElementById — returns typed element or null. */
function getEl<T extends HTMLElement>(id: string): T | null {
  return document.getElementById(id) as T | null;
}

function setHTML(id: string, html: string): void {
  const el = getEl(id);
  if (el) el.innerHTML = html;
}

function setValue(id: string, value: string): void {
  const el = getEl<HTMLInputElement>(id);
  if (el) el.value = value;
}

function showEl(id: string): void {
  const el = getEl(id);
  if (el) el.classList.remove("hidden");
}

function hideEl(id: string): void {
  const el = getEl(id);
  if (el) el.classList.add("hidden");
}

// ── Toast Notification ────────────────────────────────────────────────────────

function showToast(message: string, type: "success" | "error" = "success"): void {
  const toast = getEl("toast");
  if (!toast) return;

  toast.textContent = message;
  toast.className   = `show ${type}`;

  setTimeout(() => {
    toast.classList.remove("show");
  }, 3500);
}

// ── Upload Zone: Drag & Drop + File Input ─────────────────────────────────────

function initUploadZone(): void {
  const zone      = getEl("upload-zone");
  const fileInput = getEl<HTMLInputElement>("file-input");
  if (!zone || !fileInput) return;

  // Click opens file dialog
  zone.addEventListener("click", () => fileInput.click());

  // Keyboard accessibility
  zone.addEventListener("keydown", (e: KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") fileInput.click();
  });

  // Drag events
  zone.addEventListener("dragover", (e: DragEvent) => {
    e.preventDefault();
    zone.classList.add("drag-over");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", (e: DragEvent) => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    const file = e.dataTransfer?.files[0];
    if (file) handleFileSelected(file);
  });

  // File input change
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) handleFileSelected(file);
  });
}

function handleFileSelected(file: File): void {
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
  reader.onload = (e: ProgressEvent<FileReader>) => {
    const preview = getEl<HTMLImageElement>("image-preview");
    if (preview && e.target?.result) {
      preview.src = e.target.result as string;
      showEl("image-preview-wrap");
      hideEl("upload-placeholder");
    }
  };
  reader.readAsDataURL(file);

  void uploadImage(file);
}

// ── TAHAP 1: Upload & AI Prediction ──────────────────────────────────────────

async function uploadImage(file: File): Promise<void> {
  if (isAnalyzingImage) return;
  isAnalyzingImage = true;

  showEl("ai-loading");
  hideEl("ai-result");
  hideEl("result-section");
  clearAIFields();

  const formData = new FormData();
  formData.append("image", file);

  try {
    const response = await fetch("/predict-image", { method: "POST", body: formData });
    const data: PredictImageResponse = await response.json();

    if (!data.success) {
      showToast(`❌ ${data.error ?? "Gagal menganalisis gambar."}`, "error");
      return;
    }

    // Replace local blob preview with server-hosted URL
    const preview = getEl<HTMLImageElement>("image-preview");
    if (preview) preview.src = data.image_url;

    currentFilename = data.filename;
    autofillForm(data);
    renderAIResult(data);
    showToast("✅ Analisis gambar selesai! Silakan lengkapi form.", "success");

  } catch (err) {
    console.error("Upload error:", err);
    showToast("❌ Koneksi ke server gagal. Pastikan Flask berjalan.", "error");
  } finally {
    isAnalyzingImage = false;
    hideEl("ai-loading");
  }
}

// ── Autofill Form dari Hasil AI ───────────────────────────────────────────────

function autofillForm(data: PredictImageResponse): void {
  setValue("jenis_tanah",      data.jenis_tanah);
  setValue("kelembapan_tanah", data.kelembapan_tanah);
  // Isi field tanaman AI jika terdeteksi
  if (data.jenis_tanaman && data.jenis_tanaman !== "Tidak Terdeteksi") {
    setValue("jenis_tanaman_ai", data.jenis_tanaman);
  } else {
    setValue("jenis_tanaman_ai", "");
  }

  // Brief glow animation on readonly fields to signal autofill
  ["jenis_tanah", "kelembapan_tanah", "jenis_tanaman_ai"].forEach((id) => {
    const el = getEl(id);
    if (!el) return;
    el.classList.add("ring-2", "ring-emerald-400");
    setTimeout(() => el.classList.remove("ring-2", "ring-emerald-400"), 1800);
  });
}

function clearAIFields(): void {
  setValue("jenis_tanah",      "");
  setValue("kelembapan_tanah", "");
  currentFilename = "";
}

// ── Render AI Result Panel ────────────────────────────────────────────────────

function renderAIResult(data: PredictImageResponse): void {
  const jenisTanahEl      = getEl("res-jenis-tanah");
  const kelembapanEl      = getEl("res-kelembapan");
  const jenisTanamanEl    = getEl("res-jenis-tanaman");
  const confJenisEl       = getEl("conf-jenis");
  const confJenisBarEl    = getEl<HTMLElement>("conf-jenis-bar");
  const confKelEl         = getEl("conf-kelembapan");
  const confKelBarEl      = getEl<HTMLElement>("conf-kelembapan-bar");
  const confTanamanEl     = getEl("conf-tanaman");
  const confTanamanBarEl  = getEl<HTMLElement>("conf-tanaman-bar");

  if (jenisTanahEl)   jenisTanahEl.textContent  = data.jenis_tanah;
  if (kelembapanEl)   kelembapanEl.textContent   = data.kelembapan_tanah;

  // Tampilkan jenis tanaman — jika tidak terdeteksi beri label khusus
  const tidakTerdeteksi = !data.jenis_tanaman ||
    data.jenis_tanaman === "Tidak Terdeteksi" ||
    (data.confidence_tanaman !== undefined && data.confidence_tanaman < 0.1);

  if (jenisTanamanEl) {
    jenisTanamanEl.textContent = tidakTerdeteksi ? "Tidak Ada Tanaman" : data.jenis_tanaman;
    // Ubah warna badge jika tidak terdeteksi
    if (tidakTerdeteksi) {
      jenisTanamanEl.style.opacity = "0.5";
    } else {
      jenisTanamanEl.style.opacity = "1";
    }
  }

  const confTanamanVal = data.confidence_tanaman ?? 0;
  if (confJenisEl)   confJenisEl.textContent   = `${data.confidence_jenis.toFixed(1)}%`;
  if (confKelEl)     confKelEl.textContent      = `${data.confidence_kelembapan.toFixed(1)}%`;
  if (confTanamanEl) confTanamanEl.textContent  = tidakTerdeteksi
    ? "0.0% — Tidak Terdeteksi"
    : `${confTanamanVal.toFixed(1)}%`;

  // Animate progress bars on next frame
  requestAnimationFrame(() => {
    if (confJenisBarEl)    confJenisBarEl.style.width    = `${data.confidence_jenis}%`;
    if (confKelBarEl)      confKelBarEl.style.width      = `${data.confidence_kelembapan}%`;
    if (confTanamanBarEl)  confTanamanBarEl.style.width  = tidakTerdeteksi ? "0%" : `${confTanamanVal}%`;
  });

  showEl("ai-result");
  showEl("form-section");
}

// ── TAHAP 2: Hydrogel Prediction Form ────────────────────────────────────────

function initHydrogelForm(): void {
  const form = getEl<HTMLFormElement>("hydrogel-form");
  if (!form) return;

  form.addEventListener("submit", async (e: Event) => {
    e.preventDefault();
    if (isCalculating) return;

    const jenisTanah = getEl<HTMLInputElement>("jenis_tanah")?.value ?? "";
    if (!jenisTanah) {
      showToast("⚠️ Upload dan analisis gambar tanah terlebih dahulu.", "error");
      return;
    }

    await calculateHydrogel();
  });
}

async function calculateHydrogel(): Promise<void> {
  isCalculating = true;

  const submitBtn = getEl<HTMLButtonElement>("submit-btn");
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

  const payload: HydrogelFormPayload = {
    filename:              currentFilename,
    jenis_tanah:           getEl<HTMLInputElement>("jenis_tanah")?.value             ?? "",
    kelembapan_tanah:      getEl<HTMLInputElement>("kelembapan_tanah")?.value        ?? "",
    luas_lahan:            getEl<HTMLInputElement>("luas_lahan")?.value              ?? "",
    jenis_tanaman:         getEl<HTMLSelectElement>("jenis_tanaman")?.value          ?? "",
    suhu_udara:            getEl<HTMLInputElement>("suhu_udara")?.value              ?? "",
    ph_tanah:              getEl<HTMLInputElement>("ph_tanah")?.value                ?? "",
    curah_hujan:           getEl<HTMLInputElement>("curah_hujan")?.value             ?? "",
    intensitas_penyiraman: getEl<HTMLSelectElement>("intensitas_penyiraman")?.value  ?? "",
  };

  try {
    const response = await fetch("/predict-hydrogel", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(payload),
    });

    const data: PredictHydrogelResponse = await response.json();

    if (!data.success) {
      showToast(`❌ ${data.error ?? "Gagal menghitung kebutuhan hidrogel."}`, "error");
      return;
    }

    renderHydrogelResult(data, payload);
    showToast("✅ Analisis kebutuhan hidrogel berhasil!", "success");

  } catch (err) {
    console.error("Hydrogel calc error:", err);
    showToast("❌ Koneksi ke server gagal.", "error");
  } finally {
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

function renderHydrogelResult(
  data: PredictHydrogelResponse,
  payload: HydrogelFormPayload
): void {
  const section = getEl("result-section");
  if (!section) return;

  const level     = data.level;
  const levelLow  = level.toLowerCase();
  const scoreNorm = Math.min(100, Math.round((data.skor / 115) * 100));

  const colorMap: Record<string, { text: string; icon: string }> = {
    Rendah: { text: "text-emerald-400", icon: "🌿" },
    Sedang: { text: "text-amber-400",   icon: "⚡" },
    Tinggi: { text: "text-rose-400",    icon: "🔴" },
  };
  const col = colorMap[level] ?? colorMap["Sedang"];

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

async function deleteRecord(id: number, rowEl: HTMLElement): Promise<void> {
  if (!confirm(`Hapus riwayat analisis #${id}?`)) return;

  try {
    const res  = await fetch(`/history/delete/${id}`, { method: "POST" });
    const data = (await res.json()) as { success: boolean };

    if (data.success) {
      rowEl.style.transition = "opacity .3s ease, transform .3s ease";
      rowEl.style.opacity    = "0";
      rowEl.style.transform  = "translateX(24px)";
      setTimeout(() => rowEl.remove(), 320);
      showToast("✅ Riwayat berhasil dihapus.", "success");
    }
  } catch {
    showToast("❌ Gagal menghapus riwayat.", "error");
  }
}

// ── Bootstrap ─────────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
  initUploadZone();
  initHydrogelForm();

  // Expose deleteRecord globally so Jinja2-rendered onclick handlers in
  // history.html can call it without ES-module imports.
  (window as Window & typeof globalThis & { deleteRecord: typeof deleteRecord }).deleteRecord = deleteRecord;
});
