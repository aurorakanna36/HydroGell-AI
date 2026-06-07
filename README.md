# HydroSense AI - Sistem Monitoring dan Prediksi Kebutuhan Hidrogel

Sistem ini adalah aplikasi web berbasis **Flask** yang dipadukan dengan **Deep Learning (TensorFlow/Keras)** untuk memprediksi jenis tanah dan tingkat kelembapannya berdasarkan gambar. Selain itu, sistem ini berfungsi sebagai sistem pakar yang mampu menghitung tingkat kebutuhan hidrogel berdasarkan berbagai parameter lahan.

## Fitur Utama
1. **Tahap 1 (AI Image Analysis)**: 
   - Anda dapat mengunggah (upload) gambar tanah.
   - Model AI `.h5` mendeteksi "Jenis Tanah" dan "Kelembapan Tanah".
   - *Autofill* secara otomatis mengisi formulir di Tahap 2 menggunakan AJAX (tanpa memuat ulang/refresh halaman).
2. **Tahap 2 (Prediksi Kebutuhan Hidrogel)**:
   - Kalkulasi tingkat kebutuhan hidrogel berdasarkan parameter kompleks (Luas lahan, jenis tanaman, suhu udara, pH, curah hujan, intensitas penyiraman, ditambah hasil prediksi AI).
   - Menghasilkan status kebutuhan (Rendah, Sedang, Tinggi), visualisasi kartu skor, dan rekomendasi langkah pertanian yang presisi.
3. **Database Histori Lokal**:
   - Seluruh hasil prediksi hidrogel yang sukses akan disimpan ke dalam database SQLite secara lokal.
   - Halaman Histori menyediakan fitur pencarian, filter berdasarkan level kebutuhan, dan ekspor riwayat ke file CSV.

---

## Prasyarat (Requirements)
Pastikan Anda sudah menginstal **Python (3.9 atau lebih baru)** dan **Node.js** (hanya jika Anda ingin mengubah dan melakukan kompilasi ulang pada file TypeScript).

## Panduan Instalasi dan Menjalankan (Run) Aplikasi

1. **Buka Terminal / Command Prompt** di dalam folder proyek ini (`c:\laragon\www\kcb`).
2. **(Opsional namun disarankan) Buat Virtual Environment**:
   ```bash
   python -m venv venv
   # Di Windows:
   venv\Scripts\activate
   # Di Mac/Linux:
   source venv/bin/activate
   ```
3. **Install library Python yang dibutuhkan**:
   ```bash
   pip install -r requirements.txt
   ```
   *Catatan: Pastikan proses instalasi `tensorflow`, `Flask`, dan `Flask-SQLAlchemy` berhasil tanpa kendala.*
4. **Jalankan Aplikasi Flask**:
   ```bash
   python app.py
   ```
5. **Buka di Browser**:
   Buka alamat URL yang muncul di terminal, yaitu:
   👉 **http://127.0.0.1:5000/**

---

## Catatan Tentang Error pada Browser (Telah Diperbaiki)
Jika sebelumnya Anda menekan tombol "Analisis" atau melakukan *upload* gambar tetapi tidak ada respons dan muncul error di *console browser*, hal tersebut diakibatkan oleh masalah kompilasi pada file JavaScript (`main.js`). Hal tersebut **telah saya perbaiki** dengan melakukan kompilasi ulang file dari `main.ts` ke `main.js`. 

Seluruh alur **Tahap 1 (AI Image)** ke **Tahap 2 (Prediksi Hidrogel)** sudah dipastikan berjalan dengan mulus!

## Penjelasan Teknis
- **Model Deep Learning**: Model AI (`models/model_klasifikasi_tanah.h5`) dimuat sekali saat *server* Flask dijalankan (`load_ai_model`). 
- Gambar tidak di-*rescaling* (tidak dibagi 255) secara manual di backend, karena sudah mengandalkan layer `Rescaling` yang tertanam (embedded) langsung dalam arsitektur model AI Anda.
- **Frontend & UI**: Dibuat menggunakan HTML5 yang responsif dengan dukungan gaya dari Tailwind CSS (melalui Play CDN) beserta sentuhan CSS *glassmorphism* modern.
