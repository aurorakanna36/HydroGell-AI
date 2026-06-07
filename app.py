"""
Sistem Monitoring dan Prediksi Kebutuhan Hidrogel
Berbasis Deep Learning — Flask Backend (Triple-Model & Full Features)
"""
import os
import uuid
import logging
from datetime import datetime
import numpy as np
from flask import Flask, jsonify, render_template, request, url_for
from werkzeug.utils import secure_filename

# Mengimpor modul database lokal Anda
from database import History, db, init_db

# ─────────────────────────────────────────────────────────────────────────────
# Logging & Konfigurasi Flask
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config.update(
    SECRET_KEY="hydrogel-deeplearning-secret-2026",
    SQLALCHEMY_DATABASE_URI="sqlite:///hydrogel.db",
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    UPLOAD_FOLDER=os.path.join("static", "uploads"),
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,  # 16 MB
)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

# Inisialisasi database bawaan proyek Anda
init_db(app)

# ─────────────────────────────────────────────────────────────────────────────
# Label Kelas Model AI Baru (Single-Label)
# ─────────────────────────────────────────────────────────────────────────────
JENIS_TANAH_LABELS   = ['Tanah Aluvial', 'Tanah Aluvial', 'Tanah Hitam', 'Tanah Cinder', 'Tanah Liat', 'Tanah Liat', 'Tanah Laterit', 'Tanah Gambut', 'Tanah Merah', 'Tanah Merah', 'Tanah Kuning', 'Kering', 'Basah']
KELEMBAPAN_LABELS    = ['Tanah Cinder', 'Tanah Laterit', 'Tanah Gambut', 'Lanau', 'Tanah Hitam', 'Kering', 'Tanah Kering', 'Tanah Laterit', 'Tanah Pasir', 'Basah', 'Tanah Basah']
# 16 kelas sesuai output model (urutan alphabetical dari dataset training)
JENIS_TANAMAN_LABELS = ['Raw', 'Ripe', 'atemoya', 'banana', 'bareland', 'cabbage', 'carrot', 'corn', 'grapes', 'guava', 'mango', 'papaya', 'pineapple', 'pumpkin', 'tomato', 'watermelon']
# Threshold kepercayaan minimum untuk jenis tanaman (di bawah ini = "Tidak Terdeteksi")
CONFIDENCE_THRESHOLD_TANAMAN = 20.0  # dalam persen
# Path Model Terpisah
MODEL_JENIS_PATH      = os.path.join("models", "model_jenis_tanah.keras")
MODEL_KELEMBAPAN_PATH = os.path.join("models", "model_kelembapan.keras")
MODEL_TANAMAN_PATH    = os.path.join("models", "model_jenis_tanaman.keras")

tf_model_jenis, tf_model_kelembapan, tf_model_tanaman = None, None, None

def load_ai_models():
    """Memuat ketiga model secara independen saat aplikasi dinyalakan."""
    global tf_model_jenis, tf_model_kelembapan, tf_model_tanaman
    try:
        import tensorflow as tf
        if os.path.exists(MODEL_JENIS_PATH):
            tf_model_jenis = tf.keras.models.load_model(MODEL_JENIS_PATH)
            logger.info("✅ Model Jenis Tanah berhasil dimuat.")
        if os.path.exists(MODEL_KELEMBAPAN_PATH):
            tf_model_kelembapan = tf.keras.models.load_model(MODEL_KELEMBAPAN_PATH)
            logger.info("✅ Model Kelembapan berhasil dimuat.")
        if os.path.exists(MODEL_TANAMAN_PATH):
            tf_model_tanaman = tf.keras.models.load_model(MODEL_TANAMAN_PATH)
            logger.info("✅ Model Jenis Tanaman berhasil dimuat.")
    except Exception as e:
        logger.error("❌ Gagal memuat model AI: %s", e, exc_info=True)

load_ai_models()

# ─────────────────────────────────────────────────────────────────────────────
# Helpers: Preprocessing & Inferensi 3 Model
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_image(image_path, target_size=(224, 224)):
    from PIL import Image
    img = Image.open(image_path).convert("RGB").resize(target_size)
    img_array = np.array(img, dtype=np.float32)
    return np.expand_dims(img_array, axis=0)

def predict_from_image(image_path):
    """Menjalankan 1 gambar ke 3 model AI secara bersamaan."""
    img_array = preprocess_image(image_path)
    response = {}

    # 1. Prediksi Model Jenis Tanah
    if tf_model_jenis:
        probs = tf_model_jenis.predict(img_array, verbose=0)[0]
        response["jenis_tanah"] = JENIS_TANAH_LABELS[np.argmax(probs)]
        response["confidence_jenis"] = round(float(np.max(probs)) * 100, 2)
    else:
        response["jenis_tanah"] = "Tanah Merah"  # Fallback dummy
        response["confidence_jenis"] = 0.0

    # 2. Prediksi Model Kelembapan
    if tf_model_kelembapan:
        probs = tf_model_kelembapan.predict(img_array, verbose=0)[0]
        response["kelembapan_tanah"] = KELEMBAPAN_LABELS[np.argmax(probs)]
        response["confidence_kelembapan"] = round(float(np.max(probs)) * 100, 2)
    else:
        response["kelembapan_tanah"] = "Kering"  # Fallback dummy
        response["confidence_kelembapan"] = 0.0

    # 3. Prediksi Model Jenis Tanaman
    if tf_model_tanaman:
        probs = tf_model_tanaman.predict(img_array, verbose=0)[0]
        num_classes = len(JENIS_TANAMAN_LABELS)
        # Pastikan panjang label sesuai output model
        if len(probs) != num_classes:
            logger.warning(
                "⚠️ Jumlah kelas model (%d) != jumlah label (%d). Periksa JENIS_TANAMAN_LABELS.",
                len(probs), num_classes
            )
        confidence_pct = round(float(np.max(probs)) * 100, 2)
        # Jika confidence di bawah threshold → tidak ada tanaman terdeteksi
        if confidence_pct < CONFIDENCE_THRESHOLD_TANAMAN:
            response["jenis_tanaman"] = "Tidak Terdeteksi"
        else:
            idx = int(np.argmax(probs))
            response["jenis_tanaman"] = JENIS_TANAMAN_LABELS[idx] if idx < num_classes else "Tidak Diketahui"
        response["confidence_tanaman"] = confidence_pct
    else:
        response["jenis_tanaman"] = "Tidak Terdeteksi"  # Model belum dimuat
        response["confidence_tanaman"] = 0.0

    return response

# ─────────────────────────────────────────────────────────────────────────────
# Kalkulasi Kebutuhan Hidrogel (Logika Sistem Pakar Anda)
# ─────────────────────────────────────────────────────────────────────────────
def calculate_hydrogel_need(data: dict) -> dict:
    score = 0

    # 1. Skor Jenis Tanah
    jenis_tanah = str(data.get("jenis_tanah", "")).lower()
    soil_score = {"pasir": 30, "liat": 18, "lempung": 10, "gambut": 5, "merah": 15, "hitam": 8}
    for kw, pts in soil_score.items():
        if kw in jenis_tanah:
            score += pts
            break
    else:
        score += 10

    # 2. Skor Kelembapan Tanah
    kelembapan = str(data.get("kelembapan_tanah", "")).lower()
    if "basah" in kelembapan:
        score += 5
    elif "lembab" in kelembapan:
        score += 15
    elif "kering" in kelembapan:
        score += 30

    # 3. Skor Suhu Udara
    try:
        suhu = float(data.get("suhu_udara", 28))
        if suhu > 35: score += 20
        elif suhu > 30: score += 13
        elif suhu > 25: score += 7
        else: score += 3
    except (ValueError, TypeError):
        score += 10

    # 4. Skor Curah Hujan
    try:
        hujan = float(data.get("curah_hujan", 150))
        if hujan < 50: score += 20
        elif hujan < 100: score += 14
        elif hujan < 200: score += 7
        else: score += 2
    except (ValueError, TypeError):
        score += 10

    # 5. Skor Intensitas Penyiraman
    intensitas = str(data.get("intensitas_penyiraman", "sedang")).lower()
    siram_score = {"rendah": 10, "sedang": 5, "tinggi": 0}
    score += siram_score.get(intensitas, 5)

    # 6. Skor pH Tanah
    try:
        ph = float(data.get("ph_tanah", 6.5))
        if ph < 5.0 or ph > 8.0: score += 5
        elif ph < 5.5 or ph > 7.5: score += 3
    except (ValueError, TypeError):
        pass

    # Penentuan Level
    if score >= 65: level = "Tinggi"
    elif score >= 38: level = "Sedang"
    else: level = "Rendah"

    jenis_display = data.get("jenis_tanah", "Tanah")
    kel_display   = data.get("kelembapan_tanah", "Kering")
    tanaman       = data.get("jenis_tanaman", "tanaman")

    kondisi_map = {
        "Tinggi": f"Lahan menunjukkan defisit air signifikan. {jenis_display} dengan kondisi {kel_display.lower()} mempercepat evaporasi air untuk {tanaman}.",
        "Sedang": f"Kondisi lahan berada pada level moderat. {jenis_display} dengan status {kel_display.lower()} membutuhkan optimalisasi hidrogel agar pertumbuhan {tanaman} terjaga.",
        "Rendah": f"Kondisi lahan relatif baik. Cadangan air memadai untuk pertumbuhan {tanaman}."
    }

    rekomendasi_map = {
        "Tinggi": "Aplikasikan hidrogel 15–20 kg/ha sebelum tanam. Campurkan merata pada kedalaman 10–20 cm.",
        "Sedang": "Aplikasikan hidrogel 8–12 kg/ha, fokus pada area dengan drainase tinggi.",
        "Rendah": "Aplikasi hidrogel bersifat opsional (3–5 kg/ha). Pertahankan rutinitas irigasi."
    }

    try:
        luas = max(0.0, float(data.get("luas_lahan", 1)))
        dosis_map = {"Tinggi": 17.5, "Sedang": 10.0, "Rendah": 4.0}
        volume_total = round(dosis_map[level] * luas, 2)
    except (ValueError, TypeError):
        volume_total = 0.0

    return {
        "level": level,
        "skor": score,
        "kondisi_lahan": kondisi_map[level],
        "rekomendasi": rekomendasi_map[level],
        "estimasi_volume_kg": volume_total,
    }

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ─────────────────────────────────────────────────────────────────────────────
# HTTP Routes (Rute Halaman Web)
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    """Rute Halaman Utama — Mencegah error 404 pada URL dasar."""
    return render_template("index.html")

@app.route("/predict-image", methods=["POST"])
def predict_image():
    """Endpoint AJAX Tahap 1: Analisis Gambar dengan 3 Model AI."""
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Tidak ada file gambar."}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Format file tidak didukung."}), 400

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    ext = file.filename.rsplit(".", 1)[1].lower()
    unique_filename = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
    file.save(save_path)

    try:
        result = predict_from_image(save_path)
        return jsonify({
            "success": True,
            "image_url": url_for("static", filename=f"uploads/{unique_filename}"),
            "filename": unique_filename,
            **result
        })
    except Exception as exc:
        logger.error("Error prediksi gambar: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500

@app.route("/predict-hydrogel", methods=["POST"])
def predict_hydrogel():
    """Endpoint AJAX Tahap 2: Hitung Kebutuhan Hidrogel & Simpan ke SQLite."""
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"success": False, "error": "Payload tidak valid."}), 400

    try:
        result = calculate_hydrogel_need(data)
        record = History(
            nama_file_gambar         = data.get("filename", "-"),
            jenis_tanah_ai           = data.get("jenis_tanah", "-"),
            kelembapan_tanah_ai      = data.get("kelembapan_tanah", "-"),
            luas_lahan               = float(data.get("luas_lahan", 0)),
            jenis_tanaman            = data.get("jenis_tanaman", "-"),
            suhu_udara               = float(data.get("suhu_udara", 0)),
            ph_tanah                 = float(data.get("ph_tanah", 0)),
            curah_hujan              = float(data.get("curah_hujan", 0)),
            intensitas_penyiraman    = data.get("intensitas_penyiraman", "-"),
            hasil_kebutuhan_hidrogel = result["level"],
        )
        db.session.add(record)
        db.session.commit()
        return jsonify({"success": True, **result})
    except Exception as exc:
        db.session.rollback()
        return jsonify({"success": False, "error": str(exc)}), 500

@app.route("/history")
def history():
    records = History.query.order_by(History.timestamp.desc()).all()
    return render_template("history.html", records=records)

@app.route("/history/delete/<int:record_id>", methods=["POST"])
def delete_history(record_id: int):
    record = History.query.get_or_404(record_id)
    db.session.delete(record)
    db.session.commit()
    return jsonify({"success": True})

# ─────────────────────────────────────────────────────────────────────────────
# Jalankan Aplikasi
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000)