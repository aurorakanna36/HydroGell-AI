from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class History(db.Model):
    """Model tabel riwayat analisis hidrogel."""
    __tablename__ = 'history'

    id                      = db.Column(db.Integer, primary_key=True)
    timestamp               = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    nama_file_gambar        = db.Column(db.String(255), nullable=True)
    jenis_tanah_ai          = db.Column(db.String(100), nullable=True)
    kelembapan_tanah_ai     = db.Column(db.String(100), nullable=True)
    luas_lahan              = db.Column(db.Float, nullable=True)
    jenis_tanaman           = db.Column(db.String(100), nullable=True)
    suhu_udara              = db.Column(db.Float, nullable=True)
    ph_tanah                = db.Column(db.Float, nullable=True)
    curah_hujan             = db.Column(db.Float, nullable=True)
    intensitas_penyiraman   = db.Column(db.String(50), nullable=True)
    hasil_kebutuhan_hidrogel = db.Column(db.String(50), nullable=True)

    def to_dict(self) -> dict:
        return {
            'id':                       self.id,
            'timestamp':                self.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'nama_file_gambar':         self.nama_file_gambar,
            'jenis_tanah_ai':           self.jenis_tanah_ai,
            'kelembapan_tanah_ai':      self.kelembapan_tanah_ai,
            'luas_lahan':               self.luas_lahan,
            'jenis_tanaman':            self.jenis_tanaman,
            'suhu_udara':               self.suhu_udara,
            'ph_tanah':                 self.ph_tanah,
            'curah_hujan':              self.curah_hujan,
            'intensitas_penyiraman':    self.intensitas_penyiraman,
            'hasil_kebutuhan_hidrogel': self.hasil_kebutuhan_hidrogel,
        }


def init_db(app) -> None:
    """Inisialisasi database dan buat semua tabel."""
    db.init_app(app)
    with app.app_context():
        db.create_all()
