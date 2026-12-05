"""Semua konstanta dan threshold dikumpulkan di sini.

Angka-angka di bawah adalah TITIK AWAL. Setel dengan data Anda sendiri
(lihat bagian "Menyetel threshold" di README), lalu evaluasi ulang pada
data validasi, bukan data test.
"""

# --------------------------------------------------------------------------
# Pose estimation (YOLOv8-Pose, 17 keypoint format COCO)
# --------------------------------------------------------------------------
POSE_WEIGHTS = "yolov8n-pose.pt"   # varian kecil; coba yolov8s-pose.pt jika FPS cukup
POSE_IMGSZ = 640                   # turunkan (mis. 480/416) jika FPS terlalu rendah
POSE_CONF = 0.3                    # confidence minimum deteksi orang

# --------------------------------------------------------------------------
# Kualitas deteksi
# --------------------------------------------------------------------------
TRACK_CONF_MIN = 0.3               # confidence minimum agar frame dipakai melacak fase gerakan
QUALITY_CONF_MIN = 0.5             # keypoint kunci dengan confidence < ini dianggap "buruk"
QUALITY_MAX_BAD_FRAC = 0.10        # repetisi ditolak jika > 10% frame punya keypoint kunci buruk

# --------------------------------------------------------------------------
# Penghitung repetisi (state machine, debounce berbasis WAKTU)
# --------------------------------------------------------------------------
READY_ELBOW_MIN = 150.0            # siku harus hampir lurus untuk status SIAP
READY_BACK_MIN = 130.0             # longgar agar form buruk (badan melengkung) tetap bisa dinilai
READY_TILT_MAX = 45.0              # garis bahu-pergelangan kaki harus mendekati horizontal (bukan berdiri)
DOWN_ELBOW = 135.0                 # siku < ini = fase turun (sengaja longgar, bukan 90)
UP_ELBOW = 150.0                   # siku > ini = kembali ke atas (repetisi selesai)
READY_HOLD_S = 0.3                 # lama kondisi siap harus bertahan (detik)
PHASE_HOLD_S = 0.1                 # debounce perpindahan fase (detik, ~3 frame pada 30 FPS)
MIN_REP_S = 0.5                    # repetisi lebih singkat dari ini dianggap noise
MAX_REP_S = 15.0                   # repetisi lebih lama dari ini dibatalkan
LOST_RESET_S = 1.0                 # badan hilang dari frame selama ini -> kembali BERSIAP
NAIK_MARGIN = 10.0                 # siku naik sekian derajat dari titik terendah -> fase NAIK

# --------------------------------------------------------------------------
# Fitur
# --------------------------------------------------------------------------
EMA_ALPHA = 0.5                    # alpha pada FPS referensi (dipakai sebagai default fungsi ema)
EMA_REF_FPS = 30.0                 # FPS referensi: pada FPS ini alpha = EMA_ALPHA
# Smoothing berbasis WAKTU (bukan per frame) agar hasilnya sama pada 15 FPS maupun 30 FPS:
#   alpha = 1 - exp(-dt / EMA_TAU_S),  dengan EMA_TAU_S dipilih agar alpha = 0,5 saat dt = 1/30 detik
EMA_TAU_S = 1.0 / (EMA_REF_FPS * 0.6931471805599453)   # 1/(fps*ln 2)

# --------------------------------------------------------------------------
# Model penilai form (multi-label)
# --------------------------------------------------------------------------
# "benar" bukan label: repetisi benar = semua label kesalahan bernilai 0.
# "siku_melebar" sengaja dikeluarkan (kamera samping kurang cocok, data terbatas).
# Untuk menambahkannya lagi: tambah ke LABELS, FEEDBACK, LABEL_SHORT, rekam datanya, latih ulang.
LABELS = ["kurang_dalam", "badan_tidak_lurus"]

FEEDBACK = {
    "kurang_dalam": "Kurang dalam! Turun sampai siku 90 derajat",
    "badan_tidak_lurus": "Badan tidak lurus! Kencangkan perut dan pinggul",
}
LABEL_SHORT = {
    "kurang_dalam": "kurang dalam",
    "badan_tidak_lurus": "badan tidak lurus",
}
MAX_FEEDBACK_LINES = 2             # maksimal pesan kesalahan yang ditampilkan sekaligus
DEFAULT_THRESHOLD = 0.5            # ambang probabilitas per label

# --------------------------------------------------------------------------
# Aplikasi
# --------------------------------------------------------------------------
MODEL_PATH = "models/form_model.joblib"
HISTORY_SIZE = 5                   # jumlah riwayat repetisi yang ditampilkan
