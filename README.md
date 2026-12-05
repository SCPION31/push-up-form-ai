# Push Up Form AI

Deteksi kesempurnaan gerakan **push up** secara **real-time dari webcam**.
Keluaran: **hitungan repetisi yang benar** dan **feedback teks** per repetisi.

- Pose estimation: **YOLOv8-Pose** (17 keypoint COCO)
- Fitur: sudut **siku**, **badan**, **flare** (bahu-siku-pinggul), dan **simpangan pinggul** (`hipdev`, bertanda: turun/naik),
  dihaluskan dengan EMA kausal berbasis **waktu** (hasilnya sama pada 15 maupun 30 FPS)
- Pemotongan repetisi: state machine dengan debounce berbasis waktu
- Penilaian form: **ML multi-label** (Random Forest), satu keputusan per repetisi
- Label kesalahan: `kurang_dalam`, `badan_tidak_lurus` (`siku_melebar` sengaja dikeluarkan)
- Antarmuka: jendela **OpenCV** dan aplikasi **web lokal** (Streamlit)

## Cara kerja singkat

```
frame webcam -> YOLOv8-Pose -> keypoint (17x3)
             -> RepCounter (BERSIAP -> SIAP -> TURUN/NAIK) memotong 1 repetisi
             -> cek kualitas (ditolak jika > 10% frame punya keypoint kunci buruk)
             -> fitur ringkasan per repetisi (27 fitur)
             -> FormModel (multi-label): kurang_dalam / badan_tidak_lurus
             -> tidak ada label  = form benar -> hitungan VALID bertambah
                ada label        = tampilkan feedback sesuai kesalahan
```

Repetisi **benar** = semua label kesalahan bernilai 0 (tidak ada label "benar" tersendiri).
Hanya repetisi benar yang masuk hitungan **VALID**; **PERCOBAAN** menghitung semua repetisi.

## Struktur

```
config.py                 semua threshold dan label (ubah di sini)
pushup/
  pose.py                 pembungkus YOLOv8-Pose
  features.py             sudut sendi, simpangan pinggul, EMA berbasis waktu, fitur per repetisi, kelompok fitur
  counter.py              state machine pemotong repetisi
  quality.py              aturan penolakan repetisi
  model.py                model multi-label + simpan/muat (mendukung pengecualian fitur)
  pipeline.py             pipeline bersama (dipakai semua antarmuka)
  overlay.py              gambar skeleton, HUD, feedback
  training.py             muat data, LOPO per orang, ablasi fitur, kurva pembelajaran
scripts/
  extract_reps.py         video -> repetisi (.npy) + metadata.csv
  train.py                evaluasi per orang (+ ablasi) + latih model final
  learning_curve.py       apakah data sudah cukup? (kurva pembelajaran per video)
  diagnose_features.py    apakah fitur membedakan kelas yang direkam? (AUC, sebaran, ringkasan per video)
  evaluate_counting.py    akurasi hitungan vs manual + FPS pemrosesan
app_opencv.py             aplikasi real-time (jendela OpenCV)
app_web.py                aplikasi web lokal (Streamlit)
docs/panduan_perekaman.md cara merekam dan melabeli video
tests/                    tes otomatis (data sintetis, tanpa kamera)
```

## Instalasi

```bash
python -m venv venv
venv\Scripts\activate             # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt   # ultralytics menarik PyTorch (unduhan besar)
```

Bobot `yolov8n-pose.pt` diunduh otomatis oleh ultralytics saat pertama kali dijalankan.

## Alur kerja

### 1. Rekam video

Ikuti **`docs/panduan_perekaman.md`** (kamera samping, 1 video = 1 jenis form, ~10 repetisi per video).
Rencana untuk kelompok 3 orang: sekitar 12 video per orang, 36 video total (sekitar 360 repetisi).

### 2. Daftarkan video di `data/videos.csv`

Salin `data/videos.example.csv`:

```csv
video_path,person_id,source,camera_angle,labels
data/videos/p01_benar.mp4,p01,sendiri,samping,
data/videos/p01_dangkal.mp4,p01,sendiri,samping,kurang_dalam
data/videos/p01_pinggul.mp4,p01,sendiri,samping,badan_tidak_lurus
data/videos/p01_gabungan.mp4,p01,sendiri,samping,kurang_dalam;badan_tidak_lurus
```

- `labels` berlaku untuk **semua repetisi** di video itu. Kosong = form benar.
- Label valid: `kurang_dalam`, `badan_tidak_lurus`.
- `person_id` WAJIB benar dan konsisten: dipakai agar evaluasi dibagi **per orang**.

### 3. Ekstraksi repetisi

```bash
python -m scripts.extract_reps --videos-csv data/videos.csv --out data/reps
```

Hasil: satu file `.npy` per repetisi (array T x 17 x 3) dan `data/reps/metadata.csv`
(label, person_id, fps, `rejected`, ...). Periksa jumlah repetisi tiap video (harus dekat jumlah
yang Anda lakukan). Jika ada repetisi dengan label berbeda dari labelnya video, edit kolom label
di `metadata.csv`. Repetisi `rejected=1` (confidence rendah) otomatis dikeluarkan saat training.

### 4. Latih dan evaluasi

```bash
python -m scripts.train --meta data/reps/metadata.csv --ablation
```

- **< 10 orang**: leave-one-person-out (bergiliran satu orang jadi data uji). Hasil **per orang**
  ikut dilaporkan; dengan 3 orang, hasil antar orang bisa berbeda jauh, laporkan semuanya.
- **Baru 1 orang** (mode `video`, otomatis): leave-one-video-out, HANYA untuk uji coba pipeline
  (cek ekstraksi, jalankan aplikasi, setel threshold). Hasilnya optimistis dan **tidak boleh dipakai
  sebagai hasil di laporan**. Latih ulang dari awal setelah data teman masuk.
- **>= 10 orang**: split 70/15/15 berdasarkan orang. Data test baru dibuka dengan `--test`
  (lakukan **sekali**, di akhir penyetelan).
- `--ablation`: bandingkan hasil dengan/tanpa fitur **flare** dan/atau **durasi**.
  Gunakan konfigurasi yang paling stabil, lalu latih final dengan `--exclude flare` (dst.) bila perlu.
- Metrik: precision/recall/F1 per label, macro-F1, exact-match accuracy, Hamming loss.
- Model final dilatih pada semua data dan disimpan ke `models/form_model.joblib`.

> Label tanpa contoh positif tidak bisa dinilai dan dilaporkan terpisah, tidak dihitung dalam macro-F1.

### 4b. Diagnosis fitur (jalankan jika hasil real-time tidak sesuai harapan)

```bash
python -m scripts.diagnose_features --meta data/reps/metadata.csv
```

Menampilkan sebaran fitur per kelas, AUC tiap fitur (benar vs tiap label), ringkasan per video, dan
fitur terpenting menurut Random Forest. Jika suatu label tidak punya fitur yang membedakan kuat
(AUC maks < 0,70) atau yang membedakan hanya fitur durasi, peragaan kesalahannya kemungkinan terlalu
halus atau terkait sesi/tempo: rekam ulang dengan peragaan lebih jelas.

> Setelah mengubah daftar fitur (mis. pembaruan kode), **latih ulang** (`scripts.train`). Model lama
> ditolak saat dimuat karena daftar fiturnya berbeda. Ekstraksi ulang tidak diperlukan selama aturan
> pemotongan repetisi tidak berubah.

### 5. Apakah data sudah cukup?

```bash
python -m scripts.learning_curve --meta data/reps/metadata.csv
```

Melatih dengan 25/50/75/100% **video** (LOPO). Kurva masih naik di 100% = rekam lagi
(lebih bervariasi); mendatar = data serupa tambahan tidak banyak membantu.

### 6. Jalankan

```bash
python app_opencv.py                          # jendela OpenCV
python app_opencv.py --debug --record sesi.mp4
streamlit run app_web.py                      # web lokal di http://localhost:8501
```

Tombol OpenCV: `q` keluar, `r` reset sesi, `d` tampilkan sudut (debug).
Tanpa model terlatih, aplikasi tetap jalan tetapi hanya menghitung percobaan.

### 7. Evaluasi hitungan dan FPS

```bash
python -m scripts.evaluate_counting --counts-csv data/manual_counts.csv
```

Membandingkan hitungan valid sistem dengan hitungan manual Anda dan melaporkan MAE serta FPS
pemrosesan. Salin format dari `data/manual_counts.example.csv`.

## Menyetel threshold

Semua ada di `config.py`. Nyalakan mode debug (`--debug` atau centang di web) lalu lakukan push up
dengan form benar dan lihat nilai siku/badan di layar.

| Konstanta | Arti | Titik awal |
|---|---|---|
| `DOWN_ELBOW` / `UP_ELBOW` | batas fase turun / kembali ke atas | 120 / 150 |
| `READY_BACK_MIN`, `READY_TILT_MAX` | syarat status SIAP (badan hampir lurus, posisi horizontal) | 130 / 45 |
| `PHASE_HOLD_S`, `MIN_REP_S` | debounce dan durasi minimal repetisi (detik) | 0,1 / 0,5 |
| `QUALITY_CONF_MIN`, `QUALITY_MAX_BAD_FRAC` | aturan penolakan repetisi | 0,5 / 10% |
| `POSE_IMGSZ`, `POSE_WEIGHTS` | kompromi akurasi vs FPS | 640, `yolov8n-pose.pt` |

Batas turun sengaja **lebih longgar (120)** daripada kriteria "sempurna" (90) agar repetisi
"kurang dalam" tetap terpotong dan dinilai model. Gerakan yang sangat dangkal (siku tidak pernah
di bawah 120) tidak dihitung sebagai repetisi sama sekali. Setiap perubahan aturan pemotongan
berarti **ekstraksi ulang** dari video.

Penting: smoothing EMA yang sama dipakai saat training dan saat real-time (kausal, hanya melihat
frame sebelumnya). Jangan menggantinya dengan filter non-kausal tanpa melatih ulang dan memastikan
real-time memakai filter yang sama.

## Menambahkan lagi label `siku_melebar`

Tambahkan ke `LABELS`, `FEEDBACK`, `LABEL_SHORT` di `config.py`, rekam videonya, tambahkan kolom
labelnya di `videos.csv`, lalu ekstraksi dan latih ulang. Fitur flare sudah tersedia.

## Pengujian

```bash
pytest
```

Tes memakai keypoint sintetis (tanpa kamera atau YOLO): sudut, EMA, pemotongan repetisi, aturan
penolakan, pembagian per orang, LOPO per orang, ablasi, kurva pembelajaran, dan alur pipeline
end-to-end. Skor sempurna pada data sintetis hanya membuktikan kode berjalan, bukan kualitas model.

## Keterbatasan yang perlu diketahui

- Dirancang untuk kamera **samping** dan **satu orang**. Sudut serong menurunkan akurasi.
- Data hanya dari **3 orang** dan kesalahan **diperagakan sengaja**, bukan kesalahan alami akibat
  kelelahan. Kemampuan generalisasi ke orang baru hanya tercermin dari evaluasi LOPO.
- Label `badan_tidak_lurus` tidak membedakan pinggul turun vs naik.
- Feedback muncul **setelah repetisi selesai**, bukan di tengah gerakan.
- Sudut dihitung dari proyeksi 2D, sehingga bisa meleset karena perspektif.
- Bukan alat penilaian medis atau biomekanik yang tervalidasi klinis.

## Langkah pengembangan berikutnya

- Pembanding LSTM/1D-CNN (resample tiap repetisi ke panjang tetap) terhadap Random Forest
- Fitur tambahan: posisi pinggul di atas/bawah garis bahu-kaki (membedakan turun vs naik)
- Label `siku_melebar` dengan kamera depan atau serong
- Pull up sebagai gerakan kedua
