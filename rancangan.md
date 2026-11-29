# Rancangan Tugas Besar Edge Computing AI — status per 28 Nov 2026
Klasifikasi aktivitas **diam / jalan / lari** di ESP32 + MPU6050 · Deadline **30 November 2026** · Arduino IDE + Google Colab · Platform: https://iot.reslab-csub.cloud/ via **MQTT**

Rancangan ini disusun mengikuti alur membangun model Edge AI dari dosen, dikerjakan berurutan:

**Collect Data → Preprocess Data → Design a Model → Train a Model → Evaluate/Optimize → Convert Model → Deploy Model → Make Inferences**

## Status
| No | Tahap | Status | Hasil |
|---|---|---|---|
| 1 | Collect Data | ✅ selesai | 3 CSV S01 (diam, jalan, lari), 6000 sampel/kelas |
| 2 | Preprocess Data | ✅ selesai | 210 window × 25 fitur → `dataset_siap_latih.npz` |
| 3 | Design a Model | ✅ selesai | MLP Dense16-Dropout-Dense8-Dense3 |
| 4 | Train a Model | ✅ selesai | EarlyStopping, F1 latih/val 1,000 → `terbaik.keras` |
| 5 | Evaluate / Optimize | ✅ selesai (revisi 28 Nov) | 10 fitur \|a\| dan \|g\|, MLP 10-16-8-3, F1 uji 1,000 → `model_final.keras` |
| 6 | Convert Model | ✅ selesai (revisi 28 Nov) | LiteRT int8 3072 B → `mlp_aktivitas_int8.tflite`, `model_aktivitas.h` |
| 7 | Deploy Model | 🔄 program siap, model 10 fitur **perlu diupload ulang dan diuji per kegiatan** | `inferensi_aktivitas/` (flash 31 %, RAM 11 %) |
| 8 | Make Inferences | 🔄 program MQTT siap (29 Nov), menunggu uji langsung | MQTT, notifikasi, uji langsung, laporan (tanpa voting) |

Semua tahap 2–6 ada di satu notebook `training_aktivitas.ipynb` (gaya kode hands-on P05 → P07 → P09).

## Arsitektur sistem
```
MPU6050 ──I2C──► ESP32 (edge device: seluruh AI berjalan di sini)
                 ├─ core 1: sampling 50 Hz → window 128/S64 → 10 fitur → MLP int8 → voting 3
                 │           → OLED + LED + log microSD
                 └─ core 0: WiFi + MQTT (TLS 8883) ──► Platform iot.reslab-csub.cloud
                                                       (broker MQTT, dashboard, rule ECA → Telegram)
```
- Yang dikirim ke platform hanya **hasil inferensi** (angka aktivitas + keyakinan), bukan sinyal mentah: hemat bandwidth, privasi terjaga, dan tetap berjalan bila WiFi putus.
- Tanpa gateway; ESP32 langsung ke broker platform.

## Hardware final
- ESP32 DevKit 30 pin USB-C (CH340; di Windows 11 driver 3.8 bermasalah → pakai 3.5/3.4), dipasang melintasi 2 breadboard 400.
- MPU6050 (GY-521/HW-123), OLED 1.3" I2C **SH1106** (Adafruit SH110X), modul microSD SPI 6 pin, tombol BOOT (GPIO0), LED biru GPIO2, **tanpa buzzer**.
- Wiring: MPU & OLED SDA=D21 SCL=D22 VCC=3V3; microSD CS=D5 SCK=D18 MISO=D19 MOSI=D23 VCC=VIN (5 V).
- Posisi alat: tengah dada (sternum), tegak, diikat kencang; powerbank UGREEN. Sejak model 10 fitur, posisi/orientasi pemasangan **tidak lagi memengaruhi** hasil.
- Upload: bila muncul *Wrong boot mode*, tahan BOOT saat "Connecting...", lalu tekan EN setelah selesai.

## Konfigurasi sensor (HARUS sama di perekam dan inferensi)
50 Hz (jadwal micros, tepat 20 ms) · accel **±4 g** (0x1C=0x08, 8192 LSB/g) · gyro **±500 °/s** (0x1B=0x08, 65,5 LSB/°/s) · DLPF ~44 Hz (0x1A=0x03) · PWR 0x6B=0x01.

---

## Tahap 1 — Collect Data ✅
- Program `ambil_data.ino` menulis 1 CSV per sesi ke microSD, mis. `S01_003_lari.csv`.
- Kolom: `subjek, sesi, timestamp_ms, ax, ay, az, gx, gy, gz, label` (ax..az dalam g, gx..gz dalam °/s).
- Data final: **subjek S01 saja**, 1 sesi × 2 menit per kelas (6000 sampel/sesi, dt 20 ms semua).
- Cek awal: |a| diam ≈ 1,00 g, puncak lari 3,54 g (tidak saturasi → ±4 g cukup).

## Tahap 2 — Preprocess Data ✅ (gaya P05)
1. Muat dan gabungkan 3 CSV → `dataset_aktivitas.csv`; inspeksi dt dan plot sinyal.
2. Bersihkan: hapus duplikat, interpolasi, buang **3 s awal dan akhir** tiap sesi.
3. Outlier: bandingkan IQR vs batas fisik sensor (±4 g, ±500 °/s) → tidak ada yang dibuang.
4. Windowing **W=128 (2,56 s), S=64 (1,28 s)**. Tiap sesi dibagi 10 blok waktu dan window dibuat di dalam blok.
5. Fitur: [ax, ay, az, |a|, |g|] × [mean, std, min, max, rms] = **25 fitur** (|g| dari gyro mentah).
6. Label: diam=0, jalan=1, lari=2.
7. Split **per blok waktu** (karena hanya 1 subjek): train blok 0,2,4,5,7,9 · val 3,8 · test 1,6 → **126 / 42 / 42 window**, seimbang.
8. StandardScaler di-*fit* hanya pada data latih (MU dan SIGMA diekspor ke ESP32). Kelas seimbang → tanpa SMOTE.
9. Cek cepat KNN pada validasi, lalu simpan `dataset_siap_latih.npz`.

## Tahap 3 — Design a Model ✅ (gaya P07)
- Batasan ESP32: RAM 520 KB, flash 4 MB, inferensi harus jauh di bawah 1,28 s (jarak antarwindow).
- Kandidat arsitektur dibandingkan dari jumlah parameter, MAC, dan perkiraan memori.
- Terpilih **MLP**: Dense16 ReLU → Dropout 0,2 → Dense8 ReLU → Dense3 softmax; Adam 1e-3, sparse categorical crossentropy, seed 0.
- Alasan MLP (bukan CNN/RNN/LSTM): input berupa fitur statistik, bukan deret mentah; MLP paling kecil dan cepat, dan kelasnya sudah terpisah jelas.

## Tahap 4 — Train a Model ✅ (gaya P09)
- EarlyStopping (val_loss, min_delta 1e-3, patience 20, restore best), maks 300 epoch, batch 32.
- Hasil: berhenti di epoch 147 (terbaik 127), F1 latih/val **1,000** → `terbaik.keras`.

## Tahap 5 — Evaluate / Optimize ✅ (direvisi 28 Nov)
Pemilihan memakai data validasi; data uji dipakai **sekali** di akhir.
1. Pembanding: LogReg, Decision Tree, KNN, MLP → semua F1 val 1,000.
2. Kandidat himpunan fitur: 25 (semua), 22 (tanpa mean per sumbu), 20 (tanpa gyro, P05), 10 (hanya |a| dan |g|) → semua F1 val 1,000.
3. **Uji ketahanan posisi alat**: sinyal validasi diputar seolah alat dipasang miring/mendatar/terbalik, fitur dihitung ulang.

   | Himpunan fitur | tegak | 30° | 60° | mendatar | terbalik | diputar (z) | terburuk |
   |---|---|---|---|---|---|---|---|
   | 25 | 1,0 | 0,86 | 0,42 | 0,56 | 0,17 | 0,17 | 0,17 |
   | 22 (model lama) | 1,0 | 0,95 | 0,56 | 0,56 | 1,0 | 0,36 | 0,36 |
   | 20 | 1,0 | 0,50 | 0,52 | 0,56 | 0,17 | 0,17 | 0,17 |
   | **10 (\|a\|, \|g\|)** | 1,0 | 1,0 | 1,0 | 1,0 | 1,0 | 1,0 | **1,0** |

   Aturan: F1 terburuk tertinggi; bila sama, fitur paling sedikit → **10 fitur** `mag_*` + `gmag_*`. Ini juga menjelaskan gejala di alat: model 22 fitur membaca DIAM sebagai JALAN saat alat diletakkan di meja.
4. Model final **MLP 10-16-8-3**: 339 parameter, 312 MAC → `model_final.keras`.
5. Data uji: MLP, LogReg, DT, KNN → F1 **1,000**; keyakinan minimum MLP 0,954. KNN butuh 1260 nilai (4,9 KB) vs MLP 0,33 KB (int8).

## Tahap 6 — Convert Model ✅ (direvisi 28 Nov, gaya P09)
- LiteRT **int8 penuh** (input/output int8, representative dataset = data latih), dengan `cv._experimental_disable_per_channel = True` (wajib: kernel CMSIS-NN di Chirale hanya mendukung kuantisasi per-tensor).
- Ukuran **3072 B** (float32 3620 B); kesesuaian Keras vs int8 **100 %**; F1 int8 uji 1,000.
- `model_aktivitas.h`: array model, `N_FITUR=10`, `FITUR_IDX`, `MU`/`SIGMA`, skala & zero-point input/output, nama kelas, dan 3 contoh uji mandiri (`UJI_FITUR`, `UJI_OUT`).
- Verifikasi di PC dengan TFLM + kode C yang sama dengan ESP32: 210 window × 6 posisi alat → **100 %** benar.

## Tahap 7 — Deploy Model 🔄
- Program `inferensi_aktivitas/` (`.ino` + `fitur_aktivitas.h` + `model_aktivitas.h`), library **Chirale_TensorFlowLite 2.0.0** (TFLM). EloquentTinyML (disebut di materi P09) juga sudah dicoba: hasil identik, tetapi butuh perbaikan library → cukup disebut di laporan sebagai alternatif.
- Alur: sampling 50 Hz → ring buffer 128 → tiap 64 sampel hitung 25 fitur, ambil 10 → standardisasi → kuantisasi → `Invoke` → argmax → OLED + LED + Serial CSV (`ms,kelas,p_diam,p_jalan,p_lari,fitur_us,model_us,oled_us,gagal_baca`).
- Rekam log uji dengan tombol BOOT seperti Tahap 1: klik = ganti label, tahan = hitung mundur 10 s lalu rekam 65 s ke `/UJI_xxx_<label>.csv` (prediksi + label ground truth); saat merekam, klik = ganti label.
- Saat start: **uji mandiri** (3 contoh dari notebook harus menghasilkan kelas sama, selisih ≤2); bila gagal → OLED "ERROR" dan berhenti.
- Kompilasi: flash 31 %, RAM 11 %, arena 8 KB (terpakai ±1,6 KB).
- **Rencana uji per kegiatan** (verifikasi tiap kelas & posisi, sebelum uji bersambung di Tahap 8):

  | No | Kondisi | Durasi | Harapan |
  |---|---|---|---|
  | 1 | Diam, tegak di dada | ±1 menit | DIAM |
  | 2 | Diam, mendatar di meja | ±30 s | DIAM |
  | 3 | Diam, terbalik/miring di meja | ±30 s | DIAM |
  | 4 | Jalan biasa | ±1 menit | JALAN |
  | 5 | Lari / jogging | ±1 menit | LARI |

  Tiap kondisi = 1 rekaman (pilih label, tahan BOOT). 2 prediksi pertama tiap rekaman diabaikan (window masih campuran). Untuk posisi diam yang berbeda, catat nomor sesi ↔ posisi. Hasil: akurasi per kondisi dan waktu inferensi untuk laporan.

## Tahap 8 — Make Inferences 🔄 (materi "4 Platform and Development Tools" slide 32, P09 slide 29, 03 Communication Protocols)
1. **Tanpa voting** (tidak ada di materi/hands-on): prediksi tiap window langsung dipakai untuk OLED, LED, dan MQTT. Voting hanya disebut di laporan sebagai saran pengembangan (simulasi uji Tahap 7: voting 5 → 100 %, jeda ±3,8 s).
2. **MQTT** (PubSubClient) di task FreeRTOS **core 0**, sehingga sampling 50 Hz di core 1 tidak terganggu:
   - broker platform, TLS port 8883, username = password = access token device;
   - topic `iot/<token>/telemetry`, payload angka, mis. `{"aktivitas":1,"confidence":97.3,"infer_us":...}` (0=diam, 1=jalan, 2=lari);
   - kirim saat aktivitas berubah + heartbeat 10 s; status `online`/`offline` (Last Will) ke `iot/<token>/status`;
   - SSID, password, token di `inferensi_aktivitas/kredensial.h` (tidak dikumpulkan).
3. **Platform**: variabel `aktivitas` bertipe Categories (diam, jalan, lari) dibuat sebelum device mengirim; dashboard; rule **ECA** → notifikasi Telegram saat aktivitas berubah.
4. **Uji langsung bersambung**: DIAM 1′ → JALAN 1′ → LARI 1′ → JALAN 1′ → DIAM 1′; `DURASI_S 0`, pilih label diam lalu tahan BOOT; tiap pergantian klik BOOT (urutan segmen otomatis D-J-L-J-D, waktu klik dicatat `# ms label -> ...`); tahan BOOT untuk berhenti. Log microSD juga mencatat waktu kirim MQTT (`# ms MQTT kirim ...`) untuk latensi.
5. **Analisis** di notebook: akurasi, F1, confusion matrix, timeline prediksi vs ground truth, latensi deteksi transisi, waktu inferensi.
6. **Laporan**: penjelasan tiap tahap 1–8 (notebook hanya berisi kode ringkas).

Persiapan dari user: access token device dan variabel `aktivitas` di platform, akun Telegram, WiFi **2,4 GHz**, microSD, powerbank. SSID, password, dan token **tidak** ditulis di berkas yang dikumpulkan.

## Jadwal
- **28 Nov**: upload ulang model 10 fitur, uji per kegiatan (Tahap 7).
- **29 Nov**: Tahap 8 (voting, MQTT, notifikasi) + uji langsung.
- **30 Nov**: analisis, laporan, pengumpulan.

## Berkas dikumpulkan (upload satu-satu, tidak di-zip)
dataset `.csv` · notebook `.ipynb` · program ESP32 (`.ino`) · laporan hasil uji langsung.
