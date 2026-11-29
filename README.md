# Klasifikasi Aktivitas DIAM / JALAN / LARI di ESP32

Tugas besar Edge Computing AI. ESP32 membaca MPU6050 (50 Hz), menghitung fitur per window 2,56 s, lalu menjalankan MLP int8 (LiteRT Micro) **di perangkat**. Hasil ditampilkan di OLED dan dikirim lewat MQTT ke platform iot.reslab-csub.cloud, yang mengirim notifikasi Telegram dan alarm.

Alur pengerjaan mengikuti 8 tahap: Collect → Preprocess → Design → Train → Evaluate/Optimize → Convert → Deploy → Make Inferences. Rinciannya ada di [rancangan.md](rancangan.md).

## Isi repository
| Berkas / folder | Isi |
|---|---|
| `S01_001_diam.csv`, `S01_002_jalan.csv`, `S01_003_lari.csv` | Data primer mentah, 1 subjek, 50 Hz, 6000 sampel per sesi |
| `dataset_aktivitas.csv` | Gabungan ketiga sesi (dibuat oleh notebook) |
| `training_aktivitas.ipynb` | Semua tahap: preprocessing, desain, pelatihan, evaluasi, konversi int8, dan penulisan `model_aktivitas.h` |
| `model_final.keras`, `mlp_aktivitas_int8.tflite` | Model akhir (float) dan hasil konversi int8 |
| `ambil_data/ambil_data.ino` | Firmware perekam data (Tahap 1) |
| `inferensi_aktivitas/` | Firmware inferensi: `.ino`, `fitur_aktivitas.h` (ekstraksi fitur), `model_aktivitas.h` (model + scaler), `kredensial_contoh.h` |
| `uji/` | Log uji per kegiatan di ESP32 (Tahap 7) |
| `rancangan.md` | Rancangan sistem per tahap |

## Perangkat
- ESP32 DevKit, MPU6050 (GY-521), OLED 1,3" I2C SH1106, modul microSD SPI, tombol BOOT (GPIO0), LED GPIO2.
- Wiring: MPU6050 dan OLED pada SDA = GPIO21, SCL = GPIO22, VCC = 3V3. microSD CS = GPIO5, SCK = GPIO18, MISO = GPIO19, MOSI = GPIO23, VCC = 5 V.

## Model
- Fitur: mean, std, min, max, dan rms dari |a| dan |g| (10 fitur, tidak bergantung pada orientasi alat).
- MLP 10-16-8-3, 339 parameter, int8 per-tensor, 3072 byte.
- Inferensi di ESP32 sekitar 0,5 ms (fitur ±0,27 ms + model ±0,22 ms), satu prediksi tiap 1,28 s.
- F1 makro data uji (offline): 1,000. Uji per kegiatan di ESP32: akurasi 95,4 %.

## Menjalankan
### Notebook
Jalankan `training_aktivitas.ipynb` dari folder ini (Python 3, TensorFlow, scikit-learn, pandas, matplotlib). Notebook membaca `S*_*_*.csv` dan menulis `model_aktivitas.h`. Salin berkas itu ke `inferensi_aktivitas/` bila model dilatih ulang.

Konversi int8 memakai `cv._experimental_disable_per_channel = True`, karena kernel CMSIS-NN pada Chirale_TensorFlowLite hanya mendukung kuantisasi per-tensor.

### Firmware
1. Arduino IDE, board **ESP32 Dev Module** (core esp32 3.x).
2. Library: `Chirale_TensorFlowLite` 2.0.0, `Adafruit SH110X`, `Adafruit GFX Library`, `PubSubClient` 2.8.
3. Salin `inferensi_aktivitas/kredensial_contoh.h` menjadi `kredensial.h`, lalu isi SSID, password WiFi (2,4 GHz), dan access token device. Tanpa `kredensial.h`, program tetap berjalan tanpa WiFi/MQTT.
4. Upload, lalu buka Serial Monitor 115200. Program menjalankan uji mandiri model saat mulai (`# UJI MANDIRI OK`).

### Tombol BOOT
- Klik: ganti label (diam / jalan / lari).
- Tahan 1,5 s: hitung mundur 10 s, lalu mulai merekam log ke microSD (`/UJI_xxx_<label>.csv`). Tahan lagi untuk berhenti.
- Saat merekam, setiap klik menandai segmen berikutnya pada skenario DIAM → JALAN → LARI → JALAN → DIAM.

## Platform IoT
- MQTT TLS `iot.reslab-csub.cloud:8883`, username = password = access token device.
- Telemetri ke `iot/<token>/telemetry`: `{"aktivitas":0|1|2,"confidence":..,"infer_us":..}`, dikirim saat aktivitas berubah dan sebagai heartbeat tiap 10 s. Status `online`/`offline` (Last Will) ke `iot/<token>/status`.
- Variabel `aktivitas` bertipe Categories (`diam`, `jalan`, `lari`).
- Tiga rule ECA (`aktivitas` = diam / jalan / lari) dengan aksi Send Telegram message dan Raise alarm.
