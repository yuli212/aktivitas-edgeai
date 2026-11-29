// Tahap 7–8 — Deploy Model & Make Inferences: DIAM / JALAN / LARI di ESP32 (LiteRT for Microcontrollers)
// Library: Chirale_TensorFlowLite, Adafruit SH110X, PubSubClient (Library Manager). Board: ESP32 Dev Module.
// Core 1 (loop): sampling 50 Hz -> fitur -> model -> OLED/LED/log.  Core 0 (tugasMqtt): WiFi + MQTT TLS.
// Tombol BOOT (seperti ambil_data.ino): klik = ganti label, tahan 1,5 s = mulai / berhenti merekam
// ke microSD /UJI_001_diam.csv, ... Saat merekam, klik = segmen berikutnya DIAM-JALAN-LARI-JALAN-DIAM.
#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>
#include <PubSubClient.h>
#include <SD.h>
#include <SPI.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <Wire.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_aktivitas.h" // hasil Tahap 6 (notebook)
#include "fitur_aktivitas.h" // ekstraksi fitur, sama dengan notebook
#if __has_include("kredensial.h")
#include "kredensial.h" // WIFI_SSID, WIFI_PASS, IOT_TOKEN (tidak dikumpulkan)
#else
#define WIFI_SSID "" // tanpa kredensial.h: program tetap jalan, WiFi/MQTT nonaktif
#define WIFI_PASS ""
#define IOT_TOKEN ""
#endif

#define BTN 0       // tombol BOOT
#define LED 2       // LED biru bawaan: menyala saat JALAN/LARI
#define SD_CS 5     // microSD: CS=5 SCK=18 MISO=19 MOSI=23 (sama dengan ambil_data.ino)
#define FS_HZ 50    // frekuensi sampling (Hz), sama dengan perekam
#define DURASI_S 0  // lama rekam (detik); 0 = tanpa batas, berhenti dengan tahan BOOT (Tahap 7: 65)
#define JEDA_S 10   // hitung mundur sebelum merekam (detik)
#define MPU 0x68
#define IOT_HOST "iot.reslab-csub.cloud"
#define IOT_PORT 8883          // MQTT over TLS
#define HEARTBEAT_MS 10000UL   // kirim ulang walau aktivitas tetap

// ISRG Root X1 + X2 (Let's Encrypt, letsencrypt.org/certs) untuk memeriksa sertifikat broker
static const char ROOT_CA[] = R"PEM(
-----BEGIN CERTIFICATE-----
MIIFazCCA1OgAwIBAgIRAIIQz7DSQONZRGPgu2OCiwAwDQYJKoZIhvcNAQELBQAw
TzELMAkGA1UEBhMCVVMxKTAnBgNVBAoTIEludGVybmV0IFNlY3VyaXR5IFJlc2Vh
cmNoIEdyb3VwMRUwEwYDVQQDEwxJU1JHIFJvb3QgWDEwHhcNMTUwNjA0MTEwNDM4
WhcNMzUwNjA0MTEwNDM4WjBPMQswCQYDVQQGEwJVUzEpMCcGA1UEChMgSW50ZXJu
ZXQgU2VjdXJpdHkgUmVzZWFyY2ggR3JvdXAxFTATBgNVBAMTDElTUkcgUm9vdCBY
MTCCAiIwDQYJKoZIhvcNAQEBBQADggIPADCCAgoCggIBAK3oJHP0FDfzm54rVygc
h77ct984kIxuPOZXoHj3dcKi/vVqbvYATyjb3miGbESTtrFj/RQSa78f0uoxmyF+
0TM8ukj13Xnfs7j/EvEhmkvBioZxaUpmZmyPfjxwv60pIgbz5MDmgK7iS4+3mX6U
A5/TR5d8mUgjU+g4rk8Kb4Mu0UlXjIB0ttov0DiNewNwIRt18jA8+o+u3dpjq+sW
T8KOEUt+zwvo/7V3LvSye0rgTBIlDHCNAymg4VMk7BPZ7hm/ELNKjD+Jo2FR3qyH
B5T0Y3HsLuJvW5iB4YlcNHlsdu87kGJ55tukmi8mxdAQ4Q7e2RCOFvu396j3x+UC
B5iPNgiV5+I3lg02dZ77DnKxHZu8A/lJBdiB3QW0KtZB6awBdpUKD9jf1b0SHzUv
KBds0pjBqAlkd25HN7rOrFleaJ1/ctaJxQZBKT5ZPt0m9STJEadao0xAH0ahmbWn
OlFuhjuefXKnEgV4We0+UXgVCwOPjdAvBbI+e0ocS3MFEvzG6uBQE3xDk3SzynTn
jh8BCNAw1FtxNrQHusEwMFxIt4I7mKZ9YIqioymCzLq9gwQbooMDQaHWBfEbwrbw
qHyGO0aoSCqI3Haadr8faqU9GY/rOPNk3sgrDQoo//fb4hVC1CLQJ13hef4Y53CI
rU7m2Ys6xt0nUW7/vGT1M0NPAgMBAAGjQjBAMA4GA1UdDwEB/wQEAwIBBjAPBgNV
HRMBAf8EBTADAQH/MB0GA1UdDgQWBBR5tFnme7bl5AFzgAiIyBpY9umbbjANBgkq
hkiG9w0BAQsFAAOCAgEAVR9YqbyyqFDQDLHYGmkgJykIrGF1XIpu+ILlaS/V9lZL
ubhzEFnTIZd+50xx+7LSYK05qAvqFyFWhfFQDlnrzuBZ6brJFe+GnY+EgPbk6ZGQ
3BebYhtF8GaV0nxvwuo77x/Py9auJ/GpsMiu/X1+mvoiBOv/2X/qkSsisRcOj/KK
NFtY2PwByVS5uCbMiogziUwthDyC3+6WVwW6LLv3xLfHTjuCvjHIInNzktHCgKQ5
ORAzI4JMPJ+GslWYHb4phowim57iaztXOoJwTdwJx4nLCgdNbOhdjsnvzqvHu7Ur
TkXWStAmzOVyyghqpZXjFaH3pO3JLF+l+/+sKAIuvtd7u+Nxe5AW0wdeRlN8NwdC
jNPElpzVmbUq4JUagEiuTDkHzsxHpFKVK7q4+63SM1N95R1NbdWhscdCb+ZAJzVc
oyi3B43njTOQ5yOf+1CceWxG1bQVs5ZufpsMljq4Ui0/1lvh+wjChP4kqKOJ2qxq
4RgqsahDYVvTH9w7jXbyLeiNdd8XM2w9U/t7y0Ff/9yi0GE44Za4rF2LN9d11TPA
mRGunUHBcnWEvgJBQl9nJEiU0Zsnvgc/ubhPgXRR4Xq37Z0j4r7g1SgEEzwxA57d
emyPxgcYxn/eR44/KJ4EBs+lVDR3veyJm+kXQ99b21/+jh5Xos1AnX5iItreGCc=
-----END CERTIFICATE-----
-----BEGIN CERTIFICATE-----
MIICGzCCAaGgAwIBAgIQQdKd0XLq7qeAwSxs6S+HUjAKBggqhkjOPQQDAzBPMQsw
CQYDVQQGEwJVUzEpMCcGA1UEChMgSW50ZXJuZXQgU2VjdXJpdHkgUmVzZWFyY2gg
R3JvdXAxFTATBgNVBAMTDElTUkcgUm9vdCBYMjAeFw0yMDA5MDQwMDAwMDBaFw00
MDA5MTcxNjAwMDBaME8xCzAJBgNVBAYTAlVTMSkwJwYDVQQKEyBJbnRlcm5ldCBT
ZWN1cml0eSBSZXNlYXJjaCBHcm91cDEVMBMGA1UEAxMMSVNSRyBSb290IFgyMHYw
EAYHKoZIzj0CAQYFK4EEACIDYgAEzZvVn4CDCuwJSvMWSj5cz3es3mcFDR0HttwW
+1qLFNvicWDEukWVEYmO6gbf9yoWHKS5xcUy4APgHoIYOIvXRdgKam7mAHf7AlF9
ItgKbppbd9/w+kHsOdx1ymgHDB/qo0IwQDAOBgNVHQ8BAf8EBAMCAQYwDwYDVR0T
AQH/BAUwAwEB/zAdBgNVHQ4EFgQUfEKWrt5LSDv6kviejM9ti6lyN5UwCgYIKoZI
zj0EAwMDaAAwZQIwe3lORlCEwkSHRhtFcP9Ymd70/aTSVaYgLXTWNLxBo1BfASdW
tL4ndQavEi51mI38AjEAi/V3bNTIZargCyzuFJ0nN6T5U6VR5CmD1/iQMVtCnwr1
/q4AaOeMSQ+2b1tbFfLn
-----END CERTIFICATE-----
)PEM";

// ----------------------------- LiteRT Micro -----------------------------
constexpr int UKURAN_ARENA = 8 * 1024;
alignas(16) uint8_t arena[UKURAN_ARENA];
tflite::MicroInterpreter *itp;

// ----------------------------- data sensor -----------------------------
int16_t buf[N_WIN][6]; // 128 sampel terakhir (penyangga melingkar)
uint32_t nSampel = 0, gagalBaca = 0;

// ------------------------------ status rekam ------------------------------
const char *LABEL[3] = {"diam", "jalan", "lari"};
const uint8_t SKENARIO[5] = {0, 1, 2, 1, 0}; // uji bersambung: DIAM-JALAN-LARI-JALAN-DIAM
uint8_t label = 0;
int segmen = 0;
enum { SIAP, MUNDUR, REKAM } mode = SIAP;
uint32_t tMulai = 0, tSegmen = 0; // millis saat hitung mundur / rekam / segmen dimulai
int sesi = 0;
bool adaSD = false;
File logSD;                       // terbuka hanya saat merekam
SemaphoreHandle_t kunciLog;       // Serial & microSD dipakai dua core

// ---------------------- hasil terakhir (dibaca core 0) ----------------------
portMUX_TYPE muxHasil = portMUX_INITIALIZER_UNLOCKED;
int kelasAkhir = -1;
float yakinAkhir = 0;
uint32_t inferUs = 0;
volatile bool mqttOK = false;

// ------------------------------- OLED -------------------------------
// I2C tetap 400 kHz setelah display() (bawaan library menurunkannya ke 100 kHz)
Adafruit_SH1106G oled(128, 64, &Wire, -1, 400000, 400000);

void tampil(String atas, String tengah = "", String bawah = "") { // sama dengan ambil_data.ino
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setCursor(0, 0);
  oled.print(atas);
  oled.setTextSize(2);
  oled.setCursor(0, 20);
  oled.print(tengah);
  oled.setTextSize(1);
  oled.setCursor(0, 52);
  oled.print(bawah);
  oled.display();
}

void layar() { // atas = status, tengah = prediksi, bawah = keyakinan + petunjuk tombol
  String mq = mqttOK ? " MQ+" : " MQ-";
  String yakin = kelasAkhir < 0 ? "" : "yakin " + String(yakinAkhir * 100, 0) + "% ";
  String tengah = kelasAkhir < 0 ? "..." : KELAS[kelasAkhir];
  if (mode == SIAP)
    tampil("SIAP " + String(LABEL[label]) + (adaSD ? " SD+" : " SD-") + mq, tengah, yakin + "tahan:rec");
  else if (mode == MUNDUR)
    tampil("Mulai " + String(LABEL[label]) + " dlm " + String(JEDA_S - (millis() - tMulai) / 1000) + " s",
           tengah, "klik = batal");
  else
    tampil("REC" + String(sesi) + " " + LABEL[label] + " " + String((millis() - tSegmen) / 1000) + "s" + mq,
           tengah, yakin + "tahan:stop");
}

// ------------------------------ log (Serial + microSD) ------------------------------
void cetak(const char *fmt, ...) { // tulis ke Serial dan (saat merekam) ke microSD
  char s[200];
  va_list a;
  va_start(a, fmt);
  vsnprintf(s, sizeof(s), fmt, a);
  va_end(a);
  xSemaphoreTake(kunciLog, portMAX_DELAY);
  Serial.print(s);
  if (logSD) {
    logSD.print(s);
    logSD.flush(); // langsung ke kartu agar data aman bila daya dicabut
  }
  xSemaphoreGive(kunciLog);
}

String namaFile(int s, int lbl) { // sama dengan ambil_data.ino
  char n[32];
  snprintf(n, sizeof(n), "/UJI_%03d_%s.csv", s, LABEL[lbl]);
  return String(n);
}
int sesiBerikut() { // nomor sesi pertama yang belum dipakai
  for (int n = 1; n < 1000; n++)
    if (!SD.exists(namaFile(n, 0)) && !SD.exists(namaFile(n, 1)) && !SD.exists(namaFile(n, 2)))
      return n;
  return 999;
}

const char *KOLOM = "ms,kelas,p_diam,p_jalan,p_lari,fitur_us,model_us,oled_us,gagal_baca,mqtt,label\n";

void mulaiRekam() {
  sesi = adaSD ? sesiBerikut() : sesi + 1;
  String nama = namaFile(sesi, label);
  xSemaphoreTake(kunciLog, portMAX_DELAY);
  if (adaSD)
    logSD = SD.open(nama, FILE_WRITE);
  xSemaphoreGive(kunciLog);
  mode = REKAM;
  segmen = label; // diam = segmen 0, jalan = 1, lari = 2 pada SKENARIO
  tMulai = tSegmen = millis();
  cetak("# REKAM sesi %d, label awal %s, file %s\n", sesi, LABEL[label],
        logSD ? nama.c_str() + 1 : "- (hanya Serial)");
  cetak(KOLOM);
}

void berhentiRekam() {
  cetak("# STOP sesi %d, %lu s\n", sesi, (unsigned long)((millis() - tMulai) / 1000));
  xSemaphoreTake(kunciLog, portMAX_DELAY);
  if (logSD)
    logSD.close();
  xSemaphoreGive(kunciLog);
  mode = SIAP;
}

// ------------------------------- tombol -------------------------------
int tombol() { // 0 = tidak ada, 1 = klik, 2 = tahan 1,5 s (sama dengan ambil_data.ino)
  static uint32_t t0 = 0;
  static bool tekan = false, tahan = false;
  bool low = digitalRead(BTN) == LOW;
  if (low && !tekan) {
    tekan = true;
    tahan = false;
    t0 = millis();
  }
  if (low && !tahan && millis() - t0 > 1500) {
    tahan = true;
    return 2;
  }
  if (!low && tekan) {
    tekan = false;
    if (!tahan && millis() - t0 > 40)
      return 1;
  }
  return 0;
}

void berhenti(const char *pesan) { // error fatal: LED kedip cepat
  cetak("#ERR %s\n", pesan);
  tampil("ERROR", "BERHENTI", pesan);
  while (true) {
    digitalWrite(LED, !digitalRead(LED));
    delay(80);
  }
}

// ------------------------------ MPU6050 ------------------------------
// (sama dengan ambil_data.ino)
void mpuTulis(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}
bool mpuBaca(int16_t *v) { // v = ax ay az gx gy gz (nilai mentah)
  Wire.beginTransmission(MPU);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(MPU, 14) != 14)
    return false;
  int16_t r[7];
  for (int i = 0; i < 7; i++) {
    uint8_t hi = Wire.read(),
            lo = Wire.read(); // urutan baca dijamin: byte tinggi dulu
    r[i] = (int16_t)((hi << 8) | lo);
  }
  v[0] = r[0];
  v[1] = r[1];
  v[2] = r[2]; // akselerometer
  v[3] = r[4];
  v[4] = r[5];
  v[5] = r[6]; // gyroscope (r[3] = suhu, dilewati)
  return true;
}

// ------------------------------- model -------------------------------
// x = N_FITUR fitur terpilih (belum di-scaling) -> indeks kelas; prob & keluaran int8 diisi
int klasifikasi(const float *x, float *prob, int8_t *keluar) {
  int8_t *in = itp->input(0)->data.int8;
  for (int j = 0; j < N_FITUR; j++) {
    float z = (x[j] - MU[j]) / SIGMA[j];          // StandardScaler
    long q = lroundf(z / IN_SCALE) + IN_ZERO;     // kuantisasi int8
    in[j] = (int8_t)constrain(q, -128, 127);
  }
  if (itp->Invoke() != kTfLiteOk)
    return -1;
  int8_t *o = itp->output(0)->data.int8;
  int k = 0;
  for (int i = 0; i < 3; i++) {
    keluar[i] = o[i];
    prob[i] = (o[i] - OUT_ZERO) * OUT_SCALE;      // dekuantisasi
    if (o[i] > o[k])
      k = i;
  }
  return k;
}

// Uji mandiri: 3 contoh dari notebook harus menghasilkan kelas yang sama
// (keluaran int8 boleh berbeda ±2 karena cara pembulatan LiteRT Micro sedikit berbeda)
bool ujiMandiri() {
  bool semua = true;
  for (int k = 0; k < 3; k++) {
    float p[3];
    int8_t o[3];
    int c = klasifikasi(UJI_FITUR[k], p, o);
    int harapan = 0, selisih = 0;
    for (int i = 0; i < 3; i++) {
      if (UJI_OUT[k][i] > UJI_OUT[k][harapan])
        harapan = i;
      selisih = max(selisih, abs(o[i] - UJI_OUT[k][i]));
    }
    bool lulus = (c == harapan) && selisih <= 2;
    cetak("# uji mandiri %-5s: keluaran %4d %4d %4d | notebook %4d %4d %4d -> %s\n",
          KELAS[harapan], o[0], o[1], o[2], UJI_OUT[k][0], UJI_OUT[k][1],
          UJI_OUT[k][2], lulus ? "OK" : "GAGAL");
    semua &= lulus;
  }
  return semua;
}

// ------------------------- MQTT (task di core 0) -------------------------
// Payload hanya angka (aturan platform): aktivitas 0 = diam, 1 = jalan, 2 = lari.
// Dikirim saat aktivitas berubah + heartbeat tiap 10 s. Status online/offline lewat Last Will.
WiFiClientSecure tls;
PubSubClient mqtt(tls);

void tugasMqtt(void *) {
  char topikTele[80], topikStatus[80], idKlien[32], json[96];
  snprintf(topikTele, sizeof(topikTele), "iot/%s/telemetry", IOT_TOKEN);
  snprintf(topikStatus, sizeof(topikStatus), "iot/%s/status", IOT_TOKEN);
  snprintf(idKlien, sizeof(idKlien), "esp32-aktivitas-%llx", ESP.getEfuseMac());
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  tls.setCACert(ROOT_CA);
  mqtt.setServer(IOT_HOST, IOT_PORT);
  int terkirim = -1;
  uint32_t tKirim = 0, tInfo = millis();
  bool wifiSebelum = false;
  cetak("# %lu WiFi menyambung...\n", millis());
  for (;;) {
    bool wifi = WiFi.status() == WL_CONNECTED;
    if (wifi != wifiSebelum)
      cetak(wifi ? "# %lu WiFi tersambung, RSSI %d dBm\n" : "# %lu WiFi terputus\n", millis(),
            (int)WiFi.RSSI());
    wifiSebelum = wifi;
    if (!wifi && millis() - tInfo >= 15000) { // 1 = SSID tidak ditemukan, 4/6 = gagal/password salah
      cetak("# %lu WiFi belum tersambung (status %d)\n", millis(), (int)WiFi.status());
      tInfo = millis();
    }
    if (!wifi) {
      mqttOK = false;
      vTaskDelay(pdMS_TO_TICKS(500));
      continue;
    }
    if (!mqtt.connected()) {
      mqttOK = false;
      if (!mqtt.connect(idKlien, IOT_TOKEN, IOT_TOKEN, topikStatus, 1, true, "offline")) {
        cetak("# %lu MQTT gagal (state %d), coba lagi 5 s\n", millis(), mqtt.state());
        vTaskDelay(pdMS_TO_TICKS(5000));
        continue;
      }
      mqtt.publish(topikStatus, "online", true);
      mqttOK = true;
      terkirim = -1; // kirim status terkini segera
      cetak("# %lu MQTT tersambung ke %s:%d\n", millis(), IOT_HOST, IOT_PORT);
    }
    mqtt.loop();

    portENTER_CRITICAL(&muxHasil);
    int k = kelasAkhir;
    float c = yakinAkhir;
    uint32_t us = inferUs;
    portEXIT_CRITICAL(&muxHasil);
    if (k >= 0 && (k != terkirim || millis() - tKirim >= HEARTBEAT_MS)) {
      snprintf(json, sizeof(json), "{\"aktivitas\":%d,\"confidence\":%.1f,\"infer_us\":%lu}", k,
               c * 100, (unsigned long)us);
      if (mqtt.publish(topikTele, json)) {
        if (k != terkirim)
          cetak("# %lu MQTT kirim %s\n", millis(), json); // dicatat hanya saat berubah
        terkirim = k;
        tKirim = millis();
      }
    }
    vTaskDelay(pdMS_TO_TICKS(50));
  }
}

// ---------------------------- setup & loop ----------------------------
void setup() {
  kunciLog = xSemaphoreCreateMutex();
  Serial.begin(115200);
  pinMode(BTN, INPUT_PULLUP);
  pinMode(LED, OUTPUT);
  Wire.begin(21, 22);
  Wire.setClock(400000);
  oled.begin(0x3C, true);
  oled.setTextColor(SH110X_WHITE);
  tampil("Tahap 8: Inferensi", "MEMULAI", "sensor & model...");

  mpuTulis(0x6B, 0x01);
  delay(50);            // bangunkan MPU6050, clock PLL
  mpuTulis(0x1A, 0x03); // filter low-pass ~44 Hz
  mpuTulis(0x1B, 0x08); // gyroscope ±500 °/s
  mpuTulis(0x1C, 0x08); // akselerometer ±4 g
  int16_t cek[6];
  if (!mpuBaca(cek))
    berhenti("MPU6050 tdk terbaca");

  SPI.begin(18, 19, 23, SD_CS);
  adaSD = SD.begin(SD_CS); // tanpa kartu: tetap jalan, rekaman hanya ke Serial
  cetak("\n# microSD: %s\n", adaSD ? "ada" : "tidak ada (rekaman hanya ke Serial)");

  const tflite::Model *model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION)
    berhenti("versi model salah");
  static tflite::MicroMutableOpResolver<2> resolver;
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  static tflite::MicroInterpreter interpreter(model, resolver, arena, UKURAN_ARENA);
  itp = &interpreter;
  if (itp->AllocateTensors() != kTfLiteOk)
    berhenti("AllocateTensors gagal");
  cetak("# model %u byte, %d fitur, arena terpakai %u byte\n", g_model_len, N_FITUR,
        (unsigned)itp->arena_used_bytes());

  if (!ujiMandiri())
    berhenti("uji mandiri gagal");
  cetak("# UJI MANDIRI OK\n");

  if (strlen(IOT_TOKEN) == 0)
    cetak("# IOT_TOKEN kosong di kredensial.h: WiFi/MQTT nonaktif\n");
  else if (strlen(WIFI_SSID) == 0)
    cetak("# WIFI_SSID kosong di kredensial.h: WiFi/MQTT nonaktif\n");
  else
    xTaskCreatePinnedToCore(tugasMqtt, "mqtt", 10240, NULL, 1, NULL, 0); // core 0
  cetak(KOLOM);
  layar();
}

void loop() {
  int t = tombol();
  if (t == 1) { // klik: batal hitung mundur / ganti label / segmen berikutnya
    if (mode == MUNDUR)
      mode = SIAP;
    else if (mode == SIAP)
      label = (label + 1) % 3;
    else {
      segmen = (segmen + 1) % 5;
      label = SKENARIO[segmen];
      tSegmen = millis();
      cetak("# %lu label -> %s\n", millis(), LABEL[label]);
    }
    layar();
  }
  if (t == 2) { // tahan: mulai hitung mundur / berhenti merekam
    if (mode == SIAP) {
      mode = MUNDUR;
      tMulai = millis();
    } else if (mode == REKAM)
      berhentiRekam();
    else
      mode = SIAP;
    layar();
  }
  if (mode == MUNDUR && millis() - tMulai >= JEDA_S * 1000UL) {
    mulaiRekam();
    layar();
  }
  if (mode == REKAM && DURASI_S > 0 && millis() - tMulai >= DURASI_S * 1000UL) {
    berhentiRekam();
    layar();
  }

  static uint32_t jadwal = micros();
  if ((int32_t)(micros() - jadwal) < 0)
    return;                    // belum waktunya sampel berikutnya
  jadwal += 1000000UL / FS_HZ; // 20.000 us
  if (!mpuBaca(buf[nSampel % N_WIN])) {
    gagalBaca++;
    return;
  }
  nSampel++;
  if (nSampel < N_WIN || nSampel % LANGKAH != 0)
    return; // inferensi tiap 64 sampel baru, setelah window pertama penuh

  float f[25], x[N_FITUR], p[3];
  int8_t o[3];
  uint32_t t0 = micros();
  hitungFitur(buf, f);
  for (int j = 0; j < N_FITUR; j++)
    x[j] = f[FITUR_IDX[j]];
  uint32_t t1 = micros();
  int k = klasifikasi(x, p, o);
  uint32_t t2 = micros();

  digitalWrite(LED, k > 0);
  portENTER_CRITICAL(&muxHasil);
  kelasAkhir = k;
  yakinAkhir = k < 0 ? 0 : p[k];
  inferUs = t2 - t0;
  portEXIT_CRITICAL(&muxHasil);
  layar();
  uint32_t t3 = micros();
  cetak("%lu,%s,%.3f,%.3f,%.3f,%lu,%lu,%lu,%lu,%d,%s\n", millis(), k < 0 ? "ERR" : KELAS[k],
        p[0], p[1], p[2], (unsigned long)(t1 - t0), (unsigned long)(t2 - t1),
        (unsigned long)(t3 - t2), (unsigned long)gagalBaca, (int)mqttOK,
        mode == REKAM ? LABEL[label] : "-");
}
