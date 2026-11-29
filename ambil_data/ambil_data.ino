#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>
#include <Preferences.h>
#include <SD.h>
#include <SPI.h>
#include <Wire.h>

#define BTN 0 // tombol BOOT
#define LED 2 // LED biru bawaan
#define SD_CS 5
#define FS_HZ 50     // frekuensi sampling (Hz)
#define DURASI_S 120 // lama rekam per sesi (detik)
#define JEDA_S 10    // hitung mundur (detik)
#define MPU 0x68
#define ACC_LSB 8192.0 // akselerometer ±4 g
#define GYR_LSB 65.5   // gyroscope ±500 °/s

Adafruit_SH1106G oled(128, 64, &Wire, -1);
Preferences pref;

const char *LABEL[3] = {"diam", "jalan", "lari"};
struct Sampel {
  uint16_t t;
  int16_t v[6];
}; // 14 byte per sampel
Sampel buf[DURASI_S * FS_HZ]; // ditampung di RAM selama merekam (84 KB)
uint8_t label = 0;
String subjek = "S01";

// ------------------------------- OLED -------------------------------
void tampil(String atas, String tengah = "", String bawah = "") {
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
void tampilSiap() {
  tampil("SIAP  subjek " + subjek, LABEL[label], "klik:label tahan:rec");
}

void berhenti(String a, String b) { // error fatal: LED kedip cepat
  Serial.println("#ERR " + a + " - " + b);
  tampil(a, "", b);
  while (true) {
    digitalWrite(LED, !digitalRead(LED));
    delay(80);
  }
}

// ------------------------------ MPU6050 ------------------------------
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

// ------------------------------- tombol -------------------------------
int tombol() { // 0 = tidak ada, 1 = klik, 2 = tahan 1,5 s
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

// ----------------------------- microSD -----------------------------
String namaFile(int sesi, int lbl) {
  char s[32];
  snprintf(s, sizeof(s), "/%s_%03d_%s.csv", subjek.c_str(), sesi, LABEL[lbl]);
  return String(s);
}
int sesiBerikut() { // nomor sesi pertama yang belum dipakai subjek ini
  for (int n = 1; n < 1000; n++)
    if (!SD.exists(namaFile(n, 0)) && !SD.exists(namaFile(n, 1)) &&
        !SD.exists(namaFile(n, 2)))
      return n;
  return 999;
}
bool simpanCSV(int sesi, uint32_t n) {
  File f = SD.open(namaFile(sesi, label), FILE_WRITE);
  if (!f)
    return false;
  f.println("subjek,sesi,timestamp_ms,ax,ay,az,gx,gy,gz,label");
  uint32_t tambahan = 0; // t disimpan 16 bit -> sambung saat lewat 65,5 s
  char baris[100];
  for (uint32_t i = 0; i < n; i++) {
    if (i > 0 && buf[i].t < buf[i - 1].t)
      tambahan += 65536;
    int16_t *v = buf[i].v;
    snprintf(baris, sizeof(baris), "%s,%d,%lu,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%s",
             subjek.c_str(), sesi, (unsigned long)(tambahan + buf[i].t),
             v[0] / ACC_LSB, v[1] / ACC_LSB, v[2] / ACC_LSB, v[3] / GYR_LSB,
             v[4] / GYR_LSB, v[5] / GYR_LSB, LABEL[label]);
    f.println(baris);
  }
  f.close();
  return true;
}

// ----------------------------- merekam -----------------------------
uint32_t rekam(uint32_t &clip) {
  const uint32_t PERIODE = 1000000UL / FS_HZ; // 20.000 us
  const uint32_t MAKS = DURASI_S * FS_HZ;
  uint32_t n = 0, t0 = micros(), jadwal = t0;
  clip = 0;
  while (n < MAKS) {
    if (tombol() == 2)
      break; // tahan BOOT = berhenti lebih awal
    if ((int32_t)(micros() - jadwal) < 0)
      continue; // belum waktunya sampel berikutnya
    jadwal += PERIODE;
    if (!mpuBaca(buf[n].v))
      continue;
    buf[n].t = (micros() - t0) / 1000;
    if (abs(buf[n].v[0]) > 32700 || abs(buf[n].v[1]) > 32700 ||
        abs(buf[n].v[2]) > 32700)
      clip++;
    digitalWrite(LED, (n / (FS_HZ / 2)) % 2); // LED kedip 1 Hz = sedang merekam
    n++;
  }
  digitalWrite(LED, LOW);
  return n;
}

bool hitungMundur() { // return false jika dibatalkan (klik)
  for (int s = JEDA_S; s > 0; s--) {
    tampil("Mulai " + String(LABEL[label]) + " dalam", String(s),
           "klik = batal");
    uint32_t t1 = millis();
    while (millis() - t1 < 1000) {
      digitalWrite(LED,
                   (millis() / 100) % 2); // LED kedip cepat = hitung mundur
      if (tombol() == 1) {
        digitalWrite(LED, LOW);
        return false;
      }
    }
  }
  return true;
}

// ---------------------------- setup & loop ----------------------------
void setup() {
  Serial.begin(115200);
  pinMode(BTN, INPUT_PULLUP);
  pinMode(LED, OUTPUT);
  Wire.begin(21, 22);
  Wire.setClock(400000);
  oled.begin(0x3C, true);
  oled.setTextColor(SH110X_WHITE);

  pref.begin("logger");
  subjek = pref.getString("subjek", "S01");
  label = pref.getUChar("label", 0) % 3;

  mpuTulis(0x6B, 0x01);
  delay(50);            // bangunkan MPU6050, clock PLL
  mpuTulis(0x1A, 0x03); // filter low-pass ~44 Hz
  mpuTulis(0x1B, 0x08); // gyroscope ±500 °/s
  mpuTulis(0x1C, 0x08); // akselerometer ±4 g
  int16_t cek[6];
  if (!mpuBaca(cek))
    berhenti("MPU6050 ERROR", "cek SDA21 SCL22");

  SPI.begin(18, 19, 23, SD_CS);
  if (!SD.begin(SD_CS))
    berhenti("SD CARD ERROR", "cek kabel & kartu");

  Serial.println("Siap. Subjek = " + subjek +
                 ". Ketik kode subjek baru (mis. S02) untuk mengganti.");
  tampilSiap();
}

void loop() {
  if (Serial.available()) { // ganti subjek lewat Serial Monitor
    String s = Serial.readStringUntil('\n');
    s.trim();
    if (s.length() > 0 && s.length() < 8) {
      subjek = s;
      pref.putString("subjek", subjek);
      Serial.println("subjek = " + subjek);
      tampilSiap();
    }
  }

  int t = tombol();
  if (t == 1) { // klik: ganti label
    label = (label + 1) % 3;
    pref.putUChar("label", label);
    tampilSiap();
  }
  if (t != 2)
    return; // tahan: mulai sesi rekam

  int sesi = sesiBerikut();
  if (!hitungMundur()) {
    tampilSiap();
    return;
  }

  tampil("MEREKAM sesi " + String(sesi), LABEL[label], "tahan = stop");
  uint32_t clip;
  uint32_t n = rekam(clip);

  tampil("Menyimpan...");
  bool ok = n > 0 && simpanCSV(sesi, n);
  Serial.printf("%s %s sesi %d: %lu sampel, clip %lu\n",
                ok ? "TERSIMPAN" : "GAGAL", LABEL[label], sesi,
                (unsigned long)n, (unsigned long)clip);
  tampil(ok ? String("TERSIMPAN sesi ") + sesi : String("GAGAL MENYIMPAN"),
         String(n / FS_HZ) + " detik", "clip: " + String(clip));
  digitalWrite(LED, ok); // LED menyala 4 s = tersimpan
  delay(4000);
  digitalWrite(LED, LOW);
  tampilSiap();
}