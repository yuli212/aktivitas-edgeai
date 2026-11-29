// Ekstraksi 25 fitur, sama dengan fungsi fitur() di notebook (Tahap 2, langkah 4).
// Urutan: [ax, ay, az, |a|, |g|] x [mean, std, min, max, rms]  ->  indeks = 5*sinyal + statistik
#pragma once
#include <math.h>
#include <stdint.h>

const int N_WIN = 128;         // panjang window (2,56 s)
const int LANGKAH = 64;        // inferensi tiap 64 sampel baru (1,28 s)
const float ACC_LSB = 8192.0f; // akselerometer ±4 g
const float GYR_LSB = 65.5f;   // gyroscope ±500 °/s

// b = N_WIN sampel mentah (ax ay az gx gy gz). Urutan sampel tidak berpengaruh.
void hitungFitur(const int16_t b[][6], float *f) {
  static float s[5][N_WIN];
  for (int i = 0; i < N_WIN; i++) {
    float ax = b[i][0] / ACC_LSB, ay = b[i][1] / ACC_LSB, az = b[i][2] / ACC_LSB;
    float gx = b[i][3] / GYR_LSB, gy = b[i][4] / GYR_LSB, gz = b[i][5] / GYR_LSB;
    s[0][i] = ax;
    s[1][i] = ay;
    s[2][i] = az;
    s[3][i] = sqrtf(ax * ax + ay * ay + az * az); // |a| (g)
    s[4][i] = sqrtf(gx * gx + gy * gy + gz * gz); // |g| (°/s)
  }
  for (int k = 0; k < 5; k++) {
    float jml = 0, jml2 = 0, mn = s[k][0], mx = s[k][0];
    for (int i = 0; i < N_WIN; i++) {
      float v = s[k][i];
      jml += v;
      jml2 += v * v;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    float mean = jml / N_WIN, var = 0;
    for (int i = 0; i < N_WIN; i++) {
      float d = s[k][i] - mean;
      var += d * d;
    }
    f[5 * k + 0] = mean;
    f[5 * k + 1] = sqrtf(var / N_WIN); // std populasi, sama dengan np.std
    f[5 * k + 2] = mn;
    f[5 * k + 3] = mx;
    f[5 * k + 4] = sqrtf(jml2 / N_WIN); // rms
  }
}
