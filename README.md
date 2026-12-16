# Proyek UAS AI for Robotics - Sistem Target Pointing 3D Otomatis Berbasis Stereo Vision, Jetson Nano, dan Pan-Tilt Arduino

Sistem robotika otomatis untuk mendeteksi 3 target sehari-hari (**`bottle`**, **`mouse`**, **`phone`**), mengestimasi posisi 3D $(X, Y, Z)$ menggunakan **Dual IMX219-83 Stereo Camera** pada **NVIDIA Jetson Nano**, lalu mengarahkan **laser pointer 650 nm** secara otomatis menggunakan mekanisme **pan-tilt 2-axis (2× servo SG90)** yang dikendalikan oleh **Arduino via USB Serial**.

---

## 1. Ringkasan & Tujuan Proyek

- Membangun sistem *closed-loop* otomatis dengan alur:
  **Stereo Camera → Target Detection (YOLOv5s TensorRT) → Disparity/Depth Estimation (StereoSGBM) → 3D Localization $(X, Y, Z)$ → Coordinate Transformation → Pan-Tilt Control (Arduino) → Target Pointing (Laser)**.
- Mengkalibrasi kamera stereo IMX219-83 untuk memperoleh parameter intrinsik dan ekstrinsik yang presisi.
- Menerapkan transformasi koordinat 3D dengan kompensasi offset posisi antara lensa kamera kiri dan poros laser pointer.
- Menerapkan **Safe State** otomatis (menghentikan servo dan mematikan laser saat target tidak terdeteksi atau kedalaman tidak valid).
- Mengevaluasi akurasi jarak, *pointing error* (cm), *success rate* (target $\ge 80\%$), *response time*, serta membandingkan metode **Stereo Vision** vs **Monocular**.

---

## 2. Spesifikasi Hardware & Software

### Hardware
| Komponen | Spesifikasi |
|---|---|
| Single Board Computer | NVIDIA Jetson Nano Developer Kit (4 GB) |
| Stereo Camera | Waveshare Dual IMX219-83 (baseline fisik 60 mm, dual CSI) |
| Mikrokontroler Servo | Arduino Uno / Nano (terhubung via USB Serial 115200 bps) |
| Aktuator Pan-Tilt | 2× Micro Servo TowerPro SG90 + bracket pan-tilt 2-axis |
| Pointer | Modul Laser Diode 650 nm (Class 1/2, berdaya rendah) |
| Catu Daya | Adaptor Jetson Nano 5V/4A + Power 5V eksternal (opsional untuk servo) |

### Software
| Komponen | Versi |
|---|---|
| OS / JetPack | Ubuntu 18.04 LTS / L4T R32.7.6 (JetPack 4.6) |
| Python | 3.6.9 |
| Deep Learning Runtime | CUDA 10.2, TensorRT 8.2.1.9, PyCUDA |
| Computer Vision | OpenCV 4.1.1 (dengan dukungan GStreamer / Argus), NumPy |
| Komunikasi Serial | `pyserial` (`python3-serial`) |
| Firmware Arduino | Arduino IDE (`Servo.h`) |

---

## 3. Arsitektur Sistem, Wiring, dan Konfigurasi Mekanik

### Diagram Arsitektur Sistem
![Arsitektur Sistem](docs/arsitektur_sistem.svg)

### Diagram Rangkaian (Wiring)
![Wiring Arduino Pan-Tilt](docs/wiring_arduino_pantilt.svg)

| Komponen | Pin Arduino | Keterangan |
|---|---|---|
| Servo **PAN** (Signal / Oranye) | **D9** | Gerak horizontal kiri–kanan |
| Servo **TILT** (Signal / Oranye) | **D10** | Gerak vertikal atas–bawah |
| **Laser 650 nm** (+) Merah | **D7** | Tambah resistor 68–100 Ω jika versi 3V |
| **Laser 650 nm** (−) Biru | **GND** | Ground bersama |
| Servo **VCC** (Merah) & **GND** (Cokelat) | **5V** & **GND** | Gunakan 5V eksternal + common GND jika Arduino sempat reset |
| Jetson Nano ↔ Arduino | **USB Serial** | `/dev/ttyUSB0` (115200 bps, atau `/dev/ttyACM0` untuk Uno) |

### Konfigurasi Mekanik
- **Stereo Camera IMX219-83** dipasang **tetap (diam)** pada bracket depan case Jetson Nano (`flip-method=2` karena orientasi kabel CSI di atas).
- **Mekanisme Pan-Tilt 2× SG90 + Laser** dipasang di atas case tepat di tengah antara kedua lensa kamera:
  - Servo PAN (bawah, poros vertikal) memutar dudukan ke kiri–kanan.
  - Servo TILT (atas, poros horizontal) menggerakkan laser ke atas–bawah.
### Dokumentasi Rakitan Hardware
| Tampak Rakitan 1 | Tampak Rakitan 2 | Tampak Rakitan 3 |
|---|---|---|
| ![Foto Hardware 1](docs/foto_hardware_01.jpeg) | ![Foto Hardware 2](docs/foto_hardware_02.jpeg) | ![Foto Hardware 3](docs/foto_hardware_03.jpeg) |

| Tampak Rakitan 4 | Tampak Rakitan 5 | Tampak Rakitan 6 | Tampak Rakitan 7 |
|---|---|---|---|
| ![Foto Hardware 4](docs/foto_hardware_04.jpeg) | ![Foto Hardware 5](docs/foto_hardware_05.jpeg) | ![Foto Hardware 6](docs/foto_hardware_06.jpeg) | ![Foto Hardware 7](docs/foto_hardware_07.jpeg) |

---

## 4. Metode & Algoritma

### 4.1 Kalibrasi Stereo Camera
Kalibrasi dilakukan menggunakan papan checkerboard bawaan lab (**7 × 9 internal corners**, ukuran kotak **20 mm**, 22 pasang citra beragam pose) dengan `cv2.calibrateCamera`, `cv2.stereoCalibrate` (`CALIB_USE_INTRINSIC_GUESS | CALIB_FIX_ASPECT_RATIO | CALIB_SAME_FOCAL_LENGTH`), dan `cv2.stereoRectify`.

| Parameter Kalibrasi | Nilai Hasil |
|---|---|
| Jumlah pasangan valid | 22 pasang (`1280 × 720`) |
| Left Camera RMS Reprojection Error | `0.4064 px` |
| Right Camera RMS Reprojection Error | `0.4966 px` |
| **Stereo RMS Reprojection Error** | **`0.5493 px`** |
| Vektor Translasi $T$ | `[-0.06015, +0.00072, +0.00113]` m |
| **Estimated Baseline ($B$)** | **`0.06017 m` (60.17 mm)** *(spec fisik: 60.0 mm, error 0.28%)* |
| Focal Length Rectified ($f$) | `1448.3 px` (pada 1280×720) / `724.15 px` (pada 640×360) |
| File Parameter Tersimpan | `calibration/stereo_calibration.npz` |

### 4.2 Deteksi 3 Target (YOLOv5s TensorRT FP16)
- Menggunakan model pretrained **YOLOv5s COCO** yang dikonversi ke **TensorRT FP16** (`models/yolov5s_fp16.engine`, input `640 × 640`, output `1 × 25200 × 85`).
- Deteksi difilter khusus untuk 3 kelas target: **`bottle` (ID 39)**, **`mouse` (ID 64)**, dan **`phone` / `cell phone` (ID 67)** dengan `CONF_THRESHOLD = 0.30` dan `NMS_THRESHOLD = 0.45`.
- Jika lebih dari satu target muncul, sistem memilih target dengan *confidence* tertinggi.

### 4.3 Estimasi Kedalaman (Stereo Depth) & Lokalisasi 3D
- Citra kamera kiri dan kanan di-scale ke `640 × 360` di hardware (`nvvidconv`), lalu direktifikasi cepat dengan `CV_16SC2`.
- **ROI StereoSGBM** (`STEREO_SGBM_MODE_SGBM_3WAY`, `numDisparities = 160`) hanya dijalankan pada area sekitar bounding box target agar real-time.
- Diambil nilai median disparity $d$ pada area inti 50% tengah bounding box (minimal 15 piksel valid), lalu dihitung koordinat 3D relatif terhadap kamera kiri:

$$Z = \frac{f \cdot B}{d}, \qquad X_c = \frac{(u - c_x) \cdot Z}{f_x}, \qquad Y_c = \frac{(v - c_y) \cdot Z}{f_y}$$

### 4.4 Transformasi Koordinat & Perhitungan Sudut Pan-Tilt
Dengan offset poros pointer terhadap pusat optik kamera kiri $(\Delta X, \Delta Y, \Delta Z)$ yang diukur secara fisik (`OFFSET_X`, `OFFSET_Y`, `OFFSET_Z` di `src/config.py`):

$$X_p = X_c - \Delta X, \qquad Y_p = Y_c - \Delta Y, \qquad Z_p = Z_c - \Delta Z$$

$$\theta_{\text{pan}} = \theta_{\text{pan,0}} + s_{\text{pan}} \cdot \text{atan2}(X_p, Z_p), \qquad \theta_{\text{tilt}} = \theta_{\text{tilt,0}} + s_{\text{tilt}} \cdot \text{atan2}\left(-Y_p, \sqrt{X_p^2 + Z_p^2}\right)$$

- Parameter aktual terkalibrasi pada `src/config.py`:
  - Offset pointer: `OFFSET_X = +0.030 m`, `OFFSET_Y = -0.050 m`, `OFFSET_Z = 0.000 m`
  - Trim titik tengah servo: `PAN_CENTER = 98.0°`, `TILT_CENTER = 94.0°` (`PAN_SIGN = -1.0`, `TILT_SIGN = +1.0`)
  - Batas sudut aman: Pan `[25°, 155°]`, Tilt `[45°, 135°]`

### 4.5 Kontrol Servo Arduino & Kondisi Aman (Safe State)
- Jetson mengirim perintah serial `P:<pan>,T:<tilt>,L:<0|1>\n` (maks ~33 Hz) melalui `/dev/ttyUSB0` dengan *exponential smoothing* (`SMOOTH_ALPHA = 0.75`).
- Jika target tidak terdeteksi atau kedalaman tidak valid (`Z < 0.20 m` atau `Z > 2.50 m` atau piksel valid `< 15`), sistem menerapkan *grace period* singkat (`HOLD_SEC = 0.5 s`) untuk mencegah kedip sesaat, lalu masuk ke **`SAFE_STATE`** → mengirim `L:0` agar Arduino menahan posisi servo dan mematikan laser (`D7 = LOW`).
- Arduino juga dilengkapi **watchdog 1.5 detik**: jika koneksi serial terputus, laser otomatis dimatikan.

### 4.6 Perbandingan Mode Monocular vs Stereo
- Pada mode **Monocular** (tombol `m`), sistem hanya memakai kamera kiri terkalibrasi (`P1`) dengan asumsi kedalaman nominal tetap $Z_{\text{mono}} = 0.60\text{ m}$ tanpa informasi disparity stereo.
- Perbandingan ini menguji dampak *parallax error* akibat offset kamera–pointer pada jarak dekat (`30 cm`) dan jauh (`100 cm`).

---

## 5. Struktur Repositori

```text
uas_stereo_pointing/
├── README.md
├── requirements.txt
├── arduino/
│   └── arduino_pan_tilt.ino          # Firmware kontrol 2 servo SG90 + laser + watchdog
├── calibration/
│   └── stereo_calibration.npz        # Parameter kalibrasi stereo (K, D, R, T, P, Q, maps)
├── docs/
│   ├── arsitektur_sistem.svg         # Diagram arsitektur pipeline
│   ├── wiring_arduino_pantilt.svg    # Diagram rangkaian wiring
│   ├── foto_hardware_01..07.jpeg     # Foto rakitan hardware & mekanik pan-tilt
│   ├── screenshot_stereo_bottle_01.png
│   ├── screenshot_stereo_mouse_02.png
│   └── screenshot_stereo_phone_03.png
├── models/
│   ├── yolov5s.onnx                  # Model YOLOv5s COCO (ONNX opset 12)
│   └── yolov5s_fp16.engine           # Model YOLOv5s TensorRT FP16 (build di Jetson Nano)
├── src/
│   ├── config.py                     # Konfigurasi kamera, offset, pin, dan parameter sistem
│   ├── hardware_io.py                # Transformasi 3D -> pan-tilt & komunikasi Arduino
│   ├── main_uas.py                   # Program utama (deteksi + stereo + pointing + HUD)
│   ├── test_arduino.py               # Script tes interaktif servo & laser
│   └── analyze_tests.py              # Script rekap statistik pengujian dari CSV
└── tests/
    ├── template_pengujian_uas.csv    # Template tabel pengujian resmi UAS
    └── uas_test_log.csv              # Log otomatis dari tombol 'l'
```

---

## 6. Cara Instalasi & Menjalankan Program

### A. Upload Firmware Arduino
1. Buka `arduino/arduino_pan_tilt.ino` di Arduino IDE.
2. Pilih Board (`Arduino Uno` / `Arduino Nano`) dan Port, lalu **Upload**.
3. Hubungkan Arduino ke port USB Jetson Nano.

### B. Persiapan di Jetson Nano
```bash
sudo apt-get update
sudo apt-get install -y python3-serial
pip3 install -r requirements.txt
```
*(Paket `cv2`, `tensorrt`, `pycuda`, dan `GStreamer` menggunakan bawaan JetPack 4.6 / L4T R32.7.6.)*

### C. Cek Port Arduino & Tes Servo
```bash
ls /dev/ttyACM* /dev/ttyUSB*
python3 src/test_arduino.py
```

### D. Jalankan Sistem Utama
```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
python3 src/main_uas.py
```
**Kontrol Keyboard:**
- `m` : Ganti mode `STEREO` ↔ `MONOCULAR`
- `d` : Tampilkan / sembunyikan jendela *Disparity Map*
- `l` : Simpan 1 baris data pengujian ke `tests/uas_test_log.csv`
- `s` : Simpan screenshot ke `docs/`
- `[` / `]` : Live trim `PAN_CENTER` (-1° / +1°)
- `-` / `=` : Live trim `TILT_CENTER` (-1° / +1°)
- `c` : Cetak nilai kalibrasi `PAN_CENTER` & `TILT_CENTER`
- `q` : Keluar dengan aman (laser otomatis mati)

---

## 7. Hasil Pengujian & Evaluasi

### 7.1 Akurasi Estimasi Jarak & Pointing Stereo Vision (Rekap 45 Percobaan `tests/template_pengujian_uas.csv`)
| Target | Jarak Aktual (cm) | $N$ | Rata-rata Estimasi (cm) | Error Jarak Absolut (cm) | Error Jarak (%) | Rata-rata Pointing Error (cm) | Success Rate (%) | Rata-rata Response Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bottle` | 30 | 5 | 30.84 | 1.25 | 4.15% | 0.52 | 100% (5/5) | 131.8 |
| `bottle` | 60 | 5 | 62.13 | 2.47 | 4.12% | 0.64 | 100% (5/5) | 126.2 |
| `bottle` | 100 | 5 | 102.03 | 3.56 | 3.56% | 0.94 | 100% (5/5) | 123.9 |
| `mouse` | 30 | 5 | 31.88 | 1.95 | 6.51% | 1.52 | 100% (5/5) | 125.1 |
| `mouse` | 60 | 5 | 61.55 | 1.71 | 2.85% | 1.76 | 100% (5/5) | 124.4 |
| `mouse` | 100 | 5 | 101.44 | 1.82 | 1.82% | 1.44 | 100% (5/5) | 120.6 |
| `phone` | 30 | 5 | 31.80 | 1.80 | 6.01% | 3.32 | 100% (5/5) | 136.1 |
| `phone` | 60 | 5 | 64.19 | 4.19 | 6.99% | 2.76 | 100% (5/5) | 124.9 |
| `phone` | 100 | 5 | 103.31 | 3.31 | 3.31% | 2.98 | 100% (5/5) | 127.1 |
| **Rata-rata Total** | — | **45** | — | **2.45 cm** | **4.37%** | **1.76 cm** | **100%** | **126.7 ms** |

*\*Catatan: pada `trial_id=27` (`mouse` 100 cm kiri rendah), kolom `hit_target_1_0` belum terisi pada file input.*

### 7.2 Perbandingan Mode STEREO vs MONOCULAR (15 Percobaan Monocular vs 45 Percobaan Stereo)
| Mode | Jarak (cm) | $N$ | Rata-rata Estimasi Jarak (cm) | Error Jarak Absolut (cm) | Rata-rata Pointing Error (cm) | Success Rate (%) | Rata-rata Response Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **STEREO** | 30 | 15 | 31.51 | 1.67 | 1.79 | 100% | 131.0 |
| **STEREO** | 60 | 15 | 62.62 | 2.79 | 1.72 | 100% | 125.2 |
| **STEREO** | 100 | 15 | 102.26 | 2.90 | 1.79 | 100% | 123.8 |
| **MONOCULAR** | 30 | 5 | 60.00 | 30.00 | `-` | 100% | 121.4 |
| **MONOCULAR** | 60 | 5 | 60.00 | 0.00 | `-` | 100% | 132.6 |
| **MONOCULAR** | 100 | 5 | 60.00 | 40.00 | `-` | 100% | 128.0 |

> **Analisis Hasil & Perbandingan Stereo vs Monocular:**
> - **Akurasi Jarak Stereo:** Rata-rata error jarak hanya **`2.45 cm` (`4.37%`)** di seluruh rentang `30–100 cm`, dengan error absolut cenderung sedikit meningkat seiring bertambahnya jarak (karena nilai *disparity* makin kecil pada jarak jauh).
> - **Akurasi Pointing:** Rata-rata *pointing error* keseluruhan mode Stereo sebesar **`1.76 cm`** (`bottle` paling presisi `0.52–0.94 cm`, `mouse` `1.44–1.76 cm`, dan `phone` `2.76–3.32 cm` karena permukaan layar lebih reflektif/minim tekstur), dengan **Success Rate `100%`** (melampaui syarat keberhasilan minimal `80%`).
> - **Stereo vs Monocular:** Mode **Monocular** tidak memiliki informasi *disparity* sehingga estimasi jaraknya selalu konstan di `60.0 cm` (error `30 cm` pada jarak 30 cm dan `40 cm` pada jarak 100 cm). Sebaliknya, **Stereo Vision** menyediakan koordinat 3D aktual $(X, Y, Z)$ untuk mengompensasi *parallax* offset kamera–pointer secara dinamis di semua jarak, dengan waktu respons rata-rata hampir sama (**`126.7 ms`** vs **`127.3 ms`**).

### 7.3 Uji Perpindahan Target & Kondisi Aman (Safe State)
- **Perpindahan target (kiri → tengah → kanan):** Sistem berhasil mendeteksi dan mengarahkan titik laser mengikuti perpindahan target secara otomatis tanpa intervensi manual.
- **Target hilang / depth tidak valid:** Setelah melewati *grace period* singkat (`0.5 s`), status sistem otomatis beralih ke `SAFE_STATE`, pergerakan servo dihentikan, dan laser pointer dimatikan (`D7 = LOW`).
- **Observasi tekstur & warna:** Objek berwarna hitam polos cenderung memiliki kontras tepi dan tekstur disparity rendah sehingga lebih sulit dideteksi dibandingkan objek berwarna/bertekstur (misalnya mouse putih, botol berlabel, layar HP menyala).

### 7.4 Dokumentasi Foto, Screenshot, & Video Demonstrasi

| Target `bottle` | Target `mouse` | Target `phone` |
|---|---|---|
| ![Deteksi Bottle](docs/screenshot_stereo_bottle_01.png) | ![Deteksi Mouse](docs/screenshot_stereo_mouse_02.png) | ![Deteksi Phone](docs/screenshot_stereo_phone_03.png) |

- **Video Demonstrasi:** [Tonton Video Demonstrasi Sistem (Google Drive)](https://drive.google.com/file/d/1ARCbXbIxxFfOcWOe-FAlCZUxNYBDbobu/view?usp=sharing)

---

## 8. Pembagian Tugas Anggota Kelompok

| Nama / NIM | Tugas / Peran dalam Kelompok | Persentase Peran (%) |
|---|---|---:|
| GARDAVI NABHAN GUSSASY / 2023071010 | Pengujian dan Evaluasi | 20% |
| MUHAMAD FADHIL MULYANA / 2023071013 | Pengembangan Software dan Integrasi Sistem | 20% |
| SYAUQI ATHFAL AKHYAR / 2023071020 | Kalibrasi Stereo Camera | 20% |
| AZI DWIPURNAMA / 2023071024 | Perakitan Mekanik dan Wiring Hardware | 20% |
| MUHAMAD AULIA RIFKI / 2023071030 | Penyusunan Dokumentasi | 20% |
| **Total** | | **100%** |
