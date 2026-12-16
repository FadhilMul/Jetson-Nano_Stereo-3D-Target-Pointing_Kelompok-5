# Konfigurasi Sistem Proyek UAS AI for Robotics

# --- Kamera & Kalibrasi ---
CAM_W, CAM_H = 1280, 720
CAM_FPS = 30
FLIP_METHOD = 2          # 180 deg (sesuai pemasangan modul IMX219-83)
LEFT_SENSOR_ID = 0
RIGHT_SENSOR_ID = 1
CALIB_PATH = "calibration/stereo_calibration.npz"

# --- Model YOLO TensorRT ---
ENGINE_PATH = "models/yolov5s_fp16.engine"
INPUT_W, INPUT_H = 640, 640
CONF_THRESHOLD = 0.30
NMS_THRESHOLD = 0.45

# 3 Target pilihan dari COCO (class_id: display_name)
TARGET_CLASSES = {
    39: "bottle",
    64: "mouse",
    67: "phone",
}

# --- Stereo Depth ---
DEPTH_SCALE = 0.5        # proses SGBM di 640x360 agar real-time (~50 ms)
NUM_DISP_HALF = 160      # setara 320 px di resolusi penuh (valid mulai ~28 cm)
MIN_VALID_Z = 0.20       # meter
MAX_VALID_Z = 2.50       # meter
MIN_VALID_PIXELS = 15    # minimal piksel depth valid di dalam kotak target

# --- Mode Monocular (untuk perbandingan adil di pengujian UAS) ---
# Tanpa stereo depth, kamera tunggal memakai asumsi jarak referensi 0.60 m (tengah rentang uji)
MONO_ASSUMED_Z = 0.60    # meter

# --- Offset Posisi Pointer Relatif Terhadap Kamera Kiri (meter) ---
# +X: kanan, +Y: bawah, +Z: depan. Ukur pakai penggaris setelah bracket pan-tilt terpasang!
OFFSET_X = 0.030         # misal pointer di tengah antara 2 lensa (3 cm kanan kamera kiri)
OFFSET_Y = -0.050        # misal pointer 5 cm di atas kamera
OFFSET_Z = 0.000         # sejajar bidang lensa

# --- Kontrol Pan-Tilt Servo & Pointer ---
# Mode hardware: "SIM" (simulasi tanpa hardware) | "GPIO_PWM" (Pin 32 & 33) | "PCA9685"
HARDWARE_MODE = "ARDUINO"

PAN_PIN = 32             # Physical pin 32 (PWM0) untuk mode GPIO_PWM
TILT_PIN = 33            # Physical pin 33 (PWM2) untuk mode GPIO_PWM
POINTER_PIN = 11         # Physical pin 11 (GPIO17) untuk laser/LED pointer

PAN_CENTER = 98.0        # derajat tengah servo pan
TILT_CENTER = 94.0       # derajat tengah servo tilt
PAN_SIGN = -1.0          # ubah ke +1.0 jika arah gerak servo pan terbalik
TILT_SIGN = 1.0          # ubah ke -1.0 jika arah gerak servo tilt terbalik
PAN_MIN, PAN_MAX = 25.0, 155.0
TILT_MIN, TILT_MAX = 45.0, 135.0
SMOOTH_ALPHA = 0.75      # smoothing gerak servo (0.1 halus .. 1.0 instan)

# --- Optimasi FPS: proses di 640x360 (kalibrasi 1280x720 di-scale otomatis) ---
PROC_W, PROC_H = 640, 360
NUM_DISP = 160           # di 640x360 -> valid mulai ~27 cm
PRINT_TIMING = True

# --- Konfigurasi Serial Arduino ---
ARDUINO_PORT = "/dev/ttyUSB0"
ARDUINO_BAUD = 115200
