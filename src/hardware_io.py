import math
import time
import config as cfg


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def compute_pan_tilt(xc, yc, zc):
    """Transformasi koordinat 3D kamera kiri (m) -> koordinat pointer -> sudut pan & tilt (deg)."""
    xp = xc - cfg.OFFSET_X
    yp = yc - cfg.OFFSET_Y
    zp = max(0.05, zc - cfg.OFFSET_Z)

    pan_rad = math.atan2(xp, zp)
    horiz_dist = math.sqrt(xp * xp + zp * zp)
    tilt_rad = math.atan2(-yp, horiz_dist)  # -yp karena +Y kamera mengarah ke bawah

    pan_deg = cfg.PAN_CENTER + cfg.PAN_SIGN * math.degrees(pan_rad)
    tilt_deg = cfg.TILT_CENTER + cfg.TILT_SIGN * math.degrees(tilt_rad)

    pan_deg = clamp(pan_deg, cfg.PAN_MIN, cfg.PAN_MAX)
    tilt_deg = clamp(tilt_deg, cfg.TILT_MIN, cfg.TILT_MAX)
    return pan_deg, tilt_deg, (xp, yp, zp)


class PanTiltHardware:
    """Abstraksi kontrol servo pan-tilt & pointer (SIM / ARDUINO / GPIO_PWM / PCA9685)."""

    def __init__(self, mode=None):
        self.mode = mode or cfg.HARDWARE_MODE
        self.pan = cfg.PAN_CENTER
        self.tilt = cfg.TILT_CENTER
        self.pointer_on = False
        self._gpio = None
        self._pwm_pan = None
        self._pwm_tilt = None
        self._kit = None
        self._ser = None
        self._last_cmd = None
        self._last_send = 0.0

        if self.mode == "ARDUINO":
            import serial
            self._ser = serial.Serial(cfg.ARDUINO_PORT, cfg.ARDUINO_BAUD, timeout=0.1)
            time.sleep(2.0)  # tunggu Arduino selesai reset
            self._send_arduino(force=True)
        elif self.mode == "GPIO_PWM":
            import Jetson.GPIO as GPIO
            self._gpio = GPIO
            GPIO.setmode(GPIO.BOARD)
            GPIO.setwarnings(False)
            GPIO.setup(cfg.PAN_PIN, GPIO.OUT)
            GPIO.setup(cfg.TILT_PIN, GPIO.OUT)
            GPIO.setup(cfg.POINTER_PIN, GPIO.OUT, initial=GPIO.LOW)
            self._pwm_pan = GPIO.PWM(cfg.PAN_PIN, 50)
            self._pwm_tilt = GPIO.PWM(cfg.TILT_PIN, 50)
            self._pwm_pan.start(self._angle_to_duty(self.pan))
            self._pwm_tilt.start(self._angle_to_duty(self.tilt))
        elif self.mode == "PCA9685":
            from adafruit_servokit import ServoKit
            import Jetson.GPIO as GPIO
            self._kit = ServoKit(channels=16)
            self._gpio = GPIO
            GPIO.setmode(GPIO.BOARD)
            GPIO.setwarnings(False)
            GPIO.setup(cfg.POINTER_PIN, GPIO.OUT, initial=GPIO.LOW)
            self._kit.servo[0].angle = self.pan
            self._kit.servo[1].angle = self.tilt

    @staticmethod
    def _angle_to_duty(angle):
        return 2.5 + (clamp(angle, 0.0, 180.0) / 180.0) * 10.0

    def _send_arduino(self, force=False):
        if self._ser is None:
            return
        now = time.time()
        cmd = f"P:{int(round(self.pan))},T:{int(round(self.tilt))},L:{1 if self.pointer_on else 0}\n"
        if force or (cmd != self._last_cmd and (now - self._last_send) >= 0.03):
            self._ser.write(cmd.encode("ascii"))
            self._last_cmd = cmd
            self._last_send = now

    def move_and_point(self, target_pan, target_tilt):
        self.pan = (1.0 - cfg.SMOOTH_ALPHA) * self.pan + cfg.SMOOTH_ALPHA * target_pan
        self.tilt = (1.0 - cfg.SMOOTH_ALPHA) * self.tilt + cfg.SMOOTH_ALPHA * target_tilt
        self.pointer_on = True

        if self.mode == "ARDUINO":
            self._send_arduino()
        elif self.mode == "GPIO_PWM":
            self._pwm_pan.ChangeDutyCycle(self._angle_to_duty(self.pan))
            self._pwm_tilt.ChangeDutyCycle(self._angle_to_duty(self.tilt))
            self._gpio.output(cfg.POINTER_PIN, self._gpio.HIGH)
        elif self.mode == "PCA9685":
            self._kit.servo[0].angle = self.pan
            self._kit.servo[1].angle = self.tilt
            self._gpio.output(cfg.POINTER_PIN, self._gpio.HIGH)

    def safe_stop(self):
        """Kondisi aman: hentikan pergerakan servo (hold posisi) & matikan pointer."""
        self.pointer_on = False
        if self.mode == "ARDUINO":
            self._send_arduino()
        elif self.mode in ("GPIO_PWM", "PCA9685") and self._gpio is not None:
            self._gpio.output(cfg.POINTER_PIN, self._gpio.LOW)

    def cleanup(self):
        self.safe_stop()
        if self._ser is not None:
            self._send_arduino(force=True)
            self._ser.close()
        if self._pwm_pan is not None:
            self._pwm_pan.stop()
        if self._pwm_tilt is not None:
            self._pwm_tilt.stop()
        if self._gpio is not None:
            self._gpio.cleanup()
