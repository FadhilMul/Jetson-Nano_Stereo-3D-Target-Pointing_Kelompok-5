import time, serial, sys
sys.path.insert(0, "src")
import config as cfg

ser = serial.Serial(cfg.ARDUINO_PORT, cfg.ARDUINO_BAUD, timeout=0.5)
time.sleep(2.0)
print("Terhubung ke", cfg.ARDUINO_PORT)
print("Perintah: c=center 90/90 | p <deg> | t <deg> | l=laser on/off | q=keluar")

pan, tilt, laser = 90, 90, 0
try:
    while True:
        cmd = input("> ").strip().split()
        if not cmd:
            continue
        if cmd[0] == "q":
            break
        elif cmd[0] == "c":
            pan, tilt = 90, 90
        elif cmd[0] == "p" and len(cmd) > 1:
            pan = int(float(cmd[1]))
        elif cmd[0] == "t" and len(cmd) > 1:
            tilt = int(float(cmd[1]))
        elif cmd[0] == "l":
            laser = 0 if laser else 1
        msg = f"P:{pan},T:{tilt},L:{laser}\n"
        ser.write(msg.encode("ascii"))
        print("Kirim:", msg.strip())
finally:
    ser.write(b"SAFE\n")
    ser.close()
