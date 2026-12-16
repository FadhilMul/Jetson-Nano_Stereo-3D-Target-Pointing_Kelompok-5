#include <Servo.h>

const int PAN_PIN   = 9;
const int TILT_PIN  = 10;
const int LASER_PIN = 7;

Servo servoPan;
Servo servoTilt;

int curPan = 90;
int curTilt = 90;
unsigned long lastCmdMs = 0;
String buf = "";

void setup() {
  Serial.begin(115200);
  servoPan.attach(PAN_PIN);
  servoTilt.attach(TILT_PIN);
  pinMode(LASER_PIN, OUTPUT);
  digitalWrite(LASER_PIN, LOW);

  servoPan.write(curPan);
  servoTilt.write(curTilt);
  lastCmdMs = millis();
  Serial.println("READY");
}

void processLine(String line) {
  line.trim();
  if (line == "SAFE") {
    digitalWrite(LASER_PIN, LOW);
    return;
  }
  // Format perintah dari Jetson Nano: P:<pan>,T:<tilt>,L:<0|1>
  int pIdx = line.indexOf("P:");
  int tIdx = line.indexOf(",T:");
  int lIdx = line.indexOf(",L:");
  if (pIdx == 0 && tIdx > 0 && lIdx > tIdx) {
    int pan   = constrain(line.substring(2, tIdx).toInt(), 20, 160);
    int tilt  = constrain(line.substring(tIdx + 3, lIdx).toInt(), 45, 135);
    int laser = line.substring(lIdx + 3).toInt();

    curPan = pan;
    curTilt = tilt;
    servoPan.write(curPan);
    servoTilt.write(curTilt);
    digitalWrite(LASER_PIN, laser ? HIGH : LOW);
    lastCmdMs = millis();
  }
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      processLine(buf);
      buf = "";
    } else if (c != '\r') {
      buf += c;
    }
  }
  // Watchdog pengaman: jika tidak ada data > 1.5 detik, matikan laser
  if (millis() - lastCmdMs > 1500) {
    digitalWrite(LASER_PIN, LOW);
  }
}
