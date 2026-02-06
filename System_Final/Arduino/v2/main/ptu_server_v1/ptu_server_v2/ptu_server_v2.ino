#include <WiFiS3.h>
#include <SPI.h>
#include <ServoEasing.hpp>
#include <AccelStepper.h>
#include <stdlib.h>

// =========================
// Config switches
// =========================
#define DEBUG_SERIAL 1
#define SEND_ACK 0   // 1: send ACK lines, 0: keep TCP output minimal
#define MAX_RX_BYTES_PER_LOOP 32 // each round deal with 32 bytes at most to ensure stepper.run()

static const int SERVO_MOVE_MS = 450;

// ---- Stepper tuning ----
static const float STEPPER_MAX_SPEED = 2500;
static const float STEPPER_ACCEL = 1800;
static const uint16_t MIN_PULSE_US = 10;

// =========================
// Servo configuration
// =========================
// Servo Motor Configuration 1 Black 2 Red
ServoEasing Servo_Rotatif_1, Servo_Translatif_1;
ServoEasing Servo_Rotatif_2, Servo_Translatif_2;

// =========================
// Stepper configuration
// =========================
const int stepPin_1 = 2;
const int dirPin_1  = 3;
const int stepPin_2 = 4;
const int dirPin_2  = 5;

const float stepAngle = 1.8f;
const int stepsPerRevolution = (int)(360.0f / stepAngle);
const float pulleyDiameter = 1.6f; // cm
const float pulleyCircumference = 3.14159f * pulleyDiameter;

static long stpTarget1 = 0;
static long stpTarget2 = 0;

AccelStepper stepper_1(AccelStepper::DRIVER, stepPin_1, dirPin_1);
AccelStepper stepper_2(AccelStepper::DRIVER, stepPin_2, dirPin_2);

static const long STP_MAX = 800; // steps
static const long STP_MIN = 0;   // steps

long last_stepper_cmd_ms_1 = 0;
long last_stepper_cmd_ms_2 = 0;

static inline long cmToSteps(float distCm) {
  // steps = (dist / circumference) * stepsPerRev
  return (long)lroundf((distCm / pulleyCircumference) * (float)stepsPerRevolution);
}

static inline bool stpBusy1() { return stepper_1.distanceToGo() != 0; }
static inline bool stpBusy2() { return stepper_2.distanceToGo() != 0; }
static inline bool anyStepperBusy() { return stpBusy1() || stpBusy2(); }

// =========================
// WiFi configuration
// =========================
char ssid[] = "MOCAPwifi";
char pass[] = "u2R@7036";
int status = WL_IDLE_STATUS;

WiFiServer server(5000);
WiFiClient client; // keep a persistent client

// =========================
// PTU limits / state
// =========================
// Black system
int initial_pan1  = 45;
int initial_tilt1 = 15;
// Red system
int initial_pan2  = 120;
int initial_tilt2 = 0;

int lastPositionRotatif_1     = initial_pan1;
int lastPositionTranslatif_1  = initial_tilt1;
int lastPositionRotatif_2     = initial_pan2;
int lastPositionTranslatif_2  = initial_tilt2;

// Mechanical limits (servo angles)
int max_pan1  = initial_pan1 + 135;
int min_pan1  = initial_pan1 - 45;
int max_tilt1 = initial_tilt1 + 45;
int min_tilt1 = initial_tilt1 - 45;

int max_pan2  = initial_pan2 + 60;
int min_pan2  = initial_pan2 - 120;
int max_tilt2 = initial_tilt2 + 45;
int min_tilt2 = initial_tilt2 - 45;


// =========================
// TCP RX line buffer (non-blocking)
// =========================
static char rxLine[128];
static uint8_t rxIdx = 0;


static inline void dbg(const char* s) {
#if DEBUG_SERIAL
  Serial.println(s);
#else
  (void)s;
#endif
}

static inline void sendStepperStatus(WiFiClient& c, int id) {
  long cur = 0, tgt = 0; int busy = 0;
  if (id == 1) { cur = stepper_1.currentPosition(); tgt = stpTarget1; busy = stpBusy1() ? 1 : 0; }
  if (id == 2) { cur = stepper_2.currentPosition(); tgt = stpTarget2; busy = stpBusy2() ? 1 : 0; }

  // STP;id;cur;target;busy
  c.print("STP;"); c.print(id); c.print(';');
  c.print(cur); c.print(';');
  c.print(tgt); c.print(';');
  c.println(busy);
}

static inline void serviceServos() {
  (void)updateAllServos();
}

void sendAngles(WiFiClient& c) {
  c.print("ANG;");
  c.print(lastPositionRotatif_1);    c.print(';');
  c.print(lastPositionTranslatif_1); c.print(';');
  c.print(lastPositionRotatif_2);    c.print(';');
  c.println(lastPositionTranslatif_2);
}

void sendID(WiFiClient& c) {
  c.print("ID;PTU_SERVER_V1;");
  c.print("CAPS=ANG?,ANGC?,PTU,STP,STP?,ID?,STOP;");
  c.print("RANGE_STP=");
  c.print(STP_MIN); c.print(',');
  c.println(STP_MAX);
}

bool parse4_tokens(char* s, int &v1, int &v2, float &v3, float &v4) {
  char* saveptr = nullptr;
  char* tok = strtok_r(s, ";", &saveptr);
  if (!tok) return false; v1 = atoi(tok);
  tok = strtok_r(nullptr, ";", &saveptr);
  if (!tok) return false; v2 = atoi(tok);
  tok = strtok_r(nullptr, ";", &saveptr);
  if (!tok) return false; v3 = (float)atof(tok);
  tok = strtok_r(nullptr, ";", &saveptr);
  if (!tok) return false; v4 = (float)atof(tok);
  return true;
}

// Servo non-blocking wrapper (ServoEasing 3.5.0 OK)
static inline void servoMoveNB(ServoEasing& s, int currentDeg, int targetDeg) {
  (void)currentDeg;
  s.startEaseTo(targetDeg, SERVO_MOVE_MS);
}

void handlePTU(int ptuId, float dPan, float dTilt) {
  int targetPan, targetTilt;

  if (ptuId == 1) {
    targetPan  = lastPositionRotatif_1    + (int)lroundf(dPan);
    targetTilt = lastPositionTranslatif_1 + (int)lroundf(dTilt);

    if (targetPan  > max_pan1)  targetPan  = max_pan1;
    if (targetPan  < min_pan1)  targetPan  = min_pan1;
    if (targetTilt > max_tilt1) targetTilt = max_tilt1;
    if (targetTilt < min_tilt1) targetTilt = min_tilt1;

    if (targetPan != lastPositionRotatif_1) {
      servoMoveNB(Servo_Rotatif_1, lastPositionRotatif_1, targetPan);
      lastPositionRotatif_1 = targetPan;
    }
    if (targetTilt != lastPositionTranslatif_1) {
      servoMoveNB(Servo_Translatif_1, lastPositionTranslatif_1, targetTilt);
      lastPositionTranslatif_1 = targetTilt;
    }
  }

  if (ptuId == 2) {
    targetPan  = lastPositionRotatif_2    + (int)lroundf(dPan);
    targetTilt = lastPositionTranslatif_2 + (int)lroundf(dTilt);

    if (targetPan  > max_pan2)  targetPan  = max_pan2;
    if (targetPan  < min_pan2)  targetPan  = min_pan2;
    if (targetTilt > max_tilt2) targetTilt = max_tilt2;
    if (targetTilt < min_tilt2) targetTilt = min_tilt2;

    if (targetPan != lastPositionRotatif_2) {
      servoMoveNB(Servo_Rotatif_2, lastPositionRotatif_2, targetPan);
      lastPositionRotatif_2 = targetPan;
    }
    if (targetTilt != lastPositionTranslatif_2) {
      servoMoveNB(Servo_Translatif_2, lastPositionTranslatif_2, targetTilt);
      lastPositionTranslatif_2 = targetTilt;
    }
  }
}

static inline void handleStepperDiscrete(WiFiClient& c, int stepperId, float distCm) {
  // Convert distance (cm) -> steps
  if (stepperId == 1) {
    if (stpBusy1()) { c.print("ERR;BUSY;1;"); c.println(stepper_1.currentPosition()); return; }

    long delta = cmToSteps(distCm);
    delta = -delta;

    long cur = stepper_1.currentPosition();
    long tgt = cur + delta;
    if (tgt > STP_MAX) tgt = STP_MAX;
    if (tgt < STP_MIN) tgt = STP_MIN;

    stpTarget1 = tgt;
    stepper_1.moveTo(stpTarget1);

    c.print("ACK;STP;1;"); c.println(stpTarget1);
    return;
  }

  if (stepperId == 2) {
    if (stpBusy2()) { c.print("ERR;BUSY;2;"); c.println(stepper_2.currentPosition()); return; }

    long delta = cmToSteps(distCm);
    // stepper_2 不取反（保持 main.ino 约定）
    long cur = stepper_2.currentPosition();
    long tgt = cur + delta;
    if (tgt > STP_MAX) tgt = STP_MAX;
    if (tgt < STP_MIN) tgt = STP_MIN;

    stpTarget2 = tgt;
    stepper_2.moveTo(stpTarget2);

    c.print("ACK;STP;2;"); c.println(stpTarget2);
    return;
  }

  c.println("ERR;BAD_STP_ID");
}

void stopAll() {
  stepper_1.stop();
  stepper_2.stop();
  stepper_1.moveTo(stepper_1.currentPosition());
  stepper_2.moveTo(stepper_2.currentPosition());
#if SEND_ACK
  client.println("ACK;STOP");
#endif
}

void handleCommandLine(char* cmd, WiFiClient& c) {
  while (*cmd == ' ' || *cmd == '\t') cmd++;

  if (strcmp(cmd, "send angles") == 0 || strcmp(cmd, "ANG?") == 0) {
    sendAngles(c);
#if SEND_ACK
    c.println("ACK;ANG");
#endif
    return;
  }

  if (strcmp(cmd, "ID?") == 0) {
    sendID(c);
    return;
  }

  if (strcmp(cmd, "STOP") == 0) {
    stopAll();
    return;
  }
  
  if (strcmp(cmd, "STP?") == 0) {sendStepperStatus(c, 1); sendStepperStatus(c, 2); return; }
  if (strncmp(cmd, "STP?;", 5) == 0) {
    int id = atoi(cmd + 5);
    sendStepperStatus(c, id);
    return;
  }

  int v1=0, v2=0; float v3=0, v4=0;
  if (parse4_tokens(cmd, v1, v2, v3, v4)) {
    if (v1 == 1) {
      handlePTU(v2, v3, v4);
#if SEND_ACK
      c.print("ACK;PTU;"); c.println(v2);
#endif
      return;
    } else if (v1 == 2) {
      handleStepperDiscrete(c, v2, v3);
      return;
    } else {
      c.println("ERR;UNKNOWN_V1");
      return;
    }
  }

  c.println("ERR;BAD_CMD");
}


void setup() {
  Serial.begin(115200);

  // Attach servos
  Servo_Rotatif_1.attach(9, initial_pan1);
  Servo_Translatif_1.attach(10, initial_tilt1);
  Servo_Rotatif_2.attach(11, initial_pan2);
  Servo_Translatif_2.attach(12, initial_tilt2);

  Servo_Rotatif_1.setEasingType(EASE_SINE_IN_OUT);
  Servo_Translatif_1.setEasingType(EASE_SINE_IN_OUT);
  Servo_Rotatif_2.setEasingType(EASE_SINE_IN_OUT);
  Servo_Translatif_2.setEasingType(EASE_SINE_IN_OUT);

  // non-blocking initial move
  Servo_Rotatif_1.startEaseTo(initial_pan1, 50);
  Servo_Translatif_1.startEaseTo(initial_tilt1, 50);
  Servo_Rotatif_2.startEaseTo(initial_pan2, 50);
  Servo_Translatif_2.startEaseTo(initial_tilt2, 50);

  // Stepper config
  // stepper_1.setMaxSpeed(7146);
  // stepper_1.setAcceleration(7146/2);
  // stepper_2.setMaxSpeed(7146);
  // stepper_2.setAcceleration(7146/2);
  stepper_1.setMaxSpeed(STEPPER_MAX_SPEED);
  stepper_1.setAcceleration(STEPPER_ACCEL);
  stepper_2.setMaxSpeed(STEPPER_MAX_SPEED);
  stepper_2.setAcceleration(STEPPER_ACCEL);

  stepper_1.setMinPulseWidth(MIN_PULSE_US);
  stepper_2.setMinPulseWidth(MIN_PULSE_US);

  pinMode(dirPin_1, OUTPUT);
  pinMode(dirPin_2, OUTPUT);

  while (status != WL_CONNECTED) {
    dbg("Trying to connect to the WiFi network...");
    status = WiFi.begin(ssid, pass);
    delay(500);
  }

  server.begin();

#if DEBUG_SERIAL
  Serial.print("Server started on port 5000, IP: ");
  Serial.println(WiFi.localIP());
  // Serial.print("PTU1 init: "); Serial.print(lastPositionRotatif_1); Serial.print(", "); Serial.println(lastPositionTranslatif_1);
  // Serial.print("PTU2 init: "); Serial.print(lastPositionRotatif_2); Serial.print(", "); Serial.println(lastPositionTranslatif_2);
#endif
}

static inline bool steppersBusy() {
  return (stepper_1.distanceToGo() != 0) || (stepper_2.distanceToGo() != 0);
}

static inline void serviceSteppersAdaptive() {
  // 运动时多喂，静止时少喂
  const uint32_t budget_us = steppersBusy() ? 8000 : 300;   // 关键：运动时上到 2~4ms 2500 : 200
  uint32_t t0 = micros();
  while ((uint32_t)(micros() - t0) < budget_us) {
    stepper_1.run();
    stepper_2.run();
  }
}


void loop() {
  serviceServos();
  serviceSteppersAdaptive();

  // 2) Accept / maintain client
  if (!client || !client.connected()) {
    WiFiClient newClient = server.available();
    if (newClient) {
      client = newClient;
      rxIdx = 0;
      client.println("HELLO;PTU_SERVER_V1");
    }
    return;
  }
  serviceServos();
  serviceSteppersAdaptive();

  // 3) 每轮最多处理 MAX_RX_BYTES_PER_LOOP 个字节，避免饿死 stepper.run()
  int nRead = 0;
  while (client.available() && nRead < MAX_RX_BYTES_PER_LOOP) {
    char c = (char)client.read();
    if (c == '\n') { nRead++; continue; }
    if (c == '\r') {
      rxLine[rxIdx] = '\0';
      if (rxIdx > 0) handleCommandLine(rxLine, client);
      rxIdx = 0;
    } else {
      if (rxIdx < sizeof(rxLine) - 1) rxLine[rxIdx++] = c;
    }
    if ((nRead & 3) == 0) { serviceServos(); serviceSteppersAdaptive(); }// 每4字节喂一次
    nRead++;
  }
}
