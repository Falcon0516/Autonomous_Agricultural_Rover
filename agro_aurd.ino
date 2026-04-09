// ROVER FIRMWARE v7.0 - USB + ULTRASONIC SENSORS
// Baud Rate: 9600
// Protocol:
//   Motor IN:  M:left,right\n   (values -255 to 255)
//   Ultrasonic OUT: US:L,M,R\n  (values in cm, 0-400)

// ============================================================
// PIN DEFINITIONS
// ============================================================

// Motor Driver
const int ENA = 10;
const int IN1 = 8;
const int IN2 = 7;
const int IN3 = 5;
const int IN4 = 4;
const int ENB = 11;

// Ultrasonic Sensors (HC-SR04)
// Left sensor (-45° from center)
const int TRIG_L = A0;
const int ECHO_L = A1;

// Middle sensor (0°, straight ahead)
const int TRIG_M = A2;
const int ECHO_M = A3;

// Right sensor (+45° from center)
const int TRIG_R = 12;
const int ECHO_R = 13;

// ============================================================
// CONSTANTS
// ============================================================
const unsigned long US_INTERVAL = 50;     // 20 Hz ultrasonic update
const unsigned long US_TIMEOUT  = 25000;  // ~4.3m max range timeout (us)
const float US_CM_FACTOR = 0.0343 / 2.0;  // Speed of sound / 2

// ============================================================
// STATE
// ============================================================
unsigned long lastUltrasonicTime = 0;
int sensorIndex = 0;  // Round-robin: 0=L, 1=M, 2=R

int distL = 0;
int distM = 0;
int distR = 0;

// ============================================================
// SETUP
// ============================================================
void setup() {
  Serial.begin(9600);
  Serial.setTimeout(10);

  // Motor pins
  pinMode(ENA, OUTPUT); pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT); pinMode(ENB, OUTPUT);

  // Ultrasonic pins
  pinMode(TRIG_L, OUTPUT); pinMode(ECHO_L, INPUT);
  pinMode(TRIG_M, OUTPUT); pinMode(ECHO_M, INPUT);
  pinMode(TRIG_R, OUTPUT); pinMode(ECHO_R, INPUT);

  // Initialize trigger pins LOW
  digitalWrite(TRIG_L, LOW);
  digitalWrite(TRIG_M, LOW);
  digitalWrite(TRIG_R, LOW);

  stopMotors();
}

// ============================================================
// MAIN LOOP
// ============================================================
void loop() {
  // --- Handle incoming motor commands ---
  if (Serial.available() > 0) {
    String data = Serial.readStringUntil('\n');
    if (data.startsWith("M:")) {
      int commaIndex = data.indexOf(',');
      if (commaIndex != -1) {
        int left = data.substring(2, commaIndex).toInt();
        int right = data.substring(commaIndex + 1).toInt();
        setMotors(left, right);
      }
    }
  }

  // --- Read ultrasonic sensors (round-robin, non-blocking timing) ---
  unsigned long now = millis();
  if (now - lastUltrasonicTime >= US_INTERVAL) {
    lastUltrasonicTime = now;

    // Read one sensor per cycle to avoid blocking
    switch (sensorIndex) {
      case 0:
        distL = readUltrasonic(TRIG_L, ECHO_L);
        break;
      case 1:
        distM = readUltrasonic(TRIG_M, ECHO_M);
        break;
      case 2:
        distR = readUltrasonic(TRIG_R, ECHO_R);
        // After reading all three, send the data
        sendUltrasonicData();
        break;
    }

    sensorIndex = (sensorIndex + 1) % 3;
  }
}

// ============================================================
// ULTRASONIC READING
// ============================================================
int readUltrasonic(int trigPin, int echoPin) {
  // Send 10us trigger pulse
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);

  // Read echo with timeout
  unsigned long duration = pulseIn(echoPin, HIGH, US_TIMEOUT);

  if (duration == 0) {
    return 400;  // No echo = max range (400cm)
  }

  int distance = (int)(duration * US_CM_FACTOR);

  // Clamp to valid range
  if (distance < 2) distance = 2;
  if (distance > 400) distance = 400;

  return distance;
}

void sendUltrasonicData() {
  Serial.print("US:");
  Serial.print(distL);
  Serial.print(",");
  Serial.print(distM);
  Serial.print(",");
  Serial.println(distR);
}

// ============================================================
// MOTOR CONTROL
// ============================================================
void setMotors(int left, int right) {
  // Left Motor
  if (left > 0) { digitalWrite(IN1, HIGH); digitalWrite(IN2, LOW); analogWrite(ENA, left); }
  else if (left < 0) { digitalWrite(IN1, LOW); digitalWrite(IN2, HIGH); analogWrite(ENA, -left); }
  else { digitalWrite(IN1, LOW); digitalWrite(IN2, LOW); analogWrite(ENA, 0); }

  // Right Motor
  if (right > 0) { digitalWrite(IN3, HIGH); digitalWrite(IN4, LOW); analogWrite(ENB, right); }
  else if (right < 0) { digitalWrite(IN3, LOW); digitalWrite(IN4, HIGH); analogWrite(ENB, -right); }
  else { digitalWrite(IN3, LOW); digitalWrite(IN4, LOW); analogWrite(ENB, 0); }
}

void stopMotors() { setMotors(0, 0); }