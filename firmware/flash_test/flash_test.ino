// SignTalk board test for the Seeed Studio XIAO ESP32-S3 Sense.
//
// UNVERIFIED. This sketch has not been compiled or run on the board yet.
//
// What it does:
//   1. Blinks the board's built-in LED once a second, so you can see the
//      program is running.
//   2. Reads one analog pin (A0) and prints the value over USB, 10 times a
//      second, as "flex0,<value>". With a potentiometer from the starter kit
//      on A0, turning the knob changes the number. A flex sensor is also a
//      variable resistor, so this is the first step toward reading a finger.
//
// Wiring for step 2 (potentiometer, three legs):
//   outer leg -> 3V3, other outer leg -> GND, middle leg -> A0.
// Step 1 needs no wiring.
//
// Flash steps are in docs/flash-test.md.

const int SENSOR_PIN = A0;

void setup() {
  Serial.begin(115200);
  pinMode(LED_BUILTIN, OUTPUT);
  delay(500);
  Serial.println("SignTalk flash test: board is running.");
}

void loop() {
  static unsigned long lastBlink = 0;
  static bool ledOn = false;
  unsigned long now = millis();

  if (now - lastBlink >= 500) {
    ledOn = !ledOn;
    digitalWrite(LED_BUILTIN, ledOn ? LOW : HIGH);  // XIAO LED is on when the pin is LOW
    lastBlink = now;
  }

  int value = analogRead(SENSOR_PIN);  // 0 to 4095
  Serial.print("flex0,");
  Serial.println(value);
  delay(100);
}
