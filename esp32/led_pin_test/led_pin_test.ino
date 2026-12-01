// =====================================================================
// GreenCorridor - LED / wiring test (upload this ONLY for checking wires)
//
// Lights the 12 traffic-light LEDs ONE AT A TIME, 2 seconds each, in
// this order: NORTH R,Y,G -> EAST R,Y,G -> SOUTH R,Y,G -> WEST R,Y,G.
// The OLED and the Serial Monitor (115200) show which one SHOULD be on:
//     "NORTH RED  GPIO 4"
// Compare with what really lights up. Then all 12 on for 3 s, all off
// for 2 s, and it repeats.
//
// Pins below must be the same as esp32/greencorridor_esp32/config_esp32.h
// When everything matches, upload greencorridor_esp32.ino again.
// =====================================================================
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

//                     RED  YELLOW GREEN
const uint8_t PINS[4][3] = {
  {4,  5,  13},   // NORTH
  {14, 16, 17},   // EAST
  {18, 19, 25},   // SOUTH
  {26, 27, 32},   // WEST
};
const char* DIRS[4] = {"NORTH", "EAST", "SOUTH", "WEST"};
const char* COLS[3] = {"RED", "YELLOW", "GREEN"};

// true  = pin HIGH turns LED on (module pins R, Y, G, GND)
// false = pin LOW turns LED on  (module has a common VCC / + pin)
const bool LED_ACTIVE_HIGH = true;

Adafruit_SSD1306 oled(128, 64, &Wire, -1);
bool oledOk = false;

void led(uint8_t pin, bool on) { digitalWrite(pin, (on == LED_ACTIVE_HIGH) ? HIGH : LOW); }

void allLeds(bool on) {
  for (int d = 0; d < 4; ++d)
    for (int c = 0; c < 3; ++c) led(PINS[d][c], on);
}

void show(const char* l1, const char* l2, const char* l3) {
  Serial.print(l1); Serial.print("  "); Serial.print(l2); Serial.print("  "); Serial.println(l3);
  if (!oledOk) return;
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1); oled.setCursor(0, 0);  oled.println("LED WIRING TEST");
  oled.setTextSize(2); oled.setCursor(0, 14); oled.println(l1);
  oled.setCursor(0, 32); oled.println(l2);
  oled.setTextSize(1); oled.setCursor(0, 54); oled.println(l3);
  oled.display();
}

void setup() {
  Serial.begin(115200);
  for (int d = 0; d < 4; ++d)
    for (int c = 0; c < 3; ++c) pinMode(PINS[d][c], OUTPUT);
  allLeds(false);
  Wire.begin(21, 22);
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  Serial.println("LED WIRING TEST started");
}

void loop() {
  char gpio[16];
  for (int d = 0; d < 4; ++d) {
    for (int c = 0; c < 3; ++c) {
      allLeds(false);
      led(PINS[d][c], true);
      snprintf(gpio, sizeof gpio, "GPIO %d", PINS[d][c]);
      show(DIRS[d], COLS[c], gpio);
      delay(2000);
    }
  }
  allLeds(true);
  show("ALL", "ON", "all 12 LEDs");
  delay(3000);
  allLeds(false);
  show("ALL", "OFF", "all 12 LEDs");
  delay(2000);
}
