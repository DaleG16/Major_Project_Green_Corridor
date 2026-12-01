// =====================================================================
// GreenCorridor - ESP32 firmware
// Board : ESP32 DevKit V1 / ESP32-WROOM-32  (NOT Arduino UNO)
// IDE   : Arduino IDE + "esp32 by Espressif Systems" board package
//         Board: "ESP32 Dev Module"   Baud: 115200
// Libs  : Adafruit SSD1306, Adafruit GFX Library (Library Manager)
//
// Laptop (Python) --USB serial--> this ESP32 --> 4 traffic lights + OLED
//
// All traffic decisions live in traffic_logic.h (TrafficController).
// This file only does hardware: serial line reading, GPIO, OLED.
// No Wi-Fi is used.
// =====================================================================

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#include "config_esp32.h"
#include "traffic_logic.h"

static const char* FIRMWARE_VERSION = "1.0";

Adafruit_SSD1306 oled(128, 64, &Wire, -1);
bool oledOk = false;

TrafficController controller;
Light shownLight[4];
bool firstApply = true;

// --------------------------------------------------------------------
// Serial output used by the controller (events, ACKs, errors)
// --------------------------------------------------------------------
void emitLine(const char* line) { Serial.println(line); }

// --------------------------------------------------------------------
// GPIO
// --------------------------------------------------------------------
const uint8_t* pinsFor(int dir) {
  switch (dir) {
    case NORTH: return PIN_NORTH;
    case SOUTH: return PIN_SOUTH;
    case EAST:  return PIN_EAST;
    default:    return PIN_WEST;
  }
}

void writeLed(uint8_t pin, bool on) {
  digitalWrite(pin, (on == LED_ACTIVE_HIGH) ? HIGH : LOW);
}

void applyLights() {
  bool changed = false;
  for (int d = 0; d < 4; ++d) {
    if (!firstApply && shownLight[d] == controller.light[d]) continue;
    const uint8_t* p = pinsFor(d);
    // Turn the new colour on only after the others are off.
    for (int c = 0; c < 3; ++c) if (c != controller.light[d]) writeLed(p[c], false);
    writeLed(p[controller.light[d]], true);
    shownLight[d] = controller.light[d];
    changed = true;
  }
  firstApply = false;
  if (changed) {
    // What the LEDs SHOULD show right now, and on which GPIO - compare
    // with the real lights in the Serial Monitor.
    char buf[96];
    int n = snprintf(buf, sizeof buf, "LIGHTS");
    const int order[4] = {NORTH, EAST, SOUTH, WEST};
    for (int i = 0; i < 4; ++i) {
      int d = order[i];
      n += snprintf(buf + n, sizeof buf - n, "|%s=%s(GPIO%d)", DIR_NAMES[d],
                    controller.light[d] == LIGHT_GREEN ? "GREEN"
                    : controller.light[d] == LIGHT_YELLOW ? "YELLOW" : "RED",
                    pinsFor(d)[controller.light[d]]);
    }
    Serial.println(buf);
  }
}

// Printed at every start: proves which pin numbers THIS upload uses.
void printPinMap() {
  char buf[96];
  snprintf(buf, sizeof buf, "PINMAP|NORTH=%d,%d,%d|EAST=%d,%d,%d|SOUTH=%d,%d,%d|WEST=%d,%d,%d",
           PIN_NORTH[0], PIN_NORTH[1], PIN_NORTH[2], PIN_EAST[0], PIN_EAST[1], PIN_EAST[2],
           PIN_SOUTH[0], PIN_SOUTH[1], PIN_SOUTH[2], PIN_WEST[0], PIN_WEST[1], PIN_WEST[2]);
  Serial.println(buf);
}

// Short lamp test at power-up: each approach shows R, Y, G in turn
// (NORTH, EAST, SOUTH, WEST) with its name on the OLED.
void startupLampTest() {
  const int order[4] = {NORTH, EAST, SOUTH, WEST};
  for (int i = 0; i < 4; ++i) {
    int d = order[i];
    if (oledOk) {
      oled.clearDisplay();
      oled.setTextColor(SSD1306_WHITE);
      oled.setTextSize(1); oled.setCursor(0, 0); oled.println("LAMP TEST");
      oled.setTextSize(2); oled.setCursor(0, 20); oled.println(DIR_NAMES[d]);
      oled.display();
    }
    for (int c = 0; c < 3; ++c) {
      writeLed(pinsFor(d)[c], true);
      delay(300);
      writeLed(pinsFor(d)[c], false);
    }
  }
}

// --------------------------------------------------------------------
// OLED (0.96" 128x64 SSD1306, I2C)
// --------------------------------------------------------------------
char lastScreen[96] = "";

void drawScreen(uint32_t now) {
  if (!oledOk) return;
  char l1[22], l2[22], l3[22], l4[22];
  uint32_t secs = (controller.remainingMs(now) + 999) / 1000;
  const char* dir = controller.emergencyDir == DIR_NONE ? "" : DIR_NAMES[controller.emergencyDir];
  bool bigNumber = false;

  switch (controller.mode) {
    case NORMAL_TRAFFIC: {
      const char* ph = controller.phase == PHASE_GREEN ? "GREEN"
                     : controller.phase == PHASE_YELLOW ? "YELLOW" : "ALL RED";
      snprintf(l1, sizeof l1, "NORMAL TRAFFIC");
      snprintf(l2, sizeof l2, "%s %s", DIR_NAMES[controller.normalDirection()], ph);
      snprintf(l3, sizeof l3, "%lus", (unsigned long)secs);
      bigNumber = true;
      break;
    }
    case EMERGENCY_TRANSITION_YELLOW:
      snprintf(l1, sizeof l1, "EMERGENCY %s", dir);
      snprintf(l2, sizeof l2, "%s YELLOW", controller.yellowDir == DIR_NONE ? "" : DIR_NAMES[controller.yellowDir]);
      snprintf(l3, sizeof l3, "%lu", (unsigned long)secs);   // 12 s countdown
      bigNumber = true;
      break;
    case EMERGENCY_ALL_RED:
      snprintf(l1, sizeof l1, "EMERGENCY %s", dir);
      snprintf(l2, sizeof l2, "ALL RED");
      snprintf(l3, sizeof l3, "SAFE GAP");
      break;
    case EMERGENCY_GREEN:                 // no countdown: green is variable
      snprintf(l1, sizeof l1, "EMERGENCY %s", dir);
      snprintf(l2, sizeof l2, "AMBULANCE ACTIVE");
      snprintf(l3, sizeof l3, "%s GREEN", dir);
      break;
    case EMERGENCY_CLEARANCE:
      snprintf(l1, sizeof l1, "EMERGENCY %s", dir);
      snprintf(l2, sizeof l2, "WAITING...");
      snprintf(l3, sizeof l3, "CLEARANCE CHECK");
      break;
    case EMERGENCY_COMPLETE:
      snprintf(l1, sizeof l1, "EMERGENCY");
      snprintf(l2, sizeof l2, "COMPLETE");
      snprintf(l3, sizeof l3, "%s PASSED", dir);
      break;
    default:
      snprintf(l1, sizeof l1, "RETURNING TO");
      snprintf(l2, sizeof l2, "NORMAL TRAFFIC");
      snprintf(l3, sizeof l3, " ");
      break;
  }
  if (controller.queueCount() > 0)
    snprintf(l4, sizeof l4, "NEXT: %s", DIR_NAMES[controller.queueAt(0)]);
  else
    snprintf(l4, sizeof l4, "N%c S%c E%c W%c",
             "RYG"[controller.light[NORTH]], "RYG"[controller.light[SOUTH]],
             "RYG"[controller.light[EAST]], "RYG"[controller.light[WEST]]);

  char key[96];
  snprintf(key, sizeof key, "%s|%s|%s|%s", l1, l2, l3, l4);
  if (strcmp(key, lastScreen) == 0) return;       // redraw only on change
  strncpy(lastScreen, key, sizeof lastScreen - 1);

  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1);
  oled.setCursor(0, 0);   oled.println(l1);
  oled.setCursor(0, 12);  oled.println(l2);
  oled.setTextSize(bigNumber ? 2 : 1);
  oled.setCursor(0, 28);  oled.println(l3);
  oled.setTextSize(1);
  oled.setCursor(0, 54);  oled.println(l4);
  oled.display();
}

// --------------------------------------------------------------------
// Serial line reader (non-blocking, overflow-safe)
// --------------------------------------------------------------------
char rxBuffer[72];
size_t rxLength = 0;
bool rxOverflow = false;

void readSerial(uint32_t now) {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      if (rxOverflow) {
        Serial.println("ERR|TOO_LONG|line discarded");
      } else {
        rxBuffer[rxLength] = '\0';
        controller.handleLine(rxBuffer, now);
      }
      rxLength = 0;
      rxOverflow = false;
    } else if (rxLength < sizeof(rxBuffer) - 1) {
      rxBuffer[rxLength++] = c;
    } else {
      rxOverflow = true;                          // keep reading until '\n'
    }
  }
}

// --------------------------------------------------------------------
void setup() {
  Serial.begin(SERIAL_BAUD);

  for (int d = 0; d < 4; ++d)
    for (int c = 0; c < 3; ++c) {
      pinMode(pinsFor(d)[c], OUTPUT);
      writeLed(pinsFor(d)[c], false);
    }

  Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL);
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, OLED_I2C_ADDRESS);
  if (!oledOk) {
    Serial.println("ERR|OLED_NOT_FOUND|check SDA=21 SCL=22 and address 0x3C/0x3D");
  } else {
    oled.clearDisplay();
    oled.setTextColor(SSD1306_WHITE);
    oled.setCursor(0, 0);
    oled.println("GREENCORRIDOR");
    oled.println("starting...");
    oled.display();
  }

  printPinMap();
  startupLampTest();

  controller.begin(millis(), emitLine);
  applyLights();

  Serial.print("READY|GREENCORRIDOR|");
  Serial.println(FIRMWARE_VERSION);
}

void loop() {
  uint32_t now = millis();
  readSerial(now);
  controller.tick(now);
  applyLights();

  static uint32_t lastDraw = 0;
  if (now - lastDraw >= 200) {                    // OLED at 5 Hz max
    lastDraw = now;
    drawScreen(now);
  }
}
