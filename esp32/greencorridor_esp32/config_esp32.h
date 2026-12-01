// =====================================================================
// GreenCorridor ESP32 - pins and timings (ONE place for all constants)
// Board: ESP32 DevKit V1 (ESP32-WROOM-32), programmed with Arduino IDE
// Keep the timings equal to config/config.py on the laptop.
// =====================================================================
#pragma once
#include <stdint.h>

// ---------------------------------------------------------------------
// Traffic timings (milliseconds)
// ---------------------------------------------------------------------
static const uint32_t NORMAL_GREEN_MS        = 25000;  // each direction's green
static const uint32_t NORMAL_YELLOW_MS       = 3000;
static const uint32_t NORMAL_ALL_RED_MS      = 1000;
static const uint32_t MIN_RESUME_GREEN_MS    = 5000;   // restored green never shorter

static const uint32_t EMERGENCY_YELLOW_MS    = 6000;  // current GREEN -> YELLOW 12 s
static const uint32_t EMERGENCY_ALL_RED_MS   = 2000;   // safety gap before ambulance green
static const uint32_t EMERGENCY_COMPLETE_MS  = 2000;   // "EMERGENCY COMPLETE" on OLED
// Emergency GREEN has NO fixed length: it lasts until the laptop sends
// CLEAR|AMBULANCE|<DIR>. This is ONLY a failsafe if the laptop/USB dies.
static const uint32_t EMERGENCY_FAILSAFE_MS  = 180000;

// ---------------------------------------------------------------------
// GPIO map - ESP32 DevKit V1 (your breadboard wiring)
//
//   Direction   RED      YELLOW   GREEN
//   NORTH       GPIO 4   GPIO 5   GPIO 13
//   EAST        GPIO 14  GPIO 16  GPIO 17
//   SOUTH       GPIO 18  GPIO 19  GPIO 25
//   WEST        GPIO 26  GPIO 27  GPIO 32
//   OLED        SDA = GPIO 21, SCL(SCK) = GPIO 22, VDD = 3.3 V, GND = GND
//
// Notes:
//   GPIO 4 and 5 are "strapping" pins, but an LED + 220 ohm resistor to
//   GND does not stop the board from booting. GPIO 5 and GPIO 14 give a
//   short PWM burst at power-up, so the NORTH yellow / EAST red LED may
//   blink once when the ESP32 starts. That is normal.
//   Not used (must stay free): GPIO 0, 2, 12, 15 (boot), 1 and 3 (USB
//   serial to the laptop), 6-11 (flash), 34-39 (input only).
// ---------------------------------------------------------------------
//                          RED  YELLOW  GREEN
static const uint8_t PIN_NORTH[3] = {4,    5,     13};
static const uint8_t PIN_EAST[3]  = {14,   16,    17};
static const uint8_t PIN_SOUTH[3] = {18,   19,    25};
static const uint8_t PIN_WEST[3]  = {26,   27,    32};

static const uint8_t PIN_OLED_SDA = 21;
static const uint8_t PIN_OLED_SCL = 22;
static const uint8_t OLED_I2C_ADDRESS = 0x3C;  // most 0.96" SSD1306 (some 0x3D)

// true  = module pin HIGH turns the LED on (R/Y/G + GND module, common cathode)
// false = module has a common VCC pin instead of GND (common anode)
static const bool LED_ACTIVE_HIGH = true;

static const uint32_t SERIAL_BAUD = 115200;
