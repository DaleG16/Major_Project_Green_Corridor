// Minimal stand-ins so the sketch can be COMPILED on a PC (syntax/type
// check only). Real builds use the ESP32 Arduino core.
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define HIGH 1
#define LOW 0
#define OUTPUT 1
inline void pinMode(uint8_t, uint8_t) {}
inline void digitalWrite(uint8_t, uint8_t) {}
inline void delay(unsigned long) {}
inline uint32_t millis() { static uint32_t t = 0; return t += 10; }
struct SerialStub {
  void begin(unsigned long) {}
  int available() { return 0; }
  int read() { return -1; }
  void print(const char* s) { fputs(s, stdout); }
  void println(const char* s) { puts(s); }
};
extern SerialStub Serial;
