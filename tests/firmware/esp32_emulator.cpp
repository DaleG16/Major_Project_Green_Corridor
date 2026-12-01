// =====================================================================
// ESP32 emulator for PC integration tests (NOT used on hardware).
// Runs the real traffic_logic.h with a real-time millisecond clock,
// reading command lines from stdin and printing replies/events to
// stdout - exactly what the sketch does over USB serial.
// tools/integration_test.py connects it to a pseudo-terminal so that
// main.py talks to it through pyserial like to a real COM port.
//   g++ -std=c++11 -O2 -I../../esp32/greencorridor_esp32 esp32_emulator.cpp -o esp32_emulator
// =====================================================================
#include <chrono>
#include <cstdio>
#include <poll.h>
#include <unistd.h>

#include "traffic_logic.h"

static void emitLine(const char* s) { std::printf("%s\n", s); std::fflush(stdout); }

int main() {
  auto t0 = std::chrono::steady_clock::now();
  auto nowMs = [&]() {
    return (uint32_t)std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
  };
  TrafficController tc;
  tc.begin(nowMs(), emitLine);
  emitLine("READY|GREENCORRIDOR|1.0-emulator");
  char buf[72]; size_t len = 0; bool overflow = false;
  Light last[4] = {LIGHT_RED, LIGHT_RED, LIGHT_RED, LIGHT_RED};
  for (;;) {
    struct pollfd p = {0, POLLIN, 0};
    if (poll(&p, 1, 5) > 0) {
      char c;
      ssize_t n = read(0, &c, 1);
      if (n <= 0) break;
      if (c == '\n') {
        if (overflow) emitLine("ERR|TOO_LONG|line discarded");
        else { buf[len] = 0; tc.handleLine(buf, nowMs()); }
        len = 0; overflow = false;
      } else if (len < sizeof(buf) - 1) buf[len++] = c;
      else overflow = true;
    }
    tc.tick(nowMs());
    bool changed = false;
    for (int i = 0; i < 4; ++i) if (tc.light[i] != last[i]) { changed = true; last[i] = tc.light[i]; }
    if (changed) {
      char s[64];
      std::snprintf(s, sizeof s, "LIGHTS|N=%c S=%c E=%c W=%c|%lu", "RYG"[last[0]], "RYG"[last[1]],
                    "RYG"[last[2]], "RYG"[last[3]], (unsigned long)nowMs());
      emitLine(s);
    }
  }
  return 0;
}
