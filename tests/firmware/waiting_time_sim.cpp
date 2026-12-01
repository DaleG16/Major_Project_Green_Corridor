// =====================================================================
// Waiting-time comparison: STATIC fixed-timer signal vs GREENCORRIDOR
// Both sides use the REAL traffic_logic.h state machine.
//
// For every arrival second across one full normal cycle (116 s) and
// every approach direction, an ambulance arrives at a RED/YELLOW
// signal (arrivals during its own GREEN wait 0 in both systems).
//   STATIC      : no EMERGENCY command -> wait until its normal green
//   GREENCORRIDOR: EMERGENCY command after DETECTION_LATENCY seconds
//                  -> wait until its emergency green
// Output: JSON on stdout.  Usage: waiting_time_sim <latency_ms> ...
// =====================================================================
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "traffic_logic.h"

static void quiet(const char*) {}
static const char* NAME[4] = {"NORTH", "SOUTH", "EAST", "WEST"};

static uint32_t waitMs(uint32_t arrival, int dir, bool greencorridor, uint32_t latency) {
  TrafficController tc;
  uint32_t now = 0;
  tc.begin(now, quiet);
  while (now < arrival) { now += 10; tc.tick(now); }
  if (tc.light[dir] == LIGHT_GREEN) return 0;
  bool sent = false;
  char cmd[64];
  std::snprintf(cmd, sizeof cmd, "EMERGENCY|AMBULANCE|%s|0.90", NAME[dir]);
  while (tc.light[dir] != LIGHT_GREEN) {
    now += 10;
    if (greencorridor && !sent && now - arrival >= latency) { tc.handleLine(cmd, now); sent = true; }
    tc.tick(now);
    if (now - arrival > 600000) break;
  }
  return now - arrival;
}

int main(int argc, char** argv) {
  std::vector<uint32_t> latencies;
  for (int i = 1; i < argc; ++i) latencies.push_back((uint32_t)std::atoi(argv[i]));
  if (latencies.empty()) latencies.push_back(1000);
  const uint32_t cycle = 4 * (NORMAL_GREEN_MS + NORMAL_YELLOW_MS + NORMAL_ALL_RED_MS);
  std::printf("{\"cycle_ms\": %lu, \"step_ms\": 1000, \"runs\": [\n", (unsigned long)cycle);
  for (size_t li = 0; li < latencies.size(); ++li) {
    std::printf("{\"detection_latency_ms\": %lu, \"samples\": [", (unsigned long)latencies[li]);
    bool first = true;
    for (int dir = 0; dir < 4; ++dir) {
      for (uint32_t a = 0; a < cycle; a += 1000) {
        uint32_t base = waitMs(a + cycle, dir, false, 0);        // skip the first start-up cycle
        uint32_t gc = waitMs(a + cycle, dir, true, latencies[li]);
        std::printf("%s[\"%s\",%lu,%lu,%lu]", first ? "" : ",", NAME[dir], (unsigned long)a,
                    (unsigned long)base, (unsigned long)gc);
        first = false;
      }
    }
    std::printf("]}%s\n", li + 1 < latencies.size() ? "," : "");
  }
  std::printf("]}\n");
  return 0;
}
