// =====================================================================
// Host test for esp32/greencorridor_esp32/traffic_logic.h
// Compiles the EXACT state machine used on the ESP32 and drives it with
// a simulated millisecond clock. Checks timing + safety invariants.
//
//   g++ -std=c++11 -Wall -Wextra -I../../esp32/greencorridor_esp32
//       test_traffic_logic.cpp -o test_traffic_logic  (then run it)
// =====================================================================
#include <cstdio>
#include <string>
#include <vector>

#include "traffic_logic.h"

static std::vector<std::string> g_out;
static void capture(const char* line) { g_out.push_back(line); }

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (cond) { g_pass++; }                                                \
    else { g_fail++; std::printf("  FAIL: %s (line %d)\n", msg, __LINE__); } \
  } while (0)

struct Sim {
  TrafficController tc;
  uint32_t now = 0;
  int safetyViolations = 0;
  Sim() { g_out.clear(); tc.begin(0, capture); }
  void checkSafety() {
    int nonRed = 0, greens = 0;
    for (int i = 0; i < 4; ++i) {
      if (tc.light[i] != LIGHT_RED) nonRed++;
      if (tc.light[i] == LIGHT_GREEN) greens++;
    }
    if (nonRed > 1 || greens > 1) safetyViolations++;
  }
  void run(uint32_t ms) {                      // advance in 10 ms steps
    for (uint32_t t = 0; t < ms; t += 10) { now += 10; tc.tick(now); checkSafety(); }
  }
  void runUntil(uint32_t t) { if (t > now) run(t - now); }
  void send(const char* s) { tc.handleLine(s, now); tc.tick(now); checkSafety(); }
  Light L(Direction d) const { return tc.light[d]; }
  bool lastOut(const char* prefix) const {
    return !g_out.empty() && g_out.back().rfind(prefix, 0) == 0;
  }
  // time (ms) of first event line containing text, after index start
  long eventTime(const char* text, size_t start = 0) const {
    for (size_t i = start; i < g_out.size(); ++i)
      if (g_out[i].find(text) != std::string::npos) {
        size_t p = g_out[i].rfind('|');
        return std::stol(g_out[i].substr(p + 1));
      }
    return -1;
  }
};

static const char* NAME[4] = {"NORTH", "SOUTH", "EAST", "WEST"};
static Direction greenDir(const Sim& s) {
  for (int i = 0; i < 4; ++i) if (s.tc.light[i] == LIGHT_GREEN) return (Direction)i;
  return DIR_NONE;
}

// --------------------------------------------------------------------
static void test_normal_cycle() {
  std::printf("[1] normal cycle N->E->S->W, 25 s green / 3 s yellow / 1 s all-red\n");
  Sim s;
  CHECK(s.L(NORTH) == LIGHT_GREEN && s.L(SOUTH) == LIGHT_RED, "starts NORTH green");
  s.runUntil(24990); CHECK(s.L(NORTH) == LIGHT_GREEN, "north green at 24.99 s");
  s.runUntil(25000); CHECK(s.L(NORTH) == LIGHT_YELLOW, "north yellow at 25 s");
  s.runUntil(28000); CHECK(s.L(NORTH) == LIGHT_RED && greenDir(s) == DIR_NONE, "all red at 28 s");
  s.runUntil(29000); CHECK(s.L(EAST) == LIGHT_GREEN, "east green at 29 s");
  s.runUntil(58000); CHECK(s.L(SOUTH) == LIGHT_GREEN, "south green at 58 s");
  s.runUntil(87000); CHECK(s.L(WEST) == LIGHT_GREEN, "west green at 87 s");
  s.runUntil(116000); CHECK(s.L(NORTH) == LIGHT_GREEN, "north again at 116 s");
  CHECK(s.safetyViolations == 0, "never two directions non-red");
}

// Spec example: SOUTH green with 15 s left, ambulance from NORTH.
static void test_spec_example(FILE* json) {
  std::printf("[2] SOUTH green (15 s left) + ambulance NORTH\n");
  Sim s;
  s.runUntil(68000);                                   // south green since 58 s
  CHECK(s.L(SOUTH) == LIGHT_GREEN && s.tc.remainingMs(s.now) == 15000, "south green, 15 s left");
  size_t mark = g_out.size();
  s.send("EMERGENCY|AMBULANCE|NORTH|0.91");
  CHECK(s.L(SOUTH) == LIGHT_YELLOW, "south YELLOW immediately");
  CHECK(s.L(NORTH) == LIGHT_RED && s.L(EAST) == LIGHT_RED && s.L(WEST) == LIGHT_RED, "others red");
  s.runUntil(79990); CHECK(s.L(SOUTH) == LIGHT_YELLOW, "south still yellow at 11.99 s");
  s.runUntil(80000); CHECK(s.L(SOUTH) == LIGHT_RED && greenDir(s) == DIR_NONE, "south RED after exactly 12 s -> all red");
  s.runUntil(82000); CHECK(s.L(NORTH) == LIGHT_GREEN, "NORTH GREEN after 2 s all-red");
  long yellowAt = s.eventTime("EMERGENCY_YELLOW|SOUTH", mark);
  long allRedAt = s.eventTime("EMERGENCY_ALL_RED", mark);
  long greenAt = s.eventTime("EMERGENCY_GREEN|NORTH", mark);
  s.runUntil(140000);                                  // ambulance still passing
  CHECK(s.L(NORTH) == LIGHT_GREEN && s.tc.mode == EMERGENCY_GREEN, "green NOT limited to 12 s (58 s later still green)");
  s.send("CLEARING|AMBULANCE|NORTH");
  CHECK(s.tc.mode == EMERGENCY_CLEARANCE && s.L(NORTH) == LIGHT_GREEN, "clearance state keeps green");
  s.run(3000);
  s.send("CLEAR|AMBULANCE|NORTH");
  CHECK(s.tc.mode == EMERGENCY_COMPLETE, "complete after CLEAR");
  long clearAt = (long)s.now;
  s.run(2000); CHECK(s.L(NORTH) == LIGHT_YELLOW, "north yellow (normal 3 s) after complete");
  s.run(3000); CHECK(greenDir(s) == DIR_NONE, "all red 1 s");
  s.run(1000);
  CHECK(s.L(SOUTH) == LIGHT_GREEN && s.tc.mode == NORMAL_TRAFFIC, "SOUTH green RESTORED");
  CHECK(s.tc.remainingMs(s.now) == 15000, "with its saved 15 s remaining");
  long restoredAt = (long)s.now;
  s.run(15000); CHECK(s.L(SOUTH) == LIGHT_YELLOW, "normal cycle continues");
  CHECK(s.safetyViolations == 0, "safety invariant held");
  std::fprintf(json,
    "  \"spec_example\": {\"emergency_received_ms\": 68000, \"yellow_start_ms\": %ld, "
    "\"all_red_start_ms\": %ld, \"emergency_green_start_ms\": %ld, \"clear_received_ms\": %ld, "
    "\"normal_restored_ms\": %ld, \"restored_direction\": \"SOUTH\", \"restored_remaining_ms\": 15000},\n",
    yellowAt, allRedAt, greenAt, clearAt, restoredAt);
}

static void test_already_green(FILE* json) {
  std::printf("[3] ambulance direction already GREEN\n");
  Sim s;
  s.runUntil(5000);
  s.send("EMERGENCY|AMBULANCE|NORTH|0.88");
  CHECK(s.L(NORTH) == LIGHT_GREEN && s.tc.mode == EMERGENCY_GREEN, "north stays green, no yellow");
  bool sawYellow = false;
  for (auto& l : g_out) if (l.find("EMERGENCY_YELLOW") != std::string::npos) sawYellow = true;
  CHECK(!sawYellow, "no yellow->green detour");
  s.runUntil(60000);
  CHECK(s.L(NORTH) == LIGHT_GREEN, "still green at 60 s (normal 25 s timer suspended)");
  s.send("CLEAR|AMBULANCE|NORTH");
  s.run(2000);
  CHECK(s.L(NORTH) == LIGHT_GREEN && s.tc.mode == NORMAL_TRAFFIC, "normal resumes, north green continues");
  CHECK(s.tc.remainingMs(s.now) == 20000, "with saved 20 s remaining");
  CHECK(s.safetyViolations == 0, "safety invariant held");
  std::fprintf(json, "  \"already_green\": {\"yellow_used\": %s, \"restored_remaining_ms\": %lu},\n",
               sawYellow ? "true" : "false", (unsigned long)s.tc.remainingMs(s.now));
}

static void test_every_direction(FILE* json) {
  std::printf("[4] ambulance from each direction while NORTH is green\n");
  std::fprintf(json, "  \"each_direction\": [\n");
  for (int d = 0; d < 4; ++d) {
    Sim s;
    s.runUntil(10000);                               // NORTH green, 15 s left
    char cmd[64];
    std::snprintf(cmd, sizeof cmd, "EMERGENCY|AMBULANCE|%s|0.90", NAME[d]);
    size_t mark = g_out.size();
    s.send(cmd);
    long start = 10000;
    uint32_t guard = 0;
    while (!(s.tc.mode == EMERGENCY_GREEN) && guard++ < 5000) s.run(10);
    long green = (long)s.now;
    bool onlyOne = true;
    for (int i = 0; i < 4; ++i) if (i != d && s.tc.light[i] != LIGHT_RED) onlyOne = false;
    CHECK(s.tc.light[d] == LIGHT_GREEN && onlyOne, "ambulance direction green, all others red");
    long expected = (d == NORTH) ? 0 : 14000;
    CHECK(green - start == expected, "transition time (0 if already green, else 12 s + 2 s)");
    s.send((std::string("CLEAR|AMBULANCE|") + NAME[d]).c_str());
    s.run(10000);
    CHECK(s.tc.mode == NORMAL_TRAFFIC, "back to normal");
    CHECK(s.safetyViolations == 0, "safety invariant held");
    std::fprintf(json, "    {\"direction\": \"%s\", \"green_was\": \"NORTH\", \"detection_to_green_ms\": %ld}%s\n",
                 NAME[d], green - start, d < 3 ? "," : "");
    (void)mark;
  }
  std::fprintf(json, "  ],\n");
}

static void test_fifo(FILE* json) {
  std::printf("[5] two ambulances: first-detected-first-served\n");
  Sim s;
  s.runUntil(30000);                                 // EAST green since 29 s
  s.send("EMERGENCY|AMBULANCE|NORTH|0.90");
  CHECK(s.lastOut("EVT|EMERGENCY_YELLOW|EAST"), "east yellows for north");
  s.run(3000);
  s.send("EMERGENCY|AMBULANCE|WEST|0.95");
  CHECK(s.lastOut("ACK|QUEUED|WEST"), "WEST queued, does not interrupt NORTH");
  s.send("EMERGENCY|AMBULANCE|WEST|0.95");
  CHECK(s.lastOut("ACK|DUPLICATE|WEST"), "duplicate WEST ignored");
  s.send("EMERGENCY|AMBULANCE|NORTH|0.97");
  CHECK(s.lastOut("ACK|DUPLICATE|NORTH"), "duplicate NORTH ignored");
  s.runUntil(44000);
  CHECK(s.L(NORTH) == LIGHT_GREEN && s.L(WEST) == LIGHT_RED, "NORTH served first");
  s.runUntil(60000);
  size_t mark = g_out.size();
  s.send("CLEAR|AMBULANCE|NORTH");
  s.run(2000);
  CHECK(s.L(NORTH) == LIGHT_YELLOW, "north yellows 12 s for queued WEST");
  s.run(12000); s.run(2000);
  CHECK(s.L(WEST) == LIGHT_GREEN, "then WEST green");
  long westGreen = s.eventTime("EMERGENCY_GREEN|WEST", mark);
  s.send("CLEAR|AMBULANCE|WEST");
  s.run(2000 + 3000 + 1000);
  CHECK(s.L(EAST) == LIGHT_GREEN && s.tc.mode == NORMAL_TRAFFIC, "saved EAST green restored after both");
  CHECK(s.tc.remainingMs(s.now) == 24000, "east keeps its saved 24 s");
  CHECK(s.safetyViolations == 0, "safety invariant held");
  std::fprintf(json, "  \"fifo\": {\"order\": [\"NORTH\", \"WEST\"], \"west_green_after_north_clear_ms\": %ld},\n",
               westGreen - 60000);
}

static void test_malformed(FILE* json) {
  std::printf("[6] malformed / invalid commands\n");
  const char* bad[] = {
    "", "   ", "HELLO", "EMERGENCY", "EMERGENCY|AMBULANCE|NORTHEAST|0.9",
    "EMERGENCY|CAR|NORTH|0.9", "EMERGENCY|AMBULANCE|NORTH", "EMERGENCY|AMBULANCE|NORTH|1.5",
    "EMERGENCY|AMBULANCE|NORTH|abc", "EMERGENCY|AMBULANCE|NORTH|0.9|EXTRA", "|||",
    "EMERGENCY||NORTH|0.9", "CLEAR|AMBULANCE|EAST", "CLEAR|AMBULANCE", "EMERGENCY|AMBULANCE|NORTH|-0.5",
    "EMERGENCY|AMBULANCE|NORTH|0.9.1", "\x01\x02\x03",
    "EMERGENCY|AMBULANCE|NORTH|0.9999999999999999999999999999999999999999999999999999999999999999999",
  };
  int n = sizeof(bad) / sizeof(bad[0]), rejected = 0;
  for (int i = 0; i < n; ++i) {
    Sim s;
    s.runUntil(5000);
    size_t before = g_out.size();
    s.send(bad[i]);
    bool unchanged = s.tc.mode == NORMAL_TRAFFIC && s.L(NORTH) == LIGHT_GREEN;
    bool errOrSilent = g_out.size() == before || s.lastOut("ERR|");
    if (unchanged && errOrSilent) rejected++;
    else std::printf("  not rejected: '%s'\n", bad[i]);
  }
  CHECK(rejected == n, "all malformed commands rejected without state change");
  Sim s;
  s.send("emergency|ambulance|west|0.80\r");
  CHECK(s.tc.mode != NORMAL_TRAFFIC && s.tc.emergencyDir == WEST, "lower-case + CR accepted");
  s = Sim();
  s.send("PING"); CHECK(s.lastOut("PONG"), "PING -> PONG");
  std::fprintf(json, "  \"malformed\": {\"tested\": %d, \"rejected_safely\": %d},\n", n, rejected);
}

static void test_failsafe_and_edge(FILE* json) {
  std::printf("[7] failsafe, CLEAR during yellow, emergency during all-red gap\n");
  Sim s;
  s.runUntil(40000);                                // EAST green
  s.send("EMERGENCY|AMBULANCE|SOUTH|0.9");
  s.runUntil(54000);
  CHECK(s.L(SOUTH) == LIGHT_GREEN, "south green");
  s.runUntil(54000 + 179990);
  CHECK(s.L(SOUTH) == LIGHT_GREEN, "still green just before failsafe");
  s.run(20);
  CHECK(s.eventTime("TIMEOUT|SOUTH") >= 0, "failsafe TIMEOUT event after 180 s without CLEAR");

  Sim c;
  c.runUntil(10000);
  c.send("EMERGENCY|AMBULANCE|EAST|0.9");
  c.run(4000);
  c.send("CLEAR|AMBULANCE|EAST");
  c.run(8000);
  CHECK(c.L(NORTH) == LIGHT_RED, "yellow completed its full 12 s even after CLEAR");
  c.run(2000 + 10);
  bool eastGreen = false;
  for (auto& l : g_out) if (l.find("EMERGENCY_GREEN|EAST") != std::string::npos) eastGreen = true;
  CHECK(!eastGreen, "no ambulance green after CLEAR during transition");
  c.run(3000);
  CHECK(c.tc.mode == NORMAL_TRAFFIC, "back to normal");

  Sim g;
  g.runUntil(28500);                                // normal all-red gap (28-29 s)
  g.send("EMERGENCY|AMBULANCE|WEST|0.9");
  CHECK(g.tc.mode == EMERGENCY_ALL_RED, "no yellow needed when everything is red");
  g.run(2000);
  CHECK(g.L(WEST) == LIGHT_GREEN, "west green after 2 s");
  CHECK(s.safetyViolations + c.safetyViolations + g.safetyViolations == 0, "safety invariant held");
  std::fprintf(json, "  \"failsafe_ms\": %lu\n", (unsigned long)EMERGENCY_FAILSAFE_MS);
}

int main() {
  FILE* json = std::fopen("firmware_test_results.json", "w");
  std::fprintf(json, "{\n");
  test_normal_cycle();
  test_spec_example(json);
  test_already_green(json);
  test_every_direction(json);
  test_fifo(json);
  test_malformed(json);
  test_failsafe_and_edge(json);
  std::fprintf(json, ", \"checks_passed\": %d, \"checks_failed\": %d\n}\n", g_pass, g_fail);
  std::fclose(json);
  std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
