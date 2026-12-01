// =====================================================================
// GreenCorridor - traffic controller state machine (pure C++)
//
// This file has NO Arduino dependencies on purpose: the exact same code
// is compiled into the ESP32 sketch AND into a PC test program
// (tests/firmware/test_traffic_logic.cpp) so its timing can be tested
// without hardware.
//
// ONE source of truth: TrafficController::light[] is the only place
// where the four signal heads are decided. The sketch only copies it
// to the GPIO pins and the OLED.
//
// States (Mode):
//   NORMAL_TRAFFIC               fixed cycle N -> E -> S -> W
//   EMERGENCY_TRANSITION_YELLOW  the direction that was GREEN shows
//                                YELLOW for exactly 12 s
//   EMERGENCY_ALL_RED            everything RED (2 s safety gap)
//   EMERGENCY_GREEN              ambulance direction GREEN, all others
//                                RED, until CLEAR arrives (no fixed time)
//   EMERGENCY_CLEARANCE          same lights; laptop reports the ambulance
//                                is no longer seen and is waiting 3 s
//   EMERGENCY_COMPLETE           2 s "EMERGENCY COMPLETE" message
//   RETURN_TO_NORMAL             safe yellow/all-red, then the saved
//                                normal phase is restored
// =====================================================================
#pragma once

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config_esp32.h"

enum Light : uint8_t { LIGHT_RED = 0, LIGHT_YELLOW = 1, LIGHT_GREEN = 2 };
enum Direction : int8_t { DIR_NONE = -1, NORTH = 0, SOUTH = 1, EAST = 2, WEST = 3 };

enum Mode : uint8_t {
  NORMAL_TRAFFIC,
  EMERGENCY_TRANSITION_YELLOW,
  EMERGENCY_ALL_RED,
  EMERGENCY_GREEN,
  EMERGENCY_CLEARANCE,
  EMERGENCY_COMPLETE,
  RETURN_TO_NORMAL
};

enum NormalPhase : uint8_t { PHASE_GREEN, PHASE_YELLOW, PHASE_ALL_RED };

static const char* const DIR_NAMES[4] = {"NORTH", "SOUTH", "EAST", "WEST"};
static const char* const MODE_NAMES[7] = {
  "NORMAL_TRAFFIC", "EMERGENCY_YELLOW", "EMERGENCY_ALL_RED", "EMERGENCY_GREEN",
  "EMERGENCY_CLEARANCE", "EMERGENCY_COMPLETE", "RETURN_TO_NORMAL"};

// Normal cycle order (clockwise): NORTH, EAST, SOUTH, WEST
static const Direction CYCLE[4] = {NORTH, EAST, SOUTH, WEST};

typedef void (*EmitFn)(const char* line);

class TrafficController {
 public:
  Light light[4];

  // --- read-only state for the display --------------------------------
  Mode mode = NORMAL_TRAFFIC;
  Direction emergencyDir = DIR_NONE;     // ambulance direction being served
  Direction yellowDir = DIR_NONE;        // direction doing the 12 s yellow
  NormalPhase phase = PHASE_GREEN;
  uint8_t cycleIndex = 0;

  void begin(uint32_t now, EmitFn emitFn) {
    emit_ = emitFn;
    queueCount_ = 0;
    mode = NORMAL_TRAFFIC;
    startNormalPhase(0, PHASE_GREEN, NORMAL_GREEN_MS, now);
    event("NORMAL", CYCLE[cycleIndex], now);
  }

  Direction normalDirection() const { return CYCLE[cycleIndex]; }

  // milliseconds left in the current timed state (0 if untimed)
  uint32_t remainingMs(uint32_t now) const {
    if (!timed_) return 0;
    uint32_t elapsed = now - stateStart_;
    return elapsed >= stateDuration_ ? 0 : stateDuration_ - elapsed;
  }

  uint8_t queueCount() const { return queueCount_; }
  Direction queueAt(uint8_t i) const { return i < queueCount_ ? queue_[i] : DIR_NONE; }

  // ===================================================================
  // Called every loop()
  // ===================================================================
  void tick(uint32_t now) {
    switch (mode) {
      case NORMAL_TRAFFIC:
        if (expired(now)) advanceNormal(now);
        break;

      case EMERGENCY_TRANSITION_YELLOW:
        if (expired(now)) {                       // 12 s are over
          setAllRed();
          yellowDir = DIR_NONE;
          enter(EMERGENCY_ALL_RED, EMERGENCY_ALL_RED_MS, now);
          event("EMERGENCY_ALL_RED", emergencyDir, now);
        }
        break;

      case EMERGENCY_ALL_RED:
        if (expired(now)) {
          if (clearRequested_) {                  // ambulance gone during transition
            clearRequested_ = false;
            enterComplete(now);
          } else {
            giveEmergencyGreen(now);
          }
        }
        break;

      case EMERGENCY_GREEN:
      case EMERGENCY_CLEARANCE:
        // No timer: waits for CLEAR. Failsafe only if the laptop is lost.
        if (now - greenStart_ >= EMERGENCY_FAILSAFE_MS) {
          event("TIMEOUT", emergencyDir, now);
          enterComplete(now);
        }
        break;

      case EMERGENCY_COMPLETE:
        if (expired(now)) afterComplete(now);
        break;

      case RETURN_TO_NORMAL:
        if (expired(now)) {
          if (returnStep_ == 0) {                 // yellow finished -> all red
            setAllRed();
            returnStep_ = 1;
            enter(RETURN_TO_NORMAL, NORMAL_ALL_RED_MS, now);
          } else {
            restoreNormal(now);
          }
        }
        break;
    }
  }

  // ===================================================================
  // Serial command handling. Never crashes on bad input.
  // ===================================================================
  void handleLine(const char* raw, uint32_t now) {
    char line[72];
    size_t n = 0;
    for (const char* p = raw; *p && n < sizeof(line) - 1; ++p) {
      if (*p == '\r' || *p == '\n') continue;
      line[n++] = (char)toupper((unsigned char)*p);
    }
    line[n] = '\0';
    trim(line);
    if (line[0] == '\0') return;                  // empty line: ignore

    char* field[6] = {0};
    int count = split(line, field, 6);

    if (strcmp(field[0], "PING") == 0 && count == 1) { out("PONG"); return; }
    if (strcmp(field[0], "STATUS") == 0 && count == 1) { status(now); return; }

    bool isEmergency = strcmp(field[0], "EMERGENCY") == 0;
    bool isClear = strcmp(field[0], "CLEAR") == 0;
    bool isClearing = strcmp(field[0], "CLEARING") == 0;
    bool isPresent = strcmp(field[0], "PRESENT") == 0;
    if (!isEmergency && !isClear && !isClearing && !isPresent) {
      err("UNKNOWN_COMMAND", field[0]);
      return;
    }
    int expected = isEmergency ? 4 : 3;
    if (count != expected) { err("BAD_FORMAT", isEmergency ? "EMERGENCY|AMBULANCE|DIR|CONF" : "CMD|AMBULANCE|DIR"); return; }
    if (strcmp(field[1], "AMBULANCE") != 0) { err("BAD_EVENT", field[1]); return; }
    Direction dir = parseDirection(field[2]);
    if (dir == DIR_NONE) { err("BAD_DIRECTION", field[2]); return; }

    if (isEmergency) {
      if (!validConfidence(field[3])) { err("BAD_CONFIDENCE", field[3]); return; }
      requestEmergency(dir, now);
    } else if (isClear) {
      requestClear(dir, now);
    } else if (isClearing) {
      if (emergencyDir == dir && mode == EMERGENCY_GREEN) {
        enter(EMERGENCY_CLEARANCE, 0, now, false);
        event("EMERGENCY_CLEARANCE", dir, now);
      }
    } else if (isPresent) {
      if (emergencyDir == dir && mode == EMERGENCY_CLEARANCE) {
        enter(EMERGENCY_GREEN, 0, now, false);
        event("EMERGENCY_GREEN", dir, now);
      }
    }
  }

  bool inEmergency() const { return mode != NORMAL_TRAFFIC; }

 private:
  EmitFn emit_ = nullptr;
  uint32_t stateStart_ = 0, stateDuration_ = 0, greenStart_ = 0;
  bool timed_ = false;
  bool clearRequested_ = false;
  uint8_t returnStep_ = 0;

  // saved normal state (taken when the FIRST emergency starts)
  bool saved_ = false;
  uint8_t savedCycleIndex_ = 0;
  NormalPhase savedPhase_ = PHASE_GREEN;
  uint32_t savedRemaining_ = 0;

  // FIFO of waiting emergencies (first-detected-first-served)
  Direction queue_[4];
  uint8_t queueCount_ = 0;

  // ---------------------------------------------------------------- utils
  void out(const char* s) { if (emit_) emit_(s); }

  void err(const char* code, const char* detail) {
    char buf[96];
    snprintf(buf, sizeof(buf), "ERR|%s|%s", code, detail ? detail : "");
    out(buf);
  }

  void ack(const char* what, Direction d) {
    char buf[48];
    snprintf(buf, sizeof(buf), "ACK|%s|%s", what, DIR_NAMES[d]);
    out(buf);
  }

  void event(const char* name, Direction d, uint32_t now) {
    char buf[64];
    snprintf(buf, sizeof(buf), "EVT|%s|%s|%lu", name, d == DIR_NONE ? "-" : DIR_NAMES[d],
             (unsigned long)now);
    out(buf);
  }

  static void trim(char* s) {
    size_t len = strlen(s);
    while (len && (s[len - 1] == ' ' || s[len - 1] == '\t')) s[--len] = '\0';
    size_t start = 0;
    while (s[start] == ' ' || s[start] == '\t') start++;
    if (start) memmove(s, s + start, len - start + 1);
  }

  static int split(char* s, char** field, int maxFields) {
    int count = 0;
    field[count++] = s;
    for (char* p = s; *p; ++p) {
      if (*p == '|') {
        *p = '\0';
        if (count >= maxFields) return maxFields + 1;   // too many fields
        field[count++] = p + 1;
      }
    }
    return count;
  }

  static Direction parseDirection(const char* s) {
    for (int i = 0; i < 4; ++i) if (strcmp(s, DIR_NAMES[i]) == 0) return (Direction)i;
    return DIR_NONE;
  }

  static bool validConfidence(const char* s) {
    if (!s || !*s || strlen(s) > 6) return false;
    int dots = 0;
    for (const char* p = s; *p; ++p) {
      if (*p == '.') { if (++dots > 1) return false; }
      else if (!isdigit((unsigned char)*p)) return false;
    }
    double v = atof(s);
    return v >= 0.0 && v <= 1.0;
  }

  bool expired(uint32_t now) const { return timed_ && (now - stateStart_ >= stateDuration_); }

  void enter(Mode m, uint32_t duration, uint32_t now, bool timed = true) {
    mode = m;
    stateStart_ = now;
    stateDuration_ = duration;
    timed_ = timed;
  }

  void setAllRed() { for (int i = 0; i < 4; ++i) light[i] = LIGHT_RED; }

  // ---------------------------------------------------------------- normal
  void startNormalPhase(uint8_t idx, NormalPhase ph, uint32_t duration, uint32_t now) {
    cycleIndex = idx;
    phase = ph;
    setAllRed();
    if (ph == PHASE_GREEN) light[CYCLE[idx]] = LIGHT_GREEN;
    if (ph == PHASE_YELLOW) light[CYCLE[idx]] = LIGHT_YELLOW;
    enter(NORMAL_TRAFFIC, duration, now);
  }

  void advanceNormal(uint32_t now) {
    if (phase == PHASE_GREEN) {
      startNormalPhase(cycleIndex, PHASE_YELLOW, NORMAL_YELLOW_MS, now);
    } else if (phase == PHASE_YELLOW) {
      startNormalPhase(cycleIndex, PHASE_ALL_RED, NORMAL_ALL_RED_MS, now);
    } else {
      startNormalPhase((cycleIndex + 1) % 4, PHASE_GREEN, NORMAL_GREEN_MS, now);
      event("NORMAL", CYCLE[cycleIndex], now);
    }
  }

  // ------------------------------------------------------------- emergency
  void requestEmergency(Direction dir, uint32_t now) {
    if (inEmergency() && mode != RETURN_TO_NORMAL) {
      if (dir == emergencyDir) { ack("DUPLICATE", dir); return; }
      for (uint8_t i = 0; i < queueCount_; ++i)
        if (queue_[i] == dir) { ack("DUPLICATE", dir); return; }
      if (queueCount_ >= 4) { err("QUEUE_FULL", DIR_NAMES[dir]); return; }
      queue_[queueCount_++] = dir;                // first-detected-first-served
      ack("QUEUED", dir);
      return;
    }
    ack("EMERGENCY", dir);
    startEmergency(dir, now);
  }

  void requestClear(Direction dir, uint32_t now) {
    // Remove from the waiting queue?
    for (uint8_t i = 0; i < queueCount_; ++i) {
      if (queue_[i] == dir) {
        for (uint8_t j = i + 1; j < queueCount_; ++j) queue_[j - 1] = queue_[j];
        queueCount_--;
        ack("CLEAR", dir);
        return;
      }
    }
    if (dir != emergencyDir || !inEmergency() || mode == EMERGENCY_COMPLETE || mode == RETURN_TO_NORMAL) {
      err("NOT_ACTIVE", DIR_NAMES[dir]);
      return;
    }
    ack("CLEAR", dir);
    if (mode == EMERGENCY_GREEN || mode == EMERGENCY_CLEARANCE) {
      enterComplete(now);
    } else {
      // Still in the 12 s yellow / all-red: finish the SAFE transition,
      // then skip the ambulance green (see EMERGENCY_ALL_RED in tick()).
      clearRequested_ = true;
    }
  }

  // Which direction currently shows GREEN or YELLOW (at most one)?
  Direction currentHolder() const {
    for (int i = 0; i < 4; ++i)
      if (light[i] == LIGHT_GREEN || light[i] == LIGHT_YELLOW) return (Direction)i;
    return DIR_NONE;
  }

  void startEmergency(Direction dir, uint32_t now) {
    if (mode == NORMAL_TRAFFIC) {
      // Suspend and SAVE the normal cycle exactly where it was.
      saved_ = true;
      savedCycleIndex_ = cycleIndex;
      savedPhase_ = phase;
      savedRemaining_ = remainingMs(now);
    }
    clearRequested_ = false;
    emergencyDir = dir;
    Direction holder = currentHolder();

    if (holder == dir) {
      // Ambulance direction is already GREEN (or in its normal yellow):
      // no yellow->green detour. Keep/return it GREEN, all others RED.
      giveEmergencyGreen(now);
    } else if (holder != DIR_NONE) {
      // Another direction has GREEN: it goes YELLOW immediately, 12 s.
      setAllRed();
      light[holder] = LIGHT_YELLOW;
      yellowDir = holder;
      enter(EMERGENCY_TRANSITION_YELLOW, EMERGENCY_YELLOW_MS, now);
      event("EMERGENCY_YELLOW", holder, now);
    } else {
      // Everything already RED (normal all-red gap): only the safety gap.
      setAllRed();
      enter(EMERGENCY_ALL_RED, EMERGENCY_ALL_RED_MS, now);
      event("EMERGENCY_ALL_RED", dir, now);
    }
  }

  void giveEmergencyGreen(uint32_t now) {
    setAllRed();
    light[emergencyDir] = LIGHT_GREEN;
    yellowDir = DIR_NONE;
    greenStart_ = now;
    enter(EMERGENCY_GREEN, 0, now, false);        // untimed: waits for CLEAR
    event("EMERGENCY_GREEN", emergencyDir, now);
  }

  void enterComplete(uint32_t now) {
    enter(EMERGENCY_COMPLETE, EMERGENCY_COMPLETE_MS, now);
    event("EMERGENCY_COMPLETE", emergencyDir, now);
  }

  void afterComplete(uint32_t now) {
    if (queueCount_ > 0) {                        // next ambulance, FIFO
      Direction next = queue_[0];
      for (uint8_t j = 1; j < queueCount_; ++j) queue_[j - 1] = queue_[j];
      queueCount_--;
      ack("EMERGENCY", next);
      startEmergency(next, now);                  // current green -> 12 s yellow
      return;
    }
    // Continuing the SAME green that was interrupted? Then no yellow.
    Direction holder = currentHolder();
    if (saved_ && savedPhase_ == PHASE_GREEN && holder == CYCLE[savedCycleIndex_]) {
      restoreNormal(now);
      return;
    }
    enter(RETURN_TO_NORMAL, 0, now);
    event("RETURN_TO_NORMAL", emergencyDir, now);
    if (holder != DIR_NONE) {                     // emergency green -> yellow 3 s
      setAllRed();
      light[holder] = LIGHT_YELLOW;
      returnStep_ = 0;
      enter(RETURN_TO_NORMAL, NORMAL_YELLOW_MS, now);
    } else {
      setAllRed();
      returnStep_ = 1;
      enter(RETURN_TO_NORMAL, NORMAL_ALL_RED_MS, now);
    }
  }

  void restoreNormal(uint32_t now) {
    emergencyDir = DIR_NONE;
    yellowDir = DIR_NONE;
    if (saved_ && savedPhase_ == PHASE_GREEN) {
      // Resume the interrupted green with the time it still had.
      uint32_t rest = savedRemaining_ < MIN_RESUME_GREEN_MS ? MIN_RESUME_GREEN_MS : savedRemaining_;
      startNormalPhase(savedCycleIndex_, PHASE_GREEN, rest, now);
    } else if (saved_) {
      // It was already in yellow/all-red: that green was finished.
      startNormalPhase((savedCycleIndex_ + 1) % 4, PHASE_GREEN, NORMAL_GREEN_MS, now);
    } else {
      startNormalPhase(0, PHASE_GREEN, NORMAL_GREEN_MS, now);
    }
    saved_ = false;
    event("NORMAL", CYCLE[cycleIndex], now);
  }

  void status(uint32_t now) {
    char buf[96];
    snprintf(buf, sizeof(buf), "STATE|%s|%s|N=%c S=%c E=%c W=%c|Q=%u|REM=%lu",
             MODE_NAMES[mode], emergencyDir == DIR_NONE ? "-" : DIR_NAMES[emergencyDir],
             "RYG"[light[NORTH]], "RYG"[light[SOUTH]], "RYG"[light[EAST]], "RYG"[light[WEST]],
             (unsigned)queueCount_, (unsigned long)remainingMs(now));
    out(buf);
  }
};
