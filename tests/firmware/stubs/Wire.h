#pragma once
#include "Arduino.h"
struct TwoWire { void begin(int, int) {} };
extern TwoWire Wire;
