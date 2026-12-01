// Host compile of the sketch: runs setup() and a few thousand loop()s.
#include "Arduino.h"
#include "Wire.h"
SerialStub Serial;
TwoWire Wire;
#include "../../../esp32/greencorridor_esp32/greencorridor_esp32.ino"
int main() { setup(); for (int i = 0; i < 5000; ++i) loop(); return 0; }
