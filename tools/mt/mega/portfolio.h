#pragma once
#include <cstdint>

// Suppress probes after repeated failures, never certify a value by history.
struct Portfolio {
  std::uint8_t misses = 0;
  std::uint8_t cooldown = 0;
  bool probe() {
    if (cooldown == 0) return true;
    --cooldown;
    return false;
  }
  void observe(bool accepted) {
    if (accepted) misses = 0;
    else if (++misses == 4) {
      cooldown = 64;
      misses = 0;
    }
  }
};
