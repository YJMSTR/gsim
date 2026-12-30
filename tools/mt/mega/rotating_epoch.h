#pragma once

#include <cstdint>

// The saturated backoff plus the 32-sample trial spans 993 steps, so trial
// windows rotate by 31 steps relative to a 1024-step period instead of locking
// onto one phase. A positive decision only gates an attempt; callers must still
// validate hits.
struct RotatingEpoch {
  static constexpr unsigned period = 1024, samples = 32;
  static constexpr unsigned max_wait = 961;
  static constexpr unsigned saturated_cycle = max_wait + samples;  // 993

  std::uint16_t position = 0;
  std::uint8_t hits = 0, misses = 0;
  bool enabled = false;
  unsigned wait = samples, skip_remaining = 0;

  void stagger(unsigned task) {
    // Distribute initial probes across the period. Count only real probes.
    unsigned phase = (period - (task * 613u % period)) % period;
    if (phase && phase < samples) phase = samples;
    position = 0;
    hits = misses = 0;
    enabled = false;
    wait = samples;
    skip_remaining = phase ? period - phase : 0;
  }

  bool probe() {
    if (enabled) return true;
    if (skip_remaining) {
      --skip_remaining;
      return false;
    }
    if (position == 0) hits = misses = 0;
    ++position;
    return true;
  }

  void observe(bool hit) {
    if (enabled) {
      if (hit) {
        misses = 0;
      } else if (++misses == 4) {
        // Re-enter the sampling trial on the very next step.
        enabled = false;
        position = 0;
        hits = misses = 0;
        skip_remaining = 0;
      }
    } else if (position != 0 && position <= samples) {
      hits += hit;
      if (position == samples) {
        position = 0;
        if (hits >= samples / 2) {
          enabled = true;
          wait = samples;
        } else {
          skip_remaining = wait;
          wait = wait * 2 > max_wait ? max_wait : wait * 2;
        }
      }
    }
  }
};
