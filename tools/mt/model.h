#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>

// Generated next to the model objects. The host and the two backends use
// the very same model definition and retain the normal step and reset paths.
#include "model.inc"

using Byte = unsigned char;
using Word = uint64_t;

// Called at the original D-to-Q commit site after synchronous reset. The
// caller has no active dirty bitmap. Keep four cache lines in flight; a
// completely clean group does not need exclusive ownership of any line.
void mtCommitBanks(Byte* __restrict q, const Byte* __restrict d, unsigned bytes) {
  size_t offset = 0;
#ifdef __AVX512F__
  for (; offset + 256 <= bytes; offset += 256) {
    __m512i data[4];
    unsigned changed[4];
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      data[i] = _mm512_loadu_si512(d + offset + 64 * i);
      changed[i] = _mm512_cmpneq_epi64_mask(data[i], _mm512_loadu_si512(q + offset + 64 * i));
    }
    if (!(changed[0] | changed[1] | changed[2] | changed[3])) continue;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      if (changed[i]) _mm512_storeu_si512(q + offset + 64 * i, data[i]);
    }
  }
#endif
  for (; offset + 64 <= bytes; offset += 64) {
    if (std::memcmp(q + offset, d + offset, 64)) std::memcpy(q + offset, d + offset, 64);
  }
  if (offset < bytes) std::memcpy(q + offset, d + offset, bytes - offset);
#ifdef GSIM_MT_CHECK
  if (std::memcmp(q, d, bytes)) std::abort();
#endif
}

// The surrounding bytes may still be produced by other workers. In
// particular a vector load followed by masking is not equivalent here.
struct alignas(64) Line {
  Byte bytes[64];

  Word differences(const Byte* model, Word mask) const {
#ifdef __AVX512BW__
    auto now = _mm512_maskz_loadu_epi8(mask, model);
    return _mm512_mask_cmpneq_epi8_mask(mask, now, _mm512_load_si512(bytes));
#else
    Word result = 0;
    for (Word m = mask; m; m &= m - 1) {
      unsigned bit = __builtin_ctzll(m);
      if (bytes[bit] != model[bit]) result |= m & -m;
    }
    return result;
#endif
  }

  void save(const Byte* model, Word mask) {
#ifdef __AVX512BW__
    _mm512_store_si512(bytes, _mm512_maskz_loadu_epi8(mask, model));
#else
    for (Word m = mask; m; m &= m - 1) {
      unsigned bit = __builtin_ctzll(m);
      bytes[bit] = model[bit];
    }
#endif
  }
};
