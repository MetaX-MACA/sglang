/* Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved. */
#pragma once
#include <cstdint>
#include <cstring>

#ifndef H3_INLINE
#define H3_INLINE inline
#endif
#ifndef H3_ADD
#define H3_ADD(a, b) ((a) + (b))
#define H3_SUB(a, b) ((a) - (b))
#endif
#ifndef H3_SIGN
H3_INLINE float h3_sign(float value, bool flip) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits ^= (uint32_t)flip << 31;
  std::memcpy(&value, &bits, sizeof(bits));
  return value;
}
#define H3_SIGN(value, flip) h3_sign(value, flip)
#endif

// Same left-associated H4 order, with the single negative operand selected
// by its sign bit instead of four divergent branches across warp lanes.
H3_INLINE float h3_h4(float a, float b, float c, float d, int digit) {
  a = H3_SIGN(a, digit == 3);
  b = H3_SIGN(b, digit == 2);
  c = H3_SIGN(c, digit == 1);
  d = H3_SIGN(d, digit == 0);
  return H3_ADD(H3_ADD(H3_ADD(a, b), c), d);
}
