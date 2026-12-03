#pragma once

#include <math.h>

constexpr int QWEN4_DENSE_LIMIT = 4 * 512 + 3;

// Flash-Next stores its inverse frequencies in fp32 and computes its position products in fp32.
__device__ inline void qwen4_rotary_sincos(int position, int frequency_index, int pairs, float theta,
                                           float* sine, float* cosine) {
    const float freq = 1.f / float(pow(double(theta), double(frequency_index) / double(pairs)));
    const double angle = remainder(double(position * freq), 6.2831853071795864769);
    sincosf(float(angle), sine, cosine);
}
