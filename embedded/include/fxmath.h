/* fxmath.h - integer-only transcendental helpers for the servo firmware.
 *
 * The real stage controller runs on an MCU without an FPU.  Every routine in
 * this module therefore works on integers only: no <math.h>, no soft-float,
 * no 64-bit floating point helpers pulled in by the linker.
 *
 * Angle representation
 *   fx_sin_bam()/fx_cos_bam() take a 32-bit "binary angle" (BAM) where a full
 *   turn is 2^32.  Wrapping the phase is therefore free.  The returned sine
 *   is Q30 (one LSB = 2^-30, range [-2^30, 2^30]).
 *
 *   The sine itself is a 7-term odd Taylor polynomial evaluated in Q30 with
 *   round-to-nearest fixed-point divisions, giving an absolute error below
 *   1e-9 over the full circle.
 *
 *   fx_tanh_q15() takes a Q16 argument and returns Q15 tanh, using a 257-point
 *   lookup table over [0, 6] with linear interpolation and saturation outside
 *   the table.  Max absolute error is about 5e-5.
 */
#ifndef FXMATH_H
#define FXMATH_H

#include <stdint.h>

#define FX_PI_Q30 3373259426L      /* round(pi * 2^30)            */
#define FX_PI_2_Q30 1686629713L    /* round(pi/2 * 2^30)          */
#define FX_BAM_QUARTER 0x40000000UL
#define FX_BAM_HALF 0x80000000UL

/* sin/cos of a 32-bit binary angle, result Q30. */
int32_t fx_sin_bam(uint32_t phase_bam);
int32_t fx_cos_bam(uint32_t phase_bam);

/* tanh of a Q16 argument, result Q15 in [-32767, 32767]. */
int32_t fx_tanh_q15(int32_t x_q16);

/* (a * b_q30) >> 30 with a split into 16-bit halves so that the 64x32
 * product cannot overflow.  Used for the large trajectory amplitudes. */
int64_t fx_mul_q30(int64_t a, int32_t b_q30);

/* Arithmetic right shift that rounds half away from zero instead of flooring.
 * The control loop uses it wherever a fixed-point product is scaled down: with
 * truncation every such term carries a one-sided bias of up to half an LSB,
 * and the biases add up to a visible tracking offset. */
int64_t fx_shift_round(int64_t value, unsigned shift);

/* Truncating signed 64-bit division built on fx_udivmod64().  Used instead of
 * the "/" operator wherever both operands are 64-bit, because the compiler
 * would otherwise emit __divdi3/__udivdi3 calls into libgcc. */
int64_t fx_div64(int64_t numerator, int64_t denominator);

/* 64-bit integer square root (floor), used for the RMS metric. */
uint64_t fx_isqrt64(uint64_t value);

/* Restoring long division for 64-bit values.  The firmware is linked without
 * libgcc, so the two places that would otherwise pull in __udivdi3 (decimal
 * printing and the Newton square root) use this instead.  remainder may be
 * NULL.  denominator must be non-zero. */
uint64_t fx_udivmod64(uint64_t numerator, uint64_t denominator,
                      uint64_t *remainder);

#endif /* FXMATH_H */
