/* fxmath.c - integer-only sine, cosine, tanh and integer square root. */
#include "fxmath.h"
#include "tanh_table.h"

/* ------------------------------------------------------------------------- */
/* Helpers                                                                   */
/* ------------------------------------------------------------------------- */

/* Round-to-nearest signed division.  C99 truncates toward zero, which would
 * bias every polynomial term toward zero; rounding keeps the sine error at
 * the level of one Q30 LSB instead of several.  Every caller passes a
 * compile-time constant divisor, so the "/" below is expanded into a
 * multiply-high sequence by the compiler and never reaches __divdi3. */
static inline int64_t div_round(int64_t numerator, int64_t denominator)
{
    if (denominator < 0) {
        numerator = -numerator;
        denominator = -denominator;
    }
    if (numerator >= 0) {
        return (numerator + denominator / 2) / denominator;
    }
    return -((-numerator + denominator / 2) / denominator);
}

/* ------------------------------------------------------------------------- */
/* Sine / cosine                                                             */
/* ------------------------------------------------------------------------- */

/* sin(x) for |x| <= pi/2, x in Q30.  Seven odd Taylor terms:
 *
 *   sin(x) = x - x^3/3! + x^5/5! - x^7/7! + ... - x^15/15!
 *
 * Every division is rounded.  With x <= pi/2 the first dropped term is
 * x^17/17! ~ 6e-12, so the polynomial itself is far more accurate than the
 * Q30 representation. */
static int32_t sin_small_q30(int32_t x)
{
    int64_t x2 = ((int64_t)x * (int64_t)x) >> 30; /* Q30 */
    int64_t term = x;                             /* Q30 */
    int64_t sum = term;

    /* term * x2 is Q60; dividing by (2k)(2k+1) * 2^30 keeps the term in Q30.
     * The loop of the textbook version is unrolled so that every divisor is a
     * literal constant: the servo loop calls the sine four times per 4 us
     * cycle, and a generic 64-bit divide would dominate the cycle budget. */
    term = -div_round(term * x2, (int64_t)6 << 30);
    sum += term;
    term = -div_round(term * x2, (int64_t)20 << 30);
    sum += term;
    term = -div_round(term * x2, (int64_t)42 << 30);
    sum += term;
    term = -div_round(term * x2, (int64_t)72 << 30);
    sum += term;
    term = -div_round(term * x2, (int64_t)110 << 30);
    sum += term;
    term = -div_round(term * x2, (int64_t)156 << 30);
    sum += term;
    term = -div_round(term * x2, (int64_t)210 << 30);
    sum += term;
    return (int32_t)sum;
}

int32_t fx_sin_bam(uint32_t phase_bam)
{
    uint32_t quadrant = phase_bam >> 30;
    uint32_t fraction = phase_bam & 0x3fffffffu;
    /* Map the fraction onto [0, pi/2) radians in Q30, rounded. */
    int32_t angle = (int32_t)(((int64_t)fraction * FX_PI_2_Q30
                               + (1L << 29)) >> 30);

    switch (quadrant) {
    case 0u:
        return sin_small_q30(angle);
    case 1u:
        /* sin(pi/2 + a) = cos(a) = sin(pi/2 - a) */
        return sin_small_q30(FX_PI_2_Q30 - angle);
    case 2u:
        /* sin(pi + a) = -sin(a) */
        return -sin_small_q30(angle);
    default:
        /* sin(3pi/2 + a) = -cos(a) = -sin(pi/2 - a) */
        return -sin_small_q30(FX_PI_2_Q30 - angle);
    }
}

int32_t fx_cos_bam(uint32_t phase_bam)
{
    return fx_sin_bam(phase_bam + FX_BAM_QUARTER);
}

/* ------------------------------------------------------------------------- */
/* tanh                                                                      */
/* ------------------------------------------------------------------------- */

int32_t fx_tanh_q15(int32_t x_q16)
{
    uint32_t magnitude;
    uint32_t index;
    uint32_t fraction;
    int32_t y0;
    int32_t y1;
    int32_t result;
    int32_t sign = 1;

    if (x_q16 < 0) {
        sign = -1;
        magnitude = (uint32_t)(-(x_q16 + 1)) + 1u; /* safe for INT32_MIN */
    } else {
        magnitude = (uint32_t)x_q16;
    }

    if (magnitude >= (uint32_t)TANH_TABLE_LIMIT_Q16) {
        return sign * 32767;
    }

    index = magnitude / TANH_TABLE_STEP_Q16; /* 0 .. 255 */
    fraction = magnitude - index * TANH_TABLE_STEP_Q16;
    y0 = tanh_table_q15[index];
    y1 = tanh_table_q15[index + 1u];
    result = y0 + (int32_t)div_round((int64_t)(y1 - y0) * (int64_t)fraction,
                                     TANH_TABLE_STEP_Q16);
    return sign * result;
}

/* ------------------------------------------------------------------------- */
/* Wide Q30 multiply and integer square root                                  */
/* ------------------------------------------------------------------------- */

int64_t fx_mul_q30(int64_t a, int32_t b_q30)
{
    int64_t high = a >> 14;         /* a = high * 2^14 + low */
    int64_t low = a & 0x3fffl;

    return ((high * b_q30) >> 16) + ((low * b_q30) >> 30);
}

int64_t fx_shift_round(int64_t value, unsigned shift)
{
    int64_t half;
    int64_t magnitude;

    if (shift == 0u) {
        return value;
    }
    half = (int64_t)1 << (shift - 1u);
    if (value >= 0) {
        return (value + half) >> shift;
    }
    magnitude = -value;
    return -((magnitude + half) >> shift);
}

int64_t fx_div64(int64_t numerator, int64_t denominator)
{
    uint64_t magnitude_num;
    uint64_t magnitude_den;
    uint64_t quotient;
    int negative;

    if (denominator == 0) {
        return 0;
    }
    negative = ((numerator < 0) != (denominator < 0));
    magnitude_num = (uint64_t)(numerator < 0 ? -numerator : numerator);
    magnitude_den = (uint64_t)(denominator < 0 ? -denominator : denominator);
    quotient = fx_udivmod64(magnitude_num, magnitude_den, 0);
    return negative ? -(int64_t)quotient : (int64_t)quotient;
}

uint64_t fx_isqrt64(uint64_t value)
{
    uint64_t x;
    uint64_t y;

    if (value == 0u) {
        return 0u;
    }
    x = value;
    y = (x >> 1) + 1u;
    while (y < x) {
        x = y;
        y = (x + fx_udivmod64(value, x, 0)) >> 1;
    }
    return x;
}

uint64_t fx_udivmod64(uint64_t numerator, uint64_t denominator,
                      uint64_t *remainder)
{
    uint64_t quotient = 0u;
    uint64_t rest = 0u;
    int shift;

    if (denominator == 0u) {
        if (remainder != 0) {
            *remainder = 0u;
        }
        return 0u;
    }

    for (shift = 63; shift >= 0; shift -= 1) {
        rest = (rest << 1) | ((numerator >> shift) & 1u);
        if (rest >= denominator) {
            rest -= denominator;
            quotient |= (uint64_t)1 << shift;
        }
    }

    if (remainder != 0) {
        *remainder = rest;
    }
    return quotient;
}
