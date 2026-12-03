/* pid_control.c - fixed-point PID, S-curve profile and feedforward. */
#include "pid_control.h"

#include "fxmath.h"

/* round(2^30 / (2*pi)) : converts a velocity ramp into the amplitude of the
 * sine term that makes the acceleration continuous at the corner. */
#define FX_INV_2PI_Q30 170891319L

/* BAM phase for a half turn (pi radians). */
#define FX_BAM_PI 0x80000000UL

/* ------------------------------------------------------------------------- */
/* PID                                                                       */
/* ------------------------------------------------------------------------- */

void pid_control_init(PidController *ctrl, const PidGains *gains)
{
    /* Field by field on purpose: the firmware is linked without libc, so a
     * struct assignment that the compiler lowers to memcpy would not link. */
    ctrl->gains.kp_q32 = gains->kp_q32;
    ctrl->gains.ki_q32 = gains->ki_q32;
    ctrl->gains.kd = gains->kd;
    ctrl->gains.c_damp_q20 = gains->c_damp_q20;
    ctrl->gains.m_ff = gains->m_ff;
    ctrl->gains.integral_limit = gains->integral_limit;
    ctrl->gains.force_limit = gains->force_limit;
    ctrl->integral = 0;
    ctrl->last_force = 0;
}

void pid_control_reset(PidController *ctrl)
{
    ctrl->integral = 0;
    ctrl->last_force = 0;
}

fx_force_t pid_control_step(PidController *ctrl, fx_force_t feedforward,
                            const FxState *ref, int64_t x2, fx_vel_t v)
{
    /* Position error in Q18 (plant accumulator units), velocity error Q17. */
    int64_t err = (ref->x << 1) - x2;
    int64_t verr = ref->v - v;
    int64_t p_term;
    int64_t i_term;
    int64_t d_term;
    int64_t total;

    if (err > PID_ERROR_CLAMP) {
        err = PID_ERROR_CLAMP;
    } else if (err < -PID_ERROR_CLAMP) {
        err = -PID_ERROR_CLAMP;
    }

    /* Integrate before the gain, exactly like control.py: the accumulator
     * holds the integral of the position error, not the force. */
    ctrl->integral += err;
    if (ctrl->integral > ctrl->gains.integral_limit) {
        ctrl->integral = ctrl->gains.integral_limit;
    } else if (ctrl->integral < -ctrl->gains.integral_limit) {
        ctrl->integral = -ctrl->gains.integral_limit;
    }

    if (ctrl->integral > PID_KI_SAT_UNITS) {
        i_term = ctrl->gains.force_limit; /* beyond the actuator anyway */
    } else if (ctrl->integral < -PID_KI_SAT_UNITS) {
        i_term = -ctrl->gains.force_limit;
    } else {
        i_term = (ctrl->integral * ctrl->gains.ki_q32) >> 32;
    }

    p_term = (err * ctrl->gains.kp_q32) >> 32;
    d_term = verr * ctrl->gains.kd;

    total = feedforward + p_term + i_term + d_term;
    if (total > ctrl->gains.force_limit) {
        total = ctrl->gains.force_limit;
    } else if (total < -ctrl->gains.force_limit) {
        total = -ctrl->gains.force_limit;
    }

    ctrl->last_force = total;
    return total;
}

/* ------------------------------------------------------------------------- */
/* S-curve profile                                                           */
/* ------------------------------------------------------------------------- */

void servo_profile_init(SCurveProfile *profile, int64_t distance,
                        fx_vel_t vp, uint32_t accel_cycles,
                        uint32_t settle_cycles)
{
    int64_t ramp = vp * (int64_t)accel_cycles;

    profile->distance = distance;
    profile->ta_q16 = ((int64_t)accel_cycles) << FX_TIME_SHIFT;

    if (distance <= ramp) {
        /* The move is too short to reach vp: pure triangular profile. */
        profile->vp = fx_div64(distance, (int64_t)accel_cycles);
        profile->cruise_q16 = 0;
    } else {
        profile->vp = vp;
        profile->cruise_q16 = fx_div64((distance - ramp) << FX_TIME_SHIFT, vp);
    }

    profile->t1_q16 = profile->ta_q16 + profile->cruise_q16;
    profile->move_q16 = profile->t1_q16 + profile->ta_q16;
    profile->total_q16 = profile->move_q16 +
                         (((int64_t)settle_cycles) << FX_TIME_SHIFT);

    /* amplitude of the sine term: vp * ta / (2*pi), Q17 nm */
    profile->amp = fx_mul_q30(profile->vp * (int64_t)accel_cycles,
                              FX_INV_2PI_Q30);

    /* peak acceleration of the profile: 0.5 * vp * pi / ta.
     * vp*pi is Q(17+30); dividing by 2*ta and shifting by 14 leaves Q16. */
    profile->accel_peak_q16 = (fx_acc_t)(
        fx_div64(profile->vp * (int64_t)FX_PI_Q30,
                 2 * (int64_t)accel_cycles) >> (FX_TIME_SHIFT - 2));

    /* phase(t) = t * 2^31 / ta.  A Q56 reciprocal keeps the inner loop free
     * of division; 56-31 = 25 bits are shifted out afterwards.  The
     * reciprocal error (1e-8 relative) moves the phase by only a few BAM
     * units, which is 1e-8 rad of angle: far below the position LSB. */
    profile->inv_ta_q56 = fx_div64((int64_t)1 << 56, profile->ta_q16);

    profile->phase = SERVO_PHASE_ACCEL;
}

ServoPhase servo_profile_phase(const SCurveProfile *profile, int64_t t_q16)
{
    if (t_q16 < profile->ta_q16) {
        return SERVO_PHASE_ACCEL;
    }
    if (t_q16 < profile->t1_q16) {
        return SERVO_PHASE_CRUISE;
    }
    if (t_q16 < profile->move_q16) {
        return SERVO_PHASE_DECEL;
    }
    if (t_q16 < profile->total_q16) {
        return SERVO_PHASE_SETTLE;
    }
    return SERVO_PHASE_DONE;
}

/* Evaluate the profile at time t (Q16 cycles).
 *
 * acceleration ramp  (0 <= t < ta):
 *     w = pi * t / ta
 *     x = vp*t/2 - amp*sin(w)
 *     v = vp*(1 - cos(w))/2
 *     a = 0.5*vp*pi/ta * sin(w)
 *
 * deceleration ramp  (t1 <= t < t1+ta), u = t - t1:
 *     x = D - vp*ta/2 + vp*u/2 + amp*sin(w)
 *     v = vp*(1 + cos(w))/2
 *     a = -0.5*vp*pi/ta * sin(w)
 *
 * The sine argument is generated straight in binary-angle units: a quarter
 * turn is 2^30, so w = pi*t/ta is simply (t << 31) / ta. */
void servo_profile_eval(const SCurveProfile *profile, int64_t t_q16,
                        FxState *out)
{
    int64_t ta = profile->ta_q16;
    int64_t half_ramp = fx_shift_round(profile->vp * ta, FX_TIME_SHIFT + 1);
    uint32_t phase;
    int32_t sin_w;
    int32_t cos_w;

    if (t_q16 < ta) {
        phase = (uint32_t)((t_q16 * profile->inv_ta_q56) >> 25);
        sin_w = fx_sin_bam(phase);
        cos_w = fx_cos_bam(phase);
        out->x = fx_shift_round(profile->vp * t_q16, FX_TIME_SHIFT + 1)
                 - fx_mul_q30(profile->amp, sin_w);
        out->v = fx_shift_round(profile->vp - fx_mul_q30(profile->vp, cos_w), 1);
        out->a = fx_shift_round((int64_t)profile->accel_peak_q16 * sin_w, 46);
        return;
    }

    if (t_q16 < profile->t1_q16) {
        out->x = half_ramp +
                 fx_shift_round(profile->vp * (t_q16 - ta), FX_TIME_SHIFT);
        out->v = profile->vp;
        out->a = 0;
        return;
    }

    if (t_q16 < profile->move_q16) {
        int64_t u = t_q16 - profile->t1_q16;
        phase = (uint32_t)((u * profile->inv_ta_q56) >> 25);
        sin_w = fx_sin_bam(phase);
        cos_w = fx_cos_bam(phase);
        out->x = profile->distance - half_ramp
                 + fx_shift_round(profile->vp * u, FX_TIME_SHIFT + 1)
                 + fx_mul_q30(profile->amp, sin_w);
        out->v = fx_shift_round(profile->vp + fx_mul_q30(profile->vp, cos_w), 1);
        out->a = -fx_shift_round((int64_t)profile->accel_peak_q16 * sin_w, 46);
        return;
    }

    /* settle and done: hold the target exactly */
    out->x = profile->distance;
    out->v = 0;
    out->a = 0;
}

/* c_damp_q20 is pre-scaled so that (c_damp_q20 * v) >> 20 is the Q20 force. */
fx_force_t fx_damping_force(int32_t c_damp_q20, fx_vel_t v)
{
    return fx_shift_round((int64_t)c_damp_q20 * v, FX_FORCE_SHIFT);
}

fx_force_t servo_feedforward(const PidGains *gains, const FxState *ref)
{
    int64_t accel_term = (int64_t)gains->m_ff * ref->a;
    int64_t damping_term = fx_damping_force(gains->c_damp_q20, ref->v);

    return accel_term + damping_term;
}
