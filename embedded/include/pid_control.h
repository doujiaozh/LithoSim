/* pid_control.h - integer-only servo controller for the LithoSim stage.
 *
 * This is the embedded twin of lithosim_core/control.py.  It implements, with
 * 32/64-bit integers only:
 *
 *   - the discrete PID feedback law                       pid_control_step()
 *   - the velocity-scheduled S-curve reference profile     servo_profile_*
 *   - the mass / damping feedforward term                  servo_feedforward()
 *     (the caller adds it to the PID output, exactly like StageController)
 *
 * Fixed-point conventions (all values are signed integers, 1 LSB noted):
 *
 *   position       Q17 nanometre      2^-17 nm  ~ 7.6e-21 m
 *   velocity       Q17 nm per cycle   one cycle = 4 us
 *   acceleration   Q17 nm per cycle^2
 *   force          Q20 newton         2^-20 N
 *   time           Q16 cycles         one cycle = 4 us
 *
 * The position accumulator of the plant is kept in Q18 so that the
 * "0.5 * a * dt^2" term of the trapezoidal integration is exact; the PID
 * therefore receives the measured position shifted left by one bit.
 *
 * Nothing in this module calls a floating point routine.  There are no
 * __aeabi_* software-float helpers in the resulting firmware.
 */
#ifndef PID_CONTROL_H
#define PID_CONTROL_H

#include <stdint.h>

/* --- unit helpers -------------------------------------------------------- */

#define FX_POS_SHIFT 17
#define FX_FORCE_SHIFT 20
#define FX_TIME_SHIFT 16

#define FX_POS_FROM_NM(nm) ((int64_t)(nm) << FX_POS_SHIFT)
#define FX_POS_TO_NM_Q16(pos) ((pos) << (16 - FX_POS_SHIFT)) /* Q16 nm */

/* --- controller units ---------------------------------------------------- */

typedef int64_t fx_pos_t;   /* Q17 nm            */
typedef int64_t fx_vel_t;   /* Q17 nm / cycle    */
typedef int64_t fx_acc_t;   /* Q17 nm / cycle^2  */
typedef int64_t fx_force_t; /* Q20 N             */

/* One point of the reference profile, all three derivatives at once. */
typedef struct {
    fx_pos_t x;
    fx_vel_t v;
    fx_acc_t a;
} FxState;

/* Operating point of the motion stage, expressed in the integer units above.
 * The values are stored pre-scaled so the control loop does no conversion. */
typedef struct {
    int32_t kp_q32;    /* proportional gain,  Q32 force LSB per pos LSB   */
    int32_t ki_q32;    /* integral gain,      Q32 force LSB per pos LSB   */
    int32_t kd;        /* derivative gain,    force LSB per pos LSB/cycle */
    int32_t c_damp_q20; /* damping c*v term,   2^20 force LSB per vel LSB */
    int32_t m_ff;      /* mass feedforward,   force LSB per accel LSB     */
    int64_t integral_limit; /* anti-windup clamp on the integral sum      */
    int64_t force_limit;    /* actuator saturation, force LSB             */
} PidGains;

typedef struct {
    PidGains gains;
    int64_t integral;
    fx_force_t last_force;
} PidController;

/* Maximum position error presented to the PID.  256 nm in Q18 units.  The
 * real controller never sees a larger error because the amplifier faults
 * long before that.  The clamp also bounds the 32x64 product below. */
#define PID_ERROR_CLAMP ((int64_t)1 << 26)

/* Integral saturation guard.  Above 3.3e13 Q18*cycles the integral term alone
 * already commands more than the 600 N force limit, so the exact value beyond
 * this point cannot influence the output; clamping here keeps the
 * integral * ki32 product inside int64. */
#define PID_KI_SAT_UNITS 33000000000000LL

void pid_control_init(PidController *ctrl, const PidGains *gains);
void pid_control_reset(PidController *ctrl);

/* Evaluate one servo cycle of the compensator.
 *
 *   feedforward  ff        : m*a_ff + c*v_ff comes from the profile
 *   reference    ref       : x/v of the profile at the sample instant
 *   measured     x2        : plant position in Q18 units
 *   measured     v         : plant velocity in Q17 units per cycle
 *
 * Returns the force command in Q20 newtons, saturated to gains->force_limit.
 */
fx_force_t pid_control_step(PidController *ctrl, fx_force_t feedforward,
                            const FxState *ref, int64_t x2, fx_vel_t v);

/* --- S-curve trajectory --------------------------------------------------- */

typedef enum {
    SERVO_PHASE_ACCEL = 0,
    SERVO_PHASE_CRUISE = 1,
    SERVO_PHASE_DECEL = 2,
    SERVO_PHASE_SETTLE = 3,
    SERVO_PHASE_DONE = 4
} ServoPhase;

typedef struct {
    int64_t distance;        /* commanded move, Q17 nm                     */
    fx_vel_t vp;             /* peak velocity, Q17 nm/cycle                */
    int64_t ta_q16;          /* accel/decel duration, Q16 cycles           */
    int64_t cruise_q16;      /* constant velocity duration, Q16 cycles     */
    int64_t t1_q16;          /* end of acceleration                        */
    int64_t move_q16;        /* end of deceleration                        */
    int64_t total_q16;       /* end of the whole profile                   */
    fx_vel_t amp;            /* vp * ta / 2pi, the sine amplitude term     */
    fx_acc_t accel_peak_q16; /* 0.5 * vp * pi / ta in Q16 units            */
    int64_t inv_ta_q56;      /* 2^56 / ta, turns t into a BAM phase        */
    ServoPhase phase;
} SCurveProfile;

/* Build a trapezoidal S-curve.  accel_cycles / settle_cycles are measured in
 * servo cycles (4 us); distance and vp in the units above. */
void servo_profile_init(SCurveProfile *profile, int64_t distance,
                        fx_vel_t vp, uint32_t accel_cycles,
                        uint32_t settle_cycles);

/* Position/velocity/acceleration of the profile at time t (Q16 cycles). */
void servo_profile_eval(const SCurveProfile *profile, int64_t t_q16,
                        FxState *out);

ServoPhase servo_profile_phase(const SCurveProfile *profile, int64_t t_q16);

/* Viscous damping force c*v, Q20 N.  Shared by the feedforward path and by
 * the plant model, so both use exactly the same rounding.  One velocity LSB
 * is 1.9073e-9 m/s and one force LSB is 2^-20 N, hence
 *     c_damp_q20 = c[N/(m/s)] * 2^20 / (2^17 * 4e-6 * 1e9) = c * 2097.15.
 */
fx_force_t fx_damping_force(int32_t c_damp_q20, fx_vel_t v);

/* Feedforward force for a profile state, Q20 N. */
fx_force_t servo_feedforward(const PidGains *gains, const FxState *ref);

#endif /* PID_CONTROL_H */
