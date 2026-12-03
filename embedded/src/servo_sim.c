/* servo_sim.c - integer plant, disturbance and the 10000-cycle benchmark. */
#include "servo_sim.h"

#include "fxmath.h"

/* ------------------------------------------------------------------------- */
/* Scenario constants.  These are the integer images of the Python defaults  */
/* in lithosim_core/control.py; the comment shows the SI value they encode.  */
/* ------------------------------------------------------------------------- */

#define SIM_DISTANCE_Q17 45875200000000LL /* 0.35 m         */
#define SIM_VP_Q17 314572800LL            /* 0.6 m/s        */
#define SIM_ACCEL_CYCLES 17500u           /* 0.07 s         */
#define SIM_SETTLE_CYCLES 20000u          /* 0.08 s         */

/* PID gains, pre-scaled for the integer units of pid_control.h. */
#define SIM_KP_Q32 1305670058LL  /* 7.6e7 N/m                     */
#define SIM_KI_Q32 137439LL      /* 2.0e9 N/(m*s)                 */
#define SIM_KD 120               /* 6.0e4 N/(m/s)                 */
/* Damping of the plant, pre-scaled for fx_damping_force(): 6 Ns/m. */
#define SIM_C_DAMP_Q20 12583
#define SIM_M_FF 6000            /* 12 kg                         */

#define SIM_I_LIMIT 131072000000000LL /* 2.0e-6 m*s               */
#define SIM_FORCE_LIMIT 629145600LL    /* 600 N                     */

/* The plant is 0.02 % heavier than the model the feedforward uses, exactly
 * like model_error_fraction=2.0e-4 in the Python simulation:
 * inverse mass = 1 / 12.0024 kg in Q32, and a = (F * invmass) >> 32 because
 * one force LSB is 2^-20 N and one acceleration LSB is 4.768e-4 m/s^2. */
#define SIM_INV_PLANT_MASS_Q32 715685
#define SIM_FORCE_TO_ACCEL_SHIFT 32

/* Disturbance: 0.012 N * sin(2*pi*7*t) + 0.004 N * tanh(v / 0.01 m/s). */
#define SIM_RIPPLE_Q20 12583        /* 0.012 N                       */
#define SIM_FRICTION_Q20 4194       /* 0.004 N                       */
#define SIM_PHASE_STEP_BAM 120259u  /* 7 Hz * 4 us, one full turn = 2^32 */
#define SIM_FRICTION_V_SCALE 80     /* v_q17 / 80 gives v/0.01 in Q16 */

#define SIM_METRIC_ERR_CLAMP ((int64_t)1 << 24) /* 64 nm, guards the sum */

/* Half a servo cycle in Q16 time units: the feedforward preview offset. */
#define SIM_HALF_CYCLE_Q16 ((int64_t)1 << (FX_TIME_SHIFT - 1))

static SCurveProfile g_profile;
static PidController g_pid;
static int64_t g_position_q18;
static int64_t g_sample_position_q18;
static fx_vel_t g_velocity;
static fx_force_t g_force;
static int32_t g_cycle;
static int64_t g_last_error_q18;
static fx_pos_t g_last_target_q17;
static uint32_t g_phase_bam;
static uint64_t g_sum_squares;
static uint64_t g_max_error;
static fx_force_t g_force_peak;
static uint64_t g_checksum;

/* FNV-1a, 64 bit.  Used as a cheap trajectory fingerprint: any bit flip in
 * the host build or in the RISC-V interpreter/JIT shows up here. */
#define FNV_OFFSET 1469598103934665603ULL
#define FNV_PRIME 1099511628211ULL

static uint64_t fnv_mix(uint64_t hash, uint64_t value)
{
    int i;

    for (i = 0; i < 8; i += 1) {
        hash ^= (value >> (8 * i)) & 0xffu;
        hash *= FNV_PRIME;
    }
    return hash;
}

static void gains_init(PidGains *gains)
{
    gains->kp_q32 = (int32_t)SIM_KP_Q32;
    gains->ki_q32 = (int32_t)SIM_KI_Q32;
    gains->kd = SIM_KD;
    gains->c_damp_q20 = SIM_C_DAMP_Q20;
    gains->m_ff = SIM_M_FF;
    gains->integral_limit = SIM_I_LIMIT;
    gains->force_limit = SIM_FORCE_LIMIT;
}

void servo_sim_init(void)
{
    PidGains gains;

    gains_init(&gains);
    pid_control_init(&g_pid, &gains);
    servo_profile_init(&g_profile, SIM_DISTANCE_Q17, SIM_VP_Q17,
                       SIM_ACCEL_CYCLES, SIM_SETTLE_CYCLES);

    g_position_q18 = 0;
    g_sample_position_q18 = 0;
    g_velocity = 0;
    g_force = 0;
    g_cycle = 0;
    g_phase_bam = 0;
    g_last_error_q18 = 0;
    g_last_target_q17 = 0;
    g_sum_squares = 0;
    g_max_error = 0;
    g_force_peak = 0;
    g_checksum = FNV_OFFSET;
}

/* Suspension ripple plus friction, both in Q20 newtons. */
static fx_force_t disturbance(void)
{
    int32_t ripple_sin = fx_sin_bam(g_phase_bam);
    int32_t tanh_v =
        fx_tanh_q15((int32_t)((g_velocity * 209715) >> 24));
    int64_t ripple = ((int64_t)SIM_RIPPLE_Q20 * ripple_sin) >> 30;
    int64_t friction = ((int64_t)SIM_FRICTION_Q20 * tanh_v) >> 15;

    g_phase_bam += SIM_PHASE_STEP_BAM;
    return ripple + friction;
}

void servo_sim_step(void)
{
    /* Sample instant: the controller sees the reference at t = k*dt and the
     * plant state at the same boundary, then the plant advances one cycle. */
    int64_t now_q16 = (int64_t)g_cycle << FX_TIME_SHIFT;
    FxState ref;
    FxState ref_mid;
    fx_force_t feedforward;
    fx_force_t total;
    fx_force_t accel;
    int64_t error;

    servo_profile_eval(&g_profile, now_q16, &ref);
    /* Mid-step preview for the feedforward path only; it cancels the zero
     * order hold of the actuator command, as in control.py. */
    servo_profile_eval(&g_profile, now_q16 + SIM_HALF_CYCLE_Q16, &ref_mid);

    /* Tracking error of this sample, measured before the plant moves. */
    error = (ref.x << 1) - g_position_q18;
    g_last_error_q18 = error;
    g_last_target_q17 = ref.x;
    g_sample_position_q18 = g_position_q18;

    feedforward = servo_feedforward(&g_pid.gains, &ref_mid);
    g_force = pid_control_step(&g_pid, feedforward, &ref, g_position_q18,
                               g_velocity);

    /* Plant: m*x'' = u - c*v + d(t), with the unusual but exact trapezoidal
     * update below.  The damping is part of the plant, not of the model the
     * feedforward uses. */
    total = g_force + disturbance() -
            fx_damping_force(SIM_C_DAMP_Q20, g_velocity);
    accel = fx_shift_round(total * SIM_INV_PLANT_MASS_Q32,
                           SIM_FORCE_TO_ACCEL_SHIFT);

    /* Trapezoidal integration.  g_position_q18 += (v << 1) + a is the Q18
     * form of x += v*dt + 0.5*a*dt^2, exact for the half-step term. */
    g_position_q18 += (g_velocity << 1) + accel;
    g_velocity += accel;

    if (error > SIM_METRIC_ERR_CLAMP) {
        error = SIM_METRIC_ERR_CLAMP;
    } else if (error < -SIM_METRIC_ERR_CLAMP) {
        error = -SIM_METRIC_ERR_CLAMP;
    }
    {
        uint64_t magnitude = (uint64_t)(error < 0 ? -error : error);
        if (magnitude > g_max_error) {
            g_max_error = magnitude;
        }
        g_sum_squares += magnitude * magnitude;
        g_checksum = fnv_mix(g_checksum, (uint64_t)error);
        g_checksum = fnv_mix(g_checksum, (uint64_t)g_force);
    }
    {
        fx_force_t force_magnitude = g_force < 0 ? -g_force : g_force;
        if (force_magnitude > g_force_peak) {
            g_force_peak = force_magnitude;
        }
    }

    g_cycle += 1;
}

int64_t servo_sim_error_q18(void) { return g_last_error_q18; }

fx_pos_t servo_sim_target_q17(void) { return g_last_target_q17; }

int64_t servo_sim_position_q18(void) { return g_position_q18; }
int64_t servo_sim_sample_position_q18(void) { return g_sample_position_q18; }
fx_force_t servo_sim_force(void) { return g_force; }
int32_t servo_sim_index(void) { return g_cycle; }

ServoPhase servo_sim_phase(void)
{
    return servo_profile_phase(&g_profile,
                               ((int64_t)g_cycle - 1) << FX_TIME_SHIFT);
}

uint64_t servo_sim_max_error_q18(void) { return g_max_error; }

uint64_t servo_sim_rms_error_q18(void)
{
    if (g_cycle == 0) {
        return 0u;
    }
    return fx_isqrt64(fx_udivmod64(g_sum_squares, (uint64_t)g_cycle, 0));
}

uint64_t servo_sim_checksum(void) { return g_checksum; }
fx_force_t servo_sim_force_peak(void) { return g_force_peak; }

int64_t servo_sim_move_us(void)
{
    return (g_profile.move_q16 * SERVO_SIM_DT_US) >> FX_TIME_SHIFT;
}

int64_t servo_sim_total_us(void)
{
    return (g_profile.total_q16 * SERVO_SIM_DT_US) >> FX_TIME_SHIFT;
}
