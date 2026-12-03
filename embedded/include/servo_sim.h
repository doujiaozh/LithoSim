/* servo_sim.h - cycle-accurate integer model of the LithoSim air stage.
 *
 * The simulation mirrors lithosim_core/control.py step for step:
 *
 *   - one servo cycle is 4 us
 *   - the reference profile is evaluated at the middle of the cycle
 *   - the controller produces a force in Q20 newtons, saturated at 600 N
 *   - the disturbance (7 Hz suspension ripple + Coulomb-ish friction) is
 *     added to the commanded force before the plant integration
 *   - the plant is integrated with the trapezoidal rule, keeping the
 *     position accumulator in Q18 so the 0.5*a term is exact
 *
 * Everything is integer arithmetic, so the host build and the RISC-V build
 * produce bit-identical trajectories.
 */
#ifndef SERVO_SIM_H
#define SERVO_SIM_H

#include <stdint.h>

#include "pid_control.h"

/* 10000 cycles of 4 us = 40 ms, the segment reported by the benchmark. */
#define SERVO_SIM_STEPS 10000
#define SERVO_SIM_DT_US 4

void servo_sim_init(void);
void servo_sim_step(void);

/* Observables, all in the fixed-point units documented in pid_control.h. */
int64_t servo_sim_error_q18(void);      /* reference - measured, Q18      */
fx_pos_t servo_sim_target_q17(void);    /* reference position, Q17 nm     */
int64_t servo_sim_position_q18(void);   /* plant position after the step  */
int64_t servo_sim_sample_position_q18(void); /* position used by this sample */
fx_force_t servo_sim_force(void);       /* last commanded force, Q20 N    */
ServoPhase servo_sim_phase(void);
int32_t servo_sim_index(void);          /* cycles executed so far         */

/* Metrics accumulated over the run. */
uint64_t servo_sim_max_error_q18(void);
uint64_t servo_sim_rms_error_q18(void);
uint64_t servo_sim_checksum(void);      /* FNV-1a over every err/force    */
fx_force_t servo_sim_force_peak(void);  /* largest |force| seen, Q20 N    */

/* Profile timing, in microseconds, for comparison with control.py. */
int64_t servo_sim_move_us(void);
int64_t servo_sim_total_us(void);

#endif /* SERVO_SIM_H */
