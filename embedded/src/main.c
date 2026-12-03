/* main.c - benchmark entry point: 10000 servo cycles of the 0.35 m move.
 *
 * Prints one row every 100 cycles (step, time, reference, measured position,
 * position error and force) followed by a summary line carrying the maximum
 * error, the RMS error, the force peak and an FNV-1a checksum of the whole
 * trajectory.  The same binary source is compiled for the host and for bare
 * metal RISC-V; the two outputs are byte-identical. */
#include <stdint.h>

#include "pid_control.h"
#include "platform.h"
#include "servo_sim.h"

#define NM_MILLI_PER_POS_Q17 1000  /* nm*1000 per Q17 unit: x*1000 >> 17 */
#define NM_MILLI_PER_POS_Q18 1000  /* nm*1000 per Q18 unit: x*1000 >> 18 */
#define UN_PER_FORCE_Q20 1000000   /* uN per Q20 newton                 */

static int64_t pos_to_nm_milli_q17(fx_pos_t value)
{
    return (value * NM_MILLI_PER_POS_Q17) >> FX_POS_SHIFT;
}

static int64_t pos_to_nm_milli_q18(int64_t value)
{
    return (value * NM_MILLI_PER_POS_Q18) >> (FX_POS_SHIFT + 1);
}

static int64_t force_to_un(fx_force_t value)
{
    return (value * UN_PER_FORCE_Q20) >> FX_FORCE_SHIFT;
}

static void print_row(int32_t step)
{
    console_print_i64(step);
    console_putc(',');
    console_print_i64((int64_t)step * SERVO_SIM_DT_US);
    console_putc(',');
    console_print_i64(pos_to_nm_milli_q17(servo_sim_target_q17()));
    console_putc(',');
    console_print_i64(pos_to_nm_milli_q18(servo_sim_sample_position_q18()));
    console_putc(',');
    console_print_i64(pos_to_nm_milli_q18(servo_sim_error_q18()));
    console_putc(',');
    console_print_i64(force_to_un(servo_sim_force()));
    console_putc('\n');
}

int main(void)
{
    int32_t step;

    console_init();
    servo_sim_init();

    console_write("LithoSim fixed-point servo benchmark (integer PID)\n");
    console_write("plant: m=12.0024kg c=6Ns/m, 10000 cycles x 4us = "
                  "40.000ms\n");
    console_write("step,time_us,target_nm_milli,pos_nm_milli,err_nm_milli,"
                  "force_un\n");

    for (step = 0; step < SERVO_SIM_STEPS; step += 1) {
        servo_sim_step();
        if ((step % 100) == 0) {
            print_row(step);
        }
    }

    console_write("PROFILE move_us=");
    console_print_i64(servo_sim_move_us());
    console_write(" total_us=");
    console_print_i64(servo_sim_total_us());
    console_putc('\n');

    console_write("PID_SUMMARY steps=");
    console_print_i64(servo_sim_index());
    console_write(" time_us=");
    console_print_i64((int64_t)servo_sim_index() * SERVO_SIM_DT_US);
    console_write(" max_err_nm_milli=");
    console_print_i64(pos_to_nm_milli_q18((int64_t)servo_sim_max_error_q18()));
    console_write(" rms_err_nm_milli=");
    console_print_i64(pos_to_nm_milli_q18((int64_t)servo_sim_rms_error_q18()));
    console_write(" force_peak_un=");
    console_print_i64(force_to_un(servo_sim_force_peak()));
    console_write(" checksum=");
    console_print_hex64(servo_sim_checksum());
    console_putc('\n');

    platform_exit(0);
    return 0;
}
