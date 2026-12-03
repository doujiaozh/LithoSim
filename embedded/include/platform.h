/* platform.h - the only two things main.c needs from the environment:
 * a character sink and a way to stop. */
#ifndef PLATFORM_H
#define PLATFORM_H

#include <stdint.h>

void console_init(void);
void console_putc(char c);
void console_write(const char *text);
void console_print_i64(int64_t value);
void console_print_u64(uint64_t value);
void console_print_hex64(uint64_t value);

/* Terminates the process / returns from the simulator. */
void platform_exit(int32_t code);

#endif /* PLATFORM_H */
