/* console.c - character output for the host build and for the bare-metal
 * RISC-V firmware.  On the target every write is an ecall into the emulator
 * host ("write" syscall, a7 = 64); on the host it is a _write to fd 1.
 * Output is buffered so the emulator sees one trap per 128 characters. */
#include "platform.h"

#if defined(SERVO_BARE_METAL)

static long sys_ecall3(long number, long arg0, long arg1, long arg2)
{
    register long a0 __asm__("a0") = arg0;
    register long a1 __asm__("a1") = arg1;
    register long a2 __asm__("a2") = arg2;
    register long a7 __asm__("a7") = number;

    __asm__ volatile("ecall"
                     : "+r"(a0)
                     : "r"(a1), "r"(a2), "r"(a7)
                     : "memory");
    return a0;
}

#else

#include <fcntl.h>
#include <io.h>
#include <stdio.h>
#include <stdlib.h>

#endif

#include "fxmath.h"

#define CONSOLE_BUFFER 128

static char g_buffer[CONSOLE_BUFFER];
static unsigned g_length;

static void console_flush(void)
{
    if (g_length == 0u) {
        return;
    }
#if defined(SERVO_BARE_METAL)
    (void)sys_ecall3(64, 1, (long)g_buffer, (long)g_length);
#else
    (void)_write(1, g_buffer, (int)g_length);
#endif
    g_length = 0u;
}

void console_init(void)
{
#if !defined(SERVO_BARE_METAL)
    /* Keep the host bytes identical to the RISC-V byte stream: no CRLF
     * translation in text mode. */
    (void)_setmode(_fileno(stdout), _O_BINARY);
#endif
    g_length = 0u;
}

void console_putc(char c)
{
    if (g_length == CONSOLE_BUFFER) {
        console_flush();
    }
    g_buffer[g_length] = c;
    g_length += 1u;
}

void console_write(const char *text)
{
    while (*text != '\0') {
        console_putc(*text);
        text += 1;
    }
}

void console_print_u64(uint64_t value)
{
    char digits[24];
    unsigned count = 0u;
    uint64_t remainder;

    do {
        uint64_t next = fx_udivmod64(value, 10u, &remainder);
        digits[count] = (char)('0' + (int)remainder);
        count += 1u;
        value = next;
    } while (value != 0u && count < sizeof(digits));

    while (count != 0u) {
        count -= 1u;
        console_putc(digits[count]);
    }
}

void console_print_i64(int64_t value)
{
    if (value < 0) {
        console_putc('-');
        console_print_u64((uint64_t)(-(value + 1)) + 1u);
    } else {
        console_print_u64((uint64_t)value);
    }
}

void console_print_hex64(uint64_t value)
{
    static const char hex[] = "0123456789abcdef";
    int shift;

    console_write("0x");
    for (shift = 60; shift >= 0; shift -= 4) {
        console_putc(hex[(value >> shift) & 0xfu]);
    }
}

void platform_exit(int32_t code)
{
    console_flush();
#if defined(SERVO_BARE_METAL)
    (void)sys_ecall3(93, code, 0, 0);
    for (;;) {
        /* the emulator never returns from the exit syscall */
    }
#else
    exit((int)code);
#endif
}
