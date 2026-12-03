/* start_rv32.s - bare-metal entry point for the RISC-V simulator.
 *
 * The emulator resets with PC = 0 and a 4 MiB RAM at 0x00000000, so the very
 * first instruction of the linked image must be _start.  We set up a private
 * stack just below the top of RAM, zero .bss (the loader only copies .text,
 * .rodata and .data) and call main(). */
    .option norelax
    .section .text

    .globl _start
    .type _start, @function
_start:
    li      sp, 0x003FF000
    la      t0, __bss_start
    la      t1, __bss_end
1:
    bgeu    t0, t1, 2f
    sw      zero, 0(t0)
    addi    t0, t0, 4
    j       1b
2:
    call    main
    li      a0, 0
    li      a7, 93
    ecall
3:
    j       3b
    .size _start, . - _start
