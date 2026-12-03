/* link.ld - flat bare-metal image for the RV32 simulator.
 *
 * Identical layout to D:\Code\RISC-V-Emu\tests\link.ld, plus the two symbols
 * the C runtime needs to zero .bss.  Everything is linked at address 0
 * because the emulator loads the raw binary at PC = 0. */
OUTPUT_ARCH("riscv")
ENTRY(_start)
SECTIONS
{
    . = 0x00000000;
    .text : {
        *(.text)
        *(.text.*)
    }
    . = ALIGN(4);
    .rodata : {
        *(.rodata)
        *(.rodata.*)
    }
    . = ALIGN(4);
    .data : {
        *(.data)
        *(.data.*)
    }
    . = ALIGN(4);
    __bss_start = .;
    .bss : {
        *(.bss)
        *(.bss.*)
        *(COMMON)
    }
    __bss_end = .;
}
