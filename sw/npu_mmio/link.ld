/*
 * V2-T01 Ibex bare-metal smoke linker script.
 *
 * Memory map and section order follow lowRISC Ibex v2.1.0
 * examples/sw/simple_system/common/link.ld (Apache-2.0), which is the verified
 * upstream boot mechanism for ibex_simple_system:
 *   RAM   0x00100000 .. 0x0012FFFF (192 kB)  vectors/text/rodata/data/bss
 *   STACK 0x00130000 .. 0x00137FFF (32 kB)   stack, top at _stack_start
 * The ELF entry is _vectors_start + 0x80 (reset vector) and .data uses
 * LMA == VMA so the simulator ELF loader preloads it into RAM.
 *
 * SPDX-License-Identifier: MIT
 */

OUTPUT_ARCH(riscv)

MEMORY
{
    ram   : ORIGIN = 0x00100000, LENGTH = 0x30000
    stack : ORIGIN = 0x00130000, LENGTH = 0x8000
}

_min_stack  = 0x2000;
_stack_len  = LENGTH(stack);
_stack_start = ORIGIN(stack) + LENGTH(stack);

_entry_point = _vectors_start + 0x80;
ENTRY(_entry_point)

SECTIONS
{
    .vectors :
    {
        . = ALIGN(4);
        _vectors_start = .;
        KEEP(*(.vectors))
        _vectors_end = .;
    } > ram

    .text : {
        . = ALIGN(4);
        *(.text)
        *(.text.*)
    } > ram

    .rodata : {
        . = ALIGN(4);
        *(.srodata)
        *(.srodata.*)
        *(.rodata)
        *(.rodata.*)
    } > ram

    .data : {
        . = ALIGN(4);
        _data_start = .;
        *(.sdata)
        *(.sdata.*)
        *(.data)
        *(.data.*)
        _data_end = .;
    } > ram

    .bss :
    {
        . = ALIGN(4);
        _bss_start = .;
        *(.sbss)
        *(.sbss.*)
        *(.bss)
        *(.bss.*)
        *(COMMON)
        _bss_end = .;
    } > ram

    .stack (NOLOAD): {
        . = ALIGN(16);
        _stack_bottom = .;
        . = . + _min_stack;
        . = ALIGN(16);
        stack = .;
        _stack = .;
    } > stack
}
