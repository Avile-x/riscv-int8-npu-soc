/*
 * V2-T04-B layer integration linker script.
 *
 * Based on the verified V2-T01/V2-T02 simple-system boot mechanism:
 *   RAM   0x00100000 .. 0x00135FFF  vectors/text/rodata/data/bss
 *   STACK 0x00136000 .. 0x00137FFF 8 KiB stack, top at _stack_start=0x138000
 * Static data must end before 0x136000; check_layer.py verifies the final ELF.
 *
 * SPDX-License-Identifier: MIT
 */

OUTPUT_ARCH(riscv)

MEMORY
{
    ram   : ORIGIN = 0x00100000, LENGTH = 0x36000
    stack : ORIGIN = 0x00136000, LENGTH = 0x2000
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
