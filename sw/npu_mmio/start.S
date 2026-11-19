/*
 * V2-T02-B NPU MMIO test startup.
 *
 * Structure follows the verified lowRISC Ibex v2.1.0
 * examples/sw/simple_system/common/crt0.S (Apache-2.0): zero the register
 * file, set sp, clear .bss, call main. On top of the V2-T01 baseline this
 * adds the expected-exception trap entry: mscratch holds the trap stack
 * pointer, trap_entry saves/restores the full context and delegates
 * mcause/mtval/mepc handling (and mepc advancement) to trap_c_handler().
 * mtvec is programmed to trap_entry (direct mode) in reset_handler.
 *
 * SPDX-License-Identifier: MIT
 */

.section .text

.globl default_exc_handler
default_exc_handler:
  la sp, _stack_start
  li a0, 254
  jal x0, platform_finish

/*
 * The trap entry must be 256-byte aligned: Ibex derives the exception PC
 * as {mtvec[31:8], 8'h00} (ibex_if_stage.sv, EXC_PC_EXC), i.e. it masks
 * the low 8 bits of mtvec. An unaligned trap_entry would make every trap
 * land at the start of the vector table (0x00100000) and end up in
 * default_exc_handler.
 */
.balign 256

.globl trap_entry
trap_entry:
  csrrw sp, mscratch, sp      /* sp = trap stack top; mscratch = old sp */
  sw x1, 0(sp)
  sw x3, 4(sp)
  sw x4, 8(sp)
  sw x5, 12(sp)
  sw x6, 16(sp)
  sw x7, 20(sp)
  sw x8, 24(sp)
  sw x9, 28(sp)
  sw x10, 32(sp)
  sw x11, 36(sp)
  sw x12, 40(sp)
  sw x13, 44(sp)
  sw x14, 48(sp)
  sw x15, 52(sp)
  sw x16, 56(sp)
  sw x17, 60(sp)
  sw x18, 64(sp)
  sw x19, 68(sp)
  sw x20, 72(sp)
  sw x21, 76(sp)
  sw x22, 80(sp)
  sw x23, 84(sp)
  sw x24, 88(sp)
  sw x25, 92(sp)
  sw x26, 96(sp)
  sw x27, 100(sp)
  sw x28, 104(sp)
  sw x29, 108(sp)
  sw x30, 112(sp)
  sw x31, 116(sp)
  csrr a0, mcause
  csrr a1, mtval
  csrr a2, mepc
  jal x1, trap_c_handler       /* returns the new mepc in a0 */
  csrw mepc, a0
  lw x1, 0(sp)
  lw x3, 4(sp)
  lw x4, 8(sp)
  lw x5, 12(sp)
  lw x6, 16(sp)
  lw x7, 20(sp)
  lw x8, 24(sp)
  lw x9, 28(sp)
  lw x10, 32(sp)
  lw x11, 36(sp)
  lw x12, 40(sp)
  lw x13, 44(sp)
  lw x14, 48(sp)
  lw x15, 52(sp)
  lw x16, 56(sp)
  lw x17, 60(sp)
  lw x18, 64(sp)
  lw x19, 68(sp)
  lw x20, 72(sp)
  lw x21, 76(sp)
  lw x22, 80(sp)
  lw x23, 84(sp)
  lw x24, 88(sp)
  lw x25, 92(sp)
  lw x26, 96(sp)
  lw x27, 100(sp)
  lw x28, 104(sp)
  lw x29, 108(sp)
  lw x30, 112(sp)
  lw x31, 116(sp)
  csrrw sp, mscratch, sp      /* sp = old sp; mscratch = trap stack top */
  mret

.globl reset_handler
reset_handler:
  mv x1, x0
  mv x2, x1
  mv x3, x1
  mv x4, x1
  mv x5, x1
  mv x6, x1
  mv x7, x1
  mv x8, x1
  mv x9, x1
  mv x10, x1
  mv x11, x1
  mv x12, x1
  mv x13, x1
  mv x14, x1
  mv x15, x1
  mv x16, x1
  mv x17, x1
  mv x18, x1
  mv x19, x1
  mv x20, x1
  mv x21, x1
  mv x22, x1
  mv x23, x1
  mv x24, x1
  mv x25, x1
  mv x26, x1
  mv x27, x1
  mv x28, x1
  mv x29, x1
  mv x30, x1
  mv x31, x1

  la x2, _stack_start

  la x5, trap_stack_top
  csrw mscratch, x5
  la x5, trap_entry
  csrw mtvec, x5

  la x26, _bss_start
  la x27, _bss_end
bss_clear:
  bgeu x26, x27, bss_done
  sw x0, 0(x26)
  addi x26, x26, 4
  j bss_clear
bss_done:

  addi x10, x0, 0
  addi x11, x0, 0
  jal x1, main
  jal x0, platform_finish

# The vector table must be last so compressed instructions remain enabled for
# .text. It begins at _vectors_start (0x00100000) and the reset vector sits at
# offset 0x80, matching boot_addr_i = 0x00100000.
.section .vectors, "ax"
.option norvc

.org 0x00
.rept 32
  jal x0, default_exc_handler
.endr

.org 0x80
  jal x0, reset_handler

.section .bss
.align 4
.globl trap_stack
trap_stack:
  .skip 120
trap_stack_top:
