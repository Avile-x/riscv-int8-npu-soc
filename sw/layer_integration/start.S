/*
 * V2-T04-B layer integration startup (derived from the accepted V2-T02
 * MMIO startup).
 *
 * Structure follows the verified lowRISC Ibex v2.1.0
 * examples/sw/simple_system/common/crt0.S (Apache-2.0): zero the register
 * file, set sp, clear .bss, call main. On top of the V2-T01 baseline this
 * adds the expected-exception trap entry: mscratch holds the trap stack
 * pointer, trap_entry saves/restores the full context and delegates
 * mcause/mtval/mepc handling (and mepc advancement) to trap_c_handler().
 * mtvec is programmed to trap_entry (direct mode) in reset_handler.
 *
 * Trap stack contract (V2-T02-B rework):
 *   - trap_stack_guard_bottom / trap_stack_bottom / trap_stack_top /
 *     trap_stack_guard_top are 16-byte aligned.
 *   - The usable region is TRAP_FRAME_BYTES (the register frame) plus
 *     1920 bytes of C call stack below the frame. The frame lives at
 *     [trap_stack_top - 128, trap_stack_top); the C stack grows down from
 *     the frame and cannot overlap it.
 *   - trap_entry swaps to trap_stack_top, subtracts the 16-byte aligned
 *     frame, saves x1/x3..x31 and the original sp, calls the C handler,
 *     restores every register, adds the frame back, then swaps the original
 *     sp in with csrrw.
 *   - Nested traps are not supported; trap_c_handler() fails with status 204
 *     if it is re-entered.
 *
 * SPDX-License-Identifier: MIT
 */

.equ TRAP_FRAME_BYTES, 128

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
  csrrw sp, mscratch, sp          /* sp = trap_stack_top; mscratch = old sp */
  addi sp, sp, -TRAP_FRAME_BYTES  /* 16-byte aligned frame; C stack below */
  sw x1, 0(sp)                    /* ra */
  csrr x1, mscratch
  sw x1, 124(sp)                  /* original sp (also checked by C handler) */
  sw x3, 4(sp)                    /* gp */
  sw x4, 8(sp)                    /* tp */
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
  jal x1, trap_c_handler          /* returns the new mepc in a0 */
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
  addi sp, sp, TRAP_FRAME_BYTES
  csrrw sp, mscratch, sp          /* sp = old sp; mscratch = trap_stack_top */
  mret

/*
 * trap_reg_roundtrip: exercise trap_entry register/SP preservation.
 *
 * Loads every caller/callee-saved register except gp/tp with a distinct
 * constant, executes an expected ecall, and checks all values plus sp after
 * the trap. gp/tp are left untouched (the C handler may rely on the platform
 * values) and compared against their saved copies. Returns 0 on success or 1
 * on the first mismatch; the C caller turns that into a failed check.
 */
.globl trap_reg_roundtrip
trap_reg_roundtrip:
  addi sp, sp, -80
  sw ra, 0(sp)
  sw gp, 4(sp)
  sw tp, 8(sp)
  sw s0, 12(sp)
  sw s1, 16(sp)
  sw s2, 20(sp)
  sw s3, 24(sp)
  sw s4, 28(sp)
  sw s5, 32(sp)
  sw s6, 36(sp)
  sw s7, 40(sp)
  sw s8, 44(sp)
  sw s9, 48(sp)
  sw s10, 52(sp)
  sw s11, 56(sp)
  sw sp, 60(sp)

  li ra, 0x101
  li t0, 0x102
  li t1, 0x103
  li t2, 0x104
  li t3, 0x105
  li t4, 0x106
  li t5, 0x107
  li t6, 0x108
  li a0, 0x109
  li a1, 0x10A
  li a2, 0x10B
  li a3, 0x10C
  li a4, 0x10D
  li a5, 0x10E
  li a6, 0x10F
  li a7, 0x110
  li s0, 0x111
  li s1, 0x112
  li s2, 0x113
  li s3, 0x114
  li s4, 0x115
  li s5, 0x116
  li s6, 0x117
  li s7, 0x118
  li s8, 0x119
  li s9, 0x11A
  li s10, 0x11B
  li s11, 0x11C

  ecall

  xori t6, t6, 0x108
  bnez t6, .Ltrap_reg_bad
  lw t6, 60(sp)
  bne sp, t6, .Ltrap_reg_bad
  lw t6, 4(sp)
  bne gp, t6, .Ltrap_reg_bad
  lw t6, 8(sp)
  bne tp, t6, .Ltrap_reg_bad
  li t6, 0x101
  bne ra, t6, .Ltrap_reg_bad
  li t6, 0x102
  bne t0, t6, .Ltrap_reg_bad
  li t6, 0x103
  bne t1, t6, .Ltrap_reg_bad
  li t6, 0x104
  bne t2, t6, .Ltrap_reg_bad
  li t6, 0x105
  bne t3, t6, .Ltrap_reg_bad
  li t6, 0x106
  bne t4, t6, .Ltrap_reg_bad
  li t6, 0x107
  bne t5, t6, .Ltrap_reg_bad
  li t6, 0x109
  bne a0, t6, .Ltrap_reg_bad
  li t6, 0x10A
  bne a1, t6, .Ltrap_reg_bad
  li t6, 0x10B
  bne a2, t6, .Ltrap_reg_bad
  li t6, 0x10C
  bne a3, t6, .Ltrap_reg_bad
  li t6, 0x10D
  bne a4, t6, .Ltrap_reg_bad
  li t6, 0x10E
  bne a5, t6, .Ltrap_reg_bad
  li t6, 0x10F
  bne a6, t6, .Ltrap_reg_bad
  li t6, 0x110
  bne a7, t6, .Ltrap_reg_bad
  li t6, 0x111
  bne s0, t6, .Ltrap_reg_bad
  li t6, 0x112
  bne s1, t6, .Ltrap_reg_bad
  li t6, 0x113
  bne s2, t6, .Ltrap_reg_bad
  li t6, 0x114
  bne s3, t6, .Ltrap_reg_bad
  li t6, 0x115
  bne s4, t6, .Ltrap_reg_bad
  li t6, 0x116
  bne s5, t6, .Ltrap_reg_bad
  li t6, 0x117
  bne s6, t6, .Ltrap_reg_bad
  li t6, 0x118
  bne s7, t6, .Ltrap_reg_bad
  li t6, 0x119
  bne s8, t6, .Ltrap_reg_bad
  li t6, 0x11A
  bne s9, t6, .Ltrap_reg_bad
  li t6, 0x11B
  bne s10, t6, .Ltrap_reg_bad
  li t6, 0x11C
  bne s11, t6, .Ltrap_reg_bad

  li a0, 0
  j .Ltrap_reg_restore
.Ltrap_reg_bad:
  li a0, 1
.Ltrap_reg_restore:
  lw ra, 0(sp)
  lw gp, 4(sp)
  lw tp, 8(sp)
  lw s0, 12(sp)
  lw s1, 16(sp)
  lw s2, 20(sp)
  lw s3, 24(sp)
  lw s4, 28(sp)
  lw s5, 32(sp)
  lw s6, 36(sp)
  lw s7, 40(sp)
  lw s8, 44(sp)
  lw s9, 48(sp)
  lw s10, 52(sp)
  lw s11, 56(sp)
  addi sp, sp, 80
  ret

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

/*
 * Dedicated trap stack in .bss. The 16-byte guards sit outside the usable
 * region: the low guard catches C-stack underflow, the high guard catches
 * writes at/above trap_stack_top (the pre-rework failure mode). The region
 * is 2048 bytes: 128-byte frame + 1920 bytes of C call stack.
 */
.section .bss
.balign 16
.globl trap_stack_guard_bottom
trap_stack_guard_bottom:
  .skip 16
.globl trap_stack_bottom
trap_stack_bottom:
  .skip 2048
.globl trap_stack_top
trap_stack_top:
.globl trap_stack_guard_top
trap_stack_guard_top:
  .skip 16
.globl trap_stack_guard_top_end
trap_stack_guard_top_end:
