# V2-T01 Ibex bare-metal smoke startup.
#
# Structure follows the verified lowRISC Ibex v2.1.0
# examples/sw/simple_system/common/crt0.S (Apache-2.0): zero the register
# file, set sp, clear .bss, call main.  .data is preloaded from the ELF by the
# simple-system memory loader (LMA == VMA), exactly like the upstream flow.
# The halt request is issued by platform_finish() so main's return status is
# reported through the same path used by every failure.
#
# SPDX-License-Identifier: MIT

.section .text

.globl default_exc_handler
default_exc_handler:
  la sp, _stack_start
  li a0, 254
  jal x0, platform_finish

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
# .text.  It begins at _vectors_start (0x00100000) and the reset vector sits at
# offset 0x80, matching boot_addr_i = 0x00100000.
.section .vectors, "ax"
.option norvc

.org 0x00
.rept 32
  jal x0, default_exc_handler
.endr

.org 0x80
  jal x0, reset_handler
