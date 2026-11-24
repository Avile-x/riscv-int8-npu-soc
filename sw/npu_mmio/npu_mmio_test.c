/*
 * V2-T02-B NPU MMIO system test firmware (real Ibex, M-mode bare-metal).
 *
 * Runs the full MMIO protocol against the real system: ID check, multiple
 * tasks with different IDs, staging rewrite before/after COMMIT, busy-commit
 * and illegal-access traps (mcause/mtval verified, mepc advanced by the
 * faulting instruction length), result backpressure, reset injection during
 * compute and while a beat is held (marker-triggered, TB-driven), and the
 * bounded-poll timeout path. All results are compared against an independent
 * integer 4x4x4 reference computed in firmware.
 *
 * The RAM-resident reset_phase variable splits the test across injected
 * system resets (RAM content survives reset; the CPU restarts from boot).
 * A test-only build variant (-DMMIO_TIMEOUT_VARIANT) drives the deterministic
 * timeout/recovery path with the TB holding cmd_ready (+npu_block_issue).
 *
 * Success marker (unique, written via SimCtrl by the device itself):
 *   MMIO_TEST_PASS checks=N          (normal image)
 *   MMIO_TEST_PASS checks=K variant=timeout_recovery   (timeout image)
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include "npu_mmio.h"

#define SIM_CTRL_BASE 0x20000u
#define SIM_CTRL_OUT  0x00000u
#define SIM_CTRL_INJECT 0x00004u /* unlogged offset: TB reset trigger only */
#define SIM_CTRL_CTRL 0x00008u

#define RESET_TRIGGER 0x52u   /* 'R': TB injects a system reset on this char */

#ifndef MMIO_TIMEOUT_VARIANT
/* Measured on the real-Ibex run (MMIO_CHECK_COUNT actual=986):
 * 947 baseline + 6 roundtrip checks + 9 handler checks for the three
 * expected ecalls (3 each) + 24 trap-stack canary checks. */
#define EXPECTED_CHECKS 986u
#else
#define EXPECTED_CHECKS 150u
#endif

#define TRAP_FRAME_BYTES 128u
#define TRAP_C_STACK_MIN 1024u
#define TRAP_CANARY_LO 0xC0DEF00Du
#define TRAP_CANARY_HI 0xDEADBEEFu

extern uint8_t _stack_bottom[];
extern uint8_t _stack_start[];
extern uint8_t trap_stack_guard_bottom[];
extern uint8_t trap_stack_bottom[];
extern uint8_t trap_stack_top[];
extern uint8_t trap_stack_guard_top[];
extern uint8_t trap_stack_guard_top_end[];

__attribute__((noreturn)) void platform_finish(int status);

/* These must live in .data, not .bss: RAM content survives the injected
 * system resets, while .bss is re-cleared on every boot. The explicit
 * section attribute is required because zero initializers alone would be
 * folded into .bss by the compiler. */
static uint32_t checks_run __attribute__((section(".data"))) = 0u;
static uint32_t reset_phase __attribute__((section(".data"))) = 0u;

/*
 * The trap-expectation globals must be volatile: they are written by the C
 * flow (expect_trap) and read from the hardware trap path (trap_entry ->
 * trap_c_handler), which the compiler cannot see. Without volatile, GCC's
 * dead-store elimination (e.g. at -Os) removes the mcause/mtval/wildcard
 * stores because no visible control flow reads them before overwrite,
 * breaking the expected-exception checks (observed as MMIO_TEST_FAIL
 * status=201).
 */
static volatile uint32_t trap_expect_active;
static volatile uint32_t trap_expect_mcause;
static volatile uint32_t trap_expect_mtval;
static volatile uint32_t trap_expect_wildcard;

static void putc_raw(uint32_t c)
{
    *(volatile uint32_t *)(SIM_CTRL_BASE + SIM_CTRL_OUT) =
        (uint32_t)(uint8_t)c;
}

static void puts_raw(const char *text)
{
    while (*text != '\0') {
        putc_raw((uint32_t)*text);
        text++;
    }
}

static void put_u32(uint32_t value)
{
    char digits[10];
    uint32_t count = 0;

    if (value == 0u) {
        putc_raw((uint32_t)'0');
        return;
    }
    while (value != 0u) {
        digits[count] = (char)('0' + (value % 10u));
        value /= 10u;
        count++;
    }
    while (count != 0u) {
        count--;
        putc_raw((uint32_t)digits[count]);
    }
}

/* Ask the TB for a full-system reset without writing into the device log. */
static void trigger_reset(void)
{
    *(volatile uint32_t *)(SIM_CTRL_BASE + SIM_CTRL_INJECT) =
        (uint32_t)RESET_TRIGGER;
}

__attribute__((noreturn)) void platform_finish(int status)
{
    if (status != 0) {
        puts_raw("MMIO_TEST_FAIL status=");
        put_u32((uint32_t)status);
        putc_raw((uint32_t)'\n');
    }
    *(volatile uint32_t *)(SIM_CTRL_BASE + SIM_CTRL_CTRL) = 1u;
    for (;;) {
        __asm__ volatile("wfi");
    }
}

static void fail(uint32_t status)
{
    platform_finish((int)status);
}

static void check_u32(uint32_t actual, uint32_t expected, uint32_t id)
{
    if (actual != expected) {
        fail(id);
    }
    checks_run++;
}

static void check_i32(int32_t actual, int32_t expected, uint32_t id)
{
    if (actual != expected) {
        fail(id);
    }
    checks_run++;
}

/* --- trap stack layout and canaries -------------------------------------- */

static void trap_stack_init(void)
{
    volatile uint32_t *lo =
        (volatile uint32_t *)(uintptr_t)trap_stack_guard_bottom;
    volatile uint32_t *hi =
        (volatile uint32_t *)(uintptr_t)trap_stack_guard_top;
    uintptr_t top = (uintptr_t)trap_stack_top;
    uintptr_t bottom = (uintptr_t)trap_stack_bottom;

    for (uint32_t i = 0u; i < 4u; ++i) {
        lo[i] = TRAP_CANARY_LO;
        hi[i] = TRAP_CANARY_HI;
    }
    if (((top | bottom | (uintptr_t)_stack_start |
          (uintptr_t)_stack_bottom) & 0xFu) != 0u) {
        fail(208u);
    }
    if (top - bottom < TRAP_FRAME_BYTES + TRAP_C_STACK_MIN) {
        fail(209u);
    }
    if (((uintptr_t)trap_stack_guard_top != top) ||
        (((uintptr_t)trap_stack_guard_bottom + 16u) != bottom) ||
        (((uintptr_t)trap_stack_guard_top_end - top) < 16u)) {
        fail(210u);
    }
}

static int trap_canaries_ok(void)
{
    const volatile uint32_t *lo =
        (const volatile uint32_t *)(uintptr_t)trap_stack_guard_bottom;
    const volatile uint32_t *hi =
        (const volatile uint32_t *)(uintptr_t)trap_stack_guard_top;

    for (uint32_t i = 0u; i < 4u; ++i) {
        if ((lo[i] != TRAP_CANARY_LO) || (hi[i] != TRAP_CANARY_HI)) {
            return 0;
        }
    }
    return 1;
}

#ifndef MMIO_TIMEOUT_VARIANT
#ifndef MMIO_UNEXPECTED_TRAP_VARIANT
static void trap_stack_check(uint32_t base)
{
    const volatile uint32_t *lo =
        (const volatile uint32_t *)(uintptr_t)trap_stack_guard_bottom;
    const volatile uint32_t *hi =
        (const volatile uint32_t *)(uintptr_t)trap_stack_guard_top;

    for (uint32_t i = 0u; i < 4u; ++i) {
        check_u32(lo[i], TRAP_CANARY_LO, base + i);
        check_u32(hi[i], TRAP_CANARY_HI, base + 4u + i);
    }
}
#endif
#endif

/* Independent integer 4x4x4 reference (C[i][j] = sum_k A[i][k]*B[k][j]). */
static void ref_matmul(const int8_t a[16], const int8_t b[16], int32_t out[16])
{
    for (uint32_t r = 0; r < 4u; ++r) {
        for (uint32_t n = 0; n < 4u; ++n) {
            int32_t acc = 0;
            for (uint32_t k = 0; k < 4u; ++k) {
                acc += (int32_t)a[4u * r + k] * (int32_t)b[4u * k + n];
            }
            out[4u * r + n] = acc;
        }
    }
}

/* --- expected-exception (trap) support ---------------------------------- */

static uint32_t ilen_at(uint32_t mepc)
{
    uint16_t hw = *(volatile uint16_t *)mepc;
    /* RISC-V instruction-length encoding: 16-bit compressed instructions
     * never have bits[1:0] == 0b11, while every 32-bit instruction does.
     * The check must therefore select 4 for 0b11 (not 2): with the
     * inverted test, traps on 32-bit instructions advance mepc by 2 into
     * the middle of the instruction. */
    return ((hw & 0x3u) == 0x3u) ? 4u : 2u;
}

static void expect_trap(uint32_t mcause, uint32_t mtval, uint32_t wildcard)
{
    trap_expect_active = 1u;
    trap_expect_mcause = mcause;
    trap_expect_mtval = mtval;
    trap_expect_wildcard = wildcard;
}

static void check_trap_fired(uint32_t id)
{
    if (trap_expect_active != 0u) {
        fail(id);   /* silent success: the illegal access did not trap */
    }
    checks_run++;
}

/* Nested traps are unsupported; trap_in_handler turns re-entry into a
 * deterministic failure instead of silently corrupting the trap frame. */
static volatile uint32_t trap_in_handler;

/* Called from trap_entry (start.S). Returns the new mepc. */
uint32_t trap_c_handler(uint32_t mcause, uint32_t mtval, uint32_t mepc)
{
    const volatile uint32_t *frame;
    uintptr_t sp_now;
    uint32_t saved_sp;

    if (trap_in_handler != 0u) {
        fail(204u);
    }
    trap_in_handler = 1u;

    __asm__ volatile ("mv %0, sp" : "=r"(sp_now));
    frame = (const volatile uint32_t *)(uintptr_t)(
        (uintptr_t)trap_stack_top - TRAP_FRAME_BYTES);
    saved_sp = frame[31];
    if (((sp_now & 0xFu) != 0u) ||
        (sp_now < (uintptr_t)trap_stack_bottom) ||
        (sp_now > ((uintptr_t)trap_stack_top - TRAP_FRAME_BYTES))) {
        fail(205u);
    }
    if (((saved_sp & 0xFu) != 0u) ||
        (saved_sp < (uintptr_t)_stack_bottom) ||
        (saved_sp >= (uintptr_t)_stack_start)) {
        fail(206u);
    }
    if (trap_canaries_ok() == 0) {
        fail(207u);
    }

    if (trap_expect_active == 0u) {
        fail(200u);
    }
    if (mcause != trap_expect_mcause) {
        fail(201u);
    }
    if (trap_expect_wildcard == 1u) {
        if (mtval < NPU_BASE || mtval > (NPU_BASE + 0x3FFu)) {
            fail(202u);
        }
    } else if (trap_expect_wildcard == 2u) {
        /* Any mtval (ecall): RISC-V leaves mtval implementation-defined. */
    } else if (mtval != trap_expect_mtval) {
        fail(203u);
    }
    trap_expect_active = 0u;
    checks_run += 3u;
    trap_in_handler = 0u;
    return mepc + ilen_at(mepc);
}

extern uint32_t trap_reg_roundtrip(void);

#ifndef MMIO_TIMEOUT_VARIANT
#ifndef MMIO_UNEXPECTED_TRAP_VARIANT
static void trap_register_roundtrip_check(uint32_t base)
{
    for (uint32_t round = 0u; round < 3u; ++round) {
        uint32_t mismatch;
        expect_trap(11u, 0u, 2u);   /* ecall from M-mode; mtval unspecified */
        mismatch = trap_reg_roundtrip();
        check_u32(mismatch, 0u, base + 2u * round);
        check_u32(trap_expect_active, 0u, base + 2u * round + 1u);
    }
}
#endif
#endif

/* --- test helpers -------------------------------------------------------- */

static void write_staging(uint32_t id, const int8_t a[16], const int8_t b[16])
{
    NPU_REG(NPU_TASK_ID) = id;
    for (uint32_t r = 0; r < 4u; ++r) {
        uint32_t wa = 0u;
        uint32_t wb = 0u;
        for (uint32_t c = 0; c < 4u; ++c) {
            wa |= (uint32_t)(uint8_t)a[4u * r + c] << (8u * c);
            wb |= (uint32_t)(uint8_t)b[4u * r + c] << (8u * c);
        }
        NPU_REG(NPU_A0 + 4u * r) = wa;
        NPU_REG(NPU_B0 + 4u * r) = wb;
    }
}

/*
 * Submit a task, verify all 16 beats against the reference and ACK each.
 * base = first check id. With stage_rewrite, the staging area is rewritten
 * right after COMMIT and read back (snapshot must not be pierced).
 * With bp_delay, beat 0 is held without ACK while STATUS/VALUE are re-read.
 */
static void verify_task(uint32_t id, const int8_t a[16], const int8_t b[16],
                        const int32_t ref[16], uint32_t base,
                        uint32_t stage_rewrite, uint32_t bp_delay)
{
    int rc;
    npu_result_word_t w;
    npu_result_word_t w2;

    rc = npu_submit(id, a, b);
    check_i32((int32_t)rc, NPU_OK, base);

    if (stage_rewrite != 0u) {
        NPU_REG(NPU_TASK_ID) = 0x99999999u;
        NPU_REG(NPU_A0) = 0x01020304u;
        check_u32(NPU_REG(NPU_TASK_ID), 0x99999999u, base + 1u);
        check_u32(NPU_REG(NPU_A0), 0x01020304u, base + 2u);
    }

    for (uint32_t beat = 0; beat < 16u; ++beat) {
        uint32_t b = base + 1u + 10u * beat + ((stage_rewrite != 0u) ? 2u : 0u);
        rc = npu_wait_result(1000u);
        check_i32((int32_t)rc, NPU_OK, b);
        rc = npu_read_result(&w);
        check_i32((int32_t)rc, NPU_OK, b + 1u);
        check_u32(w.task_id, id, b + 2u);
        check_u32((uint32_t)w.index, beat, b + 3u);
        check_u32((uint32_t)w.last, (beat == 15u) ? 1u : 0u, b + 4u);
        check_i32(w.value, ref[beat], b + 5u);
        rc = npu_read_result(&w2);
        check_i32((int32_t)rc, NPU_OK, b + 6u);
        check_i32(w2.value, ref[beat], b + 7u);
        if ((bp_delay != 0u) && (beat == 0u)) {
            volatile uint32_t spin;
            for (spin = 0u; spin < 2000u; ++spin) {
                __asm__ volatile("nop");
            }
            check_u32(NPU_REG(NPU_STATUS),
                      NPU_STATUS_BUSY | NPU_STATUS_RESULT_VALID, b + 8u);
            check_i32((int32_t)NPU_REG(NPU_RESULT_VALUE), ref[beat], b + 9u);
        }
        rc = npu_ack_result();
        check_i32((int32_t)rc, NPU_OK, b + 8u + ((bp_delay != 0u) ? 2u : 0u));
    }
}

/* Fire-and-reset submit: COMMIT then immediately trigger the TB reset. */
static void submit_r1_and_trigger(uint32_t id, const int8_t a[16],
                                  const int8_t b[16])
{
    write_staging(id, a, b);
    npu_fence();
    NPU_REG(NPU_COMMIT) = 1u;
    trigger_reset();
    for (;;) {
        __asm__ volatile("wfi");
    }
}

/* --- test matrices (hand-written, no model dependency) ------------------- */

static const int8_t mat_a1[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
static const int8_t mat_b1[16] = {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
static const int8_t mat_a2[16] = {-1, -2, -3, -4, 1, 2, 3, 4, 0, -8, 7, -6, 5, -4, 3, -2};
static const int8_t mat_b2[16] = {2, -2, 2, -2, 3, -3, 3, -3, 5, 5, -5, -5, 7, 0, 7, 0};
static const int8_t mat_a3[16] = {127, -128, 127, -128, 1, -1, 1, -1, 64, 64, -64, -64, 0, 0, 0, 1};
static const int8_t mat_b3[16] = {-128, 127, 0, 1, -1, 0, 127, -128, 2, -2, 2, -2, 4, 4, 4, 4};
static const int8_t mat_a4[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
static const int8_t mat_b4[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
static const int8_t mat_a5[16] = {-3, 6, -9, 12, 15, -18, 21, -24, 2, -4, 6, -8, 10, -12, 14, -16};
static const int8_t mat_b5[16] = {10, -10, 10, -10, 1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4};

/* --- normal-image main flow ---------------------------------------------- */

#if !defined(MMIO_TIMEOUT_VARIANT) && !defined(MMIO_UNEXPECTED_TRAP_VARIANT)

static void run_phase0(void)
{
    int32_t ref[16];

    check_u32(NPU_REG(NPU_ID), NPU_ID_VALUE, 1u);
    check_u32(NPU_REG(NPU_STATUS), 0u, 2u);
    trap_register_roundtrip_check(9100u);

    /* Task A: full protocol + post-COMMIT staging rewrite. */
    ref_matmul(mat_a1, mat_b1, ref);
    verify_task(0x11111111u, mat_a1, mat_b1, ref, 3u, 1u, 0u);

    /* Task B: busy COMMIT must trap; the task still completes correctly. */
    ref_matmul(mat_a2, mat_b2, ref);
    {
        int rc;
        uint32_t base = 3u + 147u;
        rc = npu_submit(0x22222222u, mat_a2, mat_b2);
        check_i32((int32_t)rc, NPU_OK, base);
        expect_trap(7u, NPU_BASE + NPU_COMMIT, 0u);
        NPU_REG(NPU_COMMIT) = 1u;
        check_trap_fired(base + 1u);
        expect_trap(7u, NPU_BASE + NPU_COMMIT, 0u);
        NPU_REG(NPU_COMMIT) = 2u;
        check_trap_fired(base + 2u);
        for (uint32_t beat = 0; beat < 16u; ++beat) {
            npu_result_word_t w;
            uint32_t b = base + 3u + 9u * beat;
            rc = npu_wait_result(1000u);
            check_i32((int32_t)rc, NPU_OK, b);
            rc = npu_read_result(&w);
            check_i32((int32_t)rc, NPU_OK, b + 1u);
            check_u32(w.task_id, 0x22222222u, b + 2u);
            check_u32((uint32_t)w.index, beat, b + 3u);
            check_u32((uint32_t)w.last, (beat == 15u) ? 1u : 0u, b + 4u);
            check_i32(w.value, ref[beat], b + 5u);
            rc = npu_read_result(&w);
            check_i32((int32_t)rc, NPU_OK, b + 6u);
            check_i32(w.value, ref[beat], b + 7u);
            rc = npu_ack_result();
            check_i32((int32_t)rc, NPU_OK, b + 8u);
        }
    }

    /* Illegal access suite (IDLE): every access must trap with the exact
     * mcause/mtval, and staging must stay untouched. */
    {
        uint32_t base = 3u + 147u + 147u;
        expect_trap(5u, NPU_BASE + 0x040u, 0u);
        (void)NPU_REG(0x040u);
        check_trap_fired(base);
        expect_trap(5u, NPU_BASE + NPU_COMMIT, 0u);
        (void)NPU_REG(NPU_COMMIT);
        check_trap_fired(base + 4u);
        expect_trap(7u, NPU_BASE + NPU_ID, 0u);
        NPU_REG(NPU_ID) = 1u;
        check_trap_fired(base + 8u);
        expect_trap(7u, NPU_BASE + NPU_A0, 0u);
        *(volatile uint8_t *)(uintptr_t)(NPU_BASE + NPU_A0) = 0x5Au;
        check_trap_fired(base + 12u);
        expect_trap(5u, NPU_BASE + NPU_RESULT_VALUE, 0u);
        (void)*(volatile uint16_t *)(uintptr_t)(NPU_BASE + NPU_RESULT_VALUE);
        check_trap_fired(base + 16u);
        expect_trap(5u, 0u, 1u);   /* misaligned lw: split accesses fault */
        /* Force a single 32-bit load at an unaligned address: the C
         * compiler may split a discarded volatile misaligned load into
         * two separate lhu instructions, which would fault twice (second
         * trap unarmed -> fail 200). One lw makes Ibex's hardware split
         * fault on the first partial request and raise exactly one trap
         * (mtval wildcarded, v2-mmio-spec.md §9.10). */
        {
            uintptr_t misaddr = NPU_BASE + 0x006u;
            __asm__ volatile ("lw zero, 0(%0)" : : "r"(misaddr) : "memory");
        }
        check_trap_fired(base + 20u);
        expect_trap(7u, NPU_BASE + NPU_RESULT_ACK, 0u);
        NPU_REG(NPU_RESULT_ACK) = 1u;
        check_trap_fired(base + 24u);
        expect_trap(5u, NPU_BASE + NPU_RESULT_ID, 0u);
        (void)NPU_REG(NPU_RESULT_ID);
        check_trap_fired(base + 28u);
        expect_trap(7u, NPU_BASE + NPU_COMMIT, 0u);
        NPU_REG(NPU_COMMIT) = 2u;
        check_trap_fired(base + 32u);
        expect_trap(7u, NPU_BASE + NPU_STATUS, 0u);
        NPU_REG(NPU_STATUS) = 1u;
        check_trap_fired(base + 36u);
        /* Task B's submit rewrote the staging area (TASK_ID=0x22222222)
         * before the illegal accesses; it must be unchanged by them. */
        check_u32(NPU_REG(NPU_TASK_ID), 0x22222222u, base + 40u);
    }

    /* Task C: result backpressure (hold beat 0 without ACK). */
    ref_matmul(mat_a3, mat_b3, ref);
    verify_task(0x33333333u, mat_a3, mat_b3, ref, 3u + 147u + 147u + 41u,
                0u, 1u);
}

static void run_phase1_after_reset(void)
{
    int32_t ref[16];

    check_u32(NPU_REG(NPU_ID), NPU_ID_VALUE, 485u);
    check_u32(NPU_REG(NPU_STATUS), 0u, 486u);
    expect_trap(5u, NPU_BASE + NPU_RESULT_VALUE, 0u);
    (void)NPU_REG(NPU_RESULT_VALUE);
    check_trap_fired(487u);
    check_u32(NPU_REG(NPU_TASK_ID), 0u, 491u);

    /* Fresh complete task after the compute-phase reset. */
    ref_matmul(mat_a4, mat_b4, ref);
    verify_task(0x55555555u, mat_a4, mat_b4, ref, 492u, 0u, 0u);
    trap_stack_check(9020u);

    /* Arm R2: hold beat 0 of a new task, then trigger the reset. */
    {
        int rc;
        npu_result_word_t w;
        ref_matmul(mat_a5, mat_b5, ref);
        rc = npu_submit(0x66666666u, mat_a5, mat_b5);
        check_i32((int32_t)rc, NPU_OK, 637u);
        rc = npu_wait_result(1000u);
        check_i32((int32_t)rc, NPU_OK, 638u);
        rc = npu_read_result(&w);
        check_i32((int32_t)rc, NPU_OK, 639u);
        check_u32(w.task_id, 0x66666666u, 640u);
        check_u32((uint32_t)w.index, 0u, 641u);
        check_u32((uint32_t)w.last, 0u, 642u);
        check_i32(w.value, ref[0], 643u);
        reset_phase = 2u;
        trigger_reset();
        for (;;) {
            __asm__ volatile("wfi");
        }
    }
}

static void run_phase2_after_reset(void)
{
    int32_t ref[16];

    check_u32(NPU_REG(NPU_ID), NPU_ID_VALUE, 644u);
    check_u32(NPU_REG(NPU_STATUS), 0u, 645u);
    expect_trap(5u, NPU_BASE + NPU_RESULT_ID, 0u);
    (void)NPU_REG(NPU_RESULT_ID);
    check_trap_fired(646u);

    ref_matmul(mat_a1, mat_b1, ref);
    verify_task(0x77777777u, mat_a1, mat_b1, ref, 650u, 0u, 0u);

    /* Timeout phase: bounded poll completes normally in the normal image. */
    {
        int rc;
        ref_matmul(mat_a2, mat_b2, ref);
        rc = npu_submit(0x88888888u, mat_a2, mat_b2);
        check_i32((int32_t)rc, NPU_OK, 795u);
        rc = npu_wait_result(1000u);
        check_i32((int32_t)rc, NPU_OK, 796u);
        for (uint32_t beat = 0; beat < 16u; ++beat) {
            npu_result_word_t w;
            npu_result_word_t w2;
            uint32_t b = 797u + 9u * beat;
            rc = npu_wait_result(1000u);
            check_i32((int32_t)rc, NPU_OK, b);
            rc = npu_read_result(&w);
            check_i32((int32_t)rc, NPU_OK, b + 1u);
            check_u32(w.task_id, 0x88888888u, b + 2u);
            check_u32((uint32_t)w.index, beat, b + 3u);
            check_u32((uint32_t)w.last, (beat == 15u) ? 1u : 0u, b + 4u);
            check_i32(w.value, ref[beat], b + 5u);
            rc = npu_read_result(&w2);
            check_i32((int32_t)rc, NPU_OK, b + 6u);
            check_i32(w2.value, ref[beat], b + 7u);
            rc = npu_ack_result();
            check_i32((int32_t)rc, NPU_OK, b + 8u);
        }
        check_u32(NPU_REG(NPU_STATUS), 0u, 941u);
    }

    reset_phase = 5u;
}

int main(void)
{
    trap_stack_init();
    if (reset_phase == 0u) {
        run_phase0();
        trap_stack_check(9000u);
        reset_phase = 1u;
        submit_r1_and_trigger(0x44444444u, mat_a4, mat_b4);
        /* not reached: the TB reset restarts the CPU */
        fail(90u);
    } else if (reset_phase == 1u) {
        run_phase1_after_reset();
        /* not reached (R2 trigger inside) */
        fail(91u);
    } else if (reset_phase == 2u) {
        run_phase2_after_reset();
        trap_stack_check(9040u);
        /* falls through to the final count check and pass marker */
    }

    if (checks_run != EXPECTED_CHECKS) {
        puts_raw("MMIO_CHECK_COUNT actual=");
        put_u32(checks_run);
        putc_raw((uint32_t)'\n');
        fail(93u);
    }
    puts_raw("MMIO_TEST_PASS checks=");
    put_u32(checks_run);
    putc_raw((uint32_t)'\n');
    platform_finish(0);
}

#elif defined(MMIO_TIMEOUT_VARIANT)

/* MMIO_TIMEOUT_VARIANT: deterministic timeout + full-system recovery */

int main(void)
{
    trap_stack_init();
    if (reset_phase == 0u) {
        int rc;
        int32_t ref[16];

        check_u32(NPU_REG(NPU_ID), NPU_ID_VALUE, 1u);
        rc = npu_submit(0xAAAA0001u, mat_a1, mat_b1);
        check_i32((int32_t)rc, NPU_OK, 2u);
        /* cmd_ready is blocked by the TB (+npu_block_issue): the bounded
         * poll must exhaust itself deterministically. */
        rc = npu_wait_result(1000u);
        if (rc == NPU_ETIMEOUT) {
            check_i32((int32_t)rc, NPU_ETIMEOUT, 3u);
            puts_raw("MMIO_TIMEOUT_DETECTED rc=-6\n");
            reset_phase = 1u;
            trigger_reset();
            for (;;) {
                __asm__ volatile("wfi");
            }
        }
        fail(4u);   /* blockage missing: the timeout did not occur */
    }

    /* After the injected reset (block disarmed): full re-init and a fresh
     * complete task; old task state must not leak. */
    check_u32(NPU_REG(NPU_ID), NPU_ID_VALUE, 5u);
    check_u32(NPU_REG(NPU_STATUS), 0u, 6u);
    {
        int32_t ref[16];
        ref_matmul(mat_a3, mat_b3, ref);
        verify_task(0xAAAA0002u, mat_a3, mat_b3, ref, 7u, 0u, 0u);
    }

    if (checks_run != EXPECTED_CHECKS) {
        puts_raw("MMIO_CHECK_COUNT actual=");
        put_u32(checks_run);
        putc_raw((uint32_t)'\n');
        fail(95u);
    }
    puts_raw("MMIO_TEST_PASS checks=");
    put_u32(checks_run);
    puts_raw(" variant=timeout_recovery\n");
    platform_finish(0);
}

#else /* MMIO_UNEXPECTED_TRAP_VARIANT: an unarmed trap must fail */

int main(void)
{
    trap_stack_init();
    __asm__ volatile ("ecall" ::: "memory");
    fail(97u);   /* not reached: trap_c_handler fails with status 200 */
}

#endif /* MMIO_TIMEOUT_VARIANT / MMIO_UNEXPECTED_TRAP_VARIANT */
