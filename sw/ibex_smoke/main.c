/*
 * V2-T01 Ibex bare-metal smoke firmware.
 *
 * Runs deterministic arithmetic, .data/.bss, stack and full-RAM probes on the
 * pinned Ibex simple-system simulation.  Only a real CPU execution can produce
 * the completion marker: main() prints IBEX_SMOKE_PASS checks=65 and start.S
 * then asks platform_finish(0) to write the SimCtrl halt request.
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>

#define SIM_CTRL_BASE 0x20000u
#define SIM_CTRL_OUT  0x00000u
#define SIM_CTRL_CTRL 0x00008u

#define SMOKE_CHECKS 65u

/* Test-only build switches used by scripts/check_ibex.py negative paths. */
#ifdef IBEX_SMOKE_FORCE_FAIL_ID
#define FORCED_FAIL_ID ((uint32_t)IBEX_SMOKE_FORCE_FAIL_ID)
#endif

#define FAIL_CHECK_COUNT 250
#define FAIL_EXCEPTION   254

static volatile uint32_t data_sentinels[8] = {
    0x11223344u,
    0x89ABCDEFu,
    0x00000001u,
    0x7FFFFFFFu,
    0x80000000u,
    0xFFFFFFFFu,
    0x0F0F0F0Fu,
    0xA5A5A5A5u,
};

static const uint32_t expected_sentinels[8] = {
    0x11223344u,
    0x89ABCDEFu,
    0x00000001u,
    0x7FFFFFFFu,
    0x80000000u,
    0xFFFFFFFFu,
    0x0F0F0F0Fu,
    0xA5A5A5A5u,
};

static volatile uint32_t bss_words[16];
static uint32_t checks_run;

__attribute__((noreturn)) void platform_finish(int status);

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

__attribute__((noreturn)) void platform_finish(int status)
{
    if (status != 0) {
        puts_raw("IBEX_SMOKE_FAIL status=");
        put_u32((uint32_t)status);
        putc_raw((uint32_t)'\n');
    }
    *(volatile uint32_t *)(SIM_CTRL_BASE + SIM_CTRL_CTRL) = 1u;
    for (;;) {
        __asm__ volatile("wfi");
    }
}

static void check_eq(uint32_t actual, uint32_t expected, uint32_t id)
{
#ifdef IBEX_SMOKE_FORCE_FAIL_ID
    if (id == FORCED_FAIL_ID) {
        actual ^= 1u;
    }
#endif
    if (actual != expected) {
        platform_finish((int)id);
    }
    checks_run++;
}

int main(void)
{
    uint32_t index;
    uint32_t sum;
    uint32_t sp_value;
    volatile uint32_t *stack_probe;
    static const uint32_t probe_addrs[4] = {
        0x1F0000u,
        0x1F0004u,
        0x1FFFF8u,
        0x1FFFFCu,
    };
    volatile int32_t sa = -12345;
    volatile int32_t sb = 6789;
    volatile int32_t sn = -1000000;
    volatile int32_t sd = 7;
    volatile uint32_t ua = 65535u;
    volatile uint32_t ub = 65537u;
    volatile uint32_t un = 4000000000u;
    volatile uint32_t ud = 3u;
    volatile uint32_t shift_in = 0x80000000u;
    volatile uint32_t packed = 0xA5C33C5Au;
    volatile uint32_t xor_a = 0x0F0F0F0Fu;
    volatile uint32_t xor_b = 0xFFFF0000u;

    for (index = 0u; index < 8u; index++) {
        check_eq(data_sentinels[index], expected_sentinels[index], 1u + index);
    }

    sum = 0u;
    for (index = 0u; index < 8u; index++) {
        sum += data_sentinels[index];
    }
    check_eq(sum, 0x4F82B5E6u, 9u);

    for (index = 0u; index < 16u; index++) {
        check_eq(bss_words[index], 0u, 10u + index);
    }

    for (index = 0u; index < 16u; index++) {
        bss_words[index] = 0xC0DE0000u + index;
    }
    for (index = 0u; index < 16u; index++) {
        check_eq(bss_words[index], 0xC0DE0000u + index, 26u + index);
    }

    check_eq((uint32_t)(sa * sb), 0xFB012863u, 42u);
    check_eq(ua * ub, 0xFFFFFFFFu, 43u);
    check_eq((uint32_t)(sn / sd), 0xFFFDD1F7u, 44u);
    check_eq((uint32_t)(sn % sd), 0xFFFFFFFFu, 45u);
    check_eq(un / ud, 1333333333u, 46u);
    check_eq(un % ud, 1u, 47u);
    check_eq(shift_in >> 31, 1u, 48u);
    check_eq((uint32_t)((int32_t)shift_in >> 31), 0xFFFFFFFFu, 49u);
    check_eq((uint32_t)(int32_t)(int8_t)0x80, 0xFFFFFF80u, 50u);
    check_eq((uint32_t)(int32_t)(int16_t)0x8000, 0xFFFF8000u, 51u);
    check_eq((packed >> 8) & 0xFFu, 0x3Cu, 52u);
    check_eq(xor_a ^ xor_b, 0xF0F00F0Fu, 53u);

    __asm__ volatile("mv %0, sp" : "=r"(sp_value));
    stack_probe = (volatile uint32_t *)(sp_value - 128u);
    stack_probe[0] = 0x13572468u;
    stack_probe[1] = 0x24681357u;
    stack_probe[2] = 0xDEADBEEFu;
    stack_probe[3] = 0xCAFEBABEu;
    check_eq(stack_probe[0], 0x13572468u, 54u);
    check_eq(stack_probe[1], 0x24681357u, 55u);
    check_eq(stack_probe[2], 0xDEADBEEFu, 56u);
    check_eq(stack_probe[3], 0xCAFEBABEu, 57u);

    for (index = 0u; index < 4u; index++) {
        volatile uint32_t *probe = (volatile uint32_t *)probe_addrs[index];
        uint32_t pattern = 0xA0000000u ^ probe_addrs[index];

        *probe = pattern;
        check_eq(*probe, pattern, 58u + 2u * index);
        *probe = ~pattern;
        check_eq(*probe, ~pattern, 59u + 2u * index);
    }

    if (checks_run != SMOKE_CHECKS) {
        platform_finish(FAIL_CHECK_COUNT);
    }

#ifdef IBEX_SMOKE_NO_HALT
    for (;;) {
        __asm__ volatile("nop");
    }
#endif

    puts_raw("IBEX_SMOKE_PASS checks=");
    put_u32(checks_run);
    putc_raw((uint32_t)'\n');
    return 0;
}
