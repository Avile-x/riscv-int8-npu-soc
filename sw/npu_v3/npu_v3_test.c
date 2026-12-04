/*
 * V3 dual-clock system firmware: single-in-flight and 3-command pipelined
 * profiles over the V3 polling driver. Success marker is written through the
 * SimCtrl UART device so it is real device output.
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include "npu_v3.h"

#define SIM_CTRL_BASE 0x20000u
#define SIM_CTRL_OUT  0x00000u
#define SIM_CTRL_CTRL 0x00008u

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
    uint32_t count = 0u;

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
        puts_raw("V3_SYSTEM_FAIL status=");
        put_u32((uint32_t)status);
        putc_raw((uint32_t)'\n');
    }
    *(volatile uint32_t *)(SIM_CTRL_BASE + SIM_CTRL_CTRL) = 1u;
    for (;;) {
        __asm__ volatile ("wfi");
    }
}

static void fail(uint32_t status)
{
    platform_finish((int)status);
}

__attribute__((noreturn)) void platform_trap(uint32_t mcause, uint32_t mtval,
                                             uint32_t mepc)
{
    puts_raw("V3_SYSTEM_TRAP mcause=");
    put_u32(mcause);
    puts_raw(" mtval=");
    put_u32(mtval);
    puts_raw(" mepc=");
    put_u32(mepc);
    putc_raw((uint32_t)'\n');
    platform_finish(254);
}

static void check_u32(uint32_t actual, uint32_t expected, uint32_t status)
{
    if (actual != expected)
        fail(status);
    checks_run++;
}

static void check_i32(int32_t actual, int32_t expected, uint32_t status)
{
    if (actual != expected)
        fail(status);
    checks_run++;
}

static void ref_matmul(const int8_t a[16], const int8_t b[16],
                       int32_t out[16])
{
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t n = 0u; n < 4u; ++n) {
            int32_t acc = 0;
            for (uint32_t k = 0u; k < 4u; ++k)
                acc += (int32_t)a[4u * r + k] * (int32_t)b[4u * k + n];
            out[4u * r + n] = acc;
        }
    }
}

static void make_patterns(uint32_t task, int8_t a[16], int8_t b[16],
                          int32_t exp[16])
{
    for (uint32_t i = 0u; i < 16u; ++i) {
        a[i] = (int8_t)((int32_t)((task * 7u + i * 5u) % 11u) - 5);
        b[i] = (int8_t)((int32_t)((task * 3u + i * 7u) % 9u) - 4);
    }
    ref_matmul(a, b, exp);
}

static void wait_ready(void)
{
    if (npu_v3_wait_ready(1000000u) != NPU_V3_OK)
        fail(100u);
    checks_run++;
}

static void run_task(uint32_t task_id, uint32_t task)
{
    int8_t a[16];
    int8_t b[16];
    int32_t exp[16];
    npu_v3_result_t result;

    make_patterns(task, a, b, exp);
    wait_ready();
    if (npu_v3_submit(task_id, a, b) != NPU_V3_OK)
        fail(110u);
    checks_run++;

    for (uint32_t i = 0u; i < 16u; ++i) {
        if (npu_v3_wait_result(2000000u) != NPU_V3_OK)
            fail(120u + i);
        if (npu_v3_read_result(&result) != NPU_V3_OK)
            fail(140u + i);
        check_u32(result.task_id, task_id, 160u + i);
        check_u32(result.index, i, 180u + i);
        check_u32(result.last, (i == 15u) ? 1u : 0u, 200u + i);
        check_i32(result.value, exp[i], 220u + i);
        if (npu_v3_ack_result() != NPU_V3_OK)
            fail(240u + i);
        checks_run++;
    }
}

static void run_pipelined(void)
{
    int8_t a[3][16];
    int8_t b[3][16];
    int32_t exp[3][16];
    npu_v3_result_t result;

    for (uint32_t t = 0u; t < 3u; ++t)
        make_patterns(10u + t, a[t], b[t], exp[t]);

    for (uint32_t t = 0u; t < 3u; ++t) {
        uint32_t tries = 0u;
        int rc;
        do {
            rc = npu_v3_submit(0x4000u + t, a[t], b[t]);
            if (rc == NPU_V3_EBUSY) {
                uint32_t s = npu_v3_status();
                if (s & (NPU_V3_ST_FAULT | NPU_V3_ST_RESET_MISMATCH))
                    fail(260u);
                tries++;
                if (tries > 1000000u)
                    fail(261u);
            }
        } while (rc == NPU_V3_EBUSY);
        if (rc != NPU_V3_OK)
            fail(262u);
        checks_run++;
    }

    for (uint32_t t = 0u; t < 3u; ++t) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (npu_v3_wait_result(2000000u) != NPU_V3_OK)
                fail(280u + i);
            if (npu_v3_read_result(&result) != NPU_V3_OK)
                fail(300u + i);
            check_u32(result.task_id, 0x4000u + t, 320u + i);
            check_u32(result.index, i, 340u + i);
            check_u32(result.last, (i == 15u) ? 1u : 0u, 360u + i);
            check_i32(result.value, exp[t][i], 380u + i);
            if (npu_v3_ack_result() != NPU_V3_OK)
                fail(400u + i);
            checks_run++;
        }
    }
}

int main(void)
{
    uint32_t epoch;

    checks_run = 0u;
    if (NPU_V3_REG(NPU_V3_VERSION) != NPU_V3_VERSION_VALUE)
        fail(1u);
    if (NPU_V3_REG(NPU_V3_ID) != NPU_V3_ID_VALUE)
        fail(2u);
    wait_ready();
    epoch = NPU_V3_REG(NPU_V3_EPOCH) & 0xFu;
    if (epoch != 1u) {
        puts_raw("V3_SYSTEM_EPOCH epoch=");
        put_u32(epoch);
        putc_raw((uint32_t)'\n');
        fail(3u);
    }
    checks_run++;

    for (uint32_t t = 0u; t < 3u; ++t)
        run_task(0x3000u + t, t);
    run_pipelined();

    if (npu_v3_status() & (NPU_V3_ST_FAULT | NPU_V3_ST_RESET_MISMATCH))
        fail(500u);

    puts_raw("V3_SYSTEM_PASS tasks=6 beats=96 checks=");
    put_u32(checks_run);
    puts_raw(" epoch=");
    put_u32(epoch);
    putc_raw((uint32_t)'\n');
    return 0;
}
