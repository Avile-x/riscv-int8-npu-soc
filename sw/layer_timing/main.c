/*
 * V2-T05-B firmware: one clean boot, one scenario/batch timing sample.
 * The accepted layer.c implementation is called unchanged.
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>

#include "layer.h"
#include "layer_data.h"
#include "timing.h"

#define SIM_CTRL_BASE 0x20000u
#define SIM_CTRL_OUT 0x00000u
#define SIM_CTRL_INJECT 0x00004u
#define SIM_CTRL_CTRL 0x00008u
#define RESET_TRIGGER 0x52u

#define TIMING_TEST_VALUES 256u

#if TIMING_BATCH == 16
#define TIMING_ACTIVATION_COUNT 256u
#elif TIMING_BATCH == 4
#define TIMING_ACTIVATION_COUNT 64u
#elif TIMING_BATCH == 1
#define TIMING_ACTIVATION_COUNT 16u
#else
#error "TIMING_BATCH must be 16, 4 or 1"
#endif

#if TIMING_SCENARIO == TIMING_SCENARIO_SOFTWARE
#define TIMING_SCENARIO_TEXT "software"
#elif TIMING_SCENARIO == TIMING_SCENARIO_END_TO_END
#define TIMING_SCENARIO_TEXT "end_to_end"
#else
#error "TIMING_SCENARIO must be TIMING_SCENARIO_SOFTWARE or END_TO_END"
#endif

static uint32_t checks_run;
static int32_t raw_out[TIMING_TEST_VALUES];
static int8_t final_out[TIMING_TEST_VALUES];
static uint32_t padding_sum[16];
static uint32_t output_hash_value;

#ifdef TIMING_RESET_NEGATIVE
static volatile uint32_t reset_phase __attribute__((section(".data"))) = 0u;
#endif

__attribute__((noreturn)) void platform_finish(int status);

static void putc_raw(uint32_t c) {
    *(volatile uint32_t *)(SIM_CTRL_BASE + SIM_CTRL_OUT) =
        (uint32_t)(uint8_t)c;
}

static void puts_raw(const char *text) {
    while (*text != '\0') {
        putc_raw((uint32_t)*text);
        text++;
    }
}

static void put_u32(uint32_t value) {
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

static void put_u32_hex8(uint32_t value) {
    static const char hex[] = "0123456789abcdef";
    for (int shift = 28; shift >= 0; shift -= 4) {
        putc_raw((uint32_t)hex[(value >> (uint32_t)shift) & 0xFu]);
    }
}

static void put_u64_hex(uint64_t value) {
    union {
        uint64_t u64;
        struct {
            uint32_t lo;
            uint32_t hi;
        } word;
    } parts;
    parts.u64 = value;
    put_u32_hex8(parts.word.hi);
    put_u32_hex8(parts.word.lo);
}

__attribute__((noreturn)) static void fail_reason(uint32_t status,
                                                  const char *reason) {
    puts_raw("TIMING_TEST_FAIL status=");
    put_u32(status);
    puts_raw(" reason=");
    puts_raw(reason);
    putc_raw((uint32_t)'\n');
    platform_finish(0);
}

static void check(int condition, uint32_t status, const char *reason) {
    checks_run++;
    if (!condition) {
        fail_reason(status, reason);
    }
}

__attribute__((noreturn)) void platform_finish(int status) {
    if (status != 0) {
        puts_raw("TIMING_TEST_FAIL status=");
        put_u32((uint32_t)status);
        putc_raw((uint32_t)'\n');
    }
    *(volatile uint32_t *)(SIM_CTRL_BASE + SIM_CTRL_CTRL) = 1u;
    for (;;) {
        __asm__ volatile("wfi");
    }
}

uint32_t trap_c_handler(uint32_t mcause, uint32_t mtval, uint32_t mepc) {
    (void)mcause;
    (void)mtval;
    (void)mepc;
    timing_trap_seen = 1u;
    fail_reason(200u, "unexpected_trap");
}

static void compute_padding_sums(void) {
    for (uint32_t n = 0; n < 16u; ++n) {
        int32_t sum = 0;
        for (uint32_t k = 0; k < 16u; ++k) {
            sum += kLayerWeightsB[k * 16u + n];
        }
        padding_sum[n] = (uint32_t)sum;
    }
}

static LayerInput make_input(void) {
    LayerInput in = {0};
    in.weights_b_kn = kLayerWeightsB;
    in.weight_count = 256u;
    in.bias = kLayerBias;
    in.bias_count = 16u;
    in.activation = kLayerInputP16;
    in.activation_count = TIMING_ACTIVATION_COUNT;
    in.batch = TIMING_BATCH;
    in.input_features = 16u;
    in.output_features = 16u;
    in.tile = 4u;
    in.input_scale_bits = kLayerInputScaleBits;
    in.weight_scale_bits = kLayerWeightScaleBits;
    in.output_scale_bits = kLayerOutputScaleBits;
    in.input_zero_point = kLayerInputZeroPoint;
    in.weight_zero_point = kLayerWeightZeroPoint;
    in.output_zero_point = kLayerOutputZeroPoint;
    in.quantized_multiplier = kLayerQuantizedMultiplier;
    in.quantized_shift = kLayerQuantizedShift;
    return in;
}

static uint32_t fnv_step(uint32_t hash, uint8_t value) {
    hash ^= (uint32_t)value;
    return hash * 16777619u;
}

static uint32_t compute_output_hash(void) {
    uint32_t hash = 2166136261u;
    for (uint32_t i = 0; i < (uint32_t)TIMING_BATCH * 16u; ++i) {
        const uint32_t raw = (uint32_t)raw_out[i];
        hash = fnv_step(hash, (uint8_t)(raw & 0xFFu));
        hash = fnv_step(hash, (uint8_t)((raw >> 8) & 0xFFu));
        hash = fnv_step(hash, (uint8_t)((raw >> 16) & 0xFFu));
        hash = fnv_step(hash, (uint8_t)((raw >> 24) & 0xFFu));
        hash = fnv_step(hash, (uint8_t)final_out[i]);
    }
    return hash;
}

#ifdef TIMING_RESET_NEGATIVE
void timing_test_reset_hook(void) {
    reset_phase = 1u;
    *(volatile uint32_t *)(SIM_CTRL_BASE + SIM_CTRL_INJECT) =
        (uint32_t)RESET_TRIGGER;
    for (;;) {
        __asm__ volatile("wfi");
    }
}
#endif

static void verify_output(const LayerOutput *out) {
    const uint32_t batch = TIMING_BATCH;
    const uint32_t rows = ((batch + 3u) / 4u) * 4u;
    const uint32_t jobs = ((batch + 3u) / 4u) * 16u;
    check(out->error == LAYER_OK, 20u, "output_error");
    check(out->valid_count == (size_t)batch * 16u, 21u, "valid_count");
    check(out->completed_jobs == jobs, 22u, "completed_jobs");
    for (uint32_t p = 0; p < batch; ++p) {
        for (uint32_t n = 0; n < 16u; ++n) {
            const uint32_t index = p * 16u + n;
            check(raw_out[index] == kLayerRawRef[index], 10u, "raw_ref");
            check(final_out[index] == kLayerFinalRef[index], 12u, "int8_ref");
        }
    }
    for (uint32_t p = batch; p < rows; ++p) {
        for (uint32_t n = 0; n < 16u; ++n) {
            const int32_t expected =
                (int32_t)((int64_t)kLayerInputZeroPoint *
                          (int64_t)padding_sum[n]);
            check(raw_out[p * 16u + n] == expected, 14u, "padding_raw");
        }
    }
}

int main(void) {
#ifdef TIMING_RESET_NEGATIVE
    if (reset_phase != 0u) {
        puts_raw("TIMING_RESET_OBSERVED\n");
        platform_finish(0);
    }
#endif
    compute_padding_sums();
    LayerInput in = make_input();
    LayerOutput out = {0};
    out.raw = raw_out;
    out.raw_capacity = TIMING_TEST_VALUES;
    out.final = final_out;
    out.final_capacity = TIMING_TEST_VALUES;

    puts_raw("TIMING_BEGIN scenario=");
    puts_raw(TIMING_SCENARIO_TEXT);
    puts_raw(" batch=");
    put_u32(TIMING_BATCH);
    putc_raw((uint32_t)'\n');

    TimingRecord record;
#if TIMING_SCENARIO == TIMING_SCENARIO_SOFTWARE
    int rc = measure_software_cycles(&in, &out, 1u, &record);
#else
    int rc = measure_end_to_end_cycles(&in, &out, 1u, &record);
#endif
    if (rc != TIMING_OK) {
        puts_raw("TIMING_TEST_FAIL status=");
        put_u32((uint32_t)(30u - rc));
        puts_raw(" reason=measure\n");
        platform_finish(0);
    }

    verify_output(&out);
    record.function_ok = 1u;
    output_hash_value = compute_output_hash();
    record.output_hash = output_hash_value;
    record.output_count = (uint32_t)TIMING_BATCH * 16u;
    puts_raw("TIMING_SAMPLE schema=");
    put_u32(record.schema_version);
    puts_raw(" scenario=");
    puts_raw(TIMING_SCENARIO_TEXT);
    puts_raw(" batch=");
    put_u32(record.batch);
    puts_raw(" jobs=");
    put_u32(record.jobs);
    puts_raw(" valid=");
    put_u32(record.valid_count);
    puts_raw(" raw_start=");
    put_u64_hex(record.raw_start);
    puts_raw(" raw_end=");
    put_u64_hex(record.raw_end);
    puts_raw(" raw_delta=");
    put_u64_hex(record.raw_delta);
    puts_raw(" read_overhead=");
    put_u64_hex(record.read_overhead);
    puts_raw(" overhead0=");
    put_u64_hex(record.read_overhead_samples[0]);
    puts_raw(" overhead1=");
    put_u64_hex(record.read_overhead_samples[1]);
    puts_raw(" overhead2=");
    put_u64_hex(record.read_overhead_samples[2]);
    puts_raw(" cycles=");
    put_u64_hex(record.cycles);
    puts_raw(" retries_start=");
    put_u32(record.read_retries_start);
    puts_raw(" retries_end=");
    put_u32(record.read_retries_end);
    puts_raw(" reset_epoch=");
    put_u32(record.reset_epoch);
    puts_raw(" inclusion=");
    put_u32(record.inclusion_mask);
    puts_raw(" wrap_count=0 output_hash=");
    put_u32(record.output_hash);
    puts_raw(" output_count=");
    put_u32(record.output_count);
    puts_raw(" function_ok=1\n");

    puts_raw("TIMING_FUNCTION_PASS checks=");
    put_u32(checks_run);
    puts_raw(" jobs=");
    put_u32(record.jobs);
    puts_raw(" valid=");
    put_u32(record.valid_count);
    putc_raw((uint32_t)'\n');
    puts_raw("TIMING_END\n");
    platform_finish(0);
}
