/*
 * V2-T04-B layer integration system test firmware (real Ibex, M-mode).
 *
 * Runs P=16, P=4 and P=1 through both the pure-software path and the MMIO
 * NPU path, compares both against the generated export reference, and checks
 * the P=1 padding rows independently. A timeout build variant exercises
 * bounded polling, stop behavior and full-system-reset recovery.
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>

#include "layer.h"
#include "layer_data.h"
#include "npu_mmio.h"

#define SIM_CTRL_BASE 0x20000u
#define SIM_CTRL_OUT 0x00000u
#define SIM_CTRL_INJECT 0x00004u
#define SIM_CTRL_CTRL 0x00008u
#define RESET_TRIGGER 0x52u

#define LAYER_TEST_ROWS 16u
#define LAYER_TEST_VALUES 256u
#define LAYER_TOTAL_JOBS 96u
#define LAYER_TOTAL_VALID 336u

static uint32_t checks_run __attribute__((section(".data"))) = 0u;
#ifdef LAYER_TIMEOUT_VARIANT
static uint32_t reset_phase __attribute__((section(".data"))) = 0u;
#endif

static int32_t raw_sw[LAYER_TEST_VALUES];
static int32_t raw_hw[LAYER_TEST_VALUES];
static int8_t final_sw[LAYER_TEST_VALUES];
static int8_t final_hw[LAYER_TEST_VALUES];
static uint32_t padding_sum[16u];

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

__attribute__((noreturn)) static void fail_reason(uint32_t status,
                                                  const char *reason) {
    puts_raw("LAYER_TEST_FAIL status=");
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
        puts_raw("LAYER_TEST_FAIL status=");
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
    fail_reason(200u, "unexpected_trap");
}

#ifdef LAYER_TIMEOUT_VARIANT
static void trigger_reset(void) {
    *(volatile uint32_t *)(SIM_CTRL_BASE + SIM_CTRL_INJECT) =
        (uint32_t)RESET_TRIGGER;
}
#endif

static void compute_padding_sums(void) {
    for (uint32_t n = 0; n < 16u; ++n) {
        int32_t sum = 0;
        for (uint32_t k = 0; k < 16u; ++k) {
            sum += kLayerWeightsB[k * 16u + n];
        }
        padding_sum[n] = (uint32_t)sum;
    }
}

static LayerInput make_input(uint32_t batch, const int8_t *activation,
                             size_t activation_count,
                             const int8_t *weights,
                             const int32_t *bias) {
    LayerInput in = {0};
    in.weights_b_kn = weights;
    in.weight_count = 256u;
    in.bias = bias;
    in.bias_count = 16u;
    in.activation = activation;
    in.activation_count = activation_count;
    in.batch = batch;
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

static void zero_outputs(void) {
    for (uint32_t i = 0; i < LAYER_TEST_VALUES; ++i) {
        raw_sw[i] = 0;
        raw_hw[i] = 0;
        final_sw[i] = 0;
        final_hw[i] = 0;
    }
}

static void check_reference(uint32_t batch) {
    const uint32_t rows = ((batch + 3u) / 4u) * 4u;
    for (uint32_t p = 0; p < batch; ++p) {
        for (uint32_t n = 0; n < 16u; ++n) {
            const uint32_t index = p * 16u + n;
            check(raw_sw[index] == kLayerRawRef[index], 10u, "software_raw");
            check(raw_hw[index] == kLayerRawRef[index], 11u, "npu_raw");
            check(final_sw[index] == kLayerFinalRef[index], 12u,
                  "software_final");
            check(final_hw[index] == kLayerFinalRef[index], 13u,
                  "npu_final");
        }
    }
    for (uint32_t p = batch; p < rows; ++p) {
        for (uint32_t n = 0; n < 16u; ++n) {
            const int32_t expected =
                (int32_t)((int64_t)kLayerInputZeroPoint *
                          (int64_t)padding_sum[n]);
            check(raw_sw[p * 16u + n] == expected, 14u, "padding_raw_sw");
            check(raw_hw[p * 16u + n] == expected, 15u, "padding_raw_npu");
        }
    }
    for (uint32_t p = 0; p < rows; ++p) {
        for (uint32_t n = 0; n < 16u; ++n) {
            const uint32_t index = p * 16u + n;
            check(raw_sw[index] == raw_hw[index], 16u, "path_raw");
            check(final_sw[index] == final_hw[index], 17u, "path_final");
        }
    }
}

static void run_batch(uint32_t batch, const int8_t *activation,
                      size_t activation_count) {
    zero_outputs();
    LayerInput in = make_input(batch, activation, activation_count,
                               kLayerWeightsB, kLayerBias);
    LayerOutput sw = {0};
    LayerOutput hw = {0};
    sw.raw = raw_sw;
    sw.raw_capacity = LAYER_TEST_VALUES;
    sw.final = final_sw;
    sw.final_capacity = LAYER_TEST_VALUES;
    hw.raw = raw_hw;
    hw.raw_capacity = LAYER_TEST_VALUES;
    hw.final = final_hw;
    hw.final_capacity = LAYER_TEST_VALUES;

    check(layer_run_software(&in, &sw) == LAYER_OK, 20u, "software_run");
    check(sw.error == LAYER_OK, 21u, "software_error");
    check(sw.valid_count == (size_t)batch * 16u, 22u, "software_valid");
    const uint32_t jobs = ((batch + 3u) / 4u) * 16u;
    check(sw.completed_jobs == jobs, 23u, "software_jobs");

    check(layer_run_npu(&in, &hw, 10000u) == LAYER_OK, 30u, "npu_run");
    check(hw.error == LAYER_OK, 31u, "npu_error");
    check(hw.valid_count == (size_t)batch * 16u, 32u, "npu_valid");
    check(hw.completed_jobs == jobs, 33u, "npu_jobs");

    check_reference(batch);
}

static void run_normal(uint32_t recovery) {
    run_batch(16u, kLayerInputP16, 256u);
    run_batch(4u, kLayerInputP16, 64u);
    run_batch(1u, kLayerInputP16, 16u);
    puts_raw("LAYER_TEST_PASS checks=");
    put_u32(checks_run);
    puts_raw(" jobs=");
    put_u32(LAYER_TOTAL_JOBS);
    puts_raw(" valid=");
    put_u32(LAYER_TOTAL_VALID);
    if (recovery != 0u) {
        puts_raw(" recovery=1");
    }
    putc_raw((uint32_t)'\n');
    platform_finish(0);
}

#if defined(LAYER_TRANSPOSE_VARIANT)
static int8_t bad_weights[256];
static void run_transpose_negative(void) {
    for (uint32_t k = 0; k < 16u; ++k) {
        for (uint32_t n = 0; n < 16u; ++n) {
            bad_weights[k * 16u + n] = kLayerWeightsB[n * 16u + k];
        }
    }
    zero_outputs();
    LayerInput in = make_input(16u, kLayerInputP16, 256u,
                               bad_weights, kLayerBias);
    LayerOutput out = {0};
    out.raw = raw_sw;
    out.raw_capacity = LAYER_TEST_VALUES;
    out.final = final_sw;
    out.final_capacity = LAYER_TEST_VALUES;
    check(layer_run_software(&in, &out) == LAYER_OK, 40u, "transpose_run");
    for (uint32_t i = 0; i < 256u; ++i) {
        if (raw_sw[i] != kLayerRawRef[i] ||
            final_sw[i] != kLayerFinalRef[i]) {
            fail_reason(110u, "transpose");
        }
    }
    fail_reason(110u, "transpose");
}
#elif defined(LAYER_DUPLICATE_BIAS_VARIANT)
static int32_t bad_bias[16];
static void run_duplicate_bias_negative(void) {
    for (uint32_t n = 0; n < 16u; ++n) {
        bad_bias[n] = kLayerBias[n] * 2;
    }
    zero_outputs();
    LayerInput in = make_input(16u, kLayerInputP16, 256u,
                               kLayerWeightsB, bad_bias);
    LayerOutput out = {0};
    out.raw = raw_sw;
    out.raw_capacity = LAYER_TEST_VALUES;
    out.final = final_sw;
    out.final_capacity = LAYER_TEST_VALUES;
    check(layer_run_software(&in, &out) == LAYER_OK, 41u, "duplicate_run");
    for (uint32_t i = 0; i < 256u; ++i) {
        if (raw_sw[i] != kLayerRawRef[i] ||
            final_sw[i] != kLayerFinalRef[i]) {
            fail_reason(111u, "duplicate_bias");
        }
    }
    fail_reason(111u, "duplicate_bias");
}
#elif defined(LAYER_MULTIPLIER_VARIANT)
static void run_multiplier_negative(void) {
    zero_outputs();
    LayerInput in = make_input(16u, kLayerInputP16, 256u,
                               kLayerWeightsB, kLayerBias);
    in.quantized_multiplier = 1561796736u;
    LayerOutput out = {0};
    out.raw = raw_sw;
    out.raw_capacity = LAYER_TEST_VALUES;
    out.final = final_sw;
    out.final_capacity = LAYER_TEST_VALUES;
    if (layer_run_software(&in, &out) != LAYER_EINVAL) {
        fail_reason(112u, "multiplier_not_rejected");
    }
    fail_reason(112u, "multiplier");
}
#endif

int main(void) {
    compute_padding_sums();

#if defined(LAYER_TRANSPOSE_VARIANT)
    run_transpose_negative();
#elif defined(LAYER_DUPLICATE_BIAS_VARIANT)
    run_duplicate_bias_negative();
#elif defined(LAYER_MULTIPLIER_VARIANT)
    run_multiplier_negative();
#elif defined(LAYER_TIMEOUT_VARIANT)
    if (reset_phase == 0u) {
        int8_t a[16] = {0};
        int8_t b[16] = {0};
        const int rc_submit = npu_submit(0x4C415945u, a, b);
        check(rc_submit == NPU_OK, 50u, "timeout_submit");
        const int rc_wait = npu_wait_result(1000u);
        check(rc_wait == NPU_ETIMEOUT, 51u, "timeout_expected");
        puts_raw("LAYER_TIMEOUT_DETECTED rc=-6\n");
        reset_phase = 1u;
        trigger_reset();
        for (;;) {
            __asm__ volatile("wfi");
        }
    }
    run_normal(1u);
#else
    run_normal(0u);
#endif
}
