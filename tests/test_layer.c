/*
 * V2-T04-B native C tests for the layer contract and software path.
 *
 * Compiled on the host with gcc; the NPU path is exercised on real Ibex by
 * scripts/check_layer.py. The reference outputs used here are computed from
 * a one-hot weight and are independent of the firmware test data generator.
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include <stdio.h>

#include "layer.h"

static int checks = 0;
static int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        checks++;                                                            \
        if (!(condition)) {                                                  \
            printf("LAYER_UNIT_FAIL line=%d\n", __LINE__);                   \
            failures++;                                                      \
        }                                                                    \
    } while (0)

static int8_t weights[256];
static int32_t bias[16];

static LayerInput make_input(uint32_t batch, const int8_t *activation,
                             size_t activation_count) {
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
    in.input_scale_bits = 0x3c5a519fu;
    in.weight_scale_bits = 0x3c327f7fu;
    in.output_scale_bits = 0x3c514f5du;
    in.input_zero_point = -128;
    in.weight_zero_point = 0;
    in.output_zero_point = -128;
    in.quantized_multiplier = 1561796795u;
    in.quantized_shift = -6;
    return in;
}

static void init_one_hot(void) {
    for (uint32_t i = 0; i < 256u; ++i) {
        weights[i] = 0;
    }
    for (uint32_t i = 0; i < 16u; ++i) {
        bias[i] = 0;
    }
    weights[0] = 1;
}

int main(void) {
    int8_t input[16] = {0};
    int8_t input4[64] = {0};
    int32_t raw[256];
    int8_t final[256];
    LayerOutput out = {0};
    out.raw = raw;
    out.raw_capacity = 256u;
    out.final = final;
    out.final_capacity = 256u;

    init_one_hot();
    input[0] = 1;
    input4[0] = 1;

    LayerInput in = make_input(1u, input, 16u);
    CHECK(layer_run_software(NULL, &out) == LAYER_EINVAL);
    CHECK(layer_run_software(&in, NULL) == LAYER_EINVAL);

    in.batch = 2u;
    CHECK(layer_run_software(&in, &out) == LAYER_EINVAL);
    in.batch = 1u;

    in.quantized_multiplier = 1561796736u;
    CHECK(layer_run_software(&in, &out) == LAYER_EINVAL);
    in.quantized_multiplier = 1561796795u;

    for (uint32_t i = 0; i < 256u; ++i) {
        raw[i] = 0x5A5A5A5A;
        final[i] = 0x5A;
    }
    out.raw_capacity = 63u;
    out.final_capacity = 256u;
    CHECK(layer_run_software(&in, &out) == LAYER_ECAPACITY);
    CHECK(raw[0] == 0x5A5A5A5A && final[0] == 0x5A);
    out.raw_capacity = 256u;

    LayerOutput sw = {0};
    sw.raw = raw;
    sw.raw_capacity = 256u;
    sw.final = final;
    sw.final_capacity = 256u;
    CHECK(layer_run_software(&in, &sw) == LAYER_OK);
    CHECK(sw.valid_count == 16u);
    CHECK(sw.completed_jobs == 16u);
    CHECK(raw[0] == 1);
    CHECK(raw[16] == -128);
    CHECK(raw[32] == -128);
    CHECK(raw[48] == -128);
    CHECK(final[0] == -127);
    CHECK(final[16] == -128);
    CHECK(final[32] == -128);
    CHECK(final[48] == -128);

    in = make_input(4u, input4, 64u);
    CHECK(layer_run_software(&in, &sw) == LAYER_OK);
    CHECK(sw.valid_count == 64u);
    CHECK(sw.completed_jobs == 16u);
    CHECK(raw[0] == 1);
    CHECK(raw[16] == 0);
    CHECK(raw[32] == 0);
    CHECK(raw[48] == 0);
    CHECK(final[0] == -127);
    CHECK(final[16] == -127);
    CHECK(final[32] == -127);
    CHECK(final[48] == -127);

    npu_result_word_t beat = {0};
    beat.task_id = 7u;
    beat.index = 3u;
    beat.last = 0u;
    CHECK(layer_validate_beat(7u, 3u, &beat) == LAYER_OK);
    beat.task_id = 8u;
    CHECK(layer_validate_beat(7u, 3u, &beat) == LAYER_ECONSISTENCY);
    beat.task_id = 7u;
    beat.index = 4u;
    CHECK(layer_validate_beat(7u, 3u, &beat) == LAYER_ECONSISTENCY);
    beat.index = 15u;
    beat.last = 0u;
    CHECK(layer_validate_beat(7u, 15u, &beat) == LAYER_ECONSISTENCY);
    beat.last = 1u;
    CHECK(layer_validate_beat(7u, 15u, &beat) == LAYER_OK);
    CHECK(layer_validate_beat(7u, 3u, NULL) == LAYER_EINVAL);

    if (failures != 0) {
        printf("LAYER_UNIT_FAIL checks=%d failures=%d\n", checks, failures);
        return 1;
    }
    printf("LAYER_UNIT_PASS checks=%d\n", checks);
    return 0;
}
