/*
 * V2-T04-B layer integration interface (spec §8).
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef RISCV_NPU_SOC_SW_LAYER_INTEGRATION_LAYER_H_
#define RISCV_NPU_SOC_SW_LAYER_INTEGRATION_LAYER_H_

#include <stddef.h>
#include <stdint.h>

#ifdef LAYER_HOST_TEST
/* Native unit-test shim: no MMIO access, no RISC-V fence instruction. */
typedef struct {
    uint32_t task_id;
    uint8_t index;
    uint8_t last;
    int32_t value;
} npu_result_word_t;

enum {
    NPU_OK = 0,
    NPU_ECONSISTENCY = -3,
    NPU_ETIMEOUT = -6
};

static inline int npu_submit(uint32_t id, const int8_t a[16],
                             const int8_t b[16]) {
    (void)id;
    (void)a;
    (void)b;
    return -1;
}

static inline int npu_wait_result(uint32_t max_polls) {
    (void)max_polls;
    return -1;
}

static inline int npu_read_result(npu_result_word_t *out) {
    (void)out;
    return -1;
}

static inline int npu_ack_result(void) {
    return -1;
}
#else
#include "npu_mmio.h"
#endif

typedef enum {
    LAYER_OK = 0,
    LAYER_EINVAL = -1,
    LAYER_ECAPACITY = -2,
    LAYER_ENPU = -3,
    LAYER_ETIMEOUT = -4,
    LAYER_ECONSISTENCY = -5,
    LAYER_EOVERFLOW = -6,
    LAYER_EMISMATCH = -7
} layer_error_t;

typedef struct {
    const int8_t  *weights_b_kn;
    size_t         weight_count;
    const int32_t *bias;
    size_t         bias_count;
    const int8_t  *activation;
    size_t         activation_count;
    uint32_t       batch;
    uint32_t       input_features;
    uint32_t       output_features;
    uint32_t       tile;
    uint32_t       input_scale_bits;
    uint32_t       weight_scale_bits;
    uint32_t       output_scale_bits;
    int32_t        input_zero_point;
    int32_t        weight_zero_point;
    int32_t        output_zero_point;
    uint32_t       quantized_multiplier;
    int32_t        quantized_shift;
} LayerInput;

typedef struct {
    int32_t       *raw;
    size_t         raw_capacity;
    int8_t        *final;
    size_t         final_capacity;
    size_t         valid_count;
    uint32_t       completed_jobs;
    layer_error_t  error;
    uint32_t       failed_job_id;
    uint8_t        failed_index;
} LayerOutput;

int layer_run_software(const LayerInput *in, LayerOutput *out);
int layer_run_npu(const LayerInput *in, LayerOutput *out,
                  uint32_t max_polls);

/* Shared beat contract, exposed for the C unit test. */
layer_error_t layer_validate_beat(uint32_t expected_id,
                                  uint32_t expected_index,
                                  const npu_result_word_t *beat);

#endif  /* RISCV_NPU_SOC_SW_LAYER_INTEGRATION_LAYER_H_ */
