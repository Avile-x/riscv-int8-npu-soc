/*
 * V2-T04-B layer integration: Ibex software path and MMIO NPU path.
 *
 * The two paths consume the same LayerInput, write independent output
 * buffers, and never read the export reference data. The firmware validates
 * the frozen D-05 parameters and performs the accepted integer postprocess.
 *
 * SPDX-License-Identifier: MIT
 */

#if defined(LAYER_FAULT_NPU_READ)
#include "layer_fault_npu.h"
volatile uint32_t layer_fault_seen[4];
#endif

#include "layer.h"

#include <limits.h>

#define LAYER_FEATURES 16u
#define LAYER_TILE 4u
#define LAYER_MAX_ROWS 16u
#define LAYER_MAX_JOBS 64u

#define LAYER_INPUT_SCALE_BITS  0x3c5a519fu
#define LAYER_WEIGHT_SCALE_BITS 0x3c327f7fu
#define LAYER_OUTPUT_SCALE_BITS 0x3c514f5du
#define LAYER_INPUT_ZERO_POINT  (-128)
#define LAYER_WEIGHT_ZERO_POINT 0
#define LAYER_OUTPUT_ZERO_POINT (-128)
#define LAYER_MULTIPLIER 1561796795u
#define LAYER_SHIFT (-6)

#define LAYER_RAW_LIMIT 262144LL
#define LAYER_CORRECTED_LIMIT 520192LL
#define LAYER_BIASED_LIMIT 527343LL
#define LAYER_FRAME_CHECK 16

static int32_t g_raw[LAYER_MAX_ROWS][LAYER_FEATURES];
static uint8_t g_contrib[LAYER_MAX_ROWS][LAYER_FEATURES];

static int32_t g_sum_w[LAYER_FEATURES];
static int32_t g_sum_x[LAYER_MAX_ROWS];

static int32_t trunc_div(int64_t numerator, int64_t denominator) {
    const int64_t magnitude = numerator < 0 ? -numerator : numerator;
    const int64_t quotient = magnitude / denominator;
    return (int32_t)(numerator < 0 ? -quotient : quotient);
}

static int32_t saturating_rounding_doubling_high_mul(int32_t a, int32_t b) {
    if (a == INT32_MIN && b == INT32_MIN) {
        return INT32_MAX;
    }
    const int64_t product = (int64_t)(a) * b;
    const int64_t nudge = product >= 0 ? (1LL << 30) : (1LL - (1LL << 30));
    return trunc_div(product + nudge, 1LL << 31);
}

static int32_t rounding_divide_by_pot(int32_t value, int exponent) {
    if (exponent == 0) {
        return value;
    }
    const int32_t mask = (1 << exponent) - 1;
    const int32_t remainder = value & mask;
    const int32_t threshold = (mask >> 1) + (value < 0 ? 1 : 0);
    return (value >> exponent) + (remainder > threshold ? 1 : 0);
}

static int32_t multiply_by_quantized_multiplier(int32_t value,
                                                int32_t multiplier,
                                                int shift) {
    const int left_shift = shift > 0 ? shift : 0;
    const int right_shift = shift > 0 ? 0 : -shift;
    int64_t scaled = (int64_t)(value) * (int64_t)(1u << left_shift);
    if (scaled > INT32_MAX) {
        scaled = INT32_MAX;
    } else if (scaled < INT32_MIN) {
        scaled = INT32_MIN;
    }
    return rounding_divide_by_pot(
        saturating_rounding_doubling_high_mul(
            (int32_t)(scaled), multiplier),
        right_shift);
}

static int8_t activation_code(const LayerInput *in, uint32_t p, uint32_t k) {
    if (p >= in->batch) {
        return (int8_t)(in->input_zero_point);
    }
    return in->activation[(size_t)(p) * LAYER_FEATURES + k];
}

static void clear_work(void) {
    for (uint32_t r = 0; r < LAYER_MAX_ROWS; ++r) {
        for (uint32_t c = 0; c < LAYER_FEATURES; ++c) {
            g_raw[r][c] = 0;
            g_contrib[r][c] = 0;
        }
    }
}

static void reset_output(LayerOutput *out) {
    if (out == NULL) {
        return;
    }
    out->valid_count = 0;
    out->completed_jobs = 0;
    out->error = LAYER_OK;
    out->failed_job_id = 0;
    out->failed_index = 0;
}

static int fail(LayerOutput *out, layer_error_t code, uint32_t job,
                uint8_t index) {
    if (out != NULL) {
        out->error = code;
        out->valid_count = 0;
        out->failed_job_id = job;
        out->failed_index = index;
    }
    return (int)(code);
}

static layer_error_t validate_input(const LayerInput *in,
                                    const LayerOutput *out) {
    if (in == NULL || out == NULL) {
        return LAYER_EINVAL;
    }
    if (in->weights_b_kn == NULL || in->weight_count != 256u ||
        in->bias == NULL || in->bias_count != 16u ||
        in->activation == NULL) {
        return LAYER_EINVAL;
    }
    if (in->batch != 1u && in->batch != 4u && in->batch != 16u) {
        return LAYER_EINVAL;
    }
    if (in->input_features != LAYER_FEATURES ||
        in->output_features != LAYER_FEATURES ||
        in->tile != LAYER_TILE) {
        return LAYER_EINVAL;
    }
    if (in->activation_count <
        (size_t)(in->batch) * LAYER_FEATURES) {
        return LAYER_EINVAL;
    }
    const uint32_t m_tiles = (in->batch + 3u) / 4u;
    const uint32_t rows = m_tiles * LAYER_TILE;
    if (rows > LAYER_MAX_ROWS ||
        out->raw == NULL || out->final == NULL ||
        out->raw_capacity < (size_t)(rows) * LAYER_FEATURES ||
        out->final_capacity < (size_t)(rows) * LAYER_FEATURES) {
        return LAYER_ECAPACITY;
    }
    if (in->input_scale_bits != LAYER_INPUT_SCALE_BITS ||
        in->weight_scale_bits != LAYER_WEIGHT_SCALE_BITS ||
        in->output_scale_bits != LAYER_OUTPUT_SCALE_BITS ||
        in->input_zero_point != LAYER_INPUT_ZERO_POINT ||
        in->weight_zero_point != LAYER_WEIGHT_ZERO_POINT ||
        in->output_zero_point != LAYER_OUTPUT_ZERO_POINT ||
        in->quantized_multiplier != LAYER_MULTIPLIER ||
        in->quantized_shift != LAYER_SHIFT) {
        return LAYER_EINVAL;
    }
    return LAYER_OK;
}

layer_error_t layer_validate_beat(uint32_t expected_id,
                                  uint32_t expected_index,
                                  const npu_result_word_t *beat) {
    if (beat == NULL || expected_index >= 16u) {
        return LAYER_EINVAL;
    }
    if (beat->task_id != expected_id || beat->index != expected_index) {
        return LAYER_ECONSISTENCY;
    }
    if (beat->last != (expected_index == 15u ? 1u : 0u)) {
        return LAYER_ECONSISTENCY;
    }
    return LAYER_OK;
}

static int postprocess(const LayerInput *in, LayerOutput *out) {
    const uint32_t m_tiles = (in->batch + 3u) / 4u;
    const uint32_t rows = m_tiles * LAYER_TILE;
    const int32_t z_x = in->input_zero_point;
    const int32_t z_w = in->weight_zero_point;
    const int32_t z_y = in->output_zero_point;

    for (uint32_t n = 0; n < LAYER_FEATURES; ++n) {
        int64_t sum = 0;
        for (uint32_t k = 0; k < LAYER_FEATURES; ++k) {
            sum += in->weights_b_kn[(size_t)(k) * LAYER_FEATURES + n];
        }
        g_sum_w[n] = (int32_t)(sum);
    }
    for (uint32_t p = 0; p < rows; ++p) {
        int64_t sum = 0;
        for (uint32_t k = 0; k < LAYER_FEATURES; ++k) {
            sum += activation_code(in, p, k);
        }
        g_sum_x[p] = (int32_t)(sum);
    }

    for (uint32_t p = 0; p < rows; ++p) {
        for (uint32_t n = 0; n < LAYER_FEATURES; ++n) {
            if (g_contrib[p][n] != 4u) {
                return fail(out, LAYER_ECONSISTENCY, 0, 0);
            }
            const int64_t raw = g_raw[p][n];
            if (raw < -LAYER_RAW_LIMIT || raw > LAYER_RAW_LIMIT) {
                return fail(out, LAYER_EOVERFLOW, 0, 0);
            }
            const int64_t correction =
                -(int64_t)(z_x) * g_sum_w[n] -
                (int64_t)(z_w) * g_sum_x[p] +
                16LL * z_x * z_w;
            const int64_t corrected = raw + correction;
            if (corrected < -LAYER_CORRECTED_LIMIT ||
                corrected > LAYER_CORRECTED_LIMIT) {
                return fail(out, LAYER_EOVERFLOW, 0, 0);
            }
            const int64_t biased = corrected + in->bias[n];
            if (biased < -LAYER_BIASED_LIMIT || biased > LAYER_BIASED_LIMIT) {
                return fail(out, LAYER_EOVERFLOW, 0, 0);
            }
            const int64_t relu = biased > 0 ? biased : 0;
            const int32_t requantized = multiply_by_quantized_multiplier(
                (int32_t)(relu),
                (int32_t)(in->quantized_multiplier),
                in->quantized_shift);
            int32_t final_value = requantized + z_y;
            if (final_value < INT8_MIN) {
                final_value = INT8_MIN;
            } else if (final_value > INT8_MAX) {
                final_value = INT8_MAX;
            }
            out->raw[(size_t)(p) * LAYER_FEATURES + n] =
                (int32_t)(raw);
            out->final[(size_t)(p) * LAYER_FEATURES + n] =
                (int8_t)(final_value);
        }
    }
    out->valid_count = (size_t)(in->batch) * LAYER_FEATURES;
    out->completed_jobs = m_tiles * LAYER_TILE * LAYER_TILE;
    out->error = LAYER_OK;
    return LAYER_OK;
}

int layer_run_software(const LayerInput *in, LayerOutput *out) {
    reset_output(out);
    const layer_error_t status = validate_input(in, out);
    if (status != LAYER_OK) {
        return fail(out, status, 0, 0);
    }
    clear_work();
    const uint32_t m_tiles = (in->batch + 3u) / 4u;
    uint32_t completed = 0;

    for (uint32_t m = 0; m < m_tiles; ++m) {
        for (uint32_t n_tile = 0; n_tile < 4u; ++n_tile) {
            for (uint32_t k_tile = 0; k_tile < 4u; ++k_tile) {
                for (uint32_t r = 0; r < LAYER_TILE; ++r) {
                    const uint32_t p = m * LAYER_TILE + r;
                    for (uint32_t c = 0; c < LAYER_TILE; ++c) {
                        const uint32_t n = n_tile * LAYER_TILE + c;
                        int64_t partial = 0;
                        for (uint32_t kk = 0; kk < LAYER_TILE; ++kk) {
                            const uint32_t k = k_tile * LAYER_TILE + kk;
                            partial +=
                                (int32_t)(activation_code(in, p, k)) *
                                (int32_t)(
                                    in->weights_b_kn[(size_t)(k) *
                                                         LAYER_FEATURES +
                                                     n]);
                        }
                        g_raw[p][n] += (int32_t)(partial);
                    }
                }
                for (uint32_t r = 0; r < LAYER_TILE; ++r) {
                    for (uint32_t c = 0; c < LAYER_TILE; ++c) {
                        const uint32_t p = m * LAYER_TILE + r;
                        const uint32_t n = n_tile * LAYER_TILE + c;
                        g_contrib[p][n]++;
                    }
                }
                completed++;
            }
        }
    }
    if (completed != m_tiles * 16u) {
        return fail(out, LAYER_ECONSISTENCY, 0, 0);
    }
    return postprocess(in, out);
}

int layer_run_npu(const LayerInput *in, LayerOutput *out,
                  uint32_t max_polls) {
    reset_output(out);
    const layer_error_t status = validate_input(in, out);
    if (status != LAYER_OK) {
        return fail(out, status, 0, 0);
    }
    clear_work();
    const uint32_t m_tiles = (in->batch + 3u) / 4u;
    uint32_t completed = 0;

    for (uint32_t m = 0; m < m_tiles; ++m) {
        for (uint32_t n_tile = 0; n_tile < 4u; ++n_tile) {
            for (uint32_t k_tile = 0; k_tile < 4u; ++k_tile) {
                int8_t a[16];
                int8_t b[16];
                for (uint32_t r = 0; r < 4u; ++r) {
                    for (uint32_t c = 0; c < 4u; ++c) {
                        a[r * 4u + c] = activation_code(
                            in, m * LAYER_TILE + r, k_tile * LAYER_TILE + c);
                        b[r * 4u + c] = in->weights_b_kn[
                            (size_t)(k_tile * LAYER_TILE + r) *
                                LAYER_FEATURES +
                            n_tile * LAYER_TILE + c];
                    }
                }
                const uint32_t job_id =
                    (m * 4u + n_tile) * 4u + k_tile;
                int rc = npu_submit(job_id, a, b);
                if (rc != NPU_OK) {
                    return fail(out, LAYER_ENPU, job_id, 0);
                }
                rc = npu_wait_result(max_polls);
                if (rc == NPU_ETIMEOUT) {
                    return fail(out, LAYER_ETIMEOUT, job_id, 0);
                }
                if (rc != NPU_OK) {
                    return fail(out, LAYER_ENPU, job_id, 0);
                }
                for (uint32_t index = 0; index < 16u; ++index) {
                    npu_result_word_t beat;
                    rc = npu_read_result(&beat);
                    if (rc == NPU_ECONSISTENCY) {
                        return fail(out, LAYER_ECONSISTENCY, job_id,
                                    (uint8_t)(index));
                    }
                    if (rc != NPU_OK) {
                        return fail(out, LAYER_ENPU, job_id,
                                    (uint8_t)(index));
                    }
                    if (layer_validate_beat(job_id, index, &beat) !=
                        LAYER_OK) {
                        return fail(out, LAYER_ECONSISTENCY, job_id,
                                    (uint8_t)(index));
                    }
                    const uint32_t r = index / 4u;
                    const uint32_t c = index % 4u;
                    int64_t expected = 0;
                    for (uint32_t kk = 0; kk < 4u; ++kk) {
                        expected +=
                            (int32_t)(a[r * 4u + kk]) *
                            (int32_t)(b[kk * 4u + c]);
                    }
                    if (beat.value != (int32_t)(expected)) {
                        return fail(out, LAYER_ECONSISTENCY, job_id,
                                    (uint8_t)(index));
                    }
                    g_raw[m * LAYER_TILE + r][n_tile * LAYER_TILE + c] +=
                        beat.value;
                    rc = npu_ack_result();
                    if (rc != NPU_OK) {
                        return fail(out, LAYER_ENPU, job_id,
                                    (uint8_t)(index));
                    }
                }
                for (uint32_t r = 0; r < LAYER_TILE; ++r) {
                    for (uint32_t c = 0; c < LAYER_TILE; ++c) {
                        const uint32_t p = m * LAYER_TILE + r;
                        const uint32_t n = n_tile * LAYER_TILE + c;
                        g_contrib[p][n]++;
                    }
                }
                completed++;
            }
        }
    }
    if (completed != m_tiles * 16u) {
        return fail(out, LAYER_ECONSISTENCY, 0, 0);
    }
    return postprocess(in, out);
}
