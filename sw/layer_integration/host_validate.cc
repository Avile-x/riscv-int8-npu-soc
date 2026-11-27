/*
 * V2-T04-B host-side WorkloadSpec validation.
 *
 * Includes the generated host_spec.h (package-derived, read-only) and calls
 * the accepted validate_workload_spec for P=16, P=4 and P=1. No C++ runtime
 * is linked into the Ibex firmware.
 *
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

#include "host_spec.h"
#include "workload_spec.h"

namespace {

float from_bits(uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

StringView sv(const char* text) {
    return StringView{text, std::strlen(text)};
}

std::array<uint8_t, kSha256Bytes> hash_from(const uint8_t* bytes) {
    std::array<uint8_t, kSha256Bytes> hash{};
    for (size_t i = 0; i < kSha256Bytes; ++i) {
        hash[i] = bytes[i];
    }
    return hash;
}

bool validate_one(uint32_t batch) {
    WorkloadSpec spec{};
    spec.batch = batch;
    spec.input_features = kInputFeatures;
    spec.output_features = kOutputFeatures;
    spec.array_jobs = ((batch + 3u) / 4u) * 16u;
    spec.has_bias = true;

    spec.source_repo = sv("tensorflow/tflite-micro");
    spec.source_commit = sv("18aec279a0f35af82e4543feae00e1c87a75c8bf");
    spec.source_path = sv(
        "tensorflow/lite/micro/examples/hello_world/models/"
        "hello_world_int8.tflite");
    spec.license_id = sv("Apache-2.0");
    spec.source_model_sha256 = hash_from(kSpecSourceModelSha256);
    spec.license_sha256 = hash_from(kSpecLicenseSha256);
    spec.weight_tensor_sha256 = hash_from(kSpecWeightSha256);
    spec.bias_tensor_sha256 = hash_from(kSpecBiasSha256);

    spec.activation_layout = TensorLayout::kRowMajor;
    spec.weight_layout = WeightLayout::kTfliteOutIn;
    spec.output_layout = TensorLayout::kRowMajor;
    spec.tile_m = kArrayTile;
    spec.tile_n = kArrayTile;
    spec.tile_k = kArrayTile;

    spec.weight_quant = WeightQuant::kPerTensorAffineInt8;
    spec.weight_quant_axis = 0;
    spec.weight_scale_count = 1;
    spec.weight_zero_point_count = 1;
    spec.weight_scales.fill(0.0f);
    spec.weight_zero_points.fill(0);
    spec.weight_scales[0] = from_bits(kSpecWeightScaleBits);
    spec.weight_zero_points[0] = kSpecWeightZeroPoint;
    spec.input_scale = from_bits(kSpecInputScaleBits);
    spec.input_zero_point = kSpecInputZeroPoint;
    spec.output_scale = from_bits(kSpecOutputScaleBits);
    spec.output_zero_point = kSpecOutputZeroPoint;
    spec.bias_scale = from_bits(kSpecBiasScaleBits);
    spec.activation = ActivationMode::kRelu;
    spec.rounding = RoundingMode::kTfliteMultiplyByQuantizedMultiplier;
    spec.output_type = OutputType::kInt8Affine;

    for (size_t i = 0; i < kWeightCount; ++i) {
        spec.weight_out_in[i] = kSpecWeights[i];
    }
    for (size_t i = 0; i < kBiasCount; ++i) {
        spec.bias[i] = kSpecBias[i];
    }
    spec.input_activation = ActivationView{kSpecInput, 256};

    spec.m_tiles = (batch + 3u) / 4u;
    spec.n_tiles = 4;
    spec.k_tiles = 4;
    spec.valid_rows = batch;
    spec.padded_rows = spec.m_tiles * 4u - batch;
    spec.quantized_multiplier = kSpecQuantizedMultiplier;
    spec.quantized_shift = kSpecQuantizedShift;

    long long max_weight_diff = 0;
    for (size_t i = 0; i < kWeightCount; ++i) {
        long long diff =
            static_cast<long long>(spec.weight_out_in[i]) -
            spec.weight_zero_points[0];
        if (diff < 0) {
            diff = -diff;
        }
        if (diff > max_weight_diff) {
            max_weight_diff = diff;
        }
    }
    uint64_t max_abs_bias = 0;
    for (size_t i = 0; i < kBiasCount; ++i) {
        const long long value = spec.bias[i];
        const uint64_t magnitude =
            value < 0 ? static_cast<uint64_t>(-(value + 1)) + 1u
                      : static_cast<uint64_t>(value);
        if (magnitude > max_abs_bias) {
            max_abs_bias = magnitude;
        }
    }
    const uint64_t acc_bound =
        16u * 255u * static_cast<uint64_t>(max_weight_diff) + max_abs_bias;
    spec.int32_acc_bound = acc_bound;
    spec.int32_headroom =
        static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - acc_bound;

    if (!validate_workload_spec(spec)) {
        std::printf("HOST_VALIDATE_FAIL batch=%u rule=%s\n", batch,
                    workload_spec_last_error());
        return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!validate_one(16u) || !validate_one(4u) || !validate_one(1u)) {
        return 1;
    }
    std::printf("HOST_VALIDATE_PASS batches=16,4,1\n");
    return 0;
}
