/*
 * V2-T03-B workload and export contracts.
 *
 * WorkloadSpec, constants, views and enums are the accepted D-05 interface
 * (docs/architecture/v2-workload-spec.md §6); validate_workload_spec covers
 * rules 1-12. ModelExportManifest mirrors the field contract of
 * docs/architecture/v2-model-export-spec.md §4.4.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef RISCV_NPU_SOC_SW_MODEL_EXPORT_WORKLOAD_SPEC_H_
#define RISCV_NPU_SOC_SW_MODEL_EXPORT_WORKLOAD_SPEC_H_

#include <array>
#include <cstddef>
#include <cstdint>

inline constexpr uint32_t kMaxBatch = 64;
inline constexpr uint32_t kInputFeatures = 16;
inline constexpr uint32_t kOutputFeatures = 16;
inline constexpr uint32_t kArrayTile = 4;
inline constexpr uint32_t kWeightCount = kInputFeatures * kOutputFeatures;
inline constexpr uint32_t kBiasCount = kOutputFeatures;
inline constexpr size_t kSha256Bytes = 32;
inline constexpr size_t kSourceTextMax = 128;

struct StringView {
    const char* data;  // caller-owned NUL-terminated string; non-null
    size_t length;     // excluding NUL; 1..kSourceTextMax, data[length]=='\0'
};

struct ActivationView {
    const int8_t* data;  // row-major [batch][kInputFeatures]; non-null when batch>=1
    size_t count;        // readable elements; >= (size_t)batch * kInputFeatures
};

enum class TensorLayout : uint8_t { kRowMajor = 0 };
enum class WeightLayout : uint8_t { kTfliteOutIn = 0 };  // W[n][k]
enum class WeightQuant : uint8_t {
    kPerTensorAffineInt8 = 0,
    kPerChannelAffineInt8 = 1
};
enum class ActivationMode : uint8_t { kNone = 0, kRelu = 1 };
enum class RoundingMode : uint8_t {
    kTfliteMultiplyByQuantizedMultiplier = 0,
    kExactRationalHalfAway = 1
};
enum class OutputType : uint8_t { kInt8Affine = 0 };

// StringView/ActivationView buffers are owned by the caller and must stay
// valid and unmodified while the spec is in use. The validator never stores
// pointers and never reads beyond the declared view length.
struct WorkloadSpec {
    uint32_t batch;           // P, 1..kMaxBatch
    uint32_t input_features;  // kInputFeatures
    uint32_t output_features; // kOutputFeatures
    uint32_t array_jobs;      // ceil(batch/4)*4*4
    bool has_bias;            // must be true for this layer

    StringView source_repo;   // "tensorflow/tflite-micro"
    StringView source_commit; // 40 lowercase hex digits
    StringView source_path;   // fixed model path
    StringView license_id;    // "Apache-2.0"
    std::array<uint8_t, kSha256Bytes> source_model_sha256;
    std::array<uint8_t, kSha256Bytes> license_sha256;
    std::array<uint8_t, kSha256Bytes> weight_tensor_sha256;
    std::array<uint8_t, kSha256Bytes> bias_tensor_sha256;

    TensorLayout activation_layout;  // kRowMajor
    WeightLayout weight_layout;      // kTfliteOutIn
    TensorLayout output_layout;      // kRowMajor
    uint32_t tile_m;                 // kArrayTile
    uint32_t tile_n;                 // kArrayTile
    uint32_t tile_k;                 // kArrayTile

    WeightQuant weight_quant;          // kPerTensorAffineInt8
    uint32_t weight_quant_axis;        // 0
    uint32_t weight_scale_count;       // 1
    uint32_t weight_zero_point_count;  // 1, equal to weight_scale_count
    std::array<float, kOutputFeatures> weight_scales;
    std::array<int32_t, kOutputFeatures> weight_zero_points;
    float input_scale;         // s_x
    int32_t input_zero_point;  // z_x
    float output_scale;        // s_y
    int32_t output_zero_point; // z_y
    float bias_scale;          // s_b, consistent with s_x*s_w
    ActivationMode activation; // kRelu
    RoundingMode rounding;     // kTfliteMultiplyByQuantizedMultiplier
    OutputType output_type;    // kInt8Affine

    std::array<int8_t, kWeightCount> weight_out_in;  // [out][in] row-major
    std::array<int32_t, kBiasCount> bias;
    ActivationView input_activation;  // runtime X, read-only
    uint32_t m_tiles;                 // ceil(batch/4), narrowed after uint64 check
    uint32_t n_tiles;                 // 4
    uint32_t k_tiles;                 // 4
    uint32_t valid_rows;              // batch
    uint32_t padded_rows;             // m_tiles*4 - batch
    uint32_t quantized_multiplier;    // recomputed from scales; 1561796795
    int32_t quantized_shift;          // recomputed from scales; -6
    uint64_t int32_acc_bound;         // D-05 §5.5
    uint64_t int32_headroom;          // INT32_MAX - int32_acc_bound
};

// Returns true when all D-05 §6 rules 1-12 hold. On failure returns false and
// workload_spec_last_error() names the first failing rule; on success the
// error string is "ok".
bool validate_workload_spec(const WorkloadSpec& spec);
const char* workload_spec_last_error();

// Returns (p,k); p >= batch generates z_x and never reads input_activation.
inline int8_t load_activation_code(const WorkloadSpec& spec, uint32_t p,
                                   uint32_t k) {
    if (p >= spec.batch) {
        return static_cast<int8_t>(spec.input_zero_point);
    }
    return spec.input_activation.data[static_cast<size_t>(p) * kInputFeatures +
                                       static_cast<size_t>(k)];
}

// One-shot SHA-256 used for tensor/package byte hashes.
std::array<uint8_t, kSha256Bytes> model_export_sha256(const uint8_t* data,
                                                      size_t length);

inline constexpr size_t kExportArtifactCount = 8;

struct ManifestArtifact {
    StringView name;
    StringView path;
    StringView role;
    uint64_t bytes;
    std::array<uint8_t, kSha256Bytes> sha256;
};

struct ManifestTensor {
    uint32_t rows;
    uint32_t cols;
    uint64_t bytes;
    std::array<uint8_t, kSha256Bytes> sha256;
};

// Field contract of docs/architecture/v2-model-export-spec.md §4.4. Strings
// and hashes are stored by reference/fixed array; this structure is a
// compile-time contract, not a JSON parser.
struct ModelExportManifest {
    StringView schema;  // "v2-model-export/1"

    StringView source_repo;
    StringView source_commit;
    StringView source_model_path;
    StringView source_license_id;
    StringView source_license_path;
    uint64_t source_model_bytes;
    std::array<uint8_t, kSha256Bytes> source_model_sha256;
    std::array<uint8_t, kSha256Bytes> source_license_sha256;
    std::array<uint8_t, kSha256Bytes> source_training_script_sha256;
    std::array<uint8_t, kSha256Bytes> source_quantization_script_sha256;

    StringView layer_name;
    StringView layer_op;
    StringView layer_activation;
    uint32_t layer_input_features;
    uint32_t layer_output_features;
    std::array<uint32_t, 4> layer_tensor_ids;  // input, weight, bias, output

    TensorLayout layout_activation;
    WeightLayout layout_weight;
    TensorLayout layout_output;
    uint32_t layout_tile_m;
    uint32_t layout_tile_n;
    uint32_t layout_tile_k;
    StringView layout_transposed_weight_rule;

    uint32_t quant_input_scale_bits;
    StringView quant_input_scale;
    int32_t quant_input_zero_point;
    uint32_t quant_weight_scale_bits;
    StringView quant_weight_scale;
    int32_t quant_weight_zero_point;
    uint32_t quant_output_scale_bits;
    StringView quant_output_scale;
    int32_t quant_output_zero_point;
    uint32_t quant_bias_scale_bits;
    StringView quant_bias_scale;
    int32_t quant_bias_zero_point;
    uint64_t quant_real_multiplier_bits;
    StringView quant_real_multiplier_decimal;
    uint32_t quant_quantized_multiplier;
    int32_t quant_quantized_shift;
    uint32_t quant_float32_counterexample_multiplier;
    int32_t quant_float32_counterexample_shift;

    ManifestTensor tensors_weight;
    ManifestTensor tensors_bias;
    ManifestTensor tensors_input_p16;
    ManifestTensor tensors_output_p16;

    uint32_t batches_formal;
    uint32_t batches_smoke;
    uint32_t batches_fill;

    uint32_t artifact_count;
    std::array<ManifestArtifact, kExportArtifactCount> artifacts;

    StringView generator_name;
    StringView generator_version;
    StringView generator_commit;
    StringView generator_python;
    StringView generator_numpy;
    StringView generator_litert;

    // Generator self-report only; the checker observes the real Interpreter
    // construction and never treats these fields as evidence.
    StringView reference_resolver;
    bool reference_preserve_all_tensors;
    bool reference_raw_exact;
    bool reference_final_int8_bit_exact;
};

#endif  // RISCV_NPU_SOC_SW_MODEL_EXPORT_WORKLOAD_SPEC_H_
