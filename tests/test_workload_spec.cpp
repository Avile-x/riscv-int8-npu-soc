/*
 * V2-T03-B unit tests for sw/model_export/workload_spec.
 *
 * Exercises D-05 §6 rules 1-12 with a synthetic spec, SHA-256 known
 * vectors, rounding/multiplier negatives and a guard-page padding test
 * that fails if load_activation_code() reads past the real rows.
 *
 * SPDX-License-Identifier: MIT
 */

#include "workload_spec.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

namespace {

int g_tests = 0;
int g_failures = 0;
std::array<int8_t, kMaxBatch * kInputFeatures> g_activation;
volatile long long g_guard_sum = 0;

StringView view_of(const char* text) {
    return StringView{text, std::strlen(text)};
}

std::array<uint8_t, kBiasCount * 4> bias_bytes(
    const std::array<int32_t, kBiasCount>& bias) {
    std::array<uint8_t, kBiasCount * 4> bytes{};
    for (size_t i = 0; i < kBiasCount; ++i) {
        const uint32_t value = static_cast<uint32_t>(bias[i]);
        bytes[4 * i + 0] = static_cast<uint8_t>(value & 0xFFu);
        bytes[4 * i + 1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
        bytes[4 * i + 2] = static_cast<uint8_t>((value >> 16) & 0xFFu);
        bytes[4 * i + 3] = static_cast<uint8_t>((value >> 24) & 0xFFu);
    }
    return bytes;
}

void refresh_hashes(WorkloadSpec& spec) {
    spec.weight_tensor_sha256 = model_export_sha256(
        reinterpret_cast<const uint8_t*>(spec.weight_out_in.data()),
        kWeightCount);
    const auto bytes = bias_bytes(spec.bias);
    spec.bias_tensor_sha256 =
        model_export_sha256(bytes.data(), bytes.size());
}

WorkloadSpec make_spec(uint32_t batch) {
    WorkloadSpec spec{};
    spec.batch = batch;
    spec.input_features = kInputFeatures;
    spec.output_features = kOutputFeatures;
    const uint64_t m64 = (static_cast<uint64_t>(batch) + 3) / 4;
    spec.m_tiles = static_cast<uint32_t>(m64);
    spec.n_tiles = 4;
    spec.k_tiles = 4;
    spec.array_jobs = static_cast<uint32_t>(m64 * 4 * 4);
    spec.valid_rows = batch;
    spec.padded_rows = static_cast<uint32_t>(m64 * 4 - batch);
    spec.has_bias = true;

    spec.source_repo = view_of("tensorflow/tflite-micro");
    spec.source_commit = view_of("18aec279a0f35af82e4543feae00e1c87a75c8bf");
    spec.source_path = view_of(
        "tensorflow/lite/micro/examples/hello_world/models/"
        "hello_world_int8.tflite");
    spec.license_id = view_of("Apache-2.0");
    spec.source_model_sha256.fill(0x11);
    spec.license_sha256.fill(0x22);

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
    spec.weight_scales.fill(0.010894655250012875f);
    spec.weight_zero_points.fill(0);
    spec.input_scale = 0.01332512404769659f;
    spec.input_zero_point = -128;
    spec.output_scale = 0.012775269336998463f;
    spec.output_zero_point = -128;
    const double bias_product =
        static_cast<double>(spec.input_scale) *
        static_cast<double>(spec.weight_scales[0]);
    spec.bias_scale = static_cast<float>(bias_product);
    spec.activation = ActivationMode::kRelu;
    spec.rounding = RoundingMode::kTfliteMultiplyByQuantizedMultiplier;
    spec.output_type = OutputType::kInt8Affine;

    for (size_t i = 0; i < kWeightCount; ++i) {
        spec.weight_out_in[i] =
            static_cast<int8_t>(static_cast<long long>(i % 255) - 127);
    }
    for (size_t i = 0; i < kBiasCount; ++i) {
        spec.bias[i] = static_cast<int32_t>(i) * 7 - 50;
    }
    refresh_hashes(spec);

    spec.input_activation =
        ActivationView{g_activation.data(),
                       static_cast<size_t>(batch) * kInputFeatures};
    spec.quantized_multiplier = 1561796795u;
    spec.quantized_shift = -6;
    spec.int32_acc_bound = 518215u;
    spec.int32_headroom = 2146965432u;
    return spec;
}

void expect_valid(const WorkloadSpec& spec, const char* name) {
    ++g_tests;
    if (!validate_workload_spec(spec) ||
        std::strcmp(workload_spec_last_error(), "ok") != 0) {
        ++g_failures;
        std::printf("FAIL %s: expected ok, got %s\n", name,
                    workload_spec_last_error());
    }
}

void expect_invalid(const WorkloadSpec& spec, const char* expected,
                    const char* name) {
    ++g_tests;
    const bool valid = validate_workload_spec(spec);
    if (valid || std::strcmp(workload_spec_last_error(), expected) != 0) {
        ++g_failures;
        std::printf("FAIL %s: expected %s, got %s\n", name, expected,
                    valid ? "valid" : workload_spec_last_error());
    }
}

std::string sha_hex(const std::array<uint8_t, kSha256Bytes>& digest) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(kSha256Bytes * 2);
    for (const uint8_t byte : digest) {
        out.push_back(kHex[byte >> 4]);
        out.push_back(kHex[byte & 0x0Fu]);
    }
    return out;
}

void expect_sha(const char* text, const char* expected_hex,
                const char* name) {
    ++g_tests;
    const auto digest = model_export_sha256(
        reinterpret_cast<const uint8_t*>(text), std::strlen(text));
    if (sha_hex(digest) != expected_hex) {
        ++g_failures;
        std::printf("FAIL %s: sha256 mismatch %s\n", name,
                    sha_hex(digest).c_str());
    }
}

void sha256_vectors() {
    expect_sha("", "e3b0c44298fc1c149afbf4c8996fb924"
                   "27ae41e4649b934ca495991b7852b855",
               "sha256_empty");
    expect_sha("abc", "ba7816bf8f01cfea414140de5dae2223"
                      "b00361a396177a9cb410ff61f20015ad",
               "sha256_abc");
    expect_sha("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
               "248d6a61d20638b8e5c026930c3e6039"
               "a33ce45964ff2167f6ecedd419db06c1",
               "sha256_two_block_padding");
    expect_sha(
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmn"
        "hijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
        "cf5b16a778af8380036ce59e7b049237"
        "0b249b11e8f07a51afac45037afee9d1",
        "sha256_two_block_message");
}

void valid_specs() {
    const uint32_t batches[] = {16, 4, 1};
    const uint32_t m_tiles[] = {4, 1, 1};
    const uint32_t jobs[] = {64, 16, 16};
    const uint32_t padded[] = {0, 0, 3};
    const char* names[] = {"valid_p16", "valid_p4", "valid_p1"};
    for (size_t i = 0; i < 3; ++i) {
        const WorkloadSpec spec = make_spec(batches[i]);
        expect_valid(spec, names[i]);
        ++g_tests;
        if (spec.m_tiles != m_tiles[i] || spec.array_jobs != jobs[i] ||
            spec.padded_rows != padded[i] ||
            spec.int32_acc_bound != 518215u ||
            spec.int32_headroom != 2146965432u) {
            ++g_failures;
            std::printf("FAIL %s: derived values mismatch\n", names[i]);
        }
    }
}

void rule1_negatives() {
    WorkloadSpec spec = make_spec(16);
    spec.batch = 0;
    expect_invalid(spec, "batch_range", "batch_zero");
    spec = make_spec(16);
    spec.batch = 65;
    expect_invalid(spec, "batch_range", "batch_over_max");
    spec = make_spec(16);
    spec.input_features = 15;
    expect_invalid(spec, "features", "input_features");
    spec = make_spec(16);
    spec.output_features = 15;
    expect_invalid(spec, "features", "output_features");
    spec = make_spec(16);
    spec.tile_m = 3;
    expect_invalid(spec, "tile", "tile_m");
    spec = make_spec(16);
    spec.tile_n = 5;
    expect_invalid(spec, "tile", "tile_n");
    spec = make_spec(16);
    spec.tile_k = 8;
    expect_invalid(spec, "tile", "tile_k");
    spec = make_spec(16);
    spec.has_bias = false;
    expect_invalid(spec, "has_bias", "has_bias_false");
}

void rule2_negatives() {
    WorkloadSpec spec = make_spec(16);
    spec.m_tiles = 3;
    expect_invalid(spec, "derived_value", "m_tiles");
    spec = make_spec(16);
    spec.n_tiles = 3;
    expect_invalid(spec, "derived_value", "n_tiles");
    spec = make_spec(16);
    spec.k_tiles = 5;
    expect_invalid(spec, "derived_value", "k_tiles");
    spec = make_spec(16);
    spec.array_jobs = 63;
    expect_invalid(spec, "derived_value", "array_jobs");
    spec = make_spec(16);
    spec.valid_rows = 15;
    expect_invalid(spec, "derived_value", "valid_rows");
    spec = make_spec(1);
    spec.padded_rows = 0;
    expect_invalid(spec, "derived_value", "padded_rows");
}

void rule3_negatives() {
    static char no_nul[5] = {'a', 'b', 'c', 'd', 'x'};
    static char overlong[130];
    static char upper_commit[41];
    std::memset(overlong, 'a', sizeof(overlong));
    overlong[sizeof(overlong) - 1] = '\0';
    std::memcpy(upper_commit,
                "18aec279a0f35af82e4543feae00e1c87a75c8bf", 40);
    upper_commit[40] = '\0';
    for (size_t i = 0; i < 40; ++i) {
        if (upper_commit[i] >= 'a' && upper_commit[i] <= 'f') {
            upper_commit[i] =
                static_cast<char>(upper_commit[i] - ('a' - 'A'));
        }
    }

    WorkloadSpec spec = make_spec(16);
    spec.source_repo = StringView{nullptr, 0};
    expect_invalid(spec, "string_view", "string_null");
    spec = make_spec(16);
    spec.source_path = StringView{"", 0};
    expect_invalid(spec, "string_view", "string_empty");
    spec = make_spec(16);
    spec.license_id = StringView{overlong, 129};
    expect_invalid(spec, "string_view", "string_overlong");
    spec = make_spec(16);
    spec.source_repo = StringView{no_nul, 4};
    expect_invalid(spec, "string_view", "string_missing_nul");
    spec = make_spec(16);
    spec.source_commit = StringView{upper_commit, 40};
    expect_invalid(spec, "source_commit_format", "commit_uppercase");
    spec = make_spec(16);
    spec.source_commit =
        view_of("18aec279a0f35af82e4543feae00e1c87a75c8b");
    expect_invalid(spec, "source_commit_format", "commit_short");
    spec = make_spec(16);
    spec.weight_tensor_sha256.fill(0);
    expect_invalid(spec, "hash_zero", "weight_hash_zero");
    spec = make_spec(16);
    spec.license_id = view_of("MIT");
    expect_invalid(spec, "license_id", "license_id_mit");
}

void rule4_negatives() {
    WorkloadSpec spec = make_spec(16);
    spec.activation_layout = static_cast<TensorLayout>(1);
    expect_invalid(spec, "layout", "activation_layout_unknown");
    spec = make_spec(16);
    spec.weight_layout = static_cast<WeightLayout>(1);
    expect_invalid(spec, "layout", "weight_layout_unknown");
    spec = make_spec(16);
    spec.output_layout = static_cast<TensorLayout>(2);
    expect_invalid(spec, "layout", "output_layout_unknown");
}

void rule5_negatives() {
    WorkloadSpec spec = make_spec(16);
    spec.weight_out_in[0] = static_cast<int8_t>(spec.weight_out_in[0] + 1);
    expect_invalid(spec, "weight_hash_mismatch", "weight_bytes_changed");
    spec = make_spec(16);
    spec.bias[0] += 1;
    expect_invalid(spec, "bias_hash_mismatch", "bias_bytes_changed");
}

void rule6_negatives() {
    WorkloadSpec spec = make_spec(16);
    spec.weight_quant = WeightQuant::kPerChannelAffineInt8;
    expect_invalid(spec, "weight_quant", "weight_quant_per_channel");
    spec = make_spec(16);
    spec.weight_scale_count = 2;
    expect_invalid(spec, "quant_count", "weight_scale_count");
    spec = make_spec(16);
    spec.weight_zero_point_count = 0;
    expect_invalid(spec, "quant_count", "weight_zero_point_count");
}

void rule7_negatives() {
    WorkloadSpec spec = make_spec(16);
    spec.weight_scales[0] = 0.0f;
    expect_invalid(spec, "scale_invalid", "weight_scale_zero");
    spec = make_spec(16);
    spec.weight_scales[0] = std::numeric_limits<float>::quiet_NaN();
    expect_invalid(spec, "scale_invalid", "weight_scale_nan");
    spec = make_spec(16);
    spec.input_scale = std::numeric_limits<float>::infinity();
    expect_invalid(spec, "scale_invalid", "input_scale_inf");
    spec = make_spec(16);
    spec.output_scale = -1.0f;
    expect_invalid(spec, "scale_invalid", "output_scale_negative");
    spec = make_spec(16);
    spec.weight_zero_points[0] = -129;
    expect_invalid(spec, "zero_point_range", "weight_zero_point_low");
    spec = make_spec(16);
    spec.input_zero_point = 128;
    expect_invalid(spec, "zero_point_range", "input_zero_point_high");
    spec = make_spec(16);
    spec.output_zero_point = 200;
    expect_invalid(spec, "zero_point_range", "output_zero_point_range");
    spec = make_spec(16);
    spec.bias_scale = static_cast<float>(
        static_cast<double>(spec.bias_scale) * (1.0 + 2e-6));
    expect_invalid(spec, "bias_scale", "bias_scale_out_of_tolerance");
    spec = make_spec(16);
    spec.bias_scale = static_cast<float>(
        static_cast<double>(spec.bias_scale) * (1.0 + 5e-7));
    expect_valid(spec, "bias_scale_within_tolerance");
}

void rule8_negatives() {
    WorkloadSpec spec = make_spec(16);
    spec.activation = ActivationMode::kNone;
    expect_invalid(spec, "activation_mode", "activation_none");
    spec = make_spec(16);
    spec.rounding = RoundingMode::kExactRationalHalfAway;
    expect_invalid(spec, "rounding_mode", "rounding_exact_rational");
    spec = make_spec(16);
    spec.output_type = static_cast<OutputType>(7);
    expect_invalid(spec, "output_type", "output_type_unknown");
    spec = make_spec(16);
    spec.output_zero_point = 0;
    expect_invalid(spec, "output_zero_point", "output_zero_point_zero");
}

void rule9_negatives() {
    WorkloadSpec spec = make_spec(16);
    spec.quantized_multiplier = 1561796736u;
    expect_invalid(spec, "multiplier_mismatch", "float32_multiplier");
    spec = make_spec(16);
    spec.quantized_shift = -5;
    expect_invalid(spec, "multiplier_mismatch", "multiplier_shift");
    spec = make_spec(16);
    spec.input_scale = 1e-15f;
    spec.weight_scales[0] = 1e-15f;
    spec.output_scale = 1e38f;
    spec.bias_scale = static_cast<float>(static_cast<double>(1e-15f) *
                                         static_cast<double>(1e-15f));
    expect_invalid(spec, "multiplier_invalid", "multiplier_out_of_range");
}

void rule10_negatives() {
    WorkloadSpec spec = make_spec(16);
    spec.int32_acc_bound += 1;
    expect_invalid(spec, "acc_bound_mismatch", "acc_bound_self_report");
    spec = make_spec(16);
    spec.int32_headroom -= 1;
    expect_invalid(spec, "acc_bound_mismatch", "headroom_self_report");
    spec = make_spec(16);
    spec.bias[0] = std::numeric_limits<int32_t>::min();
    refresh_hashes(spec);
    expect_invalid(spec, "acc_bound", "bias_int32_min_overflow");
}

void rule11_negatives() {
    WorkloadSpec spec = make_spec(16);
    spec.input_activation.data = nullptr;
    expect_invalid(spec, "null_activation", "activation_null");
    spec = make_spec(16);
    spec.input_activation.count =
        static_cast<size_t>(spec.batch) * kInputFeatures - 1;
    expect_invalid(spec, "activation_capacity", "activation_short");
}

void guard_page_test(uint32_t batch, const char* name) {
    ++g_tests;
    const long page_size = sysconf(_SC_PAGESIZE);
    const size_t total = static_cast<size_t>(page_size) * 2;
    uint8_t* base = static_cast<uint8_t*>(
        mmap(nullptr, total, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (base == MAP_FAILED) {
        ++g_failures;
        std::printf("FAIL %s: mmap errno=%d\n", name, errno);
        return;
    }
    const size_t count = static_cast<size_t>(batch) * kInputFeatures;
    int8_t* data = reinterpret_cast<int8_t*>(
        base + static_cast<size_t>(page_size) - count);
    for (size_t i = 0; i < count; ++i) {
        data[i] = static_cast<int8_t>(static_cast<long long>(i % 200) - 100);
    }
    if (mprotect(base + page_size, static_cast<size_t>(page_size),
                 PROT_NONE) != 0) {
        ++g_failures;
        std::printf("FAIL %s: mprotect errno=%d\n", name, errno);
        munmap(base, total);
        return;
    }

    WorkloadSpec spec = make_spec(batch);
    spec.input_activation = ActivationView{data, count};
    bool ok = validate_workload_spec(spec);
    if (ok) {
        for (uint32_t m_tile = 0; m_tile < spec.m_tiles && ok; ++m_tile) {
            for (uint32_t n_tile = 0; n_tile < spec.n_tiles && ok; ++n_tile) {
                for (uint32_t k_tile = 0; k_tile < spec.k_tiles && ok;
                     ++k_tile) {
                    for (uint32_t p = m_tile * kArrayTile;
                         p < m_tile * kArrayTile + kArrayTile; ++p) {
                        for (uint32_t kk = 0; kk < kArrayTile; ++kk) {
                            const uint32_t k = k_tile * kArrayTile + kk;
                            const int8_t code =
                                load_activation_code(spec, p, k);
                            g_guard_sum += code;
                            if (p < spec.batch) {
                                const size_t index =
                                    static_cast<size_t>(p) * kInputFeatures +
                                    k;
                                if (code != data[index]) {
                                    ok = false;
                                }
                            } else if (code != static_cast<int8_t>(
                                                   spec.input_zero_point)) {
                                ok = false;
                            }
                        }
                    }
                }
            }
        }
    }
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s: guard page or padding content mismatch\n", name);
    }
    munmap(base, total);
}

}  // namespace

int main() {
    for (size_t i = 0; i < g_activation.size(); ++i) {
        g_activation[i] =
            static_cast<int8_t>(static_cast<long long>(i % 255) - 127);
    }
    sha256_vectors();
    valid_specs();
    rule1_negatives();
    rule2_negatives();
    rule3_negatives();
    rule4_negatives();
    rule5_negatives();
    rule6_negatives();
    rule7_negatives();
    rule8_negatives();
    rule9_negatives();
    rule10_negatives();
    rule11_negatives();
    guard_page_test(16, "guard_p16");
    guard_page_test(1, "guard_p1");

    if (g_failures != 0) {
        std::printf("WORKLOAD_SPEC_TESTS_FAIL failures=%d tests=%d\n",
                    g_failures, g_tests);
        return 1;
    }
    std::printf("WORKLOAD_SPEC_TESTS_PASS tests=%d guard_sum=%lld\n", g_tests,
                g_guard_sum);
    return 0;
}
