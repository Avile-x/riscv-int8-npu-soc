/*
 * V2-T03-B workload spec validation (D-05 §6 rules 1-12) and SHA-256.
 *
 * Stable first-error codes: on failure validate_workload_spec() leaves the
 * first violated rule name in workload_spec_last_error().
 *
 * SPDX-License-Identifier: MIT
 */

#include "workload_spec.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace {

const char* g_last_error = "ok";

bool fail(const char* code) {
    g_last_error = code;
    return false;
}

bool view_valid(const StringView& view) {
    return view.data != nullptr && view.length >= 1 &&
           view.length <= kSourceTextMax && view.data[view.length] == '\0';
}

bool view_equals(const StringView& view, const char* text) {
    const size_t length = std::strlen(text);
    if (view.length != length) {
        return false;
    }
    return std::memcmp(view.data, text, length) == 0;
}

bool commit_format_ok(const StringView& view) {
    if (view.length != 40) {
        return false;
    }
    for (size_t i = 0; i < view.length; ++i) {
        const char c = view.data[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool hash_all_zero(const std::array<uint8_t, kSha256Bytes>& hash) {
    for (const uint8_t byte : hash) {
        if (byte != 0) {
            return false;
        }
    }
    return true;
}

bool compute_multiplier(double real_multiplier, uint32_t* out_multiplier,
                        int32_t* out_shift) {
    if (!std::isfinite(real_multiplier) || real_multiplier <= 0.0) {
        return false;
    }
    int exponent = 0;
    const double q = std::frexp(real_multiplier, &exponent);
    long long q_fixed = std::llround(q * 2147483648.0);
    if (q_fixed == 2147483648LL) {
        q_fixed /= 2;
        ++exponent;
    }
    if (q_fixed < 0 || q_fixed > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    if (exponent < -31 || exponent > 30) {
        return false;
    }
    *out_multiplier = static_cast<uint32_t>(q_fixed);
    *out_shift = static_cast<int32_t>(exponent);
    return true;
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

constexpr uint32_t kMaxJobs = ((kMaxBatch + 3) / 4) * 16;

}  // namespace

std::array<uint8_t, kSha256Bytes> model_export_sha256(const uint8_t* data,
                                                      size_t length) {
    static constexpr uint32_t kRoundConstants[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    auto rotr = [](uint32_t x, unsigned n) {
        return (x >> n) | (x << (32u - n));
    };
    auto compress = [&rotr](uint32_t state[8], const uint8_t block[64]) {
        uint32_t w[64];
        for (unsigned i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (unsigned i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0];
        uint32_t b = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];
        uint32_t e = state[4];
        uint32_t f = state[5];
        uint32_t g = state[6];
        uint32_t h = state[7];
        for (unsigned i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = h + s1 + ch + kRoundConstants[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    };

    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t offset = 0;
    while (length - offset >= 64) {
        compress(state, data + offset);
        offset += 64;
    }
    uint8_t tail[128] = {};
    const size_t remaining = length - offset;
    if (remaining > 0) {
        std::memcpy(tail, data + offset, remaining);
    }
    tail[remaining] = 0x80u;
    const size_t tail_blocks = (remaining + 1 + 8 <= 64) ? 1 : 2;
    const size_t tail_size = tail_blocks * 64;
    const uint64_t bit_length = static_cast<uint64_t>(length) * 8u;
    for (size_t i = 0; i < 8; ++i) {
        tail[tail_size - 1 - i] =
            static_cast<uint8_t>(bit_length >> (8 * i));
    }
    for (size_t i = 0; i < tail_blocks; ++i) {
        compress(state, tail + i * 64);
    }
    std::array<uint8_t, kSha256Bytes> digest{};
    for (size_t i = 0; i < 8; ++i) {
        digest[4 * i + 0] = static_cast<uint8_t>(state[i] >> 24);
        digest[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
        digest[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
        digest[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
    }
    return digest;
}

bool validate_workload_spec(const WorkloadSpec& spec) {
    g_last_error = "ok";

    // Rule 1: fixed shape, tiles and bias.
    if (spec.batch < 1 || spec.batch > kMaxBatch) {
        return fail("batch_range");
    }
    if (spec.input_features != kInputFeatures ||
        spec.output_features != kOutputFeatures) {
        return fail("features");
    }
    if (spec.tile_m != kArrayTile || spec.tile_n != kArrayTile ||
        spec.tile_k != kArrayTile) {
        return fail("tile");
    }
    if (!spec.has_bias) {
        return fail("has_bias");
    }

    // Rule 2: derive in uint64, check, then narrow.
    const uint64_t p64 = static_cast<uint64_t>(spec.batch);
    const uint64_t m64 = (p64 + 3) / 4;
    const uint64_t jobs64 = m64 * 4 * 4;
    const uint64_t padded64 = m64 * 4 - p64;
    const uint64_t act64 = p64 * kInputFeatures;
    if (m64 > UINT32_MAX || jobs64 > UINT32_MAX || padded64 > UINT32_MAX ||
        act64 > UINT32_MAX || act64 > std::numeric_limits<size_t>::max()) {
        return fail("derived_size");
    }
    if (spec.m_tiles != m64 || spec.n_tiles != 4 || spec.k_tiles != 4 ||
        spec.array_jobs != jobs64 || spec.valid_rows != spec.batch ||
        spec.padded_rows != padded64) {
        return fail("derived_value");
    }

    // Rule 3: string views, commit format, non-zero hashes, license id.
    if (!view_valid(spec.source_repo) || !view_valid(spec.source_commit) ||
        !view_valid(spec.source_path) || !view_valid(spec.license_id)) {
        return fail("string_view");
    }
    if (!commit_format_ok(spec.source_commit)) {
        return fail("source_commit_format");
    }
    if (hash_all_zero(spec.source_model_sha256) ||
        hash_all_zero(spec.license_sha256) ||
        hash_all_zero(spec.weight_tensor_sha256) ||
        hash_all_zero(spec.bias_tensor_sha256)) {
        return fail("hash_zero");
    }
    if (!view_equals(spec.license_id, "Apache-2.0")) {
        return fail("license_id");
    }

    // Rule 4: layouts; unknown enum values are rejected.
    if (static_cast<uint8_t>(spec.activation_layout) != 0 ||
        static_cast<uint8_t>(spec.weight_layout) != 0 ||
        static_cast<uint8_t>(spec.output_layout) != 0) {
        return fail("layout");
    }

    // Rule 5: tensor hashes must match the actual container bytes.
    const auto weight_hash = model_export_sha256(
        reinterpret_cast<const uint8_t*>(spec.weight_out_in.data()),
        kWeightCount);
    if (weight_hash != spec.weight_tensor_sha256) {
        return fail("weight_hash_mismatch");
    }
    const auto bias_data = bias_bytes(spec.bias);
    const auto bias_hash =
        model_export_sha256(bias_data.data(), bias_data.size());
    if (bias_hash != spec.bias_tensor_sha256) {
        return fail("bias_hash_mismatch");
    }

    // Rule 6: per-tensor INT8 weight quantization only.
    if (spec.weight_quant != WeightQuant::kPerTensorAffineInt8) {
        return fail("weight_quant");
    }
    if (spec.weight_scale_count != 1 || spec.weight_zero_point_count != 1) {
        return fail("quant_count");
    }

    // Rule 7: scales and zero points.
    const float weight_scale = spec.weight_scales[0];
    if (!std::isfinite(weight_scale) || !(weight_scale > 0.0f) ||
        !std::isfinite(spec.input_scale) || !(spec.input_scale > 0.0f) ||
        !std::isfinite(spec.output_scale) || !(spec.output_scale > 0.0f)) {
        return fail("scale_invalid");
    }
    if (spec.weight_zero_points[0] < -128 ||
        spec.weight_zero_points[0] > 127 ||
        spec.input_zero_point < -128 || spec.input_zero_point > 127 ||
        spec.output_zero_point < -128 || spec.output_zero_point > 127) {
        return fail("zero_point_range");
    }
    const double bias_product =
        static_cast<double>(spec.input_scale) * static_cast<double>(weight_scale);
    if (!std::isfinite(static_cast<double>(spec.bias_scale)) ||
        !(bias_product > 0.0) || !std::isfinite(bias_product)) {
        return fail("bias_scale");
    }
    const double bias_relative =
        std::fabs(static_cast<double>(spec.bias_scale) - bias_product) /
        std::fabs(bias_product);
    if (!(bias_relative <= 1e-6)) {
        return fail("bias_scale");
    }

    // Rule 8: fused ReLU, TFLite requantization, INT8 output with z_y=-128.
    if (spec.activation != ActivationMode::kRelu) {
        return fail("activation_mode");
    }
    if (spec.rounding != RoundingMode::kTfliteMultiplyByQuantizedMultiplier) {
        return fail("rounding_mode");
    }
    if (spec.output_type != OutputType::kInt8Affine) {
        return fail("output_type");
    }
    if (spec.output_zero_point != -128) {
        return fail("output_zero_point");
    }

    // Rule 9: regenerate the multiplier from separately promoted doubles.
    const double real_multiplier =
        static_cast<double>(spec.input_scale) *
        static_cast<double>(weight_scale) /
        static_cast<double>(spec.output_scale);
    uint32_t multiplier = 0;
    int32_t shift = 0;
    if (!compute_multiplier(real_multiplier, &multiplier, &shift)) {
        return fail("multiplier_invalid");
    }
    if (spec.quantized_multiplier != multiplier ||
        spec.quantized_shift != shift) {
        return fail("multiplier_mismatch");
    }

    // Rule 10: accumulator bound from the actual weights and bias.
    const int64_t weight_zero_point = spec.weight_zero_points[0];
    long long max_weight_diff = 0;
    for (size_t i = 0; i < kWeightCount; ++i) {
        long long diff = static_cast<long long>(spec.weight_out_in[i]) -
                         weight_zero_point;
        if (diff < 0) {
            diff = -diff;
        }
        if (diff > max_weight_diff) {
            max_weight_diff = diff;
        }
    }
    uint64_t max_abs_bias = 0;
    for (size_t i = 0; i < kBiasCount; ++i) {
        const int64_t value = spec.bias[i];
        const uint64_t magnitude =
            value < 0 ? static_cast<uint64_t>(-(value + 1)) + 1u
                      : static_cast<uint64_t>(value);
        if (magnitude > max_abs_bias) {
            max_abs_bias = magnitude;
        }
    }
    const uint64_t acc_bound = 16u * 255u *
                                   static_cast<uint64_t>(max_weight_diff) +
                               max_abs_bias;
    if (acc_bound > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return fail("acc_bound");
    }
    const uint64_t headroom =
        static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - acc_bound;
    const int64_t worst_weight_sum = 16LL * 255;
    const int64_t worst_input_sum = 16LL * 128;
    const int64_t worst_zero_product =
        16LL * spec.input_zero_point * spec.weight_zero_points[0];
    if (worst_weight_sum > std::numeric_limits<int32_t>::max() ||
        worst_input_sum > std::numeric_limits<int32_t>::max() ||
        worst_zero_product < std::numeric_limits<int32_t>::min() ||
        worst_zero_product > std::numeric_limits<int32_t>::max()) {
        return fail("acc_bound");
    }
    if (spec.int32_acc_bound != acc_bound ||
        spec.int32_headroom != headroom) {
        return fail("acc_bound_mismatch");
    }

    // Rule 11: activation capacity, job coverage and padding placement.
    if (spec.input_activation.data == nullptr) {
        return fail("null_activation");
    }
    if (spec.input_activation.count < static_cast<size_t>(act64)) {
        return fail("activation_capacity");
    }
    std::array<std::array<uint8_t, kOutputFeatures>, kMaxBatch> output_cover{};
    std::array<std::array<uint8_t, kOutputFeatures>, kMaxBatch> input_cover{};
    std::array<bool, kMaxJobs> job_seen{};
    uint32_t job_count = 0;
    for (uint32_t m_tile = 0; m_tile < spec.m_tiles; ++m_tile) {
        for (uint32_t n_tile = 0; n_tile < spec.n_tiles; ++n_tile) {
            for (uint32_t k_tile = 0; k_tile < spec.k_tiles; ++k_tile) {
                const uint32_t job_id = (m_tile * 4 + n_tile) * 4 + k_tile;
                if (job_id >= spec.array_jobs || job_id >= kMaxJobs ||
                    job_seen[job_id]) {
                    return fail("job_coverage");
                }
                job_seen[job_id] = true;
                ++job_count;
                if (k_tile * kArrayTile + kArrayTile > kOutputFeatures) {
                    return fail("job_coverage");
                }
                for (uint32_t p = m_tile * kArrayTile;
                     p < m_tile * kArrayTile + kArrayTile; ++p) {
                    const bool padded = p >= spec.batch;
                    if (padded && m_tile + 1 != spec.m_tiles) {
                        return fail("padding_contract");
                    }
                    for (uint32_t kk = 0; kk < kArrayTile; ++kk) {
                        const uint32_t in_col = k_tile * kArrayTile + kk;
                        if (in_col >= kInputFeatures) {
                            return fail("job_coverage");
                        }
                        if (padded) {
                            continue;
                        }
                        if (static_cast<size_t>(p) * kInputFeatures + in_col >=
                            spec.input_activation.count) {
                            return fail("activation_capacity");
                        }
                        ++input_cover[p][in_col];
                    }
                    if (padded) {
                        continue;
                    }
                    for (uint32_t nn = 0; nn < kArrayTile; ++nn) {
                        const uint32_t out_col = n_tile * kArrayTile + nn;
                        if (out_col >= kOutputFeatures) {
                            return fail("job_coverage");
                        }
                        ++output_cover[p][out_col];
                    }
                }
            }
        }
    }
    if (job_count != spec.array_jobs) {
        return fail("job_coverage");
    }
    for (uint32_t p = 0; p < spec.batch; ++p) {
        for (uint32_t col = 0; col < kOutputFeatures; ++col) {
            if (output_cover[p][col] != 4 || input_cover[p][col] != 4) {
                return fail("job_coverage");
            }
        }
    }

    g_last_error = "ok";
    return true;
}

const char* workload_spec_last_error() {
    return g_last_error;
}
