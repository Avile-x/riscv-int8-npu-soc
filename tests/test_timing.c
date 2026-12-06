/*
 * Host tests for cycle measurement helpers (no CSR access).
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include <stdio.h>

#include "timing.h"

static int failures;
static int checks;

static void check(int condition, const char *name) {
    checks++;
    if (!condition) {
        fprintf(stderr, "timing test failed: %s\n", name);
        failures++;
    }
}

int main(void) {
    uint64_t value = 0u;
    uint64_t cycles = 0u;

    check(timing_decode_mcycle_triplet(0x00000001u, 0xfffffff0u,
                                       0x00000001u, &value) == TIMING_OK &&
          value == 0x00000001fffffff0ull,
          "stable triplet");
    value = 0xdeadbeefu;
    check(timing_decode_mcycle_triplet(0x00000001u, 0u, 0x00000002u,
                                       &value) == TIMING_ECOUNTER &&
          value == 0xdeadbeefu,
          "unstable triplet does not write");
    check(timing_decode_mcycle_triplet(0x00000001u, 0u, 0x00000001u,
                                       NULL) == TIMING_ECOUNTER,
          "decoder rejects null output without writing");

    uint64_t start = 0u;
    uint64_t end = 0u;
    check(timing_decode_mcycle_triplet(0x00000001u, 0xfffffffeu,
                                       0x00000001u, &start) == TIMING_OK,
          "low wrap start");
    check(timing_decode_mcycle_triplet(0x00000002u, 0x00000005u,
                                       0x00000002u, &end) == TIMING_OK,
          "low wrap end");
    check(end > start && end - start == 7u, "low 32 wrap delta");

    check(timing_apply_overhead(100u, 7u, &cycles) == TIMING_OK &&
          cycles == 93u, "overhead subtraction");
    check(timing_apply_overhead(3u, 4u, &cycles) == TIMING_EOVERHEAD,
          "overhead underflow rejected");

    check(timing_expected_inclusion(TIMING_SCENARIO_SOFTWARE) ==
          (TIMING_INCLUDE_RESET_OUTPUT | TIMING_INCLUDE_VALIDATE_INPUT |
           TIMING_INCLUDE_CLEAR_WORK | TIMING_INCLUDE_JOB_LOOP |
           TIMING_INCLUDE_ACCUMULATE | TIMING_INCLUDE_POSTPROCESS),
          "software inclusion");
    check((timing_expected_inclusion(TIMING_SCENARIO_END_TO_END) &
           (TIMING_INCLUDE_STAGING | TIMING_INCLUDE_MMIO |
            TIMING_INCLUDE_PER_BEAT_RECALC)) ==
          (TIMING_INCLUDE_STAGING | TIMING_INCLUDE_MMIO |
           TIMING_INCLUDE_PER_BEAT_RECALC),
          "end-to-end inclusion");
    check(timing_expected_inclusion(99u) == 0u, "unknown scenario");

    static const uint32_t inhibited[] = {1u};
    timing_host_load_script(inhibited, 1u);
    check(timing_read_mcycle64(&value, NULL) == TIMING_ECOUNTER,
          "inhibited counter rejected");
    check(timing_host_script_remaining() == 0u,
          "inhibited counter consumed no retry reads");

    static const uint32_t retry_ok[] = {
        0u, 0x00000001u, 0x00000010u, 0x00000003u,
        0x00000004u, 0x00000005u, 0x00000004u,
    };
    uint32_t retries = 0u;
    timing_host_load_script(retry_ok, sizeof(retry_ok) / sizeof(retry_ok[0]));
    check(timing_read_mcycle64(&value, &retries) == TIMING_OK,
          "first mismatch then stable accepted");
    check(value == 0x0000000400000005ull, "stable retry uses middle low word");
    check(retries == 1u, "stable retry count");
    check(timing_host_script_remaining() == 0u, "stable retry read count");

    static const uint32_t exhausted[] = {
        0u, 1u, 10u, 2u,
        3u, 11u, 4u,
        5u, 12u, 6u,
    };
    retries = 0u;
    timing_host_load_script(exhausted, sizeof(exhausted) / sizeof(exhausted[0]));
    check(timing_read_mcycle64(&value, &retries) == TIMING_ECOUNTER,
          "three unstable attempts exhausted");
    check(retries == 2u, "exhausted retry count");
    check(timing_host_script_remaining() == 0u, "exhausted read count");

    static const uint32_t wrap_start[] = {
        0u, 0x00000001u, 0xfffffffeu, 0x00000001u,
    };
    static const uint32_t wrap_end[] = {
        0u, 0x00000002u, 0x00000005u, 0x00000002u,
    };
    timing_host_load_script(wrap_start,
                            sizeof(wrap_start) / sizeof(wrap_start[0]));
    check(timing_read_mcycle64(&start, NULL) == TIMING_OK &&
          timing_host_script_remaining() == 0u, "low wrap start read");
    timing_host_load_script(wrap_end, sizeof(wrap_end) / sizeof(wrap_end[0]));
    check(timing_read_mcycle64(&end, NULL) == TIMING_OK &&
          timing_host_script_remaining() == 0u, "low wrap end read");
    check(start == 0x00000001fffffffeull &&
          end == 0x0000000200000005ull && end - start == 7u,
          "low 32 wrap delta through production read loop");

    static const uint32_t overhead_script[] = {
        0u, 0u, 10u, 0u,  0u, 0u, 13u, 0u,
        0u, 0u, 20u, 0u,  0u, 0u, 25u, 0u,
        0u, 0u, 30u, 0u,  0u, 0u, 34u, 0u,
    };
    uint64_t samples[3] = {0u, 0u, 0u};
    uint64_t overhead = 0u;
    uint32_t max_retries = 0u;
    timing_host_load_script(overhead_script,
                            sizeof(overhead_script) / sizeof(overhead_script[0]));
    check(timing_measure_read_overhead(&overhead, samples, &max_retries) ==
          TIMING_OK, "three empty intervals measured");
    check(samples[0] == 3u && samples[1] == 5u && samples[2] == 4u,
          "empty interval samples");
    check(overhead == 4u, "empty interval median");
    check(max_retries == 0u, "empty interval retries");
    check(timing_host_script_remaining() == 0u, "empty interval read count");

    if (failures != 0) {
        return 1;
    }
    printf("TIMING_UNIT_PASS checks=%d\n", checks);
    return 0;
}
