/*
 * V2-T05-B native timing contract tests (no CSR access).
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include <stdio.h>

#include "timing.h"

static int failures;

static void check(int condition, const char *name) {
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
    check(timing_decode_mcycle_triplet(0x00000001u, 0u, 0x00000002u,
                                       &value) == TIMING_ECOUNTER,
          "unstable triplet rejected");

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

    check(timing_read_mcycle64(&value, NULL) == TIMING_ECOUNTER,
          "host CSR read has no hardware counter");

    if (failures != 0) {
        return 1;
    }
    printf("TIMING_UNIT_PASS checks=9\n");
    return 0;
}
