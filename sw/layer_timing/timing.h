/*
 * V2-T05-B timing measurement (M-mode bare-metal).
 *
 * The lower-level helpers are deliberately small so the accepted layer.c
 * implementation is called unchanged. Array compute timing is observed by
 * the test-side TB; this header only records software/end-to-end samples.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef RISCV_NPU_SOC_SW_LAYER_TIMING_TIMING_H_
#define RISCV_NPU_SOC_SW_LAYER_TIMING_TIMING_H_

#include <stddef.h>
#include <stdint.h>

#include "layer.h"

#define TIMING_SCHEMA_VERSION 1u
#define TIMING_SCENARIO_SOFTWARE 1u
#define TIMING_SCENARIO_END_TO_END 2u

#define TIMING_INCLUDE_RESET_OUTPUT   (1u << 0)
#define TIMING_INCLUDE_VALIDATE_INPUT (1u << 1)
#define TIMING_INCLUDE_CLEAR_WORK     (1u << 2)
#define TIMING_INCLUDE_JOB_LOOP       (1u << 3)
#define TIMING_INCLUDE_STAGING        (1u << 4)
#define TIMING_INCLUDE_MMIO           (1u << 5)
#define TIMING_INCLUDE_PER_BEAT_RECALC (1u << 6)
#define TIMING_INCLUDE_ACCUMULATE     (1u << 7)
#define TIMING_INCLUDE_POSTPROCESS    (1u << 8)

typedef enum {
    TIMING_OK = 0,
    TIMING_EINVAL = -1,
    TIMING_ECOUNTER = -2,
    TIMING_EOVERHEAD = -3,
    TIMING_ELAYER = -4,
    TIMING_ETRAP = -5,
    TIMING_ETIMEOUT = -6
} timing_status_t;

typedef struct {
    uint32_t schema_version;
    uint32_t scenario;
    uint32_t batch;
    uint32_t jobs;
    uint32_t valid_count;
    uint64_t raw_start;
    uint64_t raw_end;
    uint64_t raw_delta;
    uint64_t read_overhead;
    uint64_t read_overhead_samples[3];
    uint64_t cycles;
    uint32_t read_retries_start;
    uint32_t read_retries_end;
    uint32_t reset_epoch;
    uint32_t wrap_count;
    uint32_t inclusion_mask;
    uint32_t function_ok;
    uint32_t output_hash;
    uint32_t output_count;
    uint32_t status;
} TimingRecord;

extern volatile uint32_t timing_trap_seen;

/* TODO-filled in the accepted spec; implementation lives in timing.c. */
uint32_t timing_expected_inclusion(uint32_t scenario);
int timing_decode_mcycle_triplet(uint32_t h0, uint32_t lo, uint32_t h1,
                                 uint64_t *value);
int timing_apply_overhead(uint64_t raw_delta, uint64_t read_overhead,
                          uint64_t *cycles);
int timing_read_mcycle64(uint64_t *value, uint32_t *retries);
int timing_measure_read_overhead(uint64_t *overhead, uint64_t samples[3],
                                 uint32_t *max_retries);
int measure_software_cycles(const LayerInput *in, LayerOutput *out,
                            uint32_t repeats, TimingRecord *record);
int measure_end_to_end_cycles(const LayerInput *in, LayerOutput *out,
                              uint32_t repeats, TimingRecord *record);

#if defined(TIMING_HOST_TEST)
/* Scripted CSR source for exercising the production read loop on the host. */
void timing_host_load_script(const uint32_t *values, size_t count);
size_t timing_host_script_remaining(void);
#endif

#endif
