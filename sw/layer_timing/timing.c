/*
 * V2-T05-B timing acquisition. No layer semantics are duplicated here.
 *
 * SPDX-License-Identifier: MIT
 */

#include "timing.h"

#include <limits.h>

#if defined(TIMING_REFCHECK_NEGATIVE)
#include "layer_data.h"
#endif

volatile uint32_t timing_trap_seen = 0u;

uint32_t timing_expected_inclusion(uint32_t scenario) {
    const uint32_t software =
        TIMING_INCLUDE_RESET_OUTPUT | TIMING_INCLUDE_VALIDATE_INPUT |
        TIMING_INCLUDE_CLEAR_WORK | TIMING_INCLUDE_JOB_LOOP |
        TIMING_INCLUDE_ACCUMULATE | TIMING_INCLUDE_POSTPROCESS;
    const uint32_t end_to_end = software | TIMING_INCLUDE_STAGING |
                                TIMING_INCLUDE_MMIO |
                                TIMING_INCLUDE_PER_BEAT_RECALC;
    if (scenario == TIMING_SCENARIO_SOFTWARE) {
        return software;
    }
    if (scenario == TIMING_SCENARIO_END_TO_END) {
        return end_to_end;
    }
    return 0u;
}

int timing_decode_mcycle_triplet(uint32_t h0, uint32_t lo, uint32_t h1,
                                 uint64_t *value) {
    if (value == NULL || h0 != h1) {
        return TIMING_ECOUNTER;
    }
    *value = ((uint64_t)h1 << 32) | (uint64_t)lo;
#ifdef TIMING_DECODER_WORK_NEGATIVE
    /* Negative control: keep the decode/writeback/return semantics but add
     * extra work on the successful path. */
    for (volatile uint32_t i = 0u; i < 64u; ++i) {
    }
#endif
    return TIMING_OK;
}

int timing_apply_overhead(uint64_t raw_delta, uint64_t read_overhead,
                          uint64_t *cycles) {
    if (cycles == NULL || raw_delta < read_overhead) {
        return TIMING_EOVERHEAD;
    }
    *cycles = raw_delta - read_overhead;
    return TIMING_OK;
}

#if defined(TIMING_HOST_TEST)
#define TIMING_HOST_SCRIPT_MAX 64u
static uint32_t timing_host_script[TIMING_HOST_SCRIPT_MAX];
static size_t timing_host_script_len;
static size_t timing_host_script_pos;

void timing_host_load_script(const uint32_t *values, size_t count) {
    if (values == NULL || count > TIMING_HOST_SCRIPT_MAX) {
        count = 0u;
    }
    for (size_t i = 0u; i < count; ++i) {
        timing_host_script[i] = values[i];
    }
    timing_host_script_len = count;
    timing_host_script_pos = 0u;
}

size_t timing_host_script_remaining(void) {
    return timing_host_script_len - timing_host_script_pos;
}

static uint32_t timing_host_next_csr(void) {
    if (timing_host_script_pos >= timing_host_script_len) {
        return 0u;
    }
    return timing_host_script[timing_host_script_pos++];
}

static inline uint32_t timing_read_mcycleh(void) {
    return timing_host_next_csr();
}

static inline uint32_t timing_read_mcycle(void) {
    return timing_host_next_csr();
}

static inline uint32_t timing_read_mcountinhibit(void) {
    return timing_host_next_csr();
}

static inline void timing_barrier(void) {
}
#else
static inline uint32_t timing_read_mcycleh(void) {
    uint32_t value;
    __asm__ volatile("csrr %0, mcycleh" : "=r"(value));
    return value;
}

static inline uint32_t timing_read_mcycle(void) {
    uint32_t value;
    __asm__ volatile("csrr %0, mcycle" : "=r"(value));
    return value;
}

static inline uint32_t timing_read_mcountinhibit(void) {
    uint32_t value;
    __asm__ volatile("csrr %0, 0x320" : "=r"(value));
    return value;
}

static inline void timing_barrier(void) {
    __asm__ volatile("" ::: "memory");
}
#endif

#if defined(TIMING_UNREACHABLE_NEGATIVE)
volatile uint32_t timing_spurious_flag = 0u;
#endif

int timing_read_mcycle64(uint64_t *value, uint32_t *retries) {
    if (value == NULL) {
        return TIMING_EINVAL;
    }
#if defined(TIMING_UNREACHABLE_NEGATIVE)
    /* Negative control: keep an audited CSR read in a never-taken branch. */
    if (timing_spurious_flag != 0u) {
        uint32_t dead_value;
        __asm__ volatile("csrr %0, mcycle" : "=r"(dead_value));
        (void)dead_value;
    }
#endif
    if ((timing_read_mcountinhibit() & 1u) != 0u) {
        return TIMING_ECOUNTER;
    }
    for (uint32_t attempt = 0u; attempt < 3u; ++attempt) {
        const uint32_t h0 = timing_read_mcycleh();
        const uint32_t lo = timing_read_mcycle();
        const uint32_t h1 = timing_read_mcycleh();
        if (timing_decode_mcycle_triplet(h0, lo, h1, value) == TIMING_OK) {
            if (retries != NULL) {
                *retries = attempt;
            }
            return TIMING_OK;
        }
    }
    if (retries != NULL) {
        *retries = 2u;
    }
    return TIMING_ECOUNTER;
}

int timing_measure_read_overhead(uint64_t *overhead, uint64_t samples[3],
                                 uint32_t *max_retries) {
    if (overhead == NULL || samples == NULL) {
        return TIMING_EINVAL;
    }
    uint32_t retries[3];
    for (uint32_t i = 0u; i < 3u; ++i) {
        uint64_t start;
        uint64_t end;
        uint32_t r0;
        uint32_t r1;
        timing_barrier();
        if (timing_read_mcycle64(&start, &r0) != TIMING_OK ||
            timing_read_mcycle64(&end, &r1) != TIMING_OK) {
            return TIMING_ECOUNTER;
        }
        timing_barrier();
        if (end < start) {
            return TIMING_ECOUNTER;
        }
        samples[i] = end - start;
        retries[i] = (r0 > r1) ? r0 : r1;
    }
    uint64_t a = samples[0];
    uint64_t b = samples[1];
    uint64_t c = samples[2];
    if (a > b) { const uint64_t t = a; a = b; b = t; }
    if (b > c) { const uint64_t t = b; b = c; c = t; }
    if (a > b) { const uint64_t t = a; a = b; b = t; }
    *overhead = b;
    if (max_retries != NULL) {
        uint32_t m = retries[0];
        if (retries[1] > m) m = retries[1];
        if (retries[2] > m) m = retries[2];
        *max_retries = m;
    }
    return TIMING_OK;
}

#if !defined(TIMING_HOST_TEST)
static int timing_measure(const LayerInput *in, LayerOutput *out,
                          uint32_t scenario, TimingRecord *record) {
    if (in == NULL || out == NULL || record == NULL) {
        return TIMING_EINVAL;
    }
    record->schema_version = TIMING_SCHEMA_VERSION;
    record->scenario = scenario;
    record->batch = in->batch;
    record->jobs = ((in->batch + 3u) / 4u) * 16u;
    record->valid_count = 0u;
    record->raw_start = 0u;
    record->raw_end = 0u;
    record->raw_delta = 0u;
    record->read_overhead = 0u;
    record->read_overhead_samples[0] = 0u;
    record->read_overhead_samples[1] = 0u;
    record->read_overhead_samples[2] = 0u;
    record->cycles = 0u;
    record->read_retries_start = 0u;
    record->read_retries_end = 0u;
    record->reset_epoch = 0u;
    record->wrap_count = 0u;
    record->inclusion_mask = timing_expected_inclusion(scenario);
    record->function_ok = 0u;
    record->output_hash = 0u;
    record->output_count = 0u;
    record->status = TIMING_OK;

    if (record->inclusion_mask == 0u) {
        record->status = (uint32_t)TIMING_EINVAL;
        return TIMING_EINVAL;
    }

    uint32_t max_retries = 0u;
    if (timing_measure_read_overhead(&record->read_overhead,
                                     record->read_overhead_samples,
                                     &max_retries) != TIMING_OK) {
        record->status = (uint32_t)TIMING_ECOUNTER;
        return TIMING_ECOUNTER;
    }
    (void)max_retries;

    timing_trap_seen = 0u;
    uint32_t r0 = 0u;
    uint32_t r1 = 0u;
#ifdef TIMING_ORDER_NEGATIVE
    /* Negative control: call the accepted layer path before both endpoint
     * reads, so the runtime trace cannot bracket the call. */
    timing_barrier();
    const int layer_rc = (scenario == TIMING_SCENARIO_SOFTWARE)
                             ? layer_run_software(in, out)
                             : layer_run_npu(in, out, 1000000u);
    timing_barrier();
    if (timing_read_mcycle64(&record->raw_start, &r0) != TIMING_OK) {
        record->status = (uint32_t)TIMING_ECOUNTER;
        return TIMING_ECOUNTER;
    }
    timing_barrier();
    for (volatile uint32_t delay = 0u; delay < 1000u; ++delay) {
    }
    timing_barrier();
    if (timing_read_mcycle64(&record->raw_end, &r1) != TIMING_OK) {
        record->status = (uint32_t)TIMING_ECOUNTER;
        return TIMING_ECOUNTER;
    }
#else
    timing_barrier();
    if (timing_read_mcycle64(&record->raw_start, &r0) != TIMING_OK) {
        record->status = (uint32_t)TIMING_ECOUNTER;
        return TIMING_ECOUNTER;
    }
#ifdef TIMING_PRE_CALL_WORK_NEGATIVE
    /* Negative control: extra work after the start read, before the layer
     * call, while keeping the functional result unchanged. */
    for (volatile uint32_t i = 0u; i < 100u; ++i) {
    }
#endif
#ifdef TIMING_RESET_NEGATIVE
    /* Negative control: reset inside the measured interval, after the start
     * read and before the accepted layer call. */
    {
        extern void timing_test_reset_hook(void);
        timing_test_reset_hook();
    }
#endif
#ifdef TIMING_BYPASS_NEGATIVE
    /* Negative control: read mcycle directly instead of through the audited
     * helper, so the runtime trace has an unapproved read location. */
    {
        uint32_t bypass_value;
        __asm__ volatile("csrr %0, mcycle" : "=r"(bypass_value));
        (void)bypass_value;
    }
#endif
    timing_barrier();
    const int layer_rc = (scenario == TIMING_SCENARIO_SOFTWARE)
                             ? layer_run_software(in, out)
                             : layer_run_npu(in, out, 1000000u);
#ifdef TIMING_REFCHECK_NEGATIVE
    /* Negative control: compare raw/final references after the layer returns
     * and before the end read, keeping the functional result unchanged. */
    for (uint32_t i = 0u; i < in->batch * 16u; ++i) {
        if (out->raw[i] != kLayerRawRef[i] ||
            out->final[i] != kLayerFinalRef[i]) {
            return TIMING_ELAYER;
        }
    }
#endif
#ifdef TIMING_UART_NEGATIVE
    /* Negative control: emit UART after the layer returns and before the
     * end sampling read, while keeping the functional result unchanged. */
    *(volatile uint32_t *)0x00020000u = 0x58u;
    *(volatile uint32_t *)0x00020000u = 0x0au;
#endif
    timing_barrier();
    if (timing_read_mcycle64(&record->raw_end, &r1) != TIMING_OK) {
        record->status = (uint32_t)TIMING_ECOUNTER;
        return TIMING_ECOUNTER;
    }
#endif
    timing_barrier();
    record->read_retries_start = r0;
    record->read_retries_end = r1;
    record->valid_count = (uint32_t)out->valid_count;

    if (layer_rc == LAYER_ETIMEOUT) {
        record->status = (uint32_t)TIMING_ETIMEOUT;
        return TIMING_ETIMEOUT;
    }
    if (layer_rc != LAYER_OK) {
        record->status = (uint32_t)TIMING_ELAYER;
        return TIMING_ELAYER;
    }
    if (timing_trap_seen != 0u) {
        record->status = (uint32_t)TIMING_ETRAP;
        return TIMING_ETRAP;
    }
    if ((timing_read_mcountinhibit() & 1u) != 0u) {
        record->status = (uint32_t)TIMING_ECOUNTER;
        return TIMING_ECOUNTER;
    }
    if (record->raw_end < record->raw_start) {
        record->status = (uint32_t)TIMING_ECOUNTER;
        return TIMING_ECOUNTER;
    }
    record->raw_delta = record->raw_end - record->raw_start;
    if (timing_apply_overhead(record->raw_delta, record->read_overhead,
                              &record->cycles) != TIMING_OK) {
        record->status = (uint32_t)TIMING_EOVERHEAD;
        return TIMING_EOVERHEAD;
    }
    return TIMING_OK;
}

int measure_software_cycles(const LayerInput *in, LayerOutput *out,
                            uint32_t repeats, TimingRecord *record) {
    (void)repeats;
    return timing_measure(in, out, TIMING_SCENARIO_SOFTWARE, record);
}

int measure_end_to_end_cycles(const LayerInput *in, LayerOutput *out,
                              uint32_t repeats, TimingRecord *record) {
    (void)repeats;
    return timing_measure(in, out, TIMING_SCENARIO_END_TO_END, record);
}
#endif /* !TIMING_HOST_TEST */
