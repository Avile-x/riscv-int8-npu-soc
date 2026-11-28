/*
 * Test-only npu_read_result wrapper for V2-T04-B beat fault injection.
 *
 * Included by layer.c only for the LAYER_FAULT_NPU_READ build. The wrapper
 * calls the accepted driver, then corrupts exactly one returned beat so the
 * real layer_run_npu call chain must detect and stop on it.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LAYER_FAULT_NPU_H
#define LAYER_FAULT_NPU_H

#include "npu_mmio.h"

#ifndef LAYER_FAULT_MODE
#define LAYER_FAULT_MODE 0
#endif

#ifndef LAYER_FAULT_BEAT
#define LAYER_FAULT_BEAT 5u
#endif

static uint32_t layer_fault_count = 0u;
extern volatile uint32_t layer_fault_seen[4];

static inline int layer_fault_read_result(npu_result_word_t *out) {
    int rc = npu_read_result(out);
    if (rc == NPU_OK && out != NULL) {
        const uint32_t beat = layer_fault_count;
        layer_fault_count++;
        if (beat == LAYER_FAULT_BEAT) {
#if LAYER_FAULT_MODE == 1
            out->task_id ^= 1u;
#elif LAYER_FAULT_MODE == 2
            out->index = (uint8_t)((out->index + 1u) & 0xFu);
#elif LAYER_FAULT_MODE == 3
            out->last = (uint8_t)(out->last ? 0u : 1u);
#else
#error "LAYER_FAULT_MODE must be 1 (id), 2 (index) or 3 (last)"
#endif
            layer_fault_seen[0] = out->task_id;
            layer_fault_seen[1] = out->index;
            layer_fault_seen[2] = out->last;
            layer_fault_seen[3] = (uint32_t)out->value;
        }
    }
    return rc;
}

#define npu_read_result layer_fault_read_result

#endif  /* LAYER_FAULT_NPU_H */
