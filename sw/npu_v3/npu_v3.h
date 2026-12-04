/*
 * V3 polling driver for the dual-clock NPU MMIO interface.
 * M-mode bare-metal, 32-bit volatile word accesses only.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef NPU_V3_H
#define NPU_V3_H

#include <stdint.h>
#include <stddef.h>

#define NPU_V3_BASE          0x00040000u
#define NPU_V3_ID            0x000u
#define NPU_V3_STATUS        0x004u
#define NPU_V3_COMMIT        0x008u
#define NPU_V3_TASK_ID       0x00Cu
#define NPU_V3_A0            0x010u
#define NPU_V3_A1            0x014u
#define NPU_V3_A2            0x018u
#define NPU_V3_A3            0x01Cu
#define NPU_V3_B0            0x020u
#define NPU_V3_B1            0x024u
#define NPU_V3_B2            0x028u
#define NPU_V3_B3            0x02Cu
#define NPU_V3_RESULT_ID     0x030u
#define NPU_V3_RESULT_META   0x034u
#define NPU_V3_RESULT_VALUE  0x038u
#define NPU_V3_RESULT_ACK    0x03Cu
#define NPU_V3_VERSION       0x040u
#define NPU_V3_FAULT         0x044u
#define NPU_V3_EPOCH         0x048u

#define NPU_V3_ID_VALUE      0x3155504Eu
#define NPU_V3_VERSION_VALUE 0x00030001u

#define NPU_V3_ST_CMD_BUSY      (1u << 0)
#define NPU_V3_ST_RESULT_VALID  (1u << 1)
#define NPU_V3_ST_INDEX_SHIFT   2u
#define NPU_V3_ST_INDEX_MASK    (0xFu << NPU_V3_ST_INDEX_SHIFT)
#define NPU_V3_ST_LAST          (1u << 6)
#define NPU_V3_ST_CMD_FIFO_FULL (1u << 7)
#define NPU_V3_ST_RES_FIFO_FULL (1u << 8)
#define NPU_V3_ST_FAULT         (1u << 9)
#define NPU_V3_ST_RESET_MISMATCH (1u << 10)
#define NPU_V3_ST_READY         (1u << 11)

#define NPU_V3_META_INDEX_MASK  0xFu
#define NPU_V3_META_LAST        (1u << 4)

typedef struct {
    uint32_t task_id;
    uint8_t  index;
    uint8_t  last;
    int32_t  value;
} npu_v3_result_t;

enum {
    NPU_V3_OK        =  0,
    NPU_V3_EBUSY     = -1,
    NPU_V3_ENORESULT = -2,
    NPU_V3_ECONSIST  = -3,
    NPU_V3_EIO       = -4,
    NPU_V3_ETIMEOUT  = -6
};

#define NPU_V3_REG(off) \
    (*(volatile uint32_t *)(uintptr_t)(NPU_V3_BASE + (off)))

static inline void npu_v3_fence(void)
{
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

static inline uint32_t npu_v3_status(void)
{
    return NPU_V3_REG(NPU_V3_STATUS);
}

static inline int npu_v3_wait_ready(uint32_t max_polls)
{
    if (NPU_V3_REG(NPU_V3_VERSION) != NPU_V3_VERSION_VALUE)
        return NPU_V3_EIO;
    for (uint32_t i = 0u; i < max_polls; ++i) {
        uint32_t s = npu_v3_status();
        if (s & (NPU_V3_ST_FAULT | NPU_V3_ST_RESET_MISMATCH))
            return NPU_V3_EIO;
        if (s & NPU_V3_ST_READY)
            return NPU_V3_OK;
    }
    return NPU_V3_ETIMEOUT;
}

static inline int npu_v3_submit(uint32_t task_id,
                                const int8_t a[16], const int8_t b[16])
{
    if (a == NULL || b == NULL)
        return NPU_V3_EIO;
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint32_t wa = 0u;
        uint32_t wb = 0u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            wa |= (uint32_t)(uint8_t)a[4u * r + c] << (8u * c);
            wb |= (uint32_t)(uint8_t)b[4u * r + c] << (8u * c);
        }
        NPU_V3_REG(NPU_V3_A0 + 4u * r) = wa;
        NPU_V3_REG(NPU_V3_B0 + 4u * r) = wb;
    }
    NPU_V3_REG(NPU_V3_TASK_ID) = task_id;

    uint32_t s = npu_v3_status();
    if (s & (NPU_V3_ST_FAULT | NPU_V3_ST_RESET_MISMATCH))
        return NPU_V3_EIO;
    if (s & NPU_V3_ST_CMD_FIFO_FULL)
        return NPU_V3_EBUSY;
    npu_v3_fence();
    NPU_V3_REG(NPU_V3_COMMIT) = 1u;
    npu_v3_fence();
    return NPU_V3_OK;
}

static inline int npu_v3_wait_result(uint32_t max_polls)
{
    for (uint32_t i = 0u; i < max_polls; ++i) {
        uint32_t s = npu_v3_status();
        if (s & (NPU_V3_ST_FAULT | NPU_V3_ST_RESET_MISMATCH))
            return NPU_V3_EIO;
        if (s & NPU_V3_ST_RESULT_VALID)
            return NPU_V3_OK;
    }
    return NPU_V3_ETIMEOUT;
}

static inline int npu_v3_read_result(npu_v3_result_t *out)
{
    if (out == NULL)
        return NPU_V3_EIO;
    uint32_t s0 = npu_v3_status();
    if (!(s0 & NPU_V3_ST_RESULT_VALID))
        return NPU_V3_ENORESULT;
    npu_v3_fence();
    uint32_t id = NPU_V3_REG(NPU_V3_RESULT_ID);
    uint32_t meta = NPU_V3_REG(NPU_V3_RESULT_META);
    uint32_t value = NPU_V3_REG(NPU_V3_RESULT_VALUE);
    npu_v3_fence();
    uint32_t s1 = npu_v3_status();
    if (!(s1 & NPU_V3_ST_RESULT_VALID))
        return NPU_V3_ECONSIST;
    if ((s1 & (NPU_V3_ST_INDEX_MASK | NPU_V3_ST_LAST)) !=
        (s0 & (NPU_V3_ST_INDEX_MASK | NPU_V3_ST_LAST)))
        return NPU_V3_ECONSIST;
    out->task_id = id;
    out->index = (uint8_t)(meta & NPU_V3_META_INDEX_MASK);
    out->last = (uint8_t)((meta & NPU_V3_META_LAST) ? 1u : 0u);
    out->value = (int32_t)value;
    return NPU_V3_OK;
}

static inline int npu_v3_ack_result(void)
{
    uint32_t s = npu_v3_status();
    if (!(s & NPU_V3_ST_RESULT_VALID))
        return NPU_V3_ENORESULT;
    if (s & (NPU_V3_ST_FAULT | NPU_V3_ST_RESET_MISMATCH))
        return NPU_V3_EIO;
    npu_v3_fence();
    NPU_V3_REG(NPU_V3_RESULT_ACK) = 1u;
    npu_v3_fence();
    return NPU_V3_OK;
}

#endif /* NPU_V3_H */
