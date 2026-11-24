/*
 * V2-T02-B NPU MMIO driver (v2-mmio-spec.md §10).
 *
 * Header-only, M-mode bare-metal. Only 32-bit volatile word accesses to the
 * NPU window; the mandatory fence sequences of §10.6 must appear in the
 * final ELF (verified by check_mmio.py via objdump).
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef NPU_MMIO_H
#define NPU_MMIO_H

#include <stdint.h>
#include <stddef.h>

#define NPU_BASE          0x00040000u
#define NPU_ID            0x000u
#define NPU_STATUS        0x004u
#define NPU_COMMIT        0x008u
#define NPU_TASK_ID       0x00Cu
#define NPU_A0            0x010u
#define NPU_A1            0x014u
#define NPU_A2            0x018u
#define NPU_A3            0x01Cu
#define NPU_B0            0x020u
#define NPU_B1            0x024u
#define NPU_B2            0x028u
#define NPU_B3            0x02Cu
#define NPU_RESULT_ID     0x030u
#define NPU_RESULT_META   0x034u
#define NPU_RESULT_VALUE  0x038u
#define NPU_RESULT_ACK    0x03Cu

#define NPU_ID_VALUE      0x3155504Eu

#define NPU_STATUS_BUSY          (1u << 0)
#define NPU_STATUS_RESULT_VALID  (1u << 1)
#define NPU_STATUS_INDEX_SHIFT   2u
#define NPU_STATUS_INDEX_MASK    (0xFu << NPU_STATUS_INDEX_SHIFT)
#define NPU_STATUS_LAST          (1u << 6)

#define NPU_META_INDEX_MASK      0xFu
#define NPU_META_LAST            (1u << 4)

typedef struct {
    uint32_t task_id;
    uint8_t  index;   /* 0..15 */
    uint8_t  last;    /* 0/1 */
    int32_t  value;   /* 原始 INT32 部分和，非最终层输出 */
} npu_result_word_t;

enum {
    NPU_OK          =  0,
    NPU_EBUSY       = -1,  /* submit：有在途任务或未消费结果 */
    NPU_ENORESULT   = -2,  /* read/ack：当前无 RESULT_VALID */
    NPU_ECONSISTENCY= -3,  /* read：读取期间 beat 发生变化/索引不符 */
    NPU_EIO         = -4,  /* 意外总线错误/ID 不符/状态不符 */
    NPU_EINVAL      = -5,  /* 空指针等软件参数错误 */
    NPU_ETIMEOUT    = -6   /* 有界轮询耗尽 */
};

#define NPU_REG(off) (*(volatile uint32_t *)(uintptr_t)(NPU_BASE + (off)))

static inline void npu_fence(void) {
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

/* Reserved audit entries: check_mmio.py verifies the §10.6 fence sequences
 * on every reachable control-flow path of the final ELF. Keep these three
 * bodies out-of-line and uncloned so the audited symbols are exactly the
 * code the firmware executes. */
__attribute__((noinline, used, noclone))
static int npu_submit(uint32_t id, const int8_t a[16], const int8_t b[16]) {
    if (a == NULL || b == NULL) {
        return NPU_EINVAL;
    }
    uint32_t status = NPU_REG(NPU_STATUS);
    if (status & (NPU_STATUS_BUSY | NPU_STATUS_RESULT_VALID)) {
        return NPU_EBUSY;  /* 非阻塞；不写暂存区、不提交 */
    }
    NPU_REG(NPU_TASK_ID) = id;
    for (uint32_t r = 0; r < 4u; ++r) {
        uint32_t wa = 0u;
        uint32_t wb = 0u;
        for (uint32_t c = 0; c < 4u; ++c) {
            wa |= (uint32_t)(uint8_t)a[4u * r + c] << (8u * c);
            wb |= (uint32_t)(uint8_t)b[4u * r + c] << (8u * c);
        }
        NPU_REG(NPU_A0 + 4u * r) = wa;
        NPU_REG(NPU_B0 + 4u * r) = wb;
    }
    npu_fence();
    NPU_REG(NPU_COMMIT) = 1u;
    npu_fence();
    status = NPU_REG(NPU_STATUS);
    if (!(status & NPU_STATUS_BUSY)) {
        return NPU_EIO;  /* 提交未生效或状态被意外改变 */
    }
    return NPU_OK;
}

__attribute__((noinline, used, noclone))
static int npu_read_result(npu_result_word_t *out) {
    if (out == NULL) {
        return NPU_EINVAL;
    }
    uint32_t s0 = NPU_REG(NPU_STATUS);
    if (!(s0 & NPU_STATUS_RESULT_VALID)) {
        return NPU_ENORESULT;
    }
    npu_fence();
    uint32_t id    = NPU_REG(NPU_RESULT_ID);
    uint32_t meta  = NPU_REG(NPU_RESULT_META);
    uint32_t value = NPU_REG(NPU_RESULT_VALUE);
    npu_fence();
    uint32_t s1    = NPU_REG(NPU_STATUS);
    if (!(s1 & NPU_STATUS_RESULT_VALID)) {
        return NPU_ECONSISTENCY;
    }
    if ((s1 & (NPU_STATUS_INDEX_MASK | NPU_STATUS_LAST)) !=
        (s0 & (NPU_STATUS_INDEX_MASK | NPU_STATUS_LAST))) {
        return NPU_ECONSISTENCY;
    }
    out->task_id = id;
    out->index   = (uint8_t)(meta & NPU_META_INDEX_MASK);
    out->last    = (uint8_t)((meta & NPU_META_LAST) ? 1u : 0u);
    out->value   = (int32_t)value;
    return NPU_OK;
}

__attribute__((noinline, used, noclone))
static int npu_ack_result(void) {
    uint32_t status = NPU_REG(NPU_STATUS);
    if (!(status & NPU_STATUS_RESULT_VALID)) {
        return NPU_ENORESULT;
    }
#ifdef MMIO_DISASM_JUMP_VARIANT
    /* Negative control (never executed by the system runs): the jump skips
     * the mandatory pre-ACK fence. check_mmio.py must reject this ELF. */
    __asm__ volatile ("j 1f\n\tfence iorw, iorw\n1:" ::: "memory");
#elif defined(MMIO_DISASM_SIGNED_BRANCH_VARIANT)
    /* Negative control: t0 = 0x80000000 is negative in RV32, so hardware
     * takes the branch and skips the fence. The audit must use signed-32
     * comparison; an unsigned Python integer would prune this path. */
    __asm__ volatile ("lui t0, 0x80000\n\t"
                      "bltz t0, 1f\n\t"
                      "fence iorw, iorw\n\t"
                      "1:" ::: "t0", "memory");
#elif defined(MMIO_DISASM_ADD_WRAP_VARIANT)
    /* Negative control: 0x80000000 + 0x80000000 wraps to 0 in RV32, so
     * hardware takes the branch and skips the fence. The audit must wrap
     * every constant write-back to 32 bits. */
    __asm__ volatile ("lui t0, 0x80000\n\t"
                      "lui t1, 0x80000\n\t"
                      "add t0, t0, t1\n\t"
                      "beqz t0, 1f\n\t"
                      "fence iorw, iorw\n\t"
                      "1:" ::: "t0", "t1", "memory");
#elif defined(MMIO_DISASM_TAINT_VARIANT)
    /* Negative control: the NPU base is copied into fresh registers through
     * identity bitwise operations while both mandatory fences stay in place.
     * The audit must keep the MMIO tag so the byte stores stay visible and
     * are rejected as subword MMIO accesses. */
    __asm__ volatile ("lui t0, 0x40\n\t"
                      "xori t1, t0, 0\n\t"
                      "sb zero, 0(t1)\n\t"
                      "or t1, t0, zero\n\t"
                      "sb zero, 0(t1)\n\t"
                      "fence iorw, iorw\n\t" ::: "t0", "t1", "memory");
#elif defined(MMIO_DISASM_STORE_PTR_VARIANT)
    /* Negative control: the NPU base is spilled to the stack and reloaded,
     * which would drop the MMIO tag without a memory model. The audit must
     * reject the pointer store itself, before the source is lost. */
    __asm__ volatile ("lui t0, 0x40\n\t"
                      "sw t0, 0(sp)\n\t"
                      "lw t0, 0(sp)\n\t"
                      "sb zero, 0(t0)\n\t"
                      "fence iorw, iorw\n\t" ::: "t0", "memory");
#elif defined(MMIO_DISASM_CONST_WINDOW_VARIANT)
    /* Negative control: a constant address computed arithmetically into the
     * NPU window (0x41000 - 2048 - 2048 = 0x40000). The audit must resolve
     * the effective address and reject the byte store as MMIO. */
    __asm__ volatile ("lui t0, 0x41\n\t"
                      "addi t0, t0, -2048\n\t"
                      "addi t0, t0, -2048\n\t"
                      "sb zero, 0(t0)\n\t"
                      "fence iorw, iorw\n\t" ::: "t0", "memory");
#else
    npu_fence();
#endif
    NPU_REG(NPU_RESULT_ACK) = 1u;
    npu_fence();
    return NPU_OK;
}

static inline int npu_wait_result(uint32_t max_polls) {
    for (uint32_t i = 0u; i < max_polls; ++i) {
        uint32_t status = NPU_REG(NPU_STATUS);
        if (status & NPU_STATUS_RESULT_VALID) {
            return NPU_OK;
        }
        if (!(status & NPU_STATUS_BUSY)) {
            return NPU_EIO;  /* 任务已结束但无结果：状态异常 */
        }
    }
    return NPU_ETIMEOUT;
}

#endif /* NPU_MMIO_H */
