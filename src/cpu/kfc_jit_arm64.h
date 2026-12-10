/*
 * kfc_jit_arm64.h -- Clean-room direct x86-32 -> ARM64 basic-block JIT with
 * pinned GPRs (W20..W27), pinned RAM base (X19), flag liveness analysis,
 * native ARM64 x87/SSE1 lowering, direct block chaining, and 7-insn indirect
 * dispatch table. Runs natively on both Nintendo Switch (Horizon CodeMemory)
 * and macOS Apple Silicon (MAP_JIT).
 */
#ifndef KFC_JIT_ARM64_H
#define KFC_JIT_ARM64_H

#include "kfc_cpu_state.h"
#include <stdint.h>

/* Initialize JIT code cache and VA dispatch table for guest code in
 * [code_lo, code_hi). Returns 1 on success, 0 on failure. */
int kfc_jit_init(uint32_t code_lo, uint32_t code_hi);

/* Release JIT code cache and tables. */
void kfc_jit_shutdown(void);

/* Execute guest code starting at ctx->eip until ctx->exit_reason != 0. */
void kfc_jit_run(KfcCpuCtx *ctx);

/* Print compile / cache statistics to stderr. */
void kfc_jit_dump_stats(void);

/* Address-space classification tags for lock-free PC sampling (KFCPRO2). */
enum {
    KFC_PC_SPACE_NRO        = 0u,
    KFC_PC_SPACE_JIT_BLOCK  = 1u, /* val = guest block entry VA */
    KFC_PC_SPACE_JIT_STUB   = 2u, /* val = KfcJitStubId (1..10) */
    KFC_PC_SPACE_TRAMPOLINE = 3u, /* val = trampoline slot offset */
    KFC_PC_SPACE_UNKNOWN    = 4u, /* val = low 32 bits of raw PC */
};

enum {
    KFC_JIT_STUB_ENTER         = 1u,
    KFC_JIT_STUB_EXIT          = 2u,
    KFC_JIT_STUB_DISPATCH      = 3u,
    KFC_JIT_STUB_FALLBACK      = 4u,
    KFC_JIT_STUB_MMIO_RD       = 5u,
    KFC_JIT_STUB_MMIO_WR       = 6u,
    KFC_JIT_STUB_EFLAGS_SUB    = 7u,
    KFC_JIT_STUB_EFLAGS_ADD    = 8u,
    KFC_JIT_STUB_EFLAGS_LOGIC  = 9u,
    KFC_JIT_STUB_EFLAGS_INCDEC = 10u,
};

/* Lock-free (wait-free, safe after resuming a sampled thread) JIT PC lookup.
 * Returns 1 if `pc` lies inside the JIT executable cache, setting *out_space
 * (KFC_PC_SPACE_JIT_BLOCK / KFC_PC_SPACE_JIT_STUB / KFC_PC_SPACE_UNKNOWN)
 * and *out_val. Returns 0 if `pc` is outside the JIT cache. */
int kfc_jit_classify_pc(uintptr_t pc, uint32_t *out_space, uint32_t *out_val);

#endif
