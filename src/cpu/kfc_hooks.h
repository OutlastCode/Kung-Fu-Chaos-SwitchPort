/*
 * kfc_hooks.h -- Verified runtime hooks for the supported Kung Fu Chaos
 * retail XBE revision (Title ID 0x4D530031). All hooks are gated on exact
 * XBE identity verification and contain zero original game code.
 */
#ifndef KFC_HOOKS_H
#define KFC_HOOKS_H

#include "kfc_cpu_state.h"

/* Inspect mapped XBE memory and arm hooks only if the loaded XBE matches the
 * verified USA/Asia retail Kung Fu Chaos revision. */
void kfc_hooks_init(int verified_retail_kfc);

/* Called at hook VAs by the interpreter / JIT before executing the instruction
 * at ctx->eip. Returns 1 if the hook handled or altered state and the caller
 * should re-read ctx->eip (or 0 to continue executing the guest instruction). */
int kfc_hooks_before_insn(KfcCpuCtx *ctx);

/* Fast bitmap / range check so non-hooked instructions pay almost nothing. */
int kfc_hooks_is_hooked_va(uint32_t va);

#endif
