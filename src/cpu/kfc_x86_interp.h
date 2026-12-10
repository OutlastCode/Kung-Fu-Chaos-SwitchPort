/*
 * kfc_x86_interp.h -- Exact Pentium III (IA-32 + x87 + MMX + SSE1) interpreter.
 *
 * Serves both as the standalone reference execution engine (RECOMP_CPU_MODE=interp)
 * and as the single-instruction slow-path fallback invoked by the ARM64 JIT.
 */
#ifndef KFC_X86_INTERP_H
#define KFC_X86_INTERP_H

#include "kfc_cpu_state.h"
#include "kfc_x86_decode.h"

/* Runtime hooks provided by kfc_cpu.c (bridging either xboxrecomp runtime or
 * the standalone unit-test harness). */
uint32_t kfc_cpu_mmio_read(uint32_t va, int size);
void     kfc_cpu_mmio_write(uint32_t va, uint32_t val, int size);
uint32_t kfc_cpu_port_in(uint32_t port, int width);
void     kfc_cpu_port_out(uint32_t port, uint32_t val, int width);
uint64_t kfc_cpu_rdtsc(void);
void     kfc_cpu_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t out[4]);
void     kfc_cpu_debug_service(uint32_t service, uint32_t arg_va);
int      kfc_cpu_try_kernel_thunk(KfcCpuCtx *ctx, uint32_t target_va);
void     kfc_cpu_check_preempt(uint32_t va);

/* Execute a single decoded instruction on `ctx`. Updates `ctx->eip` to the
 * next instruction VA (or target VA on control transfer, or sets
 * `ctx->exit_reason` on return-to-host sentinel / unimplemented opcode / fault).
 * Returns 1 if execution may continue, 0 if `ctx->exit_reason != 0`. */
int kfc_x86_interp_step(KfcCpuCtx *ctx, const KfcX86Insn *insn);

/* Run interpreter loop starting at `ctx->eip` until `ctx->exit_reason != 0`. */
void kfc_x86_interp_run(KfcCpuCtx *ctx);

#endif
