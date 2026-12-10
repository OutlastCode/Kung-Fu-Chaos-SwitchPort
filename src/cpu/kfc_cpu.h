/*
 * kfc_cpu.h -- Clean CPU execution backend interface for the game-code-free
 * public NRO. Decouples xboxrecomp runtime services from static lifted C.
 */
#ifndef KFC_CPU_H
#define KFC_CPU_H

#include <stdint.h>
#include <stddef.h>

typedef void (*kfc_guest_fn_t)(void);

typedef enum KfcCpuMode {
    KFC_CPU_MODE_INTERP = 0,
    KFC_CPU_MODE_JIT    = 1,
} KfcCpuMode;

/* Sentinel return address range used when the host invokes a guest callback.
 * Strictly outside XBE executable sections and kernel thunks (0xFE000000+). */
#define KFC_CPU_RET_SENTINEL_BASE 0xFFFF0000u
#define KFC_CPU_RET_SENTINEL_MASK 0xFFFF0000u

/* Initialize the CPU backend (reads RECOMP_CPU_MODE, sets up JIT code memory
 * and host->guest callback trampolines, reads XBE entry point & verifies
 * optional title hooks). Returns 1 on success, 0 on failure. */
int kfc_cpu_init(void);

/* Shut down CPU backend and release JIT code memory. */
void kfc_cpu_shutdown(void);

/* Execute from the loaded XBE's entry point until it returns. */
void kfc_cpu_run_entry(void);

/* Execute guest code starting at entry_va until matching return to host.
 * Expects guest stack to already contain the caller's dummy return address
 * and any arguments (matching xboxrecomp's kernel_bridge / OHCI / APU ABI). */
void kfc_cpu_call_from_host(uint32_t entry_va);

/* Execute guest code starting at entry_va with a synthetic sentinel return
 * pushed by this helper (for standalone tests and XBE entry point). */
void kfc_cpu_run_function(uint32_t entry_va);

/* Return a C-callable void(*)(void) trampoline that enters guest code at
 * xbox_va. Used to implement recomp_lookup() for kernel/OHCI/APU callbacks. */
kfc_guest_fn_t kfc_cpu_lookup(uint32_t xbox_va);

/* Current active CPU execution mode. */
KfcCpuMode kfc_cpu_mode(void);

/* Exit status from the most recent kfc_cpu_call_from_host / kfc_cpu_run_function
 * on the current thread (1 = normal return, 2 = fault/unimplemented). */
uint32_t kfc_cpu_last_exit(uint32_t *fault_va, uint32_t *eip);

/* Lock-free check whether `pc` lies inside the host->guest callback trampoline
 * executable buffer (used by the Switch PC sampler). */
int kfc_cpu_is_trampoline_pc(uintptr_t pc, uint32_t *out_off);

/* Standalone test helper: execute at entry_va using an explicit guest RAM
 * buffer and MMIO callbacks (no xbox_MemoryLayoutInit required). */
typedef uint32_t (*kfc_mmio_rd_fn)(uint32_t va, int size);
typedef void     (*kfc_mmio_wr_fn)(uint32_t va, uint32_t val, int size);
typedef int      (*kfc_thunk_fn)(uint32_t target_va, uint32_t *next_eip);

void kfc_cpu_set_test_env(uint8_t *ram_base, uint32_t code_lo, uint32_t code_hi,
                          kfc_mmio_rd_fn mmio_rd, kfc_mmio_wr_fn mmio_wr,
                          kfc_thunk_fn thunk_cb);

#endif
