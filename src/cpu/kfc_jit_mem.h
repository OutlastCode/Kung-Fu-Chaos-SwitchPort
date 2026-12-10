/*
 * kfc_jit_mem.h -- Dual-host executable code buffer (Horizon libnx jitCreate
 * on Nintendo Switch; MAP_JIT on macOS ARM64; RWX/RW+RX mmap on Linux).
 */
#ifndef KFC_JIT_MEM_H
#define KFC_JIT_MEM_H

#include <stddef.h>
#include <stdint.h>

typedef struct KfcJitMem {
    uint8_t *rw_base;
    uint8_t *rx_base;
    size_t   capacity;
    size_t   used;
    int      dual_mapped; /* 1 when rw_base != rx_base (Horizon CodeMemory) */
    void    *platform_handle;
} KfcJitMem;

/* Allocate an executable code buffer of `size` bytes (rounded up to page).
 * Returns 1 on success, 0 on failure. */
int kfc_jit_mem_alloc(KfcJitMem *mem, size_t size);

/* Free an executable code buffer. */
void kfc_jit_mem_free(KfcJitMem *mem);

/* Begin writing to the JIT buffer (on macOS MAP_JIT disables write protection
 * on the calling thread; on Horizon CodeMemory rw_base is always writable).
 * Returns 1 on success, 0 if a platform permission transition failed. */
int kfc_jit_mem_write_begin(KfcJitMem *mem);

/* Finish writing to [offset, offset + len) and flush instruction caches so
 * the RX view is coherent for execution. Returns 1 on success, 0 on failure. */
int kfc_jit_mem_write_end(KfcJitMem *mem, size_t offset, size_t len);

/* Reserve `bytes` aligned to `align` (power of two). Returns offset in buffer
 * or SIZE_MAX if full. */
size_t kfc_jit_mem_reserve(KfcJitMem *mem, size_t bytes, size_t align);

#endif
