/*
 * kfc_jit_mem.c -- Executable memory management for Nintendo Switch (Horizon
 * libnx jitCreate) and desktop ARM64/POSIX hosts (macOS MAP_JIT / Linux mmap).
 */
#include "kfc_jit_mem.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SWITCH__)
#include <switch.h>
#elif defined(__APPLE__)
#include <sys/mman.h>
#include <pthread.h>
#include <libkern/OSCacheControl.h>
#include <unistd.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

static size_t align_up(size_t value, size_t align)
{
    return (value + align - 1u) & ~(align - 1u);
}

int kfc_jit_mem_alloc(KfcJitMem *mem, size_t size)
{
    memset(mem, 0, sizeof *mem);
    if (!size)
        return 0;

#if defined(__SWITCH__)
    size = align_up(size, 0x1000u);
    Jit *j = (Jit *)calloc(1, sizeof *j);
    if (!j)
        return 0;
    Result rc = jitCreate(j, size);
    if (R_FAILED(rc)) {
        fprintf(stderr, "[KFC-JIT] jitCreate(%zu) failed: 0x%08X\n", size, rc);
        free(j);
        return 0;
    }
    if (j->type == JitType_CodeMemory) {
        /* Simultaneous RW and RX views on Horizon 4.0.0+. */
        mem->rw_base = (uint8_t *)jitGetRwAddr(j);
        mem->rx_base = (uint8_t *)jitGetRxAddr(j);
        mem->dual_mapped = (mem->rw_base != mem->rx_base);
    } else {
        /* Fallback: single address toggled via jitTransitionToWritable/Executable. */
        mem->rw_base = (uint8_t *)jitGetRwAddr(j);
        mem->rx_base = (uint8_t *)jitGetRxAddr(j);
        mem->dual_mapped = 0;
    }
    mem->capacity = size;
    mem->platform_handle = j;
    fprintf(stderr, "[KFC-JIT] Horizon JIT ready: %zu bytes, type=%d, rw=%p rx=%p\n",
            size, (int)j->type, (void *)mem->rw_base, (void *)mem->rx_base);
    return 1;
#elif defined(__APPLE__)
    long pg = sysconf(_SC_PAGESIZE);
    size_t page = pg > 0 ? (size_t)pg : 16384u;
    size = align_up(size, page);
    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_JIT
    flags |= MAP_JIT;
#endif
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE | PROT_EXEC, flags, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "[KFC-JIT] mmap(MAP_JIT, %zu) failed\n", size);
        return 0;
    }
    mem->rw_base = (uint8_t *)p;
    mem->rx_base = (uint8_t *)p;
    mem->capacity = size;
    mem->dual_mapped = 0;
    return 1;
#else
    long pg = sysconf(_SC_PAGESIZE);
    size_t page = pg > 0 ? (size_t)pg : 4096u;
    size = align_up(size, page);
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "[KFC-JIT] mmap(%zu) failed\n", size);
        return 0;
    }
    mem->rw_base = (uint8_t *)p;
    mem->rx_base = (uint8_t *)p;
    mem->capacity = size;
    mem->dual_mapped = 0;
    return 1;
#endif
}

void kfc_jit_mem_free(KfcJitMem *mem)
{
    if (!mem || !mem->capacity)
        return;
#if defined(__SWITCH__)
    Jit *j = (Jit *)mem->platform_handle;
    if (j) {
        jitClose(j);
        free(j);
    }
#else
    if (mem->rx_base)
        munmap(mem->rx_base, mem->capacity);
#endif
    memset(mem, 0, sizeof *mem);
}

int kfc_jit_mem_write_begin(KfcJitMem *mem)
{
#if defined(__SWITCH__)
    Jit *j = (Jit *)mem->platform_handle;
    if (j && !mem->dual_mapped) {
        Result rc = jitTransitionToWritable(j);
        if (R_FAILED(rc)) {
            fprintf(stderr, "[KFC-JIT] jitTransitionToWritable failed: 0x%08X\n", rc);
            return 0;
        }
    }
    return 1;
#elif defined(__APPLE__) && defined(__aarch64__)
    (void)mem;
    pthread_jit_write_protect_np(0);
    return 1;
#else
    (void)mem;
    return 1;
#endif
}

int kfc_jit_mem_write_end(KfcJitMem *mem, size_t offset, size_t len)
{
#if defined(__SWITCH__)
    Jit *j = (Jit *)mem->platform_handle;
    if (j) {
        if (mem->dual_mapped) {
            if (len) {
                armDCacheFlush(mem->rw_base + offset, len);
                armICacheInvalidate(mem->rx_base + offset, len);
            }
        } else {
            Result rc = jitTransitionToExecutable(j);
            if (R_FAILED(rc)) {
                fprintf(stderr, "[KFC-JIT] jitTransitionToExecutable failed: 0x%08X\n", rc);
                return 0;
            }
        }
    }
    return 1;
#elif defined(__APPLE__) && defined(__aarch64__)
    pthread_jit_write_protect_np(1);
    if (len)
        sys_icache_invalidate(mem->rx_base + offset, len);
    return 1;
#else
    if (len)
        __builtin___clear_cache((char *)(mem->rx_base + offset),
                                (char *)(mem->rx_base + offset + len));
    return 1;
#endif
}

size_t kfc_jit_mem_reserve(KfcJitMem *mem, size_t bytes, size_t align)
{
    if (!mem || !mem->capacity || !bytes)
        return SIZE_MAX;
    if (align < 4u)
        align = 4u;
    size_t off = align_up(mem->used, align);
    if (off > mem->capacity || bytes > mem->capacity - off)
        return SIZE_MAX;
    mem->used = off + bytes;
    return off;
}
