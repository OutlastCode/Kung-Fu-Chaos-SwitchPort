/* Optional PC sampling on the existing SDL event thread.
 * Emits KFCPRO2 (versioned header + tagged address spaces for NRO text,
 * committed ARM64 JIT blocks, named JIT stubs, callback trampolines, and unknown).
 * Classification runs strictly AFTER resuming the sampled thread and uses only
 * lock-free wait-free lookups so sampling can never deadlock on s_jit_lock. */
#include <switch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef KFC_PUBLIC_NRO
#include "kfc_cpu.h"
#include "kfc_jit_arm64.h"
#else
enum {
    KFC_PC_SPACE_NRO        = 0u,
    KFC_PC_SPACE_JIT_BLOCK  = 1u,
    KFC_PC_SPACE_JIT_STUB   = 2u,
    KFC_PC_SPACE_TRAMPOLINE = 3u,
    KFC_PC_SPACE_UNKNOWN    = 4u,
};
#endif

#ifndef KFC_NX_VERSION_STR
#define KFC_NX_VERSION_STR "0.5.13"
#endif

typedef struct {
    char magic[8];   /* "KFCPRO2\0" */
    char version[24];
} ProfileHeader;

typedef struct {
    uint32_t elapsed_ms;
    uint32_t thread;
    uint32_t pc_space;
    uint32_t pc_val;
    uint32_t lr_space;
    uint32_t lr_val;
} Sample;

_Static_assert(sizeof(ProfileHeader) == 32, "KFC profile header layout");
_Static_assert(sizeof(Sample) == 24, "KFC profile record layout");
static const char profile_path[] = "sdmc:/switch/kungfuchaos/kfc-profile.bin";
extern void _start(void);

static Mutex s_target_lock;
static Handle s_targets[2];
static int s_enabled;
static uint64_t s_start, s_freq, s_begin, s_end, s_next, s_flush;
static FILE *s_file;
static Sample s_samples[256];
static unsigned s_count, s_total, s_pause_errors, s_context_errors;
static uint32_t s_jitter = 1;

static unsigned read_seconds(const char *key, unsigned fallback, unsigned limit)
{
    const char *setting = getenv(key);
    if (!setting || !*setting)
        return fallback;
    char *end;
    unsigned long value = strtoul(setting, &end, 10);
    return *end || value > limit ? fallback : (unsigned)value;
}

void kfc_nx_profile_init(void)
{
    const char *setting = getenv("RECOMP_NX_PROFILE");
    if (!setting || strcmp(setting, "1"))
        return;
    if (!envIsSyscallHinted(0x32) || !envIsSyscallHinted(0x33)) {
        fprintf(stderr, "[KFC-PROFILE] thread context syscalls unavailable\n");
        return;
    }
    s_freq = armGetSystemTickFreq();
    s_start = armGetSystemTick();
    unsigned delay = read_seconds("RECOMP_NX_PROFILE_AFTER", 0, 300);
    unsigned duration = read_seconds("RECOMP_NX_PROFILE_SECONDS", 90, 300);
    if (!duration)
        duration = 90;
    s_begin = s_start + delay * s_freq;
    s_end = s_begin + duration * s_freq;
    s_enabled = 1;
    fprintf(stderr, "[KFC-PROFILE] KFCPRO2 sampling (%s) guest-main and executor after %u s for %u s\n",
            KFC_NX_VERSION_STR, delay, duration);
}

static void track(unsigned slot, int active)
{
    /* Keep this lock across the short pause/read/resume sequence, so a
     * tracked thread cannot exit and have its handle reused in that window. */
    if (!s_enabled)
        return;
    mutexLock(&s_target_lock);
    s_targets[slot] = active ? threadGetCurHandle() : INVALID_HANDLE;
    mutexUnlock(&s_target_lock);
}

void kfc_nx_profile_guest(int active) { track(0, active); }
void kfc_nx_profile_executor(int active) { track(1, active); }

int kfc_nx_profile_active(void)
{
    return s_enabled && s_end != 0;
}

static void classify_addr(uint64_t address, uint32_t *out_space, uint32_t *out_val)
{
#ifdef KFC_PUBLIC_NRO
    if (kfc_jit_classify_pc((uintptr_t)address, out_space, out_val))
        return;
    uint32_t tramp_off = 0;
    if (kfc_cpu_is_trampoline_pc((uintptr_t)address, &tramp_off)) {
        *out_space = KFC_PC_SPACE_TRAMPOLINE;
        *out_val   = tramp_off;
        return;
    }
#endif
    uintptr_t base = (uintptr_t)&_start;
    /* NRO text sits immediately above _start (< 128 MiB); exact ELF symbol bounds
     * are verified offline in tools/summarize-nx-samples.py. */
    if (address >= base && (address - base) < 0x08000000u) {
        *out_space = KFC_PC_SPACE_NRO;
        *out_val   = (uint32_t)(address - base);
        return;
    }
    *out_space = KFC_PC_SPACE_UNKNOWN;
    *out_val   = (uint32_t)address;
}

static int flush_samples(void)
{
    if (!s_file || !s_count)
        return 1;
    if (fwrite(s_samples, sizeof s_samples[0], s_count, s_file) != s_count ||
        fflush(s_file) != 0) {
        fprintf(stderr, "[KFC-PROFILE] SD write failed\n");
        s_count = 0;
        return 0;
    }
    s_total += s_count;
    s_count = 0;
    return 1;
}

void kfc_nx_profile_stop(void)
{
    if (!kfc_nx_profile_active())
        return;
    s_end = 0;
    if (s_file) {
        flush_samples();
        fclose(s_file);
        s_file = NULL;
    }
    fprintf(stderr, "[KFC-PROFILE] wrote %u samples, pause errors %u, context errors %u\n",
            s_total, s_pause_errors, s_context_errors);
}

void kfc_nx_profile_poll(void)
{
    uint64_t now = armGetSystemTick();
    if (now < s_begin || now < s_next)
        return;
    if (now >= s_end) {
        kfc_nx_profile_stop();
        return;
    }
    if (!s_file) {
        s_file = fopen(profile_path, "wb");
        ProfileHeader hdr;
        memset(&hdr, 0, sizeof hdr);
        memcpy(hdr.magic, "KFCPRO2", 7);
        snprintf(hdr.version, sizeof hdr.version, "%s", KFC_NX_VERSION_STR);
        if (!s_file || fwrite(&hdr, sizeof hdr, 1, s_file) != 1) {
            fprintf(stderr, "[KFC-PROFILE] cannot write %s\n", profile_path);
            kfc_nx_profile_stop();
            return;
        }
        s_flush = now + s_freq;
    }
    /* Jitter avoids repeatedly interrupting the same part of a frame. */
    s_jitter = 1664525u * s_jitter + 1013904223u;
    s_next = now + (7 + (s_jitter >> 30)) * s_freq / 1000;
    uint32_t elapsed = (uint32_t)((now - s_start) * 1000 / s_freq);

    uint64_t raw_pc[2] = {0, 0};
    uint64_t raw_lr[2] = {0, 0};
    int captured[2] = {0, 0};

    mutexLock(&s_target_lock);
    for (unsigned slot = 0; slot < 2; slot++) {
        Handle thread = s_targets[slot];
        if (thread == INVALID_HANDLE)
            continue;
        if (R_FAILED(svcSetThreadActivity(thread, ThreadActivity_Paused))) {
            s_pause_errors++;
            continue;
        }
        ThreadContext context;
        Result result = svcGetThreadContext3(&context, thread);
        Result resume = svcSetThreadActivity(thread, ThreadActivity_Runnable);
        if (R_FAILED(resume) &&
            R_FAILED(svcSetThreadActivity(thread, ThreadActivity_Runnable))) {
            mutexUnlock(&s_target_lock);
            fprintf(stderr, "[KFC-PROFILE] failed to resume thread %u (%08X)\n",
                    slot, (unsigned)resume);
            abort();
        }
        if (R_SUCCEEDED(result)) {
            raw_pc[slot] = context.pc.x;
            raw_lr[slot] = context.lr;
            captured[slot] = 1;
        } else {
            s_context_errors++;
        }
    }
    mutexUnlock(&s_target_lock);

    /* Classify strictly AFTER resuming threads (wait-free, zero JIT lock). */
    for (unsigned slot = 0; slot < 2; slot++) {
        if (!captured[slot])
            continue;
        uint32_t pc_space = 0, pc_val = 0, lr_space = 0, lr_val = 0;
        classify_addr(raw_pc[slot], &pc_space, &pc_val);
        classify_addr(raw_lr[slot] >= 4 ? raw_lr[slot] - 4 : raw_lr[slot], &lr_space, &lr_val);
        s_samples[s_count++] = (Sample){elapsed, slot, pc_space, pc_val, lr_space, lr_val};
    }

    if (s_count >= 254 || now >= s_flush) {
        if (!flush_samples())
            kfc_nx_profile_stop();
        s_flush = now + s_freq;
    }
}
