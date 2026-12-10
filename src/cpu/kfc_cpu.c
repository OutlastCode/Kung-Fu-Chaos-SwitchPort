/*
 * kfc_cpu.c -- Game-code-free CPU backend lifecycle, XBE entry & identity
 * verification, ARM64 host->guest callback trampolines, and runtime bridges.
 */
#include "kfc_cpu.h"
#include "kfc_cpu_state.h"
#include "kfc_hooks.h"
#include "kfc_jit_arm64.h"
#include "kfc_jit_mem.h"
#include "kfc_x86_interp.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef KFC_CPU_STANDALONE
/* Standalone unit-test mode provides the TLS register globals directly. */
ptrdiff_t g_xbox_mem_offset;
uint32_t  g_xbox_code_lo;
uint32_t  g_xbox_code_hi;
KFC_TLS uint32_t g_eax, g_ecx, g_edx, g_esp;
KFC_TLS uint32_t g_ebx, g_esi, g_edi, g_ebp, g_seh_ebp;
KFC_TLS uint32_t g_fs_base;
KFC_TLS double   g_fp_stack[8];
KFC_TLS int      g_fp_top;
KFC_TLS uint16_t g_fp_control_word = 0x037Fu;
KFC_TLS uint16_t g_fp_cc;
KFC_TLS int      g_fp_cmp;
KFC_TLS uint32_t g_mxcsr = 0x1F80u;
KFC_TLS int      g_df;
KFC_TLS uint32_t g_eflags = 0x00000202u;
KFC_TLS KfcMmx   g_mm0, g_mm1, g_mm2, g_mm3, g_mm4, g_mm5, g_mm6, g_mm7;
KFC_TLS KfcXmm   g_xmm0, g_xmm1, g_xmm2, g_xmm3, g_xmm4, g_xmm5, g_xmm6, g_xmm7;
#else
/* Full xboxrecomp runtime symbols. */
extern uint32_t xbox_MmioRead(uint32_t va, int size);
extern void     xbox_MmioWrite(uint32_t va, uint32_t value, int size);
extern uint32_t xbox_PortIn(uint32_t port, int width);
extern void     xbox_PortOut(uint32_t port, uint32_t value, int width);
extern uint64_t xbox_ReadTimeStampCounter(void);
extern void     xbox_Cpuid(uint32_t leaf, uint32_t subleaf, uint32_t out[4]);
extern void     recomp_debug_service(uint32_t service, uint32_t arg_va);
extern kfc_guest_fn_t recomp_lookup_kernel(uint32_t xbox_va);
extern volatile int   g_xbox_guest_cpu_preempt;
extern void     xbox_GuestCpuPreempt(uint32_t va);
#endif

/* =========================================================================
 * Backend state & standalone test environment
 * ========================================================================= */

#define KFC_TRAMP_MAX     4096
#define KFC_TRAMP_STRIDE  32u /* 32-byte aligned slots (ARM64 stub is 24 bytes) */
#define KFC_TRAMP_MEM_SZ  (KFC_TRAMP_MAX * KFC_TRAMP_STRIDE)

typedef struct TrampEntry {
    uint32_t       va;
    kfc_guest_fn_t fn;
} TrampEntry;

static KfcCpuMode      s_mode = KFC_CPU_MODE_INTERP;
static int             s_inited;
static uint32_t        s_entry_va;
static KfcJitMem       s_tramp_mem;
static uintptr_t       s_tramp_rx_lo;
static uintptr_t       s_tramp_rx_hi;
static pthread_mutex_t s_tramp_lock = PTHREAD_MUTEX_INITIALIZER;
static TrampEntry      s_tramps[KFC_TRAMP_MAX];
static int             s_tramp_count;

#ifdef KFC_CPU_STANDALONE
static kfc_mmio_rd_fn  s_test_mmio_rd;
static kfc_mmio_wr_fn  s_test_mmio_wr;
static kfc_thunk_fn    s_test_thunk;
#endif

static KFC_TLS uint32_t t_call_depth;

static uint32_t guest_rd32(uint32_t va)
{
    uint32_t v;
    memcpy(&v, (const uint8_t *)(uintptr_t)g_xbox_mem_offset + va, 4);
    return v;
}

static void guest_wr32(uint32_t va, uint32_t v)
{
    memcpy((uint8_t *)(uintptr_t)g_xbox_mem_offset + va, &v, 4);
}

/* =========================================================================
 * Runtime callbacks used by interpreter and JIT
 * ========================================================================= */

uint32_t kfc_cpu_mmio_read(uint32_t va, int size)
{
#ifdef KFC_CPU_STANDALONE
    if (s_test_mmio_rd)
        return s_test_mmio_rd(va, size);
    (void)va; (void)size;
    return 0;
#else
    return xbox_MmioRead(va, size);
#endif
}

void kfc_cpu_mmio_write(uint32_t va, uint32_t val, int size)
{
#ifdef KFC_CPU_STANDALONE
    if (s_test_mmio_wr)
        s_test_mmio_wr(va, val, size);
    else { (void)va; (void)val; (void)size; }
#else
    xbox_MmioWrite(va, val, size);
#endif
}

uint32_t kfc_cpu_port_in(uint32_t port, int width)
{
#ifndef KFC_CPU_STANDALONE
    return xbox_PortIn(port, width);
#else
    (void)port; (void)width;
    return 0;
#endif
}

void kfc_cpu_port_out(uint32_t port, uint32_t val, int width)
{
#ifndef KFC_CPU_STANDALONE
    xbox_PortOut(port, val, width);
#else
    (void)port; (void)val; (void)width;
#endif
}

uint64_t kfc_cpu_rdtsc(void)
{
#ifndef KFC_CPU_STANDALONE
    return xbox_ReadTimeStampCounter();
#else
    static uint64_t s_fake_tsc = 0x100000000ULL;
    return s_fake_tsc += 1000ULL;
#endif
}

void kfc_cpu_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t out[4])
{
#ifndef KFC_CPU_STANDALONE
    xbox_Cpuid(leaf, subleaf, out);
#else
    (void)subleaf;
    if (leaf == 0) {
        out[0] = 2; out[1] = 0x756E6547u; out[2] = 0x6C65746Eu; out[3] = 0x49656E69u;
    } else {
        out[0] = 0x0000068Au; out[1] = 0; out[2] = 0; out[3] = 0x0383F9FFu;
    }
#endif
}

void kfc_cpu_debug_service(uint32_t service, uint32_t arg_va)
{
#ifndef KFC_CPU_STANDALONE
    recomp_debug_service(service, arg_va);
#else
    (void)service; (void)arg_va;
#endif
}

int kfc_cpu_try_kernel_thunk(KfcCpuCtx *ctx, uint32_t target_va)
{
    if (!kfc_cpu_is_thunk_va(target_va))
        return 0;
#ifdef KFC_CPU_STANDALONE
    if (s_test_thunk) {
        kfc_cpu_sync_to_tls(ctx);
        uint32_t next_eip = 0;
        int handled = s_test_thunk(target_va, &next_eip);
        kfc_cpu_sync_from_tls(ctx);
        if (handled) {
            ctx->eip = next_eip;
            return 1;
        }
    }
    return 0;
#else
    kfc_guest_fn_t kfn = recomp_lookup_kernel(target_va);
    if (!kfn)
        return 0;
    /* Capture guest return address before the bridge pops it + stdcall args. */
    uint32_t ret_va = guest_rd32(ctx->gpr[X86_ESP]);
    kfc_cpu_sync_to_tls(ctx);
    kfn();
    kfc_cpu_sync_from_tls(ctx);
    ctx->eip = ret_va;
    return 1;
#endif
}

void kfc_cpu_check_preempt(uint32_t va)
{
#ifndef KFC_CPU_STANDALONE
    if (g_xbox_guest_cpu_preempt)
        xbox_GuestCpuPreempt(va);
#else
    (void)va;
#endif
}

/* =========================================================================
 * XBE header parsing & retail Kung Fu Chaos verification
 * ========================================================================= */

static int parse_loaded_xbe(uint32_t *out_entry_va, int *out_verified_kfc)
{
    *out_entry_va = 0;
    *out_verified_kfc = 0;
    if (!g_xbox_mem_offset)
        return 0;

    const uint32_t hdr = 0x00010000u;
    if (guest_rd32(hdr + 0x000u) != 0x48454258u) /* "XBEH" */
        return 0;

    uint32_t base_addr  = guest_rd32(hdr + 0x104u);
    uint32_t cert_addr  = guest_rd32(hdr + 0x118u);
    uint32_t raw_entry  = guest_rd32(hdr + 0x128u);

    /* Retail XOR key first; fall back to debug key if retail is outside code. */
    uint32_t entry_va = raw_entry ^ 0xA8FC57ABu;
    if (g_xbox_code_lo && g_xbox_code_hi &&
        (entry_va < g_xbox_code_lo || entry_va >= g_xbox_code_hi)) {
        uint32_t dbg_entry = raw_entry ^ 0x94859D4Bu;
        if (dbg_entry >= g_xbox_code_lo && dbg_entry < g_xbox_code_hi)
            entry_va = dbg_entry;
    }
    *out_entry_va = entry_va;

    uint32_t title_id = 0;
    if (cert_addr >= 0x00010000u && cert_addr < 0x00020000u)
        title_id = guest_rd32(cert_addr + 0x08u);

    /* Verify retail Kung Fu Chaos (USA/Asia) before arming title hooks:
     * check Title ID, entry VA, and the exact instruction bytes at our hook
     * sites (zero game logic shipped; pure byte-signature verification). */
    if (base_addr == 0x00010000u &&
        title_id == 0x4D530031u &&
        entry_va == 0x001D8CB0u &&
        g_xbox_code_lo <= 0x000C6E6Du && g_xbox_code_hi > 0x0014E7C4u) {
        const uint8_t *base = (const uint8_t *)(uintptr_t)g_xbox_mem_offset;
        static const uint8_t sig_field[6] = {0x81, 0xCA, 0x80, 0x00, 0x00, 0x00};
        static const uint8_t sig_cs1[3]   = {0x8B, 0x45, 0x04};
        static const uint8_t sig_cs2[3]   = {0x8B, 0x43, 0x04};
        if (memcmp(base + 0x000C6E6Du, sig_field, 6) == 0 &&
            base[0x000C6ED3u] == 0xE8u &&
            memcmp(base + 0x0014E65Du, sig_cs1, 3) == 0 &&
            memcmp(base + 0x0014E7BFu, sig_cs2, 3) == 0) {
            *out_verified_kfc = 1;
        }
    }

    fprintf(stderr, "[KFC-CPU] XBE entry=0x%08X title_id=0x%08X code=[0x%08X..0x%08X) verified_kfc=%d\n",
            entry_va, title_id, g_xbox_code_lo, g_xbox_code_hi, *out_verified_kfc);
    return 1;
}

/* =========================================================================
 * Host -> Guest callback trampoline generator (ARM64 / x86-64)
 * ========================================================================= */

static kfc_guest_fn_t emit_trampoline_locked(uint32_t xbox_va)
{
    if (s_tramp_count >= KFC_TRAMP_MAX)
        return NULL;

    size_t off = kfc_jit_mem_reserve(&s_tramp_mem, KFC_TRAMP_STRIDE, 8);
    if (off == SIZE_MAX)
        return NULL;

    uint8_t *rw = s_tramp_mem.rw_base + off;
    uint8_t *rx = s_tramp_mem.rx_base + off;
    uintptr_t target = (uintptr_t)&kfc_cpu_call_from_host;

    if (!kfc_jit_mem_write_begin(&s_tramp_mem))
        return NULL;

#if defined(__aarch64__) || defined(_M_ARM64)
    /*
     * 0x00: movz w0, #(va & 0xFFFF)
     * 0x04: movk w0, #(va >> 16), lsl #16
     * 0x08: ldr  x16, [pc, #8]        ; loads 64-bit target at +0x10
     * 0x0C: br   x16                  ; tail call preserving LR (x30)
     * 0x10: .quad &kfc_cpu_call_from_host
     */
    uint32_t code[4];
    code[0] = 0x52800000u | ((xbox_va & 0xFFFFu) << 5);
    code[1] = 0x72A00000u | (((xbox_va >> 16) & 0xFFFFu) << 5);
    code[2] = 0x58000050u;
    code[3] = 0xD61F0200u;
    memcpy(rw, code, sizeof code);
    memcpy(rw + 16, &target, sizeof target);
    if (!kfc_jit_mem_write_end(&s_tramp_mem, off, 24))
        return NULL;
#elif defined(__x86_64__)
    /*
     * 0x00: mov edi, imm32 (BF xx xx xx xx)
     * 0x05: mov rax, imm64 (48 B8 xx..xx)
     * 0x0F: jmp rax        (FF E0)
     */
    rw[0] = 0xBFu;
    memcpy(rw + 1, &xbox_va, 4);
    rw[5] = 0x48u; rw[6] = 0xB8u;
    memcpy(rw + 7, &target, 8);
    rw[15] = 0xFFu; rw[16] = 0xE0u;
    if (!kfc_jit_mem_write_end(&s_tramp_mem, off, 17))
        return NULL;
#else
#error "Unsupported host architecture for kfc_cpu trampoline"
#endif

    kfc_guest_fn_t fn;
    memcpy(&fn, &rx, sizeof fn);
    s_tramps[s_tramp_count].va = xbox_va;
    s_tramps[s_tramp_count].fn = fn;
    s_tramp_count++;
    return fn;
}

kfc_guest_fn_t kfc_cpu_lookup(uint32_t xbox_va)
{
    if (!s_inited)
        return NULL;
    if (xbox_va == 0 || xbox_va >= 0xFE000000u)
        return NULL;
    if (g_xbox_code_lo && g_xbox_code_hi &&
        (xbox_va < g_xbox_code_lo || xbox_va >= g_xbox_code_hi))
        return NULL;

    pthread_mutex_lock(&s_tramp_lock);
    for (int i = 0; i < s_tramp_count; i++) {
        if (s_tramps[i].va == xbox_va) {
            kfc_guest_fn_t fn = s_tramps[i].fn;
            pthread_mutex_unlock(&s_tramp_lock);
            return fn;
        }
    }
    kfc_guest_fn_t fn = emit_trampoline_locked(xbox_va);
    pthread_mutex_unlock(&s_tramp_lock);
    return fn;
}

/* =========================================================================
 * Lifecycle & Execution Entry Points
 * ========================================================================= */

int kfc_cpu_init(void)
{
    if (s_inited)
        return 1;

    const char *mode_env = getenv("RECOMP_CPU_MODE");
#if defined(__aarch64__) || defined(_M_ARM64)
    if (mode_env && strcmp(mode_env, "interp") == 0)
        s_mode = KFC_CPU_MODE_INTERP;
    else
        s_mode = KFC_CPU_MODE_JIT;
#else
    (void)mode_env;
    s_mode = KFC_CPU_MODE_INTERP;
#endif

    if (!kfc_jit_mem_alloc(&s_tramp_mem, KFC_TRAMP_MEM_SZ)) {
        fprintf(stderr, "[KFC-CPU] FATAL: failed to allocate trampoline JIT memory\n");
        return 0;
    }
    __atomic_store_n(&s_tramp_rx_lo, (uintptr_t)s_tramp_mem.rx_base, __ATOMIC_RELEASE);
    __atomic_store_n(&s_tramp_rx_hi, (uintptr_t)s_tramp_mem.rx_base + s_tramp_mem.capacity, __ATOMIC_RELEASE);

    s_tramp_count = 0;
    s_entry_va = 0;
    int verified_kfc = 0;
#ifdef KFC_CPU_STANDALONE
    if (g_xbox_mem_offset && !s_test_mmio_rd && !s_test_thunk)
        parse_loaded_xbe(&s_entry_va, &verified_kfc);
#else
    if (g_xbox_mem_offset)
        parse_loaded_xbe(&s_entry_va, &verified_kfc);
#endif
    kfc_hooks_init(verified_kfc);

    if (s_mode == KFC_CPU_MODE_JIT && g_xbox_code_hi > g_xbox_code_lo) {
        if (!kfc_jit_init(g_xbox_code_lo, g_xbox_code_hi)) {
            fprintf(stderr, "[KFC-CPU] WARNING: ARM64 JIT init failed; falling back to interpreter\n");
            s_mode = KFC_CPU_MODE_INTERP;
        }
    }

    s_inited = 1;
    fprintf(stderr, "[KFC-CPU] initialized (mode=%s, dual_map=%d)\n",
            s_mode == KFC_CPU_MODE_JIT ? "jit" : "interp",
            s_tramp_mem.dual_mapped);
    return 1;
}

void kfc_cpu_shutdown(void)
{
    if (!s_inited)
        return;
    if (s_mode == KFC_CPU_MODE_JIT) {
        kfc_jit_dump_stats();
        kfc_jit_shutdown();
    }
    __atomic_store_n(&s_tramp_rx_hi, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_tramp_rx_lo, 0u, __ATOMIC_RELEASE);
    kfc_jit_mem_free(&s_tramp_mem);
    s_tramp_count = 0;
    s_inited = 0;
}

int kfc_cpu_is_trampoline_pc(uintptr_t pc, uint32_t *out_off)
{
    uintptr_t lo = __atomic_load_n(&s_tramp_rx_lo, __ATOMIC_ACQUIRE);
    uintptr_t hi = __atomic_load_n(&s_tramp_rx_hi, __ATOMIC_ACQUIRE);
    if (lo && hi > lo && pc >= lo && pc < hi) {
        if (out_off) *out_off = (uint32_t)(pc - lo);
        return 1;
    }
    return 0;
}

KfcCpuMode kfc_cpu_mode(void)
{
    return s_mode;
}

static _Thread_local uint32_t t_last_exit_reason;
static _Thread_local uint32_t t_last_fault_va;
static _Thread_local uint32_t t_last_eip;

uint32_t kfc_cpu_last_exit(uint32_t *fault_va, uint32_t *eip)
{
    if (fault_va) *fault_va = t_last_fault_va;
    if (eip)      *eip      = t_last_eip;
    return t_last_exit_reason;
}

void kfc_cpu_call_from_host(uint32_t entry_va)
{
    uint32_t depth = ++t_call_depth;
    uint32_t sentinel = KFC_CPU_RET_SENTINEL_BASE | (depth & 0xFFFFu);

    /* Replace caller's dummy return address at [g_esp] with our unique
     * nesting sentinel so RET / RET imm16 returns to this exact host frame. */
    guest_wr32(g_esp, sentinel);

    KfcCpuCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    kfc_cpu_sync_from_tls(&ctx);
    ctx.eip          = entry_va;
    ctx.ret_sentinel = sentinel;
    ctx.fp_tag       = 0xFFFFu;
    if (ctx.fp_cw == 0)
        ctx.fp_cw = 0x037Fu;
    if (ctx.mxcsr == 0)
        ctx.mxcsr = 0x1F80u;
#ifndef KFC_CPU_STANDALONE
    ctx.preempt_ptr = &g_xbox_guest_cpu_preempt;
#endif

    if (s_mode == KFC_CPU_MODE_JIT)
        kfc_jit_run(&ctx);
    else
        kfc_x86_interp_run(&ctx);

    t_last_exit_reason = ctx.exit_reason;
    t_last_fault_va    = ctx.fault_va;
    t_last_eip         = ctx.eip;
    if (ctx.exit_reason != 1) {
        fprintf(stderr, "[KFC-CPU] abnormal exit entry=0x%08X reason=%u fault_va=0x%08X eip=0x%08X "
                        "esp=0x%08X insns=%llu\n",
                entry_va, ctx.exit_reason, ctx.fault_va, ctx.eip, ctx.gpr[X86_ESP],
                (unsigned long long)ctx.insn_count);
    }

    kfc_cpu_sync_to_tls(&ctx);
    --t_call_depth;
}

void kfc_cpu_run_function(uint32_t entry_va)
{
    g_esp -= 4u;
    kfc_cpu_call_from_host(entry_va);
}

void kfc_cpu_run_entry(void)
{
    if (!s_entry_va) {
        fprintf(stderr, "[KFC-CPU] ERROR: XBE entry point not resolved\n");
        return;
    }
    fprintf(stderr, "[KFC-CPU] entering guest XBE at 0x%08X (esp=0x%08X fs=0x%08X)\n",
            s_entry_va, g_esp, g_fs_base);
    fflush(stderr);
    kfc_cpu_run_function(s_entry_va);
}

void kfc_cpu_set_test_env(uint8_t *ram_base, uint32_t code_lo, uint32_t code_hi,
                          kfc_mmio_rd_fn mmio_rd, kfc_mmio_wr_fn mmio_wr,
                          kfc_thunk_fn thunk_cb)
{
    g_xbox_mem_offset = (ptrdiff_t)(uintptr_t)ram_base;
    g_xbox_code_lo    = code_lo;
    g_xbox_code_hi    = code_hi;
#ifdef KFC_CPU_STANDALONE
    s_test_mmio_rd    = mmio_rd;
    s_test_mmio_wr    = mmio_wr;
    s_test_thunk      = thunk_cb;
#else
    (void)mmio_rd; (void)mmio_wr; (void)thunk_cb;
#endif
}
