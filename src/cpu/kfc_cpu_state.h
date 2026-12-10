/*
 * kfc_cpu_state.h -- Per-thread x86-32 register state bridging xboxrecomp's
 * RECOMP_TLS register variables and the dynamic CPU interpreter / ARM64 JIT.
 */
#ifndef KFC_CPU_STATE_H
#define KFC_CPU_STATE_H

#include <stdint.h>
#include <stddef.h>

#if defined(_MSC_VER)
#define KFC_TLS __declspec(thread)
#elif defined(__GNUC__) || defined(__clang__)
#define KFC_TLS __thread
#else
#define KFC_TLS _Thread_local
#endif

/* Exact binary layout matching xbox_memory_layout.h RecompMmx / RecompXmm. */
typedef union KfcMmx {
    uint64_t u64;
    int64_t  s64;
    uint32_t u32[2];
    int32_t  s32[2];
    uint16_t u16[4];
    int16_t  s16[4];
    uint8_t  u8[8];
    int8_t   s8[8];
    float    f32[2];
} KfcMmx;

typedef union KfcXmm {
    float    f[4];
    double   d[2];
    uint32_t u32[4];
    int32_t  s32[4];
    uint64_t u64[2];
    uint16_t u16[8];
    uint8_t  u8[16];
} KfcXmm;

/* x86 GPR indices matching ModRM encoding. */
enum {
    X86_EAX = 0,
    X86_ECX = 1,
    X86_EDX = 2,
    X86_EBX = 3,
    X86_ESP = 4,
    X86_EBP = 5,
    X86_ESI = 6,
    X86_EDI = 7,
};

/* EFLAGS bit positions */
enum {
    X86_CF = 1u << 0,
    X86_PF = 1u << 2,
    X86_AF = 1u << 4,
    X86_ZF = 1u << 6,
    X86_SF = 1u << 7,
    X86_IF = 1u << 9,
    X86_DF = 1u << 10,
    X86_OF = 1u << 11,
};

/* Runtime-owned TLS registers (defined in xbox_memory_layout.c, or provided
 * by standalone unit tests). */
extern ptrdiff_t g_xbox_mem_offset;
extern uint32_t  g_xbox_code_lo;
extern uint32_t  g_xbox_code_hi;

extern KFC_TLS uint32_t g_eax, g_ecx, g_edx, g_esp;
extern KFC_TLS uint32_t g_ebx, g_esi, g_edi, g_ebp, g_seh_ebp;
extern KFC_TLS uint32_t g_fs_base;
extern KFC_TLS double   g_fp_stack[8];
extern KFC_TLS int      g_fp_top;
extern KFC_TLS uint16_t g_fp_control_word;
extern KFC_TLS uint16_t g_fp_cc;
extern KFC_TLS int      g_fp_cmp;
extern KFC_TLS uint32_t g_mxcsr;
extern KFC_TLS int      g_df;
extern KFC_TLS uint32_t g_eflags;
extern KFC_TLS KfcMmx   g_mm0, g_mm1, g_mm2, g_mm3, g_mm4, g_mm5, g_mm6, g_mm7;
extern KFC_TLS KfcXmm   g_xmm0, g_xmm1, g_xmm2, g_xmm3, g_xmm4, g_xmm5, g_xmm6, g_xmm7;

/* Compact per-thread execution context used inside the interpreter and JIT.
 * Offsets are stable so the ARM64 JIT can address fields directly via X28. */
typedef struct KfcCpuCtx {
    uint32_t gpr[8];       /* 0x00: EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI */
    uint32_t eip;          /* 0x20: current guest instruction pointer */
    uint32_t eflags;       /* 0x24: CF, PF, AF, ZF, SF, DF, OF, IF */
    uint32_t fs_base;      /* 0x28: linear base of FS segment (TIB) */
    uint32_t mxcsr;        /* 0x2C: SSE control/status register */
    uint16_t fp_cw;        /* 0x30: x87 control word */
    uint16_t fp_sw;        /* 0x32: x87 status word (C0-C3 + TOP in bits 13:11) */
    int32_t  fp_top;       /* 0x34: x87 stack top index (0..7) */
    uint32_t fp_tag;       /* 0x38: x87 tag word (2 bits/reg; 3 = empty) */
    uint32_t ret_sentinel; /* 0x3C: return address that exits current host call */
    double   fp_st[8];     /* 0x40: x87 physical register file (64 bytes) */
    KfcMmx   mm[8];        /* 0x80: MMX registers (64 bytes) */
    KfcXmm   xmm[8];       /* 0xC0: SSE1 XMM0..XMM7 (128 bytes) */
    uint64_t insn_count;   /* 0x140: instructions executed (diagnostics) */
    uint32_t exit_reason;  /* 0x148: 0=running, 1=returned, 2=fault, 3=unimpl */
    uint32_t fault_va;     /* 0x14C: VA associated with exit_reason */
    const volatile int *preempt_ptr; /* 0x150: &g_xbox_guest_cpu_preempt (or NULL) */
} KfcCpuCtx;

_Static_assert(offsetof(KfcCpuCtx, gpr)         == 0x00, "KfcCpuCtx.gpr offset");
_Static_assert(offsetof(KfcCpuCtx, eip)         == 0x20, "KfcCpuCtx.eip offset");
_Static_assert(offsetof(KfcCpuCtx, eflags)      == 0x24, "KfcCpuCtx.eflags offset");
_Static_assert(offsetof(KfcCpuCtx, fs_base)     == 0x28, "KfcCpuCtx.fs_base offset");
_Static_assert(offsetof(KfcCpuCtx, mxcsr)       == 0x2C, "KfcCpuCtx.mxcsr offset");
_Static_assert(offsetof(KfcCpuCtx, fp_cw)       == 0x30, "KfcCpuCtx.fp_cw offset");
_Static_assert(offsetof(KfcCpuCtx, fp_sw)       == 0x32, "KfcCpuCtx.fp_sw offset");
_Static_assert(offsetof(KfcCpuCtx, fp_top)      == 0x34, "KfcCpuCtx.fp_top offset");
_Static_assert(offsetof(KfcCpuCtx, fp_st)       == 0x40, "KfcCpuCtx.fp_st offset");
_Static_assert(offsetof(KfcCpuCtx, mm)          == 0x80, "KfcCpuCtx.mm offset");
_Static_assert(offsetof(KfcCpuCtx, xmm)         == 0xC0, "KfcCpuCtx.xmm offset");
_Static_assert(offsetof(KfcCpuCtx, exit_reason) == 0x148, "KfcCpuCtx.exit_reason offset");
_Static_assert(offsetof(KfcCpuCtx, preempt_ptr) == 0x150, "KfcCpuCtx.preempt_ptr offset");

/* Sync between xboxrecomp's RECOMP_TLS globals and KfcCpuCtx. */
static inline void kfc_cpu_sync_from_tls(KfcCpuCtx *ctx)
{
    ctx->gpr[X86_EAX] = g_eax;
    ctx->gpr[X86_ECX] = g_ecx;
    ctx->gpr[X86_EDX] = g_edx;
    ctx->gpr[X86_EBX] = g_ebx;
    ctx->gpr[X86_ESP] = g_esp;
    ctx->gpr[X86_EBP] = g_ebp;
    ctx->gpr[X86_ESI] = g_esi;
    ctx->gpr[X86_EDI] = g_edi;
    ctx->fs_base      = g_fs_base;
    ctx->mxcsr        = g_mxcsr;
    ctx->fp_cw        = g_fp_control_word;
    ctx->fp_top       = g_fp_top & 7;
    ctx->fp_sw        = (uint16_t)((g_fp_cc & 0x4700u) | ((uint32_t)(ctx->fp_top & 7) << 11));
    ctx->eflags       = (g_eflags & ~X86_DF) | (g_df ? X86_DF : 0u) | 0x00000202u;
    for (int i = 0; i < 8; i++)
        ctx->fp_st[i] = g_fp_stack[i];
    ctx->mm[0] = g_mm0; ctx->mm[1] = g_mm1; ctx->mm[2] = g_mm2; ctx->mm[3] = g_mm3;
    ctx->mm[4] = g_mm4; ctx->mm[5] = g_mm5; ctx->mm[6] = g_mm6; ctx->mm[7] = g_mm7;
    ctx->xmm[0] = g_xmm0; ctx->xmm[1] = g_xmm1; ctx->xmm[2] = g_xmm2; ctx->xmm[3] = g_xmm3;
    ctx->xmm[4] = g_xmm4; ctx->xmm[5] = g_xmm5; ctx->xmm[6] = g_xmm6; ctx->xmm[7] = g_xmm7;
}

static inline void kfc_cpu_sync_to_tls(const KfcCpuCtx *ctx)
{
    g_eax             = ctx->gpr[X86_EAX];
    g_ecx             = ctx->gpr[X86_ECX];
    g_edx             = ctx->gpr[X86_EDX];
    g_ebx             = ctx->gpr[X86_EBX];
    g_esp             = ctx->gpr[X86_ESP];
    g_ebp             = ctx->gpr[X86_EBP];
    g_seh_ebp         = ctx->gpr[X86_EBP];
    g_esi             = ctx->gpr[X86_ESI];
    g_edi             = ctx->gpr[X86_EDI];
    g_fs_base         = ctx->fs_base;
    g_mxcsr           = ctx->mxcsr;
    g_fp_control_word = ctx->fp_cw;
    g_fp_top          = ctx->fp_top & 7;
    g_fp_cc           = (uint16_t)(ctx->fp_sw & 0x4700u);
    g_df              = (ctx->eflags & X86_DF) ? 1 : 0;
    g_eflags          = ctx->eflags;
    for (int i = 0; i < 8; i++)
        g_fp_stack[i] = ctx->fp_st[i];
    g_mm0 = ctx->mm[0]; g_mm1 = ctx->mm[1]; g_mm2 = ctx->mm[2]; g_mm3 = ctx->mm[3];
    g_mm4 = ctx->mm[4]; g_mm5 = ctx->mm[5]; g_mm6 = ctx->mm[6]; g_mm7 = ctx->mm[7];
    g_xmm0 = ctx->xmm[0]; g_xmm1 = ctx->xmm[1]; g_xmm2 = ctx->xmm[2]; g_xmm3 = ctx->xmm[3];
    g_xmm4 = ctx->xmm[4]; g_xmm5 = ctx->xmm[5]; g_xmm6 = ctx->xmm[6]; g_xmm7 = ctx->xmm[7];
}

/* Synthetic Xbox kernel thunk VA window matching XBOX_KERNEL_THUNK_TABLE_SIZE
 * (378 4-byte slots in third_party/xboxrecomp-kfc/src/kernel/kernel.h). */
#define KFC_THUNK_BASE  0xFE000000u
#define KFC_THUNK_SLOTS 378u
#define KFC_THUNK_LIMIT (KFC_THUNK_BASE + KFC_THUNK_SLOTS * 4u)

static inline int kfc_cpu_is_thunk_va(uint32_t va)
{
    return va >= KFC_THUNK_BASE && va < KFC_THUNK_LIMIT && ((va - KFC_THUNK_BASE) & 3u) == 0;
}

#endif
