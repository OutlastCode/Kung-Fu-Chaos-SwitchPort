/*
 * kfc_jit_arm64.c -- Clean-room direct x86-32 -> ARM64 basic-block JIT.
 *
 * Register allocation (ARM64 AAPCS64 callee-saved, preserved across C calls):
 *   X19      = g_xbox_mem_offset (guest RAM base)
 *   W20..W27 = EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI
 *   X28      = KfcCpuCtx *ctx
 *
 * Scratch registers:
 *   W0..W7   = operand / EA / ALU scratch
 *   X16, X17 = dispatch / indirect call scratch
 *   D0..D3 / S0..S3 / Q0..Q3 = x87 / SSE1 scratch
 */
#include "kfc_jit_arm64.h"
#include "kfc_hooks.h"
#include "kfc_jit_mem.h"
#include "kfc_x86_decode.h"
#include "kfc_x86_interp.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)

#define KFC_JIT_CODE_BYTES   (32u * 1024u * 1024u)
#define KFC_JIT_MAX_BLOCK    64
#define KFC_JIT_MAX_PATCHES  131072
#define KFC_JIT_PATCH_BUCKETS 16384 /* power of 2 */

/* ARM64 register numbers */
enum {
    R_W0  = 0,  R_W1  = 1,  R_W2  = 2,  R_W3  = 3,
    R_W4  = 4,  R_W5  = 5,  R_W6  = 6,  R_W7  = 7,
    R_W8  = 8,  R_W9  = 9,  R_W10 = 10, R_W11 = 11,
    R_X16 = 16, R_X17 = 17,
    R_MEM = 19,
    R_EAX = 20, /* W20..W27 = EAX..EDI */
    R_ESP = 24,
    R_EBP = 25,
    R_CTX = 28,
    R_FP  = 29,
    R_LR  = 30,
    R_SP  = 31,
    R_ZR  = 31,
};

static inline int x86_r(int idx) { return R_EAX + (idx & 7); }

/* ARM64 condition codes */
enum {
    A64_EQ = 0x0, A64_NE = 0x1, A64_CS = 0x2, A64_CC = 0x3,
    A64_MI = 0x4, A64_PL = 0x5, A64_VS = 0x6, A64_VC = 0x7,
    A64_HI = 0x8, A64_LS = 0x9, A64_GE = 0xA, A64_LT = 0xB,
    A64_GT = 0xC, A64_LE = 0xD, A64_AL = 0xE,
};

/* =========================================================================
 * ARM64 code emitter buffer
 * ========================================================================= */

enum {
    COLD_MMIO_RD = 1,
    COLD_MMIO_WR = 2,
    COLD_FP_FB   = 3,
};

typedef struct ColdStub {
    uint8_t  kind;
    uint8_t  dst_reg;
    uint8_t  val_reg;
    uint8_t  ea_reg;
    uint8_t  sz;
    uint8_t  xmm_loaded_pre;   /* V16..V23 loaded before this cold guard */
    uint8_t  xmm_dirty_pre;    /* V16..V23 dirty before this cold guard */
    uint8_t  xmm_loaded_post;  /* V16..V23 expected loaded at resume_idx */
    uint8_t  x87_loaded_pre;   /* D24..D31 loaded before this cold guard */
    uint8_t  x87_dirty_pre;    /* D24..D31 dirty before this cold guard */
    uint8_t  x87_top_rel_pre;  /* x87 TOP delta before this cold guard */
    uint8_t  x87_loaded_post;  /* D24..D31 expected loaded at resume_idx */
    uint8_t  x87_top_rel_post; /* x87 TOP delta expected at resume_idx */
    uint32_t branch_idx; /* word index of CBZ W7 -> patched to cold stub */
    uint32_t resume_idx; /* word index to B back to after cold stub */
    uint32_t va;         /* guest insn VA (for COLD_FP_FB) */
} ColdStub;

#define KFC_JIT_MAX_COLD          128
#define KFC_JIT_MAX_BLOCK_PATCHES 64

typedef struct PendingPatch {
    uint32_t target_va;
    size_t   branch_off;
} PendingPatch;

typedef struct EmitBuf {
    uint32_t     *words;
    uint32_t      cap;
    uint32_t      len;
    size_t        base_off; /* byte offset of words[0] inside s_jit_mem */
    int           overflow;
    ColdStub      cold[KFC_JIT_MAX_COLD];
    int           n_cold;
    PendingPatch  patches[KFC_JIT_MAX_BLOCK_PATCHES];
    int           n_patches;
    uint32_t      n_native;
    uint32_t      n_fallback;
    uint8_t       xmm_loaded;  /* bit r: XMMr cached in ARM64 V(16+r) */
    uint8_t       xmm_dirty;   /* bit r: V(16+r) modified vs ctx->xmm[r] */
    uint8_t       x87_loaded;  /* bit rel: fp_st[(T0+rel)&7] cached in D(24+rel) */
    uint8_t       x87_dirty;   /* bit rel: D(24+rel) modified vs ctx->fp_st[] */
    uint8_t       x87_top_rel; /* current fp_top relative to T0 (ctx->fp_top in RAM) */
} EmitBuf;

static inline void emit(EmitBuf *b, uint32_t w)
{
    if (b->len < b->cap)
        b->words[b->len++] = w;
    else
        b->overflow = 1;
}

static inline size_t emit_cur_off(const EmitBuf *b)
{
    return b->base_off + (size_t)b->len * 4u;
}

/* Basic integer instructions */
static void e_mov_w(EmitBuf *b, int d, int s)  { emit(b, 0x2A0003E0u | ((uint32_t)s << 16) | (uint32_t)d); }
static void e_mov_x(EmitBuf *b, int d, int s)  { emit(b, 0xAA0003E0u | ((uint32_t)s << 16) | (uint32_t)d); }
static void e_movz_w(EmitBuf *b, int d, uint16_t imm, int sh16) { emit(b, 0x52800000u | ((uint32_t)sh16 << 21) | ((uint32_t)imm << 5) | (uint32_t)d); }
static void e_movk_w(EmitBuf *b, int d, uint16_t imm, int sh16) { emit(b, 0x72800000u | ((uint32_t)sh16 << 21) | ((uint32_t)imm << 5) | (uint32_t)d); }
static void e_movz_x(EmitBuf *b, int d, uint16_t imm, int sh16) { emit(b, 0xD2800000u | ((uint32_t)sh16 << 21) | ((uint32_t)imm << 5) | (uint32_t)d); }
static void e_movk_x(EmitBuf *b, int d, uint16_t imm, int sh16) { emit(b, 0xF2800000u | ((uint32_t)sh16 << 21) | ((uint32_t)imm << 5) | (uint32_t)d); }

static void e_imm32(EmitBuf *b, int d, uint32_t v)
{
    e_movz_w(b, d, (uint16_t)(v & 0xFFFFu), 0);
    if (v >> 16)
        e_movk_w(b, d, (uint16_t)(v >> 16), 1);
}

static void e_imm64(EmitBuf *b, int d, uint64_t v)
{
    e_movz_x(b, d, (uint16_t)(v & 0xFFFFu), 0);
    if ((v >> 16) & 0xFFFFu) e_movk_x(b, d, (uint16_t)((v >> 16) & 0xFFFFu), 1);
    if ((v >> 32) & 0xFFFFu) e_movk_x(b, d, (uint16_t)((v >> 32) & 0xFFFFu), 2);
    if ((v >> 48) & 0xFFFFu) e_movk_x(b, d, (uint16_t)((v >> 48) & 0xFFFFu), 3);
}

static void e_add_w(EmitBuf *b, int d, int n, int m)   { emit(b, 0x0B000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_adds_w(EmitBuf *b, int d, int n, int m)  { emit(b, 0x2B000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_sub_w(EmitBuf *b, int d, int n, int m)   { emit(b, 0x4B000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_subs_w(EmitBuf *b, int d, int n, int m)  { emit(b, 0x6B000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_add_w_lsl(EmitBuf *b, int d, int n, int m, int sh) { emit(b, 0x0B000000u | ((uint32_t)m << 16) | ((uint32_t)(sh & 31) << 10) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_add_x(EmitBuf *b, int d, int n, int m)   { emit(b, 0x8B000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_add_w_imm(EmitBuf *b, int d, int n, uint32_t imm12)  { emit(b, 0x11000000u | ((imm12 & 0xFFFu) << 10) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_adds_w_imm(EmitBuf *b, int d, int n, uint32_t imm12) { emit(b, 0x31000000u | ((imm12 & 0xFFFu) << 10) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_sub_w_imm(EmitBuf *b, int d, int n, uint32_t imm12)  { emit(b, 0x51000000u | ((imm12 & 0xFFFu) << 10) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_subs_w_imm(EmitBuf *b, int d, int n, uint32_t imm12) { emit(b, 0x71000000u | ((imm12 & 0xFFFu) << 10) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_add_x_imm(EmitBuf *b, int d, int n, uint32_t imm12)  { emit(b, 0x91000000u | ((imm12 & 0xFFFu) << 10) | ((uint32_t)n << 5) | (uint32_t)d); }

static void e_and_w(EmitBuf *b, int d, int n, int m)   { emit(b, 0x0A000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_bic_w(EmitBuf *b, int d, int n, int m)   { emit(b, 0x0A200000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_ands_w(EmitBuf *b, int d, int n, int m)  { emit(b, 0x6A000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_orr_w(EmitBuf *b, int d, int n, int m)   { emit(b, 0x2A000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_eor_w(EmitBuf *b, int d, int n, int m)   { emit(b, 0x4A000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_eor_w_lsr(EmitBuf *b, int d, int n, int m, int sh) { emit(b, 0x4A400000u | ((uint32_t)m << 16) | ((uint32_t)(sh & 31) << 10) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_and_w_0fff(EmitBuf *b, int d, int n)     { emit(b, 0x12002C00u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_and_w_imm7(EmitBuf *b, int d, int n)     { emit(b, 0x12000800u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_and_w_imm1(EmitBuf *b, int d, int n)     { emit(b, 0x12000000u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_eor_w_imm1(EmitBuf *b, int d, int n)     { emit(b, 0x52000000u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_ubfx_w(EmitBuf *b, int d, int n, int lsb, int width) {
    emit(b, 0x53000000u | ((uint32_t)lsb << 16) | ((uint32_t)(lsb + width - 1) << 10) | ((uint32_t)n << 5) | (uint32_t)d);
}
static void e_add_x_lsl3(EmitBuf *b, int d, int n, int m) { emit(b, 0x8B000C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_adc_w(EmitBuf *b, int d, int n, int m)   { emit(b, 0x1A000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_sbc_w(EmitBuf *b, int d, int n, int m)   { emit(b, 0x5A000000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_mvn_w(EmitBuf *b, int d, int m)          { emit(b, 0x2A2003E0u | ((uint32_t)m << 16) | (uint32_t)d); }
static void e_cmp_w(EmitBuf *b, int n, int m)          { e_subs_w(b, R_ZR, n, m); }
static void e_cmp_w_imm(EmitBuf *b, int n, uint32_t i) { e_subs_w_imm(b, R_ZR, n, i); }
static void e_tst_w(EmitBuf *b, int n, int m)          { e_ands_w(b, R_ZR, n, m); }

/* Bitfield / shifts / mul / rev / csel */
static void e_lsl_imm(EmitBuf *b, int d, int n, int sh) {
    sh &= 31;
    if (sh == 0) { if (d != n) e_mov_w(b, d, n); return; }
    emit(b, 0x53000000u | ((uint32_t)(32 - sh) << 16) | ((uint32_t)(31 - sh) << 10) | ((uint32_t)n << 5) | (uint32_t)d);
}
static void e_lsr_imm(EmitBuf *b, int d, int n, int sh) {
    sh &= 31;
    if (sh == 0) { if (d != n) e_mov_w(b, d, n); return; }
    emit(b, 0x53007C00u | ((uint32_t)sh << 16) | ((uint32_t)n << 5) | (uint32_t)d);
}
static void e_asr_imm(EmitBuf *b, int d, int n, int sh) {
    sh &= 31;
    if (sh == 0) { if (d != n) e_mov_w(b, d, n); return; }
    emit(b, 0x13007C00u | ((uint32_t)sh << 16) | ((uint32_t)n << 5) | (uint32_t)d);
}
static void e_ror_imm(EmitBuf *b, int d, int n, int sh) {
    sh &= 31;
    if (sh == 0) { if (d != n) e_mov_w(b, d, n); return; }
    emit(b, 0x13800000u | ((uint32_t)n << 16) | ((uint32_t)sh << 10) | ((uint32_t)n << 5) | (uint32_t)d);
}
static void e_lsl_v(EmitBuf *b, int d, int n, int m) { emit(b, 0x1AC02000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_lsr_v(EmitBuf *b, int d, int n, int m) { emit(b, 0x1AC02400u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_asr_v(EmitBuf *b, int d, int n, int m) { emit(b, 0x1AC02800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_ror_v(EmitBuf *b, int d, int n, int m) { emit(b, 0x1AC02C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }

static void e_uxtb(EmitBuf *b, int d, int n)  { emit(b, 0x53001C00u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_uxth(EmitBuf *b, int d, int n)  { emit(b, 0x53003C00u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_sxtb(EmitBuf *b, int d, int n)  { emit(b, 0x13001C00u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_sxth(EmitBuf *b, int d, int n)  { emit(b, 0x13003C00u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_ubfx_hi8(EmitBuf *b, int d, int n) { emit(b, 0x53083C00u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_bfxil_lo8(EmitBuf *b, int d, int n){ emit(b, 0x33001C00u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_bfi_hi8(EmitBuf *b, int d, int n)  { emit(b, 0x33181C00u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_bfxil_lo16(EmitBuf *b, int d, int n){ emit(b, 0x33003C00u | ((uint32_t)n << 5) | (uint32_t)d); }

static void e_mul_w(EmitBuf *b, int d, int n, int m)   { emit(b, 0x1B007C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_rev_w(EmitBuf *b, int d, int n)          { emit(b, 0x5AC00800u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_csel_w(EmitBuf *b, int d, int n, int m, int cc) { emit(b, 0x1A800000u | ((uint32_t)m << 16) | ((uint32_t)cc << 12) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_cset_w(EmitBuf *b, int d, int cc)        { emit(b, 0x1A9F07E0u | ((uint32_t)(cc ^ 1) << 12) | (uint32_t)d); }

/* Load / store */
static void e_ldrh_off(EmitBuf *b, int t, int n, uint32_t off)  { emit(b, 0x79400000u | ((off >> 1) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_strh_off(EmitBuf *b, int t, int n, uint32_t off)  { emit(b, 0x79000000u | ((off >> 1) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_ldr_w_off(EmitBuf *b, int t, int n, uint32_t off) { emit(b, 0xB9400000u | ((off >> 2) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_str_w_off(EmitBuf *b, int t, int n, uint32_t off) { emit(b, 0xB9000000u | ((off >> 2) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_ldr_x_off(EmitBuf *b, int t, int n, uint32_t off) { emit(b, 0xF9400000u | ((off >> 3) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_str_x_off(EmitBuf *b, int t, int n, uint32_t off) { emit(b, 0xF9000000u | ((off >> 3) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_ldr_w_uxtw(EmitBuf *b, int t, int n, int m, int sz) {
    uint32_t op = (sz == 1) ? 0x38604800u : (sz == 2) ? 0x78604800u : 0xB8604800u;
    emit(b, op | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t);
}
static void e_str_w_uxtw(EmitBuf *b, int t, int n, int m, int sz) {
    uint32_t op = (sz == 1) ? 0x38204800u : (sz == 2) ? 0x78204800u : 0xB8204800u;
    emit(b, op | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t);
}
static void e_ldr_w_lsl2(EmitBuf *b, int t, int n, int m) { emit(b, 0xB8607800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t); }

static void e_stp_w(EmitBuf *b, int t1, int t2, int n, int off) { emit(b, 0x29000000u | (((uint32_t)(off >> 2) & 0x7Fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1); }
static void e_ldp_w(EmitBuf *b, int t1, int t2, int n, int off) { emit(b, 0x29400000u | (((uint32_t)(off >> 2) & 0x7Fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1); }
static void e_stp_x(EmitBuf *b, int t1, int t2, int n, int off) { emit(b, 0xA9000000u | (((uint32_t)(off >> 3) & 0x7Fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1); }
static void e_ldp_x(EmitBuf *b, int t1, int t2, int n, int off) { emit(b, 0xA9400000u | (((uint32_t)(off >> 3) & 0x7Fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1); }
static void e_stp_x_pre(EmitBuf *b, int t1, int t2, int n, int off)  { emit(b, 0xA9800000u | (((uint32_t)(off >> 3) & 0x7Fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1); }
static void e_ldp_x_post(EmitBuf *b, int t1, int t2, int n, int off) { emit(b, 0xA8C00000u | (((uint32_t)(off >> 3) & 0x7Fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1); }

/* Floating point / NEON */
static void e_ldr_s_uxtw(EmitBuf *b, int t, int n, int m) { emit(b, 0xBC604800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_str_s_uxtw(EmitBuf *b, int t, int n, int m) { emit(b, 0xBC204800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_ldr_d_uxtw(EmitBuf *b, int t, int n, int m) { emit(b, 0xFC604800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_str_d_uxtw(EmitBuf *b, int t, int n, int m) { emit(b, 0xFC204800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_ldr_q_uxtw(EmitBuf *b, int t, int n, int m) { emit(b, 0x3CE04800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_str_q_uxtw(EmitBuf *b, int t, int n, int m) { emit(b, 0x3CA04800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_ldr_d_lsl3(EmitBuf *b, int t, int n, int m) { emit(b, 0xFC607800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_str_d_lsl3(EmitBuf *b, int t, int n, int m) { emit(b, 0xFC207800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_ldr_s_off(EmitBuf *b, int t, int n, uint32_t off) { emit(b, 0xBD400000u | ((off >> 2) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_str_s_off(EmitBuf *b, int t, int n, uint32_t off) { emit(b, 0xBD000000u | ((off >> 2) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_ldr_d_off(EmitBuf *b, int t, int n, uint32_t off) { emit(b, 0xFD400000u | ((off >> 3) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_str_d_off(EmitBuf *b, int t, int n, uint32_t off) { emit(b, 0xFD000000u | ((off >> 3) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_ldr_q_off(EmitBuf *b, int t, int n, uint32_t off) { emit(b, 0x3DC00000u | ((off >> 4) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_str_q_off(EmitBuf *b, int t, int n, uint32_t off) { emit(b, 0x3D800000u | ((off >> 4) << 10) | ((uint32_t)n << 5) | (uint32_t)t); }
static void e_fmov_s_w(EmitBuf *b, int d, int w)      { emit(b, 0x1E270000u | ((uint32_t)w << 5) | (uint32_t)d); }
static void e_fmov_w_s(EmitBuf *b, int w, int s)      { emit(b, 0x1E260000u | ((uint32_t)s << 5) | (uint32_t)w); }
/* 64-bit NEON (MMX) vector ops */
static void e_and_8b(EmitBuf *b, int d, int n, int m) { emit(b, 0x0E201C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_bic_8b(EmitBuf *b, int d, int n, int m) { emit(b, 0x0E601C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_orr_8b(EmitBuf *b, int d, int n, int m) { emit(b, 0x0EA01C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_eor_8b(EmitBuf *b, int d, int n, int m) { emit(b, 0x2E201C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_vadd_64(EmitBuf *b, int sz, int d, int n, int m)   { emit(b, 0x0E208400u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_vsub_64(EmitBuf *b, int sz, int d, int n, int m)   { emit(b, 0x2E208400u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_sqadd_64(EmitBuf *b, int sz, int d, int n, int m)  { emit(b, 0x0E200C00u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_uqadd_64(EmitBuf *b, int sz, int d, int n, int m)  { emit(b, 0x2E200C00u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_sqsub_64(EmitBuf *b, int sz, int d, int n, int m)  { emit(b, 0x0E202C00u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_uqsub_64(EmitBuf *b, int sz, int d, int n, int m)  { emit(b, 0x2E202C00u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_urhadd_64(EmitBuf *b, int sz, int d, int n, int m) { emit(b, 0x2E201400u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_smin_4h(EmitBuf *b, int d, int n, int m)  { emit(b, 0x0E606C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_smax_4h(EmitBuf *b, int d, int n, int m)  { emit(b, 0x0E606400u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_umin_8b(EmitBuf *b, int d, int n, int m)  { emit(b, 0x2E206C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_umax_8b(EmitBuf *b, int d, int n, int m)  { emit(b, 0x2E206400u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_cmeq_64(EmitBuf *b, int sz, int d, int n, int m)   { emit(b, 0x2E208C00u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_cmgt_64(EmitBuf *b, int sz, int d, int n, int m)   { emit(b, 0x0E203400u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_vmul_4h(EmitBuf *b, int d, int n, int m)  { emit(b, 0x0E609C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_smull_4s(EmitBuf *b, int d, int n, int m) { emit(b, 0x0E60C000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_umull_4s(EmitBuf *b, int d, int n, int m) { emit(b, 0x2E60C000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_shrn_4h_16(EmitBuf *b, int d, int n)      { emit(b, 0x0F108400u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_addp_4s(EmitBuf *b, int d, int n, int m)  { emit(b, 0x4EA0BC00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_zip1_64(EmitBuf *b, int sz, int d, int n, int m)   { emit(b, 0x0E003800u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_zip2_64(EmitBuf *b, int sz, int d, int n, int m)   { emit(b, 0x0E007800u | ((uint32_t)sz << 22) | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_ins_d1_d0(EmitBuf *b, int d, int n)       { emit(b, 0x6E180400u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_sqxtn_8b(EmitBuf *b, int d, int n)        { emit(b, 0x0E214800u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_sqxtn_4h(EmitBuf *b, int d, int n)        { emit(b, 0x0E614800u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_sqxtun_8b(EmitBuf *b, int d, int n)       { emit(b, 0x2E212800u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_vshl_imm(EmitBuf *b, int base, int sh, int d, int n)  { emit(b, 0x0F005400u | ((uint32_t)(base + sh) << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_vsshr_imm(EmitBuf *b, int top, int sh, int d, int n)  { emit(b, 0x0F000400u | ((uint32_t)(top - sh) << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_vushr_imm(EmitBuf *b, int top, int sh, int d, int n)  { emit(b, 0x2F000400u | ((uint32_t)(top - sh) << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_dshl_imm(EmitBuf *b, int sh, int d, int n)            { emit(b, 0x5F005400u | ((uint32_t)(64 + sh) << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_dushr_imm(EmitBuf *b, int sh, int d, int n)           { emit(b, 0x7F000400u | ((uint32_t)(128 - sh) << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fcvt_d_s(EmitBuf *b, int d, int s)  { emit(b, 0x1E22C000u | ((uint32_t)s << 5) | (uint32_t)d); }
static void e_fcvt_s_d(EmitBuf *b, int d, int s)  { emit(b, 0x1E624000u | ((uint32_t)s << 5) | (uint32_t)d); }
static void e_scvtf_d_w(EmitBuf *b, int d, int w) { emit(b, 0x1E620000u | ((uint32_t)w << 5) | (uint32_t)d); }
static void e_fadd_d(EmitBuf *b, int d, int n, int m) { emit(b, 0x1E602800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fsub_d(EmitBuf *b, int d, int n, int m) { emit(b, 0x1E603800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fmul_d(EmitBuf *b, int d, int n, int m) { emit(b, 0x1E600800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fdiv_d(EmitBuf *b, int d, int n, int m) { emit(b, 0x1E601800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fmov_d(EmitBuf *b, int d, int n)         { emit(b, 0x1E604000u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fneg_d(EmitBuf *b, int d, int n)        { emit(b, 0x1E614000u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fabs_d(EmitBuf *b, int d, int n)        { emit(b, 0x1E60C000u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fsqrt_d(EmitBuf *b, int d, int n)       { emit(b, 0x1E61C000u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fadd_s(EmitBuf *b, int d, int n, int m) { emit(b, 0x1E202800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fsub_s(EmitBuf *b, int d, int n, int m) { emit(b, 0x1E203800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fmul_s(EmitBuf *b, int d, int n, int m) { emit(b, 0x1E200800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fdiv_s(EmitBuf *b, int d, int n, int m) { emit(b, 0x1E201800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fsqrt_s(EmitBuf *b, int d, int n)       { emit(b, 0x1E21C000u | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fadd_4s(EmitBuf *b, int d, int n, int m){ emit(b, 0x4E20D400u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fsub_4s(EmitBuf *b, int d, int n, int m){ emit(b, 0x4EA0D400u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fmul_4s(EmitBuf *b, int d, int n, int m){ emit(b, 0x6E20DC00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_fdiv_4s(EmitBuf *b, int d, int n, int m){ emit(b, 0x6E20FC00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_and_16b(EmitBuf *b, int d, int n, int m){ emit(b, 0x4E201C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_orr_16b(EmitBuf *b, int d, int n, int m){ emit(b, 0x4EA01C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_eor_16b(EmitBuf *b, int d, int n, int m){ emit(b, 0x6E201C00u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_dup_4s(EmitBuf *b, int d, int n, int lane) { emit(b, 0x4E040400u | (((uint32_t)lane & 3u) << 19) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_zip1_4s(EmitBuf *b, int d, int n, int m)   { emit(b, 0x4E803800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_zip2_4s(EmitBuf *b, int d, int n, int m)   { emit(b, 0x4E807800u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_ins_s(EmitBuf *b, int d, int dl, int n, int sl) {
    emit(b, 0x6E040400u | (((uint32_t)dl & 3u) << 19) | (((uint32_t)sl & 3u) << 13) | ((uint32_t)n << 5) | (uint32_t)d);
}
static void e_ins_d(EmitBuf *b, int d, int dl, int n, int sl) {
    emit(b, 0x6E080400u | (((uint32_t)dl & 1u) << 20) | (((uint32_t)sl & 1u) << 14) | ((uint32_t)n << 5) | (uint32_t)d);
}
static void e_fmov_d_xzr(EmitBuf *b, int d)           { emit(b, 0x9E6703E0u | (uint32_t)d); }
static void e_fmov_d_one(EmitBuf *b, int d)           { emit(b, 0x1E6E1000u | (uint32_t)d); }
static void e_fcmp_d(EmitBuf *b, int n, int m)        { emit(b, 0x1E602000u | ((uint32_t)m << 16) | ((uint32_t)n << 5)); }
static void e_fcmp_s(EmitBuf *b, int n, int m)        { emit(b, 0x1E202000u | ((uint32_t)m << 16) | ((uint32_t)n << 5)); }
static void e_orr_w_lsl(EmitBuf *b, int d, int n, int m, int sh) { emit(b, 0x2A000000u | ((uint32_t)m << 16) | ((uint32_t)(sh & 31) << 10) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_add_x_lsr32(EmitBuf *b, int d, int n, int m)       { emit(b, 0x8B408000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_orr_x_lsl32(EmitBuf *b, int d, int n, int m)       { emit(b, 0xAA008000u | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d); }
static void e_mrs_nzcv(EmitBuf *b, int t)                        { emit(b, 0xD53B4200u | (uint32_t)t); }
static void e_msr_nzcv(EmitBuf *b, int t)                        { emit(b, 0xD51B4200u | (uint32_t)t); }

/* Branches */
static uint32_t enc_b(int32_t byte_delta) {
    return 0x14000000u | (((uint32_t)(byte_delta >> 2)) & 0x03FFFFFFu);
}
static uint32_t enc_bl(int32_t byte_delta) {
    return 0x94000000u | (((uint32_t)(byte_delta >> 2)) & 0x03FFFFFFu);
}
static uint32_t enc_bcond(int cc, int32_t byte_delta) {
    return 0x54000000u | ((((uint32_t)(byte_delta >> 2)) & 0x7FFFFu) << 5) | (uint32_t)(cc & 0xF);
}
static uint32_t enc_cbz_w(int r, int32_t byte_delta) {
    return 0x34000000u | ((((uint32_t)(byte_delta >> 2)) & 0x7FFFFu) << 5) | (uint32_t)r;
}
static uint32_t enc_tbz_w(int r, int bit, int32_t byte_delta) {
    return 0x36000000u | ((uint32_t)(bit & 31) << 19) | ((((uint32_t)(byte_delta >> 2)) & 0x3FFFu) << 5) | (uint32_t)r;
}
static uint32_t enc_tbnz_w(int r, int bit, int32_t byte_delta) {
    return 0x37000000u | ((uint32_t)(bit & 31) << 19) | ((((uint32_t)(byte_delta >> 2)) & 0x3FFFu) << 5) | (uint32_t)r;
}
static void e_b_to(EmitBuf *b, size_t target_off) {
    int32_t delta = (int32_t)((ptrdiff_t)target_off - (ptrdiff_t)emit_cur_off(b));
    emit(b, enc_b(delta));
}
static void e_bl_to(EmitBuf *b, size_t target_off) {
    int32_t delta = (int32_t)((ptrdiff_t)target_off - (ptrdiff_t)emit_cur_off(b));
    emit(b, enc_bl(delta));
}
static void e_bcond_rel(EmitBuf *b, int cc, int32_t byte_delta) { emit(b, enc_bcond(cc, byte_delta)); }
static void e_cbz_w(EmitBuf *b, int r, int32_t byte_delta)      { emit(b, enc_cbz_w(r, byte_delta)); }
static void e_cbnz_w(EmitBuf *b, int r, int32_t byte_delta)     { emit(b, 0x35000000u | ((((uint32_t)(byte_delta >> 2)) & 0x7FFFFu) << 5) | (uint32_t)r); }
static void e_cbz_x(EmitBuf *b, int r, int32_t byte_delta)      { emit(b, 0xB4000000u | ((((uint32_t)(byte_delta >> 2)) & 0x7FFFFu) << 5) | (uint32_t)r); }
static void e_br(EmitBuf *b, int r)  { emit(b, 0xD61F0000u | ((uint32_t)r << 5)); }
static void e_blr(EmitBuf *b, int r) { emit(b, 0xD63F0000u | ((uint32_t)r << 5)); }
static void e_ret(EmitBuf *b)        { emit(b, 0xD65F03C0u); }

/* =========================================================================
 * Global JIT state & backpatch table
 * ========================================================================= */

typedef uint32_t (*jit_enter_fn_t)(KfcCpuCtx *ctx, uintptr_t mem_base, const void *block_rx);

typedef struct PatchNode {
    uint32_t target_va;
    uint32_t branch_off; /* byte offset of `B` instruction to patch */
    int32_t  next;       /* next index in hash bucket, or -1 */
} PatchNode;

static KfcJitMem       s_jit_mem;
static pthread_mutex_t s_jit_lock = PTHREAD_MUTEX_INITIALIZER;
static int             s_jit_ready;
static uint32_t        s_code_lo;
static uint32_t        s_code_hi;
static uint32_t        s_code_span;
static uint32_t       *s_va_table; /* s_code_span entries: non-zero byte offset into rx_base */
/* 32 KiB L1/L2-resident atomic indirect-branch cache: low32=va, high32=rx_off */
static uint64_t        s_fast_cache[4096] __attribute__((aligned(64)));

static jit_enter_fn_t  s_enter_fn;
static size_t          s_exit_off;
static size_t          s_dispatch_off;
static size_t          s_fallback_off;
static size_t          s_mmio_rd_off;
static size_t          s_mmio_wr_off;
static size_t          s_eflags_sub_off;
static size_t          s_eflags_add_off;
static size_t          s_eflags_logic_off;
static size_t          s_eflags_incdec_off;

static PatchNode      *s_patches;
static int32_t        *s_patch_heads;
static uint32_t        s_patch_used;

/* Lock-free append-only committed JIT range table for Switch PC sampling.
 * Strictly monotonic by rx_start -> O(log N) wait-free binary search! */
#define KFC_JIT_MAX_RANGES 131072u
#define KFC_JIT_STUB_TAG   0xFFFF0000u

typedef struct KfcJitRange {
    uint32_t rx_start;
    uint32_t rx_end;
    uint32_t guest_va; /* guest entry VA, or KFC_JIT_STUB_TAG | stub_id */
} KfcJitRange;

static KfcJitRange    *s_ranges;
static uint32_t        s_range_count;
static uintptr_t       s_jit_rx_lo;
static uintptr_t       s_jit_rx_hi;

static void publish_jit_range_locked(uint32_t rx_start, uint32_t rx_end, uint32_t guest_va)
{
    if (!s_ranges || rx_end <= rx_start)
        return;
    uint32_t idx = s_range_count;
    if (idx >= KFC_JIT_MAX_RANGES)
        return;
    s_ranges[idx].rx_start = rx_start;
    s_ranges[idx].rx_end   = rx_end;
    s_ranges[idx].guest_va = guest_va;
    __atomic_store_n(&s_range_count, idx + 1u, __ATOMIC_RELEASE);
}

static uint64_t        s_stat_blocks;
static uint64_t        s_stat_insns_native;
static uint64_t        s_stat_insns_fallback;
static uint64_t        s_stat_patches;
static int             s_prof_on;
static uint64_t        s_prof_fb_counts[512]; /* [map*256 + op] */
static uint64_t        s_prof_fb_total;
static uint64_t        s_prof_enters;
static uint64_t        s_prof_thunks;
static uint64_t        s_prof_preempts;
static uint32_t        s_prof_va[64];
static uint64_t        s_prof_va_cnt[64];

/* =========================================================================
 * C helpers called from JIT stubs
 * ========================================================================= */

/* 3-way fallback outcome for emitted ARM64 stubs:
 *   0 = STOP     (ctx->exit_reason != 0 -> exit via s_exit_off)
 *   1 = CONTINUE (normal sequential step: ctx->eip == insn_va + insn.len)
 *   2 = DISPATCH (control transfer / hook redirected ctx->eip, still running) */
enum {
    FB_STOP     = 0u,
    FB_CONTINUE = 1u,
    FB_DISPATCH = 2u,
};

static uint32_t kfc_jit_fallback_c(KfcCpuCtx *ctx, uint32_t insn_va)
{
    ctx->eip = insn_va;
    if (kfc_hooks_is_hooked_va(insn_va)) {
        if (kfc_hooks_before_insn(ctx))
            return (ctx->exit_reason != 0) ? FB_STOP : FB_DISPATCH;
    }
    const uint8_t *p = (const uint8_t *)(uintptr_t)g_xbox_mem_offset + insn_va;
    KfcX86Insn insn;
    if (kfc_x86_decode(p, 15, insn_va, &insn) <= 0) {
        ctx->exit_reason = 2;
        ctx->fault_va = insn_va;
        return FB_STOP;
    }
    if (s_prof_on) {
        s_prof_fb_counts[((uint32_t)insn.map << 8) | insn.opcode]++;
        uint32_t slot = (insn_va ^ (insn_va >> 6)) & 63u;
        if (s_prof_va[slot] == insn_va || s_prof_va_cnt[slot] == 0) {
            s_prof_va[slot] = insn_va;
            s_prof_va_cnt[slot]++;
        } else if (--s_prof_va_cnt[slot] == 0) {
            s_prof_va[slot] = insn_va;
            s_prof_va_cnt[slot] = 1;
        }
        if ((++s_prof_fb_total % 5000000ULL) == 0)
            kfc_jit_dump_stats();
    }
    int ok = kfc_x86_interp_step(ctx, &insn);
    if (!ok || ctx->exit_reason != 0)
        return FB_STOP;
    return (ctx->eip == insn_va + insn.len) ? FB_CONTINUE : FB_DISPATCH;
}

static uint32_t kfc_jit_mmio_rd_c(uint32_t va, int sz)
{
    if (va < 0xFD000000u) {
        uint32_t v = 0;
        memcpy(&v, (const uint8_t *)(uintptr_t)g_xbox_mem_offset + va, (size_t)sz);
        return v;
    }
    return kfc_cpu_mmio_read(va, sz);
}

static void kfc_jit_mmio_wr_c(uint32_t va, uint32_t val, int sz)
{
    if (va < 0xFD000000u) {
        memcpy((uint8_t *)(uintptr_t)g_xbox_mem_offset + va, &val, (size_t)sz);
        return;
    }
    kfc_cpu_mmio_write(va, val, sz);
}

/* =========================================================================
 * Shared JIT runtime stubs (emitted once at init)
 * ========================================================================= */

/* Leaf ARM64 stub: materializes x86 EFLAGS (CF, PF, AF, ZF, SF, OF) from
 * hardware NZCV + W4[7:0] (PF/AF) + W17 (a^b for ADD/SUB/CMP, old for INC/DEC)
 * into [X28, #0x24], preserving W0..W5, W20..W27, NZCV.
 * mode: 0=SUB (C=!CF), 1=ADD (C=CF), 2=LOGIC (CF=0,OF=0,AF=0), 3=INCDEC (preserve CF) */
static void emit_eflags_leaf(EmitBuf *b, int mode)
{
    e_mrs_nzcv(b, R_W6);
    e_eor_w_lsr(b, R_W7, R_W4, R_W4, 4);
    e_eor_w_lsr(b, R_W7, R_W7, R_W7, 2);
    e_eor_w_lsr(b, R_W7, R_W7, R_W7, 1);
    e_mvn_w(b, R_W7, R_W7);
    e_and_w_imm1(b, R_W7, R_W7);
    e_lsl_imm(b, R_W7, R_W7, 2); /* bit 2 = PF */
    e_ubfx_w(b, R_X16, R_W6, 30, 2);
    e_orr_w_lsl(b, R_W7, R_W7, R_X16, 6); /* SF(7):ZF(6) */
    if (mode != 2) {
        e_eor_w(b, R_X16, R_W4, R_X17);
        e_ubfx_w(b, R_X16, R_X16, 4, 1);
        e_orr_w_lsl(b, R_W7, R_W7, R_X16, 4);  /* AF(4) */
        e_ubfx_w(b, R_X16, R_W6, 28, 1);
        e_orr_w_lsl(b, R_W7, R_W7, R_X16, 11); /* OF(11) */
    }
    if (mode == 0 || mode == 1) {
        e_ubfx_w(b, R_X16, R_W6, 29, 1);
        if (mode == 0)
            e_eor_w_imm1(b, R_X16, R_X16); /* SUB borrow = !C */
        e_orr_w(b, R_W7, R_W7, R_X16);     /* CF(0) */
    }
    e_ldr_w_off(b, R_X16, R_CTX, 0x24u);
    e_movz_w(b, R_X17, (mode == 3) ? 0x08F4u : 0x08F5u, 0);
    e_bic_w(b, R_X16, R_X16, R_X17);
    e_orr_w(b, R_X16, R_X16, R_W7);
    e_str_w_off(b, R_X16, R_CTX, 0x24u);
    e_ret(b);
}

static int emit_runtime_stubs(void)
{
    uint32_t tmp[512];
    size_t stub_off = kfc_jit_mem_reserve(&s_jit_mem, sizeof tmp, 16);
    if (stub_off == SIZE_MAX)
        return 0;

    EmitBuf b = {tmp, 512, 0, stub_off, 0, {{0}}, 0};

    /* 1. Enter stub: uint32_t enter(KfcCpuCtx *ctx, uintptr_t mem_base, void *block_rx) */
    size_t enter_off = emit_cur_off(&b);
    e_stp_x_pre(&b, R_FP, R_LR, R_SP, -96);
    e_stp_x(&b, 19, 20, R_SP, 16);
    e_stp_x(&b, 21, 22, R_SP, 32);
    e_stp_x(&b, 23, 24, R_SP, 48);
    e_stp_x(&b, 25, 26, R_SP, 64);
    e_stp_x(&b, 27, 28, R_SP, 80);
    e_mov_x(&b, R_CTX, 0);
    e_mov_x(&b, R_MEM, 1);
    e_ldp_w(&b, 20, 21, R_CTX, 0);
    e_ldp_w(&b, 22, 23, R_CTX, 8);
    e_ldp_w(&b, 24, 25, R_CTX, 16);
    e_ldp_w(&b, 26, 27, R_CTX, 24);
    e_br(&b, 2);

    /* 2. Exit stub: stores W20..W27 back to ctx, restores callee-saved, returns W0 */
    s_exit_off = emit_cur_off(&b);
    e_stp_w(&b, 20, 21, R_CTX, 0);
    e_stp_w(&b, 22, 23, R_CTX, 8);
    e_stp_w(&b, 24, 25, R_CTX, 16);
    e_stp_w(&b, 26, 27, R_CTX, 24);
    e_ldp_x(&b, 19, 20, R_SP, 16);
    e_ldp_x(&b, 21, 22, R_SP, 32);
    e_ldp_x(&b, 23, 24, R_SP, 48);
    e_ldp_x(&b, 25, 26, R_SP, 64);
    e_ldp_x(&b, 27, 28, R_SP, 80);
    e_ldp_x_post(&b, R_FP, R_LR, R_SP, 96);
    e_ret(&b);

    /* 3. Indirect dispatch stub: W0 = target guest VA -> 32 KiB L1/L2 fast cache,
     * falling back to s_va_table on miss (eliminates DTLB thrashing on RET/vcalls). */
    s_dispatch_off = emit_cur_off(&b);
    e_eor_w_lsr(&b, R_W1, R_W0, R_W0, 12);
    e_and_w_0fff(&b, R_W1, R_W1);
    uint32_t ldr_fc_idx = b.len;
    emit(&b, 0); /* LDR X16, lit_fast_cache */
    e_add_x_lsl3(&b, R_X16, R_X16, R_W1);
    e_ldr_x_off(&b, R_W2, R_X16, 0); /* atomic 64-bit load: lo32=va, hi32=rx_off */
    e_cmp_w(&b, R_W2, R_W0);
    uint32_t bne_miss_idx = b.len;
    emit(&b, 0); /* B.NE miss */
    uint32_t ldr_rx1_idx = b.len;
    emit(&b, 0); /* LDR X17, lit_rx_base */
    e_add_x_lsr32(&b, R_X16, R_X17, R_W2);
    e_br(&b, R_X16);
    /* miss: X16 still holds &s_fast_cache[slot] */
    uint32_t miss_idx = b.len;
    b.words[bne_miss_idx] = enc_bcond(A64_NE, (int32_t)((miss_idx - bne_miss_idx) * 4u));
    e_imm32(&b, R_W1, s_code_lo);
    e_sub_w(&b, R_W1, R_W0, R_W1);
    e_imm32(&b, R_W2, s_code_span);
    e_cmp_w(&b, R_W1, R_W2);
    e_bcond_rel(&b, A64_CS, (int32_t)((ptrdiff_t)s_exit_off - (ptrdiff_t)emit_cur_off(&b)));
    uint32_t ldr_vt_idx = b.len;
    emit(&b, 0); /* LDR X17, lit_va_table */
    e_ldr_w_lsl2(&b, R_W3, R_X17, R_W1);
    e_cbz_w(&b, R_W3, (int32_t)((ptrdiff_t)s_exit_off - (ptrdiff_t)emit_cur_off(&b)));
    /* Atomic 64-bit store of (rx_off << 32) | va into s_fast_cache[slot] */
    e_mov_w(&b, R_W2, R_W0);
    e_orr_x_lsl32(&b, R_W2, R_W2, R_W3);
    e_str_x_off(&b, R_W2, R_X16, 0);
    uint32_t ldr_rx2_idx = b.len;
    emit(&b, 0); /* LDR X17, lit_rx_base */
    e_add_x(&b, R_X16, R_X17, R_W3);
    e_br(&b, R_X16);

    /* 4. Fallback stub: BL s_fallback_off with W0 = insn_va; returns W0 = 1(cont)/0(exit);
     * preserves ARM64 NZCV so cold FP/MMX fallbacks never clobber live flags. */
    s_fallback_off = emit_cur_off(&b);
    e_stp_x_pre(&b, R_FP, R_LR, R_SP, -32);
    e_mrs_nzcv(&b, R_W6);
    e_str_x_off(&b, R_W6, R_SP, 16);
    e_stp_w(&b, 20, 21, R_CTX, 0);
    e_stp_w(&b, 22, 23, R_CTX, 8);
    e_stp_w(&b, 24, 25, R_CTX, 16);
    e_stp_w(&b, 26, 27, R_CTX, 24);
    e_mov_w(&b, R_W1, R_W0);
    e_mov_x(&b, R_W0, R_CTX);
    e_imm64(&b, R_X16, (uint64_t)(uintptr_t)&kfc_jit_fallback_c);
    e_blr(&b, R_X16);
    e_ldp_w(&b, 20, 21, R_CTX, 0);
    e_ldp_w(&b, 22, 23, R_CTX, 8);
    e_ldp_w(&b, 24, 25, R_CTX, 16);
    e_ldp_w(&b, 26, 27, R_CTX, 24);
    e_ldr_x_off(&b, R_W6, R_SP, 16);
    e_msr_nzcv(&b, R_W6);
    e_ldp_x_post(&b, R_FP, R_LR, R_SP, 32);
    e_ret(&b);

    /* 5. MMIO read stub: W0 = va, W1 = sz -> returns value in W0; preserves W2..W5 + NZCV */
    s_mmio_rd_off = emit_cur_off(&b);
    e_stp_x_pre(&b, R_FP, R_LR, R_SP, -64);
    e_stp_x(&b, 2, 3, R_SP, 16);
    e_stp_x(&b, 4, 5, R_SP, 32);
    e_mrs_nzcv(&b, R_W6);
    e_str_x_off(&b, R_W6, R_SP, 48);
    e_imm64(&b, R_X16, (uint64_t)(uintptr_t)&kfc_jit_mmio_rd_c);
    e_blr(&b, R_X16);
    e_ldr_x_off(&b, R_W6, R_SP, 48);
    e_msr_nzcv(&b, R_W6);
    e_ldp_x(&b, 2, 3, R_SP, 16);
    e_ldp_x(&b, 4, 5, R_SP, 32);
    e_ldp_x_post(&b, R_FP, R_LR, R_SP, 64);
    e_ret(&b);

    /* 6. MMIO write stub: W0 = va, W1 = val, W2 = sz; preserves W3..W5 + NZCV */
    s_mmio_wr_off = emit_cur_off(&b);
    e_stp_x_pre(&b, R_FP, R_LR, R_SP, -64);
    e_stp_x(&b, 2, 3, R_SP, 16);
    e_stp_x(&b, 4, 5, R_SP, 32);
    e_mrs_nzcv(&b, R_W6);
    e_str_x_off(&b, R_W6, R_SP, 48);
    e_imm64(&b, R_X16, (uint64_t)(uintptr_t)&kfc_jit_mmio_wr_c);
    e_blr(&b, R_X16);
    e_ldr_x_off(&b, R_W6, R_SP, 48);
    e_msr_nzcv(&b, R_W6);
    e_ldp_x(&b, 2, 3, R_SP, 16);
    e_ldp_x(&b, 4, 5, R_SP, 32);
    e_ldp_x_post(&b, R_FP, R_LR, R_SP, 64);
    e_ret(&b);

    /* 7..10. Native leaf EFLAGS materialization stubs (zero C call, preserves NZCV + W0..W5) */
    s_eflags_sub_off    = emit_cur_off(&b); emit_eflags_leaf(&b, 0);
    s_eflags_add_off    = emit_cur_off(&b); emit_eflags_leaf(&b, 1);
    s_eflags_logic_off  = emit_cur_off(&b); emit_eflags_leaf(&b, 2);
    s_eflags_incdec_off = emit_cur_off(&b); emit_eflags_leaf(&b, 3);
    size_t stubs_end_off = emit_cur_off(&b);

    /* 8-byte aligned literal pool for s_dispatch_off */
    if (b.len & 1u)
        emit(&b, 0xD503201Fu); /* NOP */
    uint32_t lit_fc_idx = b.len;
    { uint64_t v = (uint64_t)(uintptr_t)s_fast_cache; emit(&b, (uint32_t)v); emit(&b, (uint32_t)(v >> 32)); }
    uint32_t lit_rx_idx = b.len;
    { uint64_t v = (uint64_t)(uintptr_t)s_jit_mem.rx_base; emit(&b, (uint32_t)v); emit(&b, (uint32_t)(v >> 32)); }
    uint32_t lit_vt_idx = b.len;
    { uint64_t v = (uint64_t)(uintptr_t)s_va_table; emit(&b, (uint32_t)v); emit(&b, (uint32_t)(v >> 32)); }

    /* Patch PC-relative literal loads */
    b.words[ldr_fc_idx]  = 0x58000000u | ((((uint32_t)(lit_fc_idx - ldr_fc_idx)) & 0x7FFFFu) << 5) | (uint32_t)R_X16;
    b.words[ldr_rx1_idx] = 0x58000000u | ((((uint32_t)(lit_rx_idx - ldr_rx1_idx)) & 0x7FFFFu) << 5) | (uint32_t)R_X17;
    b.words[ldr_vt_idx]  = 0x58000000u | ((((uint32_t)(lit_vt_idx - ldr_vt_idx)) & 0x7FFFFu) << 5) | (uint32_t)R_X17;
    b.words[ldr_rx2_idx] = 0x58000000u | ((((uint32_t)(lit_rx_idx - ldr_rx2_idx)) & 0x7FFFFu) << 5) | (uint32_t)R_X17;

    if (b.overflow)
        return 0;

    if (!kfc_jit_mem_write_begin(&s_jit_mem))
        return 0;
    memcpy(s_jit_mem.rw_base + stub_off, tmp, (size_t)b.len * 4u);
    if (!kfc_jit_mem_write_end(&s_jit_mem, stub_off, (size_t)b.len * 4u))
        return 0;

    /* Publish committed stub ranges in strict rx_start order for lock-free PC sampling */
    publish_jit_range_locked((uint32_t)enter_off,           (uint32_t)s_exit_off,          KFC_JIT_STUB_TAG | KFC_JIT_STUB_ENTER);
    publish_jit_range_locked((uint32_t)s_exit_off,          (uint32_t)s_dispatch_off,      KFC_JIT_STUB_TAG | KFC_JIT_STUB_EXIT);
    publish_jit_range_locked((uint32_t)s_dispatch_off,      (uint32_t)s_fallback_off,      KFC_JIT_STUB_TAG | KFC_JIT_STUB_DISPATCH);
    publish_jit_range_locked((uint32_t)s_fallback_off,      (uint32_t)s_mmio_rd_off,       KFC_JIT_STUB_TAG | KFC_JIT_STUB_FALLBACK);
    publish_jit_range_locked((uint32_t)s_mmio_rd_off,       (uint32_t)s_mmio_wr_off,       KFC_JIT_STUB_TAG | KFC_JIT_STUB_MMIO_RD);
    publish_jit_range_locked((uint32_t)s_mmio_wr_off,       (uint32_t)s_eflags_sub_off,    KFC_JIT_STUB_TAG | KFC_JIT_STUB_MMIO_WR);
    publish_jit_range_locked((uint32_t)s_eflags_sub_off,    (uint32_t)s_eflags_add_off,    KFC_JIT_STUB_TAG | KFC_JIT_STUB_EFLAGS_SUB);
    publish_jit_range_locked((uint32_t)s_eflags_add_off,    (uint32_t)s_eflags_logic_off,  KFC_JIT_STUB_TAG | KFC_JIT_STUB_EFLAGS_ADD);
    publish_jit_range_locked((uint32_t)s_eflags_logic_off,  (uint32_t)s_eflags_incdec_off, KFC_JIT_STUB_TAG | KFC_JIT_STUB_EFLAGS_LOGIC);
    publish_jit_range_locked((uint32_t)s_eflags_incdec_off, (uint32_t)stubs_end_off,       KFC_JIT_STUB_TAG | KFC_JIT_STUB_EFLAGS_INCDEC);

    uint8_t *rx_enter = s_jit_mem.rx_base + enter_off;
    memcpy(&s_enter_fn, &rx_enter, sizeof s_enter_fn);
    return 1;
}

/* =========================================================================
 * Backpatch helpers (caller holds s_jit_lock)
 * ========================================================================= */

static inline uint32_t patch_bucket(uint32_t va)
{
    return (va ^ (va >> 12)) & (KFC_JIT_PATCH_BUCKETS - 1u);
}

static void record_backpatch(uint32_t target_va, size_t branch_off)
{
    if (s_patch_used >= KFC_JIT_MAX_PATCHES)
        return;
    uint32_t bkt = patch_bucket(target_va);
    uint32_t idx = s_patch_used++;
    s_patches[idx].target_va  = target_va;
    s_patches[idx].branch_off = (uint32_t)branch_off;
    s_patches[idx].next       = s_patch_heads[bkt];
    s_patch_heads[bkt]        = (int32_t)idx;
}

static void resolve_backpatches_locked(uint32_t target_va, size_t target_off)
{
    uint32_t bkt = patch_bucket(target_va);
    int32_t *pp = &s_patch_heads[bkt];
    while (*pp >= 0) {
        int32_t idx = *pp;
        if (s_patches[idx].target_va == target_va) {
            size_t br_off = s_patches[idx].branch_off;
            int32_t delta = (int32_t)((ptrdiff_t)target_off - (ptrdiff_t)br_off);
            uint32_t w = enc_b(delta);
            if (kfc_jit_mem_write_begin(&s_jit_mem)) {
                memcpy(s_jit_mem.rw_base + br_off, &w, 4);
                if (kfc_jit_mem_write_end(&s_jit_mem, br_off, 4))
                    s_stat_patches++;
            }
            *pp = s_patches[idx].next;
        } else {
            pp = &s_patches[idx].next;
        }
    }
}

/* =========================================================================
 * Operand & memory lowering helpers
 * ========================================================================= */

static int is_known_ram_ea(const KfcX86Insn *d)
{
    if (d->addr_size != 4)
        return 0;
    if (d->seg == X86_SEG_FS)
        return 1; /* TIB is always in low RAM (0x4000..0x04000000) */
    uint8_t mod = x86_mod(d);
    uint8_t rm  = x86_rm(d);
    if (mod == 0 && rm == 5)
        return ((uint32_t)d->disp < 0xFD000000u);
    if (!d->has_sib)
        return 0; /* Note: EBP can be a general-purpose register under -Oy! */
    /* SIB with base ESP and no index (idx == 4) */
    uint8_t idx  = (uint8_t)((d->sib >> 3) & 7u);
    uint8_t base = (uint8_t)(d->sib & 7u);
    if (idx == 4 && base == X86_ESP)
        return 1;
    return 0;
}

static void emit_add_disp(EmitBuf *b, int dst, int src, int32_t disp)
{
    if (disp == 0) {
        if (dst != src) e_mov_w(b, dst, src);
    } else if (disp > 0 && disp <= 4095) {
        e_add_w_imm(b, dst, src, (uint32_t)disp);
    } else if (disp < 0 && -disp <= 4095) {
        e_sub_w_imm(b, dst, src, (uint32_t)(-disp));
    } else {
        e_imm32(b, R_W6, (uint32_t)disp);
        e_add_w(b, dst, src, R_W6);
    }
}

/* Compute 32-bit effective address into `dst` (clobbers W6). */
static void emit_ea(EmitBuf *b, const KfcX86Insn *d, int dst)
{
    uint8_t mod = x86_mod(d);
    uint8_t rm  = x86_rm(d);
    int has_val = 0;

    if (d->has_sib) {
        uint8_t scale = (uint8_t)((d->sib >> 6) & 3u);
        uint8_t idx   = (uint8_t)((d->sib >> 3) & 7u);
        uint8_t base  = (uint8_t)(d->sib & 7u);
        if (!(mod == 0 && base == 5)) {
            e_mov_w(b, dst, x86_r(base));
            has_val = 1;
        }
        if (idx != 4) {
            if (has_val) {
                e_add_w_lsl(b, dst, dst, x86_r(idx), scale);
            } else {
                e_lsl_imm(b, dst, x86_r(idx), scale);
                has_val = 1;
            }
        }
    } else {
        if (!(mod == 0 && rm == 5)) {
            e_mov_w(b, dst, x86_r(rm));
            has_val = 1;
        }
    }

    if (!has_val)
        e_imm32(b, dst, (uint32_t)d->disp);
    else if (d->disp != 0)
        emit_add_disp(b, dst, dst, d->disp);

    if (d->seg == X86_SEG_FS) {
        e_ldr_w_off(b, R_W6, R_CTX, 0x28u);
        e_add_w(b, dst, dst, R_W6);
    }
}

/* =========================================================================
 * Block-local XMM0..XMM7 register cache (ARM64 V16..V23, caller-saved)
 * Zero cross-block ABI changes; flushed cleanly on exits, fallbacks, and
 * inside out-of-line cold stubs (zero flush cost on hot RAM paths).
 * None of STR Q / LDR Q modify ARM64 NZCV.
 * ========================================================================= */

#define XMM_HOST_REG(r) (16 + ((int)(r) & 7))

static inline int xmm_get_rd(EmitBuf *b, uint8_t r)
{
    uint8_t bit = (uint8_t)(1u << (r & 7u));
    int v = XMM_HOST_REG(r);
    if (!(b->xmm_loaded & bit)) {
        e_ldr_q_off(b, v, R_CTX, 0xC0u + (uint32_t)(r & 7u) * 16u);
        b->xmm_loaded |= bit;
    }
    return v;
}

static inline int xmm_get_rw(EmitBuf *b, uint8_t r)
{
    int v = xmm_get_rd(b, r);
    b->xmm_dirty |= (uint8_t)(1u << (r & 7u));
    return v;
}

static inline int xmm_get_wo(EmitBuf *b, uint8_t r)
{
    uint8_t bit = (uint8_t)(1u << (r & 7u));
    b->xmm_loaded |= bit;
    b->xmm_dirty  |= bit;
    return XMM_HOST_REG(r);
}

/* Emit stores for all bits in `mask` without mutating EmitBuf cache masks
 * (safe for taken Jcc edges and out-of-line cold stubs). */
static void xmm_emit_spill_mask(EmitBuf *b, uint8_t mask)
{
    for (uint8_t r = 0; r < 8; r++) {
        if (mask & (1u << r))
            e_str_q_off(b, XMM_HOST_REG(r), R_CTX, 0xC0u + (uint32_t)r * 16u);
    }
}

static void xmm_emit_reload_mask(EmitBuf *b, uint8_t mask)
{
    for (uint8_t r = 0; r < 8; r++) {
        if (mask & (1u << r))
            e_ldr_q_off(b, XMM_HOST_REG(r), R_CTX, 0xC0u + (uint32_t)r * 16u);
    }
}

static void xmm_flush_and_clear(EmitBuf *b)
{
    if (b->xmm_dirty)
        xmm_emit_spill_mask(b, b->xmm_dirty);
    b->xmm_loaded = 0;
    b->xmm_dirty  = 0;
}

/* =========================================================================
 * Block-local x87 stack register cache (ARM64 D24..D31, caller-saved)
 * Maps physical slot (T0 + rel) & 7 -> D(24 + rel), where T0 is the value of
 * ctx->fp_top in RAM at epoch entry (unchanged in RAM until flush).
 * Uses ONLY X16, X17, W7 for addressing -> never clobbers W0..W6 or NZCV!
 * ========================================================================= */

#define X87_HOST_REG(rel) (24 + ((int)(rel) & 7))

static inline int x87_get_rd(EmitBuf *b, uint8_t rel)
{
    rel &= 7u;
    uint8_t bit = (uint8_t)(1u << rel);
    int d = X87_HOST_REG(rel);
    if (!(b->x87_loaded & bit)) {
        e_ldr_w_off(b, R_X16, R_CTX, 0x34u); /* T0 */
        if (rel != 0) {
            e_add_w_imm(b, R_X16, R_X16, rel);
            e_and_w_imm7(b, R_X16, R_X16);
        }
        e_add_x_imm(b, R_X17, R_CTX, 0x40u);
        e_ldr_d_lsl3(b, d, R_X17, R_X16);
        b->x87_loaded |= bit;
    }
    return d;
}

static inline int x87_get_rw(EmitBuf *b, uint8_t rel)
{
    int d = x87_get_rd(b, rel);
    b->x87_dirty |= (uint8_t)(1u << (rel & 7u));
    return d;
}

static inline int x87_get_wo(EmitBuf *b, uint8_t rel)
{
    rel &= 7u;
    uint8_t bit = (uint8_t)(1u << rel);
    b->x87_loaded |= bit;
    b->x87_dirty  |= bit;
    return X87_HOST_REG(rel);
}

static void x87_emit_spill_state(EmitBuf *b, uint8_t dirty_mask, uint8_t top_rel, int commit_top)
{
    top_rel &= 7u;
    if (!dirty_mask && (!commit_top || top_rel == 0))
        return;
    e_ldr_w_off(b, R_X16, R_CTX, 0x34u); /* T0 */
    if (dirty_mask) {
        e_add_x_imm(b, R_X17, R_CTX, 0x40u);
        for (uint8_t rel = 0; rel < 8; rel++) {
            if (dirty_mask & (1u << rel)) {
                int idx_reg = R_X16;
                if (rel != 0) {
                    e_add_w_imm(b, R_W7, R_X16, rel);
                    e_and_w_imm7(b, R_W7, R_W7);
                    idx_reg = R_W7;
                }
                e_str_d_lsl3(b, X87_HOST_REG(rel), R_X17, idx_reg);
            }
        }
    }
    if (commit_top && top_rel != 0) {
        e_add_w_imm(b, R_X16, R_X16, top_rel);
        e_and_w_imm7(b, R_X16, R_X16);
        e_str_w_off(b, R_X16, R_CTX, 0x34u);
    }
}

static void x87_emit_reload_slots(EmitBuf *b, uint8_t loaded_mask)
{
    if (!loaded_mask)
        return;
    e_ldr_w_off(b, R_X16, R_CTX, 0x34u); /* T0 */
    e_add_x_imm(b, R_X17, R_CTX, 0x40u);
    for (uint8_t rel = 0; rel < 8; rel++) {
        if (loaded_mask & (1u << rel)) {
            int idx_reg = R_X16;
            if (rel != 0) {
                e_add_w_imm(b, R_W7, R_X16, rel);
                e_and_w_imm7(b, R_W7, R_W7);
                idx_reg = R_W7;
            }
            e_ldr_d_lsl3(b, X87_HOST_REG(rel), R_X17, idx_reg);
        }
    }
}

static void x87_flush_and_clear(EmitBuf *b)
{
    x87_emit_spill_state(b, b->x87_dirty, b->x87_top_rel, 1);
    b->x87_loaded  = 0;
    b->x87_dirty   = 0;
    b->x87_top_rel = 0;
}

static inline void fp_flush_and_clear(EmitBuf *b)
{
    xmm_flush_and_clear(b);
    x87_flush_and_clear(b);
}

/* Load 1/2/4 bytes from guest VA in `ea_reg` into `dst_reg`.
 * Out-of-line cold MMIO stub: zero taken branch on RAM, ZERO NZCV clobber! */
static void emit_mem_rd(EmitBuf *b, int dst_reg, int ea_reg, int sz, int known_ram)
{
    if (known_ram) {
        e_ldr_w_uxtw(b, dst_reg, R_MEM, ea_reg, sz);
        return;
    }
    if (b->n_cold >= KFC_JIT_MAX_COLD) {
        b->overflow = 1;
        return;
    }
    e_mvn_w(b, R_W7, ea_reg);
    e_lsr_imm(b, R_W7, R_W7, 26); /* 0 iff ea >= 0xFC000000 */
    ColdStub *cs = &b->cold[b->n_cold++];
    cs->kind             = COLD_MMIO_RD;
    cs->dst_reg          = (uint8_t)dst_reg;
    cs->val_reg          = 0;
    cs->ea_reg           = (uint8_t)ea_reg;
    cs->sz               = (uint8_t)sz;
    cs->xmm_loaded_pre   = b->xmm_loaded;
    cs->xmm_dirty_pre    = b->xmm_dirty;
    cs->xmm_loaded_post  = b->xmm_loaded;
    cs->x87_loaded_pre   = b->x87_loaded;
    cs->x87_dirty_pre    = b->x87_dirty;
    cs->x87_top_rel_pre  = b->x87_top_rel;
    cs->x87_loaded_post  = b->x87_loaded;
    cs->x87_top_rel_post = b->x87_top_rel;
    cs->branch_idx       = b->len;
    emit(b, 0); /* CBZ W7, cold_stub (patched in emit_cold_stubs) */
    e_ldr_w_uxtw(b, dst_reg, R_MEM, ea_reg, sz);
    cs->resume_idx = b->len;
}

/* Store 1/2/4 bytes from `val_reg` to guest VA in `ea_reg`.
 * Out-of-line cold MMIO stub: zero taken branch on RAM, ZERO NZCV clobber! */
static void emit_mem_wr(EmitBuf *b, int val_reg, int ea_reg, int sz, int known_ram)
{
    if (known_ram) {
        e_str_w_uxtw(b, val_reg, R_MEM, ea_reg, sz);
        return;
    }
    if (b->n_cold >= KFC_JIT_MAX_COLD) {
        b->overflow = 1;
        return;
    }
    e_mvn_w(b, R_W7, ea_reg);
    e_lsr_imm(b, R_W7, R_W7, 26); /* 0 iff ea >= 0xFC000000 */
    ColdStub *cs = &b->cold[b->n_cold++];
    cs->kind             = COLD_MMIO_WR;
    cs->dst_reg          = 0;
    cs->val_reg          = (uint8_t)val_reg;
    cs->ea_reg           = (uint8_t)ea_reg;
    cs->sz               = (uint8_t)sz;
    cs->xmm_loaded_pre   = b->xmm_loaded;
    cs->xmm_dirty_pre    = b->xmm_dirty;
    cs->xmm_loaded_post  = b->xmm_loaded;
    cs->x87_loaded_pre   = b->x87_loaded;
    cs->x87_dirty_pre    = b->x87_dirty;
    cs->x87_top_rel_pre  = b->x87_top_rel;
    cs->x87_loaded_post  = b->x87_loaded;
    cs->x87_top_rel_post = b->x87_top_rel;
    cs->branch_idx       = b->len;
    emit(b, 0); /* CBZ W7, cold_stub (patched in emit_cold_stubs) */
    e_str_w_uxtw(b, val_reg, R_MEM, ea_reg, sz);
    cs->resume_idx = b->len;
}

static void emit_reg_rd(EmitBuf *b, int dst, uint8_t reg, int sz)
{
    if (sz == 4) {
        if (dst != x86_r(reg)) e_mov_w(b, dst, x86_r(reg));
    } else if (sz == 2) {
        e_uxth(b, dst, x86_r(reg));
    } else {
        if (reg < 4) e_uxtb(b, dst, x86_r(reg));
        else e_ubfx_hi8(b, dst, x86_r(reg - 4));
    }
}

static void emit_reg_wr(EmitBuf *b, uint8_t reg, int src, int sz)
{
    if (sz == 4) {
        if (x86_r(reg) != src) e_mov_w(b, x86_r(reg), src);
    } else if (sz == 2) {
        e_bfxil_lo16(b, x86_r(reg), src);
    } else {
        if (reg < 4) e_bfxil_lo8(b, x86_r(reg), src);
        else e_bfi_hi8(b, x86_r(reg - 4), src);
    }
}

/* Read r/m into `dst`. If mem and `save_ea_w3`, keeps EA in W3. */
static void emit_rm_rd(EmitBuf *b, const KfcX86Insn *d, int dst, int sz, int save_ea_w3)
{
    if (x86_mod(d) == 3) {
        emit_reg_rd(b, dst, x86_rm(d), sz);
    } else {
        int ea_r = save_ea_w3 ? R_W3 : R_W2;
        emit_ea(b, d, ea_r);
        emit_mem_rd(b, dst, ea_r, sz, is_known_ram_ea(d));
    }
}

static void emit_rm_wr(EmitBuf *b, const KfcX86Insn *d, int val_reg, int sz, int ea_in_w3)
{
    if (x86_mod(d) == 3) {
        emit_reg_wr(b, x86_rm(d), val_reg, sz);
    } else {
        if (!ea_in_w3)
            emit_ea(b, d, R_W3);
        emit_mem_wr(b, val_reg, R_W3, sz, is_known_ram_ea(d));
    }
}

static void emit_push32(EmitBuf *b, int val_reg)
{
    if (val_reg == R_ESP) {
        e_mov_w(b, R_W0, R_ESP);
        val_reg = R_W0;
    }
    e_sub_w_imm(b, R_ESP, R_ESP, 4);
    e_str_w_uxtw(b, val_reg, R_MEM, R_ESP, 4);
}

static void emit_pop32(EmitBuf *b, int dst_reg)
{
    e_ldr_w_uxtw(b, dst_reg, R_MEM, R_ESP, 4);
    if (dst_reg != R_ESP)
        e_add_w_imm(b, R_ESP, R_ESP, 4);
}

/* =========================================================================
 * Flag liveness & ARM64 condition-code mapping
 * ========================================================================= */

typedef enum FlagUse {
    FUSE_DEAD   = 0, /* arithmetic flags overwritten before any read */
    FUSE_NZCV   = 1, /* consumed only by in-block NZCV consumer(s) */
    FUSE_EFLAGS = 2, /* must update ctx->eflags (fallback) */
} FlagUse;

typedef enum NzcvKind {
    NZCV_NONE   = 0,
    NZCV_SUB    = 1, /* ARM64 SUBS/CMP: C = !x86_CF, N=SF, Z=ZF, V=OF */
    NZCV_ADD    = 2, /* ARM64 ADDS:     C =  x86_CF, N=SF, Z=ZF, V=OF */
    NZCV_LOGIC  = 3, /* ARM64 ANDS/TST: C=0, V=0 logically, N=SF, Z=ZF */
    NZCV_INCDEC = 4, /* ARM64 ADDS/SUBS #1: N=SF, Z=ZF, V=OF (CF unchanged!) */
    NZCV_FP     = 5, /* ARM64 FCMP: B/AE/BE/A map to LT/GE/LE/GT */
    NZCV_SZ     = 6, /* ARM64 TST after shift: only N=SF and Z=ZF valid */
} NzcvKind;

/* Map x86 cc (0..15) + producer NzcvKind to ARM64 cond, or -1 if unsupported
 * (e.g. parity JP/JNP or CF after LOGIC/INCDEC). */
static int map_x86_cc_to_a64(uint8_t cc, NzcvKind kind)
{
    if (kind == NZCV_NONE)
        return -1;
    if (cc == 0xA || cc == 0xB) /* P / NP (PF) */
        return -1;

    if (kind == NZCV_SUB || kind == NZCV_LOGIC) {
        /* NZCV_LOGIC uses CMP res, #0 -> N=SF, Z=ZF, C=1 (x86 CF=0), V=0 (x86 OF=0),
         * so all 14 non-parity x86 condition codes match NZCV_SUB identically! */
        static const int tbl[16] = {
            A64_VS, A64_VC, A64_CC, A64_CS, /* O, NO, B, AE */
            A64_EQ, A64_NE, A64_LS, A64_HI, /* E, NE, BE, A */
            A64_MI, A64_PL, -1,     -1,     /* S, NS, P, NP */
            A64_LT, A64_GE, A64_LE, A64_GT, /* L, GE, LE, G */
        };
        return tbl[cc & 15u];
    }
    if (kind == NZCV_ADD || kind == NZCV_INCDEC) {
        switch (cc & 15u) {
        case 0x0: return A64_VS;
        case 0x1: return A64_VC;
        case 0x2: return (kind == NZCV_ADD) ? A64_CS : -1;
        case 0x3: return (kind == NZCV_ADD) ? A64_CC : -1;
        case 0x4: return A64_EQ;
        case 0x5: return A64_NE;
        case 0x8: return A64_MI;
        case 0x9: return A64_PL;
        case 0xC: return A64_LT;
        case 0xD: return A64_GE;
        case 0xE: return A64_LE;
        case 0xF: return A64_GT;
        default:  return -1;
        }
    }
    if (kind == NZCV_SZ) {
        switch (cc & 15u) {
        case 0x4: return A64_EQ;
        case 0x5: return A64_NE;
        case 0x8: return A64_MI;
        case 0x9: return A64_PL;
        default:  return -1;
        }
    }
    if (kind == NZCV_FP) {
        /* Exact match for x86 FCOMI/UCOMISS unsigned float branches (incl. NaN) */
        switch (cc & 15u) {
        case 0x2: return A64_LT; /* JB:  < or NaN */
        case 0x3: return A64_GE; /* JAE: >= and ordered */
        case 0x6: return A64_LE; /* JBE: <= or NaN */
        case 0x7: return A64_GT; /* JA:  > and ordered */
        default:  return -1;
        }
    }
    return -1;
}

static int insn_reads_flags(const KfcX86Insn *d)
{
    uint8_t op = d->opcode;
    if (d->map == 0) {
        if (op >= 0x70 && op <= 0x7F) return 1; /* Jcc */
        if (op >= 0x10 && op <= 0x1D) return 1; /* ADC / SBB */
        if (op == 0x80 || op == 0x81 || op == 0x82 || op == 0x83) {
            uint8_t r = x86_reg(d);
            return (r == 2 || r == 3); /* ADC / SBB */
        }
        if (op == 0xC0 || op == 0xC1 || (op >= 0xD0 && op <= 0xD3)) {
            uint8_t r = x86_reg(d);
            return (r == 2 || r == 3); /* RCL / RCR */
        }
        if (op == 0x9C || op == 0x9F || op == 0xD6 || op == 0xE0 || op == 0xE1 ||
            op == 0x27 || op == 0x2F || op == 0xF5)
            return 1;
        if ((op == 0xDA || op == 0xDB) && x86_mod(d) == 3 && x86_reg(d) <= 3)
            return 1; /* FCMOVcc */
        return 0;
    }
    if ((op >= 0x40 && op <= 0x4F) || /* CMOVcc */
        (op >= 0x80 && op <= 0x8F) || /* Jcc */
        (op >= 0x90 && op <= 0x9F))   /* SETcc */
        return 1;
    return 0;
}

/* Returns 1 if instruction writes ALL 6 arithmetic flags (CF,PF,AF,ZF,SF,OF)
 * without reading any of them. */
static int insn_clobbers_all_arith_flags(const KfcX86Insn *d)
{
    uint8_t op = d->opcode;
    if (d->map == 0) {
        if (op < 0x40) {
            uint8_t kind = op & 7u;
            int alu = (op >> 3) & 7;
            if (kind <= 5 && alu != 2 && alu != 3) /* ADD/OR/AND/SUB/XOR/CMP */
                return 1;
        }
        if (op == 0x80 || op == 0x81 || op == 0x82 || op == 0x83) {
            int alu = x86_reg(d);
            return (alu != 2 && alu != 3);
        }
        if (op == 0x84 || op == 0x85 || op == 0xA8 || op == 0xA9)
            return 1; /* TEST */
        if ((op == 0xC0 || op == 0xC1 || op == 0xD0 || op == 0xD1) &&
            x86_reg(d) >= 4 && ((op == 0xD0 || op == 0xD1) || (d->imm & 31u) != 0))
            return 1; /* non-zero constant SHL/SHR/SAR writes CF/SF/ZF/PF/(OF) */
        if ((op == 0xF6 || op == 0xF7) && x86_reg(d) <= 3 && x86_reg(d) != 2)
            return 1; /* TEST / NEG */
        if ((op == 0xDB || op == 0xDF) && x86_mod(d) == 3 &&
            (x86_reg(d) == 5 || x86_reg(d) == 6))
            return 1; /* FUCOMI / FCOMI / FUCOMIP / FCOMIP */
        return 0;
    }
    if (op == 0x2E || op == 0x2F)
        return 1; /* UCOMISS / COMISS */
    return 0;
}

/* Returns 1 if instruction is INC/DEC (writes ZF/SF/OF/PF/AF, preserves CF). */
static int insn_is_incdec(const KfcX86Insn *d)
{
    if (d->map != 0)
        return 0;
    uint8_t op = d->opcode;
    if (op >= 0x40 && op <= 0x4F)
        return 1;
    if ((op == 0xFE || op == 0xFF) && x86_reg(d) <= 1)
        return 1;
    return 0;
}

/* Returns 1 if instruction is a 32-bit ADC (returns 2) or SBB (returns 3) that
 * can natively consume NZCV_ADD / NZCV_SUB when its output flags are dead. */
static int insn_adc_sbb32_kind(const KfcX86Insn *d)
{
    if (d->addr_size != 4 || d->op_size != 4 || d->map != 0 || d->lock)
        return 0;
    uint8_t op = d->opcode;
    if (op == 0x11 || op == 0x13 || op == 0x15) return 2; /* ADC 32 */
    if (op == 0x19 || op == 0x1B || op == 0x1D) return 3; /* SBB 32 */
    if (op == 0x81 || op == 0x83) {
        uint8_t r = x86_reg(d);
        if (r == 2 || r == 3) return r;
    }
    return 0;
}

/* Returns 1 if Map 1 instruction is natively lowered MMX or non-compare SSE1
 * (never touches x86 flags or ARM64 NZCV; cold fallback preserves NZCV). */
static int insn_is_native_simd_noflags(const KfcX86Insn *d)
{
    if (d->map != 1 || d->addr_size != 4 || d->has_66 || d->rep == X86_REP_NE)
        return 0;
    uint8_t op = d->opcode;
    if (d->rep == 0) {
        switch (op) {
        case 0x10: case 0x11: case 0x12: case 0x14: case 0x15: case 0x16:
        case 0x28: case 0x29: case 0x2B:
        case 0x54: case 0x56: case 0x57: case 0x58: case 0x59: case 0x5C: case 0x5E:
        case 0xC6:
        case 0x60: case 0x61: case 0x62: case 0x63: case 0x64: case 0x65: case 0x66: case 0x67:
        case 0x68: case 0x69: case 0x6A: case 0x6B: case 0x6E: case 0x6F:
        case 0x74: case 0x75: case 0x76: case 0x7E: case 0x7F:
        case 0xD5: case 0xD8: case 0xD9: case 0xDA: case 0xDB: case 0xDC: case 0xDD: case 0xDE: case 0xDF:
        case 0xE0: case 0xE3: case 0xE4: case 0xE5: case 0xE8: case 0xE9: case 0xEA: case 0xEB: case 0xEC: case 0xED: case 0xEE: case 0xEF:
        case 0xF5: case 0xF8: case 0xF9: case 0xFA: case 0xFC: case 0xFD: case 0xFE:
            return 1;
        case 0x13: case 0x17: case 0xE7:
            return x86_mod(d) != 3;
        case 0x71: case 0x72: case 0x73:
            if (x86_mod(d) != 3) return 0;
            { uint8_t r = x86_reg(d); return (r == 2 || r == 6 || (r == 4 && op != 0x73)); }
        default:
            return 0;
        }
    }
    /* rep == X86_REP_E (0xF3): scalar SSE1 */
    return (op == 0x10 || op == 0x11 || op == 0x28 || op == 0x29 || op == 0x2B ||
            op == 0x51 || op == 0x58 || op == 0x59 || op == 0x5C || op == 0x5E);
}

/* Returns 1 if instruction preserves ARM64 NZCV (never modifies x86 flags;
 * out-of-line cold MMIO/fallback stubs preserve NZCV on all paths). */
static int insn_preserves_nzcv_natively(const KfcX86Insn *d)
{
    if (d->addr_size != 4 || d->lock)
        return 0;
    uint8_t op = d->opcode;
    if (d->map == 0) {
        if (op >= 0x50 && op <= 0x5F && d->op_size == 4) return 1; /* PUSH/POP r32 */
        if (op == 0x68 || op == 0x6A) return (d->op_size == 4);
        if (op >= 0x70 && op <= 0x7F) return 1; /* Jcc preserves NZCV */
        if ((op >= 0x88 && op <= 0x8B) || op == 0xC6 || op == 0xC7) return 1; /* MOV */
        if (op == 0x8D && d->op_size == 4) return 1; /* LEA */
        if (op == 0x90) return 1; /* NOP */
        if ((op == 0x98 || op == 0x99) && d->op_size == 4) return 1; /* CWDE/CDQ */
        if (op >= 0xA0 && op <= 0xA3) return 1; /* MOV moffs */
        if (op >= 0xB0 && op <= 0xBF) return 1; /* MOV r, imm */
        if (op == 0xC9 && d->op_size == 4) return 1; /* LEAVE */
        if ((op == 0xF6 || op == 0xF7) && x86_reg(d) == 2) return 1; /* NOT */
        if (op == 0xFF && d->op_size == 4 && x86_reg(d) == 6) return 1; /* PUSH rm32 */
        return 0;
    }
    if (op == 0x1F || op == 0x18 || op == 0x0D || op == 0x77) return 1;
    if (op >= 0x80 && op <= 0x8F) return 1; /* Jcc rel32 */
    if (op >= 0x90 && op <= 0x9F) return 1; /* SETcc */
    if ((op >= 0x40 && op <= 0x4F) && d->op_size == 4) return 1; /* CMOVcc */
    if ((op == 0xB6 || op == 0xB7 || op == 0xBE || op == 0xBF) && d->op_size == 4)
        return 1; /* MOVZX/MOVSX */
    if (op >= 0xC8 && op <= 0xCF) return 1; /* BSWAP */
    if (insn_is_native_simd_noflags(d)) return 1; /* MMX / non-compare SSE1 */
    return 0;
}

/* Walk up to 16 sequential instructions from `va` to determine whether flags
 * from a predecessor block may be read before being overwritten. Conservative
 * on RET/CALL/JMP/decode-failure so cross-RET/cross-JMP flags (e.g. MSVC CRT
 * sub_0020E690 -> acos/asin) are NEVER dropped! */
static int target_reads_flags(uint32_t va)
{
    if (va < s_code_lo || va >= s_code_hi)
        return 1;
    const uint8_t *ram = (const uint8_t *)(uintptr_t)g_xbox_mem_offset;
    uint32_t cur = va;
    for (int step = 0; step < 16 && cur >= s_code_lo && cur < s_code_hi; step++) {
        KfcX86Insn tmp;
        int len = kfc_x86_decode(ram + cur, 15, cur, &tmp);
        if (len <= 0)
            return 1;
        if (insn_reads_flags(&tmp))
            return 1;
        if (insn_clobbers_all_arith_flags(&tmp))
            return 0;
        /* Stop conservatively at any control transfer (RET/CALL/JMP/INT) */
        if (tmp.map == 0) {
            uint8_t op = tmp.opcode;
            if (op == 0xC2 || op == 0xC3 || op == 0xCA || op == 0xCB || op == 0xCF ||
                op == 0xE0 || op == 0xE1 || op == 0xE2 || op == 0xE3 ||
                op == 0xE8 || op == 0xE9 || op == 0xEA || op == 0xEB || op == 0xCD ||
                (op == 0xFF && (x86_reg(&tmp) == 2 || x86_reg(&tmp) == 4)))
                return 1;
        }
        cur += (uint32_t)len;
    }
    return 1;
}

static NzcvKind insn_nzcv_kind(const KfcX86Insn *d)
{
    if (d->addr_size != 4 || d->lock)
        return NZCV_NONE;
    uint8_t op = d->opcode;
    if (d->map == 0) {
        if (op < 0x40 && (op & 7u) <= 5) {
            int alu = (op >> 3) & 7;
            if (alu == 0) return NZCV_ADD;
            if (alu == 5 || alu == 7) return NZCV_SUB;
            if (alu == 1 || alu == 4 || alu == 6) return NZCV_LOGIC;
        }
        if ((op >= 0x40 && op <= 0x4F && d->op_size == 4) ||
            (op == 0xFF && d->op_size == 4 && x86_reg(d) <= 1))
            return NZCV_INCDEC;
        if (op == 0x80 || op == 0x81 || op == 0x82 || op == 0x83) {
            int alu = x86_reg(d);
            if (alu == 0) return NZCV_ADD;
            if (alu == 5 || alu == 7) return NZCV_SUB;
            if (alu == 1 || alu == 4 || alu == 6) return NZCV_LOGIC;
        }
        if (op == 0x84 || op == 0x85 || op == 0xA8 || op == 0xA9)
            return NZCV_LOGIC;
        if ((op == 0xC1 || op == 0xD1) && (d->op_size == 4 || d->op_size == 2)) {
            uint8_t sub = x86_reg(d);
            int sh = (op == 0xC1) ? (int)(d->imm & 31u) : 1;
            if (sh != 0 && (sub == 4 || sub == 5 || sub == 6 || sub == 7))
                return NZCV_SZ; /* SHL/SHR/SAR non-zero constant shift: SF/ZF valid */
        }
        if ((op == 0xF6 || op == 0xF7) && x86_reg(d) <= 1)
            return NZCV_LOGIC;
        if ((op == 0xDB || op == 0xDF) && x86_mod(d) == 3 &&
            (x86_reg(d) == 5 || x86_reg(d) == 6))
            return NZCV_FP; /* FUCOMI/FCOMI/FUCOMIP/FCOMIP */
    } else {
        if ((op == 0x2E || op == 0x2F) && !d->has_66 && !d->rep)
            return NZCV_FP; /* UCOMISS / COMISS */
    }
    return NZCV_NONE;
}

/* =========================================================================
 * Block exit & direct branch helpers
 * ========================================================================= */

static void emit_exit_with_va(EmitBuf *b, uint32_t target_va)
{
    e_imm32(b, R_W0, target_va);
    e_b_to(b, s_exit_off);
}

static void emit_preempt_check(EmitBuf *b, uint32_t target_va)
{
    /* LDR X1, [X28, #0x150]; CBZ X1, +16; LDR W1, [X1]; CBZ W1, +16; exit(target_va) */
    e_ldr_x_off(b, R_W1, R_CTX, 0x150u);
    /* If preempt_ptr == NULL, skip check */
    e_cbz_x(b, R_W1, 24); /* skip: ldr w1, cbz, movz, (movk?), b -> compute exact! */
    /* Easier: always emit 2-word movz/movk so size is fixed = 20 bytes! */
    e_ldr_w_off(b, R_W1, R_W1, 0);
    e_cbz_w(b, R_W1, 16);
    e_movz_w(b, R_W0, (uint16_t)(target_va & 0xFFFFu), 0);
    e_movk_w(b, R_W0, (uint16_t)(target_va >> 16), 1);
    e_b_to(b, s_exit_off);
}

/* Emit a direct jump to `target_va` (chaining directly if compiled, else
 * recording a backpatchable `B` instruction).
 * Flushes any dirty cached XMM registers on this exit path without clearing
 * EmitBuf cache masks so conditional Jcc fallthroughs keep residency! */
static void emit_direct_jump(EmitBuf *b, uint32_t from_va, uint32_t target_va)
{
    if (b->xmm_dirty)
        xmm_emit_spill_mask(b, b->xmm_dirty);
    if (b->x87_dirty || b->x87_top_rel)
        x87_emit_spill_state(b, b->x87_dirty, b->x87_top_rel, 1);

    if (target_va <= from_va)
        emit_preempt_check(b, target_va);

    if (target_va >= s_code_lo && target_va < s_code_hi && !kfc_hooks_is_hooked_va(target_va)) {
        uint32_t existing = __atomic_load_n(&s_va_table[target_va - s_code_lo], __ATOMIC_ACQUIRE);
        if (existing) {
            e_b_to(b, existing);
            return;
        }
        /* Emit a single patchable `B +4` followed immediately by exit stub!
         * Buffer the pending patch transactionally inside EmitBuf until commit. */
        if (b->n_patches < KFC_JIT_MAX_BLOCK_PATCHES) {
            size_t br_off = emit_cur_off(b);
            emit(b, enc_b(4)); /* falls through to exit stub until patched */
            b->patches[b->n_patches].target_va  = target_va;
            b->patches[b->n_patches].branch_off = br_off;
            b->n_patches++;
        }
    }
    emit_exit_with_va(b, target_va);
}

static void emit_fallback_call(EmitBuf *b, uint32_t va, int is_terminator)
{
    fp_flush_and_clear(b);
    e_imm32(b, R_W0, va);
    e_bl_to(b, s_fallback_off);
    if (is_terminator) {
        /* W0 == FB_STOP(0) -> exit stub; otherwise dispatch ctx->eip */
        e_cbz_w(b, R_W0, 12);
        e_ldr_w_off(b, R_W0, R_CTX, 0x20u);
        e_b_to(b, s_dispatch_off);
        e_ldr_w_off(b, R_W0, R_CTX, 0x20u);
        e_b_to(b, s_exit_off);
    } else {
        /* 3-way dispatch without clobbering NZCV:
         *   0 (FB_STOP)     -> s_exit_off
         *   1 (FB_CONTINUE) -> continue inside block
         *   2 (FB_DISPATCH) -> s_dispatch_off */
        e_cbz_w(b, R_W0, 20);
        e_sub_w_imm(b, R_W0, R_W0, 1);
        e_cbz_w(b, R_W0, 20);
        e_ldr_w_off(b, R_W0, R_CTX, 0x20u);
        e_b_to(b, s_dispatch_off);
        e_ldr_w_off(b, R_W0, R_CTX, 0x20u);
        e_b_to(b, s_exit_off);
    }
    b->n_fallback++;
}

/* =========================================================================
 * Native ARM64 lowering for hot x86 instructions
 * ========================================================================= */

/* Emit a native Jcc reading x86 ctx->eflags directly (zero C fallback,
 * never clobbers ARM64 NZCV; handles cross-block/cross-RET flags & JP/JNP!). */
static void emit_eflags_jcc(EmitBuf *b, uint8_t cc, uint32_t from_va, uint32_t target)
{
    e_ldr_w_off(b, R_W6, R_CTX, 0x24u);
    size_t skip_br_idx = 0;
    int kind = 0; /* 0=TBZ(reg,bit), 1=TBNZ(reg,bit), 2=CBZ(W7), 3=CBNZ(W7) */
    int reg = R_W6, bit = 0;

    switch (cc & 15u) {
    case 0x0: kind = 0; bit = 11; break; /* JO:  skip if OF==0 */
    case 0x1: kind = 1; bit = 11; break; /* JNO: skip if OF==1 */
    case 0x2: kind = 0; bit = 0;  break; /* JB:  skip if CF==0 */
    case 0x3: kind = 1; bit = 0;  break; /* JAE: skip if CF==1 */
    case 0x4: kind = 0; bit = 6;  break; /* JE:  skip if ZF==0 */
    case 0x5: kind = 1; bit = 6;  break; /* JNE: skip if ZF==1 */
    case 0x6: /* JBE: CF==1 || ZF==1 -> skip if (eflags & 0x41) == 0 */
        e_movz_w(b, R_W7, 0x41u, 0);
        e_and_w(b, R_W7, R_W6, R_W7);
        kind = 2;
        break;
    case 0x7: /* JA:  CF==0 && ZF==0 -> skip if (eflags & 0x41) != 0 */
        e_movz_w(b, R_W7, 0x41u, 0);
        e_and_w(b, R_W7, R_W6, R_W7);
        kind = 3;
        break;
    case 0x8: kind = 0; bit = 7;  break; /* JS:  skip if SF==0 */
    case 0x9: kind = 1; bit = 7;  break; /* JNS: skip if SF==1 */
    case 0xA: kind = 0; bit = 2;  break; /* JP:  skip if PF==0 */
    case 0xB: kind = 1; bit = 2;  break; /* JNP: skip if PF==1 */
    case 0xC: /* JL:  SF != OF -> bit 7 of (eflags ^ (eflags >> 4)) == 1 */
        e_eor_w_lsr(b, R_W7, R_W6, R_W6, 4);
        reg = R_W7; kind = 0; bit = 7;
        break;
    case 0xD: /* JGE: SF == OF */
        e_eor_w_lsr(b, R_W7, R_W6, R_W6, 4);
        reg = R_W7; kind = 1; bit = 7;
        break;
    case 0xE: /* JLE: ZF==1 || SF!=OF */
        e_eor_w_lsr(b, R_W7, R_W6, R_W6, 4);
        e_movz_w(b, R_X16, 0x80u, 0);
        e_and_w(b, R_W7, R_W7, R_X16);
        e_movz_w(b, R_X16, 0x40u, 0);
        e_and_w(b, R_W6, R_W6, R_X16);
        e_orr_w(b, R_W7, R_W7, R_W6);
        kind = 2;
        break;
    case 0xF: /* JG:  ZF==0 && SF==OF */
        e_eor_w_lsr(b, R_W7, R_W6, R_W6, 4);
        e_movz_w(b, R_X16, 0x80u, 0);
        e_and_w(b, R_W7, R_W7, R_X16);
        e_movz_w(b, R_X16, 0x40u, 0);
        e_and_w(b, R_W6, R_W6, R_X16);
        e_orr_w(b, R_W7, R_W7, R_W6);
        kind = 3;
        break;
    }

    skip_br_idx = b->len;
    emit(b, 0); /* placeholder for skip branch */
    emit_direct_jump(b, from_va, target);
    int32_t skip_bytes = (int32_t)((b->len - skip_br_idx) * 4u);
    if (kind == 0)      b->words[skip_br_idx] = enc_tbz_w(reg, bit, skip_bytes);
    else if (kind == 1) b->words[skip_br_idx] = enc_tbnz_w(reg, bit, skip_bytes);
    else if (kind == 2) b->words[skip_br_idx] = enc_cbz_w(R_W7, skip_bytes);
    else                b->words[skip_br_idx] = 0x35000000u | ((((uint32_t)(skip_bytes >> 2)) & 0x7FFFFu) << 5) | (uint32_t)R_W7;
}

/* Returns 1 if natively emitted, 0 if caller should emit fallback.
 * Supports FUSE_DEAD, FUSE_NZCV, AND native FUSE_EFLAGS (via leaf ARM64 stubs)! */
static int try_emit_alu_op(EmitBuf *b, int alu_id, int dst_reg, int a_reg, int b_reg,
                           int sz, FlagUse fuse, NzcvKind ckind)
{
    if (alu_id == 2 || alu_id == 3) {
        if (sz == 4 && fuse == FUSE_DEAD) {
            if (alu_id == 2 && ckind == NZCV_ADD) { e_adc_w(b, dst_reg, a_reg, b_reg); return 1; }
            if (alu_id == 3 && ckind == NZCV_SUB) { e_sbc_w(b, dst_reg, a_reg, b_reg); return 1; }
        }
        return 0;
    }

    int set_flags = (fuse != FUSE_DEAD);
    int wr_eflags = (fuse == FUSE_EFLAGS);
    if (set_flags && sz != 4) {
        /* 8-bit and 16-bit CMP/TEST/SUB/ADD/LOGIC:
         * Shift operands into top bits so ARM64 32-bit N/Z/C/V are exact! */
        int sh = (sz == 1) ? 24 : 16;
        if (alu_id == 7) { /* CMP */
            e_lsl_imm(b, R_W6, a_reg, sh);
            e_lsl_imm(b, R_W7, b_reg, sh);
            if (wr_eflags) {
                e_eor_w(b, R_X17, a_reg, b_reg);
                e_subs_w(b, R_W6, R_W6, R_W7);
                e_lsr_imm(b, R_W4, R_W6, sh);
                e_bl_to(b, s_eflags_sub_off);
            } else {
                e_cmp_w(b, R_W6, R_W7);
            }
            return 1;
        }
        if (alu_id == 1 || alu_id == 4 || alu_id == 6) { /* OR / AND / XOR */
            if (alu_id == 1) e_orr_w(b, dst_reg, a_reg, b_reg);
            else if (alu_id == 4) e_and_w(b, dst_reg, a_reg, b_reg);
            else e_eor_w(b, dst_reg, a_reg, b_reg);
            e_lsl_imm(b, R_W6, dst_reg, sh);
            e_cmp_w_imm(b, R_W6, 0);
            if (wr_eflags) {
                if (dst_reg != R_W4) e_mov_w(b, R_W4, dst_reg);
                e_bl_to(b, s_eflags_logic_off);
            }
            return 1;
        }
        if (alu_id == 0 || alu_id == 5) { /* ADD / SUB */
            if (wr_eflags) e_eor_w(b, R_X17, a_reg, b_reg);
            e_lsl_imm(b, R_W6, a_reg, sh);
            e_lsl_imm(b, R_W7, b_reg, sh);
            if (alu_id == 0) e_adds_w(b, R_W6, R_W6, R_W7);
            else             e_subs_w(b, R_W6, R_W6, R_W7);
            e_lsr_imm(b, dst_reg, R_W6, sh);
            if (wr_eflags) {
                if (dst_reg != R_W4) e_mov_w(b, R_W4, dst_reg);
                e_bl_to(b, (alu_id == 0) ? s_eflags_add_off : s_eflags_sub_off);
            }
            return 1;
        }
        return 0;
    }

    switch (alu_id) {
    case 0: /* ADD */
        if (wr_eflags) e_eor_w(b, R_X17, a_reg, b_reg);
        if (set_flags) e_adds_w(b, dst_reg, a_reg, b_reg);
        else           e_add_w(b, dst_reg, a_reg, b_reg);
        if (wr_eflags) {
            if (dst_reg != R_W4) e_mov_w(b, R_W4, dst_reg);
            e_bl_to(b, s_eflags_add_off);
        }
        return 1;
    case 1: /* OR */
        e_orr_w(b, dst_reg, a_reg, b_reg);
        if (set_flags) e_cmp_w_imm(b, dst_reg, 0);
        if (wr_eflags) {
            if (dst_reg != R_W4) e_mov_w(b, R_W4, dst_reg);
            e_bl_to(b, s_eflags_logic_off);
        }
        return 1;
    case 4: /* AND */
        e_and_w(b, dst_reg, a_reg, b_reg);
        if (set_flags) e_cmp_w_imm(b, dst_reg, 0);
        if (wr_eflags) {
            if (dst_reg != R_W4) e_mov_w(b, R_W4, dst_reg);
            e_bl_to(b, s_eflags_logic_off);
        }
        return 1;
    case 5: /* SUB */
        if (wr_eflags) e_eor_w(b, R_X17, a_reg, b_reg);
        if (set_flags) e_subs_w(b, dst_reg, a_reg, b_reg);
        else           e_sub_w(b, dst_reg, a_reg, b_reg);
        if (wr_eflags) {
            if (dst_reg != R_W4) e_mov_w(b, R_W4, dst_reg);
            e_bl_to(b, s_eflags_sub_off);
        }
        return 1;
    case 6: /* XOR */
        e_eor_w(b, dst_reg, a_reg, b_reg);
        if (set_flags) e_cmp_w_imm(b, dst_reg, 0);
        if (wr_eflags) {
            if (dst_reg != R_W4) e_mov_w(b, R_W4, dst_reg);
            e_bl_to(b, s_eflags_logic_off);
        }
        return 1;
    case 7: /* CMP */
        if (wr_eflags) {
            e_eor_w(b, R_X17, a_reg, b_reg);
            e_subs_w(b, R_W4, a_reg, b_reg);
            e_bl_to(b, s_eflags_sub_off);
        } else if (set_flags) {
            e_cmp_w(b, a_reg, b_reg);
        }
        return 1;
    }
    return 0;
}

/* Out-of-line cold guard for FP/SSE/MMX memory operands whose EA might be >= 0xFC000000:
 * fast path falls straight through to RAM with zero taken branch! */
static int emit_fp_mmio_guard_begin(EmitBuf *b, const KfcX86Insn *d)
{
    if (is_known_ram_ea(d))
        return -1;
    if (b->n_cold >= KFC_JIT_MAX_COLD) {
        b->overflow = 1;
        return -1;
    }
    e_mvn_w(b, R_W7, R_W3);
    e_lsr_imm(b, R_W7, R_W7, 26);
    int idx = b->n_cold++;
    ColdStub *cs = &b->cold[idx];
    cs->kind             = COLD_FP_FB;
    cs->dst_reg          = 0;
    cs->val_reg          = 0;
    cs->ea_reg           = 0;
    cs->sz               = 0;
    cs->xmm_loaded_pre   = b->xmm_loaded;
    cs->xmm_dirty_pre    = b->xmm_dirty;
    cs->xmm_loaded_post  = b->xmm_loaded;
    cs->x87_loaded_pre   = b->x87_loaded;
    cs->x87_dirty_pre    = b->x87_dirty;
    cs->x87_top_rel_pre  = b->x87_top_rel;
    cs->x87_loaded_post  = b->x87_loaded;
    cs->x87_top_rel_post = b->x87_top_rel;
    cs->va               = d->va;
    cs->branch_idx       = b->len;
    emit(b, 0); /* CBZ W7, cold_stub */
    return idx;
}

static int emit_fp_mmio_or_rc_guard_begin(EmitBuf *b, const KfcX86Insn *d)
{
    if (b->n_cold >= KFC_JIT_MAX_COLD) {
        b->overflow = 1;
        return -1;
    }
    if (is_known_ram_ea(d)) {
        e_movz_w(b, R_W7, 1, 0);
    } else {
        e_mvn_w(b, R_W7, R_W3);
        e_lsr_imm(b, R_W7, R_W7, 26);
    }
    e_ldrh_off(b, R_W0, R_CTX, 0x30u);
    e_ubfx_w(b, R_W0, R_W0, 10, 2);
    e_cbz_w(b, R_W0, 8);
    e_movz_w(b, R_W7, 0, 0); /* non-default x87 RC -> exact interpreter fallback */
    int idx = b->n_cold++;
    ColdStub *cs = &b->cold[idx];
    cs->kind             = COLD_FP_FB;
    cs->dst_reg          = 0;
    cs->val_reg          = 0;
    cs->ea_reg           = 0;
    cs->sz               = 0;
    cs->xmm_loaded_pre   = b->xmm_loaded;
    cs->xmm_dirty_pre    = b->xmm_dirty;
    cs->xmm_loaded_post  = b->xmm_loaded;
    cs->x87_loaded_pre   = b->x87_loaded;
    cs->x87_dirty_pre    = b->x87_dirty;
    cs->x87_top_rel_pre  = b->x87_top_rel;
    cs->x87_loaded_post  = b->x87_loaded;
    cs->x87_top_rel_post = b->x87_top_rel;
    cs->va               = d->va;
    cs->branch_idx       = b->len;
    emit(b, 0); /* CBZ W7, cold_stub */
    return idx;
}

static void emit_fp_mmio_guard_end(EmitBuf *b, int stub_idx)
{
    if (stub_idx >= 0) {
        b->cold[stub_idx].xmm_loaded_post  = b->xmm_loaded;
        b->cold[stub_idx].x87_loaded_post  = b->x87_loaded;
        b->cold[stub_idx].x87_top_rel_post = b->x87_top_rel;
        b->cold[stub_idx].resume_idx       = b->len;
    }
}

/* Emit all out-of-line cold MMIO/FP stubs at the tail of a compiled block. */
static void emit_cold_stubs(EmitBuf *b)
{
    for (int i = 0; i < b->n_cold; i++) {
        ColdStub *cs = &b->cold[i];
        uint32_t stub_idx = b->len;
        b->words[cs->branch_idx] = enc_cbz_w(R_W7, (int32_t)((stub_idx - cs->branch_idx) * 4u));
        if (cs->kind == COLD_MMIO_RD) {
            if (cs->xmm_dirty_pre)
                xmm_emit_spill_mask(b, cs->xmm_dirty_pre);
            if (cs->x87_dirty_pre)
                x87_emit_spill_state(b, cs->x87_dirty_pre, 0, 0);
            if (cs->ea_reg != R_W0)
                e_mov_w(b, R_W0, cs->ea_reg);
            e_movz_w(b, R_W1, (uint16_t)cs->sz, 0);
            e_bl_to(b, s_mmio_rd_off);
            if (cs->dst_reg != R_W0)
                e_mov_w(b, cs->dst_reg, R_W0);
            if (cs->xmm_loaded_post)
                xmm_emit_reload_mask(b, cs->xmm_loaded_post);
            if (cs->x87_loaded_post)
                x87_emit_reload_slots(b, cs->x87_loaded_post);
            int32_t back = (int32_t)((int64_t)cs->resume_idx - (int64_t)b->len) * 4;
            emit(b, enc_b(back));
        } else if (cs->kind == COLD_MMIO_WR) {
            if (cs->xmm_dirty_pre)
                xmm_emit_spill_mask(b, cs->xmm_dirty_pre);
            if (cs->x87_dirty_pre)
                x87_emit_spill_state(b, cs->x87_dirty_pre, 0, 0);
            if (cs->val_reg != R_W1)
                e_mov_w(b, R_W1, cs->val_reg);
            if (cs->ea_reg != R_W0)
                e_mov_w(b, R_W0, cs->ea_reg);
            e_movz_w(b, R_W2, (uint16_t)cs->sz, 0);
            e_bl_to(b, s_mmio_wr_off);
            if (cs->xmm_loaded_post)
                xmm_emit_reload_mask(b, cs->xmm_loaded_post);
            if (cs->x87_loaded_post)
                x87_emit_reload_slots(b, cs->x87_loaded_post);
            int32_t back = (int32_t)((int64_t)cs->resume_idx - (int64_t)b->len) * 4;
            emit(b, enc_b(back));
        } else if (cs->kind == COLD_FP_FB) {
            if (cs->xmm_dirty_pre)
                xmm_emit_spill_mask(b, cs->xmm_dirty_pre);
            if (cs->x87_dirty_pre || cs->x87_top_rel_pre)
                x87_emit_spill_state(b, cs->x87_dirty_pre, cs->x87_top_rel_pre, 1);
            e_imm32(b, R_W0, cs->va);
            e_bl_to(b, s_fallback_off);
            uint32_t cbz_idx = b->len;
            emit(b, 0); /* CBZ W0, stop_exit */
            if (cs->xmm_loaded_post)
                xmm_emit_reload_mask(b, cs->xmm_loaded_post);
            if (cs->x87_top_rel_post & 7u) {
                /* Interpreter left ctx->fp_top = (T0 + top_rel_post)&7; restore T0
                 * so resumed block indexing matches the fast path identically! */
                e_ldr_w_off(b, R_X16, R_CTX, 0x34u);
                e_add_w_imm(b, R_X16, R_X16, (uint32_t)((8u - (cs->x87_top_rel_post & 7u)) & 7u));
                e_and_w_imm7(b, R_X16, R_X16);
                e_str_w_off(b, R_X16, R_CTX, 0x34u);
            }
            if (cs->x87_loaded_post)
                x87_emit_reload_slots(b, cs->x87_loaded_post);
            int32_t back = (int32_t)((int64_t)cs->resume_idx - (int64_t)b->len) * 4;
            emit(b, enc_b(back));
            uint32_t stop_idx = b->len;
            b->words[cbz_idx] = enc_cbz_w(R_W0, (int32_t)((stop_idx - cbz_idx) * 4u));
            e_ldr_w_off(b, R_W0, R_CTX, 0x20u);
            e_b_to(b, s_exit_off);
        }
    }
}

/* Update ctx->fp_sw C0/C2/C3 bits from ARM64 FCMP D0, D1 flags. */
static void emit_fp_store_sw_from_fcmp(EmitBuf *b)
{
    e_movz_w(b, R_W0, 0, 0);
    e_movz_w(b, R_W5, 0x4000u, 0);
    e_csel_w(b, R_W0, R_W5, R_W0, A64_EQ); /* C3=1 if equal */
    e_movz_w(b, R_W5, 0x0100u, 0);
    e_csel_w(b, R_W0, R_W5, R_W0, A64_MI); /* C0=1 if less */
    e_movz_w(b, R_W5, 0x4500u, 0);
    e_csel_w(b, R_W0, R_W5, R_W0, A64_VS); /* C3=C2=C0=1 if NaN */
    e_ldrh_off(b, R_W5, R_CTX, 0x32u);
    e_movz_w(b, R_W6, 0xBAFFu, 0); /* ~0x4500 */
    e_and_w(b, R_W5, R_W5, R_W6);
    e_orr_w(b, R_W5, R_W5, R_W0);
    e_strh_off(b, R_W5, R_CTX, 0x32u);
}

/* Native x87 lowering with block-local static fp_top + D24..D31 stack caching */
static int try_emit_x87(EmitBuf *b, const KfcX86Insn *d, FlagUse fuse)
{
    if (d->addr_size != 4)
        return 0;
    uint8_t op  = d->opcode;
    uint8_t mod = x86_mod(d);
    uint8_t reg = x86_reg(d);
    uint8_t rm  = x86_rm(d);

    if (mod != 3) {
        /* FLD m32fp (D9 /0) or FLD m64fp (DD /0) or FILD m32 (DB /0) */
        if ((op == 0xD9 || op == 0xDD || op == 0xDB) && reg == 0) {
            emit_ea(b, d, R_W3);
            int g = emit_fp_mmio_guard_begin(b, d);
            b->x87_top_rel = (uint8_t)((b->x87_top_rel - 1u) & 7u);
            int dst_d = x87_get_wo(b, b->x87_top_rel);
            if (op == 0xD9) {
                e_ldr_s_uxtw(b, 0, R_MEM, R_W3);
                e_fcvt_d_s(b, dst_d, 0);
            } else if (op == 0xDD) {
                e_ldr_d_uxtw(b, dst_d, R_MEM, R_W3);
            } else {
                e_ldr_w_uxtw(b, R_W0, R_MEM, R_W3, 4);
                e_scvtf_d_w(b, dst_d, R_W0);
            }
            emit_fp_mmio_guard_end(b, g);
            return 1;
        }
        /* FST / FSTP m32fp (D9 /2, /3) or m64fp (DD /2, /3) */
        if ((op == 0xD9 || op == 0xDD) && (reg == 2 || reg == 3)) {
            emit_ea(b, d, R_W3);
            int g = (op == 0xD9) ? emit_fp_mmio_or_rc_guard_begin(b, d)
                                 : emit_fp_mmio_guard_begin(b, d);
            int src_d = x87_get_rd(b, b->x87_top_rel);
            if (reg == 3)
                b->x87_top_rel = (uint8_t)((b->x87_top_rel + 1u) & 7u);
            if (op == 0xD9) {
                e_fcvt_s_d(b, 0, src_d);
                e_str_s_uxtw(b, 0, R_MEM, R_W3);
            } else {
                e_str_d_uxtw(b, src_d, R_MEM, R_W3);
            }
            emit_fp_mmio_guard_end(b, g);
            return 1;
        }
        /* D8/DC arith + FCOM/FCOMP m32fp/m64fp */
        if (op == 0xD8 || op == 0xDC) {
            emit_ea(b, d, R_W3);
            int g = emit_fp_mmio_guard_begin(b, d);
            if (op == 0xD8) {
                e_ldr_s_uxtw(b, 1, R_MEM, R_W3);
                e_fcvt_d_s(b, 1, 1);
            } else {
                e_ldr_d_uxtw(b, 1, R_MEM, R_W3);
            }
            if (reg == 2 || reg == 3) { /* FCOM / FCOMP */
                int d0 = x87_get_rd(b, b->x87_top_rel);
                e_fcmp_d(b, d0, 1);
                emit_fp_store_sw_from_fcmp(b);
                if (reg == 3)
                    b->x87_top_rel = (uint8_t)((b->x87_top_rel + 1u) & 7u);
            } else {
                int d0 = x87_get_rw(b, b->x87_top_rel);
                switch (reg) {
                case 0: e_fadd_d(b, d0, d0, 1); break;
                case 1: e_fmul_d(b, d0, d0, 1); break;
                case 4: e_fsub_d(b, d0, d0, 1); break;
                case 5: e_fsub_d(b, d0, 1, d0); break;
                case 6: e_fdiv_d(b, d0, d0, 1); break;
                case 7: e_fdiv_d(b, d0, 1, d0); break;
                }
            }
            emit_fp_mmio_guard_end(b, g);
            return 1;
        }
        return 0;
    }

    /* Register-register x87 ops */
    if (op == 0xD9) {
        if (reg == 0) { /* FLD ST(i) */
            int src_d = x87_get_rd(b, (uint8_t)((b->x87_top_rel + rm) & 7u));
            b->x87_top_rel = (uint8_t)((b->x87_top_rel - 1u) & 7u);
            int dst_d = x87_get_wo(b, b->x87_top_rel);
            if (dst_d != src_d)
                e_fmov_d(b, dst_d, src_d);
            return 1;
        }
        if (reg == 1) { /* FXCH ST(i) */
            if (rm != 0) {
                int d0 = x87_get_rw(b, b->x87_top_rel);
                int di = x87_get_rw(b, (uint8_t)((b->x87_top_rel + rm) & 7u));
                e_fmov_d(b, 0, d0);
                e_fmov_d(b, d0, di);
                e_fmov_d(b, di, 0);
            }
            return 1;
        }
        if (d->modrm == 0xE0 || d->modrm == 0xE1 || d->modrm == 0xFA) { /* FCHS/FABS/FSQRT */
            int d0 = x87_get_rw(b, b->x87_top_rel);
            if (d->modrm == 0xE0)      e_fneg_d(b, d0, d0);
            else if (d->modrm == 0xE1) e_fabs_d(b, d0, d0);
            else                       e_fsqrt_d(b, d0, d0);
            return 1;
        }
        if (d->modrm == 0xEE || d->modrm == 0xE8) { /* FLDZ / FLD1 */
            b->x87_top_rel = (uint8_t)((b->x87_top_rel - 1u) & 7u);
            int dst_d = x87_get_wo(b, b->x87_top_rel);
            if (d->modrm == 0xEE) e_fmov_d_xzr(b, dst_d);
            else                  e_fmov_d_one(b, dst_d);
            return 1;
        }
        return 0;
    }

    if (op == 0xDF && d->modrm == 0xE0) { /* FNSTSW AX */
        e_ldrh_off(b, R_W4, R_CTX, 0x32u);
        e_ldr_w_off(b, R_W5, R_CTX, 0x34u);
        if (b->x87_top_rel & 7u) {
            e_add_w_imm(b, R_W5, R_W5, b->x87_top_rel & 7u);
            e_and_w_imm7(b, R_W5, R_W5);
        }
        e_movz_w(b, R_W6, 0xC7FFu, 0);
        e_and_w(b, R_W4, R_W4, R_W6);
        e_orr_w_lsl(b, R_W4, R_W4, R_W5, 11);
        e_bfxil_lo16(b, x86_r(X86_EAX), R_W4);
        return 1;
    }

    if ((op == 0xDB || op == 0xDF) && (reg == 5 || reg == 6) && fuse != FUSE_EFLAGS) {
        /* FUCOMI/FCOMI (DB) and FUCOMIP/FCOMIP (DF) */
        int d0 = x87_get_rd(b, b->x87_top_rel);
        int di = x87_get_rd(b, (uint8_t)((b->x87_top_rel + rm) & 7u));
        if (op == 0xDF)
            b->x87_top_rel = (uint8_t)((b->x87_top_rel + 1u) & 7u);
        if (fuse == FUSE_NZCV)
            e_fcmp_d(b, d0, di);
        return 1;
    }

    if (op == 0xD8 || op == 0xDC || op == 0xDE) {
        if (op == 0xDE && reg == 3 && rm != 1)
            return 0;
        uint8_t r0 = b->x87_top_rel;
        uint8_t ri = (uint8_t)((r0 + rm) & 7u);
        if (reg == 2 || reg == 3) {
            int d0 = x87_get_rd(b, r0);
            int di = x87_get_rd(b, ri);
            e_fcmp_d(b, d0, di);
            emit_fp_store_sw_from_fcmp(b);
            int pops = (op == 0xDE && reg == 3) ? 2 : (reg == 3 || op == 0xDE) ? 1 : 0;
            if (pops)
                b->x87_top_rel = (uint8_t)((b->x87_top_rel + (uint8_t)pops) & 7u);
            return 1;
        }
        if (op == 0xD8) {
            int di = x87_get_rd(b, ri);
            int d0 = x87_get_rw(b, r0);
            switch (reg) {
            case 0: e_fadd_d(b, d0, d0, di); break;
            case 1: e_fmul_d(b, d0, d0, di); break;
            case 4: e_fsub_d(b, d0, d0, di); break;
            case 5: e_fsub_d(b, d0, di, d0); break;
            case 6: e_fdiv_d(b, d0, d0, di); break;
            case 7: e_fdiv_d(b, d0, di, d0); break;
            }
        } else {
            /* DC / DE: dest is ST(i); Intel swapped SUB/SUBR and DIV/DIVR */
            int d0 = x87_get_rd(b, r0);
            int di = x87_get_rw(b, ri);
            switch (reg) {
            case 0: e_fadd_d(b, di, di, d0); break;
            case 1: e_fmul_d(b, di, di, d0); break;
            case 4: e_fsub_d(b, di, d0, di); break; /* FSUBR(P): ST(0) - ST(i) */
            case 5: e_fsub_d(b, di, di, d0); break; /* FSUB(P):  ST(i) - ST(0) */
            case 6: e_fdiv_d(b, di, d0, di); break; /* FDIVR(P): ST(0) / ST(i) */
            case 7: e_fdiv_d(b, di, di, d0); break; /* FDIV(P):  ST(i) / ST(0) */
            }
            if (op == 0xDE)
                b->x87_top_rel = (uint8_t)((b->x87_top_rel + 1u) & 7u);
        }
        return 1;
    }

    if (op == 0xDD && (reg == 2 || reg == 3 || reg == 4 || reg == 5)) {
        /* FST / FSTP / FUCOM / FUCOMP ST(i) */
        uint8_t r0 = b->x87_top_rel;
        uint8_t ri = (uint8_t)((r0 + rm) & 7u);
        if (reg == 2 || reg == 3) {
            if (rm != 0) {
                int d0 = x87_get_rd(b, r0);
                int di = x87_get_wo(b, ri);
                e_fmov_d(b, di, d0);
            }
        } else {
            int d0 = x87_get_rd(b, r0);
            int di = x87_get_rd(b, ri);
            e_fcmp_d(b, d0, di);
            emit_fp_store_sw_from_fcmp(b);
        }
        if (reg == 3 || reg == 5)
            b->x87_top_rel = (uint8_t)((b->x87_top_rel + 1u) & 7u);
        return 1;
    }

    return 0;
}

/* Native SSE1 NEON lowering with block-local XMM0..XMM7 caching in V16..V23 */
static int try_emit_sse(EmitBuf *b, const KfcX86Insn *d, FlagUse fuse)
{
    if (d->addr_size != 4 || d->rep == X86_REP_NE || d->has_66)
        return 0;
    uint8_t op  = d->opcode;
    uint8_t mod = x86_mod(d);
    uint8_t reg = x86_reg(d);
    uint8_t rm  = x86_rm(d);

    int ss = (d->rep == X86_REP_E);
    int g = -1;

    if ((op == 0x2E || op == 0x2F) && !ss) { /* UCOMISS / COMISS */
        if (fuse == FUSE_EFLAGS)
            return 0;
        if (fuse == FUSE_NZCV) {
            int dst_v = xmm_get_rd(b, reg);
            int src_v;
            if (mod == 3) {
                src_v = xmm_get_rd(b, rm);
            } else {
                emit_ea(b, d, R_W3);
                emit_mem_rd(b, R_W4, R_W3, 4, is_known_ram_ea(d));
                e_fmov_s_w(b, 1, R_W4);
                src_v = 1;
            }
            e_fcmp_s(b, dst_v, src_v);
        }
        return 1;
    }

    if (op == 0x10 || op == 0x28) { /* MOVUPS/MOVAPS/MOVSS load */
        if (mod != 3) { emit_ea(b, d, R_W3); g = emit_fp_mmio_guard_begin(b, d); }
        if (ss) {
            if (mod == 3) {
                if (reg != rm) {
                    int src_v = xmm_get_rd(b, rm);
                    int dst_v = xmm_get_rw(b, reg);
                    e_ins_s(b, dst_v, 0, src_v, 0);
                }
            } else {
                int dst_v = xmm_get_wo(b, reg);
                e_ldr_s_uxtw(b, dst_v, R_MEM, R_W3); /* zeros upper 96 bits of Qd! */
            }
        } else {
            if (mod == 3) {
                if (reg != rm) {
                    int src_v = xmm_get_rd(b, rm);
                    int dst_v = xmm_get_wo(b, reg);
                    e_orr_16b(b, dst_v, src_v, src_v);
                }
            } else {
                int dst_v = xmm_get_wo(b, reg);
                e_ldr_q_uxtw(b, dst_v, R_MEM, R_W3);
            }
        }
        emit_fp_mmio_guard_end(b, g);
        return 1;
    }
    if (op == 0x11 || op == 0x29 || op == 0x2B) { /* MOVUPS/MOVAPS/MOVNTPS/MOVSS store */
        if (mod != 3) { emit_ea(b, d, R_W3); g = emit_fp_mmio_guard_begin(b, d); }
        if (ss) {
            if (mod == 3) {
                if (reg != rm) {
                    int src_v = xmm_get_rd(b, reg);
                    int dst_v = xmm_get_rw(b, rm);
                    e_ins_s(b, dst_v, 0, src_v, 0);
                }
            } else {
                int src_v = xmm_get_rd(b, reg);
                e_str_s_uxtw(b, src_v, R_MEM, R_W3);
            }
        } else {
            if (mod == 3) {
                if (reg != rm) {
                    int src_v = xmm_get_rd(b, reg);
                    int dst_v = xmm_get_wo(b, rm);
                    e_orr_16b(b, dst_v, src_v, src_v);
                }
            } else {
                int src_v = xmm_get_rd(b, reg);
                e_str_q_uxtw(b, src_v, R_MEM, R_W3);
            }
        }
        emit_fp_mmio_guard_end(b, g);
        return 1;
    }
    if (op == 0x58 || op == 0x59 || op == 0x5C || op == 0x5E || op == 0x51) {
        if (!ss && op == 0x51)
            return 0; /* SQRTPS -> fallback */
        if (mod != 3) { emit_ea(b, d, R_W3); g = emit_fp_mmio_guard_begin(b, d); }
        if (ss) {
            int src_v;
            if (mod == 3) src_v = xmm_get_rd(b, rm);
            else          { e_ldr_s_uxtw(b, 1, R_MEM, R_W3); src_v = 1; }
            int dst_v = xmm_get_rw(b, reg); /* scalar ops preserve lanes 1..3 */
            if (op == 0x51)      e_fsqrt_s(b, 0, src_v);
            else if (op == 0x58) e_fadd_s(b, 0, dst_v, src_v);
            else if (op == 0x59) e_fmul_s(b, 0, dst_v, src_v);
            else if (op == 0x5C) e_fsub_s(b, 0, dst_v, src_v);
            else                 e_fdiv_s(b, 0, dst_v, src_v);
            e_ins_s(b, dst_v, 0, 0, 0);
        } else {
            int src_v;
            if (mod == 3) src_v = xmm_get_rd(b, rm);
            else          { e_ldr_q_uxtw(b, 1, R_MEM, R_W3); src_v = 1; }
            int dst_v = xmm_get_rw(b, reg);
            if (op == 0x58)      e_fadd_4s(b, dst_v, dst_v, src_v);
            else if (op == 0x59) e_fmul_4s(b, dst_v, dst_v, src_v);
            else if (op == 0x5C) e_fsub_4s(b, dst_v, dst_v, src_v);
            else                 e_fdiv_4s(b, dst_v, dst_v, src_v);
        }
        emit_fp_mmio_guard_end(b, g);
        return 1;
    }
    if (!ss && (op == 0x54 || op == 0x56 || op == 0x57)) { /* ANDPS/ORPS/XORPS */
        if (op == 0x57 && mod == 3 && reg == rm) {
            int dst_v = xmm_get_wo(b, reg);
            e_eor_16b(b, dst_v, dst_v, dst_v);
            return 1;
        }
        if (mod != 3) { emit_ea(b, d, R_W3); g = emit_fp_mmio_guard_begin(b, d); }
        int src_v;
        if (mod == 3) src_v = xmm_get_rd(b, rm);
        else          { e_ldr_q_uxtw(b, 1, R_MEM, R_W3); src_v = 1; }
        int dst_v = xmm_get_rw(b, reg);
        if (op == 0x54)      e_and_16b(b, dst_v, dst_v, src_v);
        else if (op == 0x56) e_orr_16b(b, dst_v, dst_v, src_v);
        else                 e_eor_16b(b, dst_v, dst_v, src_v);
        emit_fp_mmio_guard_end(b, g);
        return 1;
    }
    if (!ss && (op == 0x14 || op == 0x15)) { /* UNPCKLPS / UNPCKHPS */
        if (mod != 3) { emit_ea(b, d, R_W3); g = emit_fp_mmio_guard_begin(b, d); }
        int src_v;
        if (mod == 3) src_v = xmm_get_rd(b, rm);
        else          { e_ldr_q_uxtw(b, 1, R_MEM, R_W3); src_v = 1; }
        int dst_v = xmm_get_rw(b, reg);
        if (op == 0x14) e_zip1_4s(b, dst_v, dst_v, src_v);
        else            e_zip2_4s(b, dst_v, dst_v, src_v);
        emit_fp_mmio_guard_end(b, g);
        return 1;
    }
    if (!ss && op == 0x12) { /* MOVHLPS xmm, xmm (mod=3) / MOVLPS xmm, m64 (mod!=3) */
        if (mod == 3) {
            int src_v = xmm_get_rd(b, rm);
            int dst_v = xmm_get_rw(b, reg);
            e_ins_d(b, dst_v, 0, src_v, 1);
        } else {
            emit_ea(b, d, R_W3);
            g = emit_fp_mmio_guard_begin(b, d);
            e_ldr_d_uxtw(b, 0, R_MEM, R_W3);
            int dst_v = xmm_get_rw(b, reg);
            e_ins_d(b, dst_v, 0, 0, 0);
            emit_fp_mmio_guard_end(b, g);
        }
        return 1;
    }
    if (!ss && op == 0x13 && mod != 3) { /* MOVLPS m64, xmm */
        emit_ea(b, d, R_W3);
        g = emit_fp_mmio_guard_begin(b, d);
        int src_v = xmm_get_rd(b, reg);
        e_str_d_uxtw(b, src_v, R_MEM, R_W3);
        emit_fp_mmio_guard_end(b, g);
        return 1;
    }
    if (!ss && op == 0x16) { /* MOVLHPS xmm, xmm (mod=3) / MOVHPS xmm, m64 (mod!=3) */
        if (mod == 3) {
            int src_v = xmm_get_rd(b, rm);
            int dst_v = xmm_get_rw(b, reg);
            e_ins_d(b, dst_v, 1, src_v, 0);
        } else {
            emit_ea(b, d, R_W3);
            g = emit_fp_mmio_guard_begin(b, d);
            e_ldr_d_uxtw(b, 0, R_MEM, R_W3);
            int dst_v = xmm_get_rw(b, reg);
            e_ins_d(b, dst_v, 1, 0, 0);
            emit_fp_mmio_guard_end(b, g);
        }
        return 1;
    }
    if (!ss && op == 0x17 && mod != 3) { /* MOVHPS m64, xmm */
        emit_ea(b, d, R_W3);
        g = emit_fp_mmio_guard_begin(b, d);
        int src_v = xmm_get_rd(b, reg);
        e_ins_d(b, 0, 0, src_v, 1);
        e_str_d_uxtw(b, 0, R_MEM, R_W3);
        emit_fp_mmio_guard_end(b, g);
        return 1;
    }
    if (!ss && op == 0xC6) { /* SHUFPS xmm, xmm/m128, imm8 */
        uint8_t imm = (uint8_t)d->imm;
        /* Fast path: same-register lane broadcast (0x00, 0x55, 0xAA, 0xFF) -> 1 NEON DUP! */
        if (mod == 3 && reg == rm &&
            (imm == 0x00u || imm == 0x55u || imm == 0xAAu || imm == 0xFFu)) {
            int dst_v = xmm_get_rw(b, reg);
            e_dup_4s(b, dst_v, dst_v, (int)(imm & 3u));
            return 1;
        }
        if (mod != 3) { emit_ea(b, d, R_W3); g = emit_fp_mmio_guard_begin(b, d); }
        int src_v;
        if (mod == 3) src_v = xmm_get_rd(b, rm);
        else          { e_ldr_q_uxtw(b, 1, R_MEM, R_W3); src_v = 1; }
        int dst_v = xmm_get_rw(b, reg);
        e_ins_s(b, 2, 0, dst_v, (int)((imm >> 0) & 3u));
        e_ins_s(b, 2, 1, dst_v, (int)((imm >> 2) & 3u));
        e_ins_s(b, 2, 2, src_v, (int)((imm >> 4) & 3u));
        e_ins_s(b, 2, 3, src_v, (int)((imm >> 6) & 3u));
        e_orr_16b(b, dst_v, 2, 2);
        emit_fp_mmio_guard_end(b, g);
        return 1;
    }
    return 0;
}

/* Native 64-bit ARM64 NEON lowering for MMX (WMVDEC/WMADEC + blitters) */
static int try_emit_mmx(EmitBuf *b, const KfcX86Insn *d)
{
    if (d->addr_size != 4 || d->has_66 || d->rep)
        return 0;
    uint8_t op  = d->opcode;
    uint8_t mod = x86_mod(d);
    uint8_t reg = x86_reg(d);
    uint8_t rm  = x86_rm(d);

    uint32_t dst_off = 0x80u + (uint32_t)reg * 8u;
    uint32_t rm_off  = 0x80u + (uint32_t)rm  * 8u;

    /* MOVD mm, r/m32 (zero-extends to 64 bits via ARM64 FMOV S0, W4) */
    if (op == 0x6E) {
        emit_rm_rd(b, d, R_W4, 4, 0);
        e_fmov_s_w(b, 0, R_W4);
        e_str_d_off(b, 0, R_CTX, dst_off);
        return 1;
    }
    /* MOVD r/m32, mm */
    if (op == 0x7E) {
        e_ldr_s_off(b, 0, R_CTX, dst_off);
        e_fmov_w_s(b, R_W4, 0);
        emit_rm_wr(b, d, R_W4, 4, 0);
        return 1;
    }
    /* MOVQ mm, mm/m64 */
    if (op == 0x6F) {
        if (mod == 3) {
            e_ldr_d_off(b, 0, R_CTX, rm_off);
            e_str_d_off(b, 0, R_CTX, dst_off);
        } else {
            emit_ea(b, d, R_W3);
            int g = emit_fp_mmio_guard_begin(b, d);
            e_ldr_d_uxtw(b, 0, R_MEM, R_W3);
            e_str_d_off(b, 0, R_CTX, dst_off);
            emit_fp_mmio_guard_end(b, g);
        }
        return 1;
    }
    /* MOVQ / MOVNTQ mm/m64, mm */
    if (op == 0x7F || op == 0xE7) {
        if (mod == 3) {
            if (op == 0xE7) return 0;
            e_ldr_d_off(b, 0, R_CTX, dst_off);
            e_str_d_off(b, 0, R_CTX, rm_off);
        } else {
            emit_ea(b, d, R_W3);
            int g = emit_fp_mmio_guard_begin(b, d);
            e_ldr_d_off(b, 0, R_CTX, dst_off);
            e_str_d_uxtw(b, 0, R_MEM, R_W3);
            emit_fp_mmio_guard_end(b, g);
        }
        return 1;
    }
    /* PSRL/PSRA/PSLL W/D/Q by imm8 (0F 71/72/73) */
    if (op == 0x71 || op == 0x72 || op == 0x73) {
        if (mod != 3) return 0;
        if (reg != 2 && reg != 6 && !(reg == 4 && op != 0x73))
            return 0;
        uint32_t cnt = d->imm & 0xFFu;
        if (cnt == 0)
            return 1;
        e_ldr_d_off(b, 0, R_CTX, rm_off);
        if (op == 0x71) { /* 16-bit 4H */
            if (reg == 2) {
                if (cnt >= 16) e_fmov_d_xzr(b, 0);
                else           e_vushr_imm(b, 32, (int)cnt, 0, 0);
            } else if (reg == 4) {
                e_vsshr_imm(b, 32, (cnt >= 16) ? 16 : (int)cnt, 0, 0);
            } else {
                if (cnt >= 16) e_fmov_d_xzr(b, 0);
                else           e_vshl_imm(b, 16, (int)cnt, 0, 0);
            }
        } else if (op == 0x72) { /* 32-bit 2S */
            if (reg == 2) {
                if (cnt >= 32) e_fmov_d_xzr(b, 0);
                else           e_vushr_imm(b, 64, (int)cnt, 0, 0);
            } else if (reg == 4) {
                e_vsshr_imm(b, 64, (cnt >= 32) ? 32 : (int)cnt, 0, 0);
            } else {
                if (cnt >= 32) e_fmov_d_xzr(b, 0);
                else           e_vshl_imm(b, 32, (int)cnt, 0, 0);
            }
        } else { /* 64-bit D */
            if (reg == 2) {
                if (cnt >= 64) e_fmov_d_xzr(b, 0);
                else           e_dushr_imm(b, (int)cnt, 0, 0);
            } else {
                if (cnt >= 64) e_fmov_d_xzr(b, 0);
                else           e_dshl_imm(b, (int)cnt, 0, 0);
            }
        }
        e_str_d_off(b, 0, R_CTX, rm_off);
        return 1;
    }

    /* Fast idiom: PXOR mm, mm -> zero */
    if (op == 0xEF && mod == 3 && reg == rm) {
        e_fmov_d_xzr(b, 0);
        e_str_d_off(b, 0, R_CTX, dst_off);
        return 1;
    }

    /* Binary MMX ops: dst = op(mm[reg], mm/m64) */
    switch (op) {
    case 0x60: case 0x61: case 0x62:
    case 0x63: case 0x64: case 0x65: case 0x66: case 0x67:
    case 0x68: case 0x69: case 0x6A: case 0x6B:
    case 0x74: case 0x75: case 0x76:
    case 0xD5: case 0xD8: case 0xD9: case 0xDA: case 0xDB: case 0xDC: case 0xDD: case 0xDE: case 0xDF:
    case 0xE0: case 0xE3: case 0xE4: case 0xE5: case 0xE8: case 0xE9: case 0xEA: case 0xEB: case 0xEC: case 0xED: case 0xEE: case 0xEF:
    case 0xF5: case 0xF8: case 0xF9: case 0xFA: case 0xFC: case 0xFD: case 0xFE:
        break;
    default:
        return 0;
    }

    int g = -1;
    if (mod != 3) {
        emit_ea(b, d, R_W3);
        g = emit_fp_mmio_guard_begin(b, d);
        e_ldr_d_uxtw(b, 1, R_MEM, R_W3);
    } else {
        e_ldr_d_off(b, 1, R_CTX, rm_off);
    }
    e_ldr_d_off(b, 0, R_CTX, dst_off);

    switch (op) {
    case 0x60: case 0x61: case 0x62: e_zip1_64(b, op - 0x60, 0, 0, 1); break;
    case 0x68: case 0x69: case 0x6A: e_zip2_64(b, op - 0x68, 0, 0, 1); break;
    case 0x63: e_ins_d1_d0(b, 0, 1); e_sqxtn_8b(b, 0, 0); break;
    case 0x67: e_ins_d1_d0(b, 0, 1); e_sqxtun_8b(b, 0, 0); break;
    case 0x6B: e_ins_d1_d0(b, 0, 1); e_sqxtn_4h(b, 0, 0); break;
    case 0x64: case 0x65: case 0x66: e_cmgt_64(b, op - 0x64, 0, 0, 1); break;
    case 0x74: case 0x75: case 0x76: e_cmeq_64(b, op - 0x74, 0, 0, 1); break;
    case 0xDB: e_and_8b(b, 0, 0, 1); break;
    case 0xDF: e_bic_8b(b, 0, 1, 0); break; /* (~dst) & src */
    case 0xEB: e_orr_8b(b, 0, 0, 1); break;
    case 0xEF: e_eor_8b(b, 0, 0, 1); break;
    case 0xFC: case 0xFD: case 0xFE: e_vadd_64(b, op - 0xFC, 0, 0, 1); break;
    case 0xF8: case 0xF9: case 0xFA: e_vsub_64(b, op - 0xF8, 0, 0, 1); break;
    case 0xEC: case 0xED: e_sqadd_64(b, op - 0xEC, 0, 0, 1); break;
    case 0xDC: case 0xDD: e_uqadd_64(b, op - 0xDC, 0, 0, 1); break;
    case 0xE8: case 0xE9: e_sqsub_64(b, op - 0xE8, 0, 0, 1); break;
    case 0xD8: case 0xD9: e_uqsub_64(b, op - 0xD8, 0, 0, 1); break;
    case 0xD5: e_vmul_4h(b, 0, 0, 1); break;
    case 0xE5: e_smull_4s(b, 0, 0, 1); e_shrn_4h_16(b, 0, 0); break;
    case 0xE4: e_umull_4s(b, 0, 0, 1); e_shrn_4h_16(b, 0, 0); break;
    case 0xF5: e_smull_4s(b, 0, 0, 1); e_addp_4s(b, 0, 0, 0); break;
    case 0xE0: e_urhadd_64(b, 0, 0, 0, 1); break;
    case 0xE3: e_urhadd_64(b, 1, 0, 0, 1); break;
    case 0xEA: e_smin_4h(b, 0, 0, 1); break;
    case 0xEE: e_smax_4h(b, 0, 0, 1); break;
    case 0xDA: e_umin_8b(b, 0, 0, 1); break;
    case 0xDE: e_umax_8b(b, 0, 0, 1); break;
    default: break;
    }

    e_str_d_off(b, 0, R_CTX, dst_off);
    emit_fp_mmio_guard_end(b, g);
    return 1;
}

/* =========================================================================
 * Basic-block compiler
 * ========================================================================= */

static int is_block_terminator(const KfcX86Insn *d)
{
    uint8_t op = d->opcode;
    if (d->map == 0) {
        if (op >= 0x70 && op <= 0x7F) return 1; /* Jcc rel8 */
        if (op == 0xC2 || op == 0xC3 || op == 0xCA || op == 0xCB || op == 0xCF) return 1; /* RET */
        if (op == 0xE0 || op == 0xE1 || op == 0xE2 || op == 0xE3) return 1; /* LOOP/JECXZ */
        if (op == 0xE8 || op == 0xE9 || op == 0xEA || op == 0xEB) return 1; /* CALL/JMP */
        if (op == 0xCD) return 1; /* INT */
        if (op == 0xFF && (x86_reg(d) == 2 || x86_reg(d) == 4)) return 1; /* CALL/JMP rm */
        return 0;
    }
    if (op >= 0x80 && op <= 0x8F) return 1; /* Jcc relv */
    return 0;
}

static uint32_t compile_block_locked(uint32_t entry_va)
{
    uint32_t existing = __atomic_load_n(&s_va_table[entry_va - s_code_lo], __ATOMIC_ACQUIRE);
    if (existing)
        return existing;

    /* 1. Decode basic block (up to KFC_JIT_MAX_BLOCK instructions) */
    KfcX86Insn insns[KFC_JIT_MAX_BLOCK];
    int n = 0;
    uint32_t cur_va = entry_va;
    const uint8_t *ram = (const uint8_t *)(uintptr_t)g_xbox_mem_offset;

    while (n < KFC_JIT_MAX_BLOCK && cur_va >= s_code_lo && cur_va < s_code_hi) {
        if (n > 0 && kfc_hooks_is_hooked_va(cur_va))
            break;
        int len = kfc_x86_decode(ram + cur_va, 15, cur_va, &insns[n]);
        if (len <= 0)
            break;
        cur_va += (uint32_t)len;
        int term = is_block_terminator(&insns[n]);
        int hooked = kfc_hooks_is_hooked_va(insns[n].va);
        n++;
        if (hooked)
            break;
        if (term) {
            /* Keep consecutive Jcc's after a single CMP inside the same block! */
            if (n < KFC_JIT_MAX_BLOCK && cur_va < s_code_hi && !kfc_hooks_is_hooked_va(cur_va)) {
                KfcX86Insn peek;
                if (kfc_x86_decode(ram + cur_va, 15, cur_va, &peek) > 0 &&
                    ((insns[n - 1].map == 0 && insns[n - 1].opcode >= 0x70 && insns[n - 1].opcode <= 0x7F) ||
                     (insns[n - 1].map == 1 && insns[n - 1].opcode >= 0x80 && insns[n - 1].opcode <= 0x8F)) &&
                    ((peek.map == 0 && peek.opcode >= 0x70 && peek.opcode <= 0x7F) ||
                     (peek.map == 1 && peek.opcode >= 0x80 && peek.opcode <= 0x8F))) {
                    continue;
                }
            }
            break;
        }
    }

    if (n == 0)
        return 0;

    /* 2. Backward flag liveness analysis */
    FlagUse  fuse[KFC_JIT_MAX_BLOCK];
    NzcvKind consumer_kind[KFC_JIT_MAX_BLOCK];
    memset(consumer_kind, 0, sizeof consumer_kind);

    /* Determine whether flags may be live after ANY exit of this block */
    int live_eflags = 0;
    {
        for (int k = 0; k < n; k++) {
            const KfcX86Insn *dk = &insns[k];
            if ((dk->map == 0 && dk->opcode >= 0x70 && dk->opcode <= 0x7F) ||
                (dk->map == 1 && dk->opcode >= 0x80 && dk->opcode <= 0x8F)) {
                uint32_t k_next = dk->va + dk->len;
                uint32_t k_tgt  = k_next + (dk->map == 0 ? (uint32_t)(int32_t)(int8_t)dk->imm : dk->imm);
                if (target_reads_flags(k_tgt))
                    live_eflags = 1;
            }
        }
        const KfcX86Insn *last = &insns[n - 1];
        uint8_t op = last->opcode;
        int is_ret  = (last->map == 0 && (op == 0xC2 || op == 0xC3));
        int is_call = (last->map == 0 && (op == 0xE8 || (op == 0xFF && x86_reg(last) == 2)));
        int is_jmp_rel = (last->map == 0 && (op == 0xE9 || op == 0xEB));
        int is_jcc = ((last->map == 0 && op >= 0x70 && op <= 0x7F) ||
                      (last->map == 1 && op >= 0x80 && op <= 0x8F));
        if (is_ret) {
            live_eflags = 1; /* CRT helpers (e.g. sub_0020E690 -> acos/asin) return flags in EFLAGS! */
        } else if (is_call) {
            if (op == 0xE8 && last->op_size == 4) {
                uint32_t tgt = cur_va + last->imm;
                live_eflags |= target_reads_flags(tgt);
            } else {
                live_eflags = 1;
            }
        } else if (is_jmp_rel) {
            uint32_t tgt = cur_va + (op == 0xEB ? (uint32_t)(int32_t)(int8_t)last->imm : last->imm);
            live_eflags |= target_reads_flags(tgt);
        } else if (is_jcc) {
            live_eflags |= target_reads_flags(cur_va);
        } else if (last->map == 0 && op == 0xFF && x86_reg(last) == 4) {
            live_eflags = 1; /* indirect jmp (switch table / tail call) */
        } else {
            live_eflags |= target_reads_flags(cur_va);
        }
    }

    /* Backward liveness tracking CF separately from non-CF flags (ZF/SF/OF/PF/AF)
     * so INC/DEC kills non-CF liveness on preceding ADD/SUB/CMP in hot loops! */
    int need_noncf = live_eflags;
    int need_cf    = live_eflags;
    for (int i = n - 1; i >= 0; i--) {
        const KfcX86Insn *d = &insns[i];
        fuse[i] = (need_noncf || need_cf) ? FUSE_EFLAGS : FUSE_DEAD;
        int is_cc = ((d->map == 0 && d->opcode >= 0x70 && d->opcode <= 0x7F) ||
                     (d->map == 1 && ((d->opcode >= 0x40 && d->opcode <= 0x4F) ||
                                      (d->opcode >= 0x80 && d->opcode <= 0x8F) ||
                                      (d->opcode >= 0x90 && d->opcode <= 0x9F))));
        if (is_cc) {
            uint8_t cc = d->opcode & 0xFu;
            if (cc == 0x2 || cc == 0x3) {
                need_cf = 1;
            } else if (cc == 0x6 || cc == 0x7) {
                need_cf = 1;
                need_noncf = 1;
            } else {
                need_noncf = 1;
            }
            if ((d->map == 0 && d->opcode >= 0x70 && d->opcode <= 0x7F) ||
                (d->map == 1 && d->opcode >= 0x80 && d->opcode <= 0x8F)) {
                uint32_t j_tgt = (d->va + d->len) +
                    (d->map == 0 ? (uint32_t)(int32_t)(int8_t)d->imm : d->imm);
                if (target_reads_flags(j_tgt)) {
                    need_noncf = 1;
                    need_cf = 1;
                }
            }
        } else if (insn_adc_sbb32_kind(d) != 0) {
            need_cf = 1;
            need_noncf = 0;
        } else if (insn_reads_flags(d)) {
            need_noncf = 1;
            need_cf = 1;
        } else if (insn_clobbers_all_arith_flags(d)) {
            need_noncf = 0;
            need_cf = 0;
        } else if (insn_is_incdec(d)) {
            need_noncf = 0;
        }
    }

    /* Refine NZCV producer -> consumer chains: whenever an eligible producer
     * feeds ONLY NZCV-compatible Jcc/SETcc/CMOVcc/ADC/SBB before the next clobber or
     * dead exit, promote it from FUSE_EFLAGS to FUSE_NZCV! */
    for (int i = 0; i < n; i++) {
        NzcvKind kind = insn_nzcv_kind(&insns[i]);
        if (kind == NZCV_NONE || fuse[i] == FUSE_DEAD)
            continue;
        /* Walk forward from i+1 until flags are clobbered or block ends */
        int ok = 1;
        int saw_consumer = 0;
        int clobbered = 0;
        for (int j = i + 1; j < n; j++) {
            const KfcX86Insn *dj = &insns[j];
            if (insn_reads_flags(dj)) {
                int as32 = insn_adc_sbb32_kind(dj);
                if (as32 != 0) {
                    if (fuse[j] == FUSE_DEAD &&
                        ((as32 == 2 && kind == NZCV_ADD) ||
                         (as32 == 3 && kind == NZCV_SUB))) {
                        saw_consumer = 1;
                        clobbered = 1; /* ADC/SBB overwrites all arith flags */
                        break;
                    }
                    ok = 0;
                    break;
                }
                int is_jcc = ((dj->map == 0 && dj->opcode >= 0x70 && dj->opcode <= 0x7F) ||
                              (dj->map == 1 && dj->opcode >= 0x80 && dj->opcode <= 0x8F));
                int is_set = (dj->map == 1 && dj->opcode >= 0x90 && dj->opcode <= 0x9F);
                int is_cmov = (dj->map == 1 && dj->opcode >= 0x40 && dj->opcode <= 0x4F && dj->op_size == 4);
                if ((is_jcc || is_set || is_cmov) &&
                    map_x86_cc_to_a64(dj->opcode & 0xFu, kind) >= 0) {
                    if (is_jcc) {
                        uint32_t j_tgt = (dj->va + dj->len) +
                            (dj->map == 0 ? (uint32_t)(int32_t)(int8_t)dj->imm : dj->imm);
                        if (target_reads_flags(j_tgt)) {
                            ok = 0;
                            break;
                        }
                    }
                    saw_consumer = 1;
                    /* Check if dj itself could clobber NZCV for a later consumer */
                    if (!insn_preserves_nzcv_natively(dj)) {
                        if (j + 1 < n && fuse[j] != FUSE_DEAD) { ok = 0; break; }
                        if (j + 1 == n && live_eflags) { ok = 0; break; }
                    }
                    continue;
                }
                ok = 0;
                break;
            }
            if (insn_clobbers_all_arith_flags(dj)) {
                clobbered = 1;
                break;
            }
            if (!insn_preserves_nzcv_natively(dj)) {
                ok = 0;
                break;
            }
        }
        if (ok && saw_consumer && !clobbered && live_eflags)
            ok = 0;
        if (ok && saw_consumer) {
            fuse[i] = FUSE_NZCV;
            for (int j = i + 1; j < n; j++) {
                const KfcX86Insn *dj = &insns[j];
                if (insn_reads_flags(dj)) {
                    consumer_kind[j] = kind;
                    if (insn_adc_sbb32_kind(dj) != 0)
                        break;
                }
                if (insn_clobbers_all_arith_flags(dj))
                    break;
            }
        }
    }

    /* 3. Emit ARM64 instructions into temporary buffer, then commit atomically */
    uint32_t code_buf[4096];
    /* Peek aligned base_off for PC-relative B/BL; exact byte_len is verified on reserve. */
    size_t saved_used = s_jit_mem.used;
    size_t block_off = (saved_used + 3u) & ~3u;
    if (block_off >= s_jit_mem.capacity)
        return 0;

    EmitBuf b;
    memset(&b, 0, sizeof b);
    b.words    = code_buf;
    b.cap      = 4096;
    b.base_off = block_off;
    int terminated = 0;

    for (int i = 0; i < n; i++) {
        const KfcX86Insn *d = &insns[i];
        uint8_t op = d->opcode;
        int sz = d->op_size;
        uint32_t next_va = d->va + d->len;

        if (kfc_hooks_is_hooked_va(d->va)) {
            emit_fallback_call(&b, d->va, 1);
            terminated = 1;
            break;
        }

        /* Quick rejection of 16-bit addressing or LOCK -> exact interpreter fallback */
        if (d->addr_size != 4 || d->lock) {
            emit_fallback_call(&b, d->va, is_block_terminator(d));
            if (is_block_terminator(d)) { terminated = 1; break; }
            continue;
        }

        int emitted = 0;

        if (d->map == 0) {
            /* 0x00..0x3F: Standard ALU (including native FUSE_EFLAGS & 32-bit ADC/SBB) */
            if (op < 0x40 && (op & 7u) <= 5) {
                uint8_t kind = op & 7u;
                int alu_id = (op >> 3) & 7;
                int opsz = (kind & 1u) ? sz : 1;
                int can_alu = (alu_id != 2 && alu_id != 3) ||
                              (opsz == 4 && fuse[i] == FUSE_DEAD &&
                               ((alu_id == 2 && consumer_kind[i] == NZCV_ADD) ||
                                (alu_id == 3 && consumer_kind[i] == NZCV_SUB)));
                if (can_alu) {
                    if (kind < 4) {
                        if ((kind & 2u) == 0) { /* rm, reg */
                            emit_rm_rd(&b, d, R_W4, opsz, 1);
                            emit_reg_rd(&b, R_W5, x86_reg(d), opsz);
                            if (try_emit_alu_op(&b, alu_id, R_W4, R_W4, R_W5, opsz, fuse[i], consumer_kind[i])) {
                                if (alu_id != 7) emit_rm_wr(&b, d, R_W4, opsz, 1);
                                emitted = 1;
                            }
                        } else { /* reg, rm */
                            emit_reg_rd(&b, R_W4, x86_reg(d), opsz);
                            emit_rm_rd(&b, d, R_W5, opsz, 0);
                            if (try_emit_alu_op(&b, alu_id, R_W4, R_W4, R_W5, opsz, fuse[i], consumer_kind[i])) {
                                if (alu_id != 7) emit_reg_wr(&b, x86_reg(d), R_W4, opsz);
                                emitted = 1;
                            }
                        }
                    } else { /* AL/EAX, imm */
                        emit_reg_rd(&b, R_W4, X86_EAX, opsz);
                        e_imm32(&b, R_W5, d->imm);
                        if (try_emit_alu_op(&b, alu_id, R_W4, R_W4, R_W5, opsz, fuse[i], consumer_kind[i])) {
                            if (alu_id != 7) emit_reg_wr(&b, X86_EAX, R_W4, opsz);
                            emitted = 1;
                        }
                    }
                }
            }
            /* 0x40..0x4F: INC/DEC r32 (dead, NZCV_INCDEC, or native FUSE_EFLAGS) */
            else if (op >= 0x40 && op <= 0x4F && sz == 4) {
                int r = x86_r(op & 7u);
                if (fuse[i] != FUSE_DEAD) {
                    if (fuse[i] == FUSE_EFLAGS)
                        e_mov_w(&b, R_X17, r);
                    if (op < 0x48) e_adds_w_imm(&b, r, r, 1);
                    else           e_subs_w_imm(&b, r, r, 1);
                    if (fuse[i] == FUSE_EFLAGS) {
                        e_mov_w(&b, R_W4, r);
                        e_bl_to(&b, s_eflags_incdec_off);
                    }
                } else {
                    if (op < 0x48) e_add_w_imm(&b, r, r, 1);
                    else           e_sub_w_imm(&b, r, r, 1);
                }
                emitted = 1;
            }
            /* 0x50..0x5F: PUSH/POP r32 */
            else if (op >= 0x50 && op <= 0x57 && sz == 4) {
                emit_push32(&b, x86_r(op & 7u));
                emitted = 1;
            } else if (op >= 0x58 && op <= 0x5F && sz == 4) {
                emit_pop32(&b, x86_r(op & 7u));
                emitted = 1;
            }
            /* 0x68 / 0x6A: PUSH imm32 / imm8 */
            else if ((op == 0x68 || op == 0x6A) && sz == 4) {
                uint32_t imm = (op == 0x6A) ? (uint32_t)(int32_t)(int8_t)d->imm : d->imm;
                e_imm32(&b, R_W0, imm);
                emit_push32(&b, R_W0);
                emitted = 1;
            }
            /* 0x69 / 0x6B: IMUL r32, rm32, imm (flags dead) */
            else if ((op == 0x69 || op == 0x6B) && sz == 4 && fuse[i] == FUSE_DEAD) {
                emit_rm_rd(&b, d, R_W4, 4, 0);
                uint32_t imm = (op == 0x6B) ? (uint32_t)(int32_t)(int8_t)d->imm : d->imm;
                e_imm32(&b, R_W5, imm);
                e_mul_w(&b, x86_r(x86_reg(d)), R_W4, R_W5);
                emitted = 1;
            }
            /* 0x70..0x7F: Jcc rel8 (hardware NZCV or native ctx->eflags) */
            else if (op >= 0x70 && op <= 0x7F) {
                uint32_t target = next_va + (uint32_t)(int32_t)(int8_t)d->imm;
                int a64_cc = (consumer_kind[i] != NZCV_NONE)
                             ? map_x86_cc_to_a64(op & 0xFu, consumer_kind[i]) : -1;
                if (a64_cc >= 0) {
                    size_t skip_br_idx = b.len;
                    emit(&b, 0);
                    emit_direct_jump(&b, d->va, target);
                    int32_t skip_bytes = (int32_t)((b.len - skip_br_idx) * 4u);
                    b.words[skip_br_idx] = enc_bcond(a64_cc ^ 1, skip_bytes);
                } else {
                    emit_eflags_jcc(&b, op & 0xFu, d->va, target);
                }
                emitted = 1;
            }
            /* 0x80..0x83: Grp1 ALU rm, imm (including native FUSE_EFLAGS & 32-bit ADC/SBB) */
            else if (op >= 0x80 && op <= 0x83) {
                int alu_id = x86_reg(d);
                int opsz = (op == 0x80 || op == 0x82) ? 1 : sz;
                int can_alu = (alu_id != 2 && alu_id != 3) ||
                              (opsz == 4 && fuse[i] == FUSE_DEAD &&
                               ((alu_id == 2 && consumer_kind[i] == NZCV_ADD) ||
                                (alu_id == 3 && consumer_kind[i] == NZCV_SUB)));
                if (can_alu) {
                    uint32_t imm = (op == 0x83) ? (uint32_t)(int32_t)(int8_t)d->imm : d->imm;
                    emit_rm_rd(&b, d, R_W4, opsz, 1);
                    e_imm32(&b, R_W5, imm);
                    if (try_emit_alu_op(&b, alu_id, R_W4, R_W4, R_W5, opsz, fuse[i], consumer_kind[i])) {
                        if (alu_id != 7) emit_rm_wr(&b, d, R_W4, opsz, 1);
                        emitted = 1;
                    }
                }
            }
            /* 0x84 / 0x85 / 0xA8 / 0xA9: TEST (dead, NZCV, or native FUSE_EFLAGS) */
            else if (op == 0x84 || op == 0x85 || op == 0xA8 || op == 0xA9) {
                int opsz = (op == 0x84 || op == 0xA8) ? 1 : sz;
                if (op == 0x84 || op == 0x85) {
                    emit_rm_rd(&b, d, R_W4, opsz, 0);
                    emit_reg_rd(&b, R_W5, x86_reg(d), opsz);
                } else {
                    emit_reg_rd(&b, R_W4, X86_EAX, opsz);
                    e_imm32(&b, R_W5, d->imm);
                }
                if (fuse[i] != FUSE_DEAD) {
                    e_and_w(&b, R_W4, R_W4, R_W5);
                    if (opsz != 4) {
                        e_lsl_imm(&b, R_W6, R_W4, opsz == 1 ? 24 : 16);
                        e_cmp_w_imm(&b, R_W6, 0);
                    } else {
                        e_cmp_w_imm(&b, R_W4, 0);
                    }
                    if (fuse[i] == FUSE_EFLAGS)
                        e_bl_to(&b, s_eflags_logic_off);
                }
                emitted = 1;
            }
            /* 0x88..0x8B: MOV rm,reg / reg,rm */
            else if (op == 0x88 || op == 0x89) {
                int opsz = (op == 0x88) ? 1 : sz;
                emit_reg_rd(&b, R_W4, x86_reg(d), opsz);
                emit_rm_wr(&b, d, R_W4, opsz, 0);
                emitted = 1;
            } else if (op == 0x8A || op == 0x8B) {
                int opsz = (op == 0x8A) ? 1 : sz;
                emit_rm_rd(&b, d, R_W4, opsz, 0);
                emit_reg_wr(&b, x86_reg(d), R_W4, opsz);
                emitted = 1;
            }
            /* 0x8D: LEA (compute into scratch W4 so dst never aliases SIB base/idx!) */
            else if (op == 0x8D && sz == 4) {
                emit_ea(&b, d, R_W4);
                e_mov_w(&b, x86_r(x86_reg(d)), R_W4);
                emitted = 1;
            }
            /* 0x90: NOP */
            else if (op == 0x90) {
                emitted = 1;
            }
            /* 0x98 / 0x99: CWDE / CDQ */
            else if (op == 0x98 && sz == 4) {
                e_sxth(&b, x86_r(X86_EAX), x86_r(X86_EAX));
                emitted = 1;
            } else if (op == 0x99 && sz == 4) {
                e_asr_imm(&b, x86_r(X86_EDX), x86_r(X86_EAX), 31);
                emitted = 1;
            }
            /* 0xA0..0xA3: MOV AL/EAX, moffs */
            else if (op >= 0xA0 && op <= 0xA3) {
                int opsz = (op == 0xA0 || op == 0xA2) ? 1 : sz;
                e_imm32(&b, R_W3, d->imm);
                int kram = (d->seg == X86_SEG_FS || d->imm < 0xFD000000u);
                if (d->seg == X86_SEG_FS) {
                    e_ldr_w_off(&b, R_W6, R_CTX, 0x28u);
                    e_add_w(&b, R_W3, R_W3, R_W6);
                }
                if (op <= 0xA1) {
                    emit_mem_rd(&b, R_W4, R_W3, opsz, kram);
                    emit_reg_wr(&b, X86_EAX, R_W4, opsz);
                } else {
                    emit_reg_rd(&b, R_W4, X86_EAX, opsz);
                    emit_mem_wr(&b, R_W4, R_W3, opsz, kram);
                }
                emitted = 1;
            }
            /* 0xB0..0xBF: MOV r, imm */
            else if (op >= 0xB0 && op <= 0xB7) {
                e_movz_w(&b, R_W4, (uint16_t)(d->imm & 0xFFu), 0);
                emit_reg_wr(&b, op & 7u, R_W4, 1);
                emitted = 1;
            } else if (op >= 0xB8 && op <= 0xBF) {
                if (sz == 4) {
                    e_imm32(&b, x86_r(op & 7u), d->imm);
                } else {
                    e_imm32(&b, R_W4, d->imm);
                    emit_reg_wr(&b, op & 7u, R_W4, 2);
                }
                emitted = 1;
            }
            /* 0xC1/D1/D3: Shifts (32-bit & 16-bit, dead flags or NZCV_SZ for non-zero imm shifts) */
            else if ((op == 0xC1 || op == 0xD1 || (op == 0xD3 && sz == 4)) &&
                     (sz == 4 || sz == 2) &&
                     (fuse[i] == FUSE_DEAD ||
                      (fuse[i] == FUSE_NZCV && op != 0xD3 &&
                       ((op == 0xD1) || (d->imm & 31u) != 0) &&
                       x86_reg(d) >= 4))) {
                uint8_t sub = x86_reg(d);
                if (sz == 4 && sub != 2 && sub != 3) { /* 32-bit shifts/rotates */
                    emit_rm_rd(&b, d, R_W4, 4, 1);
                    if (op == 0xD3) {
                        int cl = x86_r(X86_ECX);
                        if (sub == 0) {
                            e_sub_w(&b, R_W5, R_ZR, cl);
                            e_ror_v(&b, R_W4, R_W4, R_W5);
                        } else if (sub == 1) e_ror_v(&b, R_W4, R_W4, cl);
                        else if (sub == 4 || sub == 6) e_lsl_v(&b, R_W4, R_W4, cl);
                        else if (sub == 5) e_lsr_v(&b, R_W4, R_W4, cl);
                        else if (sub == 7) e_asr_v(&b, R_W4, R_W4, cl);
                    } else {
                        int sh = (op == 0xC1) ? (int)(d->imm & 31u) : 1;
                        if (sub == 0) e_ror_imm(&b, R_W4, R_W4, (32 - sh) & 31);
                        else if (sub == 1) e_ror_imm(&b, R_W4, R_W4, sh);
                        else if (sub == 4 || sub == 6) e_lsl_imm(&b, R_W4, R_W4, sh);
                        else if (sub == 5) e_lsr_imm(&b, R_W4, R_W4, sh);
                        else if (sub == 7) e_asr_imm(&b, R_W4, R_W4, sh);
                    }
                    emit_rm_wr(&b, d, R_W4, 4, 1);
                    if (fuse[i] == FUSE_NZCV)
                        e_tst_w(&b, R_W4, R_W4);
                    emitted = 1;
                } else if (sz == 2 && sub >= 4) { /* 16-bit SHL/SHR/SAR by imm */
                    int sh = (op == 0xC1) ? (int)(d->imm & 31u) : 1;
                    emit_rm_rd(&b, d, R_W4, 2, 1);
                    if (sub == 4 || sub == 6) {
                        if (sh >= 16) e_movz_w(&b, R_W4, 0, 0);
                        else { e_lsl_imm(&b, R_W4, R_W4, sh); e_uxth(&b, R_W4, R_W4); }
                    } else if (sub == 5) {
                        if (sh >= 16) e_movz_w(&b, R_W4, 0, 0);
                        else e_lsr_imm(&b, R_W4, R_W4, sh);
                    } else { /* SAR 16 */
                        e_sxth(&b, R_W4, R_W4);
                        e_asr_imm(&b, R_W4, R_W4, sh >= 16 ? 16 : sh);
                        e_uxth(&b, R_W4, R_W4);
                    }
                    emit_rm_wr(&b, d, R_W4, 2, 1);
                    if (fuse[i] == FUSE_NZCV) {
                        e_lsl_imm(&b, R_W6, R_W4, 16);
                        e_tst_w(&b, R_W6, R_W6);
                    }
                    emitted = 1;
                }
            }
            /* 0xC2 / 0xC3: RET / RET imm16 */
            else if ((op == 0xC2 || op == 0xC3) && sz == 4) {
                fp_flush_and_clear(&b);
                emit_pop32(&b, R_W0);
                if (op == 0xC2 && d->imm)
                    emit_add_disp(&b, R_ESP, R_ESP, (int32_t)(uint16_t)d->imm);
                e_b_to(&b, s_dispatch_off);
                emitted = 1;
                terminated = 1;
            }
            /* 0xC6 / 0xC7: MOV rm, imm */
            else if (op == 0xC6 || op == 0xC7) {
                int opsz = (op == 0xC6) ? 1 : sz;
                e_imm32(&b, R_W4, d->imm);
                emit_rm_wr(&b, d, R_W4, opsz, 0);
                emitted = 1;
            }
            /* 0xC9: LEAVE */
            else if (op == 0xC9 && sz == 4) {
                e_mov_w(&b, R_ESP, R_EBP);
                emit_pop32(&b, R_EBP);
                emitted = 1;
            }
            /* 0xD8..0xDF: hot x87 FPU */
            else if (op >= 0xD8 && op <= 0xDF) {
                emitted = try_emit_x87(&b, d, fuse[i]);
            }
            /* 0xE8: CALL rel32 */
            else if (op == 0xE8 && sz == 4) {
                uint32_t target = next_va + d->imm;
                e_imm32(&b, R_W0, next_va);
                emit_push32(&b, R_W0);
                emit_direct_jump(&b, d->va, target);
                emitted = 1;
                terminated = 1;
            }
            /* 0xE9 / 0xEB: JMP rel32 / rel8 */
            else if ((op == 0xE9 && sz == 4) || op == 0xEB) {
                uint32_t target = next_va + (op == 0xEB ? (uint32_t)(int32_t)(int8_t)d->imm : d->imm);
                emit_direct_jump(&b, d->va, target);
                emitted = 1;
                terminated = 1;
            }
            /* 0xF6 / 0xF7: TEST / NOT / NEG */
            else if (op == 0xF6 || op == 0xF7) {
                int opsz = (op == 0xF6) ? 1 : sz;
                uint8_t sub = x86_reg(d);
                if (sub <= 1) { /* TEST rm, imm */
                    emit_rm_rd(&b, d, R_W4, opsz, 0);
                    e_imm32(&b, R_W5, d->imm);
                    if (fuse[i] != FUSE_DEAD) {
                        e_and_w(&b, R_W4, R_W4, R_W5);
                        if (opsz != 4) {
                            e_lsl_imm(&b, R_W6, R_W4, opsz == 1 ? 24 : 16);
                            e_cmp_w_imm(&b, R_W6, 0);
                        } else {
                            e_cmp_w_imm(&b, R_W4, 0);
                        }
                        if (fuse[i] == FUSE_EFLAGS)
                            e_bl_to(&b, s_eflags_logic_off);
                    }
                    emitted = 1;
                } else if (sub == 2) { /* NOT (no flags) */
                    emit_rm_rd(&b, d, R_W4, opsz, 1);
                    e_mvn_w(&b, R_W4, R_W4);
                    emit_rm_wr(&b, d, R_W4, opsz, 1);
                    emitted = 1;
                } else if (sub == 3 && opsz == 4 && fuse[i] == FUSE_DEAD) { /* NEG */
                    emit_rm_rd(&b, d, R_W4, 4, 1);
                    e_sub_w(&b, R_W4, R_ZR, R_W4);
                    emit_rm_wr(&b, d, R_W4, 4, 1);
                    emitted = 1;
                }
            }
            /* 0xFF: INC/DEC/CALL/JMP/PUSH rm32 */
            else if (op == 0xFF && sz == 4) {
                uint8_t sub = x86_reg(d);
                if (sub == 0 || sub == 1) {
                    emit_rm_rd(&b, d, R_W4, 4, 1);
                    if (fuse[i] != FUSE_DEAD) {
                        if (fuse[i] == FUSE_EFLAGS)
                            e_mov_w(&b, R_X17, R_W4);
                        if (sub == 0) e_adds_w_imm(&b, R_W4, R_W4, 1);
                        else          e_subs_w_imm(&b, R_W4, R_W4, 1);
                        if (fuse[i] == FUSE_EFLAGS)
                            e_bl_to(&b, s_eflags_incdec_off);
                    } else {
                        if (sub == 0) e_add_w_imm(&b, R_W4, R_W4, 1);
                        else          e_sub_w_imm(&b, R_W4, R_W4, 1);
                    }
                    emit_rm_wr(&b, d, R_W4, 4, 1);
                    emitted = 1;
                } else if (sub == 2) { /* CALL rm32 */
                    emit_rm_rd(&b, d, R_W4, 4, 0);
                    fp_flush_and_clear(&b);
                    e_imm32(&b, R_W0, next_va);
                    emit_push32(&b, R_W0);
                    e_mov_w(&b, R_W0, R_W4);
                    e_b_to(&b, s_dispatch_off);
                    emitted = 1;
                    terminated = 1;
                } else if (sub == 4) { /* JMP rm32 */
                    emit_rm_rd(&b, d, R_W0, 4, 0);
                    fp_flush_and_clear(&b);
                    e_b_to(&b, s_dispatch_off);
                    emitted = 1;
                    terminated = 1;
                } else if (sub == 6) { /* PUSH rm32 */
                    emit_rm_rd(&b, d, R_W4, 4, 0);
                    emit_push32(&b, R_W4);
                    emitted = 1;
                }
            }
        } else {
            /* Map 1 (0x0F xx) */
            if (op == 0x1F || op == 0x18 || op == 0x0D || op == 0x77) {
                /* Multi-byte NOP / PREFETCH / EMMS */
                emitted = 1;
            }
            /* 0x0F 0x40..0x4F: CMOVcc */
            else if (op >= 0x40 && op <= 0x4F && sz == 4 && consumer_kind[i] != NZCV_NONE) {
                int a64_cc = map_x86_cc_to_a64(op & 0xFu, consumer_kind[i]);
                if (a64_cc >= 0) {
                    int dst = x86_r(x86_reg(d));
                    emit_rm_rd(&b, d, R_W4, 4, 0);
                    e_csel_w(&b, dst, R_W4, dst, a64_cc);
                    emitted = 1;
                }
            }
            /* 0x0F 0x80..0x8F: Jcc rel32 */
            else if (op >= 0x80 && op <= 0x8F && sz == 4) {
                uint32_t target = next_va + d->imm;
                int a64_cc = (consumer_kind[i] != NZCV_NONE)
                    ? map_x86_cc_to_a64(op & 0xFu, consumer_kind[i]) : -1;
                if (a64_cc >= 0) {
                    size_t skip_br_idx = b.len;
                    emit(&b, 0);
                    emit_direct_jump(&b, d->va, target);
                    int32_t skip_bytes = (int32_t)((b.len - skip_br_idx) * 4u);
                    b.words[skip_br_idx] = enc_bcond(a64_cc ^ 1, skip_bytes);
                } else {
                    emit_eflags_jcc(&b, op & 0xFu, d->va, target);
                }
                emitted = 1;
            }
            /* 0x0F 0x90..0x9F: SETcc */
            else if (op >= 0x90 && op <= 0x9F && consumer_kind[i] != NZCV_NONE) {
                int a64_cc = map_x86_cc_to_a64(op & 0xFu, consumer_kind[i]);
                if (a64_cc >= 0) {
                    e_cset_w(&b, R_W4, a64_cc);
                    emit_rm_wr(&b, d, R_W4, 1, 0);
                    emitted = 1;
                }
            }
            /* 0x0F 0xAF: IMUL r32, rm32 (flags dead) */
            else if (op == 0xAF && sz == 4 && fuse[i] == FUSE_DEAD) {
                emit_rm_rd(&b, d, R_W4, 4, 0);
                e_mul_w(&b, x86_r(x86_reg(d)), x86_r(x86_reg(d)), R_W4);
                emitted = 1;
            }
            /* 0x0F 0xB6/B7/BE/BF: MOVZX / MOVSX */
            else if ((op == 0xB6 || op == 0xB7 || op == 0xBE || op == 0xBF) && sz == 4) {
                int src_sz = (op == 0xB6 || op == 0xBE) ? 1 : 2;
                emit_rm_rd(&b, d, R_W4, src_sz, 0);
                if (op == 0xB6) e_uxtb(&b, x86_r(x86_reg(d)), R_W4);
                else if (op == 0xB7) e_uxth(&b, x86_r(x86_reg(d)), R_W4);
                else if (op == 0xBE) e_sxtb(&b, x86_r(x86_reg(d)), R_W4);
                else e_sxth(&b, x86_r(x86_reg(d)), R_W4);
                emitted = 1;
            }
            /* 0x0F 0xC8..0xCF: BSWAP */
            else if (op >= 0xC8 && op <= 0xCF) {
                int r = x86_r(op & 7u);
                e_rev_w(&b, r, r);
                emitted = 1;
            }
            /* Hot SSE1 ops */
            else if ((op == 0x10 || op == 0x11 || op == 0x12 || op == 0x13 ||
                      op == 0x14 || op == 0x15 || op == 0x16 || op == 0x17 ||
                      op == 0x28 || op == 0x29 || op == 0x2B ||
                      op == 0x2E || op == 0x2F ||
                      op == 0x51 || op == 0x54 || op == 0x56 || op == 0x57 ||
                      op == 0x58 || op == 0x59 || op == 0x5C || op == 0x5E ||
                      op == 0xC6)) {
                emitted = try_emit_sse(&b, d, fuse[i]);
            }
            /* Hot MMX ops (NEON 64-bit) */
            else {
                emitted = try_emit_mmx(&b, d);
            }
        }

        if (emitted) {
            b.n_native++;
            if (terminated)
                break;
        } else {
            int is_term = is_block_terminator(d);
            emit_fallback_call(&b, d->va, is_term);
            if (is_term) {
                terminated = 1;
                break;
            }
        }
    }

    if (!terminated)
        emit_direct_jump(&b, insns[n - 1].va, cur_va);

    emit_cold_stubs(&b);

    if (b.overflow)
        return 0;

    size_t byte_len = (size_t)b.len * 4u;
    size_t reserved = kfc_jit_mem_reserve(&s_jit_mem, byte_len, 4);
    if (reserved != block_off)
        return 0;

    if (!kfc_jit_mem_write_begin(&s_jit_mem)) {
        s_jit_mem.used = saved_used;
        return 0;
    }
    memcpy(s_jit_mem.rw_base + block_off, code_buf, byte_len);
    if (!kfc_jit_mem_write_end(&s_jit_mem, block_off, byte_len)) {
        s_jit_mem.used = saved_used;
        return 0;
    }

    /* Transactional commit succeeded: publish VA entry, profiler range, stats, and pending patches. */
    publish_jit_range_locked((uint32_t)block_off, (uint32_t)(block_off + byte_len), entry_va);
    __atomic_store_n(&s_va_table[entry_va - s_code_lo], (uint32_t)block_off, __ATOMIC_RELEASE);
    s_stat_blocks++;
    s_stat_insns_native   += b.n_native;
    s_stat_insns_fallback += b.n_fallback;
    for (int pi = 0; pi < b.n_patches; pi++)
        record_backpatch(b.patches[pi].target_va, b.patches[pi].branch_off);
    resolve_backpatches_locked(entry_va, block_off);
    if (s_stat_blocks == 1000 || s_stat_blocks == 5000 || s_stat_blocks == 10000 ||
        (s_stat_blocks % 20000) == 0)
        kfc_jit_dump_stats();
    return (uint32_t)block_off;
}

/* =========================================================================
 * Public JIT API
 * ========================================================================= */

int kfc_jit_init(uint32_t code_lo, uint32_t code_hi)
{
    if (s_jit_ready)
        return 1;
    if (code_hi <= code_lo)
        return 0;

    s_code_lo   = code_lo;
    s_code_hi   = code_hi;
    s_code_span = code_hi - code_lo;
    /* Cap direct table at 16 MiB guest code span */
    if (s_code_span > 16u * 1024u * 1024u)
        return 0;

    if (!kfc_jit_mem_alloc(&s_jit_mem, KFC_JIT_CODE_BYTES))
        return 0;

    s_va_table    = (uint32_t *)calloc(s_code_span, sizeof(uint32_t));
    s_patches     = (PatchNode *)malloc(KFC_JIT_MAX_PATCHES * sizeof(PatchNode));
    s_patch_heads = (int32_t *)malloc(KFC_JIT_PATCH_BUCKETS * sizeof(int32_t));
    s_ranges      = (KfcJitRange *)malloc(KFC_JIT_MAX_RANGES * sizeof(KfcJitRange));
    if (!s_va_table || !s_patches || !s_patch_heads || !s_ranges) {
        kfc_jit_shutdown();
        return 0;
    }
    memset(s_patch_heads, 0xFF, KFC_JIT_PATCH_BUCKETS * sizeof(int32_t));
    memset(s_fast_cache, 0xFF, sizeof s_fast_cache);
    s_patch_used = 0;
    __atomic_store_n(&s_range_count, 0u, __ATOMIC_RELEASE);

    if (!emit_runtime_stubs()) {
        kfc_jit_shutdown();
        return 0;
    }

    __atomic_store_n(&s_jit_rx_lo, (uintptr_t)s_jit_mem.rx_base, __ATOMIC_RELEASE);
    __atomic_store_n(&s_jit_rx_hi, (uintptr_t)s_jit_mem.rx_base + s_jit_mem.capacity, __ATOMIC_RELEASE);

    const char *pe = getenv("RECOMP_JIT_PROFILE");
    s_prof_on = (pe && *pe == '1');
    s_jit_ready = 1;
    fprintf(stderr, "[KFC-JIT] ARM64 JIT ready: code_cache=%u MiB, va_table=%.1f MiB ([0x%08X..0x%08X))\n",
            KFC_JIT_CODE_BYTES / (1024u * 1024u),
            (double)(s_code_span * 4u) / (1024.0 * 1024.0),
            s_code_lo, s_code_hi);
    return 1;
}

void kfc_jit_shutdown(void)
{
    __atomic_store_n(&s_jit_rx_hi, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_jit_rx_lo, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_range_count, 0u, __ATOMIC_RELEASE);
    kfc_jit_mem_free(&s_jit_mem);
    free(s_va_table);    s_va_table = NULL;
    free(s_patches);     s_patches = NULL;
    free(s_patch_heads); s_patch_heads = NULL;
    free(s_ranges);      s_ranges = NULL;
    memset(s_fast_cache, 0xFF, sizeof s_fast_cache);
    s_patch_used = 0;
    s_stat_blocks = 0;
    s_stat_insns_native = 0;
    s_stat_insns_fallback = 0;
    s_stat_patches = 0;
    s_jit_ready = 0;
}

int kfc_jit_classify_pc(uintptr_t pc, uint32_t *out_space, uint32_t *out_val)
{
    uintptr_t lo = __atomic_load_n(&s_jit_rx_lo, __ATOMIC_ACQUIRE);
    uintptr_t hi = __atomic_load_n(&s_jit_rx_hi, __ATOMIC_ACQUIRE);
    if (!lo || hi <= lo || pc < lo || pc >= hi)
        return 0;

    uint32_t off = (uint32_t)(pc - lo);
    uint32_t n = __atomic_load_n(&s_range_count, __ATOMIC_ACQUIRE);
    const KfcJitRange *ranges = s_ranges;
    if (ranges && n > 0) {
        uint32_t l = 0, r = n;
        while (l < r) {
            uint32_t m = l + ((r - l) >> 1);
            if (ranges[m].rx_start <= off)
                l = m + 1u;
            else
                r = m;
        }
        if (l > 0) {
            const KfcJitRange *hit = &ranges[l - 1u];
            if (off >= hit->rx_start && off < hit->rx_end) {
                if ((hit->guest_va & 0xFFFF0000u) == KFC_JIT_STUB_TAG) {
                    *out_space = KFC_PC_SPACE_JIT_STUB;
                    *out_val   = hit->guest_va & 0xFFFFu;
                } else {
                    *out_space = KFC_PC_SPACE_JIT_BLOCK;
                    *out_val   = hit->guest_va;
                }
                return 1;
            }
        }
    }
    *out_space = KFC_PC_SPACE_UNKNOWN;
    *out_val   = off;
    return 1;
}

void kfc_jit_dump_stats(void)
{
    uint64_t total = s_stat_insns_native + s_stat_insns_fallback;
    double pct = total ? (100.0 * (double)s_stat_insns_native / (double)total) : 0.0;
    fprintf(stderr,
            "[KFC-JIT] stats: blocks=%llu used=%.2f/%.0f MiB native=%llu fallback=%llu (%.1f%% native) patches=%llu\n",
            (unsigned long long)s_stat_blocks,
            (double)s_jit_mem.used / (1024.0 * 1024.0),
            (double)s_jit_mem.capacity / (1024.0 * 1024.0),
            (unsigned long long)s_stat_insns_native,
            (unsigned long long)s_stat_insns_fallback,
            pct,
            (unsigned long long)s_stat_patches);
    if (s_prof_on && s_prof_fb_total) {
        fprintf(stderr, "[KFC-JIT-PROF] dyn_fallbacks=%llu enters=%llu thunks=%llu preempts=%llu\n",
                (unsigned long long)s_prof_fb_total, (unsigned long long)s_prof_enters,
                (unsigned long long)s_prof_thunks, (unsigned long long)s_prof_preempts);
        uint64_t copy[512];
        memcpy(copy, s_prof_fb_counts, sizeof copy);
        for (int k = 0; k < 20; k++) {
            int best = -1;
            uint64_t bv = 0;
            for (int j = 0; j < 512; j++) {
                if (copy[j] > bv) { bv = copy[j]; best = j; }
            }
            if (best < 0 || bv == 0) break;
            fprintf(stderr, "  #%02d map=%d op=0x%02X : %llu (%.1f%%)\n",
                    k + 1, best >> 8, best & 0xFF, (unsigned long long)bv,
                    100.0 * (double)bv / (double)s_prof_fb_total);
            copy[best] = 0;
        }
        uint64_t vcnt[64];
        memcpy(vcnt, s_prof_va_cnt, sizeof vcnt);
        for (int k = 0; k < 12; k++) {
            int best = -1;
            uint64_t bv = 0;
            for (int j = 0; j < 64; j++) {
                if (vcnt[j] > bv) { bv = vcnt[j]; best = j; }
            }
            if (best < 0 || bv < 10000) break;
            fprintf(stderr, "  hotVA #%02d 0x%08X : %llu\n", k + 1, s_prof_va[best], (unsigned long long)bv);
            vcnt[best] = 0;
        }
    }
}

void kfc_jit_run(KfcCpuCtx *ctx)
{
    if (!s_jit_ready) {
        kfc_x86_interp_run(ctx);
        return;
    }

    uintptr_t mem_base = (uintptr_t)g_xbox_mem_offset;

    while (ctx->exit_reason == 0) {
        uint32_t eip = ctx->eip;
        if (eip == ctx->ret_sentinel) {
            ctx->exit_reason = 1;
            break;
        }
        if (eip >= KFC_THUNK_BASE && eip < KFC_THUNK_LIMIT) {
            if (s_prof_on) s_prof_thunks++;
            if (!kfc_cpu_is_thunk_va(eip) || !kfc_cpu_try_kernel_thunk(ctx, eip)) {
                ctx->exit_reason = 2;
                ctx->fault_va = eip;
                break;
            }
            continue;
        }
        /* Handle preemption when a backward branch exited due to preempt flag */
        if (ctx->preempt_ptr && *ctx->preempt_ptr) {
            if (s_prof_on) s_prof_preempts++;
            kfc_cpu_check_preempt(eip);
        }

        if (eip < s_code_lo || eip >= s_code_hi) {
            fprintf(stderr, "[KFC-JIT] EIP outside code range: 0x%08X (esp=0x%08X eax=0x%08X ebp=0x%08X)\n",
                    eip, ctx->gpr[X86_ESP], ctx->gpr[X86_EAX], ctx->gpr[X86_EBP]);
            fflush(stderr);
            /* Code outside XBE code range -> single-step via interpreter */
            KfcX86Insn insn;
            const uint8_t *p = (const uint8_t *)mem_base + eip;
            if (kfc_x86_decode(p, 15, eip, &insn) <= 0 || !kfc_x86_interp_step(ctx, &insn))
                break;
            continue;
        }

        uint32_t off = __atomic_load_n(&s_va_table[eip - s_code_lo], __ATOMIC_ACQUIRE);
        if (!off) {
            pthread_mutex_lock(&s_jit_lock);
            off = compile_block_locked(eip);
            pthread_mutex_unlock(&s_jit_lock);
            if (!off) {
                /* Cache full or decode failure -> single-step via interpreter */
                KfcX86Insn insn;
                const uint8_t *p = (const uint8_t *)mem_base + eip;
                if (kfc_x86_decode(p, 15, eip, &insn) <= 0 || !kfc_x86_interp_step(ctx, &insn))
                    break;
                continue;
            }
        }

        if (s_prof_on) s_prof_enters++;
        uint32_t next_eip = s_enter_fn(ctx, mem_base, s_jit_mem.rx_base + off);
        ctx->eip = next_eip;
    }
}

#else /* Non-ARM64 fallback */

int  kfc_jit_init(uint32_t code_lo, uint32_t code_hi) { (void)code_lo; (void)code_hi; return 0; }
void kfc_jit_shutdown(void) {}
void kfc_jit_dump_stats(void) {}
void kfc_jit_run(KfcCpuCtx *ctx) { kfc_x86_interp_run(ctx); }
int  kfc_jit_classify_pc(uintptr_t pc, uint32_t *out_space, uint32_t *out_val)
{
    (void)pc; (void)out_space; (void)out_val;
    return 0;
}

#endif
