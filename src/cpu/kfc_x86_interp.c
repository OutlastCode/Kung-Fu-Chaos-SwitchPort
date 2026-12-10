/*
 * kfc_x86_interp.c -- Clean-room Pentium III (IA-32 + x87 + MMX + SSE1)
 * instruction interpreter for the game-code-free Kung Fu Chaos public NRO.
 */
#include "kfc_x86_interp.h"
#include "kfc_hooks.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define KFC_MMIO_THRESHOLD 0xFD000000u

/* Even-parity lookup table for low 8 bits (1 = even number of set bits). */
static const uint8_t s_parity[256] = {
    1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1, 0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,
    0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0, 1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,
    0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0, 1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,
    1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1, 0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,
    0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0, 1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,
    1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1, 0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,
    1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1, 0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,
    0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0, 1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,
};

/* =========================================================================
 * Guest memory access (RAM direct, >= 0xFD000000 routed to MMIO)
 * ========================================================================= */

static inline uint8_t *ram_ptr(uint32_t va)
{
    return (uint8_t *)(uintptr_t)g_xbox_mem_offset + va;
}

static inline uint8_t mem_rd8(uint32_t va)
{
    if (va >= KFC_MMIO_THRESHOLD)
        return (uint8_t)kfc_cpu_mmio_read(va, 1);
    return *ram_ptr(va);
}

static inline uint16_t mem_rd16(uint32_t va)
{
    if (va >= KFC_MMIO_THRESHOLD)
        return (uint16_t)kfc_cpu_mmio_read(va, 2);
    uint16_t v;
    memcpy(&v, ram_ptr(va), 2);
    return v;
}

static inline uint32_t mem_rd32(uint32_t va)
{
    if (va >= KFC_MMIO_THRESHOLD)
        return kfc_cpu_mmio_read(va, 4);
    uint32_t v;
    memcpy(&v, ram_ptr(va), 4);
    return v;
}

static inline uint64_t mem_rd64(uint32_t va)
{
    if (va >= KFC_MMIO_THRESHOLD) {
        uint64_t lo = kfc_cpu_mmio_read(va, 4);
        uint64_t hi = kfc_cpu_mmio_read(va + 4u, 4);
        return lo | (hi << 32);
    }
    uint64_t v;
    memcpy(&v, ram_ptr(va), 8);
    return v;
}

static inline void mem_wr8(uint32_t va, uint8_t v)
{
    if (va >= KFC_MMIO_THRESHOLD) {
        kfc_cpu_mmio_write(va, v, 1);
        return;
    }
    *ram_ptr(va) = v;
}

static inline void mem_wr16(uint32_t va, uint16_t v)
{
    if (va >= KFC_MMIO_THRESHOLD) {
        kfc_cpu_mmio_write(va, v, 2);
        return;
    }
    memcpy(ram_ptr(va), &v, 2);
}

static inline void mem_wr32(uint32_t va, uint32_t v)
{
    if (va >= KFC_MMIO_THRESHOLD) {
        kfc_cpu_mmio_write(va, v, 4);
        return;
    }
    memcpy(ram_ptr(va), &v, 4);
}

static inline void mem_wr64(uint32_t va, uint64_t v)
{
    if (va >= KFC_MMIO_THRESHOLD) {
        kfc_cpu_mmio_write(va, (uint32_t)v, 4);
        kfc_cpu_mmio_write(va + 4u, (uint32_t)(v >> 32), 4);
        return;
    }
    memcpy(ram_ptr(va), &v, 8);
}

static inline void mem_rd128(uint32_t va, KfcXmm *out)
{
    if (va >= KFC_MMIO_THRESHOLD) {
        for (int i = 0; i < 4; i++)
            out->u32[i] = kfc_cpu_mmio_read(va + (uint32_t)(i * 4), 4);
        return;
    }
    memcpy(out->u8, ram_ptr(va), 16);
}

static inline void mem_wr128(uint32_t va, const KfcXmm *in)
{
    if (va >= KFC_MMIO_THRESHOLD) {
        for (int i = 0; i < 4; i++)
            kfc_cpu_mmio_write(va + (uint32_t)(i * 4), in->u32[i], 4);
        return;
    }
    memcpy(ram_ptr(va), in->u8, 16);
}

static inline uint32_t mem_rd_sz(uint32_t va, int sz)
{
    if (sz == 1) return mem_rd8(va);
    if (sz == 2) return mem_rd16(va);
    return mem_rd32(va);
}

static inline void mem_wr_sz(uint32_t va, uint32_t v, int sz)
{
    if (sz == 1) mem_wr8(va, (uint8_t)v);
    else if (sz == 2) mem_wr16(va, (uint16_t)v);
    else mem_wr32(va, v);
}

static inline void push32(KfcCpuCtx *ctx, uint32_t v)
{
    ctx->gpr[X86_ESP] -= 4u;
    mem_wr32(ctx->gpr[X86_ESP], v);
}

static inline uint32_t pop32(KfcCpuCtx *ctx)
{
    uint32_t v = mem_rd32(ctx->gpr[X86_ESP]);
    ctx->gpr[X86_ESP] += 4u;
    return v;
}

static inline void push16(KfcCpuCtx *ctx, uint16_t v)
{
    ctx->gpr[X86_ESP] -= 2u;
    mem_wr16(ctx->gpr[X86_ESP], v);
}

static inline uint16_t pop16(KfcCpuCtx *ctx)
{
    uint16_t v = mem_rd16(ctx->gpr[X86_ESP]);
    ctx->gpr[X86_ESP] += 2u;
    return v;
}

/* =========================================================================
 * Register and ModRM operand access
 * ========================================================================= */

static inline uint8_t reg_rd8(const KfcCpuCtx *ctx, uint8_t r)
{
    if (r < 4)
        return (uint8_t)(ctx->gpr[r] & 0xFFu);
    return (uint8_t)((ctx->gpr[r - 4] >> 8) & 0xFFu);
}

static inline void reg_wr8(KfcCpuCtx *ctx, uint8_t r, uint8_t v)
{
    if (r < 4)
        ctx->gpr[r] = (ctx->gpr[r] & 0xFFFFFF00u) | (uint32_t)v;
    else
        ctx->gpr[r - 4] = (ctx->gpr[r - 4] & 0xFFFF00FFu) | ((uint32_t)v << 8);
}

static inline uint16_t reg_rd16(const KfcCpuCtx *ctx, uint8_t r)
{
    return (uint16_t)(ctx->gpr[r & 7u] & 0xFFFFu);
}

static inline void reg_wr16(KfcCpuCtx *ctx, uint8_t r, uint16_t v)
{
    ctx->gpr[r & 7u] = (ctx->gpr[r & 7u] & 0xFFFF0000u) | (uint32_t)v;
}

static inline uint32_t reg_rd_sz(const KfcCpuCtx *ctx, uint8_t r, int sz)
{
    if (sz == 1) return reg_rd8(ctx, r);
    if (sz == 2) return reg_rd16(ctx, r);
    return ctx->gpr[r & 7u];
}

static inline void reg_wr_sz(KfcCpuCtx *ctx, uint8_t r, uint32_t v, int sz)
{
    if (sz == 1) reg_wr8(ctx, r, (uint8_t)v);
    else if (sz == 2) reg_wr16(ctx, r, (uint16_t)v);
    else ctx->gpr[r & 7u] = v;
}

static uint32_t ea_calc(const KfcCpuCtx *ctx, const KfcX86Insn *d)
{
    uint32_t ea = 0;
    uint8_t mod = x86_mod(d);
    uint8_t rm  = x86_rm(d);

    if (d->addr_size == 4) {
        if (d->has_sib) {
            uint8_t scale = (uint8_t)((d->sib >> 6) & 3u);
            uint8_t idx   = (uint8_t)((d->sib >> 3) & 7u);
            uint8_t base  = (uint8_t)(d->sib & 7u);
            if (!(mod == 0 && base == 5))
                ea += ctx->gpr[base];
            if (idx != 4)
                ea += ctx->gpr[idx] << scale;
        } else {
            if (!(mod == 0 && rm == 5))
                ea += ctx->gpr[rm];
        }
        ea += (uint32_t)d->disp;
    } else {
        uint16_t ea16 = 0;
        switch (rm) {
        case 0: ea16 = (uint16_t)(ctx->gpr[X86_EBX] + ctx->gpr[X86_ESI]); break;
        case 1: ea16 = (uint16_t)(ctx->gpr[X86_EBX] + ctx->gpr[X86_EDI]); break;
        case 2: ea16 = (uint16_t)(ctx->gpr[X86_EBP] + ctx->gpr[X86_ESI]); break;
        case 3: ea16 = (uint16_t)(ctx->gpr[X86_EBP] + ctx->gpr[X86_EDI]); break;
        case 4: ea16 = (uint16_t)ctx->gpr[X86_ESI]; break;
        case 5: ea16 = (uint16_t)ctx->gpr[X86_EDI]; break;
        case 6: ea16 = (mod == 0) ? 0u : (uint16_t)ctx->gpr[X86_EBP]; break;
        case 7: ea16 = (uint16_t)ctx->gpr[X86_EBX]; break;
        }
        ea = (uint16_t)(ea16 + (uint16_t)d->disp);
    }

    if (d->seg == X86_SEG_FS)
        ea += ctx->fs_base;
    return ea;
}

static inline uint32_t rm_rd(const KfcCpuCtx *ctx, const KfcX86Insn *d, int sz, uint32_t *out_ea)
{
    if (x86_mod(d) == 3)
        return reg_rd_sz(ctx, x86_rm(d), sz);
    uint32_t ea = ea_calc(ctx, d);
    if (out_ea) *out_ea = ea;
    return mem_rd_sz(ea, sz);
}

static inline void rm_wr(KfcCpuCtx *ctx, const KfcX86Insn *d, uint32_t v, int sz, uint32_t ea)
{
    if (x86_mod(d) == 3)
        reg_wr_sz(ctx, x86_rm(d), v, sz);
    else
        mem_wr_sz(ea, v, sz);
}

/* =========================================================================
 * EFLAGS & ALU helpers
 * ========================================================================= */

static inline uint32_t mask_sz(int sz)
{
    return (sz == 1) ? 0xFFu : (sz == 2) ? 0xFFFFu : 0xFFFFFFFFu;
}

static inline uint32_t sign_bit(int sz)
{
    return (sz == 1) ? 0x80u : (sz == 2) ? 0x8000u : 0x80000000u;
}

static inline int32_t sext_sz(uint32_t v, int sz)
{
    if (sz == 1) return (int8_t)v;
    if (sz == 2) return (int16_t)v;
    return (int32_t)v;
}

static inline void set_szp(KfcCpuCtx *ctx, uint32_t res, int sz)
{
    uint32_t m = mask_sz(sz);
    uint32_t s = sign_bit(sz);
    res &= m;
    uint32_t f = ctx->eflags & ~(X86_ZF | X86_SF | X86_PF);
    if (res == 0) f |= X86_ZF;
    if (res & s)  f |= X86_SF;
    if (s_parity[res & 0xFFu]) f |= X86_PF;
    ctx->eflags = f;
}

static uint32_t alu_add(KfcCpuCtx *ctx, uint32_t a, uint32_t b, uint32_t cin, int sz)
{
    uint32_t m = mask_sz(sz);
    uint32_t s = sign_bit(sz);
    a &= m; b &= m;
    uint64_t full = (uint64_t)a + (uint64_t)b + (uint64_t)cin;
    uint32_t res = (uint32_t)full & m;

    uint32_t f = ctx->eflags & ~(X86_CF | X86_PF | X86_AF | X86_ZF | X86_SF | X86_OF);
    if (full > m) f |= X86_CF;
    if (((a ^ b ^ res) & 0x10u) != 0) f |= X86_AF;
    if ((((a ^ res) & (b ^ res)) & s) != 0) f |= X86_OF;
    if (res == 0) f |= X86_ZF;
    if (res & s)  f |= X86_SF;
    if (s_parity[res & 0xFFu]) f |= X86_PF;
    ctx->eflags = f;
    return res;
}

static uint32_t alu_sub(KfcCpuCtx *ctx, uint32_t a, uint32_t b, uint32_t bin, int sz)
{
    uint32_t m = mask_sz(sz);
    uint32_t s = sign_bit(sz);
    a &= m; b &= m;
    uint64_t full = (uint64_t)a - (uint64_t)b - (uint64_t)bin;
    uint32_t res = (uint32_t)full & m;

    uint32_t f = ctx->eflags & ~(X86_CF | X86_PF | X86_AF | X86_ZF | X86_SF | X86_OF);
    if ((uint64_t)a < (uint64_t)b + (uint64_t)bin) f |= X86_CF;
    if (((a ^ b ^ res) & 0x10u) != 0) f |= X86_AF;
    if ((((a ^ b) & (a ^ res)) & s) != 0) f |= X86_OF;
    if (res == 0) f |= X86_ZF;
    if (res & s)  f |= X86_SF;
    if (s_parity[res & 0xFFu]) f |= X86_PF;
    ctx->eflags = f;
    return res;
}

static uint32_t alu_logic(KfcCpuCtx *ctx, uint32_t res, int sz)
{
    ctx->eflags &= ~(X86_CF | X86_OF | X86_AF);
    set_szp(ctx, res, sz);
    return res & mask_sz(sz);
}

static uint32_t alu_op(KfcCpuCtx *ctx, int op, uint32_t a, uint32_t b, int sz, int *write_back)
{
    *write_back = 1;
    switch (op & 7) {
    case 0: return alu_add(ctx, a, b, 0, sz);
    case 1: return alu_logic(ctx, a | b, sz);
    case 2: return alu_add(ctx, a, b, (ctx->eflags & X86_CF) ? 1u : 0u, sz);
    case 3: return alu_sub(ctx, a, b, (ctx->eflags & X86_CF) ? 1u : 0u, sz);
    case 4: return alu_logic(ctx, a & b, sz);
    case 5: return alu_sub(ctx, a, b, 0, sz);
    case 6: return alu_logic(ctx, a ^ b, sz);
    case 7: *write_back = 0; return alu_sub(ctx, a, b, 0, sz);
    }
    return a;
}

static uint32_t alu_inc(KfcCpuCtx *ctx, uint32_t a, int sz)
{
    uint32_t saved_cf = ctx->eflags & X86_CF;
    uint32_t res = alu_add(ctx, a, 1u, 0u, sz);
    ctx->eflags = (ctx->eflags & ~X86_CF) | saved_cf;
    return res;
}

static uint32_t alu_dec(KfcCpuCtx *ctx, uint32_t a, int sz)
{
    uint32_t saved_cf = ctx->eflags & X86_CF;
    uint32_t res = alu_sub(ctx, a, 1u, 0u, sz);
    ctx->eflags = (ctx->eflags & ~X86_CF) | saved_cf;
    return res;
}

static uint32_t alu_shift(KfcCpuCtx *ctx, int op, uint32_t val, uint32_t count, int sz)
{
    count &= 31u;
    if (count == 0)
        return val & mask_sz(sz);

    uint32_t bits = (uint32_t)(sz * 8);
    uint32_t m    = mask_sz(sz);
    uint32_t msb  = sign_bit(sz);
    val &= m;
    uint32_t res = val;
    uint32_t cf  = (ctx->eflags & X86_CF) ? 1u : 0u;
    uint32_t of  = (ctx->eflags & X86_OF) ? 1u : 0u;
    int update_szp = 0;

    switch (op & 7) {
    case 0: { /* ROL */
        uint32_t c = count % bits;
        res = c ? (((val << c) | (val >> (bits - c))) & m) : val;
        cf = res & 1u;
        if (count == 1) of = ((res >> (bits - 1)) ^ cf) & 1u;
        break;
    }
    case 1: { /* ROR */
        uint32_t c = count % bits;
        res = c ? (((val >> c) | (val << (bits - c))) & m) : val;
        cf = (res >> (bits - 1)) & 1u;
        if (count == 1) of = ((res >> (bits - 1)) ^ (res >> (bits - 2))) & 1u;
        break;
    }
    case 2: { /* RCL */
        uint32_t c = count % (bits + 1u);
        for (uint32_t i = 0; i < c; i++) {
            uint32_t new_cf = (res >> (bits - 1)) & 1u;
            res = ((res << 1) | cf) & m;
            cf = new_cf;
        }
        if (count == 1) of = ((res >> (bits - 1)) ^ cf) & 1u;
        break;
    }
    case 3: { /* RCR */
        uint32_t c = count % (bits + 1u);
        if (count == 1) of = (((res >> (bits - 1)) & 1u) ^ cf) & 1u;
        for (uint32_t i = 0; i < c; i++) {
            uint32_t new_cf = res & 1u;
            res = (res >> 1) | (cf << (bits - 1));
            cf = new_cf;
        }
        break;
    }
    case 4:
    case 6: { /* SHL / SAL */
        if (count < bits) {
            cf = (val >> (bits - count)) & 1u;
            res = (val << count) & m;
        } else if (count == bits) {
            cf = val & 1u;
            res = 0;
        } else {
            cf = 0;
            res = 0;
        }
        if (count == 1) of = ((res >> (bits - 1)) ^ cf) & 1u;
        update_szp = 1;
        break;
    }
    case 5: { /* SHR */
        if (count < bits) {
            cf = (val >> (count - 1)) & 1u;
            res = val >> count;
        } else if (count == bits) {
            cf = (val >> (bits - 1)) & 1u;
            res = 0;
        } else {
            cf = 0;
            res = 0;
        }
        if (count == 1) of = (val & msb) ? 1u : 0u;
        update_szp = 1;
        break;
    }
    case 7: { /* SAR */
        int32_t sv = sext_sz(val, sz);
        if (count < bits) {
            cf = (uint32_t)((sv >> (count - 1)) & 1);
            res = (uint32_t)(sv >> count) & m;
        } else {
            cf = (sv < 0) ? 1u : 0u;
            res = (sv < 0) ? m : 0u;
        }
        if (count == 1) of = 0;
        update_szp = 1;
        break;
    }
    }

    ctx->eflags = (ctx->eflags & ~(X86_CF | X86_OF)) | (cf ? X86_CF : 0u) | (of ? X86_OF : 0u);
    if (update_szp)
        set_szp(ctx, res, sz);
    return res;
}

static inline int eval_cc(uint32_t f, uint8_t cc)
{
    int cond = 0;
    switch (cc & 0xEu) {
    case 0x0: cond = (f & X86_OF) != 0; break;                                   /* O */
    case 0x2: cond = (f & X86_CF) != 0; break;                                   /* B / C */
    case 0x4: cond = (f & X86_ZF) != 0; break;                                   /* E / Z */
    case 0x6: cond = (f & (X86_CF | X86_ZF)) != 0; break;                        /* BE */
    case 0x8: cond = (f & X86_SF) != 0; break;                                   /* S */
    case 0xA: cond = (f & X86_PF) != 0; break;                                   /* P */
    case 0xC: cond = (((f & X86_SF) != 0) != ((f & X86_OF) != 0)); break;        /* L */
    case 0xE: cond = ((f & X86_ZF) != 0) ||
                     (((f & X86_SF) != 0) != ((f & X86_OF) != 0)); break;        /* LE */
    }
    return (cc & 1u) ? !cond : cond;
}

/* =========================================================================
 * x87 FPU (D8 .. DF)
 * ========================================================================= */

static inline double *fp_st(KfcCpuCtx *ctx, int i)
{
    return &ctx->fp_st[(ctx->fp_top + i) & 7];
}

static inline void fp_push(KfcCpuCtx *ctx, double v)
{
    ctx->fp_top = (ctx->fp_top - 1) & 7;
    ctx->fp_st[ctx->fp_top] = v;
    ctx->fp_sw = (uint16_t)((ctx->fp_sw & ~0x3800u) | ((uint32_t)ctx->fp_top << 11));
}

static inline double fp_pop(KfcCpuCtx *ctx)
{
    double v = ctx->fp_st[ctx->fp_top];
    ctx->fp_top = (ctx->fp_top + 1) & 7;
    ctx->fp_sw = (uint16_t)((ctx->fp_sw & ~0x3800u) | ((uint32_t)ctx->fp_top << 11));
    return v;
}

static double fp_round_cw(double v, uint16_t cw)
{
    switch ((cw >> 10) & 3u) {
    case 0: return rint(v);  /* nearest even (default) */
    case 1: return floor(v); /* -inf */
    case 2: return ceil(v);  /* +inf */
    case 3: return trunc(v); /* toward zero */
    }
    return rint(v);
}

static int16_t fp_to_i16(double v, uint16_t cw)
{
    double r = fp_round_cw(v, cw);
    if (isnan(r) || r < -32768.0 || r > 32767.0)
        return (int16_t)0x8000;
    return (int16_t)r;
}

static int32_t fp_to_i32(double v, uint16_t cw)
{
    double r = fp_round_cw(v, cw);
    if (isnan(r) || r < -2147483648.0 || r > 2147483647.0)
        return (int32_t)0x80000000u;
    return (int32_t)r;
}

static int64_t fp_to_i64(double v, uint16_t cw)
{
    double r = fp_round_cw(v, cw);
    if (isnan(r) || r < -9223372036854775808.0 || r >= 9223372036854775808.0)
        return (int64_t)0x8000000000000000ULL;
    return (int64_t)r;
}

static double fp_ld80(uint32_t va)
{
    uint64_t mant = mem_rd64(va);
    uint16_t se   = mem_rd16(va + 8u);
    int sign = (se >> 15) & 1;
    int exp  = se & 0x7FFF;
    if (exp == 0 && mant == 0)
        return sign ? -0.0 : 0.0;
    if (exp == 0x7FFF) {
        if ((mant & 0x7FFFFFFFFFFFFFFFULL) == 0)
            return sign ? -INFINITY : INFINITY;
        return NAN;
    }
    double val = ldexp((double)mant, exp - 16383 - 63);
    return sign ? -val : val;
}

static void fp_st80(uint32_t va, double v)
{
    uint64_t bits;
    memcpy(&bits, &v, 8);
    uint16_t sign = (uint16_t)((bits >> 48) & 0x8000u);
    int exp = (int)((bits >> 52) & 0x7FFu);
    uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
    uint64_t mant = 0;
    uint16_t se = sign;

    if (exp == 0 && frac == 0) {
        mant = 0; se = sign;
    } else if (exp == 0x7FF) {
        se = (uint16_t)(sign | 0x7FFFu);
        mant = frac ? (0xC000000000000000ULL | (frac << 11)) : 0x8000000000000000ULL;
    } else if (exp == 0) {
        int e = 1 - 1023 + 16383;
        mant = frac << 11;
        while ((mant & 0x8000000000000000ULL) == 0 && mant != 0) {
            mant <<= 1; e--;
        }
        se = (uint16_t)(sign | (uint16_t)(e & 0x7FFF));
    } else {
        se = (uint16_t)(sign | (uint16_t)(exp - 1023 + 16383));
        mant = 0x8000000000000000ULL | (frac << 11);
    }
    mem_wr64(va, mant);
    mem_wr16(va + 8u, se);
}

/* Bit-exact IEEE-754 double -> float respecting all 4 x87 RC modes
 * (0=nearest-even, 1=-Inf, 2=+Inf, 3=trunc) without mutating host FENV. */
static uint32_t fp_d2f_cw(double d, uint16_t fp_cw)
{
    float f = (float)d;
    uint32_t fbits;
    memcpy(&fbits, &f, 4);
    uint32_t rc = (fp_cw >> 10) & 3u;
    if (rc == 0u || isnan(d) || isinf(d) || d == 0.0)
        return fbits;

    uint32_t sign = fbits & 0x80000000u;
    if (isinf(f)) {
        if (rc == 3u || (rc == 1u && !sign) || (rc == 2u && sign))
            return sign | 0x7F7FFFFFu;
        return fbits;
    }
    if (f == 0.0f) {
        if (rc == 2u && d > 0.0) return 0x00000001u;
        if (rc == 1u && d < 0.0) return 0x80000001u;
        return sign;
    }
    double back = (double)f;
    if (back == d)
        return fbits;
    if (rc == 2u) {
        if (back < d) return sign ? (fbits - 1u) : (fbits + 1u);
    } else if (rc == 1u) {
        if (back > d) return sign ? (fbits + 1u) : (fbits - 1u);
    } else { /* rc == 3: toward zero */
        if (fabs(back) > fabs(d)) return fbits - 1u;
    }
    return fbits;
}

static void fp_compare_sw(KfcCpuCtx *ctx, double a, double b)
{
    uint16_t sw = (uint16_t)(ctx->fp_sw & ~0x4500u);
    if (isnan(a) || isnan(b))
        sw |= 0x4500u; /* C3=1, C2=1, C0=1 */
    else if (a < b)
        sw |= 0x0100u; /* C0=1 */
    else if (a == b)
        sw |= 0x4000u; /* C3=1 */
    ctx->fp_sw = sw;
}

static void fp_compare_eflags(KfcCpuCtx *ctx, double a, double b)
{
    uint32_t f = ctx->eflags & ~(X86_ZF | X86_PF | X86_CF | X86_OF | X86_SF | X86_AF);
    if (isnan(a) || isnan(b))
        f |= X86_ZF | X86_PF | X86_CF;
    else if (a < b)
        f |= X86_CF;
    else if (a == b)
        f |= X86_ZF;
    ctx->eflags = f;
}

static void fp_arith_st0(KfcCpuCtx *ctx, int op, double src)
{
    double *st0 = fp_st(ctx, 0);
    switch (op) {
    case 0: *st0 = *st0 + src; break;
    case 1: *st0 = *st0 * src; break;
    case 2: fp_compare_sw(ctx, *st0, src); break;
    case 3: fp_compare_sw(ctx, *st0, src); fp_pop(ctx); break;
    case 4: *st0 = *st0 - src; break;
    case 5: *st0 = src - *st0; break;
    case 6: *st0 = *st0 / src; break;
    case 7: *st0 = src / *st0; break;
    }
}

static int exec_x87(KfcCpuCtx *ctx, const KfcX86Insn *d)
{
    uint8_t mod = x86_mod(d);
    uint8_t reg = x86_reg(d);
    uint8_t rm  = x86_rm(d);

    if (mod != 3) {
        uint32_t ea = ea_calc(ctx, d);
        switch (d->opcode) {
        case 0xD8: {
            uint32_t raw = mem_rd32(ea);
            float f; memcpy(&f, &raw, 4);
            fp_arith_st0(ctx, reg, (double)f);
            return 1;
        }
        case 0xD9:
            switch (reg) {
            case 0: { /* FLD m32fp */
                uint32_t raw = mem_rd32(ea);
                float f; memcpy(&f, &raw, 4);
                fp_push(ctx, (double)f);
                return 1;
            }
            case 2: { /* FST m32fp */
                mem_wr32(ea, fp_d2f_cw(*fp_st(ctx, 0), ctx->fp_cw));
                return 1;
            }
            case 3: { /* FSTP m32fp */
                mem_wr32(ea, fp_d2f_cw(fp_pop(ctx), ctx->fp_cw));
                return 1;
            }
            case 4: { /* FLDENV */
                ctx->fp_cw = mem_rd16(ea);
                ctx->fp_sw = mem_rd16(ea + 4u);
                ctx->fp_top = (ctx->fp_sw >> 11) & 7;
                ctx->fp_tag = mem_rd16(ea + 8u);
                return 1;
            }
            case 5: /* FLDCW m16 */
                ctx->fp_cw = mem_rd16(ea);
                return 1;
            case 6: /* FNSTENV */
                mem_wr32(ea, ctx->fp_cw);
                mem_wr32(ea + 4u, (uint32_t)((ctx->fp_sw & ~0x3800u) | ((uint32_t)ctx->fp_top << 11)));
                mem_wr32(ea + 8u, ctx->fp_tag);
                return 1;
            case 7: /* FNSTCW m16 */
                mem_wr16(ea, ctx->fp_cw);
                return 1;
            }
            return 0;

        case 0xDA: { /* FI* m32int */
            int32_t iv = (int32_t)mem_rd32(ea);
            fp_arith_st0(ctx, reg, (double)iv);
            return 1;
        }
        case 0xDB:
            switch (reg) {
            case 0: fp_push(ctx, (double)(int32_t)mem_rd32(ea)); return 1; /* FILD m32 */
            case 1: mem_wr32(ea, (uint32_t)fp_to_i32(fp_pop(ctx), 0x0C00u)); return 1; /* FISTTP m32 */
            case 2: mem_wr32(ea, (uint32_t)fp_to_i32(*fp_st(ctx, 0), ctx->fp_cw)); return 1; /* FIST m32 */
            case 3: mem_wr32(ea, (uint32_t)fp_to_i32(fp_pop(ctx), ctx->fp_cw)); return 1; /* FISTP m32 */
            case 5: fp_push(ctx, fp_ld80(ea)); return 1; /* FLD m80 */
            case 7: fp_st80(ea, fp_pop(ctx)); return 1; /* FSTP m80 */
            }
            return 0;

        case 0xDC: { /* F* m64fp */
            uint64_t raw = mem_rd64(ea);
            double dv; memcpy(&dv, &raw, 8);
            fp_arith_st0(ctx, reg, dv);
            return 1;
        }
        case 0xDD:
            switch (reg) {
            case 0: { /* FLD m64fp */
                uint64_t raw = mem_rd64(ea);
                double dv; memcpy(&dv, &raw, 8);
                fp_push(ctx, dv);
                return 1;
            }
            case 1: mem_wr64(ea, (uint64_t)fp_to_i64(fp_pop(ctx), 0x0C00u)); return 1; /* FISTTP m64 */
            case 2: { /* FST m64fp */
                double dv = *fp_st(ctx, 0);
                uint64_t raw; memcpy(&raw, &dv, 8);
                mem_wr64(ea, raw);
                return 1;
            }
            case 3: { /* FSTP m64fp */
                double dv = fp_pop(ctx);
                uint64_t raw; memcpy(&raw, &dv, 8);
                mem_wr64(ea, raw);
                return 1;
            }
            case 4: { /* FRSTOR */
                ctx->fp_cw  = mem_rd16(ea);
                ctx->fp_sw  = mem_rd16(ea + 4u);
                ctx->fp_top = (ctx->fp_sw >> 11) & 7;
                ctx->fp_tag = mem_rd16(ea + 8u);
                for (int i = 0; i < 8; i++)
                    *fp_st(ctx, i) = fp_ld80(ea + 28u + (uint32_t)(i * 10));
                return 1;
            }
            case 6: { /* FNSAVE */
                mem_wr32(ea, ctx->fp_cw);
                mem_wr32(ea + 4u, (uint32_t)((ctx->fp_sw & ~0x3800u) | ((uint32_t)ctx->fp_top << 11)));
                mem_wr32(ea + 8u, ctx->fp_tag);
                for (int i = 0; i < 8; i++)
                    fp_st80(ea + 28u + (uint32_t)(i * 10), *fp_st(ctx, i));
                ctx->fp_cw = 0x037Fu;
                ctx->fp_sw = 0;
                ctx->fp_top = 0;
                ctx->fp_tag = 0xFFFFu;
                return 1;
            }
            case 7: /* FNSTSW m16 */
                mem_wr16(ea, (uint16_t)((ctx->fp_sw & ~0x3800u) | ((uint32_t)ctx->fp_top << 11)));
                return 1;
            }
            return 0;

        case 0xDE: { /* FI* m16int */
            int16_t iv = (int16_t)mem_rd16(ea);
            fp_arith_st0(ctx, reg, (double)iv);
            return 1;
        }
        case 0xDF:
            switch (reg) {
            case 0: fp_push(ctx, (double)(int16_t)mem_rd16(ea)); return 1; /* FILD m16 */
            case 1: mem_wr16(ea, (uint16_t)fp_to_i16(fp_pop(ctx), 0x0C00u)); return 1; /* FISTTP m16 */
            case 2: mem_wr16(ea, (uint16_t)fp_to_i16(*fp_st(ctx, 0), ctx->fp_cw)); return 1; /* FIST m16 */
            case 3: mem_wr16(ea, (uint16_t)fp_to_i16(fp_pop(ctx), ctx->fp_cw)); return 1; /* FISTP m16 */
            case 5: fp_push(ctx, (double)(int64_t)mem_rd64(ea)); return 1; /* FILD m64 */
            case 7: mem_wr64(ea, (uint64_t)fp_to_i64(fp_pop(ctx), ctx->fp_cw)); return 1; /* FISTP m64 */
            }
            return 0;
        }
        return 0;
    }

    /* Register-register x87 forms (mod == 3) */
    switch (d->opcode) {
    case 0xD8:
        fp_arith_st0(ctx, reg, *fp_st(ctx, rm));
        return 1;

    case 0xD9:
        if (reg == 0) { /* FLD ST(i) */
            double v = *fp_st(ctx, rm);
            fp_push(ctx, v);
            return 1;
        }
        if (reg == 1) { /* FXCH ST(i) */
            double *a = fp_st(ctx, 0);
            double *b = fp_st(ctx, rm);
            double t = *a; *a = *b; *b = t;
            return 1;
        }
        switch (d->modrm) {
        case 0xD0: return 1; /* FNOP */
        case 0xE0: *fp_st(ctx, 0) = -(*fp_st(ctx, 0)); return 1; /* FCHS */
        case 0xE1: *fp_st(ctx, 0) = fabs(*fp_st(ctx, 0)); return 1; /* FABS */
        case 0xE4: fp_compare_sw(ctx, *fp_st(ctx, 0), 0.0); return 1; /* FTST */
        case 0xE5: { /* FXAM */
            double v = *fp_st(ctx, 0);
            uint16_t sw = (uint16_t)(ctx->fp_sw & ~0x4700u);
            if (signbit(v)) sw |= 0x0200u; /* C1 = sign */
            if (isnan(v))      sw |= 0x0100u;
            else if (isinf(v)) sw |= 0x0500u;
            else if (v == 0.0) sw |= 0x4000u;
            else               sw |= 0x0400u;
            ctx->fp_sw = sw;
            return 1;
        }
        case 0xE8: fp_push(ctx, 1.0); return 1;                          /* FLD1 */
        case 0xE9: fp_push(ctx, 3.32192809488736234787); return 1;       /* FLDL2T */
        case 0xEA: fp_push(ctx, 1.44269504088896340736); return 1;       /* FLDL2E */
        case 0xEB: fp_push(ctx, 3.14159265358979323846); return 1;       /* FLDPI */
        case 0xEC: fp_push(ctx, 0.30102999566398119521); return 1;       /* FLDLG2 */
        case 0xED: fp_push(ctx, 0.69314718055994530942); return 1;       /* FLDLN2 */
        case 0xEE: fp_push(ctx, 0.0); return 1;                          /* FLDZ */
        case 0xF0: *fp_st(ctx, 0) = exp2(*fp_st(ctx, 0)) - 1.0; return 1;/* F2XM1 */
        case 0xF1: { /* FYL2X */
            double x = fp_pop(ctx);
            *fp_st(ctx, 0) *= log2(x);
            return 1;
        }
        case 0xF2: { /* FPTAN */
            *fp_st(ctx, 0) = tan(*fp_st(ctx, 0));
            fp_push(ctx, 1.0);
            ctx->fp_sw &= ~0x0400u;
            return 1;
        }
        case 0xF3: { /* FPATAN */
            double x = fp_pop(ctx);
            *fp_st(ctx, 0) = atan2(*fp_st(ctx, 0), x);
            return 1;
        }
        case 0xF4: { /* FXTRACT */
            double v = *fp_st(ctx, 0);
            int e = 0;
            double m = frexp(v, &e);
            if (m != 0.0) { m *= 2.0; e -= 1; }
            *fp_st(ctx, 0) = (v == 0.0) ? -INFINITY : (double)e;
            fp_push(ctx, m);
            return 1;
        }
        case 0xF5: { /* FPREM1 */
            double a = *fp_st(ctx, 0), b = *fp_st(ctx, 1);
            *fp_st(ctx, 0) = remainder(a, b);
            ctx->fp_sw &= ~0x0400u;
            return 1;
        }
        case 0xF6: ctx->fp_top = (ctx->fp_top - 1) & 7; return 1; /* FDECSTP */
        case 0xF7: ctx->fp_top = (ctx->fp_top + 1) & 7; return 1; /* FINCSTP */
        case 0xF8: { /* FPREM */
            double a = *fp_st(ctx, 0), b = *fp_st(ctx, 1);
            *fp_st(ctx, 0) = fmod(a, b);
            ctx->fp_sw &= ~0x0400u;
            return 1;
        }
        case 0xF9: { /* FYL2XP1 */
            double x = fp_pop(ctx);
            *fp_st(ctx, 0) *= log2(x + 1.0);
            return 1;
        }
        case 0xFA: *fp_st(ctx, 0) = sqrt(*fp_st(ctx, 0)); return 1; /* FSQRT */
        case 0xFB: { /* FSINCOS */
            double v = *fp_st(ctx, 0);
            *fp_st(ctx, 0) = sin(v);
            fp_push(ctx, cos(v));
            ctx->fp_sw &= ~0x0400u;
            return 1;
        }
        case 0xFC: *fp_st(ctx, 0) = fp_round_cw(*fp_st(ctx, 0), ctx->fp_cw); return 1; /* FRNDINT */
        case 0xFD: *fp_st(ctx, 0) = ldexp(*fp_st(ctx, 0), (int)trunc(*fp_st(ctx, 1))); return 1; /* FSCALE */
        case 0xFE: *fp_st(ctx, 0) = sin(*fp_st(ctx, 0)); ctx->fp_sw &= ~0x0400u; return 1; /* FSIN */
        case 0xFF: *fp_st(ctx, 0) = cos(*fp_st(ctx, 0)); ctx->fp_sw &= ~0x0400u; return 1; /* FCOS */
        }
        return 0;

    case 0xDA:
        switch (reg) {
        case 0: if (ctx->eflags & X86_CF) *fp_st(ctx, 0) = *fp_st(ctx, rm); return 1; /* FCMOVB */
        case 1: if (ctx->eflags & X86_ZF) *fp_st(ctx, 0) = *fp_st(ctx, rm); return 1; /* FCMOVE */
        case 2: if (ctx->eflags & (X86_CF | X86_ZF)) *fp_st(ctx, 0) = *fp_st(ctx, rm); return 1; /* FCMOVBE */
        case 3: if (ctx->eflags & X86_PF) *fp_st(ctx, 0) = *fp_st(ctx, rm); return 1; /* FCMOVU */
        case 5:
            if (rm == 1) { /* FUCOMPP */
                fp_compare_sw(ctx, *fp_st(ctx, 0), *fp_st(ctx, 1));
                fp_pop(ctx);
                fp_pop(ctx);
                return 1;
            }
            break;
        }
        return 0;

    case 0xDB:
        switch (reg) {
        case 0: if (!(ctx->eflags & X86_CF)) *fp_st(ctx, 0) = *fp_st(ctx, rm); return 1; /* FCMOVNB */
        case 1: if (!(ctx->eflags & X86_ZF)) *fp_st(ctx, 0) = *fp_st(ctx, rm); return 1; /* FCMOVNE */
        case 2: if (!(ctx->eflags & (X86_CF | X86_ZF))) *fp_st(ctx, 0) = *fp_st(ctx, rm); return 1; /* FCMOVNBE */
        case 3: if (!(ctx->eflags & X86_PF)) *fp_st(ctx, 0) = *fp_st(ctx, rm); return 1; /* FCMOVNU */
        case 4:
            if (d->modrm == 0xE2) { ctx->fp_sw &= 0x7F00u; return 1; } /* FNCLEX */
            if (d->modrm == 0xE3) { /* FNINIT */
                ctx->fp_cw = 0x037Fu; ctx->fp_sw = 0; ctx->fp_top = 0; ctx->fp_tag = 0xFFFFu;
                return 1;
            }
            return 1; /* FNENI/FNDISI/FNSETPM no-op */
        case 5: fp_compare_eflags(ctx, *fp_st(ctx, 0), *fp_st(ctx, rm)); return 1; /* FUCOMI */
        case 6: fp_compare_eflags(ctx, *fp_st(ctx, 0), *fp_st(ctx, rm)); return 1; /* FCOMI */
        }
        return 0;

    case 0xDC: {
        /* Note Intel swapped SUB/SUBR and DIV/DIVR encodings for DC/DE! */
        double s0 = *fp_st(ctx, 0);
        double *si = fp_st(ctx, rm);
        switch (reg) {
        case 0: *si = *si + s0; return 1; /* FADD ST(i), ST(0) */
        case 1: *si = *si * s0; return 1; /* FMUL ST(i), ST(0) */
        case 2: fp_compare_sw(ctx, s0, *si); return 1;
        case 3: fp_compare_sw(ctx, s0, *si); fp_pop(ctx); return 1;
        case 4: *si = s0 - *si; return 1; /* FSUBR ST(i), ST(0) */
        case 5: *si = *si - s0; return 1; /* FSUB  ST(i), ST(0) */
        case 6: *si = s0 / *si; return 1; /* FDIVR ST(i), ST(0) */
        case 7: *si = *si / s0; return 1; /* FDIV  ST(i), ST(0) */
        }
        return 0;
    }

    case 0xDD:
        switch (reg) {
        case 0: return 1; /* FFREE ST(i) */
        case 1: { /* FXCH alias */
            double *a = fp_st(ctx, 0), *b = fp_st(ctx, rm);
            double t = *a; *a = *b; *b = t;
            return 1;
        }
        case 2: *fp_st(ctx, rm) = *fp_st(ctx, 0); return 1; /* FST ST(i) */
        case 3: *fp_st(ctx, rm) = *fp_st(ctx, 0); fp_pop(ctx); return 1; /* FSTP ST(i) */
        case 4: fp_compare_sw(ctx, *fp_st(ctx, 0), *fp_st(ctx, rm)); return 1; /* FUCOM */
        case 5: fp_compare_sw(ctx, *fp_st(ctx, 0), *fp_st(ctx, rm)); fp_pop(ctx); return 1; /* FUCOMP */
        }
        return 0;

    case 0xDE: {
        double s0 = *fp_st(ctx, 0);
        double *si = fp_st(ctx, rm);
        switch (reg) {
        case 0: *si = *si + s0; fp_pop(ctx); return 1; /* FADDP */
        case 1: *si = *si * s0; fp_pop(ctx); return 1; /* FMULP */
        case 2: fp_compare_sw(ctx, s0, *si); fp_pop(ctx); return 1;
        case 3:
            if (rm == 1) { /* FCOMPP */
                fp_compare_sw(ctx, s0, *fp_st(ctx, 1));
                fp_pop(ctx); fp_pop(ctx);
                return 1;
            }
            return 0;
        case 4: *si = s0 - *si; fp_pop(ctx); return 1; /* FSUBRP */
        case 5: *si = *si - s0; fp_pop(ctx); return 1; /* FSUBP  */
        case 6: *si = s0 / *si; fp_pop(ctx); return 1; /* FDIVRP */
        case 7: *si = *si / s0; fp_pop(ctx); return 1; /* FDIVP  */
        }
        return 0;
    }

    case 0xDF:
        switch (reg) {
        case 0: fp_pop(ctx); return 1; /* FFREEP */
        case 4:
            if (d->modrm == 0xE0) { /* FNSTSW AX */
                uint16_t sw = (uint16_t)((ctx->fp_sw & ~0x3800u) | ((uint32_t)ctx->fp_top << 11));
                reg_wr16(ctx, X86_EAX, sw);
                return 1;
            }
            return 0;
        case 5: fp_compare_eflags(ctx, *fp_st(ctx, 0), *fp_st(ctx, rm)); fp_pop(ctx); return 1; /* FUCOMIP */
        case 6: fp_compare_eflags(ctx, *fp_st(ctx, 0), *fp_st(ctx, rm)); fp_pop(ctx); return 1; /* FCOMIP */
        }
        return 0;
    }
    return 0;
}

/* =========================================================================
 * MMX & SSE1 helpers
 * ========================================================================= */

static inline KfcMmx mm_rd_src(const KfcCpuCtx *ctx, const KfcX86Insn *d)
{
    KfcMmx m;
    if (x86_mod(d) == 3)
        m = ctx->mm[x86_rm(d)];
    else
        m.u64 = mem_rd64(ea_calc(ctx, d));
    return m;
}

static inline KfcXmm xmm_rd_src(const KfcCpuCtx *ctx, const KfcX86Insn *d)
{
    KfcXmm x;
    if (x86_mod(d) == 3)
        x = ctx->xmm[x86_rm(d)];
    else
        mem_rd128(ea_calc(ctx, d), &x);
    return x;
}

static inline float xmm_rd_ss(const KfcCpuCtx *ctx, const KfcX86Insn *d)
{
    if (x86_mod(d) == 3)
        return ctx->xmm[x86_rm(d)].f[0];
    uint32_t raw = mem_rd32(ea_calc(ctx, d));
    float f; memcpy(&f, &raw, 4);
    return f;
}

static inline double xmm_rd_sd(const KfcCpuCtx *ctx, const KfcX86Insn *d)
{
    if (x86_mod(d) == 3)
        return ctx->xmm[x86_rm(d)].d[0];
    uint64_t raw = mem_rd64(ea_calc(ctx, d));
    double dv; memcpy(&dv, &raw, 8);
    return dv;
}

static inline int32_t sse_cvt_f32_i32(float v, uint32_t mxcsr, int trunc_mode)
{
    double r;
    if (trunc_mode) {
        r = trunc((double)v);
    } else {
        switch ((mxcsr >> 13) & 3u) {
        case 0: r = rint((double)v); break;
        case 1: r = floor((double)v); break;
        case 2: r = ceil((double)v); break;
        default: r = trunc((double)v); break;
        }
    }
    if (isnan(r) || r < -2147483648.0 || r > 2147483647.0)
        return (int32_t)0x80000000u;
    return (int32_t)r;
}

static inline uint32_t sse_cmp_f32(float a, float b, uint8_t pred)
{
    int r = 0;
    switch (pred & 7u) {
    case 0: r = (a == b); break;
    case 1: r = (a < b); break;
    case 2: r = (a <= b); break;
    case 3: r = (isnan(a) || isnan(b)); break;
    case 4: r = !(a == b); break;
    case 5: r = !(a < b); break;
    case 6: r = !(a <= b); break;
    case 7: r = !(isnan(a) || isnan(b)); break;
    }
    return r ? 0xFFFFFFFFu : 0u;
}

static inline int8_t sat_s8(int v)   { return v < -128 ? -128 : (v > 127 ? 127 : (int8_t)v); }
static inline uint8_t sat_u8(int v)  { return v < 0 ? 0 : (v > 255 ? 255 : (uint8_t)v); }
static inline int16_t sat_s16(int v) { return v < -32768 ? -32768 : (v > 32767 ? 32767 : (int16_t)v); }
static inline uint16_t sat_u16(int v){ return v < 0 ? 0 : (v > 65535 ? 65535 : (uint16_t)v); }

static int exec_mmx(KfcCpuCtx *ctx, const KfcX86Insn *d)
{
    uint8_t op  = d->opcode;
    uint8_t reg = x86_reg(d);
    uint8_t rm  = x86_rm(d);
    uint8_t mod = x86_mod(d);
    KfcMmx *dst = &ctx->mm[reg];

    switch (op) {
    case 0x60: { /* PUNPCKLBW */
        KfcMmx s = mm_rd_src(ctx, d), r;
        for (int i = 0; i < 4; i++) { r.u8[2*i] = dst->u8[i]; r.u8[2*i+1] = s.u8[i]; }
        *dst = r; return 1;
    }
    case 0x61: { /* PUNPCKLWD */
        KfcMmx s = mm_rd_src(ctx, d), r;
        for (int i = 0; i < 2; i++) { r.u16[2*i] = dst->u16[i]; r.u16[2*i+1] = s.u16[i]; }
        *dst = r; return 1;
    }
    case 0x62: { /* PUNPCKLDQ */
        KfcMmx s = mm_rd_src(ctx, d);
        dst->u32[1] = s.u32[0];
        return 1;
    }
    case 0x63: { /* PACKSSWB */
        KfcMmx s = mm_rd_src(ctx, d), r;
        for (int i = 0; i < 4; i++) r.s8[i] = sat_s8(dst->s16[i]);
        for (int i = 0; i < 4; i++) r.s8[i+4] = sat_s8(s.s16[i]);
        *dst = r; return 1;
    }
    case 0x64: { /* PCMPGTB */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 8; i++) dst->u8[i] = (dst->s8[i] > s.s8[i]) ? 0xFFu : 0u;
        return 1;
    }
    case 0x65: { /* PCMPGTW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) dst->u16[i] = (dst->s16[i] > s.s16[i]) ? 0xFFFFu : 0u;
        return 1;
    }
    case 0x66: { /* PCMPGTD */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 2; i++) dst->u32[i] = (dst->s32[i] > s.s32[i]) ? 0xFFFFFFFFu : 0u;
        return 1;
    }
    case 0x67: { /* PACKUSWB */
        KfcMmx s = mm_rd_src(ctx, d), r;
        for (int i = 0; i < 4; i++) r.u8[i] = sat_u8(dst->s16[i]);
        for (int i = 0; i < 4; i++) r.u8[i+4] = sat_u8(s.s16[i]);
        *dst = r; return 1;
    }
    case 0x68: { /* PUNPCKHBW */
        KfcMmx s = mm_rd_src(ctx, d), r;
        for (int i = 0; i < 4; i++) { r.u8[2*i] = dst->u8[i+4]; r.u8[2*i+1] = s.u8[i+4]; }
        *dst = r; return 1;
    }
    case 0x69: { /* PUNPCKHWD */
        KfcMmx s = mm_rd_src(ctx, d), r;
        for (int i = 0; i < 2; i++) { r.u16[2*i] = dst->u16[i+2]; r.u16[2*i+1] = s.u16[i+2]; }
        *dst = r; return 1;
    }
    case 0x6A: { /* PUNPCKHDQ */
        KfcMmx s = mm_rd_src(ctx, d), r;
        r.u32[0] = dst->u32[1]; r.u32[1] = s.u32[1];
        *dst = r; return 1;
    }
    case 0x6B: { /* PACKSSDW */
        KfcMmx s = mm_rd_src(ctx, d), r;
        for (int i = 0; i < 2; i++) r.s16[i] = sat_s16(dst->s32[i]);
        for (int i = 0; i < 2; i++) r.s16[i+2] = sat_s16(s.s32[i]);
        *dst = r; return 1;
    }
    case 0x6E: { /* MOVD mm, r/m32 */
        uint32_t v = rm_rd(ctx, d, 4, NULL);
        dst->u64 = (uint64_t)v;
        return 1;
    }
    case 0x6F: /* MOVQ mm, mm/m64 */
        *dst = mm_rd_src(ctx, d);
        return 1;
    case 0x70: { /* PSHUFW mm, mm/m64, imm8 */
        KfcMmx s = mm_rd_src(ctx, d), r;
        uint8_t imm = (uint8_t)d->imm;
        for (int i = 0; i < 4; i++)
            r.u16[i] = s.u16[(imm >> (2 * i)) & 3u];
        *dst = r;
        return 1;
    }
    case 0x71: { /* PSRLW/PSRAW/PSLLW mm, imm8 */
        uint8_t cnt = (uint8_t)d->imm;
        KfcMmx *m = &ctx->mm[rm];
        for (int i = 0; i < 4; i++) {
            if (reg == 2) m->u16[i] = (cnt < 16) ? (uint16_t)(m->u16[i] >> cnt) : 0u;
            else if (reg == 4) m->s16[i] = (cnt < 16) ? (int16_t)(m->s16[i] >> cnt) : (m->s16[i] < 0 ? -1 : 0);
            else if (reg == 6) m->u16[i] = (cnt < 16) ? (uint16_t)(m->u16[i] << cnt) : 0u;
            else return 0;
        }
        return 1;
    }
    case 0x72: { /* PSRLD/PSRAD/PSLLD mm, imm8 */
        uint8_t cnt = (uint8_t)d->imm;
        KfcMmx *m = &ctx->mm[rm];
        for (int i = 0; i < 2; i++) {
            if (reg == 2) m->u32[i] = (cnt < 32) ? (m->u32[i] >> cnt) : 0u;
            else if (reg == 4) m->s32[i] = (cnt < 32) ? (m->s32[i] >> cnt) : (m->s32[i] < 0 ? -1 : 0);
            else if (reg == 6) m->u32[i] = (cnt < 32) ? (m->u32[i] << cnt) : 0u;
            else return 0;
        }
        return 1;
    }
    case 0x73: { /* PSRLQ/PSLLQ mm, imm8 */
        uint8_t cnt = (uint8_t)d->imm;
        KfcMmx *m = &ctx->mm[rm];
        if (reg == 2) m->u64 = (cnt < 64) ? (m->u64 >> cnt) : 0u;
        else if (reg == 6) m->u64 = (cnt < 64) ? (m->u64 << cnt) : 0u;
        else return 0;
        return 1;
    }
    case 0x74: { /* PCMPEQB */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 8; i++) dst->u8[i] = (dst->u8[i] == s.u8[i]) ? 0xFFu : 0u;
        return 1;
    }
    case 0x75: { /* PCMPEQW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) dst->u16[i] = (dst->u16[i] == s.u16[i]) ? 0xFFFFu : 0u;
        return 1;
    }
    case 0x76: { /* PCMPEQD */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 2; i++) dst->u32[i] = (dst->u32[i] == s.u32[i]) ? 0xFFFFFFFFu : 0u;
        return 1;
    }
    case 0x7E: { /* MOVD r/m32, mm */
        uint32_t ea = (mod == 3) ? 0u : ea_calc(ctx, d);
        rm_wr(ctx, d, dst->u32[0], 4, ea);
        return 1;
    }
    case 0x7F: /* MOVQ mm/m64, mm */
    case 0xE7: /* MOVNTQ m64, mm */
        if (mod == 3) ctx->mm[rm] = *dst;
        else mem_wr64(ea_calc(ctx, d), dst->u64);
        return 1;

    case 0xC4: { /* PINSRW mm, r32/m16, imm8 */
        uint16_t v = (mod == 3) ? reg_rd16(ctx, rm) : mem_rd16(ea_calc(ctx, d));
        dst->u16[d->imm & 3u] = v;
        return 1;
    }
    case 0xC5: { /* PEXTRW r32, mm, imm8 */
        ctx->gpr[reg] = ctx->mm[rm].u16[d->imm & 3u];
        return 1;
    }
    case 0xD1: { /* PSRLW */
        uint64_t cnt = mm_rd_src(ctx, d).u64;
        for (int i = 0; i < 4; i++) dst->u16[i] = (cnt < 16) ? (uint16_t)(dst->u16[i] >> cnt) : 0u;
        return 1;
    }
    case 0xD2: { /* PSRLD */
        uint64_t cnt = mm_rd_src(ctx, d).u64;
        for (int i = 0; i < 2; i++) dst->u32[i] = (cnt < 32) ? (dst->u32[i] >> cnt) : 0u;
        return 1;
    }
    case 0xD3: { /* PSRLQ */
        uint64_t cnt = mm_rd_src(ctx, d).u64;
        dst->u64 = (cnt < 64) ? (dst->u64 >> cnt) : 0u;
        return 1;
    }
    case 0xD5: { /* PMULLW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) dst->s16[i] = (int16_t)((int32_t)dst->s16[i] * (int32_t)s.s16[i]);
        return 1;
    }
    case 0xD7: { /* PMOVMSKB r32, mm */
        uint32_t mask = 0;
        for (int i = 0; i < 8; i++)
            if (ctx->mm[rm].u8[i] & 0x80u) mask |= (1u << i);
        ctx->gpr[reg] = mask;
        return 1;
    }
    case 0xD8: { /* PSUBUSB */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 8; i++) dst->u8[i] = sat_u8((int)dst->u8[i] - (int)s.u8[i]);
        return 1;
    }
    case 0xD9: { /* PSUBUSW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) dst->u16[i] = sat_u16((int)dst->u16[i] - (int)s.u16[i]);
        return 1;
    }
    case 0xDA: { /* PMINUB */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 8; i++) if (s.u8[i] < dst->u8[i]) dst->u8[i] = s.u8[i];
        return 1;
    }
    case 0xDB: dst->u64 &= mm_rd_src(ctx, d).u64; return 1; /* PAND */
    case 0xDC: { /* PADDUSB */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 8; i++) dst->u8[i] = sat_u8((int)dst->u8[i] + (int)s.u8[i]);
        return 1;
    }
    case 0xDD: { /* PADDUSW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) dst->u16[i] = sat_u16((int)dst->u16[i] + (int)s.u16[i]);
        return 1;
    }
    case 0xDE: { /* PMAXUB */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 8; i++) if (s.u8[i] > dst->u8[i]) dst->u8[i] = s.u8[i];
        return 1;
    }
    case 0xDF: dst->u64 = (~dst->u64) & mm_rd_src(ctx, d).u64; return 1; /* PANDN */
    case 0xE0: { /* PAVGB */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 8; i++) dst->u8[i] = (uint8_t)(((unsigned)dst->u8[i] + (unsigned)s.u8[i] + 1u) >> 1);
        return 1;
    }
    case 0xE1: { /* PSRAW */
        uint64_t cnt = mm_rd_src(ctx, d).u64;
        for (int i = 0; i < 4; i++) dst->s16[i] = (cnt < 16) ? (int16_t)(dst->s16[i] >> cnt) : (dst->s16[i] < 0 ? -1 : 0);
        return 1;
    }
    case 0xE2: { /* PSRAD */
        uint64_t cnt = mm_rd_src(ctx, d).u64;
        for (int i = 0; i < 2; i++) dst->s32[i] = (cnt < 32) ? (dst->s32[i] >> cnt) : (dst->s32[i] < 0 ? -1 : 0);
        return 1;
    }
    case 0xE3: { /* PAVGW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) dst->u16[i] = (uint16_t)(((unsigned)dst->u16[i] + (unsigned)s.u16[i] + 1u) >> 1);
        return 1;
    }
    case 0xE4: { /* PMULHUW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) dst->u16[i] = (uint16_t)(((uint32_t)dst->u16[i] * (uint32_t)s.u16[i]) >> 16);
        return 1;
    }
    case 0xE5: { /* PMULHW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) dst->s16[i] = (int16_t)(((int32_t)dst->s16[i] * (int32_t)s.s16[i]) >> 16);
        return 1;
    }
    case 0xE8: { /* PSUBSB */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 8; i++) dst->s8[i] = sat_s8((int)dst->s8[i] - (int)s.s8[i]);
        return 1;
    }
    case 0xE9: { /* PSUBSW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) dst->s16[i] = sat_s16((int)dst->s16[i] - (int)s.s16[i]);
        return 1;
    }
    case 0xEA: { /* PMINSW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) if (s.s16[i] < dst->s16[i]) dst->s16[i] = s.s16[i];
        return 1;
    }
    case 0xEB: dst->u64 |= mm_rd_src(ctx, d).u64; return 1; /* POR */
    case 0xEC: { /* PADDSB */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 8; i++) dst->s8[i] = sat_s8((int)dst->s8[i] + (int)s.s8[i]);
        return 1;
    }
    case 0xED: { /* PADDSW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) dst->s16[i] = sat_s16((int)dst->s16[i] + (int)s.s16[i]);
        return 1;
    }
    case 0xEE: { /* PMAXSW */
        KfcMmx s = mm_rd_src(ctx, d);
        for (int i = 0; i < 4; i++) if (s.s16[i] > dst->s16[i]) dst->s16[i] = s.s16[i];
        return 1;
    }
    case 0xEF: dst->u64 ^= mm_rd_src(ctx, d).u64; return 1; /* PXOR */
    case 0xF1: { /* PSLLW */
        uint64_t cnt = mm_rd_src(ctx, d).u64;
        for (int i = 0; i < 4; i++) dst->u16[i] = (cnt < 16) ? (uint16_t)(dst->u16[i] << cnt) : 0u;
        return 1;
    }
    case 0xF2: { /* PSLLD */
        uint64_t cnt = mm_rd_src(ctx, d).u64;
        for (int i = 0; i < 2; i++) dst->u32[i] = (cnt < 32) ? (dst->u32[i] << cnt) : 0u;
        return 1;
    }
    case 0xF3: { /* PSLLQ */
        uint64_t cnt = mm_rd_src(ctx, d).u64;
        dst->u64 = (cnt < 64) ? (dst->u64 << cnt) : 0u;
        return 1;
    }
    case 0xF5: { /* PMADDWD */
        KfcMmx s = mm_rd_src(ctx, d), r;
        r.s32[0] = (int32_t)dst->s16[0] * s.s16[0] + (int32_t)dst->s16[1] * s.s16[1];
        r.s32[1] = (int32_t)dst->s16[2] * s.s16[2] + (int32_t)dst->s16[3] * s.s16[3];
        *dst = r; return 1;
    }
    case 0xF6: { /* PSADBW */
        KfcMmx s = mm_rd_src(ctx, d);
        uint32_t sum = 0;
        for (int i = 0; i < 8; i++) {
            int diff = (int)dst->u8[i] - (int)s.u8[i];
            sum += (uint32_t)(diff < 0 ? -diff : diff);
        }
        dst->u64 = sum;
        return 1;
    }
    case 0xF7: { /* MASKMOVQ mm1, mm2 */
        KfcMmx *mask = &ctx->mm[rm];
        uint32_t edi = ctx->gpr[X86_EDI];
        for (int i = 0; i < 8; i++)
            if (mask->u8[i] & 0x80u) mem_wr8(edi + (uint32_t)i, dst->u8[i]);
        return 1;
    }
    case 0xF8: { KfcMmx s = mm_rd_src(ctx, d); for (int i = 0; i < 8; i++) dst->u8[i] -= s.u8[i]; return 1; }
    case 0xF9: { KfcMmx s = mm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->u16[i] -= s.u16[i]; return 1; }
    case 0xFA: { KfcMmx s = mm_rd_src(ctx, d); for (int i = 0; i < 2; i++) dst->u32[i] -= s.u32[i]; return 1; }
    case 0xFC: { KfcMmx s = mm_rd_src(ctx, d); for (int i = 0; i < 8; i++) dst->u8[i] += s.u8[i]; return 1; }
    case 0xFD: { KfcMmx s = mm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->u16[i] += s.u16[i]; return 1; }
    case 0xFE: { KfcMmx s = mm_rd_src(ctx, d); for (int i = 0; i < 2; i++) dst->u32[i] += s.u32[i]; return 1; }
    }
    return 0;
}

static int exec_sse(KfcCpuCtx *ctx, const KfcX86Insn *d)
{
    uint8_t op  = d->opcode;
    uint8_t reg = x86_reg(d);
    uint8_t rm  = x86_rm(d);
    uint8_t mod = x86_mod(d);
    int scalar_ss = (d->rep == X86_REP_E);  /* 0xF3 */
    int scalar_sd = (d->rep == X86_REP_NE); /* 0xF2 */
    KfcXmm *dst = &ctx->xmm[reg];

    switch (op) {
    case 0x10: /* MOVUPS / MOVSS / MOVSD load */
        if (scalar_ss) {
            if (mod == 3) {
                dst->f[0] = ctx->xmm[rm].f[0];
            } else {
                memset(dst, 0, sizeof *dst);
                dst->u32[0] = mem_rd32(ea_calc(ctx, d));
            }
        } else if (scalar_sd) {
            if (mod == 3) {
                dst->d[0] = ctx->xmm[rm].d[0];
            } else {
                memset(dst, 0, sizeof *dst);
                dst->u64[0] = mem_rd64(ea_calc(ctx, d));
            }
        } else {
            *dst = xmm_rd_src(ctx, d);
        }
        return 1;

    case 0x11: /* MOVUPS / MOVSS / MOVSD store */
        if (scalar_ss) {
            if (mod == 3) ctx->xmm[rm].f[0] = dst->f[0];
            else mem_wr32(ea_calc(ctx, d), dst->u32[0]);
        } else if (scalar_sd) {
            if (mod == 3) ctx->xmm[rm].d[0] = dst->d[0];
            else mem_wr64(ea_calc(ctx, d), dst->u64[0]);
        } else {
            if (mod == 3) ctx->xmm[rm] = *dst;
            else mem_wr128(ea_calc(ctx, d), dst);
        }
        return 1;

    case 0x12: /* MOVLPS load / MOVHLPS */
        if (mod == 3) {
            dst->u64[0] = ctx->xmm[rm].u64[1];
        } else {
            dst->u64[0] = mem_rd64(ea_calc(ctx, d));
        }
        return 1;

    case 0x13: /* MOVLPS store */
        mem_wr64(ea_calc(ctx, d), dst->u64[0]);
        return 1;

    case 0x14: { /* UNPCKLPS */
        KfcXmm s = xmm_rd_src(ctx, d), r;
        r.u32[0] = dst->u32[0]; r.u32[1] = s.u32[0];
        r.u32[2] = dst->u32[1]; r.u32[3] = s.u32[1];
        *dst = r; return 1;
    }
    case 0x15: { /* UNPCKHPS */
        KfcXmm s = xmm_rd_src(ctx, d), r;
        r.u32[0] = dst->u32[2]; r.u32[1] = s.u32[2];
        r.u32[2] = dst->u32[3]; r.u32[3] = s.u32[3];
        *dst = r; return 1;
    }
    case 0x16: /* MOVHPS load / MOVLHPS */
        if (mod == 3) {
            dst->u64[1] = ctx->xmm[rm].u64[0];
        } else {
            dst->u64[1] = mem_rd64(ea_calc(ctx, d));
        }
        return 1;

    case 0x17: /* MOVHPS store */
        mem_wr64(ea_calc(ctx, d), dst->u64[1]);
        return 1;

    case 0x28: /* MOVAPS load */
        *dst = xmm_rd_src(ctx, d);
        return 1;

    case 0x29: /* MOVAPS store */
    case 0x2B: /* MOVNTPS store */
        if (mod == 3) ctx->xmm[rm] = *dst;
        else mem_wr128(ea_calc(ctx, d), dst);
        return 1;

    case 0x2A: /* CVTPI2PS / CVTSI2SS / CVTSI2SD */
        if (scalar_ss) {
            int32_t v = (int32_t)rm_rd(ctx, d, 4, NULL);
            dst->f[0] = (float)v;
        } else if (scalar_sd) {
            int32_t v = (int32_t)rm_rd(ctx, d, 4, NULL);
            dst->d[0] = (double)v;
        } else {
            KfcMmx m = mm_rd_src(ctx, d);
            dst->f[0] = (float)m.s32[0];
            dst->f[1] = (float)m.s32[1];
        }
        return 1;

    case 0x2C: /* CVTTPS2PI / CVTTSS2SI / CVTTSD2SI */
    case 0x2D: { /* CVTPS2PI / CVTSS2SI / CVTSD2SI */
        int trunc_m = (op == 0x2C);
        if (scalar_ss) {
            ctx->gpr[reg] = (uint32_t)sse_cvt_f32_i32(xmm_rd_ss(ctx, d), ctx->mxcsr, trunc_m);
        } else if (scalar_sd) {
            double v = xmm_rd_sd(ctx, d);
            double r = trunc_m ? trunc(v) : rint(v);
            ctx->gpr[reg] = (isnan(r) || r < -2147483648.0 || r > 2147483647.0)
                            ? 0x80000000u : (uint32_t)(int32_t)r;
        } else {
            uint64_t raw = (mod == 3) ? ctx->xmm[rm].u64[0] : mem_rd64(ea_calc(ctx, d));
            float f[2]; memcpy(f, &raw, 8);
            ctx->mm[reg].s32[0] = sse_cvt_f32_i32(f[0], ctx->mxcsr, trunc_m);
            ctx->mm[reg].s32[1] = sse_cvt_f32_i32(f[1], ctx->mxcsr, trunc_m);
        }
        return 1;
    }

    case 0x2E: /* UCOMISS / UCOMISD */
    case 0x2F: /* COMISS / COMISD */
        if (d->has_66)
            fp_compare_eflags(ctx, dst->d[0], xmm_rd_sd(ctx, d));
        else
            fp_compare_eflags(ctx, (double)dst->f[0], (double)xmm_rd_ss(ctx, d));
        return 1;

    case 0x50: { /* MOVMSKPS */
        uint32_t m = 0;
        for (int i = 0; i < 4; i++)
            if (ctx->xmm[rm].u32[i] & 0x80000000u) m |= (1u << i);
        ctx->gpr[reg] = m;
        return 1;
    }
    case 0x51: /* SQRT */
        if (scalar_ss) dst->f[0] = sqrtf(xmm_rd_ss(ctx, d));
        else if (scalar_sd) dst->d[0] = sqrt(xmm_rd_sd(ctx, d));
        else { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->f[i] = sqrtf(s.f[i]); }
        return 1;
    case 0x52: /* RSQRT */
        if (scalar_ss) dst->f[0] = 1.0f / sqrtf(xmm_rd_ss(ctx, d));
        else { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->f[i] = 1.0f / sqrtf(s.f[i]); }
        return 1;
    case 0x53: /* RCP */
        if (scalar_ss) dst->f[0] = 1.0f / xmm_rd_ss(ctx, d);
        else { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->f[i] = 1.0f / s.f[i]; }
        return 1;
    case 0x54: { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->u32[i] &= s.u32[i]; return 1; }
    case 0x55: { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->u32[i] = (~dst->u32[i]) & s.u32[i]; return 1; }
    case 0x56: { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->u32[i] |= s.u32[i]; return 1; }
    case 0x57: { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->u32[i] ^= s.u32[i]; return 1; }
    case 0x58: /* ADD */
        if (scalar_ss) dst->f[0] += xmm_rd_ss(ctx, d);
        else if (scalar_sd) dst->d[0] += xmm_rd_sd(ctx, d);
        else { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->f[i] += s.f[i]; }
        return 1;
    case 0x59: /* MUL */
        if (scalar_ss) dst->f[0] *= xmm_rd_ss(ctx, d);
        else if (scalar_sd) dst->d[0] *= xmm_rd_sd(ctx, d);
        else { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->f[i] *= s.f[i]; }
        return 1;
    case 0x5A: /* CVTSS2SD / CVTSD2SS */
        if (scalar_ss) dst->d[0] = (double)xmm_rd_ss(ctx, d);
        else if (scalar_sd) dst->f[0] = (float)xmm_rd_sd(ctx, d);
        else return 0;
        return 1;
    case 0x5C: /* SUB */
        if (scalar_ss) dst->f[0] -= xmm_rd_ss(ctx, d);
        else if (scalar_sd) dst->d[0] -= xmm_rd_sd(ctx, d);
        else { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->f[i] -= s.f[i]; }
        return 1;
    case 0x5D: /* MIN */
        if (scalar_ss) { float b = xmm_rd_ss(ctx, d); dst->f[0] = (dst->f[0] < b) ? dst->f[0] : b; }
        else if (scalar_sd) { double b = xmm_rd_sd(ctx, d); dst->d[0] = (dst->d[0] < b) ? dst->d[0] : b; }
        else { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->f[i] = (dst->f[i] < s.f[i]) ? dst->f[i] : s.f[i]; }
        return 1;
    case 0x5E: /* DIV */
        if (scalar_ss) dst->f[0] /= xmm_rd_ss(ctx, d);
        else if (scalar_sd) dst->d[0] /= xmm_rd_sd(ctx, d);
        else { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->f[i] /= s.f[i]; }
        return 1;
    case 0x5F: /* MAX */
        if (scalar_ss) { float b = xmm_rd_ss(ctx, d); dst->f[0] = (dst->f[0] > b) ? dst->f[0] : b; }
        else if (scalar_sd) { double b = xmm_rd_sd(ctx, d); dst->d[0] = (dst->d[0] > b) ? dst->d[0] : b; }
        else { KfcXmm s = xmm_rd_src(ctx, d); for (int i = 0; i < 4; i++) dst->f[i] = (dst->f[i] > s.f[i]) ? dst->f[i] : s.f[i]; }
        return 1;

    case 0xAE: /* LDMXCSR / STMXCSR / LFENCE / MFENCE / SFENCE / FXSAVE / FXRSTOR */
        if (mod == 3 && (reg == 5 || reg == 6 || reg == 7)) {
            __sync_synchronize();
            return 1; /* LFENCE / MFENCE / SFENCE */
        }
        if (mod != 3) {
            uint32_t ea = ea_calc(ctx, d);
            if (reg == 2) { ctx->mxcsr = mem_rd32(ea); return 1; } /* LDMXCSR */
            if (reg == 3) { mem_wr32(ea, ctx->mxcsr); return 1; }  /* STMXCSR */
            if (reg == 0) { /* FXSAVE */
                mem_wr16(ea + 0u, ctx->fp_cw);
                mem_wr16(ea + 2u, (uint16_t)((ctx->fp_sw & ~0x3800u) | ((uint32_t)ctx->fp_top << 11)));
                uint8_t ftw = 0;
                for (int i = 0; i < 8; i++) {
                    if (((ctx->fp_tag >> (i * 2)) & 3u) != 3u)
                        ftw |= (uint8_t)(1u << i);
                }
                mem_wr8(ea + 4u, ftw);
                mem_wr32(ea + 24u, ctx->mxcsr);
                for (int i = 0; i < 8; i++)
                    fp_st80(ea + 32u + (uint32_t)(i * 16), ctx->fp_st[(ctx->fp_top + i) & 7]);
                for (int i = 0; i < 8; i++)
                    mem_wr128(ea + 160u + (uint32_t)(i * 16), &ctx->xmm[i]);
                return 1;
            }
            if (reg == 1) { /* FXRSTOR */
                uint16_t cw = mem_rd16(ea + 0u);
                uint16_t sw = mem_rd16(ea + 2u);
                uint8_t ftw = mem_rd8(ea + 4u);
                uint32_t mx = mem_rd32(ea + 24u);
                int top = (sw >> 11) & 7;
                double st_vals[8];
                KfcXmm xm_vals[8];
                for (int i = 0; i < 8; i++)
                    st_vals[i] = fp_ld80(ea + 32u + (uint32_t)(i * 16));
                for (int i = 0; i < 8; i++)
                    mem_rd128(ea + 160u + (uint32_t)(i * 16), &xm_vals[i]);
                ctx->fp_cw  = cw;
                ctx->fp_sw  = sw;
                ctx->fp_top = top;
                ctx->mxcsr  = mx;
                uint16_t tag = 0;
                for (int i = 0; i < 8; i++)
                    tag |= (uint16_t)((((ftw >> i) & 1u) ? 0u : 3u) << (i * 2));
                ctx->fp_tag = tag;
                for (int i = 0; i < 8; i++)
                    ctx->fp_st[(top + i) & 7] = st_vals[i];
                for (int i = 0; i < 8; i++)
                    ctx->xmm[i] = xm_vals[i];
                return 1;
            }
        }
        return 0; /* Reject unsupported 0F AE sub-opcodes explicitly */

    case 0xC2: { /* CMPPS / CMPSS */
        uint8_t pred = (uint8_t)d->imm;
        if (scalar_ss) {
            dst->u32[0] = sse_cmp_f32(dst->f[0], xmm_rd_ss(ctx, d), pred);
        } else {
            KfcXmm s = xmm_rd_src(ctx, d);
            for (int i = 0; i < 4; i++)
                dst->u32[i] = sse_cmp_f32(dst->f[i], s.f[i], pred);
        }
        return 1;
    }

    case 0xC6: { /* SHUFPS */
        KfcXmm s = xmm_rd_src(ctx, d), r;
        uint8_t imm = (uint8_t)d->imm;
        r.u32[0] = dst->u32[(imm >> 0) & 3u];
        r.u32[1] = dst->u32[(imm >> 2) & 3u];
        r.u32[2] = s.u32[(imm >> 4) & 3u];
        r.u32[3] = s.u32[(imm >> 6) & 3u];
        *dst = r;
        return 1;
    }
    }
    return 0;
}

/* =========================================================================
 * Control transfer helper (kernel thunks, return sentinel, preempt check)
 * ========================================================================= */

static int transfer_to(KfcCpuCtx *ctx, uint32_t from_va, uint32_t target_va)
{
    if (target_va == ctx->ret_sentinel) {
        ctx->eip = target_va;
        ctx->exit_reason = 1;
        return 0;
    }
    if (target_va >= KFC_THUNK_BASE && target_va < KFC_THUNK_LIMIT) {
        if (kfc_cpu_is_thunk_va(target_va) && kfc_cpu_try_kernel_thunk(ctx, target_va)) {
            if (ctx->eip == ctx->ret_sentinel) {
                ctx->exit_reason = 1;
                return 0;
            }
            return 1;
        }
        ctx->exit_reason = 2;
        ctx->fault_va = target_va;
        ctx->eip = from_va;
        return 0;
    }
    ctx->eip = target_va;
    if (target_va <= from_va)
        kfc_cpu_check_preempt(target_va);
    return 1;
}

/* =========================================================================
 * String instructions (MOVS / CMPS / STOS / LODS / SCAS)
 * ========================================================================= */

static int exec_string(KfcCpuCtx *ctx, const KfcX86Insn *d)
{
    uint8_t op = d->opcode;
    int sz = (op & 1u) ? d->op_size : 1;
    int32_t step = (ctx->eflags & X86_DF) ? -sz : sz;
    int rep = d->rep;
    int a16 = (d->addr_size == 2);

    uint32_t count = rep ? (a16 ? (uint32_t)reg_rd16(ctx, X86_ECX) : ctx->gpr[X86_ECX]) : 1u;
    if (rep && count == 0)
        return 1;

    uint32_t seg_base = (d->seg == X86_SEG_FS) ? ctx->fs_base : 0u;

    if (a16) {
        uint16_t si = reg_rd16(ctx, X86_ESI);
        uint16_t di = reg_rd16(ctx, X86_EDI);
        switch (op & 0xFEu) {
        case 0xA4: /* MOVS */
            while (count--) {
                uint32_t v = mem_rd_sz((uint32_t)si + seg_base, sz);
                mem_wr_sz((uint32_t)di, v, sz);
                si = (uint16_t)(si + step);
                di = (uint16_t)(di + step);
            }
            reg_wr16(ctx, X86_ESI, si);
            reg_wr16(ctx, X86_EDI, di);
            if (rep) reg_wr16(ctx, X86_ECX, 0);
            return 1;
        case 0xA6: /* CMPS */
            while (count--) {
                uint32_t a = mem_rd_sz((uint32_t)si + seg_base, sz);
                uint32_t b = mem_rd_sz((uint32_t)di, sz);
                alu_sub(ctx, a, b, 0, sz);
                si = (uint16_t)(si + step);
                di = (uint16_t)(di + step);
                if (rep == X86_REP_E  && !(ctx->eflags & X86_ZF)) break;
                if (rep == X86_REP_NE &&  (ctx->eflags & X86_ZF)) break;
            }
            reg_wr16(ctx, X86_ESI, si);
            reg_wr16(ctx, X86_EDI, di);
            if (rep) reg_wr16(ctx, X86_ECX, (uint16_t)count);
            return 1;
        case 0xAA: { /* STOS */
            uint32_t val = reg_rd_sz(ctx, X86_EAX, sz);
            while (count--) {
                mem_wr_sz((uint32_t)di, val, sz);
                di = (uint16_t)(di + step);
            }
            reg_wr16(ctx, X86_EDI, di);
            if (rep) reg_wr16(ctx, X86_ECX, 0);
            return 1;
        }
        case 0xAC: /* LODS */
            while (count--) {
                reg_wr_sz(ctx, X86_EAX, mem_rd_sz((uint32_t)si + seg_base, sz), sz);
                si = (uint16_t)(si + step);
            }
            reg_wr16(ctx, X86_ESI, si);
            if (rep) reg_wr16(ctx, X86_ECX, 0);
            return 1;
        case 0xAE: { /* SCAS */
            uint32_t a = reg_rd_sz(ctx, X86_EAX, sz);
            while (count--) {
                uint32_t b = mem_rd_sz((uint32_t)di, sz);
                alu_sub(ctx, a, b, 0, sz);
                di = (uint16_t)(di + step);
                if (rep == X86_REP_E  && !(ctx->eflags & X86_ZF)) break;
                if (rep == X86_REP_NE &&  (ctx->eflags & X86_ZF)) break;
            }
            reg_wr16(ctx, X86_EDI, di);
            if (rep) reg_wr16(ctx, X86_ECX, (uint16_t)count);
            return 1;
        }
        }
        return 0;
    }

    switch (op & 0xFEu) {
    case 0xA4: /* MOVS */
        if (rep && !(ctx->eflags & X86_DF) && d->seg != X86_SEG_FS) {
            uint32_t src = ctx->gpr[X86_ESI];
            uint32_t dst = ctx->gpr[X86_EDI];
            uint64_t bytes = (uint64_t)count * (uint64_t)sz;
            if (bytes <= 0x04000000ULL &&
                (uint64_t)src + bytes < KFC_MMIO_THRESHOLD &&
                (uint64_t)dst + bytes < KFC_MMIO_THRESHOLD &&
                (dst + bytes <= src || src + bytes <= dst)) {
                memcpy(ram_ptr(dst), ram_ptr(src), (size_t)bytes);
                ctx->gpr[X86_ESI] = src + (uint32_t)bytes;
                ctx->gpr[X86_EDI] = dst + (uint32_t)bytes;
                ctx->gpr[X86_ECX] = 0;
                return 1;
            }
        }
        while (count--) {
            uint32_t src_va = ctx->gpr[X86_ESI] + (d->seg == X86_SEG_FS ? ctx->fs_base : 0u);
            uint32_t v = mem_rd_sz(src_va, sz);
            mem_wr_sz(ctx->gpr[X86_EDI], v, sz);
            ctx->gpr[X86_ESI] += (uint32_t)step;
            ctx->gpr[X86_EDI] += (uint32_t)step;
        }
        if (rep) ctx->gpr[X86_ECX] = 0;
        return 1;

    case 0xA6: /* CMPS */
        while (count--) {
            uint32_t src_va = ctx->gpr[X86_ESI] + (d->seg == X86_SEG_FS ? ctx->fs_base : 0u);
            uint32_t a = mem_rd_sz(src_va, sz);
            uint32_t b = mem_rd_sz(ctx->gpr[X86_EDI], sz);
            alu_sub(ctx, a, b, 0, sz);
            ctx->gpr[X86_ESI] += (uint32_t)step;
            ctx->gpr[X86_EDI] += (uint32_t)step;
            if (rep == X86_REP_E  && !(ctx->eflags & X86_ZF)) break;
            if (rep == X86_REP_NE &&  (ctx->eflags & X86_ZF)) break;
        }
        if (rep) ctx->gpr[X86_ECX] = count;
        return 1;

    case 0xAA: { /* STOS */
        uint32_t val = reg_rd_sz(ctx, X86_EAX, sz);
        if (rep && !(ctx->eflags & X86_DF)) {
            uint32_t dst = ctx->gpr[X86_EDI];
            uint64_t bytes = (uint64_t)count * (uint64_t)sz;
            if (bytes <= 0x04000000ULL && (uint64_t)dst + bytes < KFC_MMIO_THRESHOLD) {
                uint8_t *p = ram_ptr(dst);
                if (sz == 1) {
                    memset(p, (int)(val & 0xFFu), (size_t)bytes);
                } else if (val == 0) {
                    memset(p, 0, (size_t)bytes);
                } else if (sz == 4) {
                    for (uint32_t k = 0; k < count; k++)
                        memcpy(p + (size_t)k * 4u, &val, 4);
                } else {
                    uint16_t v16 = (uint16_t)val;
                    for (uint32_t k = 0; k < count; k++)
                        memcpy(p + (size_t)k * 2u, &v16, 2);
                }
                ctx->gpr[X86_EDI] = dst + (uint32_t)bytes;
                ctx->gpr[X86_ECX] = 0;
                return 1;
            }
        }
        while (count--) {
            mem_wr_sz(ctx->gpr[X86_EDI], val, sz);
            ctx->gpr[X86_EDI] += (uint32_t)step;
        }
        if (rep) ctx->gpr[X86_ECX] = 0;
        return 1;
    }

    case 0xAC: /* LODS */
        while (count--) {
            uint32_t src_va = ctx->gpr[X86_ESI] + (d->seg == X86_SEG_FS ? ctx->fs_base : 0u);
            reg_wr_sz(ctx, X86_EAX, mem_rd_sz(src_va, sz), sz);
            ctx->gpr[X86_ESI] += (uint32_t)step;
        }
        if (rep) ctx->gpr[X86_ECX] = 0;
        return 1;

    case 0xAE: { /* SCAS */
        uint32_t a = reg_rd_sz(ctx, X86_EAX, sz);
        while (count--) {
            uint32_t b = mem_rd_sz(ctx->gpr[X86_EDI], sz);
            alu_sub(ctx, a, b, 0, sz);
            ctx->gpr[X86_EDI] += (uint32_t)step;
            if (rep == X86_REP_E  && !(ctx->eflags & X86_ZF)) break;
            if (rep == X86_REP_NE &&  (ctx->eflags & X86_ZF)) break;
        }
        if (rep) ctx->gpr[X86_ECX] = count;
        return 1;
    }
    }
    return 0;
}

/* =========================================================================
 * 1-byte opcode map (map == 0)
 * ========================================================================= */

static int exec_map0(KfcCpuCtx *ctx, const KfcX86Insn *d, uint32_t next_eip)
{
    uint8_t op = d->opcode;
    int sz = d->op_size;

    /* 0x00 .. 0x3F: Standard 8-op ALU block (ADD, OR, ADC, SBB, AND, SUB, XOR, CMP) */
    if (op < 0x40) {
        uint8_t kind = op & 7u;
        int alu_id = (op >> 3) & 7;
        int wb = 1;
        if (kind < 4) {
            int opsz = (kind & 1u) ? sz : 1;
            if ((kind & 2u) == 0) { /* rm, reg */
                uint32_t ea = 0;
                uint32_t a = rm_rd(ctx, d, opsz, &ea);
                uint32_t b = reg_rd_sz(ctx, x86_reg(d), opsz);
                uint32_t r = alu_op(ctx, alu_id, a, b, opsz, &wb);
                if (wb) rm_wr(ctx, d, r, opsz, ea);
            } else { /* reg, rm */
                uint32_t a = reg_rd_sz(ctx, x86_reg(d), opsz);
                uint32_t b = rm_rd(ctx, d, opsz, NULL);
                uint32_t r = alu_op(ctx, alu_id, a, b, opsz, &wb);
                if (wb) reg_wr_sz(ctx, x86_reg(d), r, opsz);
            }
            ctx->eip = next_eip;
            return 1;
        }
        if (kind == 4 || kind == 5) { /* AL/EAX, imm */
            int opsz = (kind == 4) ? 1 : sz;
            uint32_t a = reg_rd_sz(ctx, X86_EAX, opsz);
            uint32_t r = alu_op(ctx, alu_id, a, d->imm, opsz, &wb);
            if (wb) reg_wr_sz(ctx, X86_EAX, r, opsz);
            ctx->eip = next_eip;
            return 1;
        }
        /* Segment push/pop and BCD ops */
        switch (op) {
        case 0x06: case 0x0E: case 0x16: case 0x1E: /* PUSH ES/CS/SS/DS */
            if (sz == 2) push16(ctx, 0x23u); else push32(ctx, 0x23u);
            ctx->eip = next_eip; return 1;
        case 0x07: case 0x17: case 0x1F: /* POP ES/SS/DS */
            if (sz == 2) (void)pop16(ctx); else (void)pop32(ctx);
            ctx->eip = next_eip; return 1;
        case 0x27: { /* DAA */
            uint8_t al = reg_rd8(ctx, X86_EAX);
            int cf = (ctx->eflags & X86_CF) != 0;
            int af = (ctx->eflags & X86_AF) != 0;
            uint8_t old_al = al;
            if ((al & 0x0Fu) > 9 || af) {
                uint16_t tmp = (uint16_t)al + 6u;
                al = (uint8_t)tmp;
                cf = cf || (tmp > 0xFFu);
                af = 1;
            } else af = 0;
            if (old_al > 0x99u || (ctx->eflags & X86_CF)) { al += 0x60u; cf = 1; } else cf = 0;
            reg_wr8(ctx, X86_EAX, al);
            ctx->eflags = (ctx->eflags & ~(X86_CF | X86_AF)) | (cf ? X86_CF : 0u) | (af ? X86_AF : 0u);
            set_szp(ctx, al, 1);
            ctx->eip = next_eip; return 1;
        }
        case 0x2F: { /* DAS */
            uint8_t al = reg_rd8(ctx, X86_EAX);
            int cf = (ctx->eflags & X86_CF) != 0;
            int af = (ctx->eflags & X86_AF) != 0;
            uint8_t old_al = al;
            if ((al & 0x0Fu) > 9 || af) {
                int tmp = (int)al - 6;
                al = (uint8_t)tmp;
                cf = cf || (tmp < 0);
                af = 1;
            } else af = 0;
            if (old_al > 0x99u || (ctx->eflags & X86_CF)) { al -= 0x60u; cf = 1; } else cf = 0;
            reg_wr8(ctx, X86_EAX, al);
            ctx->eflags = (ctx->eflags & ~(X86_CF | X86_AF)) | (cf ? X86_CF : 0u) | (af ? X86_AF : 0u);
            set_szp(ctx, al, 1);
            ctx->eip = next_eip; return 1;
        }
        }
        return 0;
    }

    /* 0x40..0x4F: INC/DEC r16/32 */
    if (op >= 0x40 && op <= 0x4F) {
        uint8_t r = op & 7u;
        uint32_t v = reg_rd_sz(ctx, r, sz);
        reg_wr_sz(ctx, r, (op < 0x48) ? alu_inc(ctx, v, sz) : alu_dec(ctx, v, sz), sz);
        ctx->eip = next_eip;
        return 1;
    }

    /* 0x50..0x5F: PUSH/POP r16/32 */
    if (op >= 0x50 && op <= 0x57) {
        uint8_t r = op & 7u;
        if (sz == 2) push16(ctx, reg_rd16(ctx, r));
        else push32(ctx, ctx->gpr[r]);
        ctx->eip = next_eip;
        return 1;
    }
    if (op >= 0x58 && op <= 0x5F) {
        uint8_t r = op & 7u;
        if (sz == 2) reg_wr16(ctx, r, pop16(ctx));
        else ctx->gpr[r] = pop32(ctx);
        ctx->eip = next_eip;
        return 1;
    }

    /* 0x70..0x7F: Jcc rel8 */
    if (op >= 0x70 && op <= 0x7F) {
        if (eval_cc(ctx->eflags, op & 0xFu)) {
            uint32_t target = next_eip + (uint32_t)(int32_t)(int8_t)d->imm;
            return transfer_to(ctx, d->va, target);
        }
        ctx->eip = next_eip;
        return 1;
    }

    /* 0xB0..0xBF: MOV r8/r16/r32, imm */
    if (op >= 0xB0 && op <= 0xB7) {
        reg_wr8(ctx, op & 7u, (uint8_t)d->imm);
        ctx->eip = next_eip;
        return 1;
    }
    if (op >= 0xB8 && op <= 0xBF) {
        reg_wr_sz(ctx, op & 7u, d->imm, sz);
        ctx->eip = next_eip;
        return 1;
    }

    /* 0xD8..0xDF: x87 FPU */
    if (op >= 0xD8 && op <= 0xDF) {
        if (!exec_x87(ctx, d))
            return 0;
        ctx->eip = next_eip;
        return 1;
    }

    switch (op) {
    case 0x60: { /* PUSHAD / PUSHA */
        uint32_t orig_esp = ctx->gpr[X86_ESP];
        if (sz == 2) {
            push16(ctx, reg_rd16(ctx, X86_EAX)); push16(ctx, reg_rd16(ctx, X86_ECX));
            push16(ctx, reg_rd16(ctx, X86_EDX)); push16(ctx, reg_rd16(ctx, X86_EBX));
            push16(ctx, (uint16_t)orig_esp);     push16(ctx, reg_rd16(ctx, X86_EBP));
            push16(ctx, reg_rd16(ctx, X86_ESI)); push16(ctx, reg_rd16(ctx, X86_EDI));
        } else {
            push32(ctx, ctx->gpr[X86_EAX]); push32(ctx, ctx->gpr[X86_ECX]);
            push32(ctx, ctx->gpr[X86_EDX]); push32(ctx, ctx->gpr[X86_EBX]);
            push32(ctx, orig_esp);          push32(ctx, ctx->gpr[X86_EBP]);
            push32(ctx, ctx->gpr[X86_ESI]); push32(ctx, ctx->gpr[X86_EDI]);
        }
        ctx->eip = next_eip; return 1;
    }
    case 0x61: /* POPAD / POPA */
        if (sz == 2) {
            reg_wr16(ctx, X86_EDI, pop16(ctx)); reg_wr16(ctx, X86_ESI, pop16(ctx));
            reg_wr16(ctx, X86_EBP, pop16(ctx)); (void)pop16(ctx);
            reg_wr16(ctx, X86_EBX, pop16(ctx)); reg_wr16(ctx, X86_EDX, pop16(ctx));
            reg_wr16(ctx, X86_ECX, pop16(ctx)); reg_wr16(ctx, X86_EAX, pop16(ctx));
        } else {
            ctx->gpr[X86_EDI] = pop32(ctx); ctx->gpr[X86_ESI] = pop32(ctx);
            ctx->gpr[X86_EBP] = pop32(ctx); (void)pop32(ctx);
            ctx->gpr[X86_EBX] = pop32(ctx); ctx->gpr[X86_EDX] = pop32(ctx);
            ctx->gpr[X86_ECX] = pop32(ctx); ctx->gpr[X86_EAX] = pop32(ctx);
        }
        ctx->eip = next_eip; return 1;

    case 0x68: /* PUSH immv */
        if (sz == 2) push16(ctx, (uint16_t)d->imm); else push32(ctx, d->imm);
        ctx->eip = next_eip; return 1;
    case 0x6A: /* PUSH imm8 (sign-extended) */
        if (sz == 2) push16(ctx, (uint16_t)(int16_t)(int8_t)d->imm);
        else push32(ctx, (uint32_t)(int32_t)(int8_t)d->imm);
        ctx->eip = next_eip; return 1;

    case 0x69:
    case 0x6B: { /* IMUL r, rm, immv / imm8 */
        int64_t a = sext_sz(rm_rd(ctx, d, sz, NULL), sz);
        int64_t b = (op == 0x6B) ? (int64_t)(int8_t)d->imm : (int64_t)sext_sz(d->imm, sz);
        int64_t prod = a * b;
        uint32_t res = (uint32_t)prod & mask_sz(sz);
        reg_wr_sz(ctx, x86_reg(d), res, sz);
        int ov = (prod != (int64_t)sext_sz(res, sz));
        ctx->eflags = (ctx->eflags & ~(X86_CF | X86_OF)) | (ov ? (X86_CF | X86_OF) : 0u);
        ctx->eip = next_eip; return 1;
    }

    case 0x80:
    case 0x82:
    case 0x81:
    case 0x83: { /* Grp1: ALU rm, imm */
        int opsz = (op == 0x80 || op == 0x82) ? 1 : sz;
        uint32_t imm = (op == 0x83) ? (uint32_t)(int32_t)(int8_t)d->imm : d->imm;
        uint32_t ea = 0;
        uint32_t a = rm_rd(ctx, d, opsz, &ea);
        int wb = 1;
        uint32_t r = alu_op(ctx, x86_reg(d), a, imm, opsz, &wb);
        if (wb) rm_wr(ctx, d, r, opsz, ea);
        ctx->eip = next_eip; return 1;
    }

    case 0x84:
    case 0x85: { /* TEST rm, reg */
        int opsz = (op == 0x84) ? 1 : sz;
        uint32_t a = rm_rd(ctx, d, opsz, NULL);
        uint32_t b = reg_rd_sz(ctx, x86_reg(d), opsz);
        alu_logic(ctx, a & b, opsz);
        ctx->eip = next_eip; return 1;
    }

    case 0x86:
    case 0x87: { /* XCHG rm, reg */
        int opsz = (op == 0x86) ? 1 : sz;
        uint32_t ea = 0;
        uint32_t a = rm_rd(ctx, d, opsz, &ea);
        uint32_t b = reg_rd_sz(ctx, x86_reg(d), opsz);
        if (x86_mod(d) != 3 && ea < KFC_MMIO_THRESHOLD && opsz == 4) {
            uint32_t prev;
            __atomic_exchange((uint32_t *)ram_ptr(ea), &b, &prev, __ATOMIC_SEQ_CST);
            reg_wr_sz(ctx, x86_reg(d), prev, 4);
        } else {
            rm_wr(ctx, d, b, opsz, ea);
            reg_wr_sz(ctx, x86_reg(d), a, opsz);
        }
        ctx->eip = next_eip; return 1;
    }

    case 0x88:
    case 0x89: { /* MOV rm, reg */
        int opsz = (op == 0x88) ? 1 : sz;
        uint32_t ea = (x86_mod(d) == 3) ? 0u : ea_calc(ctx, d);
        rm_wr(ctx, d, reg_rd_sz(ctx, x86_reg(d), opsz), opsz, ea);
        ctx->eip = next_eip; return 1;
    }
    case 0x8A:
    case 0x8B: { /* MOV reg, rm */
        int opsz = (op == 0x8A) ? 1 : sz;
        reg_wr_sz(ctx, x86_reg(d), rm_rd(ctx, d, opsz, NULL), opsz);
        ctx->eip = next_eip; return 1;
    }
    case 0x8C: { /* MOV rm16, Sreg */
        uint32_t ea = (x86_mod(d) == 3) ? 0u : ea_calc(ctx, d);
        uint16_t sel = (x86_reg(d) == 1) ? 0x1Bu : (x86_reg(d) == 4) ? 0x3Bu : 0x23u;
        rm_wr(ctx, d, sel, (x86_mod(d) == 3) ? sz : 2, ea);
        ctx->eip = next_eip; return 1;
    }
    case 0x8D: /* LEA reg, m */
        reg_wr_sz(ctx, x86_reg(d), ea_calc(ctx, d), sz);
        ctx->eip = next_eip; return 1;
    case 0x8E: /* MOV Sreg, rm16 (flat mode no-op) */
        ctx->eip = next_eip; return 1;
    case 0x8F: { /* POP rm */
        uint32_t v = (sz == 2) ? pop16(ctx) : pop32(ctx);
        uint32_t ea = (x86_mod(d) == 3) ? 0u : ea_calc(ctx, d);
        rm_wr(ctx, d, v, sz, ea);
        ctx->eip = next_eip; return 1;
    }

    case 0x90: /* NOP */
        ctx->eip = next_eip; return 1;
    case 0x91: case 0x92: case 0x93: case 0x94: case 0x95: case 0x96: case 0x97: {
        uint8_t r = op & 7u;
        uint32_t a = reg_rd_sz(ctx, X86_EAX, sz);
        uint32_t b = reg_rd_sz(ctx, r, sz);
        reg_wr_sz(ctx, X86_EAX, b, sz);
        reg_wr_sz(ctx, r, a, sz);
        ctx->eip = next_eip; return 1;
    }
    case 0x98: /* CBW / CWDE */
        if (sz == 2) reg_wr16(ctx, X86_EAX, (uint16_t)(int16_t)(int8_t)reg_rd8(ctx, X86_EAX));
        else ctx->gpr[X86_EAX] = (uint32_t)(int32_t)(int16_t)reg_rd16(ctx, X86_EAX);
        ctx->eip = next_eip; return 1;
    case 0x99: /* CWD / CDQ */
        if (sz == 2) reg_wr16(ctx, X86_EDX, (reg_rd16(ctx, X86_EAX) & 0x8000u) ? 0xFFFFu : 0u);
        else ctx->gpr[X86_EDX] = (ctx->gpr[X86_EAX] & 0x80000000u) ? 0xFFFFFFFFu : 0u;
        ctx->eip = next_eip; return 1;
    case 0x9B: /* WAIT / FWAIT */
        ctx->eip = next_eip; return 1;
    case 0x9C: /* PUSHFD / PUSHF */
        if (sz == 2) push16(ctx, (uint16_t)(ctx->eflags | 0x0002u));
        else push32(ctx, ctx->eflags | 0x0002u);
        ctx->eip = next_eip; return 1;
    case 0x9D: { /* POPFD / POPF */
        uint32_t keep_mask = 0x00240DD5u; /* CF,PF,AF,ZF,SF,IF,DF,OF,AC,ID */
        if (sz == 2) {
            uint16_t v = pop16(ctx);
            ctx->eflags = (ctx->eflags & 0xFFFF0000u) | ((uint32_t)v & 0x0DD5u) | 0x0002u;
        } else {
            uint32_t v = pop32(ctx);
            ctx->eflags = (v & keep_mask) | 0x0002u;
        }
        ctx->eip = next_eip; return 1;
    }
    case 0x9E: { /* SAHF */
        uint8_t ah = reg_rd8(ctx, 4);
        ctx->eflags = (ctx->eflags & ~0xD5u) | ((uint32_t)ah & 0xD5u) | 0x02u;
        ctx->eip = next_eip; return 1;
    }
    case 0x9F: /* LAHF */
        reg_wr8(ctx, 4, (uint8_t)((ctx->eflags & 0xD5u) | 0x02u));
        ctx->eip = next_eip; return 1;

    case 0xA0: case 0xA1: { /* MOV AL/EAX, moffs */
        int opsz = (op == 0xA0) ? 1 : sz;
        uint32_t va = d->imm + (d->seg == X86_SEG_FS ? ctx->fs_base : 0u);
        reg_wr_sz(ctx, X86_EAX, mem_rd_sz(va, opsz), opsz);
        ctx->eip = next_eip; return 1;
    }
    case 0xA2: case 0xA3: { /* MOV moffs, AL/EAX */
        int opsz = (op == 0xA2) ? 1 : sz;
        uint32_t va = d->imm + (d->seg == X86_SEG_FS ? ctx->fs_base : 0u);
        mem_wr_sz(va, reg_rd_sz(ctx, X86_EAX, opsz), opsz);
        ctx->eip = next_eip; return 1;
    }
    case 0xA4: case 0xA5: case 0xA6: case 0xA7:
    case 0xAA: case 0xAB: case 0xAC: case 0xAD: case 0xAE: case 0xAF:
        exec_string(ctx, d);
        ctx->eip = next_eip; return 1;

    case 0xA8: case 0xA9: { /* TEST AL/EAX, imm */
        int opsz = (op == 0xA8) ? 1 : sz;
        alu_logic(ctx, reg_rd_sz(ctx, X86_EAX, opsz) & d->imm, opsz);
        ctx->eip = next_eip; return 1;
    }

    case 0xC0: case 0xC1:
    case 0xD0: case 0xD1:
    case 0xD2: case 0xD3: { /* Grp2: shifts/rotates */
        int opsz = (op & 1u) ? sz : 1;
        uint32_t cnt = (op < 0xD0) ? d->imm : (op < 0xD2) ? 1u : reg_rd8(ctx, X86_ECX);
        uint32_t ea = 0;
        uint32_t v = rm_rd(ctx, d, opsz, &ea);
        uint32_t r = alu_shift(ctx, x86_reg(d), v, cnt, opsz);
        rm_wr(ctx, d, r, opsz, ea);
        ctx->eip = next_eip; return 1;
    }

    case 0xC2: /* RET imm16 */
    case 0xC3: { /* RET */
        uint32_t ret = (sz == 2) ? (uint32_t)pop16(ctx) : pop32(ctx);
        if (op == 0xC2)
            ctx->gpr[X86_ESP] += d->imm;
        return transfer_to(ctx, d->va, ret);
    }

    case 0xC6: case 0xC7: { /* MOV rm, imm */
        int opsz = (op == 0xC6) ? 1 : sz;
        uint32_t ea = (x86_mod(d) == 3) ? 0u : ea_calc(ctx, d);
        rm_wr(ctx, d, d->imm, opsz, ea);
        ctx->eip = next_eip; return 1;
    }

    case 0xC8: { /* ENTER imm16, imm8 */
        uint32_t frame_sz = d->imm;
        uint32_t nesting = d->imm2 & 31u;
        push32(ctx, ctx->gpr[X86_EBP]);
        uint32_t frame_temp = ctx->gpr[X86_ESP];
        if (nesting > 0) {
            for (uint32_t i = 1; i < nesting; i++) {
                ctx->gpr[X86_EBP] -= 4u;
                push32(ctx, mem_rd32(ctx->gpr[X86_EBP]));
            }
            push32(ctx, frame_temp);
        }
        ctx->gpr[X86_EBP] = frame_temp;
        ctx->gpr[X86_ESP] -= frame_sz;
        ctx->eip = next_eip; return 1;
    }
    case 0xC9: /* LEAVE */
        ctx->gpr[X86_ESP] = ctx->gpr[X86_EBP];
        if (sz == 2) reg_wr16(ctx, X86_EBP, pop16(ctx));
        else ctx->gpr[X86_EBP] = pop32(ctx);
        ctx->eip = next_eip; return 1;

    case 0xCC: /* INT3: debug slide byte, step over cleanly */
        ctx->eip = next_eip; return 1;
    case 0xCD: /* INT imm8 */
        if (d->imm == 0x2Du) {
            kfc_cpu_debug_service(ctx->gpr[X86_EAX], ctx->gpr[X86_ECX]);
            /* Xbox kernel INT 2D skips the trailing 0xCC slide byte if present. */
            if (mem_rd8(next_eip) == 0xCCu)
                next_eip += 1u;
            ctx->eip = next_eip;
            return 1;
        }
        if (d->imm == 0x03u) {
            ctx->eip = next_eip;
            return 1;
        }
        return 0;

    case 0xD6: /* SALC */
        reg_wr8(ctx, X86_EAX, (ctx->eflags & X86_CF) ? 0xFFu : 0x00u);
        ctx->eip = next_eip; return 1;
    case 0xD7: { /* XLATB */
        uint32_t va = (d->addr_size == 2)
                      ? (uint16_t)(reg_rd16(ctx, X86_EBX) + reg_rd8(ctx, X86_EAX))
                      : (ctx->gpr[X86_EBX] + reg_rd8(ctx, X86_EAX));
        if (d->seg == X86_SEG_FS) va += ctx->fs_base;
        reg_wr8(ctx, X86_EAX, mem_rd8(va));
        ctx->eip = next_eip; return 1;
    }

    case 0xE0: case 0xE1: case 0xE2: { /* LOOPNE / LOOPE / LOOP */
        uint32_t c = (d->addr_size == 2) ? (uint16_t)(reg_rd16(ctx, X86_ECX) - 1u)
                                         : (ctx->gpr[X86_ECX] - 1u);
        if (d->addr_size == 2) reg_wr16(ctx, X86_ECX, (uint16_t)c);
        else ctx->gpr[X86_ECX] = c;
        int take = (c != 0);
        if (op == 0xE0) take = take && !(ctx->eflags & X86_ZF);
        if (op == 0xE1) take = take &&  (ctx->eflags & X86_ZF);
        if (take)
            return transfer_to(ctx, d->va, next_eip + (uint32_t)(int32_t)(int8_t)d->imm);
        ctx->eip = next_eip; return 1;
    }
    case 0xE3: { /* JECXZ / JCXZ */
        uint32_t c = (d->addr_size == 2) ? reg_rd16(ctx, X86_ECX) : ctx->gpr[X86_ECX];
        if (c == 0)
            return transfer_to(ctx, d->va, next_eip + (uint32_t)(int32_t)(int8_t)d->imm);
        ctx->eip = next_eip; return 1;
    }

    case 0xE4: case 0xE5: case 0xEC: case 0xED: { /* IN */
        int opsz = (op & 1u) ? sz : 1;
        uint32_t port = (op < 0xEC) ? (d->imm & 0xFFu) : (ctx->gpr[X86_EDX] & 0xFFFFu);
        reg_wr_sz(ctx, X86_EAX, kfc_cpu_port_in(port, opsz), opsz);
        ctx->eip = next_eip; return 1;
    }
    case 0xE6: case 0xE7: case 0xEE: case 0xEF: { /* OUT */
        int opsz = (op & 1u) ? sz : 1;
        uint32_t port = (op < 0xEE) ? (d->imm & 0xFFu) : (ctx->gpr[X86_EDX] & 0xFFFFu);
        kfc_cpu_port_out(port, reg_rd_sz(ctx, X86_EAX, opsz), opsz);
        ctx->eip = next_eip; return 1;
    }

    case 0xE8: { /* CALL relv */
        uint32_t target = next_eip + (uint32_t)sext_sz(d->imm, sz);
        if (sz == 2) push16(ctx, (uint16_t)next_eip);
        else push32(ctx, next_eip);
        return transfer_to(ctx, d->va, target);
    }
    case 0xE9: { /* JMP relv */
        uint32_t target = next_eip + (uint32_t)sext_sz(d->imm, sz);
        return transfer_to(ctx, d->va, target);
    }
    case 0xEB: { /* JMP rel8 */
        uint32_t target = next_eip + (uint32_t)(int32_t)(int8_t)d->imm;
        return transfer_to(ctx, d->va, target);
    }

    case 0xF5: ctx->eflags ^= X86_CF; ctx->eip = next_eip; return 1; /* CMC */
    case 0xF8: ctx->eflags &= ~X86_CF; ctx->eip = next_eip; return 1; /* CLC */
    case 0xF9: ctx->eflags |= X86_CF; ctx->eip = next_eip; return 1; /* STC */
    case 0xFA: ctx->eflags &= ~X86_IF; ctx->eip = next_eip; return 1; /* CLI */
    case 0xFB: ctx->eflags |= X86_IF; ctx->eip = next_eip; return 1; /* STI */
    case 0xFC: ctx->eflags &= ~X86_DF; ctx->eip = next_eip; return 1; /* CLD */
    case 0xFD: ctx->eflags |= X86_DF; ctx->eip = next_eip; return 1; /* STD */

    case 0xF6:
    case 0xF7: { /* Grp3: TEST, NOT, NEG, MUL, IMUL, DIV, IDIV */
        int opsz = (op == 0xF6) ? 1 : sz;
        uint32_t ea = 0;
        uint32_t v = rm_rd(ctx, d, opsz, &ea);
        switch (x86_reg(d)) {
        case 0:
        case 1: /* TEST rm, imm */
            alu_logic(ctx, v & d->imm, opsz);
            break;
        case 2: /* NOT rm */
            rm_wr(ctx, d, (~v) & mask_sz(opsz), opsz, ea);
            break;
        case 3: { /* NEG rm */
            uint32_t r = alu_sub(ctx, 0u, v, 0u, opsz);
            ctx->eflags = (ctx->eflags & ~X86_CF) | ((v != 0) ? X86_CF : 0u);
            rm_wr(ctx, d, r, opsz, ea);
            break;
        }
        case 4: { /* MUL rm */
            int ov = 0;
            if (opsz == 1) {
                uint16_t p = (uint16_t)reg_rd8(ctx, X86_EAX) * (uint16_t)v;
                reg_wr16(ctx, X86_EAX, p);
                ov = (p >> 8) != 0;
            } else if (opsz == 2) {
                uint32_t p = (uint32_t)reg_rd16(ctx, X86_EAX) * v;
                reg_wr16(ctx, X86_EAX, (uint16_t)p);
                reg_wr16(ctx, X86_EDX, (uint16_t)(p >> 16));
                ov = (p >> 16) != 0;
            } else {
                uint64_t p = (uint64_t)ctx->gpr[X86_EAX] * (uint64_t)v;
                ctx->gpr[X86_EAX] = (uint32_t)p;
                ctx->gpr[X86_EDX] = (uint32_t)(p >> 32);
                ov = (p >> 32) != 0;
            }
            ctx->eflags = (ctx->eflags & ~(X86_CF | X86_OF)) | (ov ? (X86_CF | X86_OF) : 0u);
            break;
        }
        case 5: { /* IMUL rm */
            int ov = 0;
            if (opsz == 1) {
                int16_t p = (int16_t)(int8_t)reg_rd8(ctx, X86_EAX) * (int16_t)(int8_t)v;
                reg_wr16(ctx, X86_EAX, (uint16_t)p);
                ov = (p != (int16_t)(int8_t)p);
            } else if (opsz == 2) {
                int32_t p = (int32_t)(int16_t)reg_rd16(ctx, X86_EAX) * (int32_t)(int16_t)v;
                reg_wr16(ctx, X86_EAX, (uint16_t)p);
                reg_wr16(ctx, X86_EDX, (uint16_t)((uint32_t)p >> 16));
                ov = (p != (int32_t)(int16_t)p);
            } else {
                int64_t p = (int64_t)(int32_t)ctx->gpr[X86_EAX] * (int64_t)(int32_t)v;
                ctx->gpr[X86_EAX] = (uint32_t)p;
                ctx->gpr[X86_EDX] = (uint32_t)((uint64_t)p >> 32);
                ov = (p != (int64_t)(int32_t)p);
            }
            ctx->eflags = (ctx->eflags & ~(X86_CF | X86_OF)) | (ov ? (X86_CF | X86_OF) : 0u);
            break;
        }
        case 6: { /* DIV rm */
            if (v == 0) { ctx->exit_reason = 2; ctx->fault_va = d->va; return 0; }
            if (opsz == 1) {
                uint32_t num = (uint32_t)reg_rd16(ctx, X86_EAX);
                uint32_t q = num / v;
                uint32_t r = num % v;
                if (q > 0xFFu) { ctx->exit_reason = 2; ctx->fault_va = d->va; return 0; }
                reg_wr8(ctx, X86_EAX, (uint8_t)q);
                reg_wr8(ctx, 4, (uint8_t)r);
            } else if (opsz == 2) {
                uint32_t num = ((uint32_t)reg_rd16(ctx, X86_EDX) << 16) | reg_rd16(ctx, X86_EAX);
                uint32_t q = num / v;
                uint32_t r = num % v;
                if (q > 0xFFFFu) { ctx->exit_reason = 2; ctx->fault_va = d->va; return 0; }
                reg_wr16(ctx, X86_EAX, (uint16_t)q);
                reg_wr16(ctx, X86_EDX, (uint16_t)r);
            } else {
                uint64_t num = ((uint64_t)ctx->gpr[X86_EDX] << 32) | ctx->gpr[X86_EAX];
                uint64_t q = num / (uint64_t)v;
                uint64_t r = num % (uint64_t)v;
                if (q > 0xFFFFFFFFULL) { ctx->exit_reason = 2; ctx->fault_va = d->va; return 0; }
                ctx->gpr[X86_EAX] = (uint32_t)q;
                ctx->gpr[X86_EDX] = (uint32_t)r;
            }
            break;
        }
        case 7: { /* IDIV rm */
            int64_t div = sext_sz(v, opsz);
            if (div == 0) { ctx->exit_reason = 2; ctx->fault_va = d->va; return 0; }
            if (opsz == 1) {
                int32_t num = (int32_t)(int16_t)reg_rd16(ctx, X86_EAX);
                int32_t q = num / (int32_t)div;
                int32_t r = num % (int32_t)div;
                if (q < -128 || q > 127) { ctx->exit_reason = 2; ctx->fault_va = d->va; return 0; }
                reg_wr8(ctx, X86_EAX, (uint8_t)(int8_t)q);
                reg_wr8(ctx, 4, (uint8_t)(int8_t)r);
            } else if (opsz == 2) {
                int64_t num = (int64_t)(int32_t)(((uint32_t)reg_rd16(ctx, X86_EDX) << 16) | reg_rd16(ctx, X86_EAX));
                int64_t q = num / div;
                int64_t r = num % div;
                if (q < -32768 || q > 32767) { ctx->exit_reason = 2; ctx->fault_va = d->va; return 0; }
                reg_wr16(ctx, X86_EAX, (uint16_t)(int16_t)q);
                reg_wr16(ctx, X86_EDX, (uint16_t)(int16_t)r);
            } else {
                int64_t num = (int64_t)(((uint64_t)ctx->gpr[X86_EDX] << 32) | ctx->gpr[X86_EAX]);
                if (num == INT64_MIN && div == -1) { ctx->exit_reason = 2; ctx->fault_va = d->va; return 0; }
                int64_t q = num / div;
                int64_t r = num % div;
                if (q < (int64_t)INT32_MIN || q > (int64_t)INT32_MAX) { ctx->exit_reason = 2; ctx->fault_va = d->va; return 0; }
                ctx->gpr[X86_EAX] = (uint32_t)(int32_t)q;
                ctx->gpr[X86_EDX] = (uint32_t)(int32_t)r;
            }
            break;
        }
        }
        ctx->eip = next_eip; return 1;
    }

    case 0xFE: { /* Grp4: INC/DEC rm8 */
        uint32_t ea = 0;
        uint32_t v = rm_rd(ctx, d, 1, &ea);
        if (x86_reg(d) == 0) rm_wr(ctx, d, alu_inc(ctx, v, 1), 1, ea);
        else if (x86_reg(d) == 1) rm_wr(ctx, d, alu_dec(ctx, v, 1), 1, ea);
        else return 0;
        ctx->eip = next_eip; return 1;
    }

    case 0xFF: { /* Grp5: INC, DEC, CALL rm, JMP rm, PUSH rm */
        uint8_t sub = x86_reg(d);
        uint32_t ea = 0;
        uint32_t v = rm_rd(ctx, d, sz, &ea);
        switch (sub) {
        case 0: rm_wr(ctx, d, alu_inc(ctx, v, sz), sz, ea); ctx->eip = next_eip; return 1;
        case 1: rm_wr(ctx, d, alu_dec(ctx, v, sz), sz, ea); ctx->eip = next_eip; return 1;
        case 2: /* CALL rm */
            if (sz == 2) push16(ctx, (uint16_t)next_eip);
            else push32(ctx, next_eip);
            return transfer_to(ctx, d->va, v);
        case 4: /* JMP rm */
            return transfer_to(ctx, d->va, v);
        case 6: /* PUSH rm */
            if (sz == 2) push16(ctx, (uint16_t)v); else push32(ctx, v);
            ctx->eip = next_eip; return 1;
        }
        return 0;
    }
    }

    return 0;
}

/* =========================================================================
 * 2-byte opcode map (map == 1, 0x0F xx)
 * ========================================================================= */

static int exec_bit_op(KfcCpuCtx *ctx, const KfcX86Insn *d, int kind, int is_imm)
{
    int sz = d->op_size;
    int bits = sz * 8;
    int32_t raw_idx = is_imm ? (int32_t)(uint8_t)d->imm : sext_sz(reg_rd_sz(ctx, x86_reg(d), sz), sz);
    uint32_t bit = (uint32_t)raw_idx & (uint32_t)(bits - 1);
    uint32_t mask = 1u << bit;

    if (x86_mod(d) == 3) {
        uint32_t v = reg_rd_sz(ctx, x86_rm(d), sz);
        ctx->eflags = (ctx->eflags & ~X86_CF) | ((v & mask) ? X86_CF : 0u);
        if (kind == 1) v |= mask;
        else if (kind == 2) v &= ~mask;
        else if (kind == 3) v ^= mask;
        if (kind != 0) reg_wr_sz(ctx, x86_rm(d), v, sz);
    } else {
        uint32_t ea = ea_calc(ctx, d);
        if (!is_imm) {
            /* Signed bit offset adjusts memory word address (arithmetic shift). */
            int32_t word_off = (sz == 2) ? (raw_idx >> 4) : (raw_idx >> 5);
            ea += (uint32_t)(word_off * sz);
        }
        uint32_t v = mem_rd_sz(ea, sz);
        ctx->eflags = (ctx->eflags & ~X86_CF) | ((v & mask) ? X86_CF : 0u);
        if (kind == 1) v |= mask;
        else if (kind == 2) v &= ~mask;
        else if (kind == 3) v ^= mask;
        if (kind != 0) mem_wr_sz(ea, v, sz);
    }
    return 1;
}

static int exec_map1(KfcCpuCtx *ctx, const KfcX86Insn *d, uint32_t next_eip)
{
    uint8_t op = d->opcode;
    int sz = d->op_size;

    /* 0x40..0x4F: CMOVcc */
    if (op >= 0x40 && op <= 0x4F) {
        uint32_t src = rm_rd(ctx, d, sz, NULL);
        if (eval_cc(ctx->eflags, op & 0xFu))
            reg_wr_sz(ctx, x86_reg(d), src, sz);
        ctx->eip = next_eip;
        return 1;
    }

    /* 0x80..0x8F: Jcc relv */
    if (op >= 0x80 && op <= 0x8F) {
        if (eval_cc(ctx->eflags, op & 0xFu)) {
            uint32_t target = next_eip + (uint32_t)sext_sz(d->imm, sz);
            return transfer_to(ctx, d->va, target);
        }
        ctx->eip = next_eip;
        return 1;
    }

    /* 0x90..0x9F: SETcc */
    if (op >= 0x90 && op <= 0x9F) {
        uint32_t ea = (x86_mod(d) == 3) ? 0u : ea_calc(ctx, d);
        rm_wr(ctx, d, eval_cc(ctx->eflags, op & 0xFu) ? 1u : 0u, 1, ea);
        ctx->eip = next_eip;
        return 1;
    }

    /* 0xC8..0xCF: BSWAP r32 */
    if (op >= 0xC8 && op <= 0xCF) {
        uint8_t r = op & 7u;
        uint32_t v = ctx->gpr[r];
        ctx->gpr[r] = ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
                      ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);
        ctx->eip = next_eip;
        return 1;
    }

    /* SSE1 opcodes */
    if ((op >= 0x10 && op <= 0x17) || (op >= 0x28 && op <= 0x2F) ||
        (op >= 0x50 && op <= 0x5F) || op == 0xAE || op == 0xC2 || op == 0xC6) {
        if (!exec_sse(ctx, d))
            return 0;
        ctx->eip = next_eip;
        return 1;
    }

    /* MMX opcodes */
    if ((op >= 0x60 && op <= 0x76) || op == 0x7E || op == 0x7F ||
        op == 0xC4 || op == 0xC5 || (op >= 0xD0 && op <= 0xFE)) {
        if (!exec_mmx(ctx, d))
            return 0;
        ctx->eip = next_eip;
        return 1;
    }

    switch (op) {
    case 0x09: /* WBINVD */
    case 0x0D: /* PREFETCH */
    case 0x18: /* PREFETCHNTA/T0/T1/T2 */
    case 0x1F: /* Multi-byte NOP */
    case 0x77: /* EMMS */
        ctx->eip = next_eip; return 1;

    case 0x31: { /* RDTSC */
        uint64_t t = kfc_cpu_rdtsc();
        ctx->gpr[X86_EAX] = (uint32_t)t;
        ctx->gpr[X86_EDX] = (uint32_t)(t >> 32);
        ctx->eip = next_eip; return 1;
    }

    case 0xA0: case 0xA8: /* PUSH FS / GS */
        if (sz == 2) push16(ctx, 0x3Bu); else push32(ctx, 0x3Bu);
        ctx->eip = next_eip; return 1;
    case 0xA1: case 0xA9: /* POP FS / GS */
        if (sz == 2) (void)pop16(ctx); else (void)pop32(ctx);
        ctx->eip = next_eip; return 1;

    case 0xA2: { /* CPUID */
        uint32_t id[4] = {0, 0, 0, 0};
        kfc_cpu_cpuid(ctx->gpr[X86_EAX], ctx->gpr[X86_ECX], id);
        ctx->gpr[X86_EAX] = id[0];
        ctx->gpr[X86_EBX] = id[1];
        ctx->gpr[X86_ECX] = id[2];
        ctx->gpr[X86_EDX] = id[3];
        ctx->eip = next_eip; return 1;
    }

    case 0xA3: exec_bit_op(ctx, d, 0, 0); ctx->eip = next_eip; return 1; /* BT */
    case 0xAB: exec_bit_op(ctx, d, 1, 0); ctx->eip = next_eip; return 1; /* BTS */
    case 0xB3: exec_bit_op(ctx, d, 2, 0); ctx->eip = next_eip; return 1; /* BTR */
    case 0xBB: exec_bit_op(ctx, d, 3, 0); ctx->eip = next_eip; return 1; /* BTC */
    case 0xBA: { /* Grp8: BT/BTS/BTR/BTC rm, imm8 */
        uint8_t sub = x86_reg(d);
        if (sub < 4 || sub > 7) return 0;
        exec_bit_op(ctx, d, sub - 4, 1);
        ctx->eip = next_eip; return 1;
    }

    case 0xA4:
    case 0xA5: { /* SHLD rm, reg, imm8/CL */
        uint32_t cnt = ((op == 0xA4) ? d->imm : reg_rd8(ctx, X86_ECX)) & 31u;
        if (cnt != 0) {
            uint32_t ea = 0;
            uint32_t dst = rm_rd(ctx, d, sz, &ea);
            uint32_t src = reg_rd_sz(ctx, x86_reg(d), sz);
            uint32_t bits = (uint32_t)(sz * 8);
            uint32_t res, cf;
            if (cnt <= bits) {
                cf  = (dst >> (bits - cnt)) & 1u;
                res = ((dst << cnt) | (cnt == bits ? src : (src >> (bits - cnt)))) & mask_sz(sz);
            } else {
                uint32_t c2 = cnt - bits;
                cf  = (src >> (bits - c2)) & 1u;
                res = (src << c2) & mask_sz(sz);
            }
            rm_wr(ctx, d, res, sz, ea);
            uint32_t of = (cnt == 1) ? (((res ^ dst) >> (bits - 1)) & 1u) : 0u;
            ctx->eflags = (ctx->eflags & ~(X86_CF | X86_OF)) | (cf ? X86_CF : 0u) | (of ? X86_OF : 0u);
            set_szp(ctx, res, sz);
        }
        ctx->eip = next_eip; return 1;
    }

    case 0xAC:
    case 0xAD: { /* SHRD rm, reg, imm8/CL */
        uint32_t cnt = ((op == 0xAC) ? d->imm : reg_rd8(ctx, X86_ECX)) & 31u;
        if (cnt != 0) {
            uint32_t ea = 0;
            uint32_t dst = rm_rd(ctx, d, sz, &ea);
            uint32_t src = reg_rd_sz(ctx, x86_reg(d), sz);
            uint32_t bits = (uint32_t)(sz * 8);
            uint32_t res, cf;
            if (cnt <= bits) {
                cf  = (dst >> (cnt - 1)) & 1u;
                res = ((dst >> cnt) | (cnt == bits ? src : (src << (bits - cnt)))) & mask_sz(sz);
            } else {
                uint32_t c2 = cnt - bits;
                cf  = (src >> (c2 - 1)) & 1u;
                res = (src >> c2) & mask_sz(sz);
            }
            rm_wr(ctx, d, res, sz, ea);
            uint32_t of = (cnt == 1) ? (((res ^ dst) >> (bits - 1)) & 1u) : 0u;
            ctx->eflags = (ctx->eflags & ~(X86_CF | X86_OF)) | (cf ? X86_CF : 0u) | (of ? X86_OF : 0u);
            set_szp(ctx, res, sz);
        }
        ctx->eip = next_eip; return 1;
    }

    case 0xAF: { /* IMUL reg, rm */
        int64_t a = sext_sz(reg_rd_sz(ctx, x86_reg(d), sz), sz);
        int64_t b = sext_sz(rm_rd(ctx, d, sz, NULL), sz);
        int64_t prod = a * b;
        uint32_t res = (uint32_t)prod & mask_sz(sz);
        reg_wr_sz(ctx, x86_reg(d), res, sz);
        int ov = (prod != (int64_t)sext_sz(res, sz));
        ctx->eflags = (ctx->eflags & ~(X86_CF | X86_OF)) | (ov ? (X86_CF | X86_OF) : 0u);
        ctx->eip = next_eip; return 1;
    }

    case 0xB0:
    case 0xB1: { /* CMPXCHG rm, reg */
        int opsz = (op == 0xB0) ? 1 : sz;
        uint32_t ea = 0;
        uint32_t acc = reg_rd_sz(ctx, X86_EAX, opsz);
        uint32_t src = reg_rd_sz(ctx, x86_reg(d), opsz);
        uint32_t dst;
        if (d->lock && x86_mod(d) != 3) {
            ea = ea_calc(ctx, d);
            if (ea < KFC_MMIO_THRESHOLD && opsz == 4) {
                uint32_t exp = acc;
                int ok = __atomic_compare_exchange_n((uint32_t *)ram_ptr(ea), &exp, src,
                                                     0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
                alu_sub(ctx, acc, exp, 0, 4);
                if (!ok) ctx->gpr[X86_EAX] = exp;
                ctx->eip = next_eip; return 1;
            }
        }
        dst = rm_rd(ctx, d, opsz, &ea);
        alu_sub(ctx, acc, dst, 0, opsz);
        if (acc == dst)
            rm_wr(ctx, d, src, opsz, ea);
        else
            reg_wr_sz(ctx, X86_EAX, dst, opsz);
        ctx->eip = next_eip; return 1;
    }

    case 0xB6: /* MOVZX reg, rm8 */
        reg_wr_sz(ctx, x86_reg(d), rm_rd(ctx, d, 1, NULL) & 0xFFu, sz);
        ctx->eip = next_eip; return 1;
    case 0xB7: /* MOVZX reg, rm16 */
        reg_wr_sz(ctx, x86_reg(d), rm_rd(ctx, d, 2, NULL) & 0xFFFFu, sz);
        ctx->eip = next_eip; return 1;
    case 0xBE: /* MOVSX reg, rm8 */
        reg_wr_sz(ctx, x86_reg(d), (uint32_t)(int32_t)(int8_t)rm_rd(ctx, d, 1, NULL), sz);
        ctx->eip = next_eip; return 1;
    case 0xBF: /* MOVSX reg, rm16 */
        reg_wr_sz(ctx, x86_reg(d), (uint32_t)(int32_t)(int16_t)rm_rd(ctx, d, 2, NULL), sz);
        ctx->eip = next_eip; return 1;

    case 0xBC: { /* BSF reg, rm */
        uint32_t v = rm_rd(ctx, d, sz, NULL) & mask_sz(sz);
        if (v == 0) {
            ctx->eflags |= X86_ZF;
        } else {
            ctx->eflags &= ~X86_ZF;
            uint32_t idx = (uint32_t)__builtin_ctz(v);
            reg_wr_sz(ctx, x86_reg(d), idx, sz);
        }
        ctx->eip = next_eip; return 1;
    }
    case 0xBD: { /* BSR reg, rm */
        uint32_t v = rm_rd(ctx, d, sz, NULL) & mask_sz(sz);
        if (v == 0) {
            ctx->eflags |= X86_ZF;
        } else {
            ctx->eflags &= ~X86_ZF;
            uint32_t idx = 31u - (uint32_t)__builtin_clz(v);
            reg_wr_sz(ctx, x86_reg(d), idx, sz);
        }
        ctx->eip = next_eip; return 1;
    }

    case 0xC0:
    case 0xC1: { /* XADD rm, reg */
        int opsz = (op == 0xC0) ? 1 : sz;
        uint32_t ea = 0;
        uint32_t src = reg_rd_sz(ctx, x86_reg(d), opsz);
        if (d->lock && x86_mod(d) != 3 && opsz == 4) {
            ea = ea_calc(ctx, d);
            if (ea < KFC_MMIO_THRESHOLD) {
                uint32_t oldv = __atomic_fetch_add((uint32_t *)ram_ptr(ea), src, __ATOMIC_SEQ_CST);
                alu_add(ctx, oldv, src, 0, 4);
                ctx->gpr[x86_reg(d)] = oldv;
                ctx->eip = next_eip; return 1;
            }
        }
        uint32_t dst = rm_rd(ctx, d, opsz, &ea);
        uint32_t sum = alu_add(ctx, dst, src, 0, opsz);
        reg_wr_sz(ctx, x86_reg(d), dst, opsz);
        rm_wr(ctx, d, sum, opsz, ea);
        ctx->eip = next_eip; return 1;
    }

    case 0xC7: { /* CMPXCHG8B m64 */
        if (x86_reg(d) != 1 || x86_mod(d) == 3)
            return 0;
        uint32_t ea = ea_calc(ctx, d);
        uint64_t exp = ((uint64_t)ctx->gpr[X86_EDX] << 32) | ctx->gpr[X86_EAX];
        uint64_t des = ((uint64_t)ctx->gpr[X86_ECX] << 32) | ctx->gpr[X86_EBX];
        if (ea < KFC_MMIO_THRESHOLD) {
            int ok = __atomic_compare_exchange_n((uint64_t *)ram_ptr(ea), &exp, des,
                                                 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            if (ok) {
                ctx->eflags |= X86_ZF;
            } else {
                ctx->eflags &= ~X86_ZF;
                ctx->gpr[X86_EAX] = (uint32_t)exp;
                ctx->gpr[X86_EDX] = (uint32_t)(exp >> 32);
            }
        } else {
            uint64_t cur = mem_rd64(ea);
            if (cur == exp) {
                mem_wr64(ea, des);
                ctx->eflags |= X86_ZF;
            } else {
                ctx->eflags &= ~X86_ZF;
                ctx->gpr[X86_EAX] = (uint32_t)cur;
                ctx->gpr[X86_EDX] = (uint32_t)(cur >> 32);
            }
        }
        ctx->eip = next_eip; return 1;
    }
    }

    return 0;
}

/* =========================================================================
 * Public step & run loop
 * ========================================================================= */

int kfc_x86_interp_step(KfcCpuCtx *ctx, const KfcX86Insn *insn)
{
    uint32_t next_eip = insn->va + insn->len;
    ctx->insn_count++;

    int ok = (insn->map == 0) ? exec_map0(ctx, insn, next_eip)
                              : exec_map1(ctx, insn, next_eip);
    if (!ok) {
        if (ctx->exit_reason == 0) {
            ctx->exit_reason = 3;
            ctx->fault_va = insn->va;
            fprintf(stderr,
                    "[KFC-CPU] unimplemented x86 insn at 0x%08X: map=%u op=0x%02X "
                    "modrm=0x%02X rep=%u 66=%u len=%u\n",
                    insn->va, insn->map, insn->opcode, insn->modrm,
                    insn->rep, insn->has_66, insn->len);
        }
        return 0;
    }
    return ctx->exit_reason == 0;
}

void kfc_x86_interp_run(KfcCpuCtx *ctx)
{
    KfcX86Insn insn;
    uint32_t trace[16] = {0};
    unsigned trace_idx = 0;
    while (ctx->exit_reason == 0) {
        uint32_t eip = ctx->eip;
        if (eip == ctx->ret_sentinel) {
            ctx->exit_reason = 1;
            break;
        }
        if (eip >= KFC_THUNK_BASE && eip < KFC_THUNK_LIMIT) {
            if (!transfer_to(ctx, eip, eip))
                break;
            continue;
        }
        if (kfc_hooks_is_hooked_va(eip)) {
            if (kfc_hooks_before_insn(ctx))
                continue;
        }
        trace[trace_idx++ & 15u] = eip;
        int len = kfc_x86_decode(ram_ptr(eip), 15, eip, &insn);
        if (len <= 0) {
            ctx->exit_reason = 2;
            ctx->fault_va = eip;
            fprintf(stderr, "[KFC-CPU] decode failed at 0x%08X (bytes: %02X %02X %02X %02X)\n",
                    eip, ram_ptr(eip)[0], ram_ptr(eip)[1], ram_ptr(eip)[2], ram_ptr(eip)[3]);
            break;
        }
        if (!kfc_x86_interp_step(ctx, &insn))
            break;
    }
    if (ctx->exit_reason > 1) {
        fprintf(stderr, "[KFC-CPU] last EIPs:");
        for (unsigned i = 0; i < 16; i++) {
            uint32_t v = trace[(trace_idx + i) & 15u];
            if (v) fprintf(stderr, " 0x%08X(%02X%02X%02X%02X%02X)",
                           v, ram_ptr(v)[0], ram_ptr(v)[1], ram_ptr(v)[2], ram_ptr(v)[3], ram_ptr(v)[4]);
        }
        fprintf(stderr, "\n");
    }
}
