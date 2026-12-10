/*
 * kfc_x86_decode.h -- Clean-room 32-bit IA-32 (Pentium III: integer, x87,
 * MMX, SSE1) instruction decoder shared by the interpreter and ARM64 JIT.
 */
#ifndef KFC_X86_DECODE_H
#define KFC_X86_DECODE_H

#include <stdint.h>
#include <stddef.h>

enum {
    X86_SEG_NONE = 0,
    X86_SEG_FS   = 1,
    X86_SEG_GS   = 2,
    X86_SEG_FLAT = 3, /* CS/DS/ES/SS in flat 32-bit protected mode */
};

enum {
    X86_REP_NONE = 0,
    X86_REP_NE   = 1, /* 0xF2 */
    X86_REP_E    = 2, /* 0xF3 */
};

typedef struct KfcX86Insn {
    uint32_t va;
    uint8_t  len;
    uint8_t  map;       /* 0: 1-byte, 1: 0x0F 2-byte */
    uint8_t  opcode;
    uint8_t  modrm;
    uint8_t  sib;
    uint8_t  has_modrm;
    uint8_t  has_sib;
    uint8_t  disp_size; /* 0, 1, 2, 4 */
    uint8_t  imm_size;  /* 0, 1, 2, 4 */
    uint8_t  op_size;   /* 4 or 2 */
    uint8_t  addr_size; /* 4 or 2 */
    uint8_t  seg;       /* X86_SEG_* */
    uint8_t  rep;       /* X86_REP_* */
    uint8_t  lock;      /* 0xF0 present */
    uint8_t  has_66;    /* 0x66 present */
    uint8_t  imm2_size; /* 0, 1, 2 (ENTER / far ptr) */
    int32_t  disp;
    uint32_t imm;
    uint16_t imm2;
} KfcX86Insn;

static inline uint8_t x86_mod(const KfcX86Insn *d) { return (uint8_t)((d->modrm >> 6) & 3u); }
static inline uint8_t x86_reg(const KfcX86Insn *d) { return (uint8_t)((d->modrm >> 3) & 7u); }
static inline uint8_t x86_rm(const KfcX86Insn *d)  { return (uint8_t)(d->modrm & 7u); }

/* Decode one x86-32 instruction at `bytes[0..max_len)` corresponding to `va`.
 * Returns instruction length (1..15) on success, or 0 on invalid/truncated. */
int kfc_x86_decode(const uint8_t *bytes, size_t max_len, uint32_t va, KfcX86Insn *out);

#endif
