/*
 * kfc_x86_decode.c -- Complete 32-bit Pentium III (IA-32 + x87 + MMX + SSE1)
 * instruction decoder. Table-driven, zero allocations, bounds-checked.
 */
#include "kfc_x86_decode.h"

#include <string.h>

/* Operand encoding flags for the opcode tables. */
enum {
    OP_NONE   = 0,
    OP_MODRM  = 1u << 0,
    OP_IMM8   = 1u << 1, /* 1-byte immediate / rel8 */
    OP_IMM16  = 1u << 2, /* fixed 2-byte immediate */
    OP_IMMV   = 1u << 3, /* op_size (2 or 4) immediate / rel16/32 */
    OP_MOFFS  = 1u << 4, /* addr_size (2 or 4) memory offset */
    OP_GRP3_8 = 1u << 5, /* 0xF6: /0 and /1 have imm8 */
    OP_GRP3_V = 1u << 6, /* 0xF7: /0 and /1 have immv */
    OP_ENTER  = 1u << 7, /* 0xC8: imm16 + imm8 */
    OP_FARPTR = 1u << 8, /* 0x9A / 0xEA: immv + imm16 */
};

/* 1-byte opcode table (0x00 .. 0xFF). */
static const uint16_t s_map0[256] = {
    /* 0x00..0x07: ADD / PUSH ES / POP ES */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_IMM8, OP_IMMV, OP_NONE, OP_NONE,
    /* 0x08..0x0F: OR / PUSH CS / 2-byte escape */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_IMM8, OP_IMMV, OP_NONE, OP_NONE,
    /* 0x10..0x17: ADC */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_IMM8, OP_IMMV, OP_NONE, OP_NONE,
    /* 0x18..0x1F: SBB */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_IMM8, OP_IMMV, OP_NONE, OP_NONE,
    /* 0x20..0x27: AND / DAA */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_IMM8, OP_IMMV, OP_NONE, OP_NONE,
    /* 0x28..0x2F: SUB / DAS */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_IMM8, OP_IMMV, OP_NONE, OP_NONE,
    /* 0x30..0x37: XOR / AAA */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_IMM8, OP_IMMV, OP_NONE, OP_NONE,
    /* 0x38..0x3F: CMP / AAS */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_IMM8, OP_IMMV, OP_NONE, OP_NONE,
    /* 0x40..0x4F: INC r32 / DEC r32 */
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0x50..0x5F: PUSH r32 / POP r32 */
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0x60..0x67: PUSHAD/POPAD/BOUND/ARPL/prefixes */
    OP_NONE, OP_NONE, OP_MODRM, OP_MODRM, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0x68..0x6F: PUSH immv, IMUL r,rm,immv, PUSH imm8, IMUL r,rm,imm8, INS/OUTS */
    OP_IMMV, OP_MODRM | OP_IMMV, OP_IMM8, OP_MODRM | OP_IMM8, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0x70..0x7F: Jcc rel8 */
    OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8,
    OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8,
    /* 0x80..0x87: Grp1 (80-83), TEST (84-85), XCHG (86-87) */
    OP_MODRM | OP_IMM8, OP_MODRM | OP_IMMV, OP_MODRM | OP_IMM8, OP_MODRM | OP_IMM8,
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0x88..0x8F: MOV (88-8C, 8E), LEA (8D), POP rm (8F) */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0x90..0x9F: NOP/XCHG, CBW/CWD, CALL ptr, WAIT, PUSHF/POPF, SAHF/LAHF */
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    OP_NONE, OP_NONE, OP_FARPTR, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0xA0..0xA7: MOV moffs (A0-A3), MOVS/CMPS (A4-A7) */
    OP_MOFFS, OP_MOFFS, OP_MOFFS, OP_MOFFS, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0xA8..0xAF: TEST AL/EAX imm, STOS/LODS/SCAS */
    OP_IMM8, OP_IMMV, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0xB0..0xBF: MOV r8, imm8 / MOV r32, immv */
    OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8,
    OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV,
    /* 0xC0..0xC7: Grp2 imm8, RET imm16/0, LES/LDS, MOV rm,imm */
    OP_MODRM | OP_IMM8, OP_MODRM | OP_IMM8, OP_IMM16, OP_NONE,
    OP_MODRM, OP_MODRM, OP_MODRM | OP_IMM8, OP_MODRM | OP_IMMV,
    /* 0xC8..0xCF: ENTER, LEAVE, RETF imm16/0, INT3, INT imm8, INTO, IRET */
    OP_ENTER, OP_NONE, OP_IMM16, OP_NONE, OP_NONE, OP_IMM8, OP_NONE, OP_NONE,
    /* 0xD0..0xD7: Grp2 (1/CL), AAM/AAD imm8, SALC, XLAT */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_IMM8, OP_IMM8, OP_NONE, OP_NONE,
    /* 0xD8..0xDF: x87 FPU escape opcodes (all have ModRM) */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0xE0..0xE7: LOOPcc/JECXZ rel8, IN/OUT imm8 */
    OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8, OP_IMM8,
    /* 0xE8..0xEF: CALL relv, JMP relv, JMP far, JMP rel8, IN/OUT DX */
    OP_IMMV, OP_IMMV, OP_FARPTR, OP_IMM8, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0xF0..0xF7: prefixes, INT1, HLT, CMC, Grp3 (F6/F7) */
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    OP_MODRM | OP_GRP3_8, OP_MODRM | OP_GRP3_V,
    /* 0xF8..0xFF: CLC/STC/CLI/STI/CLD/STD, Grp4 (FE), Grp5 (FF) */
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_MODRM, OP_MODRM,
};

/* 2-byte opcode table (0x0F 0x00 .. 0x0F 0xFF). */
static const uint16_t s_map1[256] = {
    /* 0x00..0x0F: Grp6/7, LAR/LSL, CLTS, INVD/WBINVD, UD2, FEMMS, PREFETCH */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_MODRM, OP_NONE, OP_MODRM | OP_IMM8,
    /* 0x10..0x17: SSE1 MOVUPS/MOVSS/MOVLPS/MOVHLPS/UNPCKLPS/UNPCKHPS/MOVHPS/MOVLHPS */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0x18..0x1F: PREFETCH, NOP rm */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0x20..0x27: MOV CR/DR */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0x28..0x2F: MOVAPS/CVTPI2PS/MOVNTPS/CVTTPS2PI/CVTPS2PI/UCOMISS/COMISS */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0x30..0x37: WRMSR/RDTSC/RDMSR/RDPMC/SYSENTER/SYSEXIT */
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0x38..0x3F */
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0x40..0x4F: CMOVcc */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0x50..0x5F: SSE1 MOVMSKPS/SQRT/RSQRT/RCP/AND/ANDN/OR/XOR/ADD/MUL/CVT/SUB/MIN/DIV/MAX */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0x60..0x6F: MMX PUNPCK/PCMP/PACK/MOVD/MOVQ */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0x70..0x77: PSHUFW imm8, Grp12/13/14 imm8, PCMPEQ, EMMS */
    OP_MODRM | OP_IMM8, OP_MODRM | OP_IMM8, OP_MODRM | OP_IMM8, OP_MODRM | OP_IMM8,
    OP_MODRM, OP_MODRM, OP_MODRM, OP_NONE,
    /* 0x78..0x7F: MOVD/MOVQ store */
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0x80..0x8F: Jcc relv */
    OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV,
    OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV, OP_IMMV,
    /* 0x90..0x9F: SETcc */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0xA0..0xAF: PUSH/POP FS/GS, CPUID, BT, SHLD imm8/CL, CMPXCHG, IMUL, etc. */
    OP_NONE, OP_NONE, OP_NONE, OP_MODRM, OP_MODRM | OP_IMM8, OP_MODRM, OP_NONE, OP_NONE,
    OP_NONE, OP_NONE, OP_NONE, OP_MODRM, OP_MODRM | OP_IMM8, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0xB0..0xBF: CMPXCHG, LSS, BTR, LFS/LGS, MOVZX, Grp10, Grp8 (BT imm8), BTC, BSF, BSR, MOVSX */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    OP_NONE, OP_MODRM, OP_MODRM | OP_IMM8, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0xC0..0xCF: XADD, CMPPS/SS imm8, PINSRW imm8, PEXTRW imm8, SHUFPS imm8, CMPXCHG8B, BSWAP */
    OP_MODRM, OP_MODRM, OP_MODRM | OP_IMM8, OP_MODRM,
    OP_MODRM | OP_IMM8, OP_MODRM | OP_IMM8, OP_MODRM | OP_IMM8, OP_MODRM,
    OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE, OP_NONE,
    /* 0xD0..0xDF: MMX shifts/add/sub/mul/and/or */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0xE0..0xEF: MMX PAVG/PSRA/PMUL/MOVNTQ/PSUB/PANDN/POR/PXOR */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    /* 0xF0..0xFF: MMX PSLL/PMADDWD/PSUB/PADD */
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM,
    OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_MODRM, OP_NONE,
};

static uint16_t read_u16(const uint8_t *p)
{
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static uint32_t read_u32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

int kfc_x86_decode(const uint8_t *bytes, size_t max_len, uint32_t va, KfcX86Insn *out)
{
    memset(out, 0, sizeof *out);
    out->va = va;
    out->op_size = 4;
    out->addr_size = 4;

    if (!bytes || !max_len)
        return 0;
    if (max_len > 15)
        max_len = 15;

    size_t pos = 0;

    /* 1. Legacy prefixes */
    while (pos < max_len) {
        uint8_t b = bytes[pos];
        switch (b) {
        case 0xF0: out->lock = 1; pos++; continue;
        case 0xF2: out->rep = X86_REP_NE; pos++; continue;
        case 0xF3: out->rep = X86_REP_E; pos++; continue;
        case 0x66: out->op_size = 2; out->has_66 = 1; pos++; continue;
        case 0x67: out->addr_size = 2; pos++; continue;
        case 0x64: out->seg = X86_SEG_FS; pos++; continue;
        case 0x65: out->seg = X86_SEG_GS; pos++; continue;
        case 0x26: case 0x2E: case 0x36: case 0x3E:
            out->seg = X86_SEG_FLAT; pos++; continue;
        default:
            break;
        }
        break;
    }

    if (pos >= max_len)
        return 0;

    /* 2. Opcode byte(s) */
    uint8_t op = bytes[pos++];
    uint16_t flags;
    if (op == 0x0F) {
        if (pos >= max_len)
            return 0;
        out->map = 1;
        out->opcode = bytes[pos++];
        flags = s_map1[out->opcode];
    } else {
        out->map = 0;
        out->opcode = op;
        flags = s_map0[out->opcode];
    }

    /* 3. ModRM + SIB + Displacement */
    if (flags & OP_MODRM) {
        if (pos >= max_len)
            return 0;
        uint8_t mrm = bytes[pos++];
        out->has_modrm = 1;
        out->modrm = mrm;
        uint8_t mod = (uint8_t)((mrm >> 6) & 3u);
        uint8_t rm  = (uint8_t)(mrm & 7u);

        if (out->addr_size == 4) {
            if (mod != 3) {
                if (rm == 4) {
                    if (pos >= max_len)
                        return 0;
                    uint8_t sib = bytes[pos++];
                    out->has_sib = 1;
                    out->sib = sib;
                    if (mod == 0 && (sib & 7u) == 5u)
                        out->disp_size = 4;
                } else if (mod == 0 && rm == 5) {
                    out->disp_size = 4;
                }
                if (mod == 1)
                    out->disp_size = 1;
                else if (mod == 2)
                    out->disp_size = 4;
            }
        } else {
            /* 16-bit addressing mode */
            if (mod == 0 && rm == 6)
                out->disp_size = 2;
            else if (mod == 1)
                out->disp_size = 1;
            else if (mod == 2)
                out->disp_size = 2;
        }

        if (out->disp_size) {
            if (pos + out->disp_size > max_len)
                return 0;
            if (out->disp_size == 1)
                out->disp = (int8_t)bytes[pos];
            else if (out->disp_size == 2)
                out->disp = (int16_t)read_u16(bytes + pos);
            else
                out->disp = (int32_t)read_u32(bytes + pos);
            pos += out->disp_size;
        }
    }

    /* 4. Immediates / offsets */
    uint8_t imm_sz = 0;
    uint8_t imm2_sz = 0;

    if (flags & OP_IMM8) {
        imm_sz = 1;
    } else if (flags & OP_IMM16) {
        imm_sz = 2;
    } else if (flags & OP_IMMV) {
        imm_sz = out->op_size;
    } else if (flags & OP_MOFFS) {
        imm_sz = out->addr_size;
    } else if (flags & OP_GRP3_8) {
        uint8_t reg = (uint8_t)((out->modrm >> 3) & 7u);
        if (reg == 0 || reg == 1)
            imm_sz = 1;
    } else if (flags & OP_GRP3_V) {
        uint8_t reg = (uint8_t)((out->modrm >> 3) & 7u);
        if (reg == 0 || reg == 1)
            imm_sz = out->op_size;
    } else if (flags & OP_ENTER) {
        imm_sz = 2;
        imm2_sz = 1;
    } else if (flags & OP_FARPTR) {
        imm_sz = out->op_size;
        imm2_sz = 2;
    }

    if (imm_sz) {
        if (pos + imm_sz > max_len)
            return 0;
        out->imm_size = imm_sz;
        if (imm_sz == 1)
            out->imm = bytes[pos];
        else if (imm_sz == 2)
            out->imm = read_u16(bytes + pos);
        else
            out->imm = read_u32(bytes + pos);
        pos += imm_sz;
    }

    if (imm2_sz) {
        if (pos + imm2_sz > max_len)
            return 0;
        out->imm2_size = imm2_sz;
        if (imm2_sz == 1)
            out->imm2 = bytes[pos];
        else
            out->imm2 = read_u16(bytes + pos);
        pos += imm2_sz;
    }

    if (pos > 15)
        return 0;
    out->len = (uint8_t)pos;
    return (int)pos;
}
