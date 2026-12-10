/*
 * test_cpu_standalone.c -- Comprehensive unit test suite for the clean-room
 * Pentium III decoder, interpreter, ARM64 trampoline pool, and (later) JIT.
 */
#include "kfc_cpu.h"
#include "kfc_cpu_state.h"
#include "kfc_hooks.h"
#include "kfc_jit_arm64.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_RAM_SIZE (4u * 1024u * 1024u)
#define CODE_BASE     0x00010000u
#define DATA_BASE     0x00080000u
#define STACK_TOP     0x001F0000u
#define FS_BASE_VA    0x00090000u

static uint8_t s_ram[TEST_RAM_SIZE];
static int     s_failures;
static int     s_tests;

static uint32_t s_mmio_last_rd_va, s_mmio_last_wr_va, s_mmio_last_wr_val;
static int      s_mmio_rd_cnt, s_mmio_wr_cnt;
static uint32_t s_thunk_arg0, s_thunk_arg1;
static int      s_thunk_calls;
static uint32_t s_reentrant_cb_va;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        s_failures++; \
        return; \
    } \
} while (0)

static uint32_t test_mmio_rd(uint32_t va, int size)
{
    s_mmio_last_rd_va = va;
    s_mmio_rd_cnt++;
    if (va == 0xFE800010u && size == 4)
        return 0x12345678u;
    return 0xA5A5A5A5u;
}

static void test_mmio_wr(uint32_t va, uint32_t val, int size)
{
    (void)size;
    s_mmio_last_wr_va = va;
    s_mmio_last_wr_val = val;
    s_mmio_wr_cnt++;
}

static int s_thunk_misses;

static int test_thunk(uint32_t target_va, uint32_t *next_eip)
{
    if (target_va == 0xFE0004B0u) {
        /* High kernel thunk slot #300 (beyond old 256-slot 0xFE000400 cap) */
        uint32_t ret;
        memcpy(&ret, s_ram + g_esp, 4);
        g_esp += 4u;
        g_eax = 0x300Du;
        *next_eip = ret;
        return 1;
    }
    if (target_va == 0xFE000040u) {
        /* Simulated stdcall kernel thunk taking 2 args, returning a0 + a1 * 10. */
        uint32_t ret, a0, a1;
        memcpy(&ret, s_ram + g_esp + 0, 4);
        memcpy(&a0,  s_ram + g_esp + 4, 4);
        memcpy(&a1,  s_ram + g_esp + 8, 4);
        s_thunk_arg0 = a0;
        s_thunk_arg1 = a1;
        s_thunk_calls++;
        g_esp += 12u; /* pop ret + 2 stdcall args */
        g_eax = a0 + a1 * 10u;
        *next_eip = ret;
        return 1;
    }
    if (target_va == 0xFE000080u) {
        /* Simulated kernel thunk that invokes a guest callback via kfc_cpu_lookup! */
        uint32_t ret;
        memcpy(&ret, s_ram + g_esp, 4);
        g_esp += 4u;
        kfc_guest_fn_t cb = kfc_cpu_lookup(s_reentrant_cb_va);
        if (cb) {
            uint32_t saved_eax = g_eax;
            /* Push arg (7) and dummy return address matching kernel_bridge ABI */
            g_esp -= 4u; uint32_t arg = 7u; memcpy(s_ram + g_esp, &arg, 4);
            g_esp -= 4u; uint32_t dummy = 0xDEADBEEFu; memcpy(s_ram + g_esp, &dummy, 4);
            cb();
            /* stdcall callback popped its own arg (ret 4); result in g_eax */
            g_eax += saved_eax;
        }
        *next_eip = ret;
        return 1;
    }
    s_thunk_misses++;
    return 0;
}

static void reset_cpu(void)
{
    memset(s_ram, 0, sizeof s_ram);
    g_eax = g_ecx = g_edx = g_ebx = g_ebp = g_esi = g_edi = 0;
    g_esp = STACK_TOP;
    g_fs_base = FS_BASE_VA;
    g_eflags = 0x00000202u;
    g_df = 0;
    g_fp_top = 0;
    g_fp_control_word = 0x037Fu;
    g_fp_cc = 0;
    g_mxcsr = 0x1F80u;
    memset(g_fp_stack, 0, sizeof g_fp_stack);
    memset(&g_mm0, 0, sizeof g_mm0);
    memset(&g_mm1, 0, sizeof g_mm1);
    memset(&g_xmm0, 0, sizeof g_xmm0);
    memset(&g_xmm1, 0, sizeof g_xmm1);
    s_mmio_rd_cnt = s_mmio_wr_cnt = 0;
    s_thunk_calls = 0;
}

static uint32_t next_code_va(void)
{
    static uint32_t s_slot = 0;
    return CODE_BASE + (s_slot++ * 0x400u);
}

static void load_code(uint32_t va, const uint8_t *code, size_t len)
{
    memcpy(s_ram + va, code, len);
}

/* 1. ALU & Flags */
static void test_alu_flags(void)
{
    s_tests++;
    reset_cpu();
    /*
     * mov eax, 0x7FFFFFFF
     * add eax, 1            ; EAX=0x80000000, OF=1, SF=1, CF=0, ZF=0
     * seto bl               ; BL=1
     * sets bh               ; BH=1
     * mov ecx, 0xFFFFFFFF
     * add ecx, 1            ; ECX=0, CF=1, ZF=1, OF=0
     * setc dl               ; DL=1
     * setz dh               ; DH=1
     * mov esi, 5
     * sub esi, 10           ; ESI=-5, CF=1, SF=1
     * adc edi, 100          ; EDI=101 (consumes CF=1)
     * ret
     */
    const uint8_t code[] = {
        0xB8, 0xFF, 0xFF, 0xFF, 0x7F,
        0x83, 0xC0, 0x01,
        0x0F, 0x90, 0xC3,
        0x0F, 0x98, 0xC7,
        0xB9, 0xFF, 0xFF, 0xFF, 0xFF,
        0x83, 0xC1, 0x01,
        0x0F, 0x92, 0xC2,
        0x0F, 0x94, 0xC6,
        0xBE, 0x05, 0x00, 0x00, 0x00,
        0x83, 0xEE, 0x0A,
        0x83, 0xD7, 0x64,
        0xC3
    };
    uint32_t va = next_code_va();
    load_code(va, code, sizeof code);
    kfc_cpu_run_function(va);
    CHECK(g_eax == 0x80000000u, "add overflow result");
    CHECK((g_ebx & 0xFFFFu) == 0x0101u, "OF and SF set");
    CHECK(g_ecx == 0u, "wrap to zero");
    CHECK((g_edx & 0xFFFFu) == 0x0101u, "CF and ZF set");
    CHECK(g_esi == (uint32_t)-5, "sub result");
    CHECK(g_edi == 101u, "adc consumed CF");
    CHECK(g_esp == STACK_TOP, "stack balanced");
}

/* 2. Shifts, rotates, SHLD/SHRD, bit ops */
static void test_shifts_bits(void)
{
    s_tests++;
    reset_cpu();
    /*
     * mov eax, 0x80000001
     * rol eax, 1            ; EAX=0x00000003, CF=1
     * mov ebx, 0xFFFFFFF0
     * sar ebx, 4            ; EBX=0xFFFFFFFF
     * mov ecx, 0x12345678
     * bswap ecx             ; ECX=0x78563412
     * mov edx, 0x00100000
     * bsf esi, edx          ; ESI=20
     * bsr edi, edx          ; EDI=20
     * bts edx, 3            ; EDX=0x00100008, CF=0
     * mov ebp, 0x0000ABCD
     * shld ebp, eax, 8      ; EBP=0x00ABCD00 (top 8 bits of EAX=0)
     * ret
     */
    const uint8_t code[] = {
        0xB8, 0x01, 0x00, 0x00, 0x80,
        0xD1, 0xC0,
        0xBB, 0xF0, 0xFF, 0xFF, 0xFF,
        0xC1, 0xFB, 0x04,
        0xB9, 0x78, 0x56, 0x34, 0x12,
        0x0F, 0xC9,
        0xBA, 0x00, 0x00, 0x10, 0x00,
        0x0F, 0xBC, 0xF2,
        0x0F, 0xBD, 0xFA,
        0x0F, 0xBA, 0xEA, 0x03,
        0xBD, 0xCD, 0xAB, 0x00, 0x00,
        0x0F, 0xA4, 0xC5, 0x08,
        0xC3
    };
    uint32_t va = next_code_va();
    load_code(va, code, sizeof code);
    kfc_cpu_run_function(va);
    CHECK(g_eax == 3u, "rol 1");
    CHECK(g_ebx == 0xFFFFFFFFu, "sar 4");
    CHECK(g_ecx == 0x78563412u, "bswap");
    CHECK(g_esi == 20u && g_edi == 20u, "bsf/bsr");
    CHECK(g_edx == 0x00100008u, "bts");
    CHECK(g_ebp == 0x00ABCD00u, "shld");
}

/* 3. MUL / IMUL / DIV / IDIV */
static void test_mul_div(void)
{
    s_tests++;
    reset_cpu();
    /*
     * mov eax, -100
     * cdq
     * mov ecx, 7
     * idiv ecx              ; EAX = -14, EDX = -2
     * imul ebx, eax, -3     ; EBX = 42
     * ret
     */
    const uint8_t code[] = {
        0xB8, 0x9C, 0xFF, 0xFF, 0xFF,
        0x99,
        0xB9, 0x07, 0x00, 0x00, 0x00,
        0xF7, 0xF9,
        0x6B, 0xD8, 0xFD,
        0xC3
    };
    uint32_t va = next_code_va();
    load_code(va, code, sizeof code);
    kfc_cpu_run_function(va);
    CHECK((int32_t)g_eax == -14, "idiv quotient");
    CHECK((int32_t)g_edx == -2, "idiv remainder");
    CHECK(g_ebx == 42u, "imul r, rm, imm8");
}

/* 4. Loop, call/ret, FS: segment, REP MOVSD/STOSD */
static void test_strings_fs_call(void)
{
    s_tests++;
    reset_cpu();
    uint32_t tib_val = 0xCAFEBABEu;
    memcpy(s_ram + FS_BASE_VA + 0x28u, &tib_val, 4);

    /*
     * mov edi, DATA_BASE
     * mov eax, 0x11223344
     * mov ecx, 4
     * cld
     * rep stosd             ; fills 16 bytes at DATA_BASE
     * mov esi, DATA_BASE
     * mov edi, DATA_BASE+0x40
     * mov ecx, 4
     * rep movsd             ; copies to DATA_BASE+0x40
     * mov eax, fs:[0x28]    ; reads 0xCAFEBABE
     * ret
     */
    const uint8_t code[] = {
        0xBF, 0x00, 0x00, 0x08, 0x00,
        0xB8, 0x44, 0x33, 0x22, 0x11,
        0xB9, 0x04, 0x00, 0x00, 0x00,
        0xFC,
        0xF3, 0xAB,
        0xBE, 0x00, 0x00, 0x08, 0x00,
        0xBF, 0x40, 0x00, 0x08, 0x00,
        0xB9, 0x04, 0x00, 0x00, 0x00,
        0xF3, 0xA5,
        0x64, 0xA1, 0x28, 0x00, 0x00, 0x00,
        0xC3
    };
    uint32_t va = next_code_va();
    load_code(va, code, sizeof code);
    kfc_cpu_run_function(va);
    CHECK(g_eax == 0xCAFEBABEu, "fs:[0x28] read");
    for (int i = 0; i < 4; i++) {
        uint32_t w;
        memcpy(&w, s_ram + DATA_BASE + 0x40u + (uint32_t)(i * 4), 4);
        CHECK(w == 0x11223344u, "rep stosd + rep movsd");
    }
}

/* 5. x87 FPU (including DC/DE swapped FSUB/FDIV and FNSTSW AX + SAHF) */
static void test_x87(void)
{
    s_tests++;
    reset_cpu();
    float a = 10.0f, b = 3.0f;
    memcpy(s_ram + DATA_BASE + 0, &a, 4);
    memcpy(s_ram + DATA_BASE + 4, &b, 4);

    /*
     * fld dword [DATA_BASE+0]   ; ST0 = 10.0
     * fld dword [DATA_BASE+4]   ; ST0 = 3.0, ST1 = 10.0
     * fsubp st(1), st(0)        ; DE E9 -> ST0 = ST1 - ST0 = 7.0
     * fstp dword [DATA_BASE+8]  ; stores 7.0f
     * fld dword [DATA_BASE+8]   ; ST0 = 7.0
     * fcomp dword [DATA_BASE+0] ; compare 7.0 vs 10.0 -> C0=1 (less)
     * fnstsw ax
     * sahf
     * setb bl                   ; BL = 1 (7.0 < 10.0)
     * fld dword [DATA_BASE+0]
     * fsqrt
     * fistp dword [DATA_BASE+12]; round(sqrt(10)) = 3
     * ret
     */
    const uint8_t code[] = {
        0xD9, 0x05, 0x00, 0x00, 0x08, 0x00,
        0xD9, 0x05, 0x04, 0x00, 0x08, 0x00,
        0xDE, 0xE9,
        0xD9, 0x1D, 0x08, 0x00, 0x08, 0x00,
        0xD9, 0x05, 0x08, 0x00, 0x08, 0x00,
        0xD8, 0x1D, 0x00, 0x00, 0x08, 0x00,
        0xDF, 0xE0,
        0x9E,
        0x0F, 0x92, 0xC3,
        0xD9, 0x05, 0x00, 0x00, 0x08, 0x00,
        0xD9, 0xFA,
        0xDB, 0x1D, 0x0C, 0x00, 0x08, 0x00,
        0xC3
    };
    uint32_t va = next_code_va();
    load_code(va, code, sizeof code);
    kfc_cpu_run_function(va);
    float out_f;
    int32_t out_i;
    memcpy(&out_f, s_ram + DATA_BASE + 8, 4);
    memcpy(&out_i, s_ram + DATA_BASE + 12, 4);
    CHECK(fabsf(out_f - 7.0f) < 1e-6f, "fsubp st(1), st(0) == 7.0");
    CHECK((g_ebx & 0xFFu) == 1u, "fcomp + fnstsw ax + sahf + setb");
    CHECK(out_i == 3, "fsqrt + fistp == 3");
}

/* 6. MMX & SSE1 */
static void test_mmx_sse1(void)
{
    s_tests++;
    reset_cpu();
    float v0[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float v1[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    memcpy(s_ram + DATA_BASE + 0x00u, v0, 16);
    memcpy(s_ram + DATA_BASE + 0x10u, v1, 16);
    int16_t m0[4] = {100, -200, 300, -400};
    int16_t m1[4] = {2, 3, 4, 5};
    memcpy(s_ram + DATA_BASE + 0x20u, m0, 8);
    memcpy(s_ram + DATA_BASE + 0x28u, m1, 8);

    /*
     * movaps xmm0, [DATA_BASE+0x00]
     * movaps xmm1, [DATA_BASE+0x10]
     * addps  xmm0, xmm1              ; {11, 22, 33, 44}
     * shufps xmm0, xmm0, 0x1B        ; reverse -> {44, 33, 22, 11}
     * movaps [DATA_BASE+0x30], xmm0
     * cvttss2si eax, xmm0            ; EAX = 44
     * movq mm0, [DATA_BASE+0x20]
     * pmaddwd mm0, [DATA_BASE+0x28]  ; [100*2 + (-200)*3, 300*4 + (-400)*5] = [-400, -800]
     * movq [DATA_BASE+0x40], mm0
     * emms
     * ret
     */
    const uint8_t code[] = {
        0x0F, 0x28, 0x05, 0x00, 0x00, 0x08, 0x00,
        0x0F, 0x28, 0x0D, 0x10, 0x00, 0x08, 0x00,
        0x0F, 0x58, 0xC1,
        0x0F, 0xC6, 0xC0, 0x1B,
        0x0F, 0x29, 0x05, 0x30, 0x00, 0x08, 0x00,
        0xF3, 0x0F, 0x2C, 0xC0,
        0x0F, 0x6F, 0x05, 0x20, 0x00, 0x08, 0x00,
        0x0F, 0xF5, 0x05, 0x28, 0x00, 0x08, 0x00,
        0x0F, 0x7F, 0x05, 0x40, 0x00, 0x08, 0x00,
        0x0F, 0x77,
        0xC3
    };
    uint32_t va = next_code_va();
    load_code(va, code, sizeof code);
    kfc_cpu_run_function(va);
    float out_v[4];
    int32_t out_m[2];
    memcpy(out_v, s_ram + DATA_BASE + 0x30u, 16);
    memcpy(out_m, s_ram + DATA_BASE + 0x40u, 8);
    CHECK(fabsf(out_v[0] - 44.0f) < 1e-6f && fabsf(out_v[3] - 11.0f) < 1e-6f, "addps + shufps");
    CHECK(g_eax == 44u, "cvttss2si");
    CHECK(out_m[0] == -400 && out_m[1] == -800, "mmx pmaddwd");
}

/* 7. MMIO + Kernel Thunk + Re-entrant ARM64 Trampoline Callback */
static void test_mmio_thunk_reentrant(void)
{
    s_tests++;
    reset_cpu();

    uint32_t base_va = next_code_va();
    s_reentrant_cb_va = base_va + 0x200u;
    const uint8_t cb_code[] = {
        0x8B, 0x44, 0x24, 0x04,       /* mov eax, [esp+4] */
        0x6B, 0xC0, 0x03,             /* imul eax, eax, 3 */
        0xC2, 0x04, 0x00              /* ret 4 */
    };
    load_code(s_reentrant_cb_va, cb_code, sizeof cb_code);

    /* Put thunk pointers in IAT at DATA_BASE+0x100 / +0x104 */
    uint32_t t1 = 0xFE000040u, t2 = 0xFE000080u;
    memcpy(s_ram + DATA_BASE + 0x100u, &t1, 4);
    memcpy(s_ram + DATA_BASE + 0x104u, &t2, 4);

    /*
     * mov ebx, 0xFE800010
     * mov eax, [ebx]            ; MMIO read -> 0x12345678
     * mov [ebx+4], eax          ; MMIO write 0x12345678 to 0xFE800014
     * push 5                    ; arg1 = 5
     * push 4                    ; arg0 = 4
     * call dword [DATA_BASE+0x100] ; thunk -> EAX = 4 + 5*10 = 54
     * call dword [DATA_BASE+0x104] ; reentrant thunk -> calls cb(7)=21, adds to EAX -> 75
     * ret
     */
    const uint8_t code[] = {
        0xBB, 0x10, 0x00, 0x80, 0xFE,
        0x8B, 0x03,
        0x89, 0x43, 0x04,
        0x6A, 0x05,
        0x6A, 0x04,
        0xFF, 0x15, 0x00, 0x01, 0x08, 0x00,
        0xFF, 0x15, 0x04, 0x01, 0x08, 0x00,
        0xC3
    };
    load_code(base_va, code, sizeof code);
    kfc_cpu_run_function(base_va);

    CHECK(s_mmio_rd_cnt == 1 && s_mmio_last_rd_va == 0xFE800010u, "MMIO read dispatched");
    CHECK(s_mmio_wr_cnt == 1 && s_mmio_last_wr_va == 0xFE800014u &&
          s_mmio_last_wr_val == 0x12345678u, "MMIO write dispatched");
    CHECK(s_thunk_calls == 1 && s_thunk_arg0 == 4u && s_thunk_arg1 == 5u, "stdcall thunk");
    CHECK(g_eax == 75u, "re-entrant ARM64 trampoline callback returned 54 + 21 = 75");
    CHECK(g_esp == STACK_TOP, "stack balanced across nested callback");
}

/* 8. Loops, block chaining, nested CALL/RET, double Jcc after single CMP */
static void test_loops_chaining_branches(void)
{
    s_tests++;
    reset_cpu();
    uint32_t base_va = next_code_va();
    /* Helper at base_va + 0x100: add_double(ecx) -> eax = ecx * 2 + 1,
     * plus verify LEA SIB dst==idx aliasing: mov edx, 5; mov eax, 3; lea eax, [edx + eax*4 + 7] -> 24 */
    const uint8_t helper[] = {
        0x52,                         /* push edx */
        0xBA, 0x05, 0x00, 0x00, 0x00, /* mov edx, 5 */
        0xB8, 0x03, 0x00, 0x00, 0x00, /* mov eax, 3 */
        0x8D, 0x44, 0x82, 0x07,       /* lea eax, [edx + eax*4 + 7] -> 24 */
        0x83, 0xF8, 0x18,             /* cmp eax, 24 */
        0x74, 0x02,                   /* je +2 */
        0x31, 0xC9,                   /* xor ecx, ecx (poison on bug) */
        0x5A,                         /* pop edx */
        0x8D, 0x44, 0x09, 0x01,       /* lea eax, [ecx + ecx + 1] */
        0xC3                          /* ret */
    };
    load_code(base_va + 0x100u, helper, sizeof helper);

    /*
     * Main at base_va: sum helper(i) for i = 0..99 (= sum(2i+1) = 100^2 = 10000)
     * plus count how many i < 50 (edx) and i == 50 (esi) via double Jcc!
     *   0x00: xor ebx, ebx        (2: 31 DB)
     *   0x02: xor ecx, ecx        (2: 31 C9)
     *   0x04: xor edx, edx        (2: 31 D2)
     *   0x06: xor esi, esi        (2: 31 F6)
     * loop (0x08):
     *   0x08: call +0xF3          (5: E8 F3 00 00 00) -> base_va + 0x100
     *   0x0D: add ebx, eax        (2: 01 C3)
     *   0x0F: cmp ecx, 50         (3: 83 F9 32)
     *   0x12: je  +4              (2: 74 04) -> 0x18 (is_eq)
     *   0x14: jge +7              (2: 7D 07) -> 0x1D (skip)
     *   0x16: inc edx             (1: 42)
     *   0x17: jmp +4              (2: EB 04) -> 0x1D
     * is_eq (0x19 -> wait: 0x12+2=0x14, +4 = 0x18! let's check offsets carefully!)
     */
    const uint8_t code[] = {
        /* 0x00 */ 0x31, 0xDB,             /* xor ebx, ebx */
        /* 0x02 */ 0x31, 0xC9,             /* xor ecx, ecx */
        /* 0x04 */ 0x31, 0xD2,             /* xor edx, edx */
        /* 0x06 */ 0x31, 0xF6,             /* xor esi, esi */
        /* 0x08 */ 0xE8, 0xF3, 0x00, 0x00, 0x00, /* call base_va+0x100 (0x0D+0xF3=0x100) */
        /* 0x0D */ 0x01, 0xC3,             /* add ebx, eax */
        /* 0x0F */ 0x83, 0xF9, 0x32,       /* cmp ecx, 50 */
        /* 0x12 */ 0x74, 0x05,             /* je  0x19 (0x14+5=0x19) */
        /* 0x14 */ 0x7D, 0x04,             /* jge 0x1A (0x16+4=0x1A) */
        /* 0x16 */ 0x42,                   /* inc edx */
        /* 0x17 */ 0xEB, 0x01,             /* jmp 0x1A (0x19+1=0x1A) */
        /* 0x19 */ 0x46,                   /* inc esi */
        /* 0x1A */ 0x41,                   /* inc ecx */
        /* 0x1B */ 0x83, 0xF9, 0x64,       /* cmp ecx, 100 */
        /* 0x1E */ 0x7C, 0xE8,             /* jl  0x08 (0x20-0x18=0x08) */
        /* 0x20 */ 0x89, 0xD8,             /* mov eax, ebx */
        /* 0x22 */ 0xC3                    /* ret */
    };
    load_code(base_va, code, sizeof code);
    kfc_cpu_run_function(base_va);
    CHECK(g_eax == 10000u, "loop + call/ret sum == 10000");
    CHECK(g_edx == 50u, "double jcc (jl count == 50)");
    CHECK(g_esi == 1u, "double jcc (je count == 1)");
    CHECK(g_ecx == 100u, "loop counter == 100");
}

/* 9. Full ARM64 NEON MMX suite (verified bit-exact vs C interpreter!) */
static uint64_t s_mmx_ref[28];
static int      s_mmx_has_ref;

static void test_mmx_full_neon(void)
{
    s_tests++;
    reset_cpu();

    uint64_t a = 0xFF807F0100FE1234ULL;
    uint64_t b = 0x01818002FF035678ULL;
    memcpy(s_ram + DATA_BASE + 0x00u, &a, 8);
    memcpy(s_ram + DATA_BASE + 0x08u, &b, 8);
    uint32_t dval = 0xDEADBEEFu;
    memcpy(s_ram + DATA_BASE + 0x10u, &dval, 4);

    /* Output slots at DATA_BASE + 0x100 + i*8 (using ESI = DATA_BASE + 0x100, EDI = DATA_BASE) */
    uint8_t code[512];
    size_t n = 0;
#define E1(x)       do { code[n++] = (uint8_t)(x); } while (0)
#define E2(x,y)     do { E1(x); E1(y); } while (0)
#define E3(x,y,z)   do { E1(x); E1(y); E1(z); } while (0)
#define E4(w,x,y,z) do { E1(w); E1(x); E1(y); E1(z); } while (0)
#define E_IMM32(v)  do { uint32_t _v=(v); E4(_v, _v>>8, _v>>16, _v>>24); } while (0)
#define LOAD_AB()   do { E3(0x0F,0x6F,0x07); /* movq mm0,[edi] */ E4(0x0F,0x6F,0x4F,0x08); /* movq mm1,[edi+8] */ } while (0)
#define STORE_OUT(slot) do { E4(0x0F,0x7F,0x46,(uint8_t)((slot)*8)); /* movq [esi+slot*8],mm0 */ } while (0)

    /* mov edi, DATA_BASE; mov esi, DATA_BASE+0x100 */
    E1(0xBF); E_IMM32(DATA_BASE);
    E1(0xBE); E_IMM32(DATA_BASE + 0x100u);

    /* 0: MOVD mm0, [edi+0x10] (zero-extended 64-bit) + MOVD eax, mm0 */
    E4(0x0F, 0x6E, 0x47, 0x10);
    STORE_OUT(0);
    E3(0x0F, 0x7E, 0xC0); /* movd eax, mm0 */

    /* 1..4: PAND, PANDN, POR, PXOR */
    LOAD_AB(); E3(0x0F, 0xDB, 0xC1); STORE_OUT(1);
    LOAD_AB(); E3(0x0F, 0xDF, 0xC1); STORE_OUT(2);
    LOAD_AB(); E3(0x0F, 0xEB, 0xC1); STORE_OUT(3);
    LOAD_AB(); E3(0x0F, 0xEF, 0xC1); STORE_OUT(4);

    /* 5..10: PADDB/W/D, PSUBB/W/D */
    LOAD_AB(); E3(0x0F, 0xFC, 0xC1); STORE_OUT(5);
    LOAD_AB(); E3(0x0F, 0xFD, 0xC1); STORE_OUT(6);
    LOAD_AB(); E3(0x0F, 0xFE, 0xC1); STORE_OUT(7);
    LOAD_AB(); E3(0x0F, 0xF8, 0xC1); STORE_OUT(8);
    LOAD_AB(); E3(0x0F, 0xF9, 0xC1); STORE_OUT(9);
    LOAD_AB(); E3(0x0F, 0xFA, 0xC1); STORE_OUT(10);

    /* 11..14: PADDSW, PADDUSB, PSUBSW, PSUBUSB */
    LOAD_AB(); E3(0x0F, 0xED, 0xC1); STORE_OUT(11);
    LOAD_AB(); E3(0x0F, 0xDC, 0xC1); STORE_OUT(12);
    LOAD_AB(); E3(0x0F, 0xE9, 0xC1); STORE_OUT(13);
    LOAD_AB(); E3(0x0F, 0xD8, 0xC1); STORE_OUT(14);

    /* 15..18: PMULLW, PMULHW, PMULHUW, PMADDWD */
    LOAD_AB(); E3(0x0F, 0xD5, 0xC1); STORE_OUT(15);
    LOAD_AB(); E3(0x0F, 0xE5, 0xC1); STORE_OUT(16);
    LOAD_AB(); E3(0x0F, 0xE4, 0xC1); STORE_OUT(17);
    LOAD_AB(); E3(0x0F, 0xF5, 0xC1); STORE_OUT(18);

    /* 19..21: PUNPCKLBW, PUNPCKHWD, PACKUSWB, PACKSSDW */
    LOAD_AB(); E3(0x0F, 0x60, 0xC1); STORE_OUT(19);
    LOAD_AB(); E3(0x0F, 0x69, 0xC1); STORE_OUT(20);
    LOAD_AB(); E3(0x0F, 0x67, 0xC1); STORE_OUT(21);
    LOAD_AB(); E3(0x0F, 0x6B, 0xC1); STORE_OUT(22);

    /* 23..24: PCMPEQW, PCMPGTW, PAVGB, PMINSW, PMAXUB */
    LOAD_AB(); E3(0x0F, 0x75, 0xC1); E3(0x0F, 0xEB, 0xC1); STORE_OUT(23);
    LOAD_AB(); E3(0x0F, 0x65, 0xC1); E3(0x0F, 0xE0, 0xC1); STORE_OUT(24);
    LOAD_AB(); E3(0x0F, 0xEA, 0xC1); E3(0x0F, 0xDE, 0xC1); STORE_OUT(25);

    /* 26: Shifts PSLLW #3, PSRAW #5, PSRLD #4, PSRAD #33 (overshift), PSLLQ #7, PSRLQ #0 */
    LOAD_AB();
    E4(0x0F, 0x71, 0xF0, 0x03); /* psllw mm0, 3 */
    E4(0x0F, 0x71, 0xE0, 0x05); /* psraw mm0, 5 */
    E4(0x0F, 0x72, 0xD0, 0x04); /* psrld mm0, 4 */
    E4(0x0F, 0x73, 0xF0, 0x07); /* psllq mm0, 7 */
    E4(0x0F, 0x73, 0xD0, 0x00); /* psrlq mm0, 0 (no-op) */
    STORE_OUT(26);

    /* 27: Overshift saturation checks: PSRAD #40 on negative + PSRLW #20 -> 0 */
    LOAD_AB();
    E4(0x0F, 0x72, 0xE0, 0x28); /* psrad mm0, 40 -> sign-fill lanes */
    E4(0x0F, 0x71, 0xD1, 0x14); /* psrlw mm1, 20 -> 0 */
    E3(0x0F, 0xEB, 0xC1);       /* por mm0, mm1 */
    STORE_OUT(27);

    E2(0x0F, 0x77); /* emms */
    E1(0xC3);       /* ret */
#undef E1
#undef E2
#undef E3
#undef E4
#undef E_IMM32
#undef LOAD_AB
#undef STORE_OUT

    uint32_t va = next_code_va();
    load_code(va, code, n);
    kfc_cpu_run_function(va);

    CHECK(g_eax == 0xDEADBEEFu, "mmx movd roundtrip");
    uint64_t out[28];
    memcpy(out, s_ram + DATA_BASE + 0x100u, sizeof out);
    CHECK(out[0] == 0x00000000DEADBEEFULL, "mmx movd zero-extends upper 32 bits");
    CHECK(out[1] == (a & b), "mmx pand");
    CHECK(out[2] == ((~a) & b), "mmx pandn");
    CHECK(out[3] == (a | b), "mmx por");
    CHECK(out[4] == (a ^ b), "mmx pxor");

    if (!s_mmx_has_ref) {
        memcpy(s_mmx_ref, out, sizeof out);
        s_mmx_has_ref = 1;
    } else {
        for (int i = 0; i < 28; i++) {
            if (out[i] != s_mmx_ref[i]) {
                fprintf(stderr, "FAIL mmx slot %d: jit=0x%016llX != interp=0x%016llX\n",
                        i, (unsigned long long)out[i], (unsigned long long)s_mmx_ref[i]);
                s_failures++;
            }
        }
    }
}

/* 10. Native ADC/SBB, SHL/SHR NZCV_SZ, and NZCV preservation across RAM + MMIO */
static void test_sbb_adc_mmio_nzcv(void)
{
    s_tests++;
    reset_cpu();
    uint32_t ram_val = 0x55AA33CCu;
    memcpy(s_ram + DATA_BASE + 0x200u, &ram_val, 4);

    /*
     * 1) cmp 5, 10 (borrow=1) -> mov edx, [esi] (unchecked RAM load!) -> sbb eax, eax => 0xFFFFFFFF
     * 2) cmp 10, 5 (borrow=0) -> mov [esi+4], edx (unchecked RAM store!) -> sbb ebx, ebx => 0
     * 3) mov ecx, 0xFFFFFFFF; add ecx, 1 (CF=1) -> mov edi, [0xFE800020] (MMIO read!) -> adc ecx, 10 => 11
     * 4) mov ebp, 0x80000000; shl ebp, 1 (ZF=1) -> je +2 -> mov ebp, 999 (skipped!) -> add ebp, 42 => 42
     */
    const uint8_t code[] = {
        /* mov esi, DATA_BASE+0x200 */
        0xBE, 0x00, 0x02, 0x08, 0x00,
        /* mov eax, 5; cmp eax, 10; mov edx, [esi]; sbb eax, eax -> -1 */
        0xB8, 0x05, 0x00, 0x00, 0x00,
        0x83, 0xF8, 0x0A,
        0x8B, 0x16,
        0x19, 0xC0,
        /* mov ebx, 10; cmp ebx, 5; mov [esi+4], edx; sbb ebx, ebx -> 0 */
        0xBB, 0x0A, 0x00, 0x00, 0x00,
        0x83, 0xFB, 0x05,
        0x89, 0x56, 0x04,
        0x19, 0xDB,
        /* mov ecx, 0xFFFFFFFF; mov edi, 0xFE800020; add ecx, 1; mov edx, [edi]; adc ecx, 10 -> 11 */
        0xB9, 0xFF, 0xFF, 0xFF, 0xFF,
        0xBF, 0x20, 0x00, 0x80, 0xFE,
        0x83, 0xC1, 0x01,
        0x8B, 0x17,
        0x83, 0xD1, 0x0A,
        /* mov ebp, 0x80000000; shl ebp, 1; je +5; mov ebp, 999; add ebp, 42 -> 42 */
        0xBD, 0x00, 0x00, 0x00, 0x80,
        0xD1, 0xE5,
        0x74, 0x05,
        0xBD, 0xE7, 0x03, 0x00, 0x00,
        0x83, 0xC5, 0x2A,
        0xC3
    };
    uint32_t va = next_code_va();
    load_code(va, code, sizeof code);
    kfc_cpu_run_function(va);

    CHECK(g_eax == 0xFFFFFFFFu, "cmp(5,10) + mov [ram] + sbb eax,eax == -1");
    CHECK(g_ebx == 0u,          "cmp(10,5) + mov [ram],r + sbb ebx,ebx == 0");
    CHECK(g_ecx == 11u,         "add(0xFFFFFFFF,1) + MMIO read + adc ecx,10 == 11");
    CHECK(g_edx == 0xA5A5A5A5u, "MMIO read returned sentinel without clobbering NZCV");
    CHECK(g_ebp == 42u,         "shl(0x80000000,1) + je preserved ZF");
    CHECK(s_mmio_rd_cnt == 1 && s_mmio_last_rd_va == 0xFE800020u, "MMIO read via cold stub");
}

/* 11. Flag-fusion edge cases: TEST+JLE, ADD+DEC+JNE, MMX between CMP+Jcc, 16-bit SHR+JE, ADD+INC+JC */
static void test_flag_fusion_edge_cases(void)
{
    s_tests++;
    reset_cpu();

    /*
     * 1) mov eax, -5; test eax, eax; jle +2; xor eax, eax  -> EAX stays -5
     * 2) mov ecx, 0x0FFF; shr cx, 12 (66 C1 E9 0C); je +2; mov ecx, 99 -> ECX == 0
     * 3) mov ebx, 0xFFFFFFFF; add ebx, 1 (CF=1); inc edx (preserves CF!); jc +2; mov ebx, 77 -> EBX == 0, EDX == 1
     * 4) mov esi, DATA_BASE+0x280; mov ebp, 5; cmp ebp, 5; movq [esi], mm0; je +2; mov ebp, 88 -> EBP == 5
     */
    const uint8_t code[] = {
        /* 1) test + jle */
        0xB8, 0xFB, 0xFF, 0xFF, 0xFF, /* mov eax, -5 */
        0x85, 0xC0,                   /* test eax, eax */
        0x7E, 0x02,                   /* jle +2 */
        0x31, 0xC0,                   /* xor eax, eax (skipped) */
        /* 2) 16-bit shr cx, 12 + je */
        0xB9, 0xFF, 0x0F, 0x00, 0x00, /* mov ecx, 0x0FFF */
        0x66, 0xC1, 0xE9, 0x0C,       /* shr cx, 12 -> 0, ZF=1 */
        0x74, 0x05,                   /* je +5 */
        0xB9, 0x63, 0x00, 0x00, 0x00, /* mov ecx, 99 (skipped) */
        /* 3) add (CF=1) + inc edx (MUST NOT clobber CF!) + jc */
        0x31, 0xD2,                   /* xor edx, edx */
        0xBB, 0xFF, 0xFF, 0xFF, 0xFF, /* mov ebx, 0xFFFFFFFF */
        0x83, 0xC3, 0x01,             /* add ebx, 1 -> 0, CF=1 */
        0x42,                         /* inc edx -> 1 (CF still 1!) */
        0x72, 0x05,                   /* jc +5 */
        0xBB, 0x4D, 0x00, 0x00, 0x00, /* mov ebx, 77 (skipped) */
        /* 4) cmp + movq [esi], mm0 + je */
        0xBE, 0x80, 0x02, 0x08, 0x00, /* mov esi, DATA_BASE+0x280 */
        0xBD, 0x05, 0x00, 0x00, 0x00, /* mov ebp, 5 */
        0x83, 0xFD, 0x05,             /* cmp ebp, 5 */
        0x0F, 0x7F, 0x06,             /* movq [esi], mm0 */
        0x74, 0x05,                   /* je +5 */
        0xBD, 0x58, 0x00, 0x00, 0x00, /* mov ebp, 88 (skipped) */
        0xC3
    };
    uint32_t va = next_code_va();
    load_code(va, code, sizeof code);
    kfc_cpu_run_function(va);

    CHECK(g_eax == (uint32_t)-5, "test(-5) + jle taken");
    CHECK(g_ecx == 0u,           "shr cx, 12 + je taken");
    CHECK(g_ebx == 0u && g_edx == 1u, "add(CF=1) + inc + jc preserved CF");
    CHECK(g_ebp == 5u,           "cmp + movq [mem], mm0 + je preserved NZCV");
}

/* 12. Regression: cross-RET EFLAGS (MSVC CRT sub_0020E690 -> acos/asin),
 * cross-JMP EFLAGS (MSVC sub_00230022 destructor epilogue), mid-block Jcc
 * escaping to a flag-reading target before fall-through clobber, and
 * native emit_eflags_jcc across signed/unsigned/parity CCs. */
static void test_cross_ret_and_eflags_jcc(void)
{
    s_tests++;
    reset_cpu();
    uint32_t base_va = next_code_va();

    /* Helper at base_va + 0x100: exact sub_0020E690 pattern (returns ZF in EFLAGS)
     *   and eax, 0x7FF00000
     *   cmp eax, 0x7FF00000
     *   je  +1
     *   ret
     *   mov eax, 0x1234
     *   ret
     */
    const uint8_t crt_helper[] = {
        0x25, 0x00, 0x00, 0xF0, 0x7F, /* and eax, 0x7FF00000 */
        0x3D, 0x00, 0x00, 0xF0, 0x7F, /* cmp eax, 0x7FF00000 */
        0x74, 0x01,                   /* je +1 */
        0xC3,                         /* ret (ZF=0 live!) */
        0xB8, 0x34, 0x12, 0x00, 0x00, /* mov eax, 0x1234 (preserves ZF=1) */
        0xC3                          /* ret (ZF=1 live!) */
    };
    load_code(base_va + 0x100u, crt_helper, sizeof crt_helper);

    /* Outlined target at base_va + 0x140: reads cross-CALL flags (JE, JL, JLE, JP)
     * without clobbering flags between branches! */
    const uint8_t cc_target[] = {
        0x74, 0x05,                   /* je  +5 */
        0xBB, 0x01, 0x00, 0x00, 0x00, /* mov ebx, 1 (preserves flags) */
        0x7C, 0x05,                   /* jl  +5 */
        0xB9, 0x01, 0x00, 0x00, 0x00, /* mov ecx, 1 */
        0x7E, 0x05,                   /* jle +5 */
        0xBA, 0x01, 0x00, 0x00, 0x00, /* mov edx, 1 */
        0x7A, 0x05,                   /* jp  +5 */
        0xBE, 0x01, 0x00, 0x00, 0x00, /* mov esi, 1 */
        0xC3                          /* ret */
    };
    load_code(base_va + 0x140u, cc_target, sizeof cc_target);

    /* Mid-block escape target at base_va + 0x180: expects ZF=1 from caller's CMP
     *   je  +2
     *   xor edi, edi
     *   ret
     */
    const uint8_t escape_target[] = {
        0x74, 0x02, /* je +2 */
        0x31, 0xFF, /* xor edi, edi (poison if ZF was dropped!) */
        0xC3
    };
    load_code(base_va + 0x180u, escape_target, sizeof escape_target);

    /* Main at base_va:
     *   1) Call crt_helper with normal float exponent (0x3FF00000 -> ZF=0),
     *      run 2 flag-preserving insns, then JE -> must NOT jump (adds 1 to ebp).
     *   2) Call crt_helper with Inf exponent (0x7FF00000 -> ZF=1),
     *      run 2 flag-preserving insns, then JE -> MUST jump (adds 10 to ebp).
     *   3) Test mid-block Jcc escape before fall-through clobber:
     *      mov edi, 42; cmp edi, 42; je escape_target; xor eax, eax; ret
     */
    uint8_t main_code[128];
    size_t p = 0;
    /* xor ebp, ebp */
    main_code[p++] = 0x31; main_code[p++] = 0xED;
    /* mov eax, 0x3FF00000 (finite double -> ZF=0) */
    main_code[p++] = 0xB8; main_code[p++] = 0x00; main_code[p++] = 0x00; main_code[p++] = 0xF0; main_code[p++] = 0x3F;
    /* call base_va + 0x100 */
    main_code[p++] = 0xE8;
    int32_t rel1 = (int32_t)((base_va + 0x100u) - (base_va + (uint32_t)p + 4u));
    memcpy(main_code + p, &rel1, 4); p += 4;
    /* push edx; pop edx (flag-preserving gap like sub_00212BFD) */
    main_code[p++] = 0x52; main_code[p++] = 0x5A;
    /* je +3 (skip add ebp, 1) */
    main_code[p++] = 0x74; main_code[p++] = 0x03;
    main_code[p++] = 0x83; main_code[p++] = 0xC5; main_code[p++] = 0x01; /* add ebp, 1 */

    /* mov eax, 0x7FF00000 (Inf/NaN -> ZF=1) */
    main_code[p++] = 0xB8; main_code[p++] = 0x00; main_code[p++] = 0x00; main_code[p++] = 0xF0; main_code[p++] = 0x7F;
    /* call base_va + 0x100 */
    main_code[p++] = 0xE8;
    int32_t rel2 = (int32_t)((base_va + 0x100u) - (base_va + (uint32_t)p + 4u));
    memcpy(main_code + p, &rel2, 4); p += 4;
    /* push edx; pop edx */
    main_code[p++] = 0x52; main_code[p++] = 0x5A;
    /* jne +3 (skip add ebp, 10) */
    main_code[p++] = 0x75; main_code[p++] = 0x03;
    main_code[p++] = 0x83; main_code[p++] = 0xC5; main_code[p++] = 0x0A; /* add ebp, 10 */

    /* Cross-CALL CMP (-3 vs 0 -> result 0xFFFFFFFD: low byte 0xFD has 7 ones -> PF=0, SF=1, ZF=0, OF=0) */
    /* xor ebx,ebx; xor ecx,ecx; xor edx,edx; xor esi,esi */
    main_code[p++] = 0x31; main_code[p++] = 0xDB;
    main_code[p++] = 0x31; main_code[p++] = 0xC9;
    main_code[p++] = 0x31; main_code[p++] = 0xD2;
    main_code[p++] = 0x31; main_code[p++] = 0xF6;
    /* mov eax, -3; cmp eax, 0 */
    main_code[p++] = 0xB8; main_code[p++] = 0xFD; main_code[p++] = 0xFF; main_code[p++] = 0xFF; main_code[p++] = 0xFF;
    main_code[p++] = 0x83; main_code[p++] = 0xF8; main_code[p++] = 0x00;
    /* call base_va + 0x140 (JE not taken -> ebx=1; JL taken -> ecx=0; JLE taken -> edx=0; JP not taken -> esi=1) */
    main_code[p++] = 0xE8;
    int32_t rel3 = (int32_t)((base_va + 0x140u) - (base_va + (uint32_t)p + 4u));
    memcpy(main_code + p, &rel3, 4); p += 4;

    /* Consecutive mid-block Jcc escape before fall-through clobber (both Jcc's
     * stay in the same compiled block; first Jcc escapes to a flag-reading target):
     *   mov edi, 42; cmp edi, 42; je rel32(escape_target); jne +2; xor eax, eax; ret */
    main_code[p++] = 0xBF; main_code[p++] = 42; main_code[p++] = 0; main_code[p++] = 0; main_code[p++] = 0;
    main_code[p++] = 0x83; main_code[p++] = 0xFF; main_code[p++] = 42;
    main_code[p++] = 0x0F; main_code[p++] = 0x84;
    int32_t rel4 = (int32_t)((base_va + 0x180u) - (base_va + (uint32_t)p + 4u));
    memcpy(main_code + p, &rel4, 4); p += 4;
    main_code[p++] = 0x75; main_code[p++] = 0x02; /* jne +2 (consecutive Jcc keeps block open!) */
    main_code[p++] = 0x31; main_code[p++] = 0xC0; /* xor eax, eax (clobbers flags on fall-through!) */
    main_code[p++] = 0xC3;

    load_code(base_va, main_code, p);
    kfc_cpu_run_function(base_va);

    CHECK(g_ebp == 11u, "cross-RET ZF=0 (+1) and ZF=1 (+10) exact");
    CHECK(g_ebx == 1u && g_ecx == 0u && g_edx == 0u && g_esi == 1u,
          "cross-CALL CMP + emit_eflags_jcc (JE/JL/JLE/JP) exact");
    CHECK(g_edi == 42u, "consecutive mid-block Jcc escape preserved ZF before fall-through clobber");
}

/* 13. Pass 1 correctness regressions: AF+LAHF, XADD overlap, 16-bit 0x67 string ops,
 * DIV/IDIV quotient overflow faults, FLDCW FST/FSTP m32 rounding, FXSAVE/FXRSTOR x87+XMM. */
static void test_pass1_semantics(void)
{
    s_tests++;

    /* 13a. AF + LAHF (inline and across RET) */
    {
        reset_cpu();
        uint32_t va = next_code_va();
        /* Helper at va+0x80: add al, 1; ret (returns AF=1 when AL was 0x0F) */
        const uint8_t helper[] = { 0x04, 0x01, 0xC3 };
        load_code(va + 0x80u, helper, sizeof helper);

        uint8_t code[64];
        size_t p = 0;
        /* 1) inline: mov eax, 0x0F; add al, 1; lahf -> AH=0x12 (AF=1, bit1=1); mov ebx, eax */
        code[p++] = 0xB8; code[p++] = 0x0F; code[p++] = 0; code[p++] = 0; code[p++] = 0;
        code[p++] = 0x04; code[p++] = 0x01;
        code[p++] = 0x9F; /* lahf */
        code[p++] = 0x89; code[p++] = 0xC3; /* mov ebx, eax */
        /* 2) cross-RET: mov eax, 0x0F; call helper; lahf -> AH=0x12; mov ecx, eax */
        code[p++] = 0xB8; code[p++] = 0x0F; code[p++] = 0; code[p++] = 0; code[p++] = 0;
        code[p++] = 0xE8;
        int32_t rel = (int32_t)((va + 0x80u) - (va + (uint32_t)p + 4u));
        memcpy(code + p, &rel, 4); p += 4;
        code[p++] = 0x9F;
        code[p++] = 0x89; code[p++] = 0xC1; /* mov ecx, eax */
        /* 3) INC EAX=0x0F -> AF=1; lahf -> AH=0x12; mov edx, eax */
        code[p++] = 0xB8; code[p++] = 0x0F; code[p++] = 0; code[p++] = 0; code[p++] = 0;
        code[p++] = 0x40; /* inc eax */
        code[p++] = 0x9F;
        code[p++] = 0x89; code[p++] = 0xC2; /* mov edx, eax */
        /* 4) SUB AL=0x10, 1 -> AF=1; lahf; mov esi, eax */
        code[p++] = 0xB8; code[p++] = 0x10; code[p++] = 0; code[p++] = 0; code[p++] = 0;
        code[p++] = 0x2C; code[p++] = 0x01;
        code[p++] = 0x9F;
        code[p++] = 0x89; code[p++] = 0xC6; /* mov esi, eax */
        code[p++] = 0xC3;

        load_code(va, code, p);
        kfc_cpu_run_function(va);
        CHECK(((g_ebx >> 8) & 0xFFu) == 0x12u, "ADD AL=0x0F + 1 -> LAHF AH=0x12 (AF=1)");
        CHECK(((g_ecx >> 8) & 0xFFu) == 0x12u, "cross-RET ADD AL=0x0F + 1 -> LAHF AH=0x12 (AF=1)");
        CHECK(((g_edx >> 8) & 0xFFu) == 0x12u, "INC EAX=0x0F -> LAHF AH=0x12 (AF=1)");
        CHECK((((g_esi >> 8) & 0x10u) == 0x10u), "SUB AL=0x10 - 1 -> LAHF AF=1");
    }

    /* 13b. XADD overlapping registers & memory */
    {
        reset_cpu();
        uint32_t va = next_code_va();
        uint32_t mval = 100u;
        memcpy(s_ram + DATA_BASE + 0x300u, &mval, 4);
        const uint8_t code[] = {
            0xB8, 0x07, 0x00, 0x00, 0x00,       /* mov eax, 7 */
            0x0F, 0xC1, 0xC0,                   /* xadd eax, eax -> eax=14 */
            0xBB, 0x34, 0x12, 0xAA, 0xBB,       /* mov ebx, 0xBBAA1234 */
            0xB9, 0x10, 0x00, 0xCC, 0xDD,       /* mov ecx, 0xDDCC0010 */
            0x66, 0x0F, 0xC1, 0xCB,             /* xadd bx, cx -> bx=0x1244, cx=0x1234, high preserved */
            0xBA, 0x00, 0x03, 0x08, 0x00,       /* mov edx, DATA_BASE+0x300 */
            0x0F, 0xC1, 0x12,                   /* xadd [edx], edx -> [DATA+0x300]=100+DATA+0x300, edx=100 */
            0xC3
        };
        load_code(va, code, sizeof code);
        kfc_cpu_run_function(va);
        uint32_t m_after = 0;
        memcpy(&m_after, s_ram + DATA_BASE + 0x300u, 4);
        CHECK(g_eax == 14u, "XADD EAX, EAX (7 -> 14)");
        CHECK(g_ebx == 0xBBAA1244u && g_ecx == 0xDDCC1234u, "16-bit XADD BX, CX preserves upper halves");
        CHECK(g_edx == 100u && m_after == 100u + DATA_BASE + 0x300u, "XADD [edx], edx uses precomputed EA");
    }

    /* 13c. 16-bit address-size (0x67) REP MOVSB preserving upper ESI/EDI/ECX */
    {
        reset_cpu();
        uint32_t va = next_code_va();
        /* Place distinct bytes at low 16-bit src=0x4000 vs high src=0x00084000 */
        memcpy(s_ram + 0x4000u, "LOW!", 4);
        memcpy(s_ram + 0x00084000u, "HIGH", 4);
        memset(s_ram + 0x4100u, 0, 8);
        const uint8_t code[] = {
            0xFC,                               /* cld */
            0xBE, 0x00, 0x40, 0x08, 0x00,       /* mov esi, 0x00084000 (SI=0x4000) */
            0xBF, 0x00, 0x41, 0x08, 0x00,       /* mov edi, 0x00084100 (DI=0x4100) */
            0xB9, 0x04, 0x00, 0x55, 0x00,       /* mov ecx, 0x00550004 (CX=4) */
            0x67, 0xF3, 0xA4,                   /* a16 rep movsb */
            /* Also test CX=0 with non-zero upper ECX (must copy 0 bytes!) */
            0x67, 0xF3, 0xA4,                   /* a16 rep movsb (CX==0 -> no-op) */
            0xC3
        };
        load_code(va, code, sizeof code);
        kfc_cpu_run_function(va);
        CHECK(memcmp(s_ram + 0x4100u, "LOW!", 4) == 0, "0x67 REP MOVSB used 16-bit SI/DI");
        CHECK(g_esi == 0x00084004u && g_edi == 0x00084104u && g_ecx == 0x00550000u,
              "0x67 REP MOVSB preserved upper halves of ESI/EDI/ECX");
    }

    /* 13d. DIV/IDIV quotient overflow faults at original EIP without executing successor */
    {
        reset_cpu();
        uint32_t va = next_code_va();
        const uint8_t div8_ov[] = {
            0xB8, 0x00, 0x01, 0x00, 0x00,       /* mov eax, 256 */
            0xB1, 0x01,                         /* mov cl, 1 */
            0xF6, 0xF1,                         /* div cl -> q=256 > 255 -> FAULT at va+7 */
            0xBB, 0xEF, 0xBE, 0xAD, 0xDE,       /* mov ebx, 0xDEADBEEF (must NOT run!) */
            0xC3
        };
        load_code(va, div8_ov, sizeof div8_ov);
        kfc_cpu_run_function(va);
        uint32_t fva = 0, feip = 0;
        uint32_t er = kfc_cpu_last_exit(&fva, &feip);
        CHECK(er == 2u && fva == va + 7u && feip == va + 7u, "byte DIV quotient=256 faults at DIV VA");
        CHECK(g_eax == 256u && g_ebx == 0u, "byte DIV fault preserves EAX and skips successor");

        reset_cpu();
        uint32_t va2 = next_code_va();
        const uint8_t idiv8_ov[] = {
            0xB8, 0x80, 0x00, 0x00, 0x00,       /* mov eax, 128 */
            0xB1, 0x01,                         /* mov cl, 1 */
            0xF6, 0xF9,                         /* idiv cl -> q=128 > 127 -> FAULT at va2+7 */
            0xBB, 0xEF, 0xBE, 0xAD, 0xDE,       /* mov ebx, 0xDEADBEEF */
            0xC3
        };
        load_code(va2, idiv8_ov, sizeof idiv8_ov);
        kfc_cpu_run_function(va2);
        er = kfc_cpu_last_exit(&fva, &feip);
        CHECK(er == 2u && fva == va2 + 7u && g_ebx == 0u, "byte IDIV quotient=128 faults cleanly");
    }

    /* 13e. FLDCW rounding modes on FSTP m32 (including changing FLDCW on same compiled block) */
    {
        reset_cpu();
        uint32_t va = next_code_va();
        /* Exact midpoint above 1.0f: 1.0 + 2^-24 = 0x3FF0000010000000 */
        uint64_t mid_pos = 0x3FF0000010000000ULL;
        uint64_t mid_neg = 0xBFF0000010000000ULL;
        uint16_t cw_up   = 0x087Fu; /* RC=2 (+Inf) */
        uint16_t cw_down = 0x047Fu; /* RC=1 (-Inf) */
        uint16_t cw_near = 0x037Fu; /* RC=0 (nearest-even) */
        memcpy(s_ram + DATA_BASE + 0x320u, &mid_pos, 8);
        memcpy(s_ram + DATA_BASE + 0x328u, &mid_neg, 8);
        memcpy(s_ram + DATA_BASE + 0x330u, &cw_up,   2);
        memcpy(s_ram + DATA_BASE + 0x332u, &cw_down, 2);
        memcpy(s_ram + DATA_BASE + 0x334u, &cw_near, 2);

        /* Reusable helper at va+0x60: fld qword [eax]; fstp dword [edx]; ret */
        const uint8_t store_fn[] = { 0xDD, 0x00, 0xD9, 0x1A, 0xC3 };
        load_code(va + 0x60u, store_fn, sizeof store_fn);

        uint8_t code[96];
        size_t p = 0;
        /* 1) FLDCW round-up; call store_fn(mid_pos -> DATA+0x340) => 0x3F800001 */
        code[p++] = 0xD9; code[p++] = 0x2D;
        uint32_t a = DATA_BASE + 0x330u; memcpy(code + p, &a, 4); p += 4;
        code[p++] = 0xB8; a = DATA_BASE + 0x320u; memcpy(code + p, &a, 4); p += 4;
        code[p++] = 0xBA; a = DATA_BASE + 0x340u; memcpy(code + p, &a, 4); p += 4;
        code[p++] = 0xE8;
        int32_t r1 = (int32_t)((va + 0x60u) - (va + (uint32_t)p + 4u));
        memcpy(code + p, &r1, 4); p += 4;
        /* 2) FLDCW round-down; call SAME store_fn(mid_neg -> DATA+0x344) => 0xBF800001 */
        code[p++] = 0xD9; code[p++] = 0x2D;
        a = DATA_BASE + 0x332u; memcpy(code + p, &a, 4); p += 4;
        code[p++] = 0xB8; a = DATA_BASE + 0x328u; memcpy(code + p, &a, 4); p += 4;
        code[p++] = 0xBA; a = DATA_BASE + 0x344u; memcpy(code + p, &a, 4); p += 4;
        code[p++] = 0xE8;
        int32_t r2 = (int32_t)((va + 0x60u) - (va + (uint32_t)p + 4u));
        memcpy(code + p, &r2, 4); p += 4;
        /* 3) FLDCW nearest; call SAME store_fn(mid_pos -> DATA+0x348) => 0x3F800000 */
        code[p++] = 0xD9; code[p++] = 0x2D;
        a = DATA_BASE + 0x334u; memcpy(code + p, &a, 4); p += 4;
        code[p++] = 0xB8; a = DATA_BASE + 0x320u; memcpy(code + p, &a, 4); p += 4;
        code[p++] = 0xBA; a = DATA_BASE + 0x348u; memcpy(code + p, &a, 4); p += 4;
        code[p++] = 0xE8;
        int32_t r3 = (int32_t)((va + 0x60u) - (va + (uint32_t)p + 4u));
        memcpy(code + p, &r3, 4); p += 4;
        code[p++] = 0xC3;

        load_code(va, code, p);
        kfc_cpu_run_function(va);
        uint32_t out_up = 0, out_dn = 0, out_nr = 0;
        memcpy(&out_up, s_ram + DATA_BASE + 0x340u, 4);
        memcpy(&out_dn, s_ram + DATA_BASE + 0x344u, 4);
        memcpy(&out_nr, s_ram + DATA_BASE + 0x348u, 4);
        CHECK(out_up == 0x3F800001u, "FLDCW +Inf FSTP m32 midpoint -> 0x3F800001");
        CHECK(out_dn == 0xBF800001u, "FLDCW -Inf FSTP m32 -midpoint -> 0xBF800001");
        CHECK(out_nr == 0x3F800000u, "FLDCW nearest-even FSTP m32 midpoint -> 0x3F800000");
    }

    /* 13f. FXSAVE / FXRSTOR restores BOTH x87 ST(0) and XMM0, and unsupported 0F AE faults */
    {
        reset_cpu();
        uint32_t va = next_code_va();
        double v1 = 3.25, v2 = 99.5;
        float x1[4] = {1.5f, -2.5f, 3.5f, 4.5f};
        float x2[4] = {9.0f, 9.0f, 9.0f, 9.0f};
        memcpy(s_ram + DATA_BASE + 0x400u, &v1, 8);
        memcpy(s_ram + DATA_BASE + 0x408u, &v2, 8);
        memcpy(s_ram + DATA_BASE + 0x410u, x1, 16);
        memcpy(s_ram + DATA_BASE + 0x420u, x2, 16);
        memset(s_ram + DATA_BASE + 0x500u, 0xCC, 512);

        const uint8_t code[] = {
            0xDD, 0x05, 0x00, 0x04, 0x08, 0x00, /* fld qword [DATA+0x400] (3.25) */
            0x0F, 0x28, 0x05, 0x10, 0x04, 0x08, 0x00, /* movaps xmm0, [DATA+0x410] */
            0x0F, 0xAE, 0x05, 0x00, 0x05, 0x08, 0x00, /* fxsave [DATA+0x500] */
            0xDD, 0xD8,                         /* fstp st(0) */
            0xDD, 0x05, 0x08, 0x04, 0x08, 0x00, /* fld qword [DATA+0x408] (99.5) */
            0x0F, 0x28, 0x05, 0x20, 0x04, 0x08, 0x00, /* movaps xmm0, [DATA+0x420] */
            0x0F, 0xAE, 0x0D, 0x00, 0x05, 0x08, 0x00, /* fxrstor [DATA+0x500] */
            0xDD, 0x1D, 0x30, 0x04, 0x08, 0x00, /* fstp qword [DATA+0x430] */
            0x0F, 0x29, 0x05, 0x40, 0x04, 0x08, 0x00, /* movaps [DATA+0x440], xmm0 */
            0xC3
        };
        load_code(va, code, sizeof code);
        kfc_cpu_run_function(va);
        double out_st = 0.0;
        float out_x[4] = {0};
        memcpy(&out_st, s_ram + DATA_BASE + 0x430u, 8);
        memcpy(out_x, s_ram + DATA_BASE + 0x440u, 16);
        CHECK(out_st == 3.25 && memcmp(out_x, x1, 16) == 0,
              "FXSAVE/FXRSTOR restored both x87 ST(0)=3.25 and XMM0");

        /* Unsupported 0F AE /4 (mod=0) must fault explicitly rather than silently succeed */
        reset_cpu();
        uint32_t va_bad = next_code_va();
        const uint8_t bad_ae[] = {
            0x0F, 0xAE, 0x25, 0x00, 0x05, 0x08, 0x00, /* 0F AE /4 m (unsupported) */
            0xBB, 0x01, 0x00, 0x00, 0x00,             /* mov ebx, 1 */
            0xC3
        };
        load_code(va_bad, bad_ae, sizeof bad_ae);
        kfc_cpu_run_function(va_bad);
        uint32_t fva = 0, feip = 0;
        uint32_t er = kfc_cpu_last_exit(&fva, &feip);
        CHECK(er == 3u && fva == va_bad && g_ebx == 0u, "unsupported 0F AE encoding stops cleanly (reason=3)");
    }
}

/* 14. Pass 2 boundary tests: 378-slot high kernel thunk, single-shot unresolved
 * thunk fault, unaligned thunk fault, and mid-block fallback stop isolation. */
static void test_pass2_thunks_and_boundaries(void)
{
    s_tests++;

    /* 14a. High thunk slot #300 (0xFE0004B0) succeeds */
    {
        reset_cpu();
        s_thunk_misses = 0;
        uint32_t va = next_code_va();
        uint32_t t_hi = 0xFE0004B0u;
        memcpy(s_ram + DATA_BASE + 0x500u, &t_hi, 4);
        const uint8_t code[] = {
            0xFF, 0x15, 0x00, 0x05, 0x08, 0x00, /* call dword [DATA+0x500] */
            0xC3
        };
        load_code(va, code, sizeof code);
        kfc_cpu_run_function(va);
        uint32_t fva = 0, feip = 0;
        CHECK(kfc_cpu_last_exit(&fva, &feip) == 1u && g_eax == 0x300Du && s_thunk_misses == 0,
              "high kernel thunk slot #300 (0xFE0004B0) resolved cleanly");
    }

    /* 14b. Unresolved thunk (0xFE000500) attempts bridge ONCE and faults without running successor */
    {
        reset_cpu();
        s_thunk_misses = 0;
        uint32_t va = next_code_va();
        uint32_t t_bad = 0xFE000500u;
        memcpy(s_ram + DATA_BASE + 0x504u, &t_bad, 4);
        const uint8_t code[] = {
            0xFF, 0x15, 0x04, 0x05, 0x08, 0x00, /* call dword [DATA+0x504] */
            0xBB, 0xEF, 0xBE, 0xAD, 0xDE,       /* mov ebx, 0xDEADBEEF (must NOT run) */
            0xC3
        };
        load_code(va, code, sizeof code);
        kfc_cpu_run_function(va);
        uint32_t fva = 0, feip = 0;
        uint32_t er = kfc_cpu_last_exit(&fva, &feip);
        CHECK(er == 2u && fva == 0xFE000500u && s_thunk_misses == 1 && g_ebx == 0u,
              "unresolved thunk faults once at 0xFE000500 without executing successor");
    }

    /* 14c. Unaligned thunk VA (0xFE000002) faults without calling bridge */
    {
        reset_cpu();
        s_thunk_misses = 0;
        uint32_t va = next_code_va();
        uint32_t t_unaligned = 0xFE000002u;
        memcpy(s_ram + DATA_BASE + 0x508u, &t_unaligned, 4);
        const uint8_t code[] = {
            0xFF, 0x15, 0x08, 0x05, 0x08, 0x00,
            0xBB, 0x01, 0x00, 0x00, 0x00,
            0xC3
        };
        load_code(va, code, sizeof code);
        kfc_cpu_run_function(va);
        uint32_t fva = 0, feip = 0;
        uint32_t er = kfc_cpu_last_exit(&fva, &feip);
        CHECK(er == 2u && fva == 0xFE000002u && s_thunk_misses == 0 && g_ebx == 0u,
              "unaligned thunk VA faults without invoking bridge");
    }

    /* 14d. Lock-free trampoline & JIT PC classifier sanity checks */
    {
        kfc_guest_fn_t tr = kfc_cpu_lookup(CODE_BASE + 0x100u);
        uint32_t toff = 0xFFFFFFFFu;
        uintptr_t tr_pc = 0;
        memcpy(&tr_pc, &tr, sizeof tr_pc);
        CHECK(tr != NULL && kfc_cpu_is_trampoline_pc(tr_pc, &toff) && toff < 4096u * 32u,
              "kfc_cpu_is_trampoline_pc recognizes live callback trampoline");
        CHECK(!kfc_cpu_is_trampoline_pc((uintptr_t)&test_pass2_thunks_and_boundaries, NULL),
              "kfc_cpu_is_trampoline_pc rejects host text address");
        uint32_t sp = 0, val = 0;
        CHECK(!kfc_jit_classify_pc((uintptr_t)&test_pass2_thunks_and_boundaries, &sp, &val),
              "kfc_jit_classify_pc rejects host text address");
    }
}

/* 15. Pass 4A SSE1 lowering: exhaustive all-256 SHUFPS immediates (distinct regs,
 * same-reg aliasing + DUP broadcasts, memory operand), UNPCKLPS, UNPCKHPS,
 * MOVHLPS/MOVLPS, MOVLHPS/MOVHPS, and NZCV preservation across SSE ops. */
static void test_pass4a_sse_shuffles_and_moves(void)
{
    s_tests++;

    /* 15a. Exhaustive all 256 SHUFPS immediates (xmm0, xmm1) AND (xmm0, xmm0) */
    {
        uint32_t a[4] = { 0x3F800000u, 0x40000000u, 0x40400000u, 0x40800000u }; /* 1,2,3,4 */
        uint32_t b[4] = { 0x41200000u, 0x41A00000u, 0x41F00000u, 0x42200000u }; /* 10,20,30,40 */
        int bad_distinct = 0, bad_self = 0;

        /* Compile a single 256-case table in one test run (distinct VAs per imm) */
        reset_cpu();
        memcpy(s_ram + DATA_BASE + 0x600u, a, 16);
        memcpy(s_ram + DATA_BASE + 0x610u, b, 16);
        uint32_t base = next_code_va();
        for (int k = 0; k < 13; k++) (void)next_code_va(); /* reserve 14 KiB for 256*48 table */
        for (int imm = 0; imm < 256; imm++) {
            uint32_t fn_va = base + (uint32_t)imm * 32u;
            /* movaps xmm0, [DATA+0x600]; movaps xmm1, [DATA+0x610];
             * shufps xmm0, xmm1, imm; movaps [DATA+0x620], xmm0;
             * movaps xmm2, [DATA+0x600]; shufps xmm2, xmm2, imm;
             * movaps [DATA+0x630], xmm2; ret */
            uint8_t code[48];
            size_t p = 0;
            uint32_t pA = DATA_BASE + 0x600u, pB = DATA_BASE + 0x610u;
            uint32_t pO1 = DATA_BASE + 0x620u, pO2 = DATA_BASE + 0x630u;
            code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0x05; memcpy(code + p, &pA, 4); p += 4;
            code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0x0D; memcpy(code + p, &pB, 4); p += 4;
            code[p++] = 0x0F; code[p++] = 0xC6; code[p++] = 0xC1; code[p++] = (uint8_t)imm;
            code[p++] = 0x0F; code[p++] = 0x29; code[p++] = 0x05; memcpy(code + p, &pO1, 4); p += 4;
            code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0x15; memcpy(code + p, &pA, 4); p += 4;
            code[p++] = 0x0F; code[p++] = 0xC6; code[p++] = 0xD2; code[p++] = (uint8_t)imm;
            code[p++] = 0x0F; code[p++] = 0x29; code[p++] = 0x15; memcpy(code + p, &pO2, 4); p += 4;
            code[p++] = 0xC3;
            /* Put each snippet at base + imm * 48 (fits cleanly in 12 KiB) */
            fn_va = base + (uint32_t)imm * 48u;
            load_code(fn_va, code, p);
            g_esp = STACK_TOP;
            kfc_cpu_run_function(fn_va);
            uint32_t o1[4], o2[4];
            memcpy(o1, s_ram + pO1, 16);
            memcpy(o2, s_ram + pO2, 16);
            uint32_t e1[4] = { a[(imm >> 0) & 3], a[(imm >> 2) & 3], b[(imm >> 4) & 3], b[(imm >> 6) & 3] };
            uint32_t e2[4] = { a[(imm >> 0) & 3], a[(imm >> 2) & 3], a[(imm >> 4) & 3], a[(imm >> 6) & 3] };
            if (memcmp(o1, e1, 16) != 0) bad_distinct++;
            if (memcmp(o2, e2, 16) != 0) bad_self++;
        }
        CHECK(bad_distinct == 0, "all 256 SHUFPS xmm0, xmm1, imm8 bit-exact");
        CHECK(bad_self == 0,     "all 256 SHUFPS xmm2, xmm2, imm8 (incl. DUP broadcasts) bit-exact");
    }

    /* 15b. SHUFPS mem, UNPCKLPS, UNPCKHPS, MOVHLPS, MOVLHPS, MOVLPS, MOVHPS, NZCV preservation */
    {
        reset_cpu();
        uint32_t a[4] = { 1u, 2u, 3u, 4u };
        uint32_t b[4] = { 10u, 20u, 30u, 40u };
        uint32_t m64[2] = { 77u, 88u };
        memcpy(s_ram + DATA_BASE + 0x700u, a, 16);
        memcpy(s_ram + DATA_BASE + 0x710u, b, 16);
        memcpy(s_ram + DATA_BASE + 0x720u, m64, 8);
        uint32_t pA = DATA_BASE + 0x700u, pB = DATA_BASE + 0x710u, pM = DATA_BASE + 0x720u;
        uint32_t pOut = DATA_BASE + 0x740u;

        uint8_t code[256];
        size_t p = 0;
        /* Load xmm0=a, xmm1=b */
        code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0x05; memcpy(code + p, &pA, 4); p += 4;
        code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0x0D; memcpy(code + p, &pB, 4); p += 4;
        /* 1) UNPCKLPS xmm2=a, xmm1=b -> [1,10,2,20] at pOut+0x00 */
        code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0xD0; /* movaps xmm2, xmm0 */
        code[p++] = 0x0F; code[p++] = 0x14; code[p++] = 0xD1; /* unpcklps xmm2, xmm1 */
        uint32_t o0 = pOut + 0x00u;
        code[p++] = 0x0F; code[p++] = 0x29; code[p++] = 0x15; memcpy(code + p, &o0, 4); p += 4;
        /* 2) UNPCKHPS xmm3=a, [pB] -> [3,30,4,40] at pOut+0x10 */
        code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0xD8; /* movaps xmm3, xmm0 */
        code[p++] = 0x0F; code[p++] = 0x15; code[p++] = 0x1D; memcpy(code + p, &pB, 4); p += 4;
        uint32_t o1 = pOut + 0x10u;
        code[p++] = 0x0F; code[p++] = 0x29; code[p++] = 0x1D; memcpy(code + p, &o1, 4); p += 4;
        /* 3) MOVHLPS xmm4=a, xmm1=b -> [30,40,3,4] at pOut+0x20 */
        code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0xE0; /* movaps xmm4, xmm0 */
        code[p++] = 0x0F; code[p++] = 0x12; code[p++] = 0xE1; /* movhlps xmm4, xmm1 */
        uint32_t o2 = pOut + 0x20u;
        code[p++] = 0x0F; code[p++] = 0x29; code[p++] = 0x25; memcpy(code + p, &o2, 4); p += 4;
        /* 4) MOVLHPS xmm5=a, xmm1=b -> [1,2,10,20] at pOut+0x30 */
        code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0xE8; /* movaps xmm5, xmm0 */
        code[p++] = 0x0F; code[p++] = 0x16; code[p++] = 0xE9; /* movlhps xmm5, xmm1 */
        uint32_t o3 = pOut + 0x30u;
        code[p++] = 0x0F; code[p++] = 0x29; code[p++] = 0x2D; memcpy(code + p, &o3, 4); p += 4;
        /* 5) MOVLPS xmm6=a, [pM] -> [77,88,3,4] at pOut+0x40; MOVLPS [pOut+0x50], xmm6 -> [77,88] */
        code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0xF0;
        code[p++] = 0x0F; code[p++] = 0x12; code[p++] = 0x35; memcpy(code + p, &pM, 4); p += 4;
        uint32_t o4 = pOut + 0x40u, o5 = pOut + 0x50u;
        code[p++] = 0x0F; code[p++] = 0x29; code[p++] = 0x35; memcpy(code + p, &o4, 4); p += 4;
        code[p++] = 0x0F; code[p++] = 0x13; code[p++] = 0x35; memcpy(code + p, &o5, 4); p += 4;
        /* 6) MOVHPS xmm7=a, [pM] -> [1,2,77,88] at pOut+0x60; MOVHPS [pOut+0x70], xmm7 -> [77,88] */
        code[p++] = 0x0F; code[p++] = 0x28; code[p++] = 0xF8;
        code[p++] = 0x0F; code[p++] = 0x16; code[p++] = 0x3D; memcpy(code + p, &pM, 4); p += 4;
        uint32_t o6 = pOut + 0x60u, o7 = pOut + 0x70u;
        code[p++] = 0x0F; code[p++] = 0x29; code[p++] = 0x3D; memcpy(code + p, &o6, 4); p += 4;
        code[p++] = 0x0F; code[p++] = 0x17; code[p++] = 0x3D; memcpy(code + p, &o7, 4); p += 4;
        /* 7) SHUFPS xmm0, [pB], 0xE4 -> [1,2,30,40] at pOut+0x80 + preserve NZCV across SHUFPS! */
        code[p++] = 0xB8; code[p++] = 7; code[p++] = 0; code[p++] = 0; code[p++] = 0;
        code[p++] = 0x83; code[p++] = 0xF8; code[p++] = 7; /* cmp eax, 7 (ZF=1) */
        code[p++] = 0x0F; code[p++] = 0xC6; code[p++] = 0x05; memcpy(code + p, &pB, 4); p += 4;
        code[p++] = 0xE4;
        uint32_t o8 = pOut + 0x80u;
        code[p++] = 0x0F; code[p++] = 0x29; code[p++] = 0x05; memcpy(code + p, &o8, 4); p += 4;
        code[p++] = 0x74; code[p++] = 0x02; /* je +2 */
        code[p++] = 0x31; code[p++] = 0xC0; /* xor eax, eax (poison if NZCV clobbered) */
        code[p++] = 0xC3;

        uint32_t va = next_code_va();
        load_code(va, code, p);
        kfc_cpu_run_function(va);

        uint32_t exp_ul[4]  = {1, 10, 2, 20};
        uint32_t exp_uh[4]  = {3, 30, 4, 40};
        uint32_t exp_hl[4]  = {30, 40, 3, 4};
        uint32_t exp_lh[4]  = {1, 2, 10, 20};
        uint32_t exp_lp[4]  = {77, 88, 3, 4};
        uint32_t exp_hp[4]  = {1, 2, 77, 88};
        uint32_t exp_sm[4]  = {1, 2, 30, 40};
        CHECK(memcmp(s_ram + o0, exp_ul, 16) == 0, "UNPCKLPS bit-exact");
        CHECK(memcmp(s_ram + o1, exp_uh, 16) == 0, "UNPCKHPS m128 bit-exact");
        CHECK(memcmp(s_ram + o2, exp_hl, 16) == 0, "MOVHLPS bit-exact");
        CHECK(memcmp(s_ram + o3, exp_lh, 16) == 0, "MOVLHPS bit-exact");
        CHECK(memcmp(s_ram + o4, exp_lp, 16) == 0 && memcmp(s_ram + o5, m64, 8) == 0, "MOVLPS load/store bit-exact");
        CHECK(memcmp(s_ram + o6, exp_hp, 16) == 0 && memcmp(s_ram + o7, m64, 8) == 0, "MOVHPS load/store bit-exact");
        CHECK(memcmp(s_ram + o8, exp_sm, 16) == 0 && g_eax == 7u, "SHUFPS m128 bit-exact + NZCV preserved");
    }
}

/* 16. Pass 4B-1 block-local XMM0..XMM7 register cache tests:
 * partial-lane preservation (MOVSS/ADDSS/SQRTSS/MOVLPS/MOVHPS), UCOMISS+Jcc
 * taken & fallthrough flush semantics, mid-block fallback (SQRTPS) flush/reload,
 * and COLD_MMIO_RD/WR preservation across caller-saved V16..V23. */
static void test_pass4b_xmm_reg_cache(void)
{
    s_tests++;

    /* 16a. Partial-lane scalar + half-reg ops while XMM0..XMM4 stay resident */
    {
        reset_cpu();
        uint32_t va = next_code_va();
        float a[4] = {9.0f, 11.0f, 12.0f, 13.0f};
        float b[4] = {16.0f, 21.0f, 22.0f, 23.0f};
        float s_mem = 4.0f;
        float lo_mem[2] = {50.0f, 60.0f};
        float hi_mem[2] = {70.0f, 80.0f};
        memcpy(s_ram + DATA_BASE + 0x700u, a, 16);
        memcpy(s_ram + DATA_BASE + 0x710u, b, 16);
        memcpy(s_ram + DATA_BASE + 0x720u, &s_mem, 4);
        memcpy(s_ram + DATA_BASE + 0x728u, lo_mem, 8);
        memcpy(s_ram + DATA_BASE + 0x730u, hi_mem, 8);

        const uint8_t code[] = {
            0x0F, 0x28, 0x05, 0x00, 0x07, 0x08, 0x00, /* movaps xmm0, [DATA+0x700] */
            0x0F, 0x28, 0x0D, 0x10, 0x07, 0x08, 0x00, /* movaps xmm1, [DATA+0x710] */
            0xF3, 0x0F, 0x51, 0xC1,                   /* sqrtss xmm0, xmm1 -> lane0=4.0, lanes1..3={11,12,13} */
            0xF3, 0x0F, 0x58, 0xC0,                   /* addss  xmm0, xmm0 -> lane0=8.0, lanes1..3={11,12,13} */
            0xF3, 0x0F, 0x10, 0xC8,                   /* movss  xmm1, xmm0 -> lane0=8.0, lanes1..3={21,22,23} */
            0xF3, 0x0F, 0x10, 0x15, 0x20, 0x07, 0x08, 0x00, /* movss xmm2, [DATA+0x720] -> {4,0,0,0} */
            0x0F, 0x12, 0x1D, 0x28, 0x07, 0x08, 0x00, /* movlps xmm3, [DATA+0x728] -> {50,60,0,0} */
            0x0F, 0x16, 0x1D, 0x30, 0x07, 0x08, 0x00, /* movhps xmm3, [DATA+0x730] -> {50,60,70,80} */
            0x0F, 0x57, 0xE4,                         /* xorps  xmm4, xmm4 -> {0,0,0,0} */
            0x0F, 0x58, 0xE3,                         /* addps  xmm4, xmm3 -> {50,60,70,80} */
            0x0F, 0x29, 0x05, 0x40, 0x07, 0x08, 0x00, /* movaps [DATA+0x740], xmm0 */
            0x0F, 0x29, 0x0D, 0x50, 0x07, 0x08, 0x00, /* movaps [DATA+0x750], xmm1 */
            0x0F, 0x29, 0x15, 0x60, 0x07, 0x08, 0x00, /* movaps [DATA+0x760], xmm2 */
            0x0F, 0x29, 0x25, 0x70, 0x07, 0x08, 0x00, /* movaps [DATA+0x770], xmm4 */
            0xC3
        };
        load_code(va, code, sizeof code);
        kfc_cpu_run_function(va);
        float o0[4], o1[4], o2[4], o4[4];
        memcpy(o0, s_ram + DATA_BASE + 0x740u, 16);
        memcpy(o1, s_ram + DATA_BASE + 0x750u, 16);
        memcpy(o2, s_ram + DATA_BASE + 0x760u, 16);
        memcpy(o4, s_ram + DATA_BASE + 0x770u, 16);
        CHECK(o0[0] == 8.0f && o0[1] == 11.0f && o0[2] == 12.0f && o0[3] == 13.0f,
              "XMM cache: SQRTSS+ADDSS preserves upper lanes 1..3");
        CHECK(o1[0] == 8.0f && o1[1] == 21.0f && o1[2] == 22.0f && o1[3] == 23.0f,
              "XMM cache: MOVSS reg,reg preserves upper lanes 1..3");
        CHECK(o2[0] == 4.0f && o2[1] == 0.0f && o2[2] == 0.0f && o2[3] == 0.0f,
              "XMM cache: MOVSS reg,mem zeroes upper 96 bits");
        CHECK(o4[0] == 50.0f && o4[1] == 60.0f && o4[2] == 70.0f && o4[3] == 80.0f,
              "XMM cache: MOVLPS+MOVHPS+XORPS(r,r)+ADDPS exact");
    }

    /* 16b. Dirty XMMs across COLD_MMIO_RD/WR, mid-block C fallback (SQRTPS), and UCOMISS+Jcc */
    {
        for (int take_br = 0; take_br <= 1; take_br++) {
            reset_cpu();
            uint32_t va = next_code_va();
            float v0[4] = {4.0f, 9.0f, 16.0f, 25.0f};
            float v1[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            float cmp_v = take_br ? 1.0f : 100.0f;
            memcpy(s_ram + DATA_BASE + 0x780u, v0, 16);
            memcpy(s_ram + DATA_BASE + 0x790u, v1, 16);
            memcpy(s_ram + DATA_BASE + 0x7A0u, &cmp_v, 4);
            s_mmio_last_wr_val = 0;

            const uint8_t code[] = {
                0x0F, 0x28, 0x05, 0x80, 0x07, 0x08, 0x00, /* movaps xmm0, [DATA+0x780] {4,9,16,25} */
                0x0F, 0x28, 0x0D, 0x90, 0x07, 0x08, 0x00, /* movaps xmm1, [DATA+0x790] {1,2,3,4} */
                0x0F, 0x58, 0xC9,                         /* addps  xmm1, xmm1 -> {2,4,6,8} (dirty in V17) */
                /* Trigger COLD_MMIO_RD & COLD_MMIO_WR while xmm0/xmm1 are dirty in V16/V17 */
                0xBA, 0x10, 0x00, 0x80, 0xFE,             /* mov edx, 0xFE800010 */
                0x8B, 0x02,                               /* mov eax, [edx] (MMIO read -> 0x12345678) */
                0x83, 0xC0, 0x01,                         /* add eax, 1 */
                0x89, 0x02,                               /* mov [edx], eax (MMIO write -> 0x12345679) */
                /* Mid-block C fallback: SQRTPS xmm0, xmm0 -> {2,3,4,5} */
                0x0F, 0x51, 0xC0,                         /* sqrtps xmm0, xmm0 */
                0x0F, 0x58, 0xC1,                         /* addps  xmm0, xmm1 -> {4,7,10,13} (dirty V16) */
                /* UCOMISS + JA: tests taken-edge flush AND fallthrough persistence */
                0x0F, 0x2E, 0x05, 0xA0, 0x07, 0x08, 0x00, /* ucomiss xmm0, [DATA+0x7A0] */
                0x77, 0x04,                               /* ja +4 (taken: exit block with dirty xmm0) */
                /* Fallthrough: addps xmm0, xmm1 -> {6,11,16,21} */
                0x0F, 0x58, 0xC1,
                0x90,
                /* Target (+4): store xmm0 and return */
                0x0F, 0x29, 0x05, 0xB0, 0x07, 0x08, 0x00, /* movaps [DATA+0x7B0], xmm0 */
                0xC3
            };
            load_code(va, code, sizeof code);
            kfc_cpu_run_function(va);
            float out[4];
            memcpy(out, s_ram + DATA_BASE + 0x7B0u, 16);
            float exp0 = take_br ? 4.0f  : 6.0f;
            float exp1 = take_br ? 7.0f  : 11.0f;
            float exp2 = take_br ? 10.0f : 16.0f;
            float exp3 = take_br ? 13.0f : 21.0f;
            CHECK(s_mmio_last_wr_val == 0x12345679u &&
                  out[0] == exp0 && out[1] == exp1 && out[2] == exp2 && out[3] == exp3,
                  "XMM cache survives COLD_MMIO_RD/WR, mid-block SQRTPS fallback, and UCOMISS+Jcc edges");
        }
    }
}

/* 17. Pass 4B-2 block-local x87 stack cache (static fp_top + D24..D31) tests:
 * deep push/FXCH/FLD ST(i)/FADDP/FMULP/FNSTSW TOP, COLD_FP_FB (FLDCW +Inf FSTP
 * mid-block with live dirty stack slots!), COLD_MMIO_RD/WR survival across
 * caller-saved D24..D31, mid-block x87 fallback (FISTP), and FUCOMIP+Jcc edges. */
static void test_pass4b_x87_stack_cache(void)
{
    s_tests++;

    /* 17a. Deep x87 expression + FXCH + FLD ST(i) + FNSTSW AX TOP + FSTP ST(0) */
    {
        reset_cpu();
        uint32_t va = next_code_va();
        float f2 = 2.0f, f3 = 3.0f, f5 = 5.0f;
        double d7 = 7.0;
        memcpy(s_ram + DATA_BASE + 0x800u, &f2, 4);
        memcpy(s_ram + DATA_BASE + 0x804u, &f3, 4);
        memcpy(s_ram + DATA_BASE + 0x808u, &f5, 4);
        memcpy(s_ram + DATA_BASE + 0x810u, &d7, 8);

        const uint8_t code[] = {
            0xD9, 0x05, 0x00, 0x08, 0x08, 0x00, /* fld dword [DATA+0x800] -> ST0=2 (top=7) */
            0xD9, 0x05, 0x04, 0x08, 0x08, 0x00, /* fld dword [DATA+0x804] -> ST0=3, ST1=2 (top=6) */
            0xD9, 0x05, 0x08, 0x08, 0x08, 0x00, /* fld dword [DATA+0x808] -> ST0=5, ST1=3, ST2=2 (top=5) */
            0xD9, 0xC9,                         /* fxch st(1) -> ST0=3, ST1=5, ST2=2 */
            0xD9, 0xC2,                         /* fld st(2)  -> ST0=2, ST1=3, ST2=5, ST3=2 (top=4) */
            0xDF, 0xE0,                         /* fnstsw ax  -> TOP in bits 13:11 must be 4! */
            0xDE, 0xC9,                         /* fmulp st(1), st(0) -> ST0=6, ST1=5, ST2=2 (top=5) */
            0xDE, 0xC1,                         /* faddp st(1), st(0) -> ST0=11, ST1=2 (top=6) */
            0xDD, 0x05, 0x10, 0x08, 0x08, 0x00, /* fld qword [DATA+0x810] -> ST0=7, ST1=11, ST2=2 (top=5) */
            0xDE, 0xE9,                         /* fsubp st(1), st(0) -> ST0=11-7=4, ST1=2 (top=6) */
            0xD9, 0xFA,                         /* fsqrt -> ST0=2, ST1=2 */
            0xD9, 0xE0,                         /* fchs  -> ST0=-2, ST1=2 */
            0xD9, 0xE1,                         /* fabs  -> ST0=2, ST1=2 */
            0xD9, 0xE8,                         /* fld1  -> ST0=1, ST1=2, ST2=2 (top=5) */
            0xDE, 0xC1,                         /* faddp -> ST0=3, ST1=2 (top=6) */
            0xD8, 0xC9,                         /* fmul st(0), st(1) -> ST0=6, ST1=2 */
            0xDD, 0x1D, 0x20, 0x08, 0x08, 0x00, /* fstp qword [DATA+0x820] -> 6.0 (top=7) */
            0xDD, 0xD8,                         /* fstp st(0) -> pop 2.0 (top=0) */
            0xC3
        };
        load_code(va, code, sizeof code);
        kfc_cpu_run_function(va);
        double out = 0.0;
        memcpy(&out, s_ram + DATA_BASE + 0x820u, 8);
        uint32_t top_sw = (g_eax >> 11) & 7u;
        CHECK(out == 6.0 && top_sw == 4u, "x87 stack cache: deep push/FXCH/FLD/FNSTSW(TOP=4)/arith/pop exact");
    }

    /* 17b. COLD_FP_FB (FLDCW +Inf FSTP m32 mid-block with live dirty stack slots!),
     * COLD_MMIO_RD/WR mid-block, mid-block fallback (FISTP), and FUCOMIP+Jcc edges */
    {
        for (int take_br = 0; take_br <= 1; take_br++) {
            reset_cpu();
            uint32_t va = next_code_va();
            uint16_t cw_up = 0x0B7Fu; /* RC = +Inf */
            uint16_t cw_nr = 0x037Fu; /* RC = nearest-even */
            double d_mid = 1.0 + (double)(1.0f / (float)(1u << 24)); /* midpoint above 1.0f -> +Inf gives 0x3F800001 */
            double d_base = 10.0;
            double d_cmp  = take_br ? 5.0 : 50.0;
            memcpy(s_ram + DATA_BASE + 0x830u, &cw_up, 2);
            memcpy(s_ram + DATA_BASE + 0x832u, &cw_nr, 2);
            memcpy(s_ram + DATA_BASE + 0x838u, &d_mid, 8);
            memcpy(s_ram + DATA_BASE + 0x840u, &d_base, 8);
            memcpy(s_ram + DATA_BASE + 0x848u, &d_cmp, 8);
            s_mmio_last_wr_val = 0;

            const uint8_t code[] = {
                0xD9, 0x2D, 0x30, 0x08, 0x08, 0x00, /* fldcw [DATA+0x830] (+Inf) */
                0xDD, 0x05, 0x40, 0x08, 0x08, 0x00, /* fld qword [DATA+0x840] -> ST0=10.0 (top=7, dirty D31) */
                0xD9, 0xE8,                         /* fld1 -> ST0=1, ST1=10 */
                0xDE, 0xC1,                         /* faddp -> ST0=11.0 (dirty D31, top=7) */
                /* Trigger COLD_MMIO_RD/WR while ST0=11.0 is dirty in D31! */
                0xBA, 0x10, 0x00, 0x80, 0xFE,       /* mov edx, 0xFE800010 */
                0x8B, 0x02,                         /* mov eax, [edx] */
                0x83, 0xC0, 0x02,                   /* add eax, 2 */
                0x89, 0x02,                         /* mov [edx], eax */
                /* Push d_mid (ST0=d_mid, ST1=11.0, top=6), then FSTP m32 triggers COLD_FP_FB (RC=+Inf)! */
                0xDD, 0x05, 0x38, 0x08, 0x08, 0x00, /* fld qword [DATA+0x838] */
                0xD9, 0x1D, 0x50, 0x08, 0x08, 0x00, /* fstp dword [DATA+0x850] (COLD_FP_FB -> pops to top=7!) */
                /* Restore default CW, then verify ST0 is STILL 11.0 (proves T0 restore & D31 reload!) */
                0xD9, 0x2D, 0x32, 0x08, 0x08, 0x00, /* fldcw [DATA+0x832] (nearest-even) */
                /* Push d_cmp (ST0=d_cmp, ST1=11.0), FXCH (ST0=11.0, ST1=d_cmp), FUCOMIP st(1) -> pops to ST0=d_cmp */
                0xD9, 0xC0,                         /* fld st(0) -> ST0=11, ST1=11 */
                0xDB, 0x1D, 0x54, 0x08, 0x08, 0x00, /* fistp dword [DATA+0x854] (mid-block fallback -> 11, ST0=11) */
                0xDD, 0x05, 0x48, 0x08, 0x08, 0x00, /* fld qword [DATA+0x848] -> ST0=d_cmp, ST1=11 */
                0xD9, 0xC9,                         /* fxch st(1) -> ST0=11, ST1=d_cmp */
                0xDF, 0xE9,                         /* fucomip st(1) -> compares 11 vs d_cmp, pops -> ST0=d_cmp */
                0x77, 0x03,                         /* ja +3 (taken if 11 > d_cmp) */
                0xD9, 0xE8,                         /* fld1 (fallthrough: ST0=1, ST1=d_cmp) */
                0x90,
                /* Target (+3): store ST0 and return */
                0xDD, 0x1D, 0x58, 0x08, 0x08, 0x00, /* fstp qword [DATA+0x858] */
                0xC3
            };
            load_code(va, code, sizeof code);
            kfc_cpu_run_function(va);
            uint32_t f32_bits = 0, i32_val = 0;
            double out_d = 0.0;
            memcpy(&f32_bits, s_ram + DATA_BASE + 0x850u, 4);
            memcpy(&i32_val,  s_ram + DATA_BASE + 0x854u, 4);
            memcpy(&out_d,    s_ram + DATA_BASE + 0x858u, 8);
            double exp_d = take_br ? 5.0 : 1.0;
            CHECK(s_mmio_last_wr_val == 0x1234567Au &&
                  f32_bits == 0x3F800001u && i32_val == 11u && out_d == exp_d,
                  "x87 stack cache survives COLD_MMIO, COLD_FP_FB(RC=+Inf), FISTP fallback, and FUCOMIP+Jcc");
        }
    }
}

static void test_intro_skip_hook(const char *mode)
{
    /* Exact 19-byte retail boot GoToScreen sequence at 0x001A1471..0x001A1483:
     *   0x001A1471: 8B 15 A4 D7 38 00   mov  edx, [0x0038D7A4]
     *   0x001A1477: 6A 04               push 4
     *   0x001A1479: 68 38 BA 2E 00      push 0x002EBA38   ("devmicrosoft.fes")
     *   0x001A147E: 52                  push edx
     *   0x001A147F: E8 4C 58 FA FF      call 0x00146CD0   (Frontend::GoToScreen)
     *   0x001A1484: C3                  ret
     * And a tiny callee stub at 0x00146CD0:
     *   mov eax, [esp+8]                (screen_name arg: 8B 44 24 08)
     *   mov ecx, [esp+12]               (port arg:        8B 4C 24 0C)
     *   ret 12                          (C2 0C 00)
     */
    static const uint8_t retail_seq[20] = {
        0x8B, 0x15, 0xA4, 0xD7, 0x38, 0x00,
        0x6A, 0x04,
        0x68, 0x38, 0xBA, 0x2E, 0x00,
        0x52,
        0xE8, 0x4C, 0x58, 0xFA, 0xFF,
        0xC3
    };
    static const uint8_t callee_stub[11] = {
        0x8B, 0x44, 0x24, 0x08,
        0x8B, 0x4C, 0x24, 0x0C,
        0xC2, 0x0C, 0x00
    };
    const uint32_t frontend_ptr = 0x00084000u;

    /* 1. Default ON (env unset): swaps "devmicrosoft.fes" -> "mainmenu.fes" */
    unsetenv("RECOMP_KFC_SKIP_INTRO");
    memset(s_ram + 0x001A1470u, 0, 0x20u);
    memcpy(s_ram + 0x001A1471u, retail_seq, sizeof retail_seq);
    memcpy(s_ram + 0x00146CD0u, callee_stub, sizeof callee_stub);
    memcpy(s_ram + 0x0038D7A4u, &frontend_ptr, 4);
    strcpy((char *)(s_ram + 0x002EBA38u), "devmicrosoft.fes");
    strcpy((char *)(s_ram + 0x002EC30Cu), "mainmenu.fes");

    setenv("RECOMP_CPU_MODE", mode, 1);
    kfc_cpu_set_test_env(s_ram, CODE_BASE, 0x001B0000u,
                         test_mmio_rd, test_mmio_wr, test_thunk);
    CHECK(kfc_cpu_init(), "intro_skip: kfc_cpu_init failed");
    kfc_hooks_init(1);
    CHECK(kfc_hooks_is_hooked_va(0x001A147Fu), "intro_skip: VA 0x001A147F should be hooked by default");

    g_eax = g_ecx = g_edx = 0;
    g_esp = STACK_TOP;
    g_eflags = 0x202u;
    kfc_cpu_run_function(0x001A1471u);
    s_tests++;
    CHECK(g_eax == 0x002EC30Cu, "intro_skip: GoToScreen arg should be swapped to mainmenu.fes (0x002EC30C)");
    CHECK(g_ecx == 4u, "intro_skip: port arg should stay 4 (unbound)");
    CHECK(g_esp == STACK_TOP, "intro_skip: stack balanced");
    kfc_hooks_init(0);
    kfc_cpu_shutdown();

    /* 2. Explicit opt-out (RECOMP_KFC_SKIP_INTRO=0): keeps "devmicrosoft.fes" */
    setenv("RECOMP_KFC_SKIP_INTRO", "0", 1);
    kfc_cpu_set_test_env(s_ram, CODE_BASE, 0x001B0000u,
                         test_mmio_rd, test_mmio_wr, test_thunk);
    CHECK(kfc_cpu_init(), "intro_skip(off): kfc_cpu_init failed");
    kfc_hooks_init(1);
    CHECK(!kfc_hooks_is_hooked_va(0x001A147Fu), "intro_skip(off): hook must stay unarmed");
    g_eax = g_ecx = g_edx = 0;
    g_esp = STACK_TOP;
    g_eflags = 0x202u;
    kfc_cpu_run_function(0x001A1471u);
    s_tests++;
    CHECK(g_eax == 0x002EBA38u, "intro_skip(off): GoToScreen arg must stay devmicrosoft.fes");
    kfc_hooks_init(0);
    kfc_cpu_shutdown();

    /* 3. Signature mismatch: hook must refuse to arm */
    unsetenv("RECOMP_KFC_SKIP_INTRO");
    s_ram[0x001A1471u] = 0x90u;
    kfc_cpu_set_test_env(s_ram, CODE_BASE, 0x001B0000u,
                         test_mmio_rd, test_mmio_wr, test_thunk);
    CHECK(kfc_cpu_init(), "intro_skip(bad sig): kfc_cpu_init failed");
    kfc_hooks_init(1);
    s_tests++;
    CHECK(!kfc_hooks_is_hooked_va(0x001A147Fu), "intro_skip(bad sig): hook must not arm on mismatch");
    kfc_hooks_init(0);
    kfc_cpu_shutdown();
}

static void run_all_tests(const char *mode)
{
    KfcCpuMode expected = (strcmp(mode, "jit") == 0) ? KFC_CPU_MODE_JIT : KFC_CPU_MODE_INTERP;
    setenv("RECOMP_CPU_MODE", mode, 1);
    kfc_cpu_set_test_env(s_ram, CODE_BASE, CODE_BASE + 0x40000u,
                         test_mmio_rd, test_mmio_wr, test_thunk);
    if (!kfc_cpu_init()) {
        fprintf(stderr, "FATAL: kfc_cpu_init(%s) failed\n", mode);
        s_failures++;
        return;
    }
    if (kfc_cpu_mode() != expected) {
        fprintf(stderr, "FATAL: requested mode '%s' but active mode is '%s'\n",
                mode, kfc_cpu_mode() == KFC_CPU_MODE_JIT ? "jit" : "interp");
        s_failures++;
        kfc_cpu_shutdown();
        return;
    }
    test_alu_flags();
    test_shifts_bits();
    test_mul_div();
    test_strings_fs_call();
    test_x87();
    test_mmx_sse1();
    test_mmio_thunk_reentrant();
    test_loops_chaining_branches();
    test_mmx_full_neon();
    test_sbb_adc_mmio_nzcv();
    test_flag_fusion_edge_cases();
    test_cross_ret_and_eflags_jcc();
    test_pass1_semantics();
    test_pass2_thunks_and_boundaries();
    test_pass4a_sse_shuffles_and_moves();
    test_pass4b_xmm_reg_cache();
    test_pass4b_x87_stack_cache();
    kfc_cpu_shutdown();
    test_intro_skip_hook(mode);
}

int main(int argc, char **argv)
{
    int run_interp = 1;
    int run_jit = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    run_jit = 1;
#endif
    if (argc > 1) {
        if (strcmp(argv[1], "interp") == 0) {
            run_interp = 1; run_jit = 0;
        } else if (strcmp(argv[1], "jit") == 0) {
            run_interp = 0; run_jit = 1;
        } else {
            fprintf(stderr, "Usage: %s [interp|jit]\n", argv[0]);
            return 2;
        }
    }

    if (run_interp)
        run_all_tests("interp");
    if (run_jit)
        run_all_tests("jit");
    else if (argc <= 1)
        printf("SKIP: ARM64 JIT test leg skipped on non-ARM64 host.\n");

    if (s_failures) {
        fprintf(stderr, "FAILED: %d failure(s) across %d test runs\n", s_failures, s_tests);
        return 1;
    }
    printf("PASS: all %d CPU unit test runs (%s) passed!\n", s_tests,
           (run_interp && run_jit) ? "interp + ARM64 JIT" : (run_jit ? "ARM64 JIT" : "interp"));
    return 0;
}
