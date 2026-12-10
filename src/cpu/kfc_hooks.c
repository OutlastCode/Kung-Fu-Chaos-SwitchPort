/*
 * kfc_hooks.c -- Title-specific runtime integrations (replaces patches/apply.py
 * and tools/prepare-nx.py static C edits for the game-code-free public NRO).
 *
 * Verified against retail Kung Fu Chaos (USA/Asia, Title ID 0x4D530031,
 * default.xbe SHA-256 ebdd732d77ee72058cbf69fbcc2b9426286e4a1f3a7c50a9fb19a1b5b8b95635):
 *
 *   1. Progressive 480p matches (RECOMP_KFC_PROGRESSIVE=1):
 *      - Inside sub_000C6E30 right before D3DDevice_Reset (call at 0x000C6ED3):
 *        changes BackBufferHeight 240->480 (or PAL 288->576), clears
 *        D3DPRESENTFLAG_FIELD (0x80), and updates the three 640x240 surface
 *        headers at [esi + 0xE8/0x100/0x118] to height 480 (479 in field).
 *      - Inside sub_000C7070 at the odd-field -0.5 line offset store:
 *        replaces 0xBF000000 (-0.5f) with 0.0f.
 *
 *   2. Native Switch Controller Support screen tracking:
 *      - At 0x0014E660 and 0x0014E7C2 (immediately after reading SCREEN_TYPE
 *        into EAX), notifies kfc_nx_controller_screen(eax).
 *
 *   3. Boot intro movie auto-skip (RECOMP_KFC_SKIP_INTRO=1, default ON):
 *      - At 0x001A147F (the single boot-time call to Frontend::GoToScreen
 *        sub_00146CD0 with "devmicrosoft.fes" at 0x002EBA38), swaps the screen
 *        string argument on the guest stack to the game's own "mainmenu.fes"
 *        constant at 0x002EC30C (SCREEN_TYPE_ROOT_MENU = 0, which resets all 4
 *        controller masks to active). Zero WMV intro files are ever opened on
 *        boot, landing straight on the Main Menu while leaving all in-game
 *        cutscenes, Special Features videos, and idle attract mode untouched.
 *        Set RECOMP_KFC_SKIP_INTRO=0 in kfc-gpu.env to restore the original
 *        boot intro sequence.
 */
#include "kfc_hooks.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __SWITCH__
extern void kfc_nx_controller_screen(unsigned type);
#endif

static int s_hooks_armed;
static int s_progressive;
static int s_ctrl_hooks;
static int s_skip_intro;

/* Exact instruction VAs verified in the retail XBE (see patches/apply.py and
 * tools/prepare-nx.py). */
enum {
    VA_PROGRESSIVE_HEIGHT     = 0x000C6E67u, /* right after [esi+0x24]=240/288, before fild [esi+0x24] */
    VA_PROGRESSIVE_FIELD_FLAG = 0x000C6E6Du, /* or edx, 0x80 (6 bytes: 81 CA 80 00 00 00) */
    VA_PROGRESSIVE_RESET_CALL = 0x000C6ED3u, /* call sub_002B9590 (D3DDevice_Reset) */
    VA_CHAR_SELECT_1          = 0x0014E660u, /* after mov eax, [ebp+4] at 0x0014E65D */
    VA_CHAR_SELECT_2          = 0x0014E7C2u, /* after mov eax, [ebx+4] at 0x0014E7BF */
    VA_BOOT_SCREEN_SEQ        = 0x001A1471u, /* mov edx,[0x38D7A4]; push 4; push 0x2EBA38; push edx; call 0x146CD0 */
    VA_BOOT_SCREEN_CALL       = 0x001A147Fu, /* call sub_00146CD0 (Frontend::GoToScreen) */
    VA_STR_DEVMICROSOFT_FES   = 0x002EBA38u, /* "devmicrosoft.fes" in .rdata */
    VA_STR_MAINMENU_FES       = 0x002EC30Cu, /* "mainmenu.fes" in .rdata */
};

static uint32_t s_field_off_va;

static uint32_t rd32(uint32_t va)
{
    uint32_t v;
    memcpy(&v, (const uint8_t *)(uintptr_t)g_xbox_mem_offset + va, 4);
    return v;
}

static void wr32(uint32_t va, uint32_t v)
{
    memcpy((uint8_t *)(uintptr_t)g_xbox_mem_offset + va, &v, 4);
}

void kfc_hooks_init(int verified_retail_kfc)
{
    s_hooks_armed = 0;
    s_progressive = 0;
    s_ctrl_hooks = 0;
    s_skip_intro = 0;
    s_field_off_va = 0;
    if (!verified_retail_kfc || !g_xbox_mem_offset)
        return;

    const uint8_t *base = (const uint8_t *)(uintptr_t)g_xbox_mem_offset;

    /* Validate controller screen hook sites (cmp eax, 6 = 83 F8 06 at both VAs) */
    static const uint8_t cmp_eax_6[3] = {0x83, 0xF8, 0x06};
    if (memcmp(base + VA_CHAR_SELECT_1, cmp_eax_6, 3) == 0 &&
        memcmp(base + VA_CHAR_SELECT_2, cmp_eax_6, 3) == 0) {
        s_ctrl_hooks = 1;
    }

    /* Validate boot-to-main-menu hook atomically (default ON unless
     * RECOMP_KFC_SKIP_INTRO=0). Exact 19-byte retail sequence at 0x001A1471:
     *   mov edx, [0x0038D7A4]; push 4; push 0x002EBA38; push edx; call 0x00146CD0
     * plus exact .rdata strings "devmicrosoft.fes" and "mainmenu.fes". */
    const char *skip_env = getenv("RECOMP_KFC_SKIP_INTRO");
    if (!skip_env || *skip_env != '0') {
        static const uint8_t boot_screen_sig[19] = {
            0x8B, 0x15, 0xA4, 0xD7, 0x38, 0x00,
            0x6A, 0x04,
            0x68, 0x38, 0xBA, 0x2E, 0x00,
            0x52,
            0xE8, 0x4C, 0x58, 0xFA, 0xFF
        };
        if (memcmp(base + VA_BOOT_SCREEN_SEQ, boot_screen_sig, sizeof boot_screen_sig) == 0 &&
            memcmp(base + VA_STR_DEVMICROSOFT_FES, "devmicrosoft.fes", 17) == 0 &&
            memcmp(base + VA_STR_MAINMENU_FES, "mainmenu.fes", 13) == 0) {
            s_skip_intro = 1;
        } else {
            fprintf(stderr, "[KFC-HOOKS] WARNING: intro-skip hook signature mismatch; keeping normal boot sequence\n");
        }
    }

    /* Validate ALL progressive hook sites atomically before arming progressive mode */
    const char *prog = getenv("RECOMP_KFC_PROGRESSIVE");
    if (prog && *prog == '1') {
        static const uint8_t or_edx_80[6] = {0x81, 0xCA, 0x80, 0x00, 0x00, 0x00};
        static const uint8_t pat_field[8] = {0xC7, 0x44, 0x24, 0x04, 0x00, 0x00, 0x00, 0xBF};
        uint32_t match_va = 0;
        int match_count = 0;
        for (uint32_t va = 0x000C7070u; va <= 0x000C7120u; va++) {
            if (memcmp(base + va, pat_field, sizeof pat_field) == 0) {
                match_va = va;
                match_count++;
            }
        }
        if (memcmp(base + VA_PROGRESSIVE_FIELD_FLAG, or_edx_80, 6) == 0 &&
            base[VA_PROGRESSIVE_RESET_CALL] == 0xE8u &&
            match_count == 1) {
            s_field_off_va = match_va;
            s_progressive = 1;
        } else {
            fprintf(stderr, "[KFC-HOOKS] WARNING: progressive hook validation failed (matches=%d); keeping stock field mode\n",
                    match_count);
        }
    }

    s_hooks_armed = (s_ctrl_hooks || s_progressive || s_skip_intro);
    fprintf(stderr, "[KFC-HOOKS] retail KFC hooks armed (ctrl=%d, progressive=%d, skip_intro=%d, field_off=0x%08X)\n",
            s_ctrl_hooks, s_progressive, s_skip_intro, s_field_off_va);
}

int kfc_hooks_is_hooked_va(uint32_t va)
{
    if (!s_hooks_armed)
        return 0;
    if (s_ctrl_hooks && (va == VA_CHAR_SELECT_1 || va == VA_CHAR_SELECT_2))
        return 1;
    if (s_skip_intro && va == VA_BOOT_SCREEN_CALL)
        return 1;
    if (s_progressive && (va == VA_PROGRESSIVE_HEIGHT ||
                          va == VA_PROGRESSIVE_FIELD_FLAG ||
                          va == VA_PROGRESSIVE_RESET_CALL ||
                          va == s_field_off_va))
        return 1;
    return 0;
}

int kfc_hooks_before_insn(KfcCpuCtx *ctx)
{
    if (!s_hooks_armed)
        return 0;

    uint32_t va = ctx->eip;
#ifdef __SWITCH__
    if (va == VA_CHAR_SELECT_1 || va == VA_CHAR_SELECT_2) {
        kfc_nx_controller_screen(ctx->gpr[X86_EAX]);
        return 0;
    }
#endif

    if (s_skip_intro && va == VA_BOOT_SCREEN_CALL) {
        uint32_t esp = ctx->gpr[X86_ESP];
        if (esp >= 0x00010000u && esp <= 0x03FFFFE0u &&
            rd32(esp + 4u) == VA_STR_DEVMICROSOFT_FES) {
            wr32(esp + 4u, VA_STR_MAINMENU_FES);
            fprintf(stderr, "[KFC-HOOKS] skipping boot intro sequence -> mainmenu.fes\n");
        }
        return 0;
    }

    if (s_progressive && va == VA_PROGRESSIVE_HEIGHT) {
        /* Update BackBufferHeight before fild [esi+0x24] converts it to float. */
        uint32_t esi = ctx->gpr[X86_ESI];
        if (esi >= 0x00010000u && esi < 0x04000000u) {
            uint32_t h = rd32(esi + 0x24u);
            if (h == 0xF0u)
                wr32(esi + 0x24u, 0x1E0u); /* 240 -> 480 (NTSC) */
            else if (h == 0x120u)
                wr32(esi + 0x24u, 0x240u); /* 288 -> 576 (PAL) */
        }
        return 0;
    }

    if (s_progressive && va == VA_PROGRESSIVE_FIELD_FLAG) {
        /* Skip `or edx, 0x80` (6 bytes) so D3DPRESENTFLAG_FIELD is not set. */
        ctx->eip = va + 6u;
        return 1;
    }

    if (s_progressive && va == VA_PROGRESSIVE_RESET_CALL) {
        /* Update the three match surface headers at [esi + 0xE8/0x100/0x118]
         * from height 240 (239) to 480 (479) before D3DDevice_Reset. */
        uint32_t esi = ctx->gpr[X86_ESI];
        if (esi >= 0x00010000u && esi < 0x04000000u) {
            static const uint32_t offs[3] = {0xE8u, 0x100u, 0x118u};
            for (int q = 0; q < 3; q++) {
                uint32_t d = esi + offs[q];
                uint32_t sz = rd32(d + 0x10u);
                if (((sz >> 12) & 0xFFFu) == 239u)
                    wr32(d + 0x10u, (sz & ~0x00FFF000u) | (479u << 12));
            }
        }
        return 0;
    }

    if (s_progressive && s_field_off_va && va == s_field_off_va) {
        /* Replace `mov dword ptr [esp+4], 0xBF000000` (8 bytes) with 0.0f. */
        wr32(ctx->gpr[X86_ESP] + 4u, 0u);
        ctx->eip = va + 8u;
        return 1;
    }

    return 0;
}
