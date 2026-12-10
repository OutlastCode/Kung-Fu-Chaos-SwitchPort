/* Runtime bring-up only: CPU NV2A renderer, no Switch performance claim. */
#include "recomp_env.h"
#include "kfc_nx_guest_tls.h"
#include "controller_nx.h"
#include <xbox/xboxrecomp.h>
#include "usb/ohci.h"
#include "video/video_player.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#ifdef KFC_PUBLIC_NRO
#include <switch/crypto/sha256.h>
#include "kfc_cpu.h"
static int verify_retail_xbe_sha256(const void *data, size_t size)
{
    /* Retail USA/Asia Kung Fu Chaos default.xbe SHA-256 (shared with disc_manifest.inc). */
    static const uint8_t expected[32] = {
        0xeb,0xdd,0x73,0x2d,0x77,0xee,0x72,0x05,0x8c,0xbf,0x69,0xfb,0xcc,0x2b,0x94,0x26,
        0x28,0x6e,0x4a,0x1f,0x3a,0x7c,0x50,0xa9,0xfb,0x19,0xa1,0xb5,0xb8,0xb9,0x56,0x35
    };
    uint8_t digest[32];
    sha256CalculateHash(digest, data, size);
    return memcmp(digest, expected, sizeof expected) == 0;
}
#endif
#if defined(KFC_NX_GPU_DEFAULT)
int kfc_nx_localize_transform;
#endif
extern int kfc_nx_boot(void);
extern const char *kfc_nx_prepare_game_dir(void);
static const char *game_dir;
extern void kfc_nx_error(const char *);
extern void kfc_nx_show_error(void);
extern void kfc_nx_clock_shutdown(void);
extern void xbe_entry_point(void);
extern int recomp_dispatch_init(void);
extern RECOMP_TLS uint32_t g_esp;
#if defined(KFC_NX_FAST_GUEST_TLS)
extern RECOMP_TLS uint32_t g_eax, g_ecx, g_edx, g_ebx, g_esi, g_edi;

static int guest_tls_ready(void)
{
    return kfc_nx_tls_eax() == &g_eax && kfc_nx_tls_ecx() == &g_ecx &&
           kfc_nx_tls_edx() == &g_edx && kfc_nx_tls_esp() == &g_esp &&
           kfc_nx_tls_ebx() == &g_ebx && kfc_nx_tls_esi() == &g_esi &&
           kfc_nx_tls_edi() == &g_edi;
}
#endif
extern void kfc_nx_profile_init(void);
extern void kfc_nx_profile_guest(int active);
extern void kfc_nx_track_guest_main(void);
extern void kfc_nx_untrack_guest_main(void);
extern ptrdiff_t g_xbox_mem_offset;
typedef struct MCPXAPUState MCPXAPUState;
extern MCPXAPUState *g_apu_state;
extern MCPXAPUState *mcpx_apu_init_standalone(uint8_t *);
static int game_main(void)
{
    xbox_log_thread_role("guest-main",0);
#if defined(KFC_NX_FAST_GUEST_TLS)
    if (!guest_tls_ready()) {
        kfc_nx_error("Guest register TLS mapping check failed.");
        return 1;
    }
    puts("[KFC-NX] shared guest TLS base: seven register addresses verified");
#endif
    char path[160];
    snprintf(path,sizeof(path),"%s/default.xbe",game_dir);
    FILE *f=fopen(path,"rb");
    if(!f) { kfc_nx_error("default.xbe is missing"); return 1; }
    fseek(f,0,SEEK_END); long size=ftell(f); rewind(f);
    if(size!=3653632) { fclose(f); kfc_nx_error("Unexpected XBE size"); return 1; }
    void *data=malloc((size_t)size);
    if(!data || fread(data,1,(size_t)size,f)!=(size_t)size) { free(data); fclose(f); kfc_nx_error("XBE read failed"); return 1; }
    fclose(f);
#ifdef KFC_PUBLIC_NRO
    if (!verify_retail_xbe_sha256(data, (size_t)size)) {
        free(data);
        kfc_nx_error("default.xbe SHA-256 mismatch (verified retail Kung Fu Chaos USA/Asia XBE required)");
        return 1;
    }
#endif
    puts("[KFC-NX] Experimental renderer diagnostic; fidelity/performance not validated");
    if(!xbox_MemoryLayoutInit(data,(size_t)size)) { free(data); kfc_nx_error("Xbox memory mapping failed"); return 1; }
    free(data);
    extern int xbox_NxRequiredLayoutReady(void);
    if(!xbox_NxRequiredLayoutReady()) { kfc_nx_error("Required guest RAM aliases are unavailable; see runtime.log");return 1; }
    g_xbox_mem_offset=xbox_GetMemoryOffset();
    xbox_Nv2aMirrorFence(0x002CA6A8,0x2C,0x30);
    g_apu_state=mcpx_apu_init_standalone((uint8_t *)xbox_GetMemoryBase());
    if(!g_apu_state) { kfc_nx_error("APU initialization failed");return 1; }
    xbox_OhciInit();
    xbox_kernel_init();
    extern void xbox_path_init(const char *,const char *);
    xbox_path_init(game_dir,"sdmc:/switch/kungfuchaos/hdd");
    extern int xbox_nx_storage_ready(void);
    if(!xbox_nx_storage_ready()) {
        kfc_nx_error("SD storage initialization failed; see runtime-errors.log. Do not rerun old builds.");
        return 1;
    }
    xbox_kernel_bridge_init();
    g_esp=XBOX_STACK_TOP;
    if(!recomp_dispatch_init()) { kfc_nx_error("Dispatch allocation failed"); return 1; }
    xbox_WatchdogStart();
    puts("[KFC-NX] entering guest");
    kfc_nx_track_guest_main();
    kfc_nx_profile_guest(1);
    xbe_entry_point();
    kfc_nx_profile_guest(0);
    int exit_rc = 0;
#ifdef KFC_PUBLIC_NRO
    uint32_t fault_va = 0, fault_eip = 0;
    uint32_t reason = kfc_cpu_last_exit(&fault_va, &fault_eip);
    if (reason != 1u) {
        char msg[160];
        snprintf(msg, sizeof msg, "Guest CPU stopped abnormally (reason=%u fault=0x%08X eip=0x%08X)",
                 reason, fault_va, fault_eip);
        kfc_nx_error(msg);
        exit_rc = 1;
    }
#endif
    xbox_kernel_shutdown();
#ifdef KFC_PUBLIC_NRO
    kfc_cpu_shutdown();
#endif
    kfc_nx_untrack_guest_main();
    xbox_MemoryLayoutShutdown();
    return exit_rc;
}
int main(int argc,char **argv)
{
    (void)argc; (void)argv;
    if(!kfc_nx_boot()) {kfc_nx_show_error();return 1;}
    game_dir=kfc_nx_prepare_game_dir();
    if(!game_dir) {kfc_nx_clock_shutdown();kfc_nx_show_error();return 1;}
#ifdef KFC_NX_GPU_DEFAULT
    setenv("RECOMP_PB_BACKEND","gl",0);
#ifndef KFC_PUBLIC_NRO
    const char *localize_transform = getenv("RECOMP_NX_LOCALIZE_TRANSFORM");
    kfc_nx_localize_transform = localize_transform && !strcmp(localize_transform, "1");
    printf("[KFC-NX] affine transform localization requested: %s\n",
           kfc_nx_localize_transform ? "on" : "off");
#endif
#endif
    printf("[KFC-NX] requested renderer: %s\n",getenv("RECOMP_PB_BACKEND")?getenv("RECOMP_PB_BACKEND"):"cpu");
    setenv("RECOMP_VBLANK","1",0);
    setenv("RECOMP_DEBUG","ohci=1",0);
    setenv("RECOMP_TITLE_KEVENTS","1",0);
    recomp_env_init(); recomp_env_flush_notes();
    kfc_nx_controls_init();
    kfc_nx_profile_init();
    xbox_log_thread_role("process-main",0);
    xbox_HostWindowSetTitle("Kung Fu Chaos - CPU diagnostic");
    int result=xbox_HostWindowMain(game_main);
    kfc_nx_clock_shutdown();
    kfc_nx_show_error();
    return result;
}
