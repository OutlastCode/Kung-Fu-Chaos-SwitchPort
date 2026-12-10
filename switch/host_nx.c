/* Keep libnx vocabulary separate from Win32-compatible runtime headers. */
#include <switch.h>
#include "disc_import.h"
#include <EGL/egl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
static char s_error[768];
static int s_have_error;
void kfc_nx_error(const char *msg);
void kfc_nx_clock_init(void);
static void load_environment(const char *path)
{
    FILE *env=fopen(path,"r");
    if(env) {
        char line[2048];
        while(fgets(line,sizeof line,env)) {
            char *key=line;while(isspace((unsigned char)*key))key++;
            if(!*key || *key=='#')continue;
            char *eq=strchr(key,'=');if(!eq)continue;*eq++=0;
            char *end=key+strlen(key);while(end>key && isspace((unsigned char)end[-1]))*--end=0;
            while(isspace((unsigned char)*eq))eq++;
            end=eq+strlen(eq);while(end>eq && isspace((unsigned char)end[-1]))*--end=0;
            if(strncmp(key,"RECOMP_",7)) { fprintf(stderr,"[CONFIG] unsupported key %s\n",key);continue; }
            setenv(key,eq,1);
        }
        fclose(env);
    }
}
#ifndef KFC_NX_VERSION_STR
#define KFC_NX_VERSION_STR "0.5.13"
#endif

int kfc_nx_boot(void)
{
    mkdir("sdmc:/switch/kungfuchaos",0777);
    freopen("sdmc:/switch/kungfuchaos/runtime.log","w",stdout);
    freopen("sdmc:/switch/kungfuchaos/runtime-errors.log","w",stderr);
    setvbuf(stdout,NULL,_IONBF,0); setvbuf(stderr,NULL,_IONBF,0);
    AppletType type=appletGetAppletType();
    printf("[KFC-NX] applet type %u; GPU-capable diagnostic %s\n",(unsigned)type,KFC_NX_VERSION_STR);
    if(type!=AppletType_Application && type!=AppletType_SystemApplication) {
        kfc_nx_error("Title takeover required: hold R while launching a game.");return 0;
    }
    load_environment("sdmc:/switch/kungfuchaos/runtime.env");
#ifdef KFC_NX_GPU_DEFAULT
    load_environment("sdmc:/switch/kungfuchaos/kfc-gpu.env");
#endif
    kfc_nx_clock_init();
    return 1;
}
void kfc_nx_error(const char *msg)
{
    fprintf(stderr,"[FATAL] %s\n",msg);
    /* Keep the reason independently of the shared runtime log or the UI. */
    FILE *error=fopen("sdmc:/switch/kungfuchaos/last-error.txt","w");
    if(error){fprintf(error,"Kung Fu Chaos diagnostic %s\n%s\n",KFC_NX_VERSION_STR,msg);fclose(error);}

    snprintf(s_error,sizeof s_error,"%s",msg);
    __atomic_store_n(&s_have_error,1,__ATOMIC_RELEASE);
}
static void screen_text(PrintConsole *con,const char *text,int *x,int *y)
{
    for(;*text && *y<con->consoleHeight-2;text++) {
        if(*text=='\n' || *x>=con->consoleWidth-2) { *x=2;(*y)++;if(*text=='\n')continue; }
        if(*y>=con->consoleHeight-2)break;
        con->renderer->drawChar(con,(*x)++,*y,(unsigned char)*text);
    }
}
static PrintConsole *import_console;
static bool import_exit_requested;
static bool import_progress(uint64_t done, uint64_t total)
{
    static uint64_t next_refresh;
    uint64_t now = armGetSystemTick();
    if (import_exit_requested) return false;
    if (import_console && now < next_refresh && done != total) return true;
    if (!appletMainLoop()) {
        import_exit_requested = true;
        return false;
    }
    if (!import_console) import_console = consoleInit(NULL);
    if (!import_console) return false;
    next_refresh = now + armGetSystemTickFreq() / 3;
    char message[240];
    if (total)
        snprintf(message, sizeof message,
                 "Kung Fu Chaos - first launch\n\nImporting disc: %3u%%   %4llu / %4llu MiB    ",
                 (unsigned)(100 * done / total), (unsigned long long)(done >> 20),
                 (unsigned long long)(total >> 20));
    else
        snprintf(message, sizeof message, "Kung Fu Chaos - first launch\n\nChecking your disc image...");
    int x=2, y=2;
    screen_text(import_console,message,&x,&y);
    consoleUpdate(import_console);
    return true;
}

const char *kfc_nx_prepare_game_dir(void)
{
    char error[256];
    enum DiscResult result=kfc_prepare_disc("sdmc:/switch/kungfuchaos/game", import_progress, error);
    if (import_console) {
        consoleExit(import_console);
        import_console=NULL;
        /* Restore file logging after releasing libnx's text console. */
        freopen("sdmc:/switch/kungfuchaos/runtime.log","a",stdout);
        freopen("sdmc:/switch/kungfuchaos/runtime-errors.log","a",stderr);
        setvbuf(stdout,NULL,_IONBF,0);
        setvbuf(stderr,NULL,_IONBF,0);
    }
    if (result==DISC_ERROR) {
        if (!import_exit_requested) kfc_nx_error(error);
        return NULL;
    }
    return result==DISC_IMPORTED ? "sdmc:/switch/kungfuchaos/game/imported"
                                 : "sdmc:/switch/kungfuchaos/game";
}

void kfc_nx_show_error(void)
{
    if(!__atomic_load_n(&s_have_error,__ATOMIC_ACQUIRE))return;
    /* Called on process-main AFTER SDL releases the native window. Draw via
     * the renderer so stdout/stderr can remain redirected to persistent logs. */
    PrintConsole *con=consoleInit(NULL);
    if(!con || !con->renderer)return;
    int x=2,y=2;
    char hdr[96];
    snprintf(hdr,sizeof hdr,"Kung Fu Chaos runtime diagnostic %s\n\n",KFC_NX_VERSION_STR);
    screen_text(con,hdr,&x,&y);
    screen_text(con,s_error,&x,&y);
    screen_text(con,"\n\nSee runtime.log and runtime-errors.log.\nPress + to exit.",&x,&y);
    PadState pad;padConfigureInput(1,HidNpadStyleSet_NpadStandard);padInitializeDefault(&pad);
    while(appletMainLoop()) {padUpdate(&pad);if(padGetButtonsDown(&pad)&HidNpadButton_Plus)break;consoleUpdate(con);}
    consoleExit(con);
}

static uint64_t thread_cpu_ns(Handle thread)
{
    u64 ticks = 0;
    InfoType info = hosversionAtLeast(13,0,0) ? InfoType_ThreadTickCount :
                                              InfoType_ThreadTickCountDeprecated;
    Result r = svcGetInfo(&ticks, info, thread, UINT64_MAX);
    return R_SUCCEEDED(r) ? armTicksToNs(ticks) : 0;
}

uint64_t kfc_nx_thread_cpu_ns(void)
{
    return thread_cpu_ns(CUR_THREAD_HANDLE);
}

static Handle s_guest_main;

void kfc_nx_track_guest_main(void)
{
    __atomic_store_n(&s_guest_main, threadGetCurHandle(), __ATOMIC_RELEASE);
}

void kfc_nx_untrack_guest_main(void)
{
    __atomic_store_n(&s_guest_main, INVALID_HANDLE, __ATOMIC_RELEASE);
}

uint64_t kfc_nx_guest_main_cpu_ns(void)
{
    Handle thread = __atomic_load_n(&s_guest_main, __ATOMIC_ACQUIRE);
    return thread == INVALID_HANDLE ? 0 : thread_cpu_ns(thread);
}

uint32_t kfc_nx_last_fs_result(void) { return fsdevGetLastResult(); }

/* Same EGL surface query used by the pinned NFSU2 Switch host. SDL can
 * report requested window size rather than the actual handheld/docked size. */
int kfc_nx_screen_size(int *width,int *height)
{
    EGLDisplay display=eglGetCurrentDisplay();
    EGLSurface surface=eglGetCurrentSurface(EGL_DRAW);
    EGLint w=0,h=0;
    if(display!=EGL_NO_DISPLAY && surface!=EGL_NO_SURFACE &&
       eglQuerySurface(display,surface,EGL_WIDTH,&w) &&
       eglQuerySurface(display,surface,EGL_HEIGHT,&h) && w>0 && h>0) {
        *width=w;*height=h;return 1;
    }
    u32 nw=0,nh=0;
    if(R_SUCCEEDED(nwindowGetDimensions(nwindowGetDefault(),&nw,&nh)) && nw && nh) {
        *width=(int)nw;*height=(int)nh;return 1;
    }
    return 0;
}
