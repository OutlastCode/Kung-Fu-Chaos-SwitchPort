#include <switch.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { STOCK_CPU_HZ = 1020000000, BOOST_CPU_HZ = 1785000000 };
static ClkrstSession s_cpu;
static AppletHookCookie s_hook;
static bool s_clock_open, s_boost, s_exiting, s_focus_notify;
static bool s_hooked;
static int s_toggle_requested;
static unsigned s_display_status;
enum { UI_BOOST = 1u << 16, UI_AVAILABLE = 1u << 17, UI_ERROR = 1u << 18 };
static u32 s_restore_hz;

void kfc_nx_clock_request_toggle(void)
{
    __atomic_store_n(&s_toggle_requested, 1, __ATOMIC_RELEASE);
}

unsigned kfc_nx_clock_status(void)
{
    return __atomic_load_n(&s_display_status, __ATOMIC_ACQUIRE);
}

static void publish_rate(u32 hz, bool error)
{
    unsigned value = hz / 1000000u | (s_boost ? UI_BOOST : 0) |
                     (s_clock_open ? UI_AVAILABLE : 0) | (error ? UI_ERROR : 0);
    __atomic_store_n(&s_display_status, value, __ATOMIC_RELEASE);
}
static u64 s_last_sample;

static void log_rate(ClkrstSession *clock, const char *name)
{
    u32 hz;
    Result r = clkrstGetClockRate(clock, &hz);
    if (R_FAILED(r))
        printf("[CLOCK] %s read unavailable: %08lX\n", name, (unsigned long)r);
    else if (clock == &s_cpu) {
        unsigned target = s_boost ? BOOST_CPU_HZ : STOCK_CPU_HZ;
        publish_rate(hz, false);
        printf("[CLOCK] CPU %u Hz; %uMHz measurement target %s\n",
               (unsigned)hz, target / 1000000u, hz == target ? "matched" : "NOT matched");
    } else
        printf("[CLOCK] %s %u Hz at startup\n", name, (unsigned)hz);
}

static void log_startup_rate(PcvModuleId module, const char *name)
{
    ClkrstSession clock;
    Result r = clkrstOpenSession(&clock, module, 3);
    if (R_FAILED(r)) {
        printf("[CLOCK] %s session unavailable: %08lX\n", name, (unsigned long)r);
        return;
    }
    log_rate(&clock, name);
    clkrstCloseSession(&clock);
}

static bool update_boost(bool active)
{
    if (!active && !s_restore_hz)
        return true;

    u32 hz;
    Result r = clkrstGetClockRate(&s_cpu, &hz);
    if (R_FAILED(r)) {
        printf("[CLOCK] CPU read for boost unavailable: %08lX\n", (unsigned long)r);
        return false;
    }
    if (active && hz >= BOOST_CPU_HZ) {
        publish_rate(hz, false);
        return true;
    }
    if (!active && hz != BOOST_CPU_HZ) {
        s_restore_hz = 0;
        publish_rate(hz, false);
        return true;
    }

    u32 requested = active ? BOOST_CPU_HZ : s_restore_hz;
    r = clkrstSetClockRate(&s_cpu, requested);
    if (R_FAILED(r)) {
        printf("[CLOCK] CPU %s request for %u Hz failed: %08lX\n",
               active ? "boost" : "restore", (unsigned)requested, (unsigned long)r);
        publish_rate(hz, true);
        return false;
    }
    s_restore_hz = active ? (s_restore_hz ? s_restore_hz : hz) : 0;
    r = clkrstGetClockRate(&s_cpu, &hz);
    if (R_FAILED(r))
        printf("[CLOCK] CPU %s requested %u Hz; readback unavailable: %08lX\n",
               active ? "boost" : "restore", (unsigned)requested, (unsigned long)r);
    else
        printf("[CLOCK] CPU %s requested %u Hz; actual %u Hz\n",
               active ? "boost" : "restore", (unsigned)requested, (unsigned)hz);
    publish_rate(R_SUCCEEDED(r) ? hz : 0, R_FAILED(r) || hz != requested);
    /* The write succeeded. Retain ownership for a later restore even if
     * the separate readback failed or the system selected another rate. */
    return true;
}

/* SDL pumps applet messages on the process thread, which also owns the session. */
static void clock_applet_event(AppletHookType event, void *param)
{
    (void)param;
    if (event == AppletHookType_OnExitRequest) {
        s_exiting = true;
        update_boost(false);
    } else if (!s_exiting && s_boost &&
               (event == AppletHookType_OnFocusState || event == AppletHookType_OnResume))
        update_boost(appletGetFocusState() == AppletFocusState_InFocus);
}

static void enable_notifications(void)
{
    if (s_hooked)
        return;
    s_hooked = true;
    appletHook(&s_hook, clock_applet_event, NULL);
    if (appletGetAppletType() == AppletType_Application) {
        Result r = appletSetFocusHandlingMode(AppletFocusHandlingMode_SuspendHomeSleepNotify);
        s_focus_notify = R_SUCCEEDED(r);
        if (!s_focus_notify)
            printf("[CLOCK] Background notifications unavailable: %08lX\n", (unsigned long)r);
    }
}

void kfc_nx_clock_init(void)
{
    const char *setting = getenv("RECOMP_NX_CPU_BOOST");
    s_boost = setting && strcmp(setting, "1") == 0;
    s_exiting = false;
    publish_rate(0, false);
    printf("[CLOCK] Game CPU boost %s\n", s_boost ? "requested (1785 MHz)" : "off");

    Result r = clkrstInitialize();
    if (R_FAILED(r)) {
        printf("[CLOCK] Clock service unavailable: %08lX\n", (unsigned long)r);
        return;
    }
    r = clkrstOpenSession(&s_cpu, PcvModuleId_CpuBus, 3);
    if (R_FAILED(r)) {
        printf("[CLOCK] CPU session unavailable: %08lX\n", (unsigned long)r);
    } else {
        s_clock_open = true;
        if (s_boost) {
            enable_notifications();
            if (appletGetFocusState() == AppletFocusState_InFocus)
                update_boost(true);
        }
        log_rate(&s_cpu, "CPU");
        s_last_sample = armGetSystemTick();
    }
    log_startup_rate(PcvModuleId_GPU, "GPU");
    log_startup_rate(PcvModuleId_EMC, "EMC");
    if (!s_clock_open)
        clkrstExit();
}

void kfc_nx_clock_poll(void)
{
    if (!s_clock_open || s_exiting)
        return;
    if (__atomic_exchange_n(&s_toggle_requested, 0, __ATOMIC_ACQ_REL) &&
        appletGetFocusState() == AppletFocusState_InFocus) {
        bool previous = s_boost;
        s_boost = !s_boost;
        if (s_boost)
            enable_notifications();
        if (!update_boost(s_boost)) {
            s_boost = previous;
            u32 hz = 0;
            clkrstGetClockRate(&s_cpu, &hz);
            publish_rate(hz, true);
        } else {
            log_rate(&s_cpu, "CPU");
            printf("[CLOCK] In-game CPU boost %s\n", s_boost ? "on" : "off");
        }
        s_last_sample = armGetSystemTick();
    }
    u64 now = armGetSystemTick();
    if (armTicksToNs(now - s_last_sample) < 5000000000ull)
        return;
    s_last_sample = now;
    log_rate(&s_cpu, "CPU");
}

void kfc_nx_clock_shutdown(void)
{
    if (!s_clock_open)
        return;
    if (s_hooked) {
        s_hooked = false;
        appletUnhook(&s_hook);
        update_boost(false);
        if (s_focus_notify) {
            appletSetFocusHandlingMode(AppletFocusHandlingMode_SuspendHomeSleep);
            s_focus_notify = false;
        }
    }
    clkrstCloseSession(&s_cpu);
    clkrstExit();
    s_clock_open = false;
    s_restore_hz = 0;
}
