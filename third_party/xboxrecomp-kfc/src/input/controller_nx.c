/*
 * Switch input and Controller Support applet. The raw HID mappings and
 * HD rumble frequencies follow xboxrecomp's NFSU2 Switch input backend
 * (MIT), vendored in third_party/xboxrecomp-nx-reference.
 * Keep libnx types outside the Win32-compatible Xbox input layer.
 */
#include <switch.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "controller_nx.h"

enum { PLAYERS = 4, SOURCES = PLAYERS + 1 };
enum { HANDHELD }; /* Remaining sources are No1 through No4. */
enum { PAIR_NONE, PAIR_AUTO, PAIR_MANUAL };
enum { CHARACTER_SELECT = 6 };

typedef struct {
    PadState pad;
    u32 style, rumble_style;
    int heavy_chord;
    s32 rumble_count;
    HidVibrationDeviceHandle rumble[2];
} Source;

static const HidNpadIdType ids[SOURCES] = {
    HidNpadIdType_Handheld, HidNpadIdType_No1, HidNpadIdType_No2,
    HidNpadIdType_No3, HidNpadIdType_No4,
};
static const char *const names[SOURCES] = {"handheld", "No1", "No2", "No3", "No4"};
static Source sources[SOURCES];
static int assigned[PLAYERS] = {-1, -1, -1, -1};
static KfcNxPad state[PLAYERS];
static Mutex lock;
static u64 last_poll;
static unsigned connected, live_sources, release_buttons, limit = PLAYERS;
static int enabled, rotate_stick, auto_pair, rumble_enabled;
static int screen_type = -1;
static int request, pairing, chord_held;
static int settings_open;
extern void kfc_nx_clock_request_toggle(void);
int kfc_nx_settings_visible(void)
{
    return __atomic_load_n(&settings_open, __ATOMIC_ACQUIRE);
}

static int option_on(const char *name)
{
    const char *value = getenv(name);
    return !value || strcmp(value, "0") != 0;
}

void kfc_nx_controls_init(void)
{
    const char *backend = getenv("RECOMP_NX_INPUT");
    enabled = !backend || strcmp(backend, "sdl");
    if (!enabled) {
        fputs("[NX-PAD] SDL compatibility input selected\n", stderr);
        return;
    }
    const char *value = getenv("RECOMP_USB_PADS");
    char *end;
    long n = value ? strtol(value, &end, 10) : 0;
    if (value && *value && !*end && n >= 1 && n <= PLAYERS)
        limit = (unsigned)n;
    rotate_stick = option_on("RECOMP_NX_JOYCON_ROTATE");
    auto_pair = option_on("RECOMP_NX_PAIR_ON_SELECT");
    rumble_enabled = option_on("RECOMP_RUMBLE");
    padConfigureInput(PLAYERS, HidNpadStyleSet_NpadStandard);
    Result hold = hidSetNpadJoyHoldType(HidNpadJoyHoldType_Horizontal);
    if (R_FAILED(hold))
        fprintf(stderr, "[NX-PAD] horizontal Joy-Con setup result %08X\n", hold);
    for (unsigned i = 0; i < SOURCES; i++)
        padInitialize(&sources[i].pad, ids[i]);
    fprintf(stderr, "[NX-PAD] native input, %u player slots, automatic pairing %s\n",
            limit, auto_pair ? "on" : "off");
}

int kfc_nx_controls_enabled(void) { return enabled; }
unsigned kfc_nx_pad_limit(void) { return limit; }

/* Keep connected players in their assigned slots. New controllers can fill
 * vacant slots and an explicit Grip/Order change rebuilds them in OS order. */
static void assign_sources(unsigned live)
{
    unsigned used = 0;
    for (unsigned port = 0; port < limit; port++)
        if (assigned[port] >= 0)
            used |= 1u << assigned[port];
    for (unsigned i = 0; i < SOURCES; i++) {
        if (!(live & (1u << i)) || (used & (1u << i)))
            continue;
        for (unsigned port = 0; port < limit; port++) {
            int old = assigned[port];
            if (old >= 0 && (live & (1u << old)))
                continue;
            assigned[port] = (int)i;
            break;
        }
    }
}

static u64 sideways(u32 style, u64 buttons, HidAnalogStickState *left,
                    HidAnalogStickState *right)
{
    u64 mapped = 0;
    if (style & HidNpadStyleTag_NpadJoyLeft) {
        if (buttons & HidNpadButton_Down)   mapped |= HidNpadButton_A;
        if (buttons & HidNpadButton_Left)   mapped |= HidNpadButton_B;
        if (buttons & HidNpadButton_Right)  mapped |= HidNpadButton_X;
        if (buttons & HidNpadButton_Up)     mapped |= HidNpadButton_Y;
        if (buttons & HidNpadButton_LeftSL) mapped |= HidNpadButton_ZL;
        if (buttons & HidNpadButton_LeftSR) mapped |= HidNpadButton_ZR;
        if (buttons & HidNpadButton_Minus)  mapped |= HidNpadButton_Plus;
        if (buttons & HidNpadButton_StickL) mapped |= HidNpadButton_StickL;
        if (rotate_stick)
            *left = (HidAnalogStickState){-left->y, left->x};
    } else {
        if (buttons & HidNpadButton_X)       mapped |= HidNpadButton_A;
        if (buttons & HidNpadButton_A)       mapped |= HidNpadButton_B;
        if (buttons & HidNpadButton_Y)       mapped |= HidNpadButton_X;
        if (buttons & HidNpadButton_B)       mapped |= HidNpadButton_Y;
        if (buttons & HidNpadButton_RightSL) mapped |= HidNpadButton_ZL;
        if (buttons & HidNpadButton_RightSR) mapped |= HidNpadButton_ZR;
        if (buttons & HidNpadButton_Plus)    mapped |= HidNpadButton_Plus;
        if (buttons & HidNpadButton_StickR)  mapped |= HidNpadButton_StickL;
        *left = rotate_stick ? (HidAnalogStickState){right->y, -right->x} : *right;
    }
    *right = (HidAnalogStickState){0};
    return mapped;
}

static int16_t axis(s32 value)
{
    return value < -32768 ? -32768 : value > 32767 ? 32767 : (int16_t)value;
}

static KfcNxPad translate(u64 buttons, HidAnalogStickState left, HidAnalogStickState right, int single)
{
    static const u64 digital[] = {
        HidNpadButton_Up, HidNpadButton_Down, HidNpadButton_Left, HidNpadButton_Right,
        HidNpadButton_Plus, HidNpadButton_Minus, HidNpadButton_StickL, HidNpadButton_StickR,
    };
    /* Match the Xbox face positions. sideways() has already put the
     * single Joy-Con into Xbox positional order. */
    static const u64 full_analog[] = {
        HidNpadButton_B, HidNpadButton_A, HidNpadButton_Y, HidNpadButton_X,
        HidNpadButton_R, HidNpadButton_L, HidNpadButton_ZL, HidNpadButton_ZR,
    };
    static const u64 single_analog[] = {
        HidNpadButton_A, HidNpadButton_B, HidNpadButton_X, HidNpadButton_Y,
        HidNpadButton_R, HidNpadButton_L, HidNpadButton_ZL, HidNpadButton_ZR,
    };
    const u64 *analog = single ? single_analog : full_analog;
    KfcNxPad out = {.stick = {axis(left.x), axis(left.y), axis(right.x), axis(right.y)}};
    for (unsigned i = 0; i < 8; i++) {
        if (buttons & digital[i]) out.digital |= 1u << i;
        if (buttons & analog[i]) out.analog[i] = 255;
    }
    return out;
}

/* Called under lock. Share one HID snapshot between Xbox polls and the
 * window thread. The latter can request applets without blocking USB I/O. */
static void update(void)
{
    static int reported[PLAYERS] = {-2, -2, -2, -2};
    static u32 reported_styles[PLAYERS];
    const u64 physical = 0xffffu | HidNpadButton_AnySL | HidNpadButton_AnySR;
    u64 now = armGetSystemTick();
    if (pairing || (last_poll && armTicksToNs(now - last_poll) < 4000000))
        return;
    last_poll = now;
    live_sources = 0;
    for (unsigned i = 0; i < SOURCES; i++) {
        Source *source = &sources[i];
        padUpdate(&source->pad);
        u32 style = padIsConnected(&source->pad) ? padGetStyleSet(&source->pad) : 0;
        if (i == HANDHELD && style && appletGetOperationMode() == AppletOperationMode_Console)
            style = 0;
        if (style != source->style) {
            source->heavy_chord = 0;
            source->rumble_style = 0;
            source->style = style;
        }
        if (style)
            live_sources |= 1u << i;
    }
    release_buttons &= live_sources;
    assign_sources(live_sources);
    connected = 0;
    int chord = 0;
    int screen = __atomic_load_n(&screen_type, __ATOMIC_ACQUIRE);
    /* ROOT_MENU, CULDESAC, CHAIN, PAUSE, CHAR_SELECT, CHAR_SELECT_BIO,
     * SET_CONTROLLER. A sideways Joy-Con uses its stick for menu D-pad. */
    const unsigned menu_screens = (1u << 0) | (1u << 1) | (1u << 4) |
                                  (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8);
    int menu = screen >= 0 && screen < 32 && (menu_screens & (1u << screen));
    for (unsigned port = 0; port < limit; port++) {
        int i = assigned[port];
        u32 style = i >= 0 ? sources[i].style : 0;
        if (reported[port] != i || reported_styles[port] != style) {
            fprintf(stderr, "[NX-PAD] player %u %s style 0x%X\n", port + 1,
                    style ? names[i] : "disconnected", style);
            reported[port] = i;
            reported_styles[port] = style;
        }
        state[port] = (KfcNxPad){0};
        if (!style)
            continue;
        connected |= 1u << port;
        Source *source = &sources[i];
        PadState *pad = &source->pad;
        u64 buttons = padGetButtons(pad);
        if (release_buttons & (1u << i)) {
            source->heavy_chord = 0;
            if (buttons & physical)
                continue;
            release_buttons &= ~(1u << i);
        }
        HidAnalogStickState left = padGetStickPos(pad, 0);
        HidAnalogStickState right = padGetStickPos(pad, 1);
        const u32 full = HidNpadStyleTag_NpadFullKey | HidNpadStyleTag_NpadHandheld |
                         HidNpadStyleTag_NpadJoyDual;
        int single = !(style & full) &&
            (style & (HidNpadStyleTag_NpadJoyLeft | HidNpadStyleTag_NpadJoyRight));
        if (single) {
            buttons = sideways(style, buttons, &left, &right);
            if (menu) {
                if (left.x > 16000) buttons |= HidNpadButton_Right;
                if (left.x < -16000) buttons |= HidNpadButton_Left;
                if (left.y > 16000) buttons |= HidNpadButton_Up;
                if (left.y < -16000) buttons |= HidNpadButton_Down;
            }
        }
        /* Player one owns the port overlay. Fence every consumed press until
         * physical release, just as for the native controller applet. */
        const u64 settings_chord = HidNpadButton_ZL | HidNpadButton_ZR | HidNpadButton_Plus;
        if (!port && (buttons & settings_chord) == settings_chord) {
            __atomic_store_n(&settings_open, !kfc_nx_settings_visible(), __ATOMIC_RELEASE);
            release_buttons |= 1u << i;
            source->heavy_chord = 0;
            continue;
        }
        if (!port && kfc_nx_settings_visible()) {
            if (buttons & (HidNpadButton_A | HidNpadButton_B)) {
                if (buttons & HidNpadButton_B)
                    __atomic_store_n(&settings_open, 0, __ATOMIC_RELEASE);
                else
                    kfc_nx_clock_request_toggle();
                release_buttons |= 1u << i;
            }
            continue;
        }
        const u64 pair_chord = HidNpadButton_Plus | HidNpadButton_StickL;
        if (screen == CHARACTER_SELECT && limit > 1 && (buttons & pair_chord) == pair_chord) {
            chord = 1;
            buttons &= ~pair_chord;
        }
        if (single) {
            const u64 face_chord = HidNpadButton_A | HidNpadButton_B;
            u64 face = buttons & face_chord;
            if (!face)
                source->heavy_chord = 0;
            if (face == face_chord) {
                source->heavy_chord = 1;
                buttons |= HidNpadButton_L; /* Xbox White: Heavy Attack */
            }
            /* Releasing one chord button must not create a new jump or grab. */
            if (source->heavy_chord)
                buttons &= ~face_chord;
            if (buttons & HidNpadButton_StickL) {
                buttons &= ~HidNpadButton_StickL;
                buttons |= HidNpadButton_R; /* Xbox Black: Spin/Running Attack */
            }
        }
        state[port] = translate(buttons, left, right, single);
    }
    if (chord && !chord_held)
        __atomic_store_n(&request, PAIR_MANUAL, __ATOMIC_RELEASE);
    chord_held = chord;
}

unsigned kfc_nx_pad_connections(void)
{
    mutexLock(&lock);
    update();
    unsigned result = connected;
    mutexUnlock(&lock);
    return result;
}

int kfc_nx_pad_read(unsigned port, KfcNxPad *out)
{
    if (port >= limit)
        return 0;
    mutexLock(&lock);
    update();
    int active = (connected & (1u << port)) != 0;
    if (active)
        *out = pairing ? (KfcNxPad){0} : state[port];
    mutexUnlock(&lock);
    return active;
}

int kfc_nx_pad_rumble(unsigned port, uint16_t left, uint16_t right)
{
    if (port >= limit)
        return 0;
    mutexLock(&lock);
    update();
    int active = (connected & (1u << port)) != 0;
    if (active && rumble_enabled && !pairing) {
        int i = assigned[port];
        Source *source = &sources[i];
        u32 style = source->style;
        if (style != source->rumble_style) {
            const u32 full = HidNpadStyleTag_NpadFullKey | HidNpadStyleTag_NpadHandheld |
                             HidNpadStyleTag_NpadJoyDual;
            u32 kind = style & full;
            if (!kind)
                kind = style & (HidNpadStyleTag_NpadJoyLeft | HidNpadStyleTag_NpadJoyRight);
            if (kind)
                kind &= 0u - kind;
            s32 count = (kind & full) ? 2 : 1;
            source->rumble_style = style;
            source->rumble_count = kind && R_SUCCEEDED(hidInitializeVibrationDevices(
                source->rumble, count, ids[i], (HidNpadStyleTag)kind)) ? count : 0;
        }
        const HidVibrationValue value = {
            .amp_low = (float)left / 65535.0f, .freq_low = 160.0f,
            .amp_high = (float)right / 65535.0f, .freq_high = 320.0f,
        };
        if (source->rumble_count) {
            HidVibrationValue values[2] = {value, value};
            hidSendVibrationValues(source->rumble, values, source->rumble_count);
        }
    }
    mutexUnlock(&lock);
    return active;
}

void kfc_nx_controller_screen(unsigned type)
{
    if (!enabled)
        return;
    int previous = __atomic_exchange_n(&screen_type, (int)type, __ATOMIC_ACQ_REL);
    if (type != CHARACTER_SELECT)
        __atomic_store_n(&request, PAIR_NONE, __ATOMIC_RELEASE);
    else if (previous != CHARACTER_SELECT && auto_pair && limit > 1) {
        int empty = PAIR_NONE;
        __atomic_compare_exchange_n(&request, &empty, PAIR_AUTO, 0,
                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    }
}

/* Only the process/window thread invokes the system applet. Keep the
 * existing virtual devices present and suppress their reports while open. */
void kfc_nx_pairing_poll(void)
{
    if (!enabled || limit < 2 ||
        __atomic_load_n(&screen_type, __ATOMIC_ACQUIRE) != CHARACTER_SELECT ||
        appletGetFocusState() != AppletFocusState_InFocus)
        return;
    mutexLock(&lock);
    update();
    int reason = __atomic_exchange_n(&request, PAIR_NONE, __ATOMIC_ACQ_REL);
    if (!reason || __atomic_load_n(&screen_type, __ATOMIC_ACQUIRE) != CHARACTER_SELECT ||
        (reason == PAIR_AUTO && __builtin_popcount(connected) >= 2)) {
        mutexUnlock(&lock);
        return;
    }
    int attached = (live_sources & (1u << HANDHELD)) != 0;
    pairing = 1;
    mutexUnlock(&lock);

    HidLaControllerSupportArg arg;
    HidLaControllerSupportResultInfo result = {0};
    hidLaCreateControllerSupportArg(&arg);
    /* WOTW-NX's handheld plan configures the external controllers in the
     * applet and keeps the attached pad as a separate game input. */
    arg.hdr.player_count_min = attached ? 0 : 1;
    arg.hdr.player_count_max = (s8)(limit - attached);
    arg.hdr.enable_single_mode = 0;
    fprintf(stderr, "[NX-PAD] opening Controller Support (%s), handheld %d, external range %d-%d\n",
            reason == PAIR_AUTO ? "character select" : "controller shortcut",
            attached, arg.hdr.player_count_min, arg.hdr.player_count_max);
    Result rc = hidLaShowControllerSupportForSystem(&result, &arg, false);
    fprintf(stderr, "[NX-PAD] Controller Support result %08X, players %d, selected %u\n",
            rc, result.player_count, result.selected_id);

    mutexLock(&lock);
    if (R_SUCCEEDED(rc))
        for (unsigned port = 0; port < PLAYERS; port++)
            assigned[port] = -1;
    release_buttons = (1u << SOURCES) - 1;
    last_poll = 0;
    pairing = 0;
    update();
    mutexUnlock(&lock);
}
