/* libnx audout sink for the existing APU frame thread. Each EP period
 * occupies one page-backed slot until Horizon returns that buffer. */
#include "apu_audout_nx.h"
#include "apu_xaudio2.h"

#include <stdio.h>
#include <string.h>
#include <switch.h>

#define NX_AUDIO_RATE 48000
#define NX_AUDIO_CHANNELS 2
#define NX_AUDIO_PERIOD 256
#define NX_AUDIO_SLOTS (XA2_BUF_SAMPLES_DEFAULT * XA2_NUM_BUFS_DEFAULT / NX_AUDIO_PERIOD)
#define NX_AUDIO_PAGE 0x1000
#define NX_AUDIO_BYTES (NX_AUDIO_PERIOD * NX_AUDIO_CHANNELS * sizeof(int16_t))
#define NX_AUDIO_FULL ((1u << NX_AUDIO_SLOTS) - 1)
#define NX_AUDIO_POLL_NS 4000000ull
#define NX_AUDIO_STALL_NS 200000000ull

_Static_assert(NX_AUDIO_SLOTS > 0 && NX_AUDIO_SLOTS < 32, "audio slot mask");
_Static_assert(NX_AUDIO_BYTES <= NX_AUDIO_PAGE, "audio period must fit a page");
_Static_assert(NX_AUDIO_SLOTS * NX_AUDIO_PERIOD ==
               XA2_BUF_SAMPLES_DEFAULT * XA2_NUM_BUFS_DEFAULT, "audio pacing mark");

static _Alignas(NX_AUDIO_PAGE) unsigned char s_pcm[NX_AUDIO_SLOTS][NX_AUDIO_PAGE];
static AudioOutBuffer s_buffers[NX_AUDIO_SLOTS];
static unsigned s_pending;
static uint64_t s_played;
static uint64_t s_last_poll;
static uint64_t s_last_release;
static bool s_open;
static bool s_nonzero;
static bool s_append_error;
static bool s_release_error;
static bool s_stalled;
static bool s_restart_attempted;

int nx_audio_init(void)
{
    Result rc = audoutInitialize();
    if (R_FAILED(rc)) {
        fprintf(stderr, "[KFC-AUDIO] audout initialize failed: 0x%08X\n", rc);
        return 0;
    }

    if (audoutGetSampleRate() != NX_AUDIO_RATE ||
        audoutGetChannelCount() != NX_AUDIO_CHANNELS ||
        audoutGetPcmFormat() != PcmFormat_Int16) {
        fprintf(stderr, "[KFC-AUDIO] audout format unsupported: %u Hz, %u channels, format %u\n",
                audoutGetSampleRate(), audoutGetChannelCount(), (unsigned)audoutGetPcmFormat());
        audoutExit();
        return 0;
    }
    rc = audoutStartAudioOut();
    if (R_FAILED(rc)) {
        fprintf(stderr, "[KFC-AUDIO] audout start failed: 0x%08X\n", rc);
        audoutExit();
        return 0;
    }

    for (unsigned i = 0; i < NX_AUDIO_SLOTS; ++i) {
        s_buffers[i] = (AudioOutBuffer){
            .buffer = s_pcm[i],
            .buffer_size = NX_AUDIO_PAGE,
            .data_size = NX_AUDIO_BYTES,
        };
    }
    s_pending = 0;
    s_played = 0;
    s_last_poll = 0;
    s_last_release = 0;
    s_nonzero = s_append_error = s_release_error = false;
    s_stalled = s_restart_attempted = false;
    s_open = true;
    fprintf(stderr, "[KFC-AUDIO] audout started: %u Hz stereo, %u x %u frames, focus %u\n",
            NX_AUDIO_RATE, NX_AUDIO_SLOTS, NX_AUDIO_PERIOD, (unsigned)appletGetFocusState());
    return 1;
}

void nx_audio_shutdown(void)
{
    if (!s_open)
        return;
    Result rc = audoutStopAudioOut();
    if (R_FAILED(rc))
        fprintf(stderr, "[KFC-AUDIO] audout stop failed: 0x%08X\n", rc);
    audoutExit();
    s_pending = 0;
    s_open = false;
}

int nx_audio_submit(const int16_t *samples, int frames)
{
    unsigned available = NX_AUDIO_FULL & ~s_pending;
    if (!s_open || frames != NX_AUDIO_PERIOD || !available)
        return 0;

    unsigned slot = (unsigned)__builtin_ctz(available);
    AudioOutBuffer *buffer = &s_buffers[slot];
    memcpy(buffer->buffer, samples, NX_AUDIO_BYTES);
    armDCacheFlush(buffer->buffer, NX_AUDIO_BYTES);
    Result rc = audoutAppendAudioOutBuffer(buffer);
    if (R_FAILED(rc)) {
        if (!s_append_error) {
            s_append_error = true;
            fprintf(stderr, "[KFC-AUDIO] audout append failed: 0x%08X, focus %u\n",
                    rc, (unsigned)appletGetFocusState());
        }
        return 0;
    }
    if (!s_pending)
        s_last_release = armGetSystemTick();
    s_pending |= 1u << slot;

    if (!s_nonzero) {
        for (int i = 0; i < frames * NX_AUDIO_CHANNELS; ++i) {
            if (samples[i] != 0) {
                s_nonzero = true;
                fprintf(stderr, "[KFC-AUDIO] first nonzero PCM queued\n");
                break;
            }
        }
    }
    return 1;
}

unsigned nx_audio_queued(void)
{
    uint64_t now = armGetSystemTick();
    if (s_pending && now - s_last_poll >= armNsToTicks(NX_AUDIO_POLL_NS)) {
        s_last_poll = now;
        for (unsigned i = 0; s_pending && i < NX_AUDIO_SLOTS; ++i) {
            AudioOutBuffer *released = NULL;
            u32 count = 0;
            Result rc = audoutGetReleasedAudioOutBuffer(&released, &count);
            if (R_FAILED(rc)) {
                if (!s_release_error) {
                    s_release_error = true;
                    fprintf(stderr, "[KFC-AUDIO] audout release query failed: 0x%08X, focus %u\n",
                            rc, (unsigned)appletGetFocusState());
                }
                break;
            }
            if (!count)
                break;
            unsigned slot = 0;
            while (slot < NX_AUDIO_SLOTS && released != &s_buffers[slot])
                ++slot;
            if (slot == NX_AUDIO_SLOTS || !(s_pending & (1u << slot))) {
                if (!s_release_error) {
                    s_release_error = true;
                    fprintf(stderr, "[KFC-AUDIO] audout returned an unknown or already released buffer\n");
                }
                break;
            }
            s_pending &= ~(1u << slot);
            if (!s_played || s_stalled)
                fprintf(stderr, "[KFC-AUDIO] audout %s, focus %u\n",
                        s_stalled ? "resumed buffer releases" : "released its first buffer",
                        (unsigned)appletGetFocusState());
            s_played += NX_AUDIO_PERIOD;
            s_last_release = now;
            s_stalled = false;
        }
        if (s_pending == NX_AUDIO_FULL && !s_stalled &&
            now - s_last_release >= armNsToTicks(NX_AUDIO_STALL_NS)) {
            AudioOutState state = AudioOutState_Stopped;
            Result rc = audoutGetAudioOutState(&state);
            AppletFocusState focus = appletGetFocusState();
            s_stalled = true;
            fprintf(stderr, "[KFC-AUDIO] audout queue stopped draining: %u frames, state %u (rc 0x%08X), focus %u\n",
                    NX_AUDIO_SLOTS * NX_AUDIO_PERIOD, (unsigned)state, rc, (unsigned)focus);
            if (R_SUCCEEDED(rc) && state == AudioOutState_Stopped &&
                focus == AppletFocusState_InFocus && !s_restart_attempted) {
                s_restart_attempted = true;
                rc = audoutStartAudioOut();
                fprintf(stderr, "[KFC-AUDIO] audout restart result: 0x%08X\n", rc);
            }
        }
    }
    return (unsigned)__builtin_popcount(s_pending) * NX_AUDIO_PERIOD;
}

uint64_t nx_audio_played(void)
{
    return s_played;
}
