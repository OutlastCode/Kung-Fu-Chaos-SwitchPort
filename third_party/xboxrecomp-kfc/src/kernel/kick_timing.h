#ifndef KFC_KICK_TIMING_H
#define KFC_KICK_TIMING_H

#include <stdint.h>
#include <string.h>

typedef enum {
    KICK_PHASE_UNKNOWN,
    KICK_PHASE_PENDING,
    KICK_PHASE_EXECUTING,
    KICK_PHASE_FLIP_HOLD,
    KICK_PHASE_POST_SCAN,
    KICK_PHASE_READY,
    KICK_PHASE_COUNT
} KickPhase;

typedef struct {
    uint32_t started, measured, untracked, replaced, cancelled, mismatched;
    uint64_t total_ns, max_ns, phase_ns[KICK_PHASE_COUNT];
} KickTimingWindow;

typedef struct {
    KickTimingWindow window;
    KickPhase gate, phase;
    uint32_t ready_put, kick_put;
    int active;
    uint64_t start_ns, phase_start_ns, phase_ns[KICK_PHASE_COUNT];
} KickTiming;

/* The caller serializes events. Only completed, matched kicks contribute time. */
static inline void kick_timing_observe(KickTiming *timing, KickPhase phase,
                                       uint32_t put, uint64_t now)
{
    timing->gate = phase;
    timing->ready_put = put;
    if (!timing->active)
        return;

    if (phase == KICK_PHASE_READY && put != timing->kick_put)
        phase = KICK_PHASE_PENDING;
    if (phase != timing->phase) {
        timing->phase_ns[timing->phase] += now - timing->phase_start_ns;
        timing->phase = phase;
        timing->phase_start_ns = now;
    }
}

static inline void kick_timing_begin(KickTiming *timing, uint32_t put, uint64_t now)
{
    timing->window.started++;
    if (timing->active)
        timing->window.replaced++;
    timing->active = 1;
    timing->kick_put = put;
    timing->start_ns = timing->phase_start_ns = now;
    timing->phase = timing->gate == KICK_PHASE_READY && put != timing->ready_put
                    ? KICK_PHASE_PENDING : timing->gate;
    memset(timing->phase_ns, 0, sizeof timing->phase_ns);
}

static inline void kick_timing_cancel(KickTiming *timing)
{
    if (timing->active) {
        timing->window.cancelled++;
        timing->active = 0;
    }
}

static inline void kick_timing_finish(KickTiming *timing, uint32_t put, uint64_t now)
{
    KickTimingWindow *window = &timing->window;
    if (!timing->active) {
        window->untracked++;
        return;
    }
    timing->active = 0;
    if (put != timing->kick_put) {
        window->mismatched++;
        return;
    }
    uint64_t total = now - timing->start_ns;
    window->measured++;
    window->total_ns += total;
    if (total > window->max_ns)
        window->max_ns = total;
    timing->phase_ns[timing->phase] += now - timing->phase_start_ns;
    for (unsigned i = 0; i < KICK_PHASE_COUNT; i++)
        window->phase_ns[i] += timing->phase_ns[i];
}

static inline KickTimingWindow kick_timing_take_window(KickTiming *timing)
{
    KickTimingWindow window = timing->window;
    timing->window = (KickTimingWindow){0};
    return window;
}

#endif
