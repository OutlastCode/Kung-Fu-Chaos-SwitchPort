#ifndef KFC_FRAME_LOG_H
#define KFC_FRAME_LOG_H

#include <stdarg.h>
#include <stdio.h>

typedef struct KfcFrameLog {
    size_t length;
    char data[8192];
    int truncated;
} KfcFrameLog;

/* Retain complete records if a diagnostic configuration exceeds the buffer. */
static inline __attribute__((format(printf, 2, 3)))
void kfc_frame_log_printf(KfcFrameLog *log, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    if (!log) {
        vfprintf(stderr, format, args);
    } else if (!log->truncated) {
        size_t room = sizeof log->data - log->length;
        int n = vsnprintf(log->data + log->length, room, format, args);
        if (n >= 0 && (size_t)n < room)
            log->length += (size_t)n;
        else
            log->truncated = 1;
    }
    va_end(args);
}

#endif
