#ifndef APU_AUDOUT_NX_H
#define APU_AUDOUT_NX_H

#include <stdint.h>

int nx_audio_init(void);
void nx_audio_shutdown(void);
int nx_audio_submit(const int16_t *samples, int frames);
unsigned nx_audio_queued(void);
uint64_t nx_audio_played(void);

#endif
