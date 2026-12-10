#ifndef KFC_CONTROLLER_NX_H
#define KFC_CONTROLLER_NX_H

#include <stdint.h>

typedef struct {
    uint16_t digital;
    uint8_t analog[8]; /* Xbox A, B, X, Y, Black, White, LT, RT */
    int16_t stick[4];  /* LX, LY, RX, RY, positive Y up */
} KfcNxPad;

void kfc_nx_controls_init(void);
int kfc_nx_controls_enabled(void);
unsigned kfc_nx_pad_limit(void);
unsigned kfc_nx_pad_connections(void);
int kfc_nx_pad_read(unsigned port, KfcNxPad *out);
int kfc_nx_pad_rumble(unsigned port, uint16_t left, uint16_t right);
void kfc_nx_controller_screen(unsigned type);
void kfc_nx_pairing_poll(void);

#endif
