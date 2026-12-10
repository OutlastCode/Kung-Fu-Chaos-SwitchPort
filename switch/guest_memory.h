/* Horizon mapping candidate. No Win32 vocabulary in this public header. */
#ifndef KFC_NX_GUEST_MEMORY_H
#define KFC_NX_GUEST_MEMORY_H
#include <stdint.h>
#include <stddef.h>
#define KFC_NX_RAM_BYTES (64u * 1024u * 1024u)
#define KFC_NX_RAM_VIEWS 31u
/* Base + 28 low mirrors; separate contiguous window shared by high-bit/tiled. */
typedef struct {
    uintptr_t base;
    void *reservation;
    struct KfcNxAlias *ram_backing;
    struct KfcNxAlias *contig_backing;
    uint32_t mapped;
} KfcNxRam;
uint32_t kfc_nx_ram_open(KfcNxRam *ram);
void kfc_nx_ram_close(KfcNxRam *ram);
uintptr_t kfc_nx_ram_view(const KfcNxRam *ram, unsigned index);
#endif
