/* Module-code-backed aliases on Horizon. Keeps libnx types out of Win32 headers. */
#ifndef KFC_NX_ALIAS_H
#define KFC_NX_ALIAS_H
#include <stdint.h>
#include <stddef.h>
typedef struct KfcNxAlias KfcNxAlias;
int kfc_nx_alias_available(void);
uint32_t kfc_nx_alias_create(size_t length,KfcNxAlias **out);
uint32_t kfc_nx_alias_map(KfcNxAlias *backing,uintptr_t address);
uint32_t kfc_nx_alias_unmap(KfcNxAlias *backing,uintptr_t address);
void kfc_nx_alias_release(KfcNxAlias *backing);
#endif
