#ifndef KFC_NX_GUEST_TLS_H
#define KFC_NX_GUEST_TLS_H

#include <stdint.h>

#if defined(KFC_NX_FAST_GUEST_TLS)
/* devkitA64 uses -mtp=soft with libnx. The TLS base is constant for a
 * host thread, but GCC's implicit lookup is a call that can recur after
 * other calls or guest writes. Make the base reusable while keeping the
 * register values in their original TLS slots. The linker applies the
 * same local-exec relocations as the compiler's ordinary TLS references. */
extern void *kfc_nx_guest_tls_base(void) __asm__("__aarch64_read_tp")
    __attribute__((const));

#define KFC_NX_TLS_ADDRESS(reg) \
    static inline __attribute__((always_inline)) uint32_t *kfc_nx_tls_##reg(void) \
    { \
        uint32_t *address; \
        void *base = kfc_nx_guest_tls_base(); \
        __asm__("add %0, %1, #:tprel_hi12:g_" #reg "\n\t" \
                "add %0, %0, #:tprel_lo12_nc:g_" #reg \
                : "=&r"(address) : "r"(base)); \
        return address; \
    }
KFC_NX_TLS_ADDRESS(eax)
KFC_NX_TLS_ADDRESS(ecx)
KFC_NX_TLS_ADDRESS(edx)
KFC_NX_TLS_ADDRESS(esp)
KFC_NX_TLS_ADDRESS(ebx)
KFC_NX_TLS_ADDRESS(esi)
KFC_NX_TLS_ADDRESS(edi)
#undef KFC_NX_TLS_ADDRESS

/* Included after the generated register declarations. Runtime C and
 * generated helper definitions retain their original TLS access. */
#ifdef RECOMP_GENERATED_CODE
#define g_eax (*kfc_nx_tls_eax())
#define g_ecx (*kfc_nx_tls_ecx())
#define g_edx (*kfc_nx_tls_edx())
#define g_esp (*kfc_nx_tls_esp())
#define g_ebx (*kfc_nx_tls_ebx())
#define g_esi (*kfc_nx_tls_esi())
#define g_edi (*kfc_nx_tls_edi())
#endif
#endif
#endif
