/*
 * kfc_runtime_glue.c -- Bridges xboxrecomp's static-recomp entry points
 * (recomp_dispatch_init, xbe_entry_point, recomp_lookup) to the dynamic
 * game-code-free CPU backend (kfc_cpu).
 *
 * Used ONLY when building with -DKFC_PUBLIC_NRO=ON.
 */
#include "kfc_cpu.h"

#include <stdint.h>

typedef void (*recomp_func_t)(void);

int recomp_dispatch_init(void)
{
    return kfc_cpu_init();
}

void xbe_entry_point(void)
{
    kfc_cpu_run_entry();
}

recomp_func_t recomp_lookup(uint32_t xbox_va)
{
    return (recomp_func_t)kfc_cpu_lookup(xbox_va);
}
