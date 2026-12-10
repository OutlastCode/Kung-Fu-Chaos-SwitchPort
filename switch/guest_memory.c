/* Both probe and runtime use the same module-code alias implementation. */
#include <switch.h>
#include <string.h>
#include <stdio.h>
#include "guest_memory.h"
#include "../third_party/xboxrecomp-kfc/src/platform/nx_alias.h"
uintptr_t kfc_nx_ram_view(const KfcNxRam *ram,unsigned index)
{
    if(index>=KFC_NX_RAM_VIEWS)return 0;
    uintptr_t offset=index<29?(uintptr_t)index*KFC_NX_RAM_BYTES:index==29?0x80000000ULL:0xF0000000ULL;
    return ram->base+offset;
}
void kfc_nx_ram_close(KfcNxRam *ram)
{
    while(ram->mapped) {
        unsigned index=--ram->mapped;
        kfc_nx_alias_unmap(index>=29?ram->contig_backing:ram->ram_backing,kfc_nx_ram_view(ram,index));
    }
    kfc_nx_alias_release(ram->contig_backing);kfc_nx_alias_release(ram->ram_backing);
    if(ram->reservation) {virtmemLock();virtmemRemoveReservation(ram->reservation);virtmemUnlock();}
    memset(ram,0,sizeof *ram);
}
uint32_t kfc_nx_ram_open(KfcNxRam *ram)
{
    memset(ram,0,sizeof *ram);
    printf("Module alias hints: map-code=%d permission=%d map-view=%d own-handle=%d\n",
        envIsSyscallHinted(0x77),envIsSyscallHinted(0x73),envIsSyscallHinted(0x74),envGetOwnProcessHandle()!=INVALID_HANDLE);
    if(!kfc_nx_alias_available())return MAKERESULT(Module_Libnx,LibnxError_NotFound);
    Result r=kfc_nx_alias_create(KFC_NX_RAM_BYTES,&ram->ram_backing);
    if(R_FAILED(r)) {printf("Failed stage: create low-RAM module backing\n");return r;}
    r=kfc_nx_alias_create(KFC_NX_RAM_BYTES,&ram->contig_backing);
    if(R_FAILED(r)) {printf("Failed stage: create contiguous module backing\n");kfc_nx_ram_close(ram);return r;}
    virtmemLock();ram->base=(uintptr_t)virtmemFindAslr((size_t)1<<32,0x10000);
    ram->reservation=ram->base?virtmemAddReservation((void *)ram->base,(size_t)1<<32):NULL;virtmemUnlock();
    if(!ram->reservation) {kfc_nx_ram_close(ram);return MAKERESULT(Module_Libnx,LibnxError_OutOfMemory);}
    for(unsigned i=0;i<KFC_NX_RAM_VIEWS;i++) {
        r=kfc_nx_alias_map(i>=29?ram->contig_backing:ram->ram_backing,kfc_nx_ram_view(ram,i));
        if(R_FAILED(r)) {printf("Failed stage: map guest view %u\n",i);kfc_nx_ram_close(ram);return r;}
        ram->mapped++;
    }
    return 0;
}
