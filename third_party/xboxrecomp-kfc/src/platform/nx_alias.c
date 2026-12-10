/* Adapted from itouchdennis/scda-nx src/port/switch_memory.cpp, pinned in
 * docs/upstream-lock.json. MIT, copyright (c) 2026 TGP482, Joshhhuaaa;
 * see LICENSES/SCDA-MIT.txt. Use module-code aliases, NOT CodeMemory owner
 * views: Horizon rejects the latter as MapProcessMemory sources (0xD401).
 */
#include <switch.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include "nx_alias.h"
struct KfcNxAlias {
    void *heap,*code;
    size_t length;
    Handle process;
    unsigned references;
};
int kfc_nx_alias_available(void)
{
    return envGetOwnProcessHandle()!=INVALID_HANDLE && envIsSyscallHinted(0x77)
        && envIsSyscallHinted(0x78) && envIsSyscallHinted(0x73)
        && envIsSyscallHinted(0x74) && envIsSyscallHinted(0x75);
}
static void alias_error(const char *stage,Result result,size_t length)
{
    fprintf(stderr,"[NX-ALIAS] %s failed: 0x%08X (module %u description %u), %zu bytes\n",
        stage,result,R_MODULE(result),R_DESCRIPTION(result),length);
}
uint32_t kfc_nx_alias_create(size_t length,KfcNxAlias **out)
{
    *out=NULL;
    if(!length || (length&0xFFF))return KERNELRESULT(InvalidSize);
    if(!kfc_nx_alias_available())return MAKERESULT(Module_Libnx,LibnxError_NotFound);
    KfcNxAlias *b=calloc(1,sizeof *b);
    if(!b)return MAKERESULT(Module_Libnx,LibnxError_OutOfMemory);
    b->length=length;b->process=envGetOwnProcessHandle();b->references=1;
    b->heap=aligned_alloc(0x1000,length);
    if(!b->heap) {free(b);return MAKERESULT(Module_Libnx,LibnxError_OutOfMemory);}
    memset(b->heap,0,length);
    virtmemLock();
    b->code=virtmemFindCodeMemory(length,0x1000);
    Result r=b->code?svcMapProcessCodeMemory(b->process,(u64)b->code,(u64)b->heap,length)
                    :MAKERESULT(Module_Libnx,LibnxError_OutOfMemory);
    virtmemUnlock();
    if(R_FAILED(r)) {alias_error("MapProcessCodeMemory",r,length);free(b->heap);free(b);return r;}
    r=svcSetProcessMemoryPermission(b->process,(u64)b->code,length,Perm_Rw);
    if(R_FAILED(r)) {
        alias_error("SetProcessMemoryPermission",r,length);
        Result undo=svcUnmapProcessCodeMemory(b->process,(u64)b->code,(u64)b->heap,length);
        if(R_SUCCEEDED(undo))free(b->heap);else alias_error("rollback UnmapProcessCodeMemory (backing retained)",undo,length);
        free(b);return r;
    }
    fprintf(stderr,"[NX-ALIAS] module backing ready: %zu bytes at %p\n",length,b->code);
    *out=b;return 0;
}
uint32_t kfc_nx_alias_map(KfcNxAlias *b,uintptr_t address)
{
    if(!b || !address || (address&0xFFF))return KERNELRESULT(InvalidAddress);
    Result r=svcMapProcessMemory((void *)address,b->process,(u64)b->code,b->length);
    if(R_SUCCEEDED(r))__atomic_add_fetch(&b->references,1,__ATOMIC_RELAXED);
    else alias_error("MapProcessMemory",r,b->length);
    return r;
}
uint32_t kfc_nx_alias_unmap(KfcNxAlias *b,uintptr_t address)
{
    if(!b)return KERNELRESULT(InvalidHandle);
    Result r=svcUnmapProcessMemory((void *)address,b->process,(u64)b->code,b->length);
    if(R_SUCCEEDED(r))kfc_nx_alias_release(b);
    else alias_error("UnmapProcessMemory (backing retained)",r,b->length);
    return r;
}
void kfc_nx_alias_release(KfcNxAlias *b)
{
    if(!b || __atomic_sub_fetch(&b->references,1,__ATOMIC_ACQ_REL))return;
    Result r=svcUnmapProcessCodeMemory(b->process,(u64)b->code,(u64)b->heap,b->length);
    if(R_SUCCEEDED(r))free(b->heap);
    else alias_error("UnmapProcessCodeMemory (backing retained)",r,b->length);
    free(b);
}
