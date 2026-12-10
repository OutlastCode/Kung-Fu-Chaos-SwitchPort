/* Direct device access for Horizon. Arguments evaluated exactly once. */
#ifndef KFC_NX_MMIO_ACCESS_H
#define KFC_NX_MMIO_ACCESS_H
#define KFC_MMIO_READER(bits,type) \
static inline type kfc_nx_read##bits(uint32_t address) { \
    return address>=0xFD000000u?(type)xbox_MmioRead(address,sizeof(type)):MEM##bits(address); }
KFC_MMIO_READER(8,uint8_t)
KFC_MMIO_READER(16,uint16_t)
KFC_MMIO_READER(32,uint32_t)
#undef KFC_MMIO_READER
#define MMIO_RD8(a) kfc_nx_read8((uint32_t)(a))
#define MMIO_RD16(a) kfc_nx_read16((uint32_t)(a))
#define MMIO_RD32(a) kfc_nx_read32((uint32_t)(a))
#define MMIO_WR8(a,v) do { uint32_t kfc_a=(uint32_t)(a); uint8_t kfc_v=(uint8_t)(v); if(kfc_a>=0xFD000000u)xbox_MmioWrite(kfc_a,kfc_v,1);else MEM8(kfc_a)=kfc_v; } while(0)
#define MMIO_WR16(a,v) do { uint32_t kfc_a=(uint32_t)(a); uint16_t kfc_v=(uint16_t)(v); if(kfc_a>=0xFD000000u)xbox_MmioWrite(kfc_a,kfc_v,2);else MEM16(kfc_a)=kfc_v; } while(0)
#define MMIO_WR32(a,v) do { uint32_t kfc_a=(uint32_t)(a); uint32_t kfc_v=(uint32_t)(v); if(kfc_a>=0xFD000000u)xbox_MmioWrite(kfc_a,kfc_v,4);else MEM32(kfc_a)=kfc_v; } while(0)
#define XBOX_DEV_PTR(a) XBOX_PTR(a)
#define DEV_MEMF(a) MEMF(a)
#define DEV_MEMD(a) MEMD(a)
#define DEV_SMEM64(a) SMEM64(a)
#endif
