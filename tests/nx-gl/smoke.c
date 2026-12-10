/* Reuse the KFC backend's existing synthetic scenes, without changing goldens. */
#define KFC_GL_SMOKE 1
#define main inherited_smoke_main
#include "../../third_party/xboxrecomp-kfc/tests/nv2a_backend_smoke/smoke.c"
#undef main
#include <SDL.h>
#include "kernel.h"
#include "../../third_party/xboxrecomp-kfc/src/nv2a_gl/nv2a_gl.h"
static uint32_t cpu[W*H],gl[W*H];
/* Distinct Xbox faces and authored levels, with padding that must not be
 * mistaken for the next face when the requested LOD range is shortened. */
static int cube_case(const struct nv2a_pb_backend *gpu)
{
 static const float dir[6][3]={{1,-0.375f,0.125f},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
 static const uint32_t colors[6]={0xFF227799,0xFF995522,0xFF11BB88,0xFFBB2288,0xFF8822CC,0xFF22BB55};
 const uint32_t base=TEX_GUEST, stride=384;
 nv2a_pb_set_backend(gpu);
 memset(guest(base),0,6*stride);
 for(unsigned f=0;f<6;f++) {
  uint32_t *p=(uint32_t *)guest(base+f*stride);
  for(unsigned k=0;k<64;k++)p[k]=colors[f];
  for(unsigned k=64;k<80;k++)p[k]=0xFFE0A020;
  for(unsigned k=80;k<84;k++)p[k]=0xFF1177DD;
 }
 /* +X maps to s=0.4375,t=0.6875 -> texel (3,5), Morton index 39. */
 ((uint32_t *)guest(base))[39]=0xFFCCAA11;
 int failures=0;
 for(unsigned pass=0;pass<4;pass++) {
  if(pass==2)((uint32_t *)guest(base+5*stride))[48]=0xFF88FFDD;
  if(pass==3){
   /* The guest recycles the address of an earlier GPU surface. Its
    * authored mip bytes must win over that stale target. */
   surf(base,8,8,1,0xFFFF0000);
   M(0x0210,BUF1);M(0x0130,0);
   ((uint32_t *)guest(base))[0]=0xFF667788;
  }
  surf(BUF0,W,H,1,0xFF101010);
  for(unsigned a=0;a<16;a++)M(0x1760+4*a,a==0?0x42:a==3?0x40:a==9?0x32:0x02);
  M(0x1E60,0);M(0x1E70,pass==3?1:3);M(0x1B00,base);
  M(0x1B04,(6u<<8)|(3u<<20)|(3u<<24)|(3u<<16)|(2u<<4)|(pass==3?2u:6u));
  M(0x1B08,0x00030303u);
  M(0x1B0C,0x40000000u|((pass==1 || pass==3) ? (2u<<18)|(2u<<6) : 0));
  M(0x1B14,(1u<<24)|(((pass==1 || pass==3) ? 3u : 1u)<<16));
  for(unsigned f=0;f<6;f++) {
   float x0=20+96*f, x[4]={x0,x0+72,x0+72,x0}, y[4]={20,20,96,96};
   M(0x17FC,8);
   for(unsigned k=0;k<4;k++){vertex_uv(x[k],y[k],0xFFFFFFFF,dir[f]);M(0x1818,f2u(dir[f][2]));}
   M(0x17FC,0);
  }
  gpu->sync_guest(BUF0,W*4,W,H);
  int same=1;
  for(unsigned f=0;f<6;f++) {
   uint32_t expected=(pass==1 || pass==3)?0xFF1177DD:(f==0?0xFFCCAA11:(pass==2 && f==5?0xFF88FFDD:colors[f]));
   uint32_t got=px_at(BUF0,W*4,48+96*f,50);
   if((got&0xFFFFFF)!=(expected&0xFFFFFF)) {fprintf(stderr,"[KFC-GL-CUBE-TEST] face %u got %08X want %08X\n",f,got,expected);same=0;}
  }
  fprintf(stderr,"[KFC-GL-COMPARE] %s %s\n",pass==0?"cube face order/orientation":pass==1?"cube authored mip/clamp":pass==2?"cube guest mutation":"2D authored mip/clamp after surface reuse",same?"PASS":"FAIL");
  failures+=!same;
  M(0x0210,BUF1);M(0x0130,0);
 }
 return failures;
}

/* The waterfront's [2D, DOT, DOT, SPEC] stage program. The two DOT
 * stages have no enabled texture. Changing only RGB mapping changes which
 * solid cube face the reflected direction reaches. */
static int reflection_case(const struct nv2a_pb_backend *gpu)
{
 static const float coords[4][4]={{0.5f,0.5f,0,1},{1,0,0,0},{0,1,0,1},{0,0,0.5f,0}};
 const uint32_t normal=TEX_GUEST, cube=TEX_GUEST+0x1000;
 const uint32_t positive_x=0xFF22AACC, positive_y=0xFFDD7722;
 for(unsigned i=0;i<16;i++)((uint32_t *)guest(normal))[i]=0xFF80FF80;
 for(unsigned f=0;f<6;f++)
  for(unsigned i=0;i<16;i++)
   ((uint32_t *)guest(cube+128*f))[i]=f==0?positive_x:f==2?positive_y:0xFF445566;
 nv2a_pb_set_backend(gpu);
 surf(BUF0,W,H,1,0xFF101010);
 for(unsigned a=0;a<16;a++)M(0x1760+4*a,a==0 || (a>=9 && a<=12)?0x42:a==3?0x40:0x02);
 M(0x1E60,1);M(0x288,0x0B);M(0x28C,0x1B00); /* Final color and alpha from T3. */
 M(0x1E70,0x64621);M(0x1E78,0);
 uint32_t fmt=(6u<<8)|(2u<<20)|(2u<<24)|(1u<<16)|(2u<<4)|2u;
 M(0x1B00,normal);M(0x1B04,fmt);M(0x1B08,0x303);M(0x1B0C,0x40000000u);
 M(0x1B14,0x01010000);M(0x1B4C,0);M(0x1B8C,0);
 M(0x1BC0,cube);M(0x1BC4,fmt|4);M(0x1BC8,0x30303);M(0x1BCC,0x40000000u);
 M(0x1BD4,0x01010000);
 for(unsigned pass=0;pass<2;pass++){
  M(0x1E74,pass?0:0x111);
  float x0=24+96*pass, x[4]={x0,x0+72,x0+72,x0}, y[4]={20,20,96,96};
  M(0x17FC,8);
  for(unsigned k=0;k<4;k++){
   vertex_uv(x[k],y[k],0xFFFFFFFF,NULL);
   for(unsigned t=0;t<4;t++)for(unsigned c=0;c<4;c++)M(0x1818,f2u(coords[t][c]));
  }
  M(0x17FC,0);
 }
 gpu->sync_guest(BUF0,W*4,W,H);
 uint32_t signed_pixel=px_at(BUF0,W*4,48,50);
 uint32_t unsigned_pixel=px_at(BUF0,W*4,144,50);
 int same=(signed_pixel&0xFFFFFF)==(positive_y&0xFFFFFF) &&
          (unsigned_pixel&0xFFFFFF)==(positive_x&0xFFFFFF);
 fprintf(stderr,"[KFC-GL-COMPARE] specular cube dot/RGB mapping %s (%08X, %08X)\n",
         same?"PASS":"FAIL",signed_pixel,unsigned_pixel);
 return !same;
}

static int bump_case(const struct nv2a_pb_backend *gpu)
{
 const uint32_t bump=TEX_GUEST+0x5000, image=TEX_GUEST+0x6000;
 const uint32_t expected[3]={0xBC5830,0x5E2C18,0xBC5830};
 nv2a_pb_set_backend(gpu);
 /* A prior surface at this address must yield to the new guest texels. */
 surf(bump,4,4,1,0xFF112233);
 M(0x0210,BUF1);M(0x0130,0);
 for(unsigned i=0;i<16;i++){
  ((uint32_t *)guest(bump))[i]=0xFF807F81; /* red 128, du=-1, dv=1 */
  ((uint32_t *)guest(image))[i]=0xFF204060+0x00040202*i;
 }
 /* From (1.5, 1.5) to (2.5, 0.5) in texels. Morton index (2, 0) = 4. */
 ((uint32_t *)guest(image))[4]=0xFFBC5830;
 surf(BUF0,W,H,1,0xFF101010);
 for(unsigned a=0;a<16;a++)M(0x1760+4*a,a==0 || a==9 || a==10?0x42:a==3?0x40:0x02);
 M(0x1E60,1);M(0x288,0x09);M(0x28C,0x1900); /* Final color and alpha from T1. */
 M(0x1E78,0);M(0x0304,0);M(0x030C,0);
 uint32_t fmt=(6u<<8)|(2u<<20)|(2u<<24)|(1u<<16)|(2u<<4)|2u;
 M(0x1B00,bump);M(0x1B04,fmt);M(0x1B08,0x303);M(0x1B0C,0x40000000u);
 M(0x1B40,image);M(0x1B44,fmt);M(0x1B48,0x303);M(0x1B4C,0x40000000u);
 M(0x1B14,0x01010000);M(0x1B54,0x01010000);M(0x1B8C,0);M(0x1BCC,0);
 M(0x1B68,f2u(0.125f));M(0x1B6C,f2u(0.0625f));
 M(0x1B70,f2u(-0.1875f));M(0x1B74,f2u(0.375f));
 for(unsigned pass=0;pass<3;pass++){
  M(0x1E70,1u|((pass?7u:6u)<<5));
  M(0x1B78,f2u(255.0f/256.0f));M(0x1B7C,f2u(pass==2?0.5f:0.0f));
  float x0=24+96*pass, x[4]={x0,x0+72,x0+72,x0}, y[4]={20,20,96,96};
  M(0x17FC,8);
  for(unsigned k=0;k<4;k++){
   vertex_uv(x[k],y[k],0xFFFFFFFF,NULL);
   for(unsigned t=0;t<2;t++){
    M(0x1818,f2u(0.375f));M(0x1818,f2u(0.375f));
    M(0x1818,0);M(0x1818,f2u(1.0f));
   }
  }
  M(0x17FC,0);
 }
 gpu->sync_guest(BUF0,W*4,W,H);
 int same=1;
 for(unsigned pass=0;pass<3;pass++){
  uint32_t got=px_at(BUF0,W*4,48+96*pass,50);
  if((got&0xFFFFFF)!=expected[pass]){
   fprintf(stderr,"[KFC-GL-BUMP-TEST] sample %u got %08X want %08X\n",pass,got,expected[pass]);
   same=0;
  }
 }
 fprintf(stderr,"[KFC-GL-COMPARE] signed bump matrix and luminance updates %s\n",same?"PASS":"FAIL");
 return !same;
}

/* Two live levels and an authored guest level in one texture. Rewrite
 * level 1 within the same flip to catch an out-of-date GPU copy. */
static int live_mip_case(const struct nv2a_pb_backend *gpu)
{
 const uint32_t base=TEX_GUEST+0x2000;
 const uint32_t expected[4]={0xFF884411,0xFF22AA66,0xFF5511CC,0xFF66AA22};
 const uint32_t white[4]={0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF};
 const float uv[4][2]={{0.5f,0.5f},{0.5f,0.5f},{0.5f,0.5f},{0.5f,0.5f}};
 nv2a_pb_set_backend(gpu);
 for(unsigned i=0;i<4;i++)((uint32_t *)guest(base+320))[i]=expected[2];
 surf(base,8,8,1,0x40884411);
 surf(base+256,4,4,1,0x4022AA66);
 surf(BUF0,W,H,1,0xFF000000);
 for(unsigned a=0;a<16;a++)M(0x1760+4*a,a==0?0x42:a==3?0x40:a==9?0x22:0x02);
 M(0x1E60,0);M(0x1E70,1);M(0x1BCC,0);
 M(0x1B00,base);M(0x1B04,(7u<<8)|(3u<<20)|(3u<<24)|(3u<<16)|(2u<<4)|2u);
 M(0x1B08,0x303);M(0x1B14,0x01030000);
 for(unsigned i=0;i<4;i++){
  unsigned lod=i;
  if(i==3){
   surf(base+256,4,4,1,0x4066AA22);
   surf(BUF0,W,H,0,0);
   lod=1;
  }
  M(0x1B0C,0x40000000u|(lod<<18)|(2u<<6));
  quad_uv(24+96*i,20,96+96*i,96,white,uv);
 }
 gpu->sync_guest(BUF0,W*4,W,H);
 int same=1;
 for(unsigned i=0;i<4;i++){
  uint32_t got=px_at(BUF0,W*4,48+96*i,50);
  if(got!=expected[i]){
   fprintf(stderr,"[KFC-GL-RT-TEST] sample %u got %08X want %08X\n",i,got,expected[i]);
   same=0;
  }
 }
 fprintf(stderr,"[KFC-GL-COMPARE] live and authored mip chain %s\n",same?"PASS":"FAIL");
 return !same;
}

/* Change pitch at one guest address, then return to the old storage
 * shape. The overlap comes from the latest target and the new margin
 * comes from guest memory on each expansion. */
static int surface_reuse_case(const struct nv2a_pb_backend *gpu)
{
 const uint32_t base=TEX_GUEST+0x8000;
 const uint32_t old=0xFF123456, fresh[2]={0xFF315BC9,0xFF79C53D};
 nv2a_pb_set_backend(gpu);
 clear_rect(0,0,7,7);
 surf(base,8,8,1,old);
 int same=1;
 for(unsigned i=0;i<2;i++){
  *(uint32_t *)(guest(base)+10*64+12*4)=fresh[i];
  *(uint32_t *)(guest(base)+5*64+12*4)=fresh[1-i];
  surf(base,16,16,0,0);
  clear_rect(0,0,0,0);
  clear_to(0xFF44AA88);
  gpu->sync_guest(base,64,16,16);
  same &= px_at(base,64,5,5)==old && px_at(base,64,12,10)==fresh[i]
       && px_at(base,64,12,5)==fresh[1-i]
       && px_at(base,64,0,0)==0xFF44AA88;
  surf(base,8,8,0,0);
  clear_rect(1,1,1,1);
  clear_to(0xFF8844AA);
  gpu->sync_guest(base,32,8,8);
  same &= px_at(base,32,5,5)==old && px_at(base,32,1,1)==0xFF8844AA;
 }
 fprintf(stderr,"[KFC-GL-COMPARE] alternating surface pitch and guest margin %s\n",same?"PASS":"FAIL");
 /* Entire right/bottom margins are transparent, but the old FBO still
  * has nonzero color where the new target overlaps it. */
 memset(guest(base),0,16*16*4);
 surf(base,16,16,0,0);
 clear_rect(0,0,0,0);
 clear_to(0xFF44AA88);
 gpu->sync_guest(base,64,16,16);
 const uint32_t *pixels=(const uint32_t *)guest(base);
 int zero=pixels[5*16+5]==old && pixels[0]==0xFF44AA88;
 for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++)
  if(x>=8 || y>=8)zero &= pixels[y*16+x]==0;
 clear_rect(0,0,W-1,H-1);
 fprintf(stderr,"[KFC-GL-COMPARE] transparent guest margins and live overlap %s\n",zero?"PASS":"FAIL");
 return !same+!zero;
}

/* Exercise cached misses becoming live, eviction of a cached hit, and
 * replacement with another guest address in the same surface pool. */
static int surface_lookup_case(const struct nv2a_pb_backend *gpu)
{
 const uint32_t base=TEX_GUEST+0x40000, old=0xFF4582AA, erased=0xFF102030;
 int ok=1;
 nv2a_pb_set_backend(gpu);
 clear_rect(0,0,7,7);
 surf(base,8,8,1,old);
 gpu->sync_guest(base,32,8,8);
 ok &= px_at(base,32,1,1)==old;
 for(unsigned i=1;i<=40;i++) {
  uint32_t va=base+i*0x1000, color=0xFF667700+i;
  *(uint32_t *)(guest(va)+36)=erased;
  gpu->sync_guest(va,32,8,8);
  gpu->sync_guest(va,32,8,8);
  ok &= px_at(va,32,1,1)==erased;
  surf(va,8,8,1,color);
  gpu->sync_guest(va,32,8,8);
  ok &= px_at(va,32,1,1)==color;
 }
 *(uint32_t *)(guest(base)+36)=erased;
 gpu->sync_guest(base,32,8,8);
 ok &= px_at(base,32,1,1)==erased;
 surf(base,8,8,1,old);
 gpu->sync_guest(base,32,8,8);
 ok &= px_at(base,32,1,1)==old;
 fprintf(stderr,"[KFC-GL-SURF-TEST] cached misses, eviction and reinsertion %s\n",ok?"PASS":"FAIL");
 return !ok;
}

/* The foreground must win in W mode even when its Z is farther away.
 * A depth-of-field quad at 690000 then reaches only the background. */
static int w_depth_case(const struct nv2a_pb_backend *gpu, int offset)
{
 const uint32_t near_color=0xFFCC4422, far_color=0xFF229955, blur_color=0xFF553399;
 const struct { float left, right, z, clip_w; uint32_t color; } draws[] = {
  {24,96,12000000,400000,near_color}, {24,96,4000000,900000,far_color},
  {120,192,12000000,400000,near_color}, {120,192,4000000,900000,far_color},
  {216,288,12000000,400000,near_color}, {288,360,4000000,900000,far_color},
  {216,360,0,690000,blur_color},
 };
 nv2a_pb_set_backend(gpu);
 surf(BUF0,W,H,1,0xFF000000);
 for(unsigned a=0;a<16;a++)M(0x1760+4*a,a==0?0x42:a==3?0x40:0x02);
 M(0x1E60,0);M(0x1E70,0);M(0x030C,1);M(0x0354,0x201);M(0x035C,1);
 M(0x0338,offset);M(0x0388,offset?f2u(1.0f):0);M(0x0290,0);
 M(0x1D8C,0xFFFFFF00);M(0x1D94,1);
 for(unsigned d=0;d<sizeof draws/sizeof draws[0];d++){
  if(d==2)M(0x0290,0x10000u);
  if(d==6){M(0x0354,0x203);M(0x035C,0);}
  float x[4]={draws[d].left,draws[d].right,draws[d].right,draws[d].left};
  float y[4]={20,20,96,96};
  M(0x17FC,8);
  for(unsigned i=0;i<4;i++){
   M(0x1818,f2u(x[i]));M(0x1818,f2u(y[i]));
   M(0x1818,f2u(draws[d].z));M(0x1818,f2u(1.0f/draws[d].clip_w));
   M(0x1818,draws[d].color);
  }
  M(0x17FC,0);
 }
 gpu->sync_guest(BUF0,W*4,W,H);
 uint32_t z=px_at(BUF0,W*4,48,50), w=px_at(BUF0,W*4,144,50);
 uint32_t near=px_at(BUF0,W*4,240,50), far=px_at(BUF0,W*4,336,50);
 int same=z==far_color && w==near_color && near==near_color && far==blur_color;
 fprintf(stderr,"[KFC-GL-COMPARE] Z/W ordering and depth-of-field threshold %s (%08X, %08X, %08X, %08X)\n",
         same?"PASS":"FAIL",z,w,near,far);
 return !same;
}

/* Match depth sampled as a linear ARGB texture. Two distinct zeta buffers
 * share one color target, and a later clear refreshes one in the same flip. */
static int packed_depth_case(const struct nv2a_pb_backend *gpu)
{
 const uint32_t zeta[2]={0x02400000u,0x02500000u};
 const uint32_t packed[3]={0x1234569Au,0x234567BCu,0x345678DEu};
 const uint32_t stale=0xFF882244u;
 const uint32_t white[4]={0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu};
 const float uv[4][2]={{0,0},{64,0},{64,64},{0,64}};
 nv2a_pb_set_backend(gpu);
 for(unsigned i=0;i<2;i++)
  for(unsigned j=0;j<64*64;j++)((uint32_t *)guest(zeta[i]))[j]=stale;
 surf(BUF0,64,64,1,0xFF101010);
 M(0x020C,(256u<<16)|256u);
 M(0x030C,0);M(0x032C,0);M(0x0300,0);M(0x0290,0);
 clear_rect(0,0,63,63);
 for(unsigned a=0;a<16;a++)M(0x1760+4*a,a==0?0x42:a==3?0x40:a==9?0x22:0x02);
 M(0x1E60,1);M(0x1E70,1);M(0x288,0x08);M(0x28C,0x1800);
 M(0x1B04,(0x12u<<8)|(1u<<4)|2u);
 M(0x1B08,0x303);M(0x1B0C,0x40000000u);
 M(0x1B10,256u<<16);M(0x1B14,0x01010000u);M(0x1B1C,(64u<<16)|64u);
 M(0x1B4C,0);M(0x1B8C,0);M(0x1BCC,0);
 /* Prime the RAM-backed texture before the address is used for depth. */
 M(0x1B00,zeta[1]);quad_uv(22,22,38,38,white,uv);
 for(unsigned i=0;i<2;i++){
  M(0x0214,zeta[i]);M(0x1D8C,packed[i]);M(0x1D94,3);
  M(0x1B0C,0);M(0x0290,0x10000);M(0x030C,1);M(0x0354,0x207);M(0x035C,1);
  M(0x032C,1);M(0x0360,0xFF);M(0x0364,0x207);M(0x0368,0x7C);M(0x036C,0xFF);
  M(0x0370,0x1E00);M(0x0374,0x1E00);M(0x0378,0x1E01);
  quad_uv(0,0,8,8,white,uv); /* Establish W and nonuniform stencil. */
  M(0x032C,0);
  M(0x030C,0);M(0x0290,0);M(0x1B0C,0x40000000u);
  M(0x1D8C,packed[i]);M(0x1D94,1); /* Promote depth while preserving stencil. */
 }
 const float corner[4][2]={{4,4},{4,4},{4,4},{4,4}};
 M(0x0214,zeta[0]);clear_rect(0,0,7,7);
 M(0x1D8C,0x56789000u);M(0x1D94,1);
 clear_rect(0,0,63,63);
 M(0x1B00,zeta[0]);quad_uv(2,42,18,58,white,corner);
 /* Change the format without clearing depth, then read the preserved Z24
  * words again after switching back. Stencil invalidation touches one corner. */
 M(0x0208,0x118u);
 quad_uv(48,40,60,58,white,corner);
 M(0x0208,0x128u);
 clear_rect(63,63,63,63);M(0x1D94,2);clear_rect(0,0,63,63);
 M(0x1B00,zeta[0]);quad_uv(22,42,38,58,white,corner);
 for(unsigned i=0;i<3;i++){
  if(i==2){M(0x0214,zeta[0]);M(0x1D8C,packed[2]);M(0x1D94,3);}
  M(0x1B00,zeta[i&1]);
  float x=2+20*i;
  quad_uv(x,2,x+16,18,white,uv);
 }
 /* Both samples must survive the helper's texture and program bindings.
  * Refresh both inputs so this draw actually runs both packs. */
 M(0x0214,zeta[0]);M(0x1D8C,packed[2]);M(0x1D94,3);
 M(0x0214,zeta[1]);M(0x1D8C,packed[1]);M(0x1D94,3);
 M(0x0214,zeta[0]);M(0x1B00,zeta[0]);M(0x1B40,zeta[1]);
 M(0x1B44,(0x12u<<8)|(1u<<4)|2u);
 M(0x1B48,0x303);M(0x1B4C,0x40000000u);
 M(0x1B50,256u<<16);M(0x1B54,0x01010000u);M(0x1B5C,(64u<<16)|64u);
 M(0x1E70,0x21);M(0x288,0x20080009);M(0x28C,0x1900);
 quad_uv(42,22,58,38,white,uv);
 M(0x1B4C,0);M(0x1E70,1);M(0x288,0x08);M(0x28C,0x1800);
 /* Reuse zeta[1] as color data through a guest-memory CopyRects. */
 const uint32_t copy=TEX_GUEST+0x20000, guest_color=0xFF4A9BD2;
 for(unsigned i=0;i<64*64;i++)((uint32_t *)guest(copy))[i]=guest_color;
 int copied=gpu->on_blit(copy,0,0,256,zeta[1],0,0,256,64,64,4);
 M(0x1B00,zeta[1]);quad_uv(2,22,18,38,white,uv);
 gpu->sync_guest(BUF0,256,64,64);
 const uint32_t *pixels=(const uint32_t *)guest(BUF0);
 const uint32_t got[4]={pixels[9*64+9],pixels[9*64+29],pixels[9*64+49],pixels[29*64+9]};
 uint32_t both=pixels[29*64+49], partial=pixels[49*64+9], round_trip=pixels[49*64+29];
 int same=copied && got[0]==packed[0] && got[1]==packed[1] &&
          got[2]==packed[2] && got[3]==guest_color && pixels[29*64+29]==stale &&
          both==0x239BDFFFu && partial==0x5678907Cu && round_trip==0x5678907Cu;
 /* Attach the remaining encoded target, then grow the color surface.
  * The overlap must keep its pixels while depth and stencil are converted. */
 M(0x0214,zeta[1]);quad_uv(62,62,64,64,white,uv);
 M(0x0204,96u<<16);clear_rect(0,64,63,95);
 M(0x1D90,0xFF204060u);M(0x1D94,0xF0);
 gpu->sync_guest(BUF0,256,64,96);
 same &= pixels[49*64+9]==partial && pixels[80*64+9]==0xFF204060u;
 fprintf(stderr,"[KFC-GL-COMPARE] packed zeta aliases and refresh %s (%08X, %08X, %08X, %08X, both %08X)\n",
         same?"PASS":"FAIL",got[0],got[1],got[2],got[3],both);
 fprintf(stderr,"[KFC-GL-DEPTH-TEST] partial clear and format round trip %08X / %08X (expected 5678907C)\n",
         partial,round_trip);
 return !same;
}

/* Exact weights from the game's two previous-field taps and current image. */
static int frame_history_case(const struct nv2a_pb_backend *gpu)
{
 const uint32_t old=TEX_GUEST, current=TEX_GUEST+0x1000;
 for(unsigned i=0;i<16;i++) {
  ((uint32_t *)guest(old))[i]=0xFF0000FF;
  ((uint32_t *)guest(current))[i]=0xFFFF0000;
 }
 nv2a_pb_set_backend(gpu);
 surf(BUF0,W,H,1,0xFF101010);
 M(0x304,0);M(0x300,0);M(0x30C,0);M(0x32C,0);
 for(unsigned a=0;a<16;a++)M(0x1760+4*a,a==0?0x42:a==3?0x40:a==9?0x22:0x02);
 for(unsigned i=0;i<3;i++) {
  unsigned base=0x1B00+0x40*i;
  M(base,i==1?current:old);
  M(base+4,(6u<<8)|(2u<<20)|(2u<<24)|(1u<<16)|(2u<<4)|2u);
  M(base+8,0x303);M(base+12,0x40000000u);M(base+20,0x01010000);
 }
 M(0x1E60,0x00011102);M(0x1E70,0x00421);M(0x288,0x010C0D00);M(0x28C,0x00002080);
 M(0xAC0,0x01C9C821);M(0xAC4,0x01C9CA21);
 M(0x260,0x11D9D831);M(0x264,0x11D9DA31);
 M(0x1E40,0xC00);M(0x1E44,0xD00);M(0xAA0,0xC00);M(0xAA4,0xD00);
 M(0xA60,0xA8A8A8A8);M(0xA64,0xA8A8A8A8);
 static const uint32_t color[4]={0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF};
 static const float uv[4][2]={{0,0},{1,0},{1,1},{0,1}};
 quad_uv(32,32,128,128,color,uv);
 gpu->sync_guest(BUF0,W*4,W,H);
 const char *setting=getenv("RECOMP_KFC_FRAME_HISTORY");
 int off=setting && !strcmp(setting,"0");
 uint32_t got=px_at(BUF0,W*4,48,48), expected=off?0xFFFF0000:0xFFA80057;
 int equal=got==expected;
 fprintf(stderr,"[KFC-GL-HISTORY-TEST] %s %s (%08X expected %08X)\n",
         off?"current frame":"original blend",equal?"PASS":"FAIL",got,expected);
 return !equal;
}

/* Change only sampler addresses, filters and the history feedback relation.
 * Compare each result with a second draw that forces a fresh combiner. */
static int history_transitions(const struct nv2a_pb_backend *gpu)
{
 if (frame_history_case(gpu))
  return 1;
 const uint32_t color[4] = {~0u, ~0u, ~0u, ~0u};
 const float uv[4][2] = {{0,0},{1,0},{1,1},{0,1}};
 const uint32_t old = TEX_GUEST, current = old + 0x1000;
 const uint32_t alt = old + 0x2000;
 for (unsigned i = 0; i < 16; i++) ((uint32_t *)guest(alt))[i] = 0xFF00FF00;
 const uint32_t address[] = {current, old, alt, old, old, current, current};
 for (unsigned i = 0; i < sizeof address / sizeof *address; i++) {
  M(0x1B80,address[i]);
  M(0x1B94,i & 1 ? 0x01010000 : 0x02020000);
  quad_uv(32,160,128,240,color,uv);
  M(0x1E60,0x00011102);
  quad_uv(192,160,288,240,color,uv);
  gpu->sync_guest(BUF0,W*4,W,H);
  if (px_at(BUF0,W*4,48,192) != px_at(BUF0,W*4,208,192))
   return 1;
 }
 fprintf(stderr,"[KFC-GL-HISTORY-TEST] seven sampler transitions match forced rebuilds PASS\n");
 return 0;
}

/* Use the real walker with DMA_PUT in the middle of a non-incrementing
 * packet, then with a bulk packet at an odd index-buffer boundary. */
static unsigned stream_draws, stream_failures;
static void check_stream_draw(const struct nv2a_pb_draw *draw)
{
 if(stream_draws++==0) {
  if(draw->idx_count!=19 || draw->idx[18]!=26) {stream_failures++;return;}
  for(unsigned i=0;i<18;i++)if(draw->idx[i]!=i) {stream_failures++;break;}
 } else {
  if(draw->idx_count!=NV_MAX_INDICES || draw->idx[NV_MAX_INDICES-1]!=0xABCD) {
   stream_failures++;
   return;
  }
  for(unsigned i=0;i<NV_MAX_INDICES-1;i++)if(draw->idx[i]!=(i&255)) {
   stream_failures++;
   break;
  }
 }
}

static int index_stream_case(void)
{
 const uint32_t va=XBOX_CONTIG_BASE+0x300000;
 uint32_t *pb=(uint32_t *)guest(va);
 static const struct nv2a_pb_backend inspect={.on_draw=check_stream_draw,.writes_back=1};
 extern void nv2a_pb_scan(uint32_t start,uint32_t end);
 nv2a_pb_set_backend(&inspect);
 unsigned n=0;
 pb[n++]=(1u<<18)|0x17FC;pb[n++]=5;
 pb[n++]=0x40000000u|(9u<<18)|NV2A_PB_ELEMENT16;
 for(unsigned i=0;i<9;i++)pb[n++]=((2*i+1)<<16)|(2*i);
 pb[n++]=(1u<<18)|0x1808;pb[n++]=0x1001A;
 pb[n++]=(1u<<18)|0x17FC;pb[n++]=0;
 unsigned split=8;
 nv2a_pb_scan(va,va+4*split);
 nv2a_pb_scan(va+4*split,va+4*n);
 n=0;
 pb[n++]=(1u<<18)|0x17FC;pb[n++]=5;
 for(unsigned i=0;i<NV_MAX_INDICES/256;i++) {
  pb[n++]=(1u<<18)|0x1810;
  pb[n++]=(i+1==NV_MAX_INDICES/256)?0xFE000000u:0xFF000000u;
 }
 pb[n++]=0x40000000u|(6u<<18)|NV2A_PB_ELEMENT16;
 for(unsigned i=0;i<6;i++)pb[n++]=0xEF01ABCD;
 pb[n++]=(1u<<18)|0x17FC;pb[n++]=0;
 nv2a_pb_scan(va,va+4*n);
 uint32_t max,overflow,wide;
 nv2a_pb_exec_idx_stats(&max,&overflow,&wide);
 int ok=stream_draws==2 && !stream_failures && max==NV_MAX_INDICES && overflow==1 && wide==1;
 fprintf(stderr,"[KFC-GL-INDEX-TEST] split packet and odd capacity %s (draws %u max %u overflow %u wide %u)\n",
         ok?"PASS":"FAIL",stream_draws,max,overflow,wide);
 return !ok;
}

/* Render the same sparse quad with authored float4 input, packed CMP
 * attributes in guest arrays, and CMP in the inline payload. */
static int packed_vertex_case(const struct nv2a_pb_backend *gpu)
{
 static const float xy[4][2]={{100,100},{260,100},{260,240},{100,240}};
 static const uint32_t color[4]={0x7FC003FFu,0x7FDFFBFFu,0x400FFBFFu,0x400003FFu};
 static const uint32_t uv[4]={0,0x3FFu,0x1FFBFFu,0x1FF800u};
 static const unsigned indices[4]={1,3,4,7};
 uint32_t base=VB_GUEST;
 int ok=1;
 nv2a_pb_set_backend(gpu);
 make_textures();
 for(unsigned pass=0;pass<3;pass++) {
  surf(BUF0,W,H,1,0xFF192735);
  M(0x1E60,0);M(0x1E94,0);M(0x1E70,1);stage0_checker();
  unsigned stride=pass==0?48:28;
  unsigned format=pass==0?0x42:0x36;
  for(unsigned a=0;a<16;a++)
   M(0x1760+4*a,a==0?(stride<<8)|0x42:
     (a==3 || a==9 || (a==5 && pass!=0))?(stride<<8)|format:0x02);
  M(0x1720,base);M(0x172C,base+16);
  M(0x1734,base+20);M(0x1744,base+(pass==0?32:24));
  M(0x17FC,8);
  for(unsigned v=0;v<4;v++) {
   float position[4]={xy[v][0],xy[v][1],0,1};
   uint8_t *dest=guest(base+stride*indices[v]);
   if(pass==2) {
    for(unsigned k=0;k<4;k++)M(0x1818,f2u(position[k]));
    /* The existing inline walker reserves size dwords for CMP and
     * uses the first dword of that reserved region. */
    M(0x1818,color[v]);M(0x1818,0);M(0x1818,0);
    M(0x1818,0xFFFFFFFFu);M(0x1818,0);M(0x1818,0);
    M(0x1818,uv[v]);M(0x1818,0);M(0x1818,0);
   } else {
    memcpy(dest,position,sizeof position);
    if(pass==0) {
     float value[4];
     nv2a_vtx_decode(NV2A_VTX_CMP,3,(const uint8_t *)&color[v],value);
     memcpy(dest+16,value,sizeof value);
     nv2a_vtx_decode(NV2A_VTX_CMP,3,(const uint8_t *)&uv[v],value);
     memcpy(dest+32,value,sizeof value);
    } else {
     memcpy(dest+16,&color[v],4);
     memset(dest+20,0xFF,4);
     memcpy(dest+24,&uv[v],4);
    }
   }
  }
  if(pass!=2) {
   M(0x1800,indices[0]|(indices[1]<<16));
   M(0x1800,indices[2]|(indices[3]<<16));
  }
  M(0x17FC,0);
  if(pass==1) {
   /* Exercise prepared state on a real GL draw with the same output. */
   for(unsigned repeat=0;repeat<2;repeat++) {
    M(0x17FC,8);
    M(0x1800,indices[0]|(indices[1]<<16));
    M(0x1800,indices[2]|(indices[3]<<16));
    M(0x17FC,0);
   }
  }
  M(0x0210,BUF1);M(0x0130,0);
  gpu->sync_guest(BUF0,W*4,W,H);
  memcpy(pass?gl:cpu,guest(BUF0),sizeof cpu);
  if(pass==0)
   ok=cpu[150*W+150]!=cpu[0];
  else
   ok &= compare(pass==1?"sparse CMP vertex upload":"inline CMP vertex upload",cpu,gl);
 }
 nv2a_gl_report_surface_work(3);
 fprintf(stderr,"[KFC-GL-PACKED-TEST] mixed and unused inputs %s\n",ok?"PASS":"FAIL");
 return !ok;
}

struct transform_state {
 uint32_t program[NV2A_VSH_SLOTS][4];
 float constants[NV2A_VSH_CONSTANTS][4];
 uint32_t registers[2*NV2A_PB_TRANSFORM_WORDS];
 uint32_t load, cload, program_words, constant_words;
 struct nv2a_gl_vsh_changes dirty;
};

static void reset_transform(uint32_t load,uint32_t cload)
{
 M(0x1E9C,0);M(0x1EA4,0);
 for(unsigned i=0;i<NV2A_VSH_SLOTS*4;i++)M(NV2A_PB_TRANSFORM_PROGRAM+4*(i%32),0);
 for(unsigned i=0;i<NV2A_VSH_CONSTANTS*4;i++)M(NV2A_PB_TRANSFORM_CONSTANT+4*(i%32),0);
 M(0x1E9C,load);M(0x1EA4,cload);
 struct nv2a_gl_vsh_changes ignored;
 nv2a_pb_take_gl_vsh_changes(&ignored);
}

static void get_transform(struct transform_state *out,uint32_t programs,uint32_t constants)
{
 const struct nv2a_pb_vsh *v=nv2a_pb_vsh_state();
 memset(out,0,sizeof *out);
 memcpy(out->program,v->prog,sizeof out->program);
 memcpy(out->constants,v->c,sizeof out->constants);
 memcpy(out->registers,nv2a_pb_gl_regs()+NV2A_PB_TRANSFORM_PROGRAM/4,sizeof out->registers);
 out->load=v->load;out->cload=v->cload;
 out->program_words=v->prog_dwords-programs;
 out->constant_words=v->const_dwords-constants;
 nv2a_pb_take_gl_vsh_changes(&out->dirty);
}

static int transform_stream_case(void)
{
 extern void nv2a_pb_scan(uint32_t start,uint32_t end);
 const uint32_t va=XBOX_CONTIG_BASE+0x300000;
 uint32_t *pb=(uint32_t *)guest(va);
 const struct nv2a_pb_vsh *v=nv2a_pb_vsh_state();
 struct nv2a_pb_work begin,end;
 struct transform_state expected[2],actual;
 unsigned failures=0, cases=0;
 uint32_t bulk=0;
 for(unsigned family=0;family<4;family++) {
  const unsigned method=(uint32_t[]){0x0B00,0x0B70,0x0B84,0x0B8C}[family];
  const unsigned count=(uint32_t[]){32,24,31,12}[family];
  const int repeat=family==3;
  pb[0]=(count<<18)|method|(repeat?0x40000000u:0);
  for(unsigned i=1;i<=count;i++)
   pb[i]=i%5==0?0:i%3==0?0x80000000u:0x7FC00000u+i;
  for(unsigned split=1;split<count;split++) {
   for(unsigned edge=0;edge<2;edge++) {
    unsigned load=edge?NV2A_VSH_SLOTS-1:4, cload=edge?NV2A_VSH_CONSTANTS-1:63;
    reset_transform(load,cload);
    unsigned programs=v->prog_dwords, constants=v->const_dwords;
    for(unsigned i=0;i<split;i++)M(method+(repeat?0:4*i),pb[i+1]);
    get_transform(&expected[0],programs,constants);
    for(unsigned i=split;i<count;i++)M(method+(repeat?0:4*i),pb[i+1]);
    get_transform(&expected[1],programs,constants);

    reset_transform(load,cload);
    programs=v->prog_dwords;constants=v->const_dwords;
    int had_stats=nv2a_pb_work_snapshot(&begin);
    nv2a_pb_scan(va,va+4*(split+1));
    get_transform(&actual,programs,constants);
    failures+=memcmp(&actual,&expected[0],sizeof actual)!=0;
    nv2a_pb_scan(va+4*(split+1),va+4*(count+1));
    get_transform(&actual,programs,constants);
    failures+=memcmp(&actual,&expected[1],sizeof actual)!=0;
    if(nv2a_pb_work_snapshot(&end) && had_stats) {
     failures+=end.methods-begin.methods!=count;
     bulk+=end.bulk_transform_words-begin.bulk_transform_words;
    }
    cases++;
   }
  }
 }
 const char *setting=getenv("RECOMP_PB_TRANSFORM_RUNS");
 int enabled=!setting || strcmp(setting,"0");
 failures+=(bulk!=0)!=enabled;
 fprintf(stderr,"[KFC-GL-TRANSFORM-TEST] %u split streams, %u bulk words, %u mismatches %s\n",
         cases,bulk,failures,failures?"FAIL":"PASS");
 return failures!=0;
}

/* Timed separately from correctness. Write the same 32-word packets to the
 * real executor in both builds, including the method that sets the head. */
static int transform_benchmark(void)
{
 extern uint64_t nv2a_pb_now_ns(void);
 uint32_t words[32];
 const unsigned iterations = 300000;
 for (unsigned changed = 0; changed < 2; changed++) {
  for (unsigned i = 0; i < 32; i++) words[i] = i * 0x45d9f3bu;
  uint64_t start = nv2a_pb_now_ns();
  for (unsigned i = 0; i < iterations; i++) {
   M(0x1EA4, 64);
   if (changed)
    for (unsigned w = 0; w < 32; w++) words[w] ^= 0x80000000u;
   nv2a_pb_exec_transform_run(NV2A_PB_TRANSFORM_CONSTANT, words, 32);
  }
  uint64_t duration = nv2a_pb_now_ns() - start;
  const struct nv2a_pb_vsh *v = nv2a_pb_vsh_state();
  if (v->cload != 72 || memcmp(v->c + 64, words, sizeof words))
   return 1;
  fprintf(stderr, "[KFC-TRANSFORM-BENCH] %s 32-word packets %.2f ns/packet\n",
          changed ? "changing" : "repeated", (double)duration / iterations);
 }
 return 0;
}

static int inline_stream_case(void)
{
 extern void nv2a_pb_scan(uint32_t start,uint32_t end);
 const uint32_t va=XBOX_CONTIG_BASE+0x300000;
 uint32_t *pb=(uint32_t *)guest(va);
 const struct nv2a_pb_gpu *gpu=nv2a_pb_gpu_state();
 enum {count=31};
 unsigned failures=0, bulk=0;
 pb[0]=0x40000000u | (count << 18) | NV2A_PB_INLINE_ARRAY;
 for(unsigned i=0;i<count;i++)pb[i+1]=0x7fc00000u+i*731u;
 for(unsigned split=1;split<count;split++) {
  M(0x17FC,5);
  struct nv2a_pb_work begin,end;
  int had_stats=nv2a_pb_work_snapshot(&begin);
  nv2a_pb_scan(va,va+4*(split+1));
  failures+=gpu->inline_count!=split || memcmp(gpu->inline_buf,pb+1,4*split);
  nv2a_pb_scan(va+4*(split+1),va+4*(count+1));
  failures+=gpu->inline_count!=count || memcmp(gpu->inline_buf,pb+1,4*count);
  if(nv2a_pb_work_snapshot(&end) && had_stats) {
   failures+=end.methods-begin.methods!=count;
   bulk+=end.bulk_inline_words-begin.bulk_inline_words;
  }
  M(0x17FC,0);
 }
 const char *setting=getenv("RECOMP_PB_INLINE_RUNS");
 failures+=(bulk!=0)!=(!setting || strcmp(setting,"0"));
 uint32_t packets[NV2A_PB_PACKET_GROUPS], words[NV2A_PB_PACKET_GROUPS];
 nv2a_pb_packet_window(packets,words);
 unsigned total_packets=0, total_words=0;
 for(unsigned i=0;i<NV2A_PB_PACKET_GROUPS;i++) {
  total_packets+=packets[i];
  total_words+=words[i];
 }
 setting=getenv("RECOMP_PB_PACKET_STATS");
 if(setting && !strcmp(setting,"1"))
  failures+=total_packets!=count-1 || total_words!=(count-1)*count;
 fprintf(stderr,"[KFC-GL-INLINE-TEST] %u split streams, %u bulk words, %u packets, %u mismatches %s\n",
         count-1,bulk,total_packets,failures,failures?"FAIL":"PASS");
 return failures!=0;
}

static int texture_snapshot_case(void)
{
 extern uint64_t kfc_gl_texture_hash(uint32_t va,uint32_t bytes);
 const uint32_t va=XBOX_CONTIG_BASE+0x300000;
 const uint32_t tiled=0xF0000000u+0x300000;
 enum {size=8192};
 memset(guest(va),0,size);
 uint64_t first=kfc_gl_texture_hash(va,size);
 int ok=kfc_gl_texture_hash(va,size)==first;
 guest(tiled)[4096]=1;
 kfc_gl_note_guest_write(tiled+4096,1,KFC_TEX_SURFACE);
 uint64_t observed=kfc_gl_texture_hash(va,size);
 ok &= observed!=first;
 guest(va)[4097]=2; /* A direct guest store has no observed writer. */
 ok &= kfc_gl_texture_hash(va,size)!=observed;
 fprintf(stderr,"[KFC-GL-TEX-TEST] aliased and unobserved writes both verified %s\n",ok?"PASS":"FAIL");
 return !ok;
}

/* Exercise partial and exact 16 MiB arena wraps, including unobserved writes
 * to ranges whose old allocation may still be live on the far side. */
static int texture_wrap_case(void)
{
 extern uint64_t kfc_gl_texture_hash(uint32_t va, uint32_t bytes);
 uint32_t base = XBOX_CONTIG_BASE + 0x400000;
 unsigned checked = 0;
 for (unsigned pass = 0; pass < 6; pass++) {
  for (unsigned i = 0; i < 28; i++) {
   unsigned slot = (i * 11 + pass) % 28;
   uint32_t va = base + slot * (1u << 20);
   uint32_t size = (1u << 20) - ((slot + pass) % 7) * 113;
   uint8_t *data = guest(va);
   data[(slot * 631 + pass * 257) % size] ^= (uint8_t)(i + 71);
   uint64_t expected = nv2a_tex_hash(data, size, NV2A_TEX_HASH_SEED);
   for (unsigned n = 0; n < 2; n++) {
    if (kfc_gl_texture_hash(va, size) != expected)
     return 1;
    checked++;
   }
  }
 }
 fprintf(stderr, "[KFC-GL-TEX-TEST] %u exact raw hash checks across arena wraps PASS\n", checked);
 return 0;
}

static int alpha_modes_case(const struct nv2a_pb_backend *gpu)
{
 const uint32_t bg = 0xFF101010, fg = 0x802299DD;
 const uint32_t color[4] = {fg,fg,fg,fg};
 static const float uv[4][2] = {{0,0},{1,0},{1,1},{0,1}};
 nv2a_pb_set_backend(gpu);
 surf(BUF0,W,H,1,bg);
 M(0x304,0); M(0x30C,0); M(0x32C,0);
 for (unsigned a=0;a<16;a++) M(0x1760+4*a,a==0?0x42:a==3?0x40:a==9?0x22:0x02);
 M(0x1E60,0); M(0x1E70,0); M(0x1B0C,0);
 /* Alternate an unconditional pass with rejecting and passing comparisons. */
 const unsigned enable[] = {0,1,1,1,1,0};
 const unsigned fn[] = {0x200,0x200,0x207,0x204,0x206,0x201};
 const unsigned ref[] = {255,0,255,128,128,0};
 const int pass[] = {1,0,1,0,1,1};
 for (unsigned i=0;i<6;i++) {
  M(0x300,enable[i]); M(0x33C,fn[i]); M(0x340,ref[i]);
  quad_uv(32+i*64,32,80+i*64,80,color,uv);
 }
 gpu->sync_guest(BUF0,W*4,W,H);
 for (unsigned i=0;i<6;i++) {
  uint32_t got = px_at(BUF0,W*4,40+i*64,40);
  if ((got & 0xffffffu) != ((pass[i] ? fg : bg) & 0xffffffu)) {
   fprintf(stderr,"[KFC-GL-ALPHA] case %u got %08X\n",i,got);
   return 1;
  }
 }
 nv2a_gl_report_surface_work(1);
 fprintf(stderr,"[KFC-GL-ALPHA] six alternating alpha states PASS\n");
 return 0;
}

int main(int argc,char **argv) {
 uint8_t xbe[4096];setenv("RECOMP_PB_BACKEND","cpu",1);setenv("RECOMP_RASTER_THREADS","1",1);setenv("RECOMP_PROG_CACHE","/private/tmp/kfc-gl-test-programs-v5.bin",1);
 if(argc>1 && (!strcmp(argv[1],"index-stream") || !strcmp(argv[1],"transform-stream") || !strcmp(argv[1],"inline-stream")))
  setenv("RECOMP_PB_EXEC","1",1);
 build_xbe(xbe,sizeof xbe);if(!xbox_MemoryLayoutInit(xbe,sizeof xbe))return 2;
 if(argc>1 && !strcmp(argv[1],"transform-bench"))return transform_benchmark();
 if(argc>1 && !strcmp(argv[1],"index-stream"))return index_stream_case();
 if(argc>1 && !strcmp(argv[1],"transform-stream"))return transform_stream_case();
 if(argc>1 && !strcmp(argv[1],"inline-stream"))return inline_stream_case();
 if(argc>1 && !strcmp(argv[1],"texture-wrap"))return texture_wrap_case();
 if(argc>1 && !strcmp(argv[1],"texture-snapshot"))return texture_snapshot_case();
 /* Initialize the typed executor with CPU selected, then install GPU hooks. */
 M(0,0);nv2a_gl_install();const struct nv2a_pb_backend *gpu=nv2a_pb_get_backend();int failures=0;
 if(argc>1 && !strcmp(argv[1],"alpha-modes"))return alpha_modes_case(gpu);
 if(argc>1 && !strcmp(argv[1],"history-transitions"))return history_transitions(gpu);
 if(argc>1 && !strcmp(argv[1],"history"))return frame_history_case(gpu);
 if(argc>1 && !strcmp(argv[1],"packed-vertices"))return packed_vertex_case(gpu);
 if(argc>1 && !strcmp(argv[1],"surface-lookup"))return surface_lookup_case(gpu);
 if(argc>1 && !strcmp(argv[1],"packed-depth")) {
  int result=packed_depth_case(gpu);
  nv2a_gl_report_surface_work(1);
  return result;
 }
 if(argc>1 && !strcmp(argv[1],"w-depth")) {
  int result=w_depth_case(gpu,0);
  result |= w_depth_case(gpu,0);  /* The next whole clear can promote the target. */
  result |= w_depth_case(gpu,1);  /* Biased draw on a live reciprocal target. */
  nv2a_gl_report_surface_work(3);
  return result;
 }
 if(argc>1 && (!strcmp(argv[1],"unsupported") || !strcmp(argv[1],"cube-invalid"))) {
  nv2a_pb_set_backend(gpu);scene(SC_CHECKER,BUF0,BUF1);stage0_checker();
  if(!strcmp(argv[1],"cube-invalid"))M(0x1E70,3); /* 2D format bound to cube mode */
  else M(0x1E70,2);
  const uint32_t c[4]={0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF};const float uv[4][2]={{0,0},{1,0},{1,1},{0,1}};
  M(0x1760+4*9,0x22);quad_uv(100,100,200,200,c,uv);
  extern int kfc_gl_failed(void);int stopped=kfc_gl_failed();fprintf(stderr,"[KFC-GL-GUARD] unsupported texture mode stops before substitution: %s\n",stopped?"PASS":"FAIL");return stopped?0:1;
 }
 for(int sc=0;sc<=SC_COUNT;sc++) {
  if(!run(nv2a_pb_cpu_backend(),sc,cpu,sc*2) || !run(gpu,sc,gl,sc*2+1)){failures++;continue;}
  uint32_t differing=0,maxdelta=0;uint64_t error=0;
  for(size_t i=0;i<W*H;i++) {unsigned different=0;for(unsigned ch=0;ch<3;ch++){int a=(cpu[i]>>(ch*8))&255,b=(gl[i]>>(ch*8))&255;unsigned d=(unsigned)abs(a-b);error+=d;if(d>maxdelta)maxdelta=d;different|=d;}differing+=different!=0;}
  fprintf(stderr,"[KFC-GL-COMPARE] %s RGB differing=%u/%u max_delta=%u sum_delta=%llu %s\n",s_scene_name[sc],differing,W*H,maxdelta,(unsigned long long)error,differing?"FAIL":"PASS");
  if(differing){char p[512];snprintf(p,sizeof p,"/private/tmp/kfc-gl-%s-cpu.bmp",s_scene_name[sc]);write_bmp(p,cpu);snprintf(p,sizeof p,"/private/tmp/kfc-gl-%s-gl.bmp",s_scene_name[sc]);write_bmp(p,gl);failures++;}
 }
 for(int cc=0;cc<CC_COUNT;cc++) {
  if(cc==CC_GROW2 || cc==CC_DRAW3)continue;
  uint32_t buf=cc==CC_GROW?BUF3:BUF0;
  fill(buf,PATTERN);nv2a_pb_set_backend(nv2a_pb_cpu_backend());clip_stream(cc);memcpy(cpu,guest(buf),sizeof cpu);
  fill(buf,PATTERN);nv2a_pb_set_backend(gpu);clip_stream(cc);gpu->sync_guest(buf,W*4,W,H);memcpy(gl,guest(buf),sizeof gl);
  int same=compare(s_clip_name[cc],cpu,gl);failures+=!same;
 }
 failures+=redraw_case(gpu);
 /* Existing backend copy contract: GPU copy, overlap, and guest-only source. */
 nv2a_pb_set_backend(gpu);surf(RTT0,64,64,1,0xFFFF0000);surf(RTT1,64,64,1,0xFF0000FF);
 uint32_t expected[64*64];for(unsigned i=0;i<64*64;i++)expected[i]=0xFF0000FF;
 for(unsigned y=16;y<40;y++)for(unsigned x=20;x<52;x++)expected[y*64+x]=0xFFFF0000;
 int copied=gpu->on_blit(RTT0,4,8,256,RTT1,20,16,256,32,24,4);gpu->sync_guest(RTT1,256,64,64);
 int copy_ok=copied && !memcmp(expected,guest(RTT1),sizeof expected);
 fprintf(stderr,"[KFC-GL-COMPARE] GPU CopyRects %s\n",copy_ok?"PASS":"FAIL");failures+=!copy_ok;
 uint32_t temporary[32*32];for(unsigned y=0;y<32;y++)memcpy(temporary+y*32,expected+y*64,128);
 for(unsigned y=0;y<32;y++)memcpy(expected+(y+16)*64+16,temporary+y*32,128);
 gpu->on_blit(RTT1,0,0,256,RTT1,16,16,256,32,32,4);gpu->sync_guest(RTT1,256,64,64);
 copy_ok=!memcmp(expected,guest(RTT1),sizeof expected);fprintf(stderr,"[KFC-GL-COMPARE] overlapping CopyRects %s\n",copy_ok?"PASS":"FAIL");failures+=!copy_ok;
 for(unsigned i=0;i<64*64;i++)((uint32_t *)guest(TEX_GUEST))[i]=0xFF00FF00;
 for(unsigned y=2;y<10;y++)for(unsigned x=2;x<10;x++)expected[y*64+x]=0xFF00FF00;
 gpu->on_blit(TEX_GUEST,0,0,256,RTT1,2,2,256,8,8,4);gpu->sync_guest(RTT1,256,64,64);
 copy_ok=!memcmp(expected,guest(RTT1),sizeof expected);fprintf(stderr,"[KFC-GL-COMPARE] guest-to-GPU CopyRects %s\n",copy_ok?"PASS":"FAIL");failures+=!copy_ok;

 /* A disjoint guest-only copy uses independent rows and must preserve
  * surrounding pixels and guest pitch. */
 uint32_t copy_src=XBOX_CONTIG_BASE+0x420000, copy_dst=copy_src+0x1000;
 uint32_t *src=(uint32_t *)guest(copy_src), *dst=(uint32_t *)guest(copy_dst);
 for(unsigned i=0;i<64;i++){src[i]=0xFF120000+i;dst[i]=0xFFAABBCC;}
 int direct=gpu->on_blit(copy_src,2,1,32,copy_dst,1,2,32,4,3,4);
 for(unsigned y=0;y<8;y++)for(unsigned x=0;x<8;x++){
  uint32_t want=(y>=2 && y<5 && x>=1 && x<5)?src[(y-1)*8+x+1]:0xFFAABBCC;
  direct &= dst[y*8+x]==want;
 }
 fprintf(stderr,"[KFC-GL-COMPARE] disjoint guest CopyRects %s\n",direct?"PASS":"FAIL");
 failures+=!direct;

 for(int pass=0;pass<2;pass++) {
  nv2a_pb_set_backend(pass?gpu:nv2a_pb_cpu_backend());surf(BUF0,W,H,1,0xFF102030);
  M(0x1B0C,0);M(0x1E60,0);M(0x1E94,0);
  for(unsigned i=0;i<5;i++) {
   float left=24+112*i, right=left+100;
   uint32_t color=i==2?0xFF20E040:i==4?0xFF8844AA:0xFFE02040;
   vb_vertex(0,left,120,color);vb_vertex(1,right,120,color);
   vb_vertex(2,right,360,color);vb_vertex(3,left,360,color);
   vb_arrays();
   if(i!=2)M(0x176C,0x40);
   M(0x17FC,8);M(0x1800,0x00010000);M(0x1800,0x00030002);M(0x17FC,0);
  }
  M(0x0210,BUF1);M(0x0130,0);
  if(pass)gpu->sync_guest(BUF0,W*4,W,H);memcpy(pass?gl:cpu,guest(BUF0),sizeof cpu);
 }
 int stride_ok=compare("constant and array changes",cpu,gl);failures+=!stride_ok;
 if(!stride_ok)for(unsigned i=0;i<5;i++) {
  unsigned at=200*W+55+112*i;
  fprintf(stderr,"[ATTR-TEST] quad %u CPU %08X GL %08X\n",i,cpu[at],gl[at]);
 }
 failures+=cube_case(gpu);
 failures+=reflection_case(gpu);
 failures+=bump_case(gpu);
 failures+=live_mip_case(gpu);
 failures+=surface_reuse_case(gpu);
 failures+=w_depth_case(gpu,0);
 failures+=packed_depth_case(gpu);
 fprintf(stderr,"[KFC-GL-COMPARE] %d cases failed; exact RGB required\n",failures);return failures?1:0;
}
