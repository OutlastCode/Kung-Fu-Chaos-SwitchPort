/* KFC typed executor -> pinned NFS GPU backend. No extra render thread. */
#include "../kernel/nv2a_pb_state.h"
#include "../kernel/kernel.h"
#include "../kernel/kernel_pacing.h"
#include "../kernel/nv2a_backend_common.h"
#include "../kernel/nv2a_backend.h"
#include "../kernel/xbox_memory_layout.h"
#include "../platform/recomp_env.h"
#include "nv2a_gl.h"
#include "../platform/kfc_frame_log.h"
#ifdef __SWITCH__
#include <errno.h>
#include <unistd.h>
#endif
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <SDL.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
static const Nv2aBackend *s_ref;
static int s_failed,s_stopping;
extern void nv2a_gl_release(void);
int kfc_gl_failed(void){return __atomic_load_n(&s_failed,__ATOMIC_ACQUIRE);}
static void fail(const char *message){
 if(kfc_gl_failed())return;
 fprintf(stderr,"[KFC-GL-FATAL] %s\n",message);nv2a_gl_release();
#ifdef __SWITCH__
 extern void kfc_nx_error(const char *);kfc_nx_error(message);
#endif
 __atomic_store_n(&s_failed,1,__ATOMIC_RELEASE);
}
static uint32_t *s_regs;
static uint32_t s_prog[NV2A_VSH_SLOTS][4];
static float s_consts[NV2A_VSH_CONSTANTS][4];
static float s_attr_const[NV2A_RAW_ATTRS][4];
static uint32_t s_pgen=1,s_cgen=1,s_attr_gen=1,s_prev_start=0xFFFFFFFFu,s_prev_slots;
extern uint64_t nv2a_pb_now_ns(void);
extern void nv2a_gl_set_state(const uint32_t *);
extern void nv2a_gl_select_present(uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,int);
extern int nv2a_gl_sync(uint32_t,uint32_t,uint32_t,int);
extern void nv2a_gl_depth_guest_write(uint32_t,uint32_t);
extern int nv2a_gl_copy(uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t);
static uint32_t bpp(void) {
 const struct nv2a_pb_gpu *g=nv2a_pb_gpu_state();
 switch(g->format&15){case 1:case 2:case 3:case 10:case 11:return 2;case 4:case 5:case 6:case 7:case 8:case 12:return 4;case 9:return 1;default:return g->clip_w?g->pitch/g->clip_w:4;}
}
static Nv2aSurface surface(void) {
 const struct nv2a_pb_gpu *g=nv2a_pb_gpu_state();
 Nv2aSurface s={nv2a_pb_dma_resolve(g->color_offset),g->clip_w,g->clip_h,g->pitch,bpp(),1,1,g->clip_x,g->clip_y};return s;
}
static void state(void) {
 const struct nv2a_pb_gpu *g=nv2a_pb_gpu_state();
 s_regs=nv2a_pb_gl_regs();
 s_regs[0x358/4]=((g->color_keep&0xFF000000)?0:0x01000000)|((g->color_keep&0xFF0000)?0:0x10000)|((g->color_keep&0xFF00)?0:0x100)|((g->color_keep&0xFF)?0:1);
 if(!g->clear_rect_set){s_regs[0x1D98/4]=(g->clip_x+g->clip_w-1)<<16|g->clip_x;s_regs[0x1D9C/4]=(g->clip_y+g->clip_h-1)<<16|g->clip_y;}
 nv2a_gl_set_state(s_regs);
}
static void rebuild_combiner(uint32_t gated, int stage_on) {
 const struct nv2a_pb_gpu *g=nv2a_pb_gpu_state();
 const struct nv2a_pb_vsh *v=nv2a_pb_vsh_state();
 s_regs[0x1E60/4]=v->rc_ctl;s_regs[0x288/4]=v->rc_fcw0;s_regs[0x28C/4]=v->rc_fcw1;
 memcpy(s_regs+0xAC0/4,v->rc_cicw,sizeof v->rc_cicw);
 memcpy(s_regs+0xAA0/4,v->rc_aocw,sizeof v->rc_aocw);
 memcpy(s_regs+0x260/4,v->rc_aicw,sizeof v->rc_aicw);
 memcpy(s_regs+0x1E40/4,v->rc_cocw,sizeof v->rc_cocw);
 memcpy(s_regs+0xA60/4,v->rc_f0,sizeof v->rc_f0);
 memcpy(s_regs+0xA80/4,v->rc_f1,sizeof v->rc_f1);
 /* The two methods update disjoint fields in the NV2A shader control. */
 s_regs[0x1E78/4]=(v->other_stage_input&0x0FFFF000u)|(s_regs[0x1E74/4]&0xFFFu);
 s_regs[0x1E70/4]=gated;
 if(!(v->rc_set && (v->rc_ctl&255))) {
  /* KFC's basic path multiplies diffuse by an enabled stage 0, or just
   * diffuse without one. Express that through the existing RC translator. */
  gated=(stage_on && g->tex.valid)?(gated&31):0;
  s_regs[0x1E70/4]=gated;
  unsigned sample=gated!=0;
  s_regs[0x1E60/4]=1;
  s_regs[0xAC0/4]=0x04000000u|((sample?0x08u:0x20u)<<16);
  s_regs[0x260/4]=0x14000000u|((sample?0x18u:0x30u)<<16);
  s_regs[0x1E40/4]=s_regs[0xAA0/4]=0xC0;
  s_regs[0x288/4]=0x0C;s_regs[0x28C/4]=0x1C00;
 }
}
static void clear_bits(uint32_t p) {
 p &= 0xF3;
 if(!p || kfc_gl_failed() || __atomic_load_n(&s_stopping,__ATOMIC_ACQUIRE) || !s_ref || !s_ref->clear)return;state();Nv2aSurface sf=surface();const struct nv2a_pb_vsh *v=nv2a_pb_vsh_state();
 Nv2aRenderState rs={0};rs.zeta_va=(v->zeta_offset?nv2a_pb_dma_resolve(v->zeta_offset):0);
 uint32_t box[4];
 if(!nv2a_clear_box(nv2a_pb_gpu_state(),sf.pitch/(sf.bytes_per_pixel?sf.bytes_per_pixel:4),sf.clip_y+sf.height,box))return;
 s_regs[0x1D98/4]=((box[2]-1)<<16)|box[0];s_regs[0x1D9C/4]=((box[3]-1)<<16)|box[1];
 s_ref->clear(&sf,&rs,p,nv2a_clear_argb(nv2a_pb_gpu_state()),v->zclear);
}

static unsigned attr_bytes(const VertexAttr *a) {
 if(a->type==0 || a->type==NV2A_VTX_CMP)return 4;if(a->type==1 || a->type==5)return a->size*2;if(a->type==2)return a->size*4;if(a->type==4)return a->size;return 0;
}
static unsigned s_vp_rows_checked, s_vp_row_slots, s_vp_audits;
static uint64_t s_texture_hash_bytes;
static unsigned s_texture_hashes;
static uint64_t s_texture_compared_bytes, s_texture_reused_bytes;

static int s_texture_reuse_probe;
static int s_texture_write_audit;
static uint64_t s_texture_write_epoch;

/* Separate low guest RAM and the contiguous allocation aperture. The tiled
 * view aliases contiguous allocations. Untracked ranges and direct guest
 * stores remain unknown. This audit never authorizes skipping a byte check. */
#define TEX_AUDIT_PAGE_SHIFT 12
#define TEX_AUDIT_PAGES (XBOX_CONTIG_SIZE >> TEX_AUDIT_PAGE_SHIFT)
static uint64_t s_texture_write_pages[2][2 * TEX_AUDIT_PAGES];

static int texture_audit_pages(uint32_t va, uint64_t bytes, unsigned *first, unsigned *last)
{
    unsigned domain = 0;
    if (va >= XBOX_TILED_BASE) {
        va -= XBOX_TILED_BASE;
        domain = TEX_AUDIT_PAGES;
    } else if (va >= XBOX_CONTIG_BASE) {
        va -= XBOX_CONTIG_BASE;
        domain = TEX_AUDIT_PAGES;
    }
    if (!bytes || va >= XBOX_CONTIG_SIZE || bytes > XBOX_CONTIG_SIZE - va)
        return 0;
    *first = domain + (va >> TEX_AUDIT_PAGE_SHIFT);
    *last = domain + ((va + (uint32_t)bytes - 1) >> TEX_AUDIT_PAGE_SHIFT);
    return 1;
}

void kfc_gl_note_guest_write(uint32_t va, uint64_t bytes, enum KfcTextureWriter writer)
{
    if (!__atomic_load_n(&s_texture_write_audit, __ATOMIC_RELAXED))
        return;
    unsigned first, last;
    if (!texture_audit_pages(va, bytes, &first, &last))
        return;
    uint64_t epoch = __atomic_add_fetch(&s_texture_write_epoch, 1, __ATOMIC_RELAXED);
    for (unsigned page = first; page <= last; page++) {
        uint64_t *slot = &s_texture_write_pages[writer][page];
        uint64_t previous = __atomic_load_n(slot, __ATOMIC_RELAXED);
        while (previous < epoch &&
               !__atomic_compare_exchange_n(slot, &previous, epoch, 1,
                                            __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    }
}

static unsigned texture_audit_writers(uint32_t va, uint32_t bytes, uint64_t since)
{
    unsigned first, last;
    if (!texture_audit_pages(va, bytes, &first, &last))
        return 0;
    unsigned writers = 0;
    for (unsigned writer = KFC_TEX_FILE; writer <= KFC_TEX_SURFACE; writer++) {
        for (unsigned page = first; page <= last; page++) {
            if (__atomic_load_n(&s_texture_write_pages[writer][page], __ATOMIC_RELAXED) > since) {
                writers |= 1u << writer;
                break;
            }
        }
    }
    return writers;
}

#define TEX_PROBE_SLOTS 64u
static struct {
    uint64_t checked, equal;
    uint32_t va, size;
    unsigned changed, writer_counts[4];
} s_texture_probe[TEX_PROBE_SLOTS];
static uint64_t s_texture_probe_untracked;

static void texture_probe_sample(uint32_t va, uint32_t size, int equal, unsigned writers)
{
    unsigned start = ((va >> 8) ^ (va >> 16) ^ size) & (TEX_PROBE_SLOTS - 1);
    for (unsigned i = 0; i < 4; i++) {
        unsigned slot = (start + i) & (TEX_PROBE_SLOTS - 1);
        if (s_texture_probe[slot].checked &&
            (s_texture_probe[slot].va != va || s_texture_probe[slot].size != size))
            continue;
        s_texture_probe[slot].va = va;
        s_texture_probe[slot].size = size;
        s_texture_probe[slot].checked += size;
        if (equal)
            s_texture_probe[slot].equal += size;
        else {
            s_texture_probe[slot].changed++;
            s_texture_probe[slot].writer_counts[writers]++;
        }
        return;
    }
    s_texture_probe_untracked += size;
}

static void texture_probe_report(unsigned frames, KfcFrameLog *log)
{
    if (!s_texture_reuse_probe)
        return;
    for (unsigned rank = 0; rank < 4; rank++) {
        unsigned best = 0;
        for (unsigned i = 1; i < TEX_PROBE_SLOTS; i++)
            if (s_texture_probe[i].checked > s_texture_probe[best].checked)
                best = i;
        if (!s_texture_probe[best].checked)
            break;
        kfc_frame_log_printf(log, "[KFC-GL-TEX-RANGE] %08X size %u checked %.2f equal %.2f KiB/flip\n",
                s_texture_probe[best].va, s_texture_probe[best].size,
                s_texture_probe[best].checked / (1024.0 * frames),
                s_texture_probe[best].equal / (1024.0 * frames));
        if (s_texture_write_audit)
            kfc_frame_log_printf(log, "[KFC-GL-TEX-WRITER] %08X size %u changed %u page overlap file %u surface %u both %u unknown %u\n",
                s_texture_probe[best].va, s_texture_probe[best].size,
                s_texture_probe[best].changed, s_texture_probe[best].writer_counts[1],
                s_texture_probe[best].writer_counts[2], s_texture_probe[best].writer_counts[3],
                s_texture_probe[best].writer_counts[0]);
        s_texture_probe[best].checked = 0;
    }
    if (s_texture_probe_untracked)
        kfc_frame_log_printf(log, "[KFC-GL-TEX-RANGE] untracked %.2f KiB/flip\n",
                s_texture_probe_untracked / (1024.0 * frames));
    memset(s_texture_probe, 0, sizeof s_texture_probe);
    s_texture_probe_untracked = 0;
}

/* Cache raw guest bytes only for the hash. Always return the original
 * digest, including for palettes, padding and any changed byte. A bounded
 * arena avoids per-texture allocation and keeps memory use predictable. */
#define TEX_SNAPSHOT_SLOTS 1024u
#define TEX_SNAPSHOT_CAPACITY (16u << 20)
#define TEX_SNAPSHOT_LIMIT (1u << 20)
#define TEX_SNAPSHOT_WAYS 4u
typedef struct {
    uint64_t hash, checked_epoch, allocation, last_used;
    uint32_t va, bytes, capacity;
} TextureSnapshot;
static TextureSnapshot s_texture_snapshots[TEX_SNAPSHOT_SLOTS];
static uint64_t s_texture_snapshot_cursor, s_texture_snapshot_access;
static unsigned s_texture_snapshot_wraps;
static uint8_t *s_texture_snapshot_data;
static uint32_t s_texture_snapshot_tail;
static unsigned s_copy_direct,s_copy_staged;
static int s_vp_snapshot_is_guest;

static void vertex_snapshot(Nv2aRawBatch *b, const uint32_t (*prog)[4],
                            const float (*constants)[4], int from_guest)
{
 struct nv2a_gl_vsh_changes dirty;
 nv2a_pb_take_gl_vsh_changes(&dirty);
 int full = !from_guest || !s_vp_snapshot_is_guest;
 if(s_prev_start!=b->vp_start || s_prev_slots!=b->vp_slots ||
    ((full || dirty.program) && memcmp(prog,s_prog,sizeof s_prog))) {
  memcpy(s_prog,prog,sizeof s_prog);
  s_prev_start=b->vp_start;s_prev_slots=b->vp_slots;s_pgen++;
 }
 int constants_changed = 0;
 s_vp_row_slots += NV2A_VSH_CONSTANTS;
 if(full) {
  s_vp_rows_checked += NV2A_VSH_CONSTANTS;
  constants_changed = memcmp(constants,s_consts,sizeof s_consts) != 0;
  if(constants_changed) memcpy(s_consts,constants,sizeof s_consts);
 } else {
  for(unsigned i=0;i<sizeof dirty.rows/sizeof dirty.rows[0];i++) {
   uint64_t rows=dirty.rows[i];
   while(rows) {
    unsigned row=64*i+(unsigned)__builtin_ctzll(rows);
    rows &= rows-1;
    s_vp_rows_checked++;
    if(memcmp(constants[row],s_consts[row],sizeof s_consts[row])) {
     memcpy(s_consts[row],constants[row],sizeof s_consts[row]);
     constants_changed=1;
    }
   }
  }
 }
 if(constants_changed) s_cgen++;
 s_vp_snapshot_is_guest=from_guest;
 static int audit=-1;
 if(audit<0) audit=getenv("KFC_GL_AUDIT_VSH")!=NULL;
 if(audit) {
  ++s_vp_audits;
  if(memcmp(prog,s_prog,sizeof s_prog) || memcmp(constants,s_consts,sizeof s_consts)) {
   fprintf(stderr,"[KFC-GL-VSH] missed transform write at start %u\n",b->vp_start);
   abort();
  }
 }
 b->vp_program=(const uint32_t (*)[4])s_prog;
 b->vp_consts=(const float (*)[4])s_consts;
 b->vp_const_count=NV2A_VSH_CONSTANTS;
 b->vp_prog_gen=s_pgen;
 b->vp_const_gen=s_cgen;
}
/* This optional picture setting recognizes the game's history combiner.
 * It gives the current frame weight one while preserving the submitted
 * draw, the current image's texture coordinates and all other effects. */
static void configure_frame_history(int history_taps)
{
 static int disabled=-1;
 if(disabled<0) {
  const char *setting=getenv("RECOMP_KFC_FRAME_HISTORY");
  disabled=setting && !strcmp(setting,"0");
 }
 if(!disabled || s_regs[0x304/4] || s_regs[0x1E70/4]!=0x00421 ||
    s_regs[0x1E60/4]!=0x00011102 || s_regs[0x288/4]!=0x010C0D00 ||
    s_regs[0x28C/4]!=0x00002080 || !history_taps)
  return;
 static const uint32_t color_in[2]={0x01C9C821,0x01C9CA21};
 static const uint32_t alpha_in[2]={0x11D9D831,0x11D9DA31};
 for(unsigned i=0;i<2;i++) {
  uint32_t output=(12u+i)<<8;
  if(s_regs[0xAC0/4+i]!=color_in[i] || s_regs[0x260/4+i]!=alpha_in[i] ||
     s_regs[0x1E40/4+i]!=output || s_regs[0xAA0/4+i]!=output)
   return;
 }
 s_regs[0xA60/4]=s_regs[0xA60/4+1]=0xFFFFFFFFu;
 static int logged;
 if(!logged) {
  logged=1;
  fprintf(stderr,"[KFC-GL-HISTORY] previous-frame contribution disabled by configuration\n");
 }
}

static unsigned s_combiner_rebuilt, s_combiner_reused, s_combiner_audited;
static uint64_t s_texture_state_gen = 1, s_combiner_state_gen;

static void draw_state(const Nv2aRawBatch *b)
{
 static int enabled = -1, audit, valid;
 static uint32_t revision, blend;
 static uint32_t prior_modes;
 static int basic_texture, prior_stage_on, prior_history_taps;
 if(enabled < 0) {
  const char *setting = getenv("RECOMP_GL_DIRTY_STATE");
  enabled = !setting || strcmp(setting,"0");
  audit = getenv("RECOMP_GL_AUDIT_DRAW_STATE") != NULL;
 }
 state();
 uint32_t current = nv2a_pb_gl_combiner_revision();
 uint32_t current_blend = s_regs[0x304/4];
 int current_texture = nv2a_pb_gpu_state()->tex.valid;
 /* Combiner translation consumes stage modes and the history tap relationship.
  * A new image, sampler filter or wrap doesn't by itself change its code. */
 const struct nv2a_stage *stages=b->stages;
 uint32_t gated=0;
 for(unsigned n=0;n<4;n++){
  /* DOTPRODUCT consumes an earlier stage and has no sampler of its own. */
  unsigned mode=stages[n].raw_mode==17 ? 17u : (unsigned)stages[n].mode;
  gated|=mode<<(5*n);
 }
 int stage_on = !nv2a_pb_tex_regs_set()[3] || (nv2a_pb_tex_regs()[3] & (1u << 30));
 int history_taps = b->tex_va[0] && b->tex_va[1] && b->tex_va[0] == b->tex_va[2] &&
                    b->tex_va[0] != b->tex_va[1];
 int unchanged = enabled && valid && revision == current && prior_modes == gated &&
                 prior_stage_on == stage_on && prior_history_taps == history_taps &&
                 blend == current_blend && basic_texture == current_texture;
 if(unchanged) {
  s_combiner_reused++;
  if(!audit) return;
 } else {
  s_combiner_rebuilt++;
  s_combiner_state_gen++;
 }
 static const unsigned offsets[] = {0x0260,0x0288,0x0A60,0x1E40,0x1E60,0x1E70,0x1E78};
 static const unsigned sizes[] = {8,2,32,8,1,1,1};
 uint32_t saved[53];
 if(unchanged) {
  uint32_t *out = saved;
  for(unsigned i=0;i<sizeof offsets/sizeof *offsets;i++) {
   memcpy(out,s_regs+offsets[i]/4,sizes[i]*sizeof *out);
   out+=sizes[i];
  }
 }
 rebuild_combiner(gated,stage_on);
 configure_frame_history(history_taps);
 if(unchanged) {
  const uint32_t *prior = saved;
  for(unsigned i=0;i<sizeof offsets/sizeof *offsets;i++) {
   if(memcmp(prior,s_regs+offsets[i]/4,sizes[i]*sizeof *prior)) {
    fprintf(stderr,"[KFC-GL-DIRTY-STATE] missed combiner write at %04X\n",offsets[i]);
    abort();
   }
   prior+=sizes[i];
  }
  s_combiner_audited++;
 }
 revision=current;
 blend=current_blend;
 prior_modes=gated;
 prior_stage_on=stage_on;
 prior_history_taps=history_taps;
 basic_texture=current_texture;
 valid=1;
}

/* Keep the original index order. A native 16-bit range reduction avoids
 * widening every index just to find the guest vertex span. Only a range
 * that could be consecutive needs an order check. */
static int index_span(const uint16_t *indices, uint32_t count, uint32_t prim,
                      uint32_t *low, uint32_t *high)
{
 uint16_t lo=UINT16_MAX, hi=0;
 uint32_t i=0;
#if defined(__aarch64__)
 if(count>=8) {
  uint16x8_t mins=vld1q_u16(indices), maxs=mins;
  for(i=8;i<=count-8;i+=8) {
   uint16x8_t values=vld1q_u16(indices+i);
   mins=vminq_u16(mins,values);
   maxs=vmaxq_u16(maxs,values);
  }
  lo=vminvq_u16(mins);
  hi=vmaxvq_u16(maxs);
 }
#endif
 for(;i<count;i++) {
  if(indices[i]<lo)lo=indices[i];
  if(indices[i]>hi)hi=indices[i];
 }
 *low=lo;
 *high=hi;
 if(prim==8 || indices[0]!=lo || (uint32_t)hi-lo+1!=count)
  return 0;
 for(i=1;i<count;i++)
  if(indices[i]!=(uint32_t)lo+i)return 0;
 return 1;
}

static unsigned s_stage_decodes, s_stage_reuses, s_stage_audits;

static const struct nv2a_stage *decoded_stages(const struct nv2a_pb_vsh *v)
{
 static struct nv2a_stage stages[4];
 static uint64_t generation[4];
 static unsigned shader[4];
 static unsigned valid;
 static int cache = -1, audit;
 if(cache < 0) {
  const char *setting = getenv("RECOMP_GL_STAGE_CACHE");
  cache = !setting || strcmp(setting, "0");
  audit = getenv("KFC_GL_AUDIT_STAGE") != NULL;
 }
 const uint32_t *regs = nv2a_pb_tex_regs();
 const uint8_t *set = nv2a_pb_tex_regs_set();
 const uint64_t *current = nv2a_pb_tex_generation();
 const unsigned flags = NV2A_STAGE_MIPS | NV2A_STAGE_PITCH_LINEAR;
 static uint32_t raw_revision;
 uint32_t revision = nv2a_pb_gl_texture_revision();
 if (raw_revision != revision) {
  raw_revision = revision;
  s_texture_state_gen++;
 }
 for(unsigned n = 0; n < 4; n++, regs += 16, set += 16) {
  unsigned mode = v->shader_set ? 32u | ((v->shader_prog >> (5 * n)) & 31u) : 0;
  struct nv2a_stage *stage = &stages[n];
  /* Physical mappings can change without a texture method. Re-resolve
   * the raw addresses before reusing a descriptor. Guest contents are
   * still checked by the renderer on every texture lookup. */
  if(cache && (valid & (1u << n)) && generation[n] == current[n] && shader[n] == mode &&
     stage->offset == (regs[0] ? nv2a_pb_dma_resolve(regs[0]) : 0) &&
     stage->palette == (stage->color == NV2A_TEX_P8 && (regs[8] & ~63u) ?
                        nv2a_pb_dma_resolve(regs[8] & ~63u) : 0)) {
   if(audit) {
    struct nv2a_stage reference;
    nv2a_stage_decode((int)n, regs, set, v->shader_set, v->shader_prog,
                      nv2a_pb_dma_resolve, flags, &reference);
    if(memcmp(&reference, stage, sizeof reference)) {
     fprintf(stderr, "[KFC-GL-STAGE] descriptor %u differs from full decode\n", n);
     abort();
    }
    s_stage_audits++;
   }
   s_stage_reuses++;
   continue;
  }
  nv2a_stage_decode((int)n, regs, set, v->shader_set, v->shader_prog,
                    nv2a_pb_dma_resolve, flags, stage);
  generation[n] = current[n];
  shader[n] = mode;
  valid |= 1u << n;
  s_stage_decodes++;
  s_texture_state_gen++;
 }
 return stages;
}

static void draw(const struct nv2a_pb_draw *d) {
 if(kfc_gl_failed() || __atomic_load_n(&s_stopping,__ATOMIC_ACQUIRE) || !s_ref || !s_ref->draw_raw || !d->idx_count)return;
 const struct nv2a_pb_vsh *v=nv2a_pb_vsh_state();Nv2aRawBatch b={0};uint32_t lo,hi;
 const struct nv2a_stage *stages=decoded_stages(v);b.stages=stages;
 unsigned bump_stages=0;
 for(unsigned n=0;n<4;n++) {
  b.tex_va[n]=stages[n].offset;b.pal_va[n]=stages[n].palette;
 }
 b.texture_state_gen=s_texture_state_gen;
 draw_state(&b);
 b.combiner_state_gen=s_combiner_state_gen;
 uint32_t active=s_regs[0x1E70/4], control=s_regs[0x1E78/4];
 for(unsigned n=0;n<4;n++) {
  unsigned mode=(active>>(5*n))&31;
  const struct nv2a_stage *t=&stages[n];
  int supported_dot=0;
  if(mode==17 && (n==1 || n==2)){
   unsigned input=n==1 ? 0 : (control>>16)&15;
   unsigned mapping=(control>>((n-1)*4))&15;
   supported_dot=input<n && mapping<=3;
  }
  if(mode==12 && n==3){
   supported_dot=((active>>5)&31)==17 && ((active>>10)&31)==17 &&
                 ((control>>20)&15)<3 && ((control>>8)&15)<=3 && t->cube;
  }
  unsigned input=n<2 ? 0 : (control>>(n==2 ? 16 : 20))&15;
  int supported_bump=(mode==6 || mode==7) && n>0 && input<n && t->dims==2 && !t->cube;
  if(supported_bump)bump_stages|=1u<<n;
  if((mode==2 || (mode>=6 && mode<=14) || mode>=17) && !supported_dot && !supported_bump) {
   char message[256];
   snprintf(message,sizeof message,
            "GPU diagnostic stopped: texture mode %u at stage %u (raw %05X, active %05X, other %08X, mapping %08X, fmt3 %08X)",
            mode,n,v->shader_prog,s_regs[0x1E70/4],v->other_stage_input,s_regs[0x1E74/4],s_regs[0x1BC4/4]);
   fail(message);return;
  }
 }
 /* DRAW_ARRAYS and immediate vertices arrive as expanded indices.
  * Preserve their order and avoid an index upload unless topology conversion
  * (quads) or the actual index sequence needs it. */
 int sequential=index_span(d->idx,d->idx_count,d->prim,&lo,&hi);
 b.vertex_count=hi-lo+1;b.index_count=d->idx_count;b.prim=d->prim;
 b.indices=sequential ? NULL : d->idx;
 b.index_base=lo;
 memcpy(b.attr_const,v->inl,sizeof b.attr_const);
 const uint8_t *mem=(const uint8_t *)xbox_GetMemoryOffset();
 const uint8_t *vertices=d->inline_data ? (const uint8_t *)d->inline_buf : mem;
 for(unsigned a=0;a<16;a++) {
  const VertexAttr *at=&d->attr[a];
  if(!at->size || (!d->inline_data && !at->offset))continue;
  unsigned bytes=attr_bytes(at);
  if(!bytes){fprintf(stderr,"[KFC-GL] unsupported vertex type %u\n",at->type);abort();}
  size_t first=(size_t)at->offset+(size_t)lo*at->stride;
  size_t last=(size_t)at->offset+(size_t)hi*at->stride;
  if(d->inline_data && (last>d->inline_bytes || bytes>d->inline_bytes-last)){
   fprintf(stderr,"[KFC-GL] inline vertex outside payload\n");abort();
  }
  if(!at->stride) {
   if(!nv2a_vtx_decode(at->type,at->size,vertices+first,b.attr_const[a]))abort();
   continue;
  }
  b.attr_present|=(uint16_t)(1u<<a);
  b.direct[a].ptr=vertices+first;
  b.direct[a].type=at->type;b.direct[a].size=at->size;b.direct[a].stride=at->stride;
  /* Float inline attributes and native guest layouts go up as stored.
   * Preserve CPU normalization for the other inline formats and CMP. */
  if(at->type!=NV2A_VTX_CMP && (!d->inline_data || at->type==NV2A_VTX_FLOAT))
   b.attr_direct|=(uint16_t)(1u<<a);
  else
   b.attr_decode|=(uint16_t)(1u<<a);
 }
 b.regs=s_regs;b.surface=surface();b.color_va=b.surface.color_va;b.zeta_va=(v->zeta_offset?nv2a_pb_dma_resolve(v->zeta_offset):0);b.aa_sx=b.aa_sy=1;
 /* Stride-zero arrays can change their guest value without an NV2A
  * method write. Compare the final attribute values after decoding. */
 if(memcmp(b.attr_const,s_attr_const,sizeof s_attr_const)) {
  memcpy(s_attr_const,b.attr_const,sizeof s_attr_const);s_attr_gen++;
 }
 b.attr_const_gen=s_attr_gen;
 if(d->program) {
  b.xform=2;b.vp_start=v->start;b.vp_slots=NV2A_VSH_SLOTS;
  vertex_snapshot(&b,v->prog,v->c,1);
 } else if(v->ff_ready && v->ff_composite) {
  uint32_t prog[NV2A_VSH_SLOTS][4]={0};
  float constants[NV2A_VSH_CONSTANTS][4];
  memcpy(constants,v->c,sizeof constants);
  int n=nv2a_ff_build(&v->ff,prog,NV2A_VSH_SLOTS,constants+NV2A_FF_LC_BASE);
  if(!n)abort();
  b.xform=2;b.vp_slots=(uint32_t)n;
  vertex_snapshot(&b,prog,constants,0);
 }
 memcpy(b.vp_offset,v->vp_off,sizeof b.vp_offset);
 s_ref->draw_raw(&b);
 extern int nv2a_gl_status(void);
 extern const char *nv2a_gl_error(void);
 if(nv2a_gl_status()<0){const char *error=nv2a_gl_error();fail(error?error:"GPU context or shader setup failed; see runtime-errors.log");return;}
 static int bump_logged;
 if(!bump_logged && bump_stages){
  bump_logged=1;
  fprintf(stderr,"[KFC-GL-BUMP] bump draw submitted (program %05X, stages %X)\n",
          s_regs[0x1E70/4],bump_stages);
 }
 static int reflection_logged;
 if(!reflection_logged && ((s_regs[0x1E70/4]>>15)&31)==12){
  reflection_logged=1;
  fprintf(stderr,"[KFC-GL-DOT] specular cube draw submitted (program %05X, control %08X)\n",
          s_regs[0x1E70/4],s_regs[0x1E78/4]);
 }
}
static void flip(uint32_t off, uint32_t pitch)
{
    if (kfc_gl_failed()) return;
    const struct nv2a_pb_present *p = nv2a_pb_present_state();
    nv2a_gl_select_present(nv2a_pb_dma_resolve(off), p->w, p->h, pitch,
                           p->w ? pitch / p->w : 4, p->field);
    if (s_ref && s_ref->flip) s_ref->flip();
}
static void sync_guest(uint32_t off,uint32_t pitch,uint32_t w,uint32_t h){if(kfc_gl_failed() || __atomic_load_n(&s_stopping,__ATOMIC_ACQUIRE))return;(void)h;nv2a_gl_sync(nv2a_pb_dma_resolve(off),pitch,w?pitch/w:4,0);}
static int blit(uint32_t src,uint32_t sx,uint32_t sy,uint32_t sp,uint32_t dst,uint32_t dx,uint32_t dy,uint32_t dp,uint32_t w,uint32_t h,uint32_t bits) {
 if(kfc_gl_failed() || __atomic_load_n(&s_stopping,__ATOMIC_ACQUIRE))return 0;
 src=nv2a_pb_dma_resolve(src);dst=nv2a_pb_dma_resolve(dst);
 if(nv2a_gl_copy(src,sx,sy,dst,dx,dy,w,h))return 1;
 nv2a_gl_sync(src,sp,bits,0);nv2a_gl_sync(dst,dp,bits,0);
 uint8_t *mem=(uint8_t *)xbox_GetMemoryOffset();
 size_t row=(size_t)w*bits;
 uint64_t first_src=(uint64_t)src+(uint64_t)sy*sp+(uint64_t)sx*bits;
 uint64_t first_dst=(uint64_t)dst+(uint64_t)dy*dp+(uint64_t)dx*bits;
 uint64_t end_src=first_src+(h ? (uint64_t)(h-1)*sp+row : 0);
 uint64_t end_dst=first_dst+(h ? (uint64_t)(h-1)*dp+row : 0);
 uint64_t limit=(uint64_t)XBOX_CONTIG_BASE+XBOX_CONTIG_SIZE;
 /* Disjoint ranges within the canonical contiguous window cannot alias.
  * Retain staging for overlapping rectangles and other guest mirrors. */
 if(first_src>=XBOX_CONTIG_BASE && first_dst>=XBOX_CONTIG_BASE &&
    end_src<=limit && end_dst<=limit && (end_src<=first_dst || end_dst<=first_src)) {
  for(uint32_t y=0;y<h;y++)
   memcpy(mem+first_dst+(size_t)y*dp,mem+first_src+(size_t)y*sp,row);
  s_copy_direct++;
 } else {
  uint8_t *tmp=malloc(row*h);
  if(!tmp)abort();
  for(uint32_t y=0;y<h;y++)memcpy(tmp+(size_t)y*row,mem+first_src+(size_t)y*sp,row);
  for(uint32_t y=0;y<h;y++)memcpy(mem+first_dst+(size_t)y*dp,tmp+(size_t)y*row,row);
  free(tmp);
  s_copy_staged++;
 }
 if(first_dst<=UINT32_MAX)
  kfc_gl_note_guest_write((uint32_t)first_dst,end_dst-first_dst,KFC_TEX_SURFACE);
 nv2a_gl_depth_guest_write((uint32_t)first_dst,(uint32_t)(end_dst-first_dst));
 nv2a_gl_sync(dst,dp,bits,1);
 return 1;
}
static void poll(void) {
 if(__atomic_load_n(&s_stopping,__ATOMIC_ACQUIRE)==1){nv2a_gl_release();__atomic_store_n(&s_stopping,2,__ATOMIC_RELEASE);}
}
int kfc_gl_shutdown(void) {
 if(kfc_gl_failed())return 1;
 __atomic_store_n(&s_stopping,1,__ATOMIC_RELEASE);
 for(unsigned i=0;i<2000;i++) {if(__atomic_load_n(&s_stopping,__ATOMIC_ACQUIRE)==2)return 1;SDL_Delay(1);}
 return 0;
}
static const struct nv2a_pb_backend s_adapter={.on_clear=clear_bits,.on_draw=draw,.on_flip=flip,.on_poll=poll,.writes_back=1,.sync_guest=sync_guest,.on_blit=blit};
void nv2a_backend_register(const Nv2aBackend *b){s_ref=b;nv2a_pb_set_backend(b?&s_adapter:NULL);}
uint32_t nv2a_pb_resolve(uint32_t off){return nv2a_pb_dma_resolve(off);}
int nv2a_backend_decode_texture(const Nv2aTexture *t,uint32_t *out){nv2a_tex_decode((const uint8_t *)xbox_GetMemoryOffset()+t->offset,t->color,t->width,t->height,t->pitch,1,NULL,0,out);return 1;}
int xbox_video_widescreen(void){return nv2a_host_pad(640,480)!=0;}
void xbox_vblank_report(double dt,char *buf,size_t n){(void)dt;snprintf(buf,n,"interrupt pacing is not FPS");}
void kfc_gl_register_from_env(void){const char *s=recomp_env(RENV_PB_BACKEND);if(s && !strcmp(s,"gl"))nv2a_gl_install();}

static int compare_ns(const void *a,const void *b){uint64_t x=*(const uint64_t *)a,y=*(const uint64_t *)b;return x>y?1:x<y?-1:0;}
void nv2a_host_frame_presented(uint32_t width,uint32_t height) {
 static uint64_t start,previous,previous_cpu,intervals[1024];static unsigned frames,count,dropped;
 static struct nv2a_pb_work previous_work;
 static int have_work;
#ifdef __SWITCH__
 extern uint64_t kfc_nx_guest_main_cpu_ns(void);
 static uint64_t previous_guest_cpu;
#endif
 uint64_t now=nv2a_pb_now_ns();
 if(!start) {
  start=now;
  previous_cpu=xbox_ThreadCpuNs();
#ifdef __SWITCH__
  previous_guest_cpu=kfc_nx_guest_main_cpu_ns();
#endif
  have_work=nv2a_pb_work_snapshot(&previous_work);
 }
 if(previous){if(count<1024)intervals[count++]=now-previous;else dropped++;}previous=now;frames++;
 if(now-start>=5000000000ull){
  KfcFrameLog *log=NULL;
#ifdef __SWITCH__
  static KfcFrameLog buffer;
  static int batch=-1;
  static uint64_t last_collect,last_write;
  static size_t last_written,last_length;
  static int last_truncated;
  if(batch<0) {
   const char *setting=getenv("RECOMP_GL_BATCH_LOG");
   batch=!setting || strcmp(setting,"0");
  }
  if(batch) {
   log=&buffer;
   log->length=0;
   log->truncated=0;
  }
#endif
  uint64_t cpu=xbox_ThreadCpuNs();
  qsort(intervals,count,sizeof intervals[0],compare_ns);
  double median=count?(intervals[(count-1)/2]/1e6):0,p95=count?(intervals[(count-1)*95/100]/1e6):0,p99=count?(intervals[(count-1)*99/100]/1e6):0;
  kfc_frame_log_printf(log,"[KFC-GL] %.2f presented flips/s; interval median %.3f p95 %.3f p99 %.3f ms; samples %u dropped %u; target %ux%u\n",frames*1e9/(double)(now-start),median,p95,p99,count,dropped,width,height);
  nv2a_gl_collect_surface_work(frames, log);
  kfc_frame_log_printf(log,"[KFC-GL-VSH] constant rows checked %u/%u shadow audits %u\n",
          s_vp_rows_checked,s_vp_row_slots,s_vp_audits);
  s_vp_rows_checked=s_vp_row_slots=s_vp_audits=0;
  if(s_stage_decodes || s_stage_reuses)
   kfc_frame_log_printf(log,"[KFC-GL-STAGE] decodes %u reuses %u audits %u\n",
           s_stage_decodes,s_stage_reuses,s_stage_audits);
  s_stage_decodes=s_stage_reuses=s_stage_audits=0;
  if(s_combiner_rebuilt || s_combiner_reused)
   kfc_frame_log_printf(log,"[KFC-GL-DIRTY-STATE] combiner rebuilds %u skips %u audits %u\n",
                        s_combiner_rebuilt,s_combiner_reused,s_combiner_audited);
  s_combiner_rebuilt=s_combiner_reused=s_combiner_audited=0;
  kfc_frame_log_printf(log,"[KFC-GL-HASH] texture checks %u input %.2f KiB/flip\n",
          s_texture_hashes,s_texture_hash_bytes/(1024.0*frames));
  if(s_texture_compared_bytes || s_texture_reused_bytes || s_texture_snapshot_wraps)
   kfc_frame_log_printf(log,"[KFC-GL-TEX-SNAPSHOT] checked %.2f KiB/flip avoided hash %.2f KiB/flip arena %.2f MiB wraps %u\n",
           s_texture_compared_bytes/(1024.0*frames),s_texture_reused_bytes/(1024.0*frames),
           s_texture_snapshot_tail/(1024.0*1024.0),s_texture_snapshot_wraps);
  texture_probe_report(frames, log);
  s_texture_hashes=0;s_texture_hash_bytes=0;
  s_texture_compared_bytes=s_texture_reused_bytes=0;s_texture_snapshot_wraps=0;
  if(s_copy_direct || s_copy_staged) {
   kfc_frame_log_printf(log,"[KFC-GL-COPY] guest fallback direct %u staged %u\n",s_copy_direct,s_copy_staged);
   s_copy_direct=s_copy_staged=0;
  }
  struct nv2a_pb_work current;
  int work=nv2a_pb_work_snapshot(&current);
  if(work && have_work && current.walk>=previous_work.walk && current.draw>=previous_work.draw) {
   uint64_t walked=current.walk-previous_work.walk;
   uint64_t outside=now-start>walked ? now-start-walked : 0;
   double scale=1e6*frames;
   kfc_frame_log_printf(log,"[KFC-GL-WORK] flips %u walk wall %.3f ms/flip draw callback %.3f ms/flip outside walk %.3f ms/flip methods %.0f/flip bulk indices %.0f words/flip bulk transform %.0f words/flip\n",
           frames,walked/scale,(current.draw-previous_work.draw)/scale,outside/scale,
           (double)(current.methods-previous_work.methods)/frames,
           (double)(current.bulk_index_words-previous_work.bulk_index_words)/frames,
           (double)(current.bulk_transform_words-previous_work.bulk_transform_words)/frames);
  }
  uint32_t packets[NV2A_PB_PACKET_GROUPS], words[NV2A_PB_PACKET_GROUPS];
  nv2a_pb_packet_window(packets, words);
  if(packets[0] || packets[1] || packets[2] || packets[3] ||
     packets[4] || packets[5] || packets[6] || packets[7]) {
   static const char *const names[] = {"indices","inline/arrays","transform","texture",
                                      "combiner","raster/target","2D","other"};
   kfc_frame_log_printf(log,"[KFC-PB-PACKETS] packet headers and declared words");
   for(unsigned i=0;i<NV2A_PB_PACKET_GROUPS;i++)
    kfc_frame_log_printf(log," %s %u/%u",names[i],packets[i],words[i]);
   kfc_frame_log_printf(log,"\n");
  }
  if(work && have_work && current.bulk_inline_words != previous_work.bulk_inline_words)
   kfc_frame_log_printf(log,"[KFC-PB-INLINE] bulk words %.0f/flip\n",
                       (double)(current.bulk_inline_words-previous_work.bulk_inline_words)/frames);
  if(work)previous_work=current;
  have_work=work;
  /* Same executor thread as the walker. CPU time excludes time when it
   * sleeps or is descheduled. It is independent of GPU execution time. */
  if(cpu && previous_cpu && cpu>=previous_cpu)
   kfc_frame_log_printf(log,"[KFC-GL-CPU] executor %.3f CPU ms/flip, %.1f%% of interval\n",
           (cpu-previous_cpu)/(1e6*frames),100.0*(cpu-previous_cpu)/(now-start));
  else if(!cpu) {
   static int unavailable;
   if(!unavailable++)kfc_frame_log_printf(log,"[KFC-GL-CPU] executor CPU clock unavailable\n");
  }
  previous_cpu=cpu;
#ifdef __SWITCH__
  uint64_t guest_cpu=kfc_nx_guest_main_cpu_ns();
  if(guest_cpu && previous_guest_cpu && guest_cpu>=previous_guest_cpu)
   kfc_frame_log_printf(log,"[KFC-GUEST-CPU] main %.3f CPU ms/flip, %.1f%% of interval\n",
           (guest_cpu-previous_guest_cpu)/(1e6*frames),
           100.0*(guest_cpu-previous_guest_cpu)/(now-start));
  previous_guest_cpu=guest_cpu;
#endif
#ifdef __SWITCH__
  if(log) {
   kfc_frame_log_printf(log,"[KFC-GL-REPORT] previous collection %.3f ms SD write %.3f ms bytes %zu/%zu truncated %d\n",
                        last_collect/1e6,last_write/1e6,last_written,last_length,last_truncated);
   uint64_t before_write=nv2a_pb_now_ns();
   last_collect=before_write-now;
   last_length=log->length;
   last_truncated=log->truncated;
   last_written=0;
   while(last_written<last_length) {
    ssize_t result=write(fileno(stderr),log->data+last_written,last_length-last_written);
    if(result<0 && errno==EINTR)continue;
    if(result<=0)break;
    last_written+=(size_t)result;
   }
   last_write=nv2a_pb_now_ns()-before_write;
  }
#endif
  start=now;frames=count=dropped=0;
 }
}
uint64_t kfc_gl_texture_hash(uint32_t va,uint32_t bytes)
{
 const uint8_t *guest=(const uint8_t *)xbox_GetMemoryOffset()+va;
 static int initialized;
 if(!initialized) {
  initialized=1;
  const char *setting=getenv("RECOMP_GL_TEX_SNAPSHOT");
  const char *probe=getenv("RECOMP_GL_DRAW_REUSE_PROBE");
  const char *audit=getenv("RECOMP_GL_TEX_AUDIT");
  int enabled=audit && !strcmp(audit,"1");
  __atomic_store_n(&s_texture_write_audit,enabled,__ATOMIC_RELAXED);
  s_texture_reuse_probe=enabled || (probe && !strcmp(probe,"1"));
  if(!setting || strcmp(setting,"0"))
   s_texture_snapshot_data=malloc(TEX_SNAPSHOT_CAPACITY);
 }
 if(s_texture_snapshot_data && bytes>=256 && bytes<=TEX_SNAPSHOT_LIMIT) {
  uint32_t key=va^(bytes*0x9E3779B1u);
  key^=key>>16;key*=0x7FEB352Du;key^=key>>15;
  unsigned set = key & (TEX_SNAPSHOT_SLOTS / TEX_SNAPSHOT_WAYS - 1u);
  TextureSnapshot *ways = s_texture_snapshots + set * TEX_SNAPSHOT_WAYS;
  TextureSnapshot *slot = NULL;
  int hit = 0;
  for (unsigned way = 0; way < TEX_SNAPSHOT_WAYS; way++) {
   TextureSnapshot *entry = ways + way;
   /* A wrap only expires allocations actually overlapped by newer ones.
    * Count the unused end of the arena as consumed when crossing it. */
   if (entry->capacity && s_texture_snapshot_cursor - entry->allocation > TEX_SNAPSHOT_CAPACITY) {
    entry->capacity = entry->bytes = 0;
    entry->last_used = 0;
   }
   if (entry->va == va && entry->bytes == bytes) {
    slot = entry;
    hit = 1;
    break;
   }
   if (!slot || entry->last_used < slot->last_used)
    slot = entry;
  }
  slot->last_used = ++s_texture_snapshot_access;
  uint32_t offset = (uint32_t)slot->allocation & (TEX_SNAPSHOT_CAPACITY - 1u);
  uint64_t epoch=s_texture_write_audit
    ? __atomic_load_n(&s_texture_write_epoch,__ATOMIC_RELAXED) : 0;
  if(hit) {
   s_texture_compared_bytes+=bytes;
   int equal=memcmp(guest,s_texture_snapshot_data+offset,bytes)==0;
   if(s_texture_reuse_probe) {
    unsigned writers=!equal && s_texture_write_audit
      ? texture_audit_writers(va,bytes,slot->checked_epoch) : 0;
    texture_probe_sample(va,bytes,equal,writers);
   }
   slot->checked_epoch=epoch;
   if(equal) {
    s_texture_reused_bytes+=bytes;
    return slot->hash;
   }
  } else if(slot->capacity < bytes) {
   uint32_t space = (bytes + 15u) & ~15u;
   offset = (uint32_t)s_texture_snapshot_cursor & (TEX_SNAPSHOT_CAPACITY - 1u);
   if (space > TEX_SNAPSHOT_CAPACITY - offset) {
    s_texture_snapshot_cursor += TEX_SNAPSHOT_CAPACITY - offset;
    offset = 0;
   }
   if (!offset && s_texture_snapshot_cursor)
    s_texture_snapshot_wraps++;
   slot->allocation = s_texture_snapshot_cursor;
   slot->capacity = space;
   s_texture_snapshot_cursor += space;
   s_texture_snapshot_tail = offset + space;
  }
  uint8_t *saved=s_texture_snapshot_data+offset;
  memcpy(saved,guest,bytes);
  s_texture_hashes++;s_texture_hash_bytes+=bytes;
  uint64_t hash=nv2a_tex_hash(saved,bytes,NV2A_TEX_HASH_SEED);
  slot->hash=hash;
  slot->va=va;
  slot->bytes=bytes;
  slot->checked_epoch=epoch;
  return hash;
 }
 s_texture_hashes++;s_texture_hash_bytes+=bytes;
 return nv2a_tex_hash(guest,bytes,NV2A_TEX_HASH_SEED);
}

uint32_t kfc_gl_texture_extent(uint32_t color,uint32_t w,uint32_t h,uint32_t pitch){return nv2a_tex_extent(color,w,h,pitch,1);}
