/*
 * nv2a_gl.c -- an OpenGL 3.3 core renderer for the pushbuffer executor.
 *
 * Registered as the executor's back end (nv2a_backend.h, draw_raw). The
 * executor decodes the pushbuffer, gathers vertices and keeps the method
 * shadow; this file turns that state into GL:
 *
 *   surfaces   one framebuffer object per colour-surface address, rows
 *              top-first like guest memory. A texture whose address is a
 *              surface samples the FBO directly -- render-to-texture never
 *              round-trips through guest memory.
 *   textures   decoded from guest memory by the executor's own decoder
 *              (swizzled, linear, DXT), cached by address and format, and
 *              re-uploaded when a sampled hash of the bytes changes.
 *   shaders    vertex programs and the fixed-function transform (gl_vsh.c),
 *              register combiners and texture modes (gl_psh.c), linked in
 *              pairs and cached by what generated them.
 *   state      blend, depth, stencil, cull and colour mask straight from the
 *              method shadow; alpha test in the fragment shader.
 *
 * Everything runs on the executor's thread, which is where the GL context is
 * created (lazily, on the first call) and where the window is presented and
 * its events pumped, on flip.
 *
 * Runtime switches:
 *   RECOMP_GL_DUMP=<prefix>[,every]  write presented frames as BMP
 *   RECOMP_GL_TRACE=1                shader sources and link errors
 *   RECOMP_GL_WATCH=<hex va>         state, vertices and pixels read back for
 *                                    the first draws into / sampling that VA
 *   RECOMP_GL_SCALE=<k>              render surfaces at k times the title's
 *                                    resolution, fractions allowed (1.5;
 *                                    0.5..4, default 1)
 *   RECOMP_GL_SHARED_Z=0             depth buffer per colour surface instead of
 *                                    per zeta address (the old behaviour)
 */
#include "nv2a_gl.h"
#include "../platform/kfc_frame_log.h"
#include "gl_api.h"
#include "gl_zeta.h"
#include "gl_psh.h"
#include "gl_vsh.h"
#include "../kernel/nv2a_backend.h"
#include "../kernel/nv2a_backend_common.h"
#include "../kernel/nv2a_pb_state.h"
#include "../kernel/xbox_memory_layout.h"

#include <SDL.h>
#include <fenv.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

extern ptrdiff_t xbox_GetMemoryOffset(void);

int nv2a_gl_adopt_window(void **win, void **ctx);
int nv2a_gl_draw_placeholder(void);
int nv2a_gl_screen_size(int *w, int *h);
static SDL_Window   *s_win;
static SDL_GLContext s_ctx;
static int           s_state;           /* 0 untried, 1 ready, -1 failed */
static const char   *s_error;
static int           s_trace;
static GLenum        s_present_filter = GL_NEAREST;
static int           s_finish = -1;      /* RECOMP_GL_FINISH */

static int           s_new_obj;          /* this operation uses something new */

/* RECOMP_GL_FINISH: wait for the GPU after every operation, so a hard GPU
 * hang happens at the operation that causes it. Only operations that touch
 * something new (a shader just compiled, a surface or texture just made)
 * are logged -- the rest is thousands of lines a frame, far too slow for a
 * synchronous log on an SD card. */
static void gl_step_done(const char *what)
{
    int upload = what[0] == 't';          /* "texture upload": part of a draw */
    if (s_finish < 0)
        s_finish = getenv("RECOMP_GL_FINISH") != NULL;
    if (s_finish) {
        glFinish();
        if (s_new_obj)
            fprintf(stderr, "  [GL] %s done\n", what);
        else if (what[0] == 's') {        /* "swap": one line a frame, a heartbeat */
            static unsigned swaps;
            fprintf(stderr, "  [GL] frame %u swapped\n", ++swaps);
        }
    }
    if (!upload)
        s_new_obj = 0;                    /* the draw that uses it reports too */
}
static GLuint        s_vao, s_vbo;
/* Geometry streaming uses the existing executor and VAO. The SCDA GL
 * approach keeps one coherent allocation in four fenced segments. */
#define RING_SEGMENTS 4u
#define RING_SEGMENT_BYTES (8u << 20)
#define GEOMETRY_SLOTS 64u
#define GEOMETRY_SLOT_BYTES (128u << 10)
/* During gameplay the resident cache can take over the final segment
 * after streaming has left it and the GPU has finished reading it. */
#define GEOMETRY_SEGMENT (RING_SEGMENTS - 1u)
#define GEOMETRY_RING_BASE (GEOMETRY_SEGMENT * RING_SEGMENT_BYTES)
_Static_assert(GEOMETRY_SLOTS * GEOMETRY_SLOT_BYTES == RING_SEGMENT_BYTES,
               "resident geometry must fit in one streaming segment");
static enum { GEOMETRY_OFF, GEOMETRY_MATCH, GEOMETRY_EARLY } s_geometry_mode;
static int s_geometry_active, s_state_reuse;
static unsigned s_level_effects_opened;
static void geometry_release(void);
static int geometry_activate(void);
#define RING_REUSE_TIMEOUT_NS 2000000ull
static struct {
    GLsizeiptr cap, off;
    uint8_t *mapped;
    unsigned segment;
    GLsync fences[RING_SEGMENTS];
} s_vring = { .cap = 16 << 20 };
static unsigned s_ring_persistent_draws, s_ring_rotations;
static uint64_t s_ring_wait_ns;
static void ring_init(void);
static const uint32_t *s_regs;          /* the executor's method shadow */
static uint32_t      s_frame;
/* Sparse asynchronous timestamp pairs. Read only completed results several
 * flips later. Scene spans can include GPU idle time while the CPU submits. */
enum { GPU_SCENE_START, GPU_SCENE_END, GPU_DEPTH_START, GPU_DEPTH_END,
       GPU_DEPTH2_START, GPU_DEPTH2_END,
       GPU_PRESENT_START, GPU_PRESENT_END, GPU_QUERY_COUNT };
#define GPU_TIMING_SLOTS 4
typedef struct {
    GLuint query[GPU_QUERY_COUNT];
    uint32_t submitted;
    int pending, depth, extra_packs;
} GpuTimingSlot;
static GpuTimingSlot s_gpu_timing[GPU_TIMING_SLOTS], *s_gpu_timing_current;
static unsigned s_gpu_timing_period, s_gpu_timing_next;
static uint64_t s_present_wall;
static unsigned s_gpu_samples, s_gpu_depth_samples, s_gpu_skipped, s_gpu_invalid;
static uint64_t s_gpu_scene_ns, s_gpu_depth_ns, s_gpu_present_ns, s_gpu_scene_max;
static unsigned s_gpu_two_packs, s_gpu_extra_packs;
static uint64_t s_gpu_two_packs_ns;

static void gpu_timing_init(void)
{
    const char *value = getenv("RECOMP_GL_GPU_TIMING");
#ifdef __SWITCH__
    unsigned period = value ? (unsigned)strtoul(value, NULL, 10) : 32;
#else
    unsigned period = value ? (unsigned)strtoul(value, NULL, 10) : 0;
#endif
    if (!period)
        return;
    GLint bits = 0;
    if (glGenQueries && glDeleteQueries && glQueryCounter && glGetQueryiv &&
        glGetQueryObjectiv && glGetQueryObjectui64v)
        glGetQueryiv(GL_TIMESTAMP, GL_QUERY_COUNTER_BITS, &bits);
    if (bits <= 0) {
        fprintf(stderr, "[KFC-GL-GPU] timestamp queries unavailable\n");
        return;
    }
    for (unsigned i = 0; i < GPU_TIMING_SLOTS; i++) {
        glGenQueries(GPU_QUERY_COUNT, s_gpu_timing[i].query);
        for (unsigned q = 0; q < GPU_QUERY_COUNT; q++) {
            if (s_gpu_timing[i].query[q])
                continue;
            for (unsigned j = 0; j <= i; j++)
                glDeleteQueries(GPU_QUERY_COUNT, s_gpu_timing[j].query);
            memset(s_gpu_timing, 0, sizeof s_gpu_timing);
            fprintf(stderr, "[KFC-GL-GPU] timestamp query allocation failed\n");
            return;
        }
    }
    s_gpu_timing_period = period < 8 ? 8 : period;
    fprintf(stderr, "[KFC-GL-GPU] timestamps %d bits, one frame in %u\n",
            bits, s_gpu_timing_period);
}

static void gpu_timing_scene_begin(void)
{
    if (!s_gpu_timing_period || s_gpu_timing_current || s_frame % s_gpu_timing_period)
        return;
    GpuTimingSlot *slot = &s_gpu_timing[s_gpu_timing_next];
    if (slot->pending)
        return;
    slot->depth = slot->extra_packs = 0;
    s_gpu_timing_current = slot;
    glQueryCounter(slot->query[GPU_SCENE_START], GL_TIMESTAMP);
}

static void gpu_timing_poll(void)
{
    if (!s_gpu_timing_period || (s_frame & 7u))
        return;
    for (unsigned i = 0; i < GPU_TIMING_SLOTS; i++) {
        GpuTimingSlot *slot = &s_gpu_timing[i];
        if (!slot->pending || s_frame - slot->submitted < 4)
            continue;
        GLint ready = 0;
        glGetQueryObjectiv(slot->query[GPU_PRESENT_END], GL_QUERY_RESULT_AVAILABLE, &ready);
        if (!ready)
            continue;
        uint64_t ts[GPU_QUERY_COUNT] = {0};
        for (unsigned q = 0; q < GPU_QUERY_COUNT; q++) {
            if (q >= GPU_DEPTH_START && q <= GPU_DEPTH2_END &&
                slot->depth <= (int)(q - GPU_DEPTH_START) / 2)
                continue;
            glGetQueryObjectui64v(slot->query[q], GL_QUERY_RESULT, &ts[q]);
        }
        slot->pending = 0;
        if (!ts[GPU_PRESENT_END] || ts[GPU_SCENE_END] < ts[GPU_SCENE_START] ||
            ts[GPU_PRESENT_END] < ts[GPU_PRESENT_START] ||
            (slot->depth && ts[GPU_DEPTH_END] < ts[GPU_DEPTH_START]) ||
            (slot->depth >= 2 && ts[GPU_DEPTH2_END] < ts[GPU_DEPTH2_START])) {
            s_gpu_invalid++;
            continue;
        }
        uint64_t scene = ts[GPU_SCENE_END] - ts[GPU_SCENE_START];
        s_gpu_scene_ns += scene;
        s_gpu_present_ns += ts[GPU_PRESENT_END] - ts[GPU_PRESENT_START];
        if (scene > s_gpu_scene_max)
            s_gpu_scene_max = scene;
        if (slot->depth) {
            s_gpu_depth_ns += ts[GPU_DEPTH_END] - ts[GPU_DEPTH_START];
            s_gpu_depth_samples++;
        }
        if (slot->depth >= 2) {
            s_gpu_two_packs++;
            s_gpu_two_packs_ns += (ts[GPU_DEPTH_END] - ts[GPU_DEPTH_START]) +
                                  (ts[GPU_DEPTH2_END] - ts[GPU_DEPTH2_START]);
        }
        s_gpu_extra_packs += slot->extra_packs;
        s_gpu_samples++;
    }
}

/* Hitch accounting (gl_flip logs frames over 50 ms): per frame, programs
 * compiled and textures uploaded, and the time spent on each. */
static uint32_t s_hz_progs, s_hz_texs, s_hz_draws;
static uint64_t s_upload_decoded, s_upload_decode_skips;
static uint64_t s_hz_prog_ns, s_hz_tex_ns, s_hz_tex_bytes;
static uint64_t hz_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static GLuint        s_cur_prog;         /* what glUseProgram last got */
enum {
    STATE_SCISSOR = 1u << 0,
    STATE_COLOR = 1u << 1,
    STATE_DEPTH_MASK = 1u << 2,
    STATE_STENCIL = 1u << 3,
    STATE_BLEND = 1u << 4,
    STATE_DEPTH = 1u << 5,
    STATE_CULL = 1u << 6,
    STATE_CLAMP = 1u << 7,
    STATE_ALL = 0xFFu,
};
static void state_dirty(unsigned fields);
/* Last sampler state set on a GL texture (bind_stage). */
typedef struct { GLuint id; uint32_t key, cube_addr, cube_control; } TexParam;
#define TEX_PARAM_SLOTS 4096
static TexParam s_tex_param[TEX_PARAM_SLOTS];
static void tex_param_forget(GLuint id)
{
    TexParam *tp = &s_tex_param[id % TEX_PARAM_SLOTS];
    if (tp->id == id)
        tp->id = 0;
}

/* Texture bindings per unit and target. Select the unit only when a
 * binding or sampler/image update actually reaches GL. */
static int    s_active_unit = -1;
static int    s_stage;
static GLuint s_bound[2][4];
static unsigned s_bound_known[2];
static uint32_t s_unit_switches, s_draw_arrays, s_draw_indexed, s_ring_maps;
static uint64_t s_index_bytes;
static unsigned s_sync_reads, s_sync_writes;
static uint64_t s_sync_bytes, s_sync_ns;
static unsigned s_uniform_calls, s_uniform_slots, s_sampler_skips;
static unsigned s_combiner_decodes, s_combiner_candidates;
static unsigned s_vpc_prefix, s_vpc_old_prefix;
static unsigned s_raster_calls, s_raster_slots;
static unsigned s_draw_sequence, s_draw_samples;
static uint64_t s_target_sample_ns, s_state_sample_ns, s_geometry_sample_ns, s_submit_sample_ns;
typedef struct {
    uint64_t texture, verification, ownership, copy, decode, index, ring;
    uint64_t unused_span_values, verify_geometry;
} GlDrawDetail;
static GlDrawDetail s_draw_detail_total;
static GlDrawDetail *s_texture_sample;  /* valid only during sampled stage binding */
static unsigned s_draw_detail_samples;
static int s_draw_detail;
static int s_cmp_simd, s_cmp_reuse, s_cmp_raw, s_draw_reuse_probe;
static uint64_t s_cmp_raw_values;
static unsigned s_cmp_raw_draws;
static uint64_t s_ring_epoch = 1;
static uint64_t s_texture_binding_epoch;
static int s_preparing_ordinary_textures;  /* cleared by live surface/depth sampling */
static void tex_bind_forget(void)
{
    s_active_unit = -1;
    s_bound_known[0] = s_bound_known[1] = 0;
    s_texture_binding_epoch++;
}
static void activate_stage(void)
{
    if (s_active_unit != s_stage) {
        glActiveTexture(GL_TEXTURE0 + (GLenum)s_stage);
        s_active_unit = s_stage;
        s_unit_switches++;
    }
}
static void bind_texture(GLenum target, GLuint tex)
{
    unsigned type = target == GL_TEXTURE_CUBE_MAP;
    unsigned bit = 1u << s_stage;
    if ((s_bound_known[type] & bit) && s_bound[type][s_stage] == tex)
        return;
    activate_stage();
    glBindTexture(target, tex);
    s_bound[type][s_stage] = tex;
    s_bound_known[type] |= bit;
}

static void bind_tex(GLuint tex) { bind_texture(GL_TEXTURE_2D, tex); }
static void edit_texture(GLenum target, GLuint tex)
{
    activate_stage();
    bind_texture(target, tex);
}

/* ── Surfaces ──────────────────────────────────────────────────────── */

/* w, h are the surface in the title's pixels (anti-aliasing included) --
 * what the shaders, clip rectangles and texture lookups work in. pw, ph are
 * the GL storage: w, h times the render scale. */
typedef struct {
    uint32_t va, w, h, pw, ph, pitch, bpp;
    GLuint   fbo, tex, ds;
    GLuint   ds_on;                     /* depth object attached now */
    int      ds_is_texture, ds_reciprocal;
    uint32_t used;
    uint32_t aa_sx, aa_sy;
    struct nv2a_rt_own ownership;
    uint64_t revision;
} GlSurf;

/* Depth buffers belong to the title's zeta address, not to a colour surface:
 * NFSU2's light flares (eRenderLightFlares, sub_000AC560) switch colour
 * target but keep the scene's Z buffer, and with depth per colour surface
 * they tested against an empty buffer -- car lights, neon and street lamps
 * showed through walls and cars. Keyed by (zeta, stored size); a zeta used
 * with a colour surface of another size gets a buffer of its own. */
typedef struct {
    uint32_t va, pw, ph;
    GLuint   storage, stencil_view, packed;
    int      is_texture;
    uint32_t used, written_frame, pitch, format;
    unsigned revision, packed_revision;
    unsigned audit_depth_kinds;
    int reciprocal, saw_w, stencil_value, unsupported;
} GlDepth;

#define GL_MAX_DEPTH 16
static GlDepth s_depth[GL_MAX_DEPTH], *s_active_depth;
static Nv2aZetaPack s_zeta_pack;
static Nv2aZetaReciprocal s_recip_pack;
static int s_clip_zero, s_early_z_no_discard, s_legacy_no_discard;
static unsigned s_legacy_no_discard_draws;
static struct {
    unsigned fast, no_discard, w_fallback, z_fallback, upgrades;
    unsigned downgrades, overlap_copies, allocation_failures, packs;
} s_early_z;
static int s_zeta_pack_active, s_zeta_pack_failed;
static GLuint s_depth_read_fbo, s_depth_read_storage, s_depth_transfer;
static int s_depth_read_is_texture;
static GLsizeiptr s_depth_transfer_size;
static unsigned s_depth_gpu_packs, s_depth_pbo_reads, s_depth_reuses;
static uint64_t s_depth_bytes, s_depth_ns;
static int     s_shared_z = -1;         /* RECOMP_GL_SHARED_Z=0: old behaviour */
static int s_w_depth_audit;
static struct {
    unsigned draws, no_test, plain_z, w, candidates, no_kill_candidates;
    unsigned shared_z24, unshared, other_format, offset, clip_range, clamp;
    unsigned alpha_kill, plane_kill, blended, stencil, write, programmable;
    unsigned depth_func[8], other_func;
    unsigned mixed_targets, new_targets, resized_targets, growth_blits;
    unsigned clears_full, clears_partial, clears_stencil_only, guest_overwrites;
    uint32_t clip_min, clip_max, clip_control;
    int have_clip_example;
} s_w_audit;

/* RECOMP_GL_SCALE: render resolution multiple (0.5..4, fractions allowed).
 * Everything the title sees stays at its own size; only the pixels behind a
 * surface grow, so the viewport, clear rectangles, read-backs and the
 * present blit scale and nothing else does. Capped per surface by the
 * driver's size limit. */
static double s_scale = 1.0;
static GLint  s_max_size = 4096;

/* v title pixels of a surface l wide, in the p stored pixels behind it. */
static GLint to_stored(uint32_t v, uint32_t p, uint32_t l)
{
    return (GLint)(((uint64_t)v * p + l / 2) / l);
}

#define GL_MAX_SURF 32
static GlSurf  s_surf[GL_MAX_SURF];
/* One retired set of GL attachments for alternating layouts at one
 * address. Only s_surf owns guest pixels. Bound the spare to 4 MiB of
 * nominal RGBA8 + D24S8 storage. */
#define GL_SPARE_MAX_PIXELS (512u * 1024u)
static GlSurf s_spare;
static unsigned s_surface_allocs, s_surface_reuses;
static uint64_t s_surface_ns, s_swap_ns, s_surface_import_bytes, s_surface_zero_bytes;
static unsigned s_attr_slots, s_attr_writes;
static unsigned s_array_attr_slots, s_array_attr_writes, s_base_vertex_draws;
static unsigned s_stream_binds, s_stream_formats, s_stream_assignments;
static GLint s_stream_relative_limit;
static uint32_t s_surface_epoch;
static uint64_t s_surface_revision;
static uint32_t s_present_w,s_present_h;
static int s_present_field;
static GlSurf *s_last;                  /* last surface drawn or cleared */
static int     s_drew_any;              /* the title has drawn something */

static uint32_t s_alloc_pitch,s_alloc_bpp;
static int s_watch_hit;

/* Draw and read bindings are independent during copies and scanout.
 * Track both so ordinary draws can keep their current framebuffer. */
static GLuint s_read_fbo, s_draw_fbo;
static int s_read_fbo_valid, s_draw_fbo_valid;
static uint32_t s_view_w, s_view_h;
static unsigned s_fbo_calls, s_fbo_requests, s_view_calls, s_view_requests;
static unsigned s_rebuild_clears, s_rebuilds;

static void bind_framebuffer(GLenum target, GLuint fbo)
{
    int read = target != GL_DRAW_FRAMEBUFFER;
    int draw = target != GL_READ_FRAMEBUFFER;
    s_fbo_requests++;
    if ((!read || (s_read_fbo_valid && s_read_fbo == fbo)) &&
        (!draw || (s_draw_fbo_valid && s_draw_fbo == fbo)))
        return;
    glBindFramebuffer(target, fbo);
    s_fbo_calls++;
    if (read) { s_read_fbo = fbo; s_read_fbo_valid = 1; }
    if (draw) { s_draw_fbo = fbo; s_draw_fbo_valid = 1; }
}

static void set_surface_viewport(uint32_t w, uint32_t h)
{
    s_view_requests++;
    if (s_view_w == w && s_view_h == h)
        return;
    glViewport(0, 0, (GLsizei)w, (GLsizei)h);
    s_view_w = w;
    s_view_h = h;
    s_view_calls++;
}

enum { SURF_BUCKETS = 128 };
/* Chains store live surface indices plus one. Texture addresses without a
 * render target usually find an empty bucket and never scan the pool. */
static uint8_t s_surf_head[SURF_BUCKETS], s_surf_next[GL_MAX_SURF];
static unsigned s_surf_lookup_hits, s_surf_lookup_misses, s_surf_lookup_probes;

static uint32_t surf_bucket(uint32_t va)
{
    va ^= va >> 16;
    va *= 0x7FEB352Du;
    return (va ^ (va >> 15)) & (SURF_BUCKETS - 1);
}

static void surf_index_add(const GlSurf *s)
{
    unsigned i = (unsigned)(s - s_surf);
    uint8_t *head = &s_surf_head[surf_bucket(s->va)];
    s_surf_next[i] = *head;
    *head = (uint8_t)(i + 1);
}

static void surf_index_remove(const GlSurf *s)
{
    unsigned i = (unsigned)(s - s_surf);
    uint8_t *link = &s_surf_head[surf_bucket(s->va)];
    while (*link && *link != i + 1)
        link = &s_surf_next[*link - 1];
    if (*link)
        *link = s_surf_next[i];
    s_surf_next[i] = 0;
}

static GlSurf *surf_find_uncached(uint32_t va)
{
    for (unsigned i = 0; i < GL_MAX_SURF; i++)
        if (s_surf[i].fbo && s_surf[i].va == va)
            return &s_surf[i];
    return NULL;
}

static GlSurf *surf_find(uint32_t va)
{
    static int audit = -1;
    if (audit < 0)
        audit = getenv("KFC_GL_AUDIT_SURF") != NULL;
    GlSurf *result = NULL;
    unsigned probes = 0;
    for (unsigned slot = s_surf_head[surf_bucket(va)]; slot; slot = s_surf_next[slot - 1]) {
        GlSurf *s = &s_surf[slot - 1];
        probes++;
        if (s->va == va) {
            result = s;
            break;
        }
    }
    if (audit && result != surf_find_uncached(va)) {
        fprintf(stderr, "[KFC-GL-SURF-LOOKUP] index mismatch at %08X\n", va);
        abort();
    }
    s_surf_lookup_probes += probes;
    if (result)
        s_surf_lookup_hits++;
    else
        s_surf_lookup_misses++;
    return result;
}

static void surf_storage_delete(const GlSurf *s)
{
    if (!s->fbo) return;
    glDeleteFramebuffers(1, &s->fbo);
    if (s_read_fbo == s->fbo) s_read_fbo_valid = 0;
    if (s_draw_fbo == s->fbo) s_draw_fbo_valid = 0;
    glDeleteTextures(1, &s->tex);
    glDeleteRenderbuffers(1, &s->ds);
}

static void upload_bgra_rect(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                             uint32_t pitch, const uint8_t *pixels)
{
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, (GLint)(pitch / 4));
    glTexSubImage2D(GL_TEXTURE_2D, 0, (GLint)x, (GLint)y, (GLsizei)w, (GLsizei)h,
                    GL_BGRA, GL_UNSIGNED_BYTE, pixels + (size_t)y * pitch + x * 4u);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
}

static int bgra_zero_rect(const uint8_t *mem, uint32_t pitch,
                          uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
    static const uint8_t zero[4096];
    size_t row_bytes = (size_t)w * 4;
    if (!w || !h) return 1;
    mem += (size_t)y * pitch + (size_t)x * 4;
    if (row_bytes == pitch) {
        row_bytes *= h;
        h = 1;
    }
    for (uint32_t row = 0; row < h; row++, mem += pitch) {
        for (size_t at = 0; at < row_bytes; at += sizeof zero) {
            size_t remaining = row_bytes - at;
            size_t bytes = remaining < sizeof zero ? remaining : sizeof zero;
            if (memcmp(mem + at, zero, bytes))
                return 0;
        }
    }
    return 1;
}

static void restore_guest_texture_unit(void);

static void early_z_clip(int zero)
{
    if (s_clip_zero != zero) {
        glClipControl(GL_LOWER_LEFT, zero ? GL_ZERO_TO_ONE : GL_NEGATIVE_ONE_TO_ONE);
        s_clip_zero = zero;
    }
}

/* A migration draw uses its own VAO, program, texture units and masks. */
static void depth_transfer(const GlDepth *source, uint32_t w, uint32_t h, int forward)
{
    early_z_clip(0);
    nv2a_zeta_recip_transfer(&s_recip_pack, source->storage, source->stencil_view,
                            (GLsizei)w, (GLsizei)h, source->stencil_value, forward);
    glBindVertexArray(s_vao);
    glUseProgram(s_cur_prog);
    restore_guest_texture_unit();
    s_view_w = s_view_h = 0;
    state_dirty(STATE_ALL);
}

static GlSurf *surf_get(uint32_t va, uint32_t w, uint32_t h,
                        uint32_t aa_sx, uint32_t aa_sy)
{
    GlSurf *s = surf_find(va), *victim = NULL;
    int i;

    /* h is the surface clip, not the allocation: NFSU2's split screen clips
     * the back buffer to 640x240 for each player's view and back to 640x480
     * for the HUD, every frame. Rebuilding (and clearing) the surface on
     * each change left only the HUD, over a black 3D world. Keep the
     * surface while the clip fits; grow it when it does not. */
    if (s && s->w == w && s->h >= h) {
        s->used = s_frame;
        return s;
    }
    uint64_t start = hz_now();
    if (!s) {
        for (i = 0; i < GL_MAX_SURF; i++) {
            if (!s_surf[i].fbo) { victim = &s_surf[i]; break; }
            if (!victim || s_surf[i].used < victim->used) victim = &s_surf[i];
        }
        s = victim;
    }
    GlSurf previous=*s;
    /* Mixed mip ownership still tracks every layout change independently. */
    if (previous.fbo)
        surf_index_remove(s);
    s_surface_epoch++;
    int growing=previous.fbo && previous.va==va;
    memset(s, 0, sizeof *s);
    s_new_obj = 1;
    s->va = va; s->w = w; s->h = h; s->used = s_frame;
    s->revision = ++s_surface_revision;
    s->pitch = s_alloc_pitch;
    s->bpp = s_alloc_bpp;
    s->aa_sx = aa_sx; s->aa_sy = aa_sy;
    if (s->pitch)
        nv2a_rt_own_reset(&s->ownership, (const uint8_t *)xbox_GetMemoryOffset(),
                          va, s->pitch, h, s_frame);
    {
        double k = s_scale, m = (double)(w > h ? w : h);
        if (m * k > (double)s_max_size)
            k = (double)s_max_size / m;
        s->pw = (uint32_t)(w * k + 0.5); s->ph = (uint32_t)(h * k + 0.5);
        if (!s->pw) s->pw = 1;
        if (!s->ph) s->ph = 1;
    }
    int reused = s_spare.fbo && s_spare.va == va
              && s_spare.pw == s->pw && s_spare.ph == s->ph;
    if (reused) {
        s->fbo = s_spare.fbo;
        s->tex = s_spare.tex;
        s->ds = s_spare.ds;
        memset(&s_spare, 0, sizeof s_spare);
        ++s_surface_reuses;

        glBindTexture(GL_TEXTURE_2D, s->tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
        bind_framebuffer(GL_FRAMEBUFFER, s->fbo);
    } else {
        ++s_surface_allocs;
        glGenTextures(1, &s->tex);
        glBindTexture(GL_TEXTURE_2D, s->tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)s->pw, (GLsizei)s->ph, 0,
                     GL_BGRA, GL_UNSIGNED_BYTE, NULL);
        glGenRenderbuffers(1, &s->ds);
        glBindRenderbuffer(GL_RENDERBUFFER, s->ds);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, (GLsizei)s->pw, (GLsizei)s->ph);
        glGenFramebuffers(1, &s->fbo);
        bind_framebuffer(GL_FRAMEBUFFER, s->fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->tex, 0);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                                  GL_RENDERBUFFER, s->ds);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            fprintf(stderr, "  [GL] surface 0x%08X %ux%u incomplete\n", va, s->pw, s->ph);
    }
    s->ds_on = s->ds;
    s->ds_is_texture = 0;
    tex_param_forget(s->tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    set_surface_viewport(s->pw, s->ph);
    uint32_t cw = growing ? (previous.pw < s->pw ? previous.pw : s->pw) : 0;
    uint32_t ch = growing ? (previous.ph < s->ph ? previous.ph : s->ph) : 0;
    int packed = s->pw == w && s->ph == h && s->bpp == 4 &&
                 !(s->pitch & 3) && s->pitch / 4 >= w;
    int full_copy = growing && cw == s->pw && ch == s->ph;
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset() + va;
    /* The old FBO supplies the overlap. If every remaining guest byte
     * is zero, one transparent clear initializes exactly those margins
     * before the overlap is restored. Any nonzero byte keeps the upload. */
    int zero_margins = packed && growing && !full_copy &&
                       bgra_zero_rect(mem, s->pitch, cw, 0, w - cw, ch) &&
                       bgra_zero_rect(mem, s->pitch, 0, ch, w, h - ch);
    GLbitfield clear = full_copy ? 0 : GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;
    if (zero_margins || (!full_copy && !packed)) clear |= GL_COLOR_BUFFER_BIT;
    glDisable(GL_SCISSOR_TEST);
    if (clear) {
        if (clear & GL_COLOR_BUFFER_BIT) {
            glClearColor(0, 0, 0, zero_margins ? 0 : 1);
            glColorMask(1, 1, 1, 1);
        }
        glClearDepth(1.0);
        glClearStencil(0);
        glDepthMask(1);
        glStencilMask(0xFF);
        glClear(clear);
        s_rebuild_clears++;
    }
    s_rebuilds++;
    /* A packed upload plus the overlap copy initializes every color texel.
     * A full overlap also supplies every depth and stencil value. */
    if (packed) {
        /* The blit below replaces the overlap. Upload only the right and
         * bottom margins, or nothing when the old image covers this layout. */
        uint64_t margin_bytes = 4ull * ((uint64_t)w * h - (uint64_t)cw * ch);
        if (zero_margins) {
            s_surface_zero_bytes += margin_bytes;
        } else {
            if (cw < w && ch)
                upload_bgra_rect(cw, 0, w-cw, ch, s->pitch, mem);
            if (ch < h)
                upload_bgra_rect(0, ch, w, h-ch, s->pitch, mem);
            s_surface_import_bytes += margin_bytes;
        }
    } else if(s->pw==w && s->ph==h && s_alloc_pitch && (s_alloc_bpp==4 || s_alloc_bpp==2)) {
        unsigned char *rgba=malloc((size_t)w*h*4);
        if(rgba) {
            const unsigned char *mem=(const unsigned char *)xbox_GetMemoryOffset()+va;
            for(uint32_t y=0;y<h;y++)for(uint32_t x=0;x<w;x++) {
                uint32_t c;const unsigned char *p=mem+(size_t)y*s_alloc_pitch+(size_t)x*s_alloc_bpp;
                if(s_alloc_bpp==4)memcpy(&c,p,4);else {uint16_t v;memcpy(&v,p,2);unsigned r=v>>11,g=(v>>5)&63,b=v&31;c=0xFF000000u|(((r<<3)|(r>>2))<<16)|(((g<<2)|(g>>4))<<8)|((b<<3)|(b>>2));}
                unsigned char *q=rgba+((size_t)y*w+x)*4;q[0]=c>>16;q[1]=c>>8;q[2]=c;q[3]=c>>24;
            }
            glBindTexture(GL_TEXTURE_2D,s->tex);glTexSubImage2D(GL_TEXTURE_2D,0,0,0,(GLsizei)w,(GLsizei)h,GL_RGBA,GL_UNSIGNED_BYTE,rgba);free(rgba);
            s_surface_import_bytes += 4ull * w * h;
        }
    }
    if(growing) {
        if (s_w_depth_audit && previous.ds_on &&
            (previous.ds_on != previous.ds || previous.ds_is_texture))
            s_w_audit.growth_blits++;
        bind_framebuffer(GL_READ_FRAMEBUFFER,previous.fbo);bind_framebuffer(GL_DRAW_FRAMEBUFFER,s->fbo);
        GLbitfield copy = GL_COLOR_BUFFER_BIT;
        if (!previous.ds_reciprocal)
            copy |= GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;
        glBlitFramebuffer(0,0,(GLint)cw,(GLint)ch,0,0,(GLint)cw,(GLint)ch,copy,GL_NEAREST);
        if (previous.ds_reciprocal) {
            for (unsigned k = 0; k < GL_MAX_DEPTH; k++) {
                const GlDepth *depth = &s_depth[k];
                if (depth->reciprocal && depth->storage == previous.ds_on) {
                    depth_transfer(depth, cw, ch, 0);
                    s_early_z.overlap_copies++;
                    break;
                }
            }
        }
    }
    if (growing && previous.w != w &&
        (uint64_t)previous.pw * previous.ph <= GL_SPARE_MAX_PIXELS &&
        (uint64_t)s->pw * s->ph <= GL_SPARE_MAX_PIXELS) {
        /* The spare must not hold a shared guest depth buffer alive. */
        if (previous.ds_on != previous.ds || previous.ds_is_texture)
            glFramebufferRenderbuffer(GL_READ_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                                      GL_RENDERBUFFER, previous.ds);
        surf_storage_delete(&s_spare);
        previous.ds_on = previous.ds;
        previous.ds_is_texture = previous.ds_reciprocal = 0;
        s_spare = previous;
    } else {
        surf_storage_delete(&previous);
    }
    tex_bind_forget();
    bind_framebuffer(GL_FRAMEBUFFER, s->fbo);
    state_dirty(STATE_SCISSOR | (clear ? STATE_DEPTH_MASK | STATE_STENCIL : 0) |
                ((clear & GL_COLOR_BUFFER_BIT) ? STATE_COLOR : 0));
    if (s->fbo)
        surf_index_add(s);
    s_surface_ns += hz_now() - start;
    if (s_trace)
        fprintf(stderr, "  [GL] surface 0x%08X %ux%u (aa %ux%u, stored %ux%u, %s)\n",
                va, w, h, aa_sx, aa_sy, s->pw, s->ph, reused ? "reused" : "allocated");
    return s;
}

static void depth_attach(GLenum target, GLuint storage, int is_texture)
{
    if (is_texture)
        glFramebufferTexture2D(target, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, storage, 0);
    else
        glFramebufferRenderbuffer(target, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, storage);
}

static void restore_guest_texture_unit(void)
{
    glActiveTexture(GL_TEXTURE0 + (s_active_unit >= 0 ? s_active_unit : 0));
}

/* The live copy of a shared attachment may be bound to multiple color
 * FBOs. Put their private depth back before retiring the old GL object. */
static void detach_shared_depth(const GlDepth *d, GLuint keep_fbo)
{
    GLuint draw = s_draw_fbo;
    for (unsigned i = 0; i < GL_MAX_SURF; i++) {
        GlSurf *s = &s_surf[i];
        if (s->fbo && s->fbo != keep_fbo && s->ds_on == d->storage &&
            s->ds_is_texture == d->is_texture) {
            bind_framebuffer(GL_DRAW_FRAMEBUFFER, s->fbo);
            depth_attach(GL_DRAW_FRAMEBUFFER, s->ds, 0);
            s->ds_on = s->ds;
            s->ds_is_texture = s->ds_reciprocal = 0;
        }
    }
    bind_framebuffer(GL_DRAW_FRAMEBUFFER, draw);
    if (s_depth_read_storage == d->storage && s_depth_read_is_texture == d->is_texture) {
        GLuint read = s_read_fbo;
        bind_framebuffer(GL_READ_FRAMEBUFFER, s_depth_read_fbo);
        depth_attach(GL_READ_FRAMEBUFFER, 0, d->is_texture);
        s_depth_read_storage = 0;
        bind_framebuffer(GL_READ_FRAMEBUFFER, read);
    }
}

static int change_depth_encoding(GlSurf *s, GlDepth *d, int reciprocal, int clear_stencil)
{
    glGetError();
    glActiveTexture(GL_TEXTURE0 + 4);
    GLuint next = reciprocal ? nv2a_zeta_recip_storage(d->pw,d->ph) :
                               nv2a_zeta_storage(d->pw,d->ph);
    GLuint stencil = reciprocal && next ? nv2a_zeta_recip_stencil(next) : 0;
    if (next && (!reciprocal || stencil)) {
        depth_attach(GL_DRAW_FRAMEBUFFER, next, 1);
        if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            goto fail;
        if (reciprocal && !clear_stencil && d->stencil_value < 0 && !d->stencil_view) {
            d->stencil_view = nv2a_zeta_stencil_view(d->storage);
            if (!d->stencil_view)
                goto fail;
        }
        if (!reciprocal || (!clear_stencil && d->stencil_value < 0)) {
            depth_transfer(d,d->pw,d->ph,reciprocal);
        } else if (!clear_stencil) {
            glStencilMask(0xFF);
            glClearStencil(d->stencil_value);
            glClear(GL_STENCIL_BUFFER_BIT);
            state_dirty(STATE_STENCIL);
        }
        if (glGetError() != GL_NO_ERROR)
            goto fail;
        detach_shared_depth(d,s->fbo);
        glDeleteTextures(1,&d->stencil_view);
        glDeleteTextures(1,&d->storage);
        d->storage = s->ds_on = next;
        d->stencil_view = stencil;
        d->reciprocal = s->ds_reciprocal = reciprocal;
        d->is_texture = s->ds_is_texture = 1;
        d->packed_revision = 0;
        d->revision++;
        s_surface_epoch++;
        state_dirty(STATE_ALL);
        restore_guest_texture_unit();
        return 1;
    }
fail:
    depth_attach(GL_DRAW_FRAMEBUFFER, d->storage, d->is_texture);
    glDeleteTextures(1,&stencil);
    glDeleteTextures(1,&next);
    restore_guest_texture_unit();
    return 0;
}

static GlDepth *depth_get(uint32_t va, uint32_t pw, uint32_t ph, int *fresh)
{
    GlDepth *d, *victim = NULL;
    int other_size = 0;
    int i;

    for (i = 0; i < GL_MAX_DEPTH; i++) {
        if (s_w_depth_audit && s_depth[i].storage && s_depth[i].va == va)
            other_size |= s_depth[i].pw != pw || s_depth[i].ph != ph;
        if (s_depth[i].storage && s_depth[i].va == va
            && s_depth[i].pw == pw && s_depth[i].ph == ph) {
            s_depth[i].used = s_frame;
            return &s_depth[i];
        }
        if (!victim || (victim->storage && (!s_depth[i].storage || s_depth[i].used < victim->used)))
            victim = &s_depth[i];
    }
    d = victim;
    if (d->storage) {
        if (d->reciprocal)
            detach_shared_depth(d, 0);
        /* Texture and renderbuffer names use separate namespaces. */
        for (i = 0; i < GL_MAX_SURF; i++)
            if (s_surf[i].ds_on == d->storage && s_surf[i].ds_is_texture == d->is_texture)
                s_surf[i].ds_on = 0;
        if (s_depth_read_storage == d->storage && s_depth_read_is_texture == d->is_texture) {
            bind_framebuffer(GL_READ_FRAMEBUFFER, s_depth_read_fbo);
            depth_attach(GL_READ_FRAMEBUFFER, 0, d->is_texture);
            s_depth_read_storage = 0;
        }
        if (d->is_texture) {
            glDeleteTextures(1, &d->stencil_view);
            glDeleteTextures(1, &d->storage);
        } else {
            glDeleteRenderbuffers(1, &d->storage);
        }
        if (d->packed) {
            glDeleteTextures(1, &d->packed);
            tex_bind_forget();
        }
    }
    memset(d, 0, sizeof *d);
    s_new_obj = 1;
    *fresh = 1;
    if (s_w_depth_audit) {
        s_w_audit.new_targets++;
        s_w_audit.resized_targets += other_size;
    }
    d->va = va; d->pw = pw; d->ph = ph; d->used = s_frame;
    if (s_zeta_pack.program) {
        glActiveTexture(GL_TEXTURE0 + 4);
        d->storage = nv2a_zeta_storage((GLsizei)pw, (GLsizei)ph);
        restore_guest_texture_unit();
        d->is_texture = d->storage != 0;
    }
    if (!d->storage) {
        glGenRenderbuffers(1, &d->storage);
        glBindRenderbuffer(GL_RENDERBUFFER, d->storage);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, (GLsizei)pw, (GLsizei)ph);
    }
    if (s_trace)
        fprintf(stderr, "  [GL] depth 0x%08X %ux%u\n", va, pw, ph);
    return d;
}

static GlSurf *surf_bind(const Nv2aSurface *sf, uint32_t zeta_va)
{
    uint32_t bpp = sf->bytes_per_pixel ? sf->bytes_per_pixel : 4;
    uint32_t w = sf->pitch ? sf->pitch / bpp : sf->width;
    uint32_t h = sf->clip_y + sf->height;   /* the clip need not start at 0 */
    GlSurf *s;
    GLuint ds;
    int fresh = 0;

    if (w < sf->clip_x + sf->width) w = sf->clip_x + sf->width;
    if (!w || !h || !sf->color_va)
        return NULL;
    s_alloc_pitch=sf->pitch;s_alloc_bpp=bpp;
    s = surf_get(sf->color_va, w, h, sf->aa_sx ? sf->aa_sx : 1,
                 sf->aa_sy ? sf->aa_sy : 1);
    s->pitch=sf->pitch;s->bpp=sf->bytes_per_pixel;
    nv2a_rt_own_drawn(&s->ownership, s_frame);
    bind_framebuffer(GL_FRAMEBUFFER, s->fbo);
    if (s_shared_z < 0) {
        const char *e = getenv("RECOMP_GL_SHARED_Z");
        s_shared_z = !(e && e[0] == '0');
    }
    s_active_depth = zeta_va && s_shared_z ? depth_get(zeta_va, s->pw, s->ph, &fresh) : NULL;
    ds = s_active_depth ? s_active_depth->storage : s->ds;
    int ds_is_texture = s_active_depth && s_active_depth->is_texture;
    if (s->ds_on != ds || s->ds_is_texture != ds_is_texture) {
        depth_attach(GL_DRAW_FRAMEBUFFER, ds, ds_is_texture);
        s->ds_on = ds;
        s->ds_is_texture = ds_is_texture;
        s->ds_reciprocal = s_active_depth && s_active_depth->reciprocal;
    }
    if (s->ds_reciprocal && s_regs && ((s_regs[0x208 / 4] >> 4) & 15u) != 2) {
        if (!change_depth_encoding(s,s_active_depth,0,0)) {
            s_state = -1;
            s_error = "W early-Z depth format change failed";
            return NULL;
        }
        s_active_depth->saw_w = 0;
        s_early_z.downgrades++;
        set_surface_viewport(s->pw,s->ph);
    }
    if (fresh) {                        /* new storage is undefined */
        glDisable(GL_SCISSOR_TEST);
        glDepthMask(1);
        glStencilMask(0xFF);
        glClearDepth(1.0);
        glClearStencil(0);
        state_dirty(STATE_SCISSOR | STATE_DEPTH_MASK | STATE_STENCIL);
        glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    }
    set_surface_viewport(s->pw, s->ph);
    s_last = s;
    return s;
}

/* ── Textures ─────────────────────────────────────────────────────── */

typedef struct {
    uint32_t va, color, w, h, pitch, bytes;
    uint32_t face_stride, levels, palette, palette_len, surface_epoch;
    uint8_t  level_source[16];    /* live surface slot + 1, or guest bytes */
    uint16_t uploaded_from_gpu, surface_levels;
    int      mixed_chain;
    uint64_t level_stamp[16];
    uint64_t hash;
    GLuint   tex;
    uint32_t used, checked;
} GlTex;

#define GL_MAX_TEX 1024
static GlTex     s_tex[GL_MAX_TEX];
/* (va, format, size) -> s_tex index, chained; entries hold index + 1. A
 * draw binds up to four textures, and a scan of all 1024 entries per stage
 * was the biggest CPU cost of a draw after the driver. */
#define TEX_BUCKETS 2048
static uint16_t s_tex_head[TEX_BUCKETS], s_tex_next[GL_MAX_TEX];
static uint32_t tex_bucket(uint32_t va, uint32_t color, uint32_t w, uint32_t h)
{
    uint32_t k = va ^ (color << 24) ^ (w << 12) ^ (h << 4);
    k ^= k >> 15; k *= 0x2C1B3C6Du; k ^= k >> 12;
    return k & (TEX_BUCKETS - 1);
}
static void tex_index_add(GlTex *t)
{
    uint32_t b = tex_bucket(t->va, t->color, t->w, t->h);
    uint16_t i = (uint16_t)(t - s_tex);
    s_tex_next[i] = s_tex_head[b];
    s_tex_head[b] = (uint16_t)(i + 1);
}
static void tex_index_del(GlTex *t)
{
    uint16_t *at = &s_tex_head[tex_bucket(t->va, t->color, t->w, t->h)];
    uint16_t i = (uint16_t)(t - s_tex);
    while (*at) {
        if (*at == i + 1) {
            *at = s_tex_next[i];
            return;
        }
        at = &s_tex_next[*at - 1];
    }
}
static uint32_t *s_decode;
static size_t    s_decode_cap;

static int tex_size_from_format(uint32_t color)
{
    /* Swizzled (0x00-0x0B, 0x19, 0x1A, 0x27-0x3F except linear) and DXT
     * carry their size in the format word; linear images use IMAGE_RECT. */
    if (color >= 0x0C && color <= 0x0F)
        return 1;
    switch (color) {
    case 0x10: case 0x11: case 0x12: case 0x13: case 0x14: case 0x15:
    case 0x16: case 0x17: case 0x18: case 0x1B: case 0x1C: case 0x1D:
    case 0x1E: case 0x1F: case 0x20: case 0x24: case 0x25: case 0x26:
    case 0x2E: case 0x2F: case 0x30: case 0x31: case 0x34: case 0x35:
    case 0x36: case 0x37: case 0x40: case 0x41: case 0x43: case 0x44:
    case 0x45: case 0x46:
        return 0;
    default:
        return 1;
    }
}

extern uint64_t kfc_gl_texture_hash(uint32_t va,uint32_t bytes);
static uint64_t bytes_hash(uint32_t va, uint32_t bytes)
{
    uint64_t start = s_texture_sample ? hz_now() : 0;
    uint64_t hash = kfc_gl_texture_hash(va, bytes);
    if (start)
        s_texture_sample->verification += hz_now() - start;
    return hash;
}

extern uint32_t kfc_gl_texture_extent(uint32_t,uint32_t,uint32_t,uint32_t);
static uint32_t tex_bytes(uint32_t color,uint32_t w,uint32_t h,uint32_t pitch){return kfc_gl_texture_extent(color,w,h,pitch);}

/* SZ_I8_A8R8G8B8: 8-bit indices, swizzled, into an A8R8G8B8 palette named by
 * SET_TEXTURE_PALETTE (offset in the upper bits, length code in [3:2]:
 * 256, 128, 64 or 32 entries). The executor's decoder has no palette state,
 * so this format is decoded here. */
static uint32_t s_palette_reg, s_palette_va;   /* stage being bound */
static const Nv2aRawBatch *s_batch;          /* draw being executed */

static int decode_indexed(uint32_t va, uint32_t w, uint32_t h, uint32_t *out)
{
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    uint32_t pal_va = s_palette_va;
    uint32_t entries = 256u >> ((s_palette_reg >> 2) & 3);
    const uint8_t *idx = mem + va;
    uint32_t mx, my;

    if (!(s_palette_reg & ~0x3Fu))
        return 0;
    xbox_swizzle_masks(w, h, &mx, &my);
    for (uint32_t y = 0, oy = 0; y < h; y++, oy = (oy - my) & my)
        for (uint32_t x = 0, ox = 0; x < w; x++, ox = (ox - mx) & mx) {
            uint32_t i = idx[oy | ox];
            uint32_t c;
            if (i >= entries)
                i = 0;
            memcpy(&c, mem + pal_va + i * 4, 4);
            out[y * w + x] = c;
        }
    return 1;
}

/* GPU memory held by the texture cache, and its budget. The cache was
 * bounded by entries (GL_MAX_TEX) only; 1024 large textures is gigabytes,
 * and a console out of GPU memory does not fail an allocation -- it hangs.
 * Over budget, the least recently used textures go. RECOMP_GL_TEX_MB sets
 * it (default 256). */
static uint64_t s_tex_bytes;

uint64_t nv2a_gl_texture_bytes(void) { return s_tex_bytes; }
uint32_t nv2a_gl_frame_count(void) { return s_frame; }

static void tex_account(GlTex *t, uint32_t bytes)
{
    s_hz_texs++;
    s_hz_tex_bytes += bytes;
    static uint64_t budget;
    if (!budget) {
        const char *e = getenv("RECOMP_GL_TEX_MB");
        budget = (uint64_t)(e && atoi(e) > 0 ? atoi(e) : 256) << 20;
    }
    s_tex_bytes += (uint64_t)bytes - t->bytes;
    t->bytes = bytes;
    while (s_tex_bytes > budget) {
        GlTex *lru = NULL;
        uint32_t i;
        for (i = 0; i < GL_MAX_TEX; i++) {
            GlTex *c = &s_tex[i];
            if (c->tex && c != t && c->used != s_frame && (!lru || c->used < lru->used))
                lru = c;
        }
        if (!lru)
            break;                      /* everything left is in use this frame */
        glDeleteTextures(1, &lru->tex);
        tex_bind_forget();
        s_tex_bytes -= lru->bytes;
        tex_index_del(lru);
        memset(lru, 0, sizeof *lru);
    }
}

/* Use the reused renderer's budget and LRU for both 2D and cube images. */
static GlTex *tex_allocate(uint32_t va, uint32_t color, uint32_t w, uint32_t h)
{
    GlTex *t = &s_tex[0];
    for (uint32_t i = 0; i < GL_MAX_TEX; i++) {
        GlTex *c = &s_tex[i];
        if (!c->tex) { t = c; break; }
        if (c->used < t->used) t = c;
    }
    if (t->tex) {
        glDeleteTextures(1, &t->tex);
        tex_bind_forget();
        s_tex_bytes -= t->bytes;
        tex_index_del(t);
    }
    memset(t, 0, sizeof *t);
    t->va = va; t->color = color; t->w = w; t->h = h;
    tex_index_add(t);
    glGenTextures(1, &t->tex);
    tex_param_forget(t->tex);
    return t;
}

static GLuint tex_get(uint32_t va, uint32_t color, uint32_t w, uint32_t h,
                      uint32_t pitch)
{
    GlTex *t = NULL;
    uint32_t i;
    uint64_t hash;
    Nv2aTexture nt;

    for (i = s_tex_head[tex_bucket(va, color, w, h)]; i; i = s_tex_next[i - 1]) {
        GlTex *c = &s_tex[i - 1];
        if (c->tex && !c->levels && c->va == va && c->color == color && c->w == w && c->h == h) {
            t = c;
            break;
        }
    }
    /* Once per frame per texture is enough to notice an update. */
    if (t && t->checked == s_frame) {
        t->used = s_frame;
        return t->tex;
    }
    hash = bytes_hash(va, tex_bytes(color, w, h, pitch));
    if (color == 0x0B)                       /* the palette is content too */
        hash ^= bytes_hash(s_palette_va, 1024) * 31u;
    if (t && t->hash == hash) {
        t->used = t->checked = s_frame;
        return t->tex;
    }
    if (!t) {
        t = tex_allocate(va, color, w, h);
    } else if (color == 0x12 && t->pitch == pitch && pitch && !(pitch & 3)
               && pitch / 4 >= w) {
        /* A linear A8R8G8B8 image whose contents changed -- every frame of a
         * movie. That is GL's BGRA/UNSIGNED_BYTE byte for byte: update the
         * existing storage straight from guest memory, no decode, no
         * reallocation. */
        t->hash = hash; t->used = t->checked = s_frame;
        edit_texture(GL_TEXTURE_2D, t->tex);
        upload_bgra_rect(0, 0, w, h, pitch, (const uint8_t *)xbox_GetMemoryOffset() + va);
        gl_step_done("texture upload");
        return t->tex;
    }
    t->va = va; t->color = color; t->w = w; t->h = h; t->pitch = pitch;
    t->hash = hash; t->used = t->checked = s_frame;
    s_new_obj = 1;
    if (s_trace)
        fprintf(stderr, "  [GL] texture 0x%08X format 0x%02X %ux%u pitch %u\n",
                va, color, w, h, pitch);

    if (color == 0x12 && pitch && !(pitch & 3) && pitch / 4 >= w) {
        edit_texture(GL_TEXTURE_2D, t->tex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, (GLint)(pitch / 4));
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)w, (GLsizei)h, 0, GL_BGRA,
                     GL_UNSIGNED_BYTE, (const uint8_t *)xbox_GetMemoryOffset() + va);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        tex_account(t, w * h * 4);
        return t->tex;
    }

    if (color == 0x0C || color == 0x0E || color == 0x0F) {
        /* DXT: the Switch's GPU samples it as it is. Uploaded compressed:
         * no per-texel decode (it cost ~70 ms per MB of textures on the
         * console, the race's mid-lap hitches) and 4-8x less to copy. Falls
         * back to the decoder if the driver says no. RECOMP_GL_DXT=0 off. */
        static int s3tc = -1;
        if (s3tc < 0) {
            const char *e = getenv("RECOMP_GL_DXT");
            s3tc = !(e && *e == '0');
        }
        if (s3tc) {
            GLenum fmt = color == 0x0C ? GL_COMPRESSED_RGBA_S3TC_DXT1_EXT
                       : color == 0x0E ? GL_COMPRESSED_RGBA_S3TC_DXT3_EXT
                                       : GL_COMPRESSED_RGBA_S3TC_DXT5_EXT;
            uint32_t size = tex_bytes(color, w, h, 0);
            edit_texture(GL_TEXTURE_2D, t->tex);
            while (glGetError() != GL_NO_ERROR) { }
            glCompressedTexImage2D(GL_TEXTURE_2D, 0, fmt, (GLsizei)w, (GLsizei)h, 0,
                                   (GLsizei)size, (const uint8_t *)xbox_GetMemoryOffset() + va);
            if (glGetError() == GL_NO_ERROR) {
                tex_account(t, size);
                gl_step_done("texture upload");
                return t->tex;
            }
            s3tc = 0;
            fprintf(stderr, "  [GL] compressed DXT upload refused; decoding DXT on the CPU\n");
        }
    }
    if ((size_t)w * h > s_decode_cap) {
        free(s_decode);
        s_decode_cap = (size_t)w * h;
        s_decode = (uint32_t *)malloc(s_decode_cap * 4);
    }
    memset(&nt, 0, sizeof nt);
    nt.offset = va; nt.width = w; nt.height = h; nt.pitch = pitch; nt.color = color;
    nt.addr_u = nt.addr_v = 1;
    edit_texture(GL_TEXTURE_2D, t->tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    if (s_decode && (color == 0x06 || color == 0x07) && w >= 1 && h >= 1) {
        /* Swizzled A8R8G8B8 / X8R8G8B8: un-Morton the texels in a loop
         * instead of a sampler call per texel. */
        const uint8_t *src = (const uint8_t *)xbox_GetMemoryOffset() + va;
        nv2a_tex_decode_level(src, color, w, h, NULL, 0, s_decode);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)w, (GLsizei)h, 0,
                     GL_BGRA, GL_UNSIGNED_BYTE, s_decode);
        tex_account(t, w * h * 4);
        gl_step_done("texture upload");
    } else if (s_decode && (color == 0x0B ? decode_indexed(va, w, h, s_decode)
                                    : nv2a_backend_decode_texture(&nt, s_decode))) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)w, (GLsizei)h, 0,
                     GL_BGRA, GL_UNSIGNED_BYTE, s_decode);
        tex_account(t, w * h * 4);
        gl_step_done("texture upload");
    } else {
        static const uint32_t magenta = 0xFFFF00FFu;
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_BGRA,
                     GL_UNSIGNED_BYTE, &magenta);
        tex_account(t, 4);
        if (s_trace)
            fprintf(stderr, "  [GL] texture 0x%08X format 0x%02X not decodable\n",
                    va, color);
    }
    return t->tex;
}

static GLint wrap_mode(uint32_t m)
{
    switch (m) {
    case 2:  return GL_MIRRORED_REPEAT;
    case 3:  return GL_CLAMP_TO_EDGE;
    case 4:  return GL_CLAMP_TO_BORDER;
    case 5:  return GL_CLAMP_TO_EDGE;
    default: return GL_REPEAT;
    }
}

/* NFS Vulkan's cube order and face layout, using the KFC texture helpers
 * for the authored mip chain and original guest bytes. Dynamic FBO faces
 * need a separate GPU copy path; do not sample stale guest backing. */
static GLuint chain_error(const struct nv2a_stage *t, int stage, int cube, const char *why)
{
    static char message[224];
    snprintf(message, sizeof message,
             "GPU %s stage %d: %s (addr %08X, format %02X, %ux%u, mips %u)",
             cube ? "cube map" : "2D mip texture", stage, why, t->offset, t->color, t->width, t->height, t->fmt_levels);
    s_error = message;
    s_state = -1;
    return 0;
}

static int guest_tex_range(uint32_t va, uint64_t bytes)
{
    /* dma_resolve supplies low guest RAM or the contiguous high alias. */
    uint32_t offset = va & 0x7FFFFFFFu;
    uint32_t top = XBOX_HEAP_TOP;
    return offset < top && bytes <= top - offset;
}

/* A new level may reuse a menu surface's address for ordinary texels.
 * The existing KFC ownership check distinguishes an overwritten guest
 * image from a live GPU target. Never write the stale image back. */
static GlSurf *texture_target(GlSurf *rt)
{
    if (!rt) return NULL;
    s_preparing_ordinary_textures = 0;
    uint32_t va = rt->va;
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    if (rt == s_last || !rt->pitch)
        return rt;
    uint64_t start = s_texture_sample ? hz_now() : 0;
    int stale = nv2a_rt_own_stale(&rt->ownership, mem, va, rt->pitch, rt->h, s_frame);
    if (start)
        s_texture_sample->ownership += hz_now() - start;
    if (!stale)
        return rt;
    fprintf(stderr, "[KFC-GL-RT] dropped surface %08X after guest rewrote its backing\n", va);
    surf_index_remove(rt);
    surf_storage_delete(rt);
    memset(rt, 0, sizeof(*rt));
    s_surface_epoch++;
    tex_bind_forget();
    return NULL;
}

static int chain_decode(const uint8_t *mem, const uint8_t *src, const struct nv2a_stage *st,
                        uint32_t w, uint32_t h, uint32_t bytes)
{
    size_t pixels = (size_t)w * h;
    if (pixels > s_decode_cap || !s_decode) {
        uint32_t *buffer = realloc(s_decode, pixels * sizeof(*buffer));
        if (!buffer) return 0;
        s_decode = buffer;
        s_decode_cap = pixels;
    }
    const uint32_t *pal = st->pal_len ? (const uint32_t *)(mem + st->palette) : NULL;
    return nv2a_tex_decode_level(src, st->color, w, h, pal, st->pal_len, s_decode) == bytes;
}

/* Offset, filtering, palette contents and render-target ownership can change
 * while the Xbox mip layout stays the same. Cache only the arithmetic. */
typedef struct {
    uint32_t color, width, height, levels, format_levels;
    int cube;
    uint32_t offset[17], face_stride;
} ChainShape;
static ChainShape s_chain_shapes[64];
static unsigned s_shape_hits, s_shape_misses, s_chain_hint_hits;

static const ChainShape *chain_shape(const struct nv2a_stage *st, int cube)
{
    uint32_t hash = (st->width * 0x9E3779B1u) ^ (st->height * 0x85EBCA77u) ^
                    (st->color << 9) ^ (st->fmt_levels << 3) ^ st->levels ^ (unsigned)cube;
    ChainShape *shape = &s_chain_shapes[(hash ^ (hash >> 16)) & 63u];
    if (shape->width == st->width && shape->height == st->height && shape->color == st->color &&
        shape->cube == cube && shape->levels == st->levels && shape->format_levels == st->fmt_levels) {
        s_shape_hits++;
        return shape;
    }
    s_shape_misses++;
    shape->width = st->width;
    shape->height = st->height;
    shape->color = st->color;
    shape->levels = st->levels;
    shape->format_levels = st->fmt_levels;
    shape->cube = cube;
    shape->face_stride = cube ? nv2a_tex_face_stride(st->color, st->width, st->height, 0, st->fmt_levels) : 0;
    shape->offset[0] = 0;
    for (unsigned l = 0; l < st->levels; l++) {
        uint32_t w = nv2a_tex_level_dim(st->width, l), h = nv2a_tex_level_dim(st->height, l);
        shape->offset[l + 1] = shape->offset[l] + nv2a_tex_extent(st->color, w, h, 0, 1);
    }
    return shape;
}

static int chain_matches(const GlTex *t, const struct nv2a_stage *st, uint32_t stride)
{
    return t && t->tex && t->va == st->offset && t->color == st->color &&
           t->w == st->width && t->h == st->height && t->face_stride == stride &&
           t->levels == st->levels && t->palette == st->palette && t->palette_len == st->pal_len;
}

/* The title can render into individual levels of a mip chain. Copy each
 * live image without reading it back, and decode only the guest levels.
 * Reuse the copies until the source surface receives another write. */
static GLuint mixed_chain_get(GlTex *t, const struct nv2a_stage *st, int stage, const ChainShape *shape)
{
    if (st->color != 0x06 && st->color != 0x07)
        return chain_error(st, stage, 0, "live mip color format needs implementation");
    int first = !t->mixed_chain;
    uint16_t old_mask = t->uploaded_from_gpu, live_mask = 0;
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    const uint8_t *src = mem + st->offset;
    uint32_t total = 0;
    edit_texture(GL_TEXTURE_2D, t->tex);
    if (first) {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, (GLint)t->levels - 1);
        if (st->color == 0x07)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, GL_ONE);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    }
    for (uint32_t l = 0; l < t->levels; l++) {
        uint32_t w = nv2a_tex_level_dim(st->width, l);
        uint32_t h = nv2a_tex_level_dim(st->height, l);
        uint32_t bytes = shape->offset[l + 1] - shape->offset[l];
        uint16_t bit = (uint16_t)(1u << l);
        uint8_t slot = t->level_source[l];
        GlSurf *rt = slot ? &s_surf[slot - 1] : NULL;
        if (rt) {
            live_mask |= bit;
            if (first || !(old_mask & bit) || t->level_stamp[l] != rt->revision) {
                if (rt->bpp != 4 || rt->w < w || rt->h < h || rt->pw != rt->w || rt->ph != rt->h)
                    return chain_error(st, stage, 0, "incompatible live mip surface");
                if (first)
                    glTexImage2D(GL_TEXTURE_2D, l, GL_RGBA8, w, h, 0, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
                bind_framebuffer(GL_READ_FRAMEBUFFER, rt->fbo);
                glCopyTexSubImage2D(GL_TEXTURE_2D, l, 0, 0, 0, 0, w, h);
                bind_framebuffer(GL_READ_FRAMEBUFFER, s_last->fbo);
                t->level_stamp[l] = rt->revision;
                if (glGetError() != GL_NO_ERROR)
                    return chain_error(st, stage, 0, "GL rejected live mip copy");
            }
        } else if (first || (old_mask & bit) || t->checked != s_frame) {
            uint64_t hash = bytes_hash((uint32_t)(src - mem), bytes);
            if (first || (old_mask & bit) || t->level_stamp[l] != hash) {
                if (!chain_decode(mem, src, st, w, h, bytes))
                    return chain_error(st, stage, 0, "guest mip decode failed");
                glTexImage2D(GL_TEXTURE_2D, l, GL_RGBA8, w, h, 0, GL_BGRA, GL_UNSIGNED_BYTE, s_decode);
                t->level_stamp[l] = hash;
                if (glGetError() != GL_NO_ERROR)
                    return chain_error(st, stage, 0, "GL rejected guest mip upload");
            }
        }
        src += bytes;
        total += w * h * 4;
    }
    t->mixed_chain = 1;
    t->uploaded_from_gpu = live_mask;
    t->used = t->checked = s_frame;
    if (first) {
        tex_account(t, total);
        static unsigned logged;
        if (logged++ < 8)
            fprintf(stderr, "[KFC-GL-RT] mip chain %08X %ux%u levels %u, GPU mask %04X\n",
                    st->offset, st->width, st->height, st->levels, live_mask);
    }
    return t->tex;
}

static GLuint chain_get(const struct nv2a_stage *st, int stage, int cube)
{
    uint32_t va = st->offset, w = st->width, h = st->height, color = st->color;
    uint32_t levels = st->levels;
    GlTex *t = NULL;
    if (cube != st->cube || !st->valid || !nv2a_tex_size_from_format(color) || st->dims > 2 ||
        (cube && (st->dims != 2 || w != h)) || w > 4096 || h > 4096 || !levels || levels > 16 ||
        (color == NV2A_TEX_P8 && !st->palette))
        return chain_error(st, stage, cube, "unsupported guest layout");
    const ChainShape *shape = chain_shape(st, cube);
    uint32_t bytes = shape->offset[levels], stride = shape->face_stride;
    uint64_t extent = 5ull * stride + bytes;
    unsigned faces = cube ? 6 : 1;
    GLenum tex_target = cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
    if (!bytes || (cube && bytes > stride) || !guest_tex_range(va, extent) ||
        (st->pal_len && !guest_tex_range(st->palette, 4ull * st->pal_len)))
        return chain_error(st, stage, cube, "invalid guest extent");
    static GlTex *hint[4];
    if (chain_matches(hint[stage], st, stride)) {
        t = hint[stage];
        s_chain_hint_hits++;
    } else {
        for (uint16_t i = s_tex_head[tex_bucket(va, color, w, h)]; i; i = s_tex_next[i - 1]) {
            if (chain_matches(&s_tex[i - 1], st, stride)) {
                t = &s_tex[i - 1];
                break;
            }
        }
    }
    int fresh = !t;
    if (fresh) {
        t = tex_allocate(va, color, w, h);
        t->face_stride = stride; t->levels = levels;
        t->palette = st->palette; t->palette_len = st->pal_len;
    }
    hint[stage] = t;
    if (fresh || t->surface_epoch != s_surface_epoch) {
        t->surface_levels = 0;
        if (cube) {
            for (unsigned f = 0; f < faces; f++)
                if (texture_target(surf_find(va + f * stride)))
                    return chain_error(st, stage, cube, "live cube face needs a GPU copy");
        } else {
            for (uint32_t l = 0; l < levels; l++) {
                GlSurf *rt = texture_target(surf_find(va + shape->offset[l]));
                t->level_source[l] = rt ? (uint8_t)(rt - s_surf + 1) : 0;
                if (rt)
                    t->surface_levels |= (uint16_t)(1u << l);
            }
        }
        t->surface_epoch = s_surface_epoch;
    }
    if (!cube) {
        for (unsigned bits = t->surface_levels; bits; bits &= bits - 1) {
            unsigned l = __builtin_ctz(bits);
            if (!texture_target(&s_surf[t->level_source[l] - 1])) {
                t->surface_levels &= ~(1u << l);
                t->level_source[l] = 0;
            }
        }
        if (t->surface_levels)
            return mixed_chain_get(t, st, stage, shape);
        if (t->mixed_chain) {
            fresh = 1;
            t->mixed_chain = 0;
        }
    }
    if (!fresh && t->checked == s_frame) return t->tex;
    uint64_t hash = bytes_hash(va, (uint32_t)extent);
    if (st->pal_len) hash ^= bytes_hash(st->palette, st->pal_len * 4) * 31u;
    if (!fresh && t->hash == hash) {
        t->used = t->checked = s_frame;
        return t->tex;
    }
    t->hash = hash; t->used = t->checked = s_frame;
    edit_texture(tex_target, t->tex);
    glTexParameteri(tex_target, GL_TEXTURE_MAX_LEVEL, (GLint)levels - 1);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    uint32_t compressed = color == 0x0C ? GL_COMPRESSED_RGBA_S3TC_DXT1_EXT :
                          color == 0x0E ? GL_COMPRESSED_RGBA_S3TC_DXT3_EXT :
                          color == 0x0F ? GL_COMPRESSED_RGBA_S3TC_DXT5_EXT : 0;
    const char *dxt = getenv("RECOMP_GL_DXT");
    if (dxt && *dxt == '0') compressed = 0;
    uint32_t total = 0;
    /* Try native DXT first (as with 2D); on driver rejection restart with
     * the existing Xbox decoder, so every face has the same GL format. */
    (void)glGetError();
    for (;;) {
        GLenum error = GL_NO_ERROR;
        total = 0;
        for (unsigned f = 0; f < faces && !error; f++) {
            const uint8_t *src = mem + va + f * stride;
            GLenum target = cube ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + f : GL_TEXTURE_2D;
            for (uint32_t l = 0; l < levels; l++) {
                uint32_t lw = nv2a_tex_level_dim(w, l), lh = nv2a_tex_level_dim(h, l);
                uint32_t n = shape->offset[l + 1] - shape->offset[l];
                if (compressed) {
                    glCompressedTexImage2D(target, l, compressed, lw, lh, 0, n, src);
                    total += n;
                } else {
                    if (!chain_decode(mem, src, st, lw, lh, n))
                        return chain_error(st, stage, cube, "unhandled face encoding");
                    glTexImage2D(target, l, GL_RGBA8, lw, lh, 0, GL_BGRA, GL_UNSIGNED_BYTE, s_decode);
                    total += lw * lh * 4;
                }
                src += n;
                if ((error = glGetError()) != GL_NO_ERROR) break;
            }
        }
        if (!error) break;
        if (!compressed) return chain_error(st, stage, cube, "GL rejected face upload");
        compressed = 0;
    }
    tex_account(t, total);
    s_new_obj = 1;
    gl_step_done("mip chain upload");
    static unsigned logged[2];
    if (logged[cube] < 8 || s_trace) {
        if (logged[cube] < 8) logged[cube]++;
        fprintf(stderr, "[KFC-GL-%s] stage %d addr %08X format %02X %ux%u, levels %u/%u, stride %u, %s\n",
                cube ? "CUBE" : "MIP", stage, va, color, w, h, levels, st->fmt_levels, stride, compressed ? "DXT" : "decoded");
    }
    return t->tex;
}

static void bind_chain(const uint32_t *regs, unsigned base, int i, int cube)
{
    const struct nv2a_stage *st = &s_batch->stages[i];
    GLuint tex = chain_get(st, i, cube);
    if (!tex) return;
    GLenum target = cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
    bind_texture(target, tex);
    TexParam *tp = &s_tex_param[tex % TEX_PARAM_SLOTS];
    uint32_t addr = regs[base + 2], filter = st->filter;
    /* Sampler bits are compared directly: filter also carries the LOD bias. */
    uint32_t control = regs[base + 3];
    if (tp->id == tex && tp->key == filter && tp->cube_addr == addr && tp->cube_control == control) return;
    activate_stage();
    tp->id = tex; tp->key = filter; tp->cube_addr = addr; tp->cube_control = control;
    static const GLint mins[] = {GL_LINEAR, GL_NEAREST, GL_LINEAR, GL_NEAREST_MIPMAP_NEAREST,
        GL_LINEAR_MIPMAP_NEAREST, GL_NEAREST_MIPMAP_LINEAR, GL_LINEAR_MIPMAP_LINEAR, GL_LINEAR};
    unsigned min = (filter >> 16) & 0x3F;
    glTexParameteri(target, GL_TEXTURE_WRAP_S, wrap_mode(st->addr_u));
    glTexParameteri(target, GL_TEXTURE_WRAP_T, wrap_mode(st->addr_v));
    if (cube) glTexParameteri(target, GL_TEXTURE_WRAP_R, wrap_mode((addr >> 16) & 0xF));
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER,
                    nv2a_tex_filter_linear(filter, 1) ? GL_LINEAR : GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, min < sizeof mins / sizeof *mins ? mins[min] : GL_LINEAR);
    glTexParameteri(target, GL_TEXTURE_MIN_LOD, st->lod_min);
    glTexParameteri(target, GL_TEXTURE_MAX_LOD, st->lod_max);
    glTexParameterf(target, GL_TEXTURE_LOD_BIAS, nv2a_tex_lod_bias(filter));
}

/* A surface kept taller than its clip (surf_get) and sampled as a texture
 * of the clip's size: texcoords cover the w x h texels at the top left, not
 * the whole surface. A texture of the surface's logical or real size keeps
 * the old full-surface mapping (anti-aliased surfaces). */
static void rt_scale(uint32_t w, uint32_t h, uint32_t sw, uint32_t sh,
                     uint32_t aa_sx, uint32_t aa_sy, float scale[2])
{
    uint32_t lw = sw / (aa_sx ? aa_sx : 1), lh = sh / (aa_sy ? aa_sy : 1);

    if (w < lw) scale[0] *= (float)w / (float)lw;
    if (h < lh) scale[1] *= (float)h / (float)lh;
}

/* A separate RGBA image gives the guest the packed bytes without sampling
 * a depth attachment from the framebuffer it is drawing into. */
static int pack_depth_on_gpu(GlDepth *d)
{
    if (!d->is_texture || (!d->reciprocal && s_zeta_pack_failed))
        return 0;
    if (!d->stencil_view) {
        glGetError();
        glActiveTexture(GL_TEXTURE0 + 5);
        d->stencil_view = nv2a_zeta_stencil_view(d->storage);
        restore_guest_texture_unit();
        if (!d->stencil_view) {
            fprintf(stderr, "[KFC-GL-ZETA] stencil view unavailable; using packed readback\n");
            s_zeta_pack_failed = 1;
            return 0;
        }
    }

    GpuTimingSlot *sample = s_gpu_timing_current;
    int measure = sample && sample->depth < 2;
    unsigned query = measure ? GPU_DEPTH_START + (unsigned)sample->depth * 2 : 0;
    if (measure)
        glQueryCounter(sample->query[query], GL_TIMESTAMP);
    else if (sample)
        sample->extra_packs++;
    if (d->reciprocal) {
        nv2a_zeta_recip_pack(&s_recip_pack, d->storage, d->stencil_view, d->packed, d->pw, d->ph);
        s_early_z.packs++;
    } else {
        nv2a_zeta_pack_draw(&s_zeta_pack, d->storage, d->stencil_view, d->packed, d->pw, d->ph);
    }
    if (measure) {
        glQueryCounter(sample->query[query + 1], GL_TIMESTAMP);
        sample->depth++;
    }
    s_draw_fbo_valid = 0;
    bind_framebuffer(GL_DRAW_FRAMEBUFFER, s_last->fbo);
    s_view_w = s_view_h = 0;
    set_surface_viewport(s_last->pw, s_last->ph);
    glBindVertexArray(s_vao);
    glUseProgram(s_cur_prog);
    restore_guest_texture_unit();
    state_dirty(STATE_SCISSOR | STATE_BLEND | STATE_CULL | STATE_DEPTH | STATE_DEPTH_MASK | STATE_STENCIL | STATE_COLOR);

    if (d->reciprocal && !d->packed_revision && glGetError() != GL_NO_ERROR) {
        s_state = -1;
        s_error = "W early-Z GPU depth packing failed";
        return 0;
    }
    if (!d->reciprocal && !s_zeta_pack_active) {
        GLenum error = glGetError();
        if (error != GL_NO_ERROR) {
            fprintf(stderr, "[KFC-GL-ZETA] GPU pack failed (GL %04X); using packed readback\n", error);
            s_zeta_pack_failed = 1;
            return 0;
        }
        fprintf(stderr, "[KFC-GL-ZETA] GPU packing active at frame %u (%ux%u)\n", s_frame, d->pw, d->ph);
        s_zeta_pack_active = 1;
    }
    return 1;
}

/* Byte-exact reference for drivers without packed texture views. */
static int pack_depth_through_pbo(const GlDepth *d)
{
    static int unavailable;
    if (unavailable)
        return 0;
    if (!glReadBuffer || !glDrawBuffer) {
        fprintf(stderr, "[KFC-GL-ZETA] packed depth framebuffer functions unavailable\n");
        unavailable = 1;
        return 0;
    }
    int first_transfer = !s_depth_read_fbo;
    if (first_transfer) {
        glGenFramebuffers(1, &s_depth_read_fbo);
        bind_framebuffer(GL_FRAMEBUFFER, s_depth_read_fbo);
        glReadBuffer(GL_NONE);
        glDrawBuffer(GL_NONE);
        bind_framebuffer(GL_DRAW_FRAMEBUFFER, s_last->fbo);
        glGenBuffers(1, &s_depth_transfer);
    } else {
        bind_framebuffer(GL_READ_FRAMEBUFFER, s_depth_read_fbo);
    }
    if (s_depth_read_storage != d->storage || s_depth_read_is_texture != d->is_texture) {
        depth_attach(GL_READ_FRAMEBUFFER, d->storage, d->is_texture);
        s_depth_read_storage = d->storage;
        s_depth_read_is_texture = d->is_texture;
    }
    if (first_transfer && glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "[KFC-GL-ZETA] packed depth framebuffer incomplete\n");
        unavailable = 1;
        return 0;
    }
    if (first_transfer)
        glGetError();
    GLsizeiptr bytes = (GLsizeiptr)d->pw * d->ph * 4;
    glBindBuffer(GL_PIXEL_PACK_BUFFER, s_depth_transfer);
    if (bytes > s_depth_transfer_size) {
        glBufferData(GL_PIXEL_PACK_BUFFER, bytes, NULL, GL_STREAM_COPY);
        s_depth_transfer_size = bytes;
    }
    glReadPixels(0, 0, d->pw, d->ph, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, NULL);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, s_depth_transfer);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, d->pw, d->ph, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    if (first_transfer) {
        GLenum error = glGetError();
        if (error != GL_NO_ERROR) {
            fprintf(stderr, "[KFC-GL-ZETA] packed readback unavailable (GL %04X)\n", error);
            unavailable = 1;
            return 0;
        }
        fprintf(stderr, "[KFC-GL-ZETA] packed readback active at frame %u (%ux%u)\n", s_frame, d->pw, d->ph);
    }
    return 1;
}

/* The title reads a matching Z24S8 layout as linear A8R8G8B8. Keep the
 * same-frame ownership and invalidate cached bytes on every depth write. */
static GLuint depth_texture(uint32_t va, uint32_t w, uint32_t h, uint32_t pitch)
{
    GlDepth *d = NULL;
    for (unsigned i = 0; i < GL_MAX_DEPTH; i++) {
        GlDepth *candidate = &s_depth[i];
        if (candidate->storage && candidate->va == va && candidate->revision &&
            candidate->written_frame == s_frame && candidate->format == 2 &&
            candidate->pitch == pitch && candidate->pw == w && candidate->ph == h) {
            d = candidate;
            break;
        }
    }
    if (!d)
        return 0;
    if (d->packed && d->packed_revision == d->revision) {
        s_depth_reuses++;
        return d->packed;
    }

    uint64_t start = hz_now();
    if (!d->packed) {
        glGenTextures(1, &d->packed);
        tex_param_forget(d->packed);
        edit_texture(GL_TEXTURE_2D, d->packed);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
    }
    if (pack_depth_on_gpu(d)) {
        s_depth_gpu_packs++;
    } else {
        if (d->reciprocal)
            return 0;
        edit_texture(GL_TEXTURE_2D, d->packed);
        if (!pack_depth_through_pbo(d))
            return 0;
        s_depth_pbo_reads++;
    }
    d->packed_revision = d->revision;
    s_depth_bytes += (uint64_t)w * h * 4;
    s_depth_ns += hz_now() - start;
    gl_step_done("packed depth texture");
    return d->packed;
}

static void depth_written(const uint32_t *regs, const GlSurf *s)
{
    GlDepth *d = s_active_depth;
    if (!d)
        return;
    d->revision++;
    d->written_frame = s_frame;
    d->pitch = regs[0x20C / 4] >> 16;
    d->format = s->w == s->pw && s->h == s->ph ? (regs[0x208 / 4] >> 4) & 0xF : 0;
}

/* A guest blit can recycle the address between the depth write and the
 * texture read, so the now-current guest bytes must win. */
void nv2a_gl_depth_guest_write(uint32_t va, uint32_t bytes)
{
    for (unsigned i = 0; i < GL_MAX_DEPTH; i++) {
        GlDepth *d = &s_depth[i];
        if (!d->format || d->written_frame != s_frame ||
            !nv2a_rt_overlap(va & 0x07FFFFFFu, bytes, d->va & 0x07FFFFFFu, d->pitch * d->ph))
            continue;
        d->format = 0;
        if (s_w_depth_audit)
            s_w_audit.guest_overwrites++;
        /* The same address may already have been sampled as ordinary
         * guest memory earlier in the frame. Check its bytes again. */
        uint32_t bucket = tex_bucket(d->va, 0x12, d->pw, d->ph);
        for (uint32_t slot = s_tex_head[bucket]; slot; slot = s_tex_next[slot - 1]) {
            GlTex *t = &s_tex[slot - 1];
            if (t->va == d->va && t->color == 0x12 && t->w == d->pw && t->h == d->ph)
                t->checked = s_frame - 1;
        }
    }
}

/* Bind stage `i` from the method shadow; returns the texcoord scale. */
static void bind_stage(const uint32_t *regs, int i, float scale[2])
{
    uint32_t base = (0x1B00u + (uint32_t)i * 0x40u) / 4;
    uint32_t control0 = regs[base + 3];
    uint32_t format = regs[base + 1];
    uint32_t color = (format >> 8) & 0xFF;
    uint32_t va, w, h, pitch = 0;
    GLuint tex = 0;
    GlSurf *rt;

    scale[0] = scale[1] = 1.0f;
    s_stage = i;
    unsigned mode = (regs[0x1E70 / 4] >> (5 * i)) & 31;
    const struct nv2a_stage *st = &s_batch->stages[i];
    if (mode == 17) return;  /* Arithmetic only. */
    int cube = mode == 3 || mode == 12;
    if (cube || (mode && mode != 4 && mode != 5 && st->levels > 1 && nv2a_tex_filter_mip(st->filter))) {
        bind_chain(regs, base, i, cube);
        return;
    }
    if (!(control0 & 0x40000000u) || !regs[base]) {
        bind_tex(0);
        return;
    }
    va = s_batch->tex_va[i];
    if (tex_size_from_format(color)) {
        w = 1u << ((format >> 20) & 0xF);
        h = 1u << ((format >> 24) & 0xF);
    } else {
        uint32_t rect = regs[base + 7];
        w = rect >> 16;
        h = rect & 0xFFFF;
        pitch = regs[base + 4] >> 16;
        if (w) scale[0] = 1.0f / (float)w;
        if (h) scale[1] = 1.0f / (float)h;
    }
    if (!w || !h || w > 4096 || h > 4096) {
        bind_tex(0);
        return;
    }
    s_palette_reg = regs[base + 8];          /* SET_TEXTURE_PALETTE */
    s_palette_va = s_batch->pal_va[i];
    rt = texture_target(surf_find(va));
    if (rt) {
        tex = rt->tex;
        /* The image the title samples is the logical one; the FBO holds it
         * at the anti-aliased size. Normalised coordinates cover both. */
        rt_scale(w, h, rt->w, rt->h, rt->aa_sx, rt->aa_sy, scale);
    } else {
        if (color == 0x12) {
            s_preparing_ordinary_textures = 0;
            tex = depth_texture(va, w, h, pitch);
        }
        if (!tex)
            tex = tex_get(va, color, w, h, pitch);
    }
    bind_tex(tex);
    {
        /* Sampler state lives in the texture object: set it only when it
         * differs from what that texture last got. A texture id reused for a
         * new texture starts from GL's defaults, so the cache entry is keyed
         * by id and invalidated where textures are created (tex_param_forget). */
        uint32_t addr = regs[base + 2];
        uint32_t filter = regs[base + 5];
        GLint mag = ((filter >> 24) & 0xF) == 1 ? GL_NEAREST : GL_LINEAR;
        GLint min = ((filter >> 16) & 0xFF) == 1 ? GL_NEAREST : GL_LINEAR;
        uint32_t key = (addr & 0xF0F) | ((uint32_t)(mag == GL_NEAREST) << 16)
                     | ((uint32_t)(min == GL_NEAREST) << 17) | 0x80000000u;
        TexParam *tp = &s_tex_param[tex % TEX_PARAM_SLOTS];
        if (tp->id != tex || tp->key != key) {
            activate_stage();
            tp->id = tex;
            tp->key = key;
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap_mode(addr & 0xF));
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap_mode((addr >> 8) & 0xF));
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, mag);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, min);
        }
    }
}

/* ── Programs ─────────────────────────────────────────────────────── */

typedef struct {
    uint64_t   vkey;            /* 0: fixed-function; else program hash */
    Nv2aPshKey pkey;
    GLuint     prog;
    uint16_t   cmp_mask;
    uint16_t   inputs;           /* active v0..v15 from the linked program */
    GLint      u_c, u_surf, u_aa, u_m, u_vpoff, u_xform, u_vfog;
    GLint      u_t[4], u_tscale, u_c0, u_c1, u_fc0, u_fc1, u_fogcolor, u_afunc, u_aref;
    GLint      u_bump, u_bumpls;
    float      bump[4][4], bumpls[4][2];
    uint32_t   used;
    int        vpc_valid;       /* vpc holds what this program's "c" was given */
    uint32_t   vpc_gen;         /* ... as of the executor's constant version */
    int        vpc_count;       /* active prefix of the constant array */
    int        vpc_rows;        /* c[i]'s location is u_c + i: rows can go alone */
    uint32_t   hash;            /* bucket of (vkey, pkey) */
    int        next;            /* chain in s_prog_head, index + 1 */
    float      vpc[192][4];
    int        uni_valid;       /* uni holds the rest of its uniforms */
    uint32_t   combiner[2][8];
    struct GlUni {
        float surf[4], aa[2], m[16], vpoff[4], tscale[4][2];
        float fog[4], vfog[4], fc[2][4], aref;
        int   xform, afunc;
    } uni;
} GlProg;

#define GL_MAX_PROG 1024
static GlProg s_prog[GL_MAX_PROG];
static uint32_t s_prog_made, s_prog_live;
#define PROG_BUCKETS 1024
static int s_prog_head[PROG_BUCKETS];      /* index + 1 */
static uint32_t prog_bucket(uint64_t vkey, const Nv2aPshKey *pk, uint16_t cmp_mask)
{
    const uint32_t *w = (const uint32_t *)pk;
    uint64_t h = vkey ^ 1469598103934665603ull ^ cmp_mask;
    size_t i;
    for (i = 0; i < sizeof *pk / 4; i++)
        h = (h ^ w[i]) * 1099511628211ull;
    return (uint32_t)(h ^ (h >> 32)) & (PROG_BUCKETS - 1);
}
static void prog_unlink(GlProg *p)
{
    int *at = &s_prog_head[p->hash], i = (int)(p - s_prog) + 1;
    while (*at) {
        if (*at == i) { *at = p->next; return; }
        at = &s_prog[*at - 1].next;
    }
}

uint32_t nv2a_gl_program_count(void) { return s_prog_live; }

static GLuint compile(GLenum type, const char *const *src, int n)
{
    GLuint sh = glCreateShader(type);
    GLint ok = 0;

    glShaderSource(sh, n, src, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        int i;
        glGetShaderInfoLog(sh, sizeof log, NULL, log);
        fprintf(stderr, "  [GL] %s shader failed:\n%s\n",
                type == GL_VERTEX_SHADER ? "vertex" : "fragment", log);
        if (s_trace)
            for (i = 0; i < n; i++)
                fprintf(stderr, "%s", src[i]);
        glDeleteShader(sh);s_state=-1;
        return 0;
    }
    return sh;
}

static uint64_t prog_hash(const Nv2aRawBatch *b)
{
    uint64_t h = 1469598103934665603ull;
    uint32_t pc, k;

    for (pc = b->vp_start; pc < b->vp_slots; pc++) {
        for (k = 0; k < 4; k++)
            h = (h ^ b->vp_program[pc][k]) * 1099511628211ull;
        if (b->vp_program[pc][3] & 1)           /* FINAL */
            break;
    }
    return h ? h : 1;
}

/* A single vertex program is paired with many different register combiners.
 * Keep compiled vertex stages on this context so each distinct linked program
 * can use one without regenerating or compiling the same GLSL. */
#define GL_VERTEX_SHADER_CACHE_SIZE 64
static struct {
    uint64_t key;
    uint32_t start, count, used;
    uint16_t cmp_mask;
    int early_z;
    uint32_t code[136][4];
    GLuint shader;
} s_vertex_shaders[GL_VERTEX_SHADER_CACHE_SIZE];
static uint32_t s_vertex_compiles, s_vertex_reuses;
static int s_vertex_cache_enabled;

/* Construct IEEE binary32 directly. With n = 9 or 10, the divisor is
 * 2^n-1. For nonzero magnitude m, normalize m to a 24-bit significand q.
 * The rounded significand is q + round(q/(2^n-1)). Two folds implement
 * the latter integer division without approximating the reciprocal.
 * The final addition naturally carries into the exponent for m = 2^n-1. */
static const char cmp_glsl[] =
    "float kfc_cmp_component(int v, uint n) {\n"
    "    if (v == 0) return 0.0;\n"
    "    uint m = uint(abs(v)), d = (1u << n) - 1u;\n"
    "    uint e = (floatBitsToUint(float(m)) >> 23u) & 255u;\n"
    "    uint q = m << (150u - e);\n"
    "    uint a = q + (d >> 1u);\n"
    "    uint f = (a >> n) + (a & d);\n"
    "    uint g = (f >> n) + (f & d);\n"
    "    uint frac = q - 0x800000u + (a >> n) + (f >> n) + uint(g >= d);\n"
    "    uint bits = ((e - n) << 23u) + frac;\n"
    "    return uintBitsToFloat(bits | (v < 0 ? 0x80000000u : 0u));\n"
    "}\n"
    "vec4 kfc_unpack_cmp(uint p) {\n"
    "    return vec4(kfc_cmp_component(int(p << 21u) >> 21, 10u),\n"
    "                kfc_cmp_component(int(p << 10u) >> 21, 10u),\n"
    "                kfc_cmp_component(int(p) >> 22, 9u), 1.0);\n"
    "}\n";

static int cmp_vertex_sources(uint16_t mask, int early_z, char *prefix, size_t prefix_size,
                             char *suffix, size_t suffix_size)
{
    const char *src = nv2a_gl_vsh_prelude();
    const char *line = strchr(src, '\n');
    if (!line)
        return 0;
    size_t used = (size_t)(++line - src);
    if (used >= prefix_size)
        return 0;
    memcpy(prefix, src, used);
    if (early_z) {
        const char version[] = "#version 430 core\n#define NV2A_W_EARLY_Z 1\n";
        used = sizeof version - 1;
        if (used >= prefix_size)
            return 0;
        memcpy(prefix, version, used);
    }
    for (unsigned a = 0; a < NV2A_RAW_ATTRS; a++) {
        const char *next = strchr(line, '\n');
        if (!next)
            return 0;
        int n;
        if (mask & (1u << a))
            n = snprintf(prefix + used, prefix_size - used,
                         "layout(location = %u) in uint kfc_cmp%u; vec4 v%u;\n", a, a, a);
        else
            n = snprintf(prefix + used, prefix_size - used, "%.*s", (int)(next + 1 - line), line);
        if (n < 0 || (size_t)n >= prefix_size - used)
            return 0;
        used += n;
        line = next + 1;
    }
    int n = snprintf(prefix + used, prefix_size - used, "%s%s#define main kfc_main\n",
                     line, cmp_glsl);
    if (n < 0 || (size_t)n >= prefix_size - used)
        return 0;

    n = snprintf(suffix, suffix_size, "\n#undef main\nvoid main() {\n");
    if (n < 0 || (size_t)n >= suffix_size)
        return 0;
    used = (size_t)n;
    for (uint32_t bits = mask; bits; bits &= bits - 1) {
        unsigned a = __builtin_ctz(bits);
        n = snprintf(suffix + used, suffix_size - used,
                     "    v%u = kfc_unpack_cmp(kfc_cmp%u);\n", a, a);
        if (n < 0 || (size_t)n >= suffix_size - used)
            return 0;
        used += n;
    }
    n = snprintf(suffix + used, suffix_size - used, "    kfc_main();\n}\n");
    return n >= 0 && (size_t)n < suffix_size - used;
}

static GLuint vertex_shader(const Nv2aRawBatch *b, uint64_t key, uint16_t cmp_mask, int early_z, int *cached)
{
    static char body[256 * 1024], cmp_prefix[8192], cmp_suffix[1024];
    uint32_t start = key ? b->vp_start : 0;
    uint32_t count = 0;
    const uint32_t (*code)[4] = NULL;
    int cache = s_vertex_cache_enabled &&
                (!key || (b->vp_program && start < b->vp_slots && b->vp_slots <= 136));
    unsigned victim = 0;

    *cached = cache;
    if (cache) {
        if (key) {
            code = b->vp_program + start;
            for (uint32_t pc = start; pc < b->vp_slots; pc++) {
                count++;
                if (b->vp_program[pc][3] & 1u)
                    break;
            }
        }
        for (unsigned i = 0; i < GL_VERTEX_SHADER_CACHE_SIZE; i++) {
            if (s_vertex_shaders[i].shader && s_vertex_shaders[i].key == key &&
                s_vertex_shaders[i].start == start && s_vertex_shaders[i].count == count &&
                s_vertex_shaders[i].cmp_mask == cmp_mask && s_vertex_shaders[i].early_z == early_z &&
                (!count || !memcmp(s_vertex_shaders[i].code, code, count * sizeof(*code)))) {
                s_vertex_reuses++;
                s_vertex_shaders[i].used = s_vertex_compiles + s_vertex_reuses;
                return s_vertex_shaders[i].shader;
            }
            if (s_vertex_shaders[i].used < s_vertex_shaders[victim].used)
                victim = i;
        }
    }
    const char *source[5] = { nv2a_gl_vsh_prelude(), nv2a_gl_vsh_fixed(), NULL, NULL, NULL };
    int source_count = 2;
    if (key) {
        if (nv2a_gl_vsh_program(b->vp_program, b->vp_slots, b->vp_start,
                                body, sizeof body) < 0)
            return 0;
        source[1] = body;
        source[2] = nv2a_gl_vsh_main_program();
        source_count = 3;
    }
    if (cmp_mask) {
        if (!cmp_vertex_sources(cmp_mask, early_z, cmp_prefix, sizeof cmp_prefix, cmp_suffix, sizeof cmp_suffix))
            return 0;
        source[0] = cmp_prefix;
        source[source_count++] = cmp_suffix;
    } else if (early_z) {
        source[0] = strchr(source[0],'\n') + 1;
        for (int i = source_count++; i > 0; i--)
            source[i] = source[i-1];
        source[0] = "#version 430 core\n#define NV2A_W_EARLY_Z 1\n";
    }
    GLuint shader = compile(GL_VERTEX_SHADER, source, source_count);
    if (!shader)
        return 0;
    s_vertex_compiles++;
    if (cache) {
        if (s_vertex_shaders[victim].shader)
            glDeleteShader(s_vertex_shaders[victim].shader);
        s_vertex_shaders[victim].shader = shader;
        s_vertex_shaders[victim].key = key;
        s_vertex_shaders[victim].start = start;
        s_vertex_shaders[victim].cmp_mask = cmp_mask;
        s_vertex_shaders[victim].early_z = early_z;
        s_vertex_shaders[victim].count = count;
        s_vertex_shaders[victim].used = s_vertex_compiles + s_vertex_reuses;
        if (count)
            memcpy(s_vertex_shaders[victim].code, code, count * sizeof(*code));
    }
    return shader;
}

/* Different vertex programs can link against identical register combiners.
 * Only consult this bounded cache when a complete linked program is missing. */
#define GL_FRAGMENT_SHADER_CACHE_SIZE 128
static struct {
    Nv2aPshKey key;
    GLuint shader;
    uint32_t used;
} s_fragment_shaders[GL_FRAGMENT_SHADER_CACHE_SIZE];
static uint32_t s_fragment_compiles, s_fragment_reuses;
static int s_fragment_cache_enabled;

static GLuint fragment_shader(const Nv2aPshKey *key)
{
    static char body[64 * 1024];
    unsigned victim = 0;
    if (s_fragment_cache_enabled) {
        for (unsigned i = 0; i < GL_FRAGMENT_SHADER_CACHE_SIZE; i++) {
            if (s_fragment_shaders[i].shader &&
                !memcmp(&s_fragment_shaders[i].key, key, sizeof *key)) {
                s_fragment_reuses++;
                s_fragment_shaders[i].used = s_fragment_compiles + s_fragment_reuses;
                return s_fragment_shaders[i].shader;
            }
            if (s_fragment_shaders[i].used < s_fragment_shaders[victim].used)
                victim = i;
        }
    }
    int n = (key->w_depth_max & NV2A_PSH_NO_ALPHA) ?
            nv2a_gl_psh_no_alpha_test(key, body, sizeof body) :
            nv2a_gl_psh(key, body, sizeof body);
    if (n < 0)
        return 0;
    const char *source = body;
    GLuint shader = compile(GL_FRAGMENT_SHADER, &source, 1);
    if (!shader)
        return 0;
    s_fragment_compiles++;
    if (s_fragment_cache_enabled) {
        if (s_fragment_shaders[victim].shader)
            glDeleteShader(s_fragment_shaders[victim].shader);
        s_fragment_shaders[victim].key = *key;
        s_fragment_shaders[victim].shader = shader;
        s_fragment_shaders[victim].used = s_fragment_compiles + s_fragment_reuses;
    }
    return shader;
}

/* ── Programs remembered across runs ─────────────────────────────────
 *
 * Mesa compiles a program the first time a draw needs it, ~40 ms each on
 * the Switch; a race start needs ~40 new ones and stalled 1.5 s over two
 * frames. Each program compiled is appended to a file (what building it
 * takes: transform mode, program slots, combiner key), and at start-up the
 * renderer compiles everything in it before the title draws, so a later run
 * finds them ready. RECOMP_PROG_CACHE=<path> moves the file, =0 disables. */
#define PROG_REC_MAGIC 0x3450564Eu          /* "NVP4": dot mapping and W-depth shader key */
typedef struct {
    uint32_t   magic, xform, vp_start, slots;
    Nv2aPshKey pk;
    uint32_t   prog[136][4];
} ProgRec;
static int s_prewarming;
typedef enum { RECIPE_LEGACY, RECIPE_EARLY_Z, RECIPE_NO_ALPHA } RecipeKind;
#define RECIPE_BATCH 8
static ProgRec s_recipe_batch[3][2][RECIPE_BATCH];
static unsigned s_recipe_counts[3][2], s_pending_recipes;
static unsigned s_recipe_written, s_recipe_writes;

static RecipeKind recipe_kind(uint32_t flags)
{
    if (flags & (NV2A_PSH_W_VERTEX | NV2A_PSH_W_RECIPROCAL | NV2A_PSH_Z_RECIPROCAL))
        return RECIPE_EARLY_Z;
    return flags & NV2A_PSH_NO_ALPHA ? RECIPE_NO_ALPHA : RECIPE_LEGACY;
}

static const char *prog_cache_path(int packed, RecipeKind kind)
{
    const char *e = getenv("RECOMP_PROG_CACHE");
    if (e && *e == '0' && !e[1])
        return NULL;
    if (e && *e) {
        static char packed_path[512];
        if (!packed && kind == RECIPE_LEGACY)
            return e;
        int n = snprintf(packed_path, sizeof packed_path, "%s%s%s", e,
                         packed ? ".cmp1" : "", kind == RECIPE_NO_ALPHA ? ".na1" :
                         kind == RECIPE_EARLY_Z ? ".w1" : "");
        return n >= 0 && (size_t)n < sizeof packed_path ? packed_path : NULL;
    }
#if defined(__SWITCH__)
    if (kind == RECIPE_NO_ALPHA)
        return packed ? "sdmc:/switch/kungfuchaos/gl-progcache-na1-cmp.bin" :
                        "sdmc:/switch/kungfuchaos/gl-progcache-na1.bin";
    if (kind == RECIPE_EARLY_Z)
        return packed ? "sdmc:/switch/kungfuchaos/gl-progcache-w1-cmp.bin" :
                        "sdmc:/switch/kungfuchaos/gl-progcache-w1.bin";
    return packed ? "sdmc:/switch/kungfuchaos/gl-progcache-cmp1.bin" :
                    "sdmc:/switch/kungfuchaos/gl-progcache-nvp4.bin";
#else
    if (kind == RECIPE_NO_ALPHA)
        return packed ? "build/kfc-gl-progcache-na1-cmp.bin" : "build/kfc-gl-progcache-na1.bin";
    if (kind == RECIPE_EARLY_Z)
        return packed ? "build/kfc-gl-progcache-w1-cmp.bin" : "build/kfc-gl-progcache-w1.bin";
    return packed ? "build/kfc-gl-progcache-cmp1.bin" : "build/kfc-gl-progcache-nvp4.bin";
#endif
}

static void prog_cache_write(RecipeKind kind, unsigned packed)
{
    unsigned count = s_recipe_counts[kind][packed];
    const char *path = prog_cache_path(packed, kind);
    FILE *f = path ? fopen(path, "ab") : NULL;
    size_t written = f ? fwrite(s_recipe_batch[kind][packed], sizeof(ProgRec), count, f) : 0;
    int closed = f && fclose(f) == 0;
    if (written == count && closed) {
        s_recipe_written += count;
        s_recipe_writes++;
    } else {
        static int warned;
        if (!warned++)
            fprintf(stderr, "[KFC-GL-SHADERS] could not save shader recipes\n");
    }
    s_recipe_counts[kind][packed] = 0;
    s_pending_recipes &= ~(1u << (kind * 2 + packed));
}

static void prog_cache_flush(void)
{
    for (unsigned bits = s_pending_recipes; bits; bits &= bits - 1) {
        unsigned index = __builtin_ctz(bits);
        prog_cache_write((RecipeKind)(index / 2), index % 2);
    }
}

static void prog_cache_append(const Nv2aRawBatch *b, const Nv2aPshKey *pk, uint16_t cmp_mask)
{
    if (s_prewarming)
        return;
    RecipeKind kind = recipe_kind(pk->w_depth_max);
    unsigned packed = cmp_mask != 0;
    if (!prog_cache_path(packed, kind))
        return;
    ProgRec rec;
    memset(&rec, 0, sizeof rec);
    rec.magic = PROG_REC_MAGIC;
    rec.xform = b->xform == 2 ? 2 : 1;
    rec.pk = *pk;
    if (rec.xform == 2 && b->vp_program && b->vp_slots <= 136) {
        rec.vp_start = b->vp_start;
        rec.slots = b->vp_slots;
        memcpy(rec.prog, b->vp_program, (size_t)b->vp_slots * 16);
    }
    rec.xform |= (uint32_t)cmp_mask << 16;
    s_recipe_batch[kind][packed][s_recipe_counts[kind][packed]++] = rec;
    s_pending_recipes |= 1u << (kind * 2 + packed);
    if (s_recipe_counts[kind][packed] == RECIPE_BATCH)
        prog_cache_write(kind, packed);
}

static GlProg *prog_get(const Nv2aRawBatch *b, const Nv2aPshKey *pk, uint16_t cmp_mask);

static void prog_cache_prewarm(int packed, RecipeKind kind)
{
    const char *path = prog_cache_path(packed, kind);
    struct timespec t0, t1;
    ProgRec rec;
    unsigned n = 0, bad = 0, records = 0;
    FILE *f;
    if (!path || !(f = fopen(path, "rb")))
        return;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint32_t vertex_compiles = s_vertex_compiles, vertex_reuses = s_vertex_reuses;
    uint32_t fragment_compiles = s_fragment_compiles, fragment_reuses = s_fragment_reuses;
    uint32_t linked = s_prog_made;
    s_prewarming = 1;
    /* Leave room for the established recipes and live variants. The packed
     * path can compile its remaining recipes on first use. */
    while (s_prog_live < GL_MAX_PROG &&
           ((!packed && kind == RECIPE_LEGACY) || records++ < 128) &&
           fread(&rec, sizeof rec, 1, f) == 1) {
        Nv2aRawBatch bb;
        if (rec.magic != PROG_REC_MAGIC || rec.slots > 136) {
            bad++;
            break;
        }
        memset(&bb, 0, sizeof bb);
        uint16_t mask = rec.xform >> 16;
        if (!!mask != !!packed || recipe_kind(rec.pk.w_depth_max) != kind) {
            bad++;
            break;
        }
        if (kind == RECIPE_EARLY_Z && !s_early_z_no_discard && (rec.pk.w_depth_max & NV2A_PSH_NO_ALPHA))
            continue;
        bb.xform = rec.xform & 0xFFFFu;
        bb.vp_program = (const uint32_t (*)[4])rec.prog;
        bb.vp_slots = rec.slots ? rec.slots : 136;
        bb.vp_start = rec.vp_start;
        static uint32_t recipe_gen;
        bb.vp_prog_gen = 0x80000000u + recipe_gen++;
        nv2a_gl_psh_canonicalize(&rec.pk);
        if (prog_get(&bb, &rec.pk, mask))
            n++;
        else if (packed) {
            s_cmp_raw = 0;
            s_state = 1;
            fprintf(stderr, "[KFC-GL-RAW-CMP] prewarm failed, using CPU conversion\n");
            break;
        }
    }
    s_prewarming = 0;
    fclose(f);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fprintf(stderr, "  [GL] %u shader programs precompiled from %s in %.0f ms%s\n", n, path,
            (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6,
            bad ? " (file ends in a bad record)" : "");
    fprintf(stderr, "[KFC-GL-SHADERS] prewarm vertex compiles %u reuses %u\n",
            s_vertex_compiles - vertex_compiles, s_vertex_reuses - vertex_reuses);
    fprintf(stderr, "[KFC-GL-SHADERS] prewarm links %u fragment compiles %u reuses %u\n",
            s_prog_made - linked, s_fragment_compiles - fragment_compiles,
            s_fragment_reuses - fragment_reuses);
}

static GlProg *prog_get(const Nv2aRawBatch *b, const Nv2aPshKey *pk, uint16_t cmp_mask)
{
    static uint32_t last_gen;
    static uint64_t last_vkey;
    static GlProg *last;
    uint64_t vkey = 0;
    uint32_t bucket;
    GlProg *p = NULL, *victim = NULL;
    int i, vertex_cached;
    GLuint v, fr;
    GLint ok = 0;

    if (b->xform == 2) {
        /* The program's hash walks up to 136 slots: redo it only when the
         * executor says the program changed. */
        if (b->vp_prog_gen != last_gen || !last_vkey) {
            last_vkey = prog_hash(b);
            last_gen = b->vp_prog_gen;
        }
        vkey = last_vkey;
    }
    /* Runs of draws share their program. */
    if (last && last->prog && last->vkey == vkey && last->cmp_mask == cmp_mask && !memcmp(&last->pkey, pk, sizeof *pk)) {
        last->used = s_frame;
        return last;
    }
    bucket = prog_bucket(vkey, pk, cmp_mask);
    for (i = s_prog_head[bucket]; i; i = s_prog[i - 1].next) {
        GlProg *c = &s_prog[i - 1];
        if (c->prog && c->vkey == vkey && c->cmp_mask == cmp_mask && !memcmp(&c->pkey, pk, sizeof *pk)) {
            c->used = s_frame;
            last = c;
            return c;
        }
    }
    uint64_t miss_start = s_prewarming ? 0 : hz_now();
    for (i = 0; i < GL_MAX_PROG; i++) {
        GlProg *c = &s_prog[i];
        if (!c->prog) { if (!victim || victim->prog) victim = c; }
        else if (!victim || (victim->prog && c->used < victim->used)) victim = c;
    }
    p = victim;
    last = NULL;
    if (p->prog)
        prog_unlink(p);
    if (p->prog) {
        /* Delete it, not just forget it: an evicted program left alive
         * keeps its code in the driver's GPU code heap for good, and on the
         * Switch's Mesa a full code heap is a hung GPU. */
        glUseProgram(0);
        s_cur_prog = 0;
        glDeleteProgram(p->prog);
        s_prog_live--;
    }
    memset(p, 0, sizeof *p);
    if ((++s_prog_made % 100) == 0)
        fprintf(stderr, "  [GL] %u shader programs compiled (%u live)\n",
                s_prog_made, s_prog_live + 1);

    v = vertex_shader(b, vkey, cmp_mask, (pk->w_depth_max & NV2A_PSH_W_VERTEX) != 0, &vertex_cached);
    if (!v)
        goto finished;
    fr = fragment_shader(pk);
    if (!fr) {
        if (!vertex_cached)
            glDeleteShader(v);
        goto finished;
    }
    p->prog = glCreateProgram();
    glAttachShader(p->prog, v);
    glAttachShader(p->prog, fr);
    glLinkProgram(p->prog);
    glDetachShader(p->prog, v);
    glDetachShader(p->prog, fr);
    if (!vertex_cached)
        glDeleteShader(v);
    if (!s_fragment_cache_enabled)
        glDeleteShader(fr);
    glGetProgramiv(p->prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(p->prog, sizeof log, NULL, log);
        fprintf(stderr, "  [GL] link failed: %s\n", log);
        glDeleteProgram(p->prog);
        p->prog = 0;s_state=-1;
        goto finished;
    }
    s_prog_live++;
    s_new_obj = 1;
    prog_cache_append(b, pk, cmp_mask);
    p->vkey = vkey;
    p->cmp_mask = cmp_mask;
    p->pkey = *pk;
    p->used = s_frame;
    p->hash = bucket;
    p->next = s_prog_head[bucket];
    s_prog_head[bucket] = (int)(p - s_prog) + 1;
    last = p;
    p->u_c = glGetUniformLocation(p->prog, "c");
    if (p->u_c >= 0) {
        const GLchar *name = "c[0]";
        GLuint index = (GLuint)-1;
        GLint active = 0;
        char last[12];
        glGetUniformIndices(p->prog, 1, &name, &index);
        if (index != (GLuint)-1)
            glGetActiveUniformsiv(p->prog, 1, &index, GL_UNIFORM_SIZE, &active);
        p->vpc_count = active > 0 && active <= NV2A_VSH_CONSTANTS ? active : NV2A_VSH_CONSTANTS;
        snprintf(last, sizeof last, "c[%d]", p->vpc_count - 1);
        p->vpc_rows = glGetUniformLocation(p->prog, last) == p->u_c + p->vpc_count - 1;
    }
    p->u_surf = glGetUniformLocation(p->prog, "u_surf");
    p->u_aa = glGetUniformLocation(p->prog, "u_aa");
    p->u_m = glGetUniformLocation(p->prog, "u_m");
    p->u_vpoff = glGetUniformLocation(p->prog, "u_vpoff");
    p->u_vfog = glGetUniformLocation(p->prog, "u_vfog");
    p->u_xform = glGetUniformLocation(p->prog, "u_xform");
    p->u_tscale = glGetUniformLocation(p->prog, "u_tscale");
    p->u_bump = glGetUniformLocation(p->prog, "u_bump");
    p->u_bumpls = glGetUniformLocation(p->prog, "u_bumpls");
    p->u_c0 = glGetUniformLocation(p->prog, "u_c0");
    p->u_c1 = glGetUniformLocation(p->prog, "u_c1");
    p->u_fogcolor = glGetUniformLocation(p->prog, "u_fogcolor");
    p->u_fc0 = glGetUniformLocation(p->prog, "u_fc0");
    p->u_fc1 = glGetUniformLocation(p->prog, "u_fc1");
    p->u_afunc = glGetUniformLocation(p->prog, "u_alpha_func");
    p->u_aref = glGetUniformLocation(p->prog, "u_alpha_ref");
    glUseProgram(p->prog);
    s_cur_prog = p->prog;
    for (i = 0; i < NV2A_RAW_ATTRS; i++) {
        char name[16];
        snprintf(name, sizeof name, (cmp_mask & (1u << i)) ? "kfc_cmp%u" : "v%u", i);
        if (glGetAttribLocation(p->prog, name) >= 0)
            p->inputs |= (uint16_t)(1u << i);
    }
    for (i = 0; i < 4; i++) {
        char n[4] = { 't', (char)('0' + i), 0, 0 };
        p->u_t[i] = glGetUniformLocation(p->prog, n);
        if (p->u_t[i] >= 0)
            glUniform1i(p->u_t[i], i);
    }
    if (s_trace) {
        static int shown;
        if (shown++ < 4)
            fprintf(stderr, "  [GL] program %016llX linked\n", (unsigned long long)vkey);
    }
finished:
    if (!s_prewarming) {
        s_hz_progs++;
        s_hz_prog_ns += hz_now() - miss_start;
    }
    return p->prog ? p : NULL;
}

/* ── Context ──────────────────────────────────────────────────────── */

static int gl_supports(GLint core_minor, const char *extension)
{
    GLint major = 0, minor = 0, count = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    if (major > 4 || (major == 4 && minor >= core_minor))
        return 1;
    glGetIntegerv(GL_NUM_EXTENSIONS, &count);
    for (GLint i = 0; i < count; i++) {
        const char *name = (const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i);
        if (name && !strcmp(name, extension))
            return 1;
    }
    return 0;
}

static int ready(void)
{
    if (s_state)
        return s_state > 0;
    s_state = -1;
    s_trace = getenv("RECOMP_GL_TRACE") != NULL;
    const char *draw_detail = getenv("RECOMP_GL_DRAW_DETAIL");
    s_draw_detail = draw_detail && !strcmp(draw_detail, "1");
    const char *cmp_simd = getenv("RECOMP_GL_CMP_SIMD");
    const char *cmp_reuse = getenv("RECOMP_GL_CMP_REUSE");
    const char *draw_reuse_probe = getenv("RECOMP_GL_DRAW_REUSE_PROBE");
    const char *geometry_reuse = getenv("RECOMP_GL_GEOMETRY_REUSE");
    const char *state_reuse = getenv("RECOMP_GL_STATE_REUSE");
    s_geometry_mode = !geometry_reuse || !strcmp(geometry_reuse, "0") ? GEOMETRY_OFF :
                      geometry_reuse && !strcmp(geometry_reuse, "early") ? GEOMETRY_EARLY :
                      GEOMETRY_MATCH;
    s_state_reuse = (!state_reuse || strcmp(state_reuse, "0")) &&
                    !s_trace && !getenv("RECOMP_GL_WATCH") && !getenv("RECOMP_GL_FINISH");
    s_cmp_simd = !cmp_simd || strcmp(cmp_simd, "0");
    s_cmp_reuse = cmp_reuse && !strcmp(cmp_reuse, "1");
    s_draw_reuse_probe = draw_reuse_probe && !strcmp(draw_reuse_probe, "1");
    const char *linear = getenv("RECOMP_GL_PRESENT_LINEAR");
    if (linear && !strcmp(linear, "1"))
        s_present_filter = GL_LINEAR;
    if (nv2a_gl_adopt_window((void **)&s_win, (void **)&s_ctx)) {
        /* The host already made the window and context (a loading screen)
         * and has let go of the context: take it on this thread. */
        if (SDL_GL_MakeCurrent(s_win, s_ctx) != 0) {
            fprintf(stderr, "  [GL] adopting the window: %s\n", SDL_GetError());
            return 0;
        }
    } else {
        if (SDL_InitSubSystem(SDL_INIT_VIDEO) != 0) {
            fprintf(stderr, "  [GL] SDL video: %s\n", SDL_GetError());
            return 0;
        }
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
        SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
        s_win = SDL_CreateWindow("NV2A", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                 1280, 720, SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
        if (!s_win) {
            fprintf(stderr, "  [GL] window: %s\n", SDL_GetError());
            return 0;
        }
        s_ctx = SDL_GL_CreateContext(s_win);
        if (!s_ctx) {
            fprintf(stderr, "  [GL] context: %s\n", SDL_GetError());
            return 0;
        }
    }
    SDL_GL_SetSwapInterval(getenv("RECOMP_PRESENT_VSYNC") && !strcmp(getenv("RECOMP_PRESENT_VSYNC"),"0") ? 0 : 1);
    if (nv2a_gl_load(SDL_GL_GetProcAddress) != 0)
        return 0;
    fprintf(stderr, "  [GL] %s / %s / %s\n", (const char *)glGetString(GL_VENDOR),
            (const char *)glGetString(GL_RENDERER), (const char *)glGetString(GL_VERSION));
    {
        const char *e = getenv("RECOMP_GL_SCALE");
        GLint mt = 0, mr = 0;
        double k = e ? strtod(e, NULL) : 1.0;
        if (!(k > 0.0)) k = 1.0;                    /* unset, 0 or garbage */
        s_scale = k < 0.5 ? 0.5 : k > 4.0 ? 4.0 : k;
        glGetIntegerv(0x0D33, &mt);                 /* GL_MAX_TEXTURE_SIZE */
        glGetIntegerv(0x84E8, &mr);                 /* GL_MAX_RENDERBUFFER_SIZE */
        s_max_size = mt > 0 && mr > 0 ? (mt < mr ? mt : mr) : 4096;
        if (s_scale != 1.0)
            fprintf(stderr, "  [GL] rendering at %gx (RECOMP_GL_SCALE), surfaces up to %d\n",
                    s_scale, s_max_size);
    }
    {
        /* Which size presenting will use. SDL reports the window as created;
         * a host with a better answer (the Switch's EGL surface, which
         * follows the display) supplies it through nv2a_gl_screen_size. */
        int dw = 0, dh = 0, sw = 0, sh = 0;
        SDL_GL_GetDrawableSize(s_win, &dw, &dh);
        if (!nv2a_gl_screen_size(&sw, &sh)) { sw = dw; sh = dh; }
        fprintf(stderr, "  [GL] screen %dx%d, SDL drawable %dx%d\n", sw, sh, dw, dh);
    }
    const char *w_audit = getenv("RECOMP_GL_W_DEPTH_AUDIT");
    s_w_depth_audit = w_audit && !strcmp(w_audit, "1");
    if (s_w_depth_audit)
        fprintf(stderr, "[KFC-W-AUDIT] active, reports describe original GL draws and depth storage\n");
    const char *zeta_gpu = getenv("RECOMP_GL_ZETA_GPU");
    if ((!zeta_gpu || strcmp(zeta_gpu, "0")) && glTexStorage2D && glTextureView &&
        gl_supports(3, "GL_ARB_texture_view") && gl_supports(3, "GL_ARB_stencil_texturing"))
        nv2a_zeta_pack_init(&s_zeta_pack);
    const char *early_z = getenv("RECOMP_GL_W_EARLY_Z");
    if (early_z && !strcmp(early_z,"1")) {
        const char *reference = getenv("RECOMP_GL_W_EARLY_Z_FP64");
        const char *discard = getenv("RECOMP_GL_W_EARLY_Z_NO_DISCARD");
        int try_fast = !reference || strcmp(reference,"1");
        s_early_z_no_discard = !discard || strcmp(discard,"0");
        if (s_zeta_pack.program && glClipControl && gl_supports(5,"GL_ARB_clip_control")) {
            glClipControl(GL_LOWER_LEFT,GL_ZERO_TO_ONE);
            GLint clip = 0;
            glGetIntegerv(GL_CLIP_DEPTH_MODE,&clip);
            glClipControl(GL_LOWER_LEFT,GL_NEGATIVE_ONE_TO_ONE);
            if (clip == GL_ZERO_TO_ONE && glGetError() == GL_NO_ERROR)
                nv2a_zeta_recip_init(&s_recip_pack,try_fast);
        }
        fprintf(stderr,"[KFC-W-EARLYZ] %s\n",!s_recip_pack.program ?
                "unavailable, using legacy depth" : s_recip_pack.fast_decode ?
                "enabled, calibrated compensated FP32 pack" : "enabled, calibrated FP64 pack");
    }
    const char *no_alpha = getenv("RECOMP_GL_NO_ALPHA_DISCARD");
    s_legacy_no_discard = !s_recip_pack.program && no_alpha && !strcmp(no_alpha, "1");
    if (s_legacy_no_discard)
        fprintf(stderr, "[KFC-GL-NO-ALPHA] enabled with legacy depth\n");
    glGenVertexArrays(1, &s_vao);
    glBindVertexArray(s_vao);
    const char *streams = getenv("RECOMP_GL_VERTEX_STREAMS");
    if ((!streams || strcmp(streams, "0")) && glBindVertexBuffer &&
        glVertexAttribFormat && glVertexAttribBinding &&
        gl_supports(3, "GL_ARB_vertex_attrib_binding"))
        glGetIntegerv(GL_MAX_VERTEX_ATTRIB_RELATIVE_OFFSET, &s_stream_relative_limit);
    fprintf(stderr, "[KFC-GL-STREAM] %s vertex input\n",
            s_stream_relative_limit ? "separate format and buffer" : "legacy attribute pointer");
    const char *raw_cmp = getenv("RECOMP_GL_RAW_CMP");
#ifdef __SWITCH__
    s_cmp_raw = !raw_cmp || strcmp(raw_cmp, "0");
#else
    s_cmp_raw = raw_cmp && !strcmp(raw_cmp, "1");
#endif
    s_cmp_raw = s_cmp_raw && glVertexAttribIPointer &&
                (!s_stream_relative_limit || glVertexAttribIFormat);
    ring_init();
    gpu_timing_init();
    const char *vertex_cache = getenv("RECOMP_GL_VERTEX_SHADER_CACHE");
    s_vertex_cache_enabled = !vertex_cache || strcmp(vertex_cache, "0");
    const char *fragment_cache = getenv("RECOMP_GL_FRAGMENT_SHADER_CACHE");
    s_fragment_cache_enabled = !fragment_cache || strcmp(fragment_cache, "0");
    s_state = 1;
    if (s_recip_pack.program || s_legacy_no_discard) {
        RecipeKind kind = s_legacy_no_discard ? RECIPE_NO_ALPHA : RECIPE_EARLY_Z;
        if (s_cmp_raw)
            prog_cache_prewarm(1, kind);
        if (s_state > 0)
            prog_cache_prewarm(0, kind);
    }
    if (s_state > 0)
        prog_cache_prewarm(0, RECIPE_LEGACY);
    if (s_cmp_raw && s_state > 0)
        prog_cache_prewarm(1, RECIPE_LEGACY);
    return 1;
}

/* Called once, when the renderer first needs the display. A host that shows
 * something of its own while the title boots (the Switch's loading screen)
 * overrides this: it stops drawing, releases its GL context, and hands back
 * its SDL window and context (as void *) for the renderer to use. Returning
 * 0 lets the renderer create its own. */
__attribute__((weak)) int nv2a_gl_adopt_window(void **win, void **ctx)
{
    (void)win; (void)ctx;
    return 0;
}

/* Called on a present with nothing of the title's to show. Returns 1 if the
 * host drew something (its loading screen) into the default framebuffer. */
__attribute__((weak)) int nv2a_gl_draw_placeholder(void)
{
    return 0;
}

/* The on-screen size, if the host knows it better than SDL. */
__attribute__((weak)) int nv2a_gl_screen_size(int *w, int *h)
{
    (void)w; (void)h;
    return 0;
}

/* ── Render state ─────────────────────────────────────────────────── */

static float byte_f(uint32_t v, int shift) { return (float)((v >> shift) & 0xFF) / 255.0f; }

static void argb_vec4(uint32_t v, float out[4])
{
    out[0] = byte_f(v, 16); out[1] = byte_f(v, 8);
    out[2] = byte_f(v, 0);  out[3] = byte_f(v, 24);
}

/* Compare packed values before decoding. Unused uniforms and colors the
 * program already holds require no byte-to-float work. */
static void upload_combiner_colors(GLint location, const uint32_t *source,
                                   uint32_t stored[8], int valid)
{
    s_combiner_candidates += 8;
    if (location < 0 || (valid && !memcmp(stored, source, 8 * sizeof *source)))
        return;
    float color[8][4];
    for (unsigned i = 0; i < 8; i++)
        argb_vec4(source[i], color[i]);
    glUniform4fv(location, 8, &color[0][0]);
    memcpy(stored, source, 8 * sizeof *source);
    s_combiner_decodes += 8;
}

static GLenum blend_eq(uint32_t v)
{
    switch (v) {
    case 0x800A: case 0x800B: case 0x8007: case 0x8008: return v;
    default: return GL_FUNC_ADD;             /* also the signed variants */
    }
}

/* The render state as apply_state sets it. Consecutive draws mostly share
 * it, and re-setting ~20 pieces of GL state per draw -- about 900 draws a
 * frame in a race -- is driver work for nothing. Anything else that touches
 * this state (clears, presents, new surfaces) calls state_dirty(). */
typedef struct {
    uint32_t blend, bsrc, bdst, beq, bcolor;
    uint32_t depth, dfunc, dmask;
    uint32_t stencil, smask, sfunc, sref, sread, sop[3];
    uint32_t cull, cullface, front, cm;
    GLint    sc[4];                     /* scissor, stored pixels; sc[2] 0 = off */
} GlState;
static GlState s_st;
static unsigned s_st_dirty = STATE_ALL;

static void state_dirty(unsigned fields) { s_st_dirty |= fields; }

/* SET_SURFACE_CLIP as a scissor in s's stored pixels (sc[2] = 0: the clip
 * covers the surface). NFSU2's split screen draws each player's world with
 * the clip set to that player's half; the vertex programs place it there
 * but do not stop at the edge, so without the scissor each view spilled
 * over the other. xemu scissors the same way. */
static void surface_scissor(const uint32_t *r, const GlSurf *s, GLint sc[4])
{
    uint32_t x0 = (r[0x200 / 4] & 0xFFFF) * s->aa_sx, x1 = x0 + (r[0x200 / 4] >> 16) * s->aa_sx;
    uint32_t y0 = (r[0x204 / 4] & 0xFFFF) * s->aa_sy, y1 = y0 + (r[0x204 / 4] >> 16) * s->aa_sy;

    sc[0] = sc[1] = sc[2] = sc[3] = 0;
    if (x1 > s->w) x1 = s->w;
    if (y1 > s->h) y1 = s->h;
    if (x1 <= x0 || y1 <= y0 || (x0 == 0 && y0 == 0 && x1 == s->w && y1 == s->h))
        return;
    sc[0] = to_stored(x0, s->pw, s->w);
    sc[1] = to_stored(y0, s->ph, s->h);
    sc[2] = to_stored(x1, s->pw, s->w) - sc[0];
    sc[3] = to_stored(y1, s->ph, s->h) - sc[1];
}

static GLenum reverse_compare(GLenum func)
{
    switch (func) {
    case 0x201: return 0x204;
    case 0x203: return 0x206;
    case 0x204: return 0x201;
    case 0x206: return 0x203;
    default: return func;
    }
}

static void apply_state(const uint32_t *r, int has_depth, const GlSurf *s)
{
    uint32_t cm = r[0x358 / 4];
    GlState want;

    memset(&want, 0, sizeof want);
    surface_scissor(r, s, want.sc);
    if (r[0x304 / 4]) {
        want.blend = 1; want.bsrc = r[0x344 / 4]; want.bdst = r[0x348 / 4];
        want.beq = r[0x350 / 4]; want.bcolor = r[0x34C / 4];
    }
    if (has_depth && r[0x30C / 4]) {
        want.depth = 1;
        want.dfunc = r[0x354 / 4] ? r[0x354 / 4] : 0x203;
        if (s->ds_reciprocal)
            want.dfunc = reverse_compare(want.dfunc);
    }
    want.dmask = has_depth && r[0x35C / 4];
    if (has_depth && r[0x32C / 4]) {
        want.stencil = 1; want.smask = r[0x360 / 4]; want.sfunc = r[0x364 / 4];
        want.sref = r[0x368 / 4]; want.sread = r[0x36C / 4];
        want.sop[0] = r[0x370 / 4]; want.sop[1] = r[0x374 / 4]; want.sop[2] = r[0x378 / 4];
    }
    if (r[0x308 / 4]) {
        want.cull = 1; want.cullface = r[0x39C / 4]; want.front = r[0x3A0 / 4];
    }
    want.cm = cm;
    if (!s_st_dirty && !memcmp(&want, &s_st, sizeof want))
        return;

    /* Restore only the state groups a draw changed or an out-of-band
     * clear/present touched. A target switch alone changes no GL state. */
    s_raster_slots += (want.blend ? 4 : 1) + (want.depth ? 2 : 1) + 1 +
                      (want.stencil ? 4 : 1) + (want.cull ? 3 : 1) +
                      1 + (want.sc[2] ? 2 : 1) + 1;
    if ((s_st_dirty & STATE_BLEND) || want.blend != s_st.blend ||
        want.bsrc != s_st.bsrc || want.bdst != s_st.bdst ||
        want.beq != s_st.beq || want.bcolor != s_st.bcolor) {
        if (want.blend) {
            float bc[4];
            glEnable(GL_BLEND);
            glBlendFunc(want.bsrc, want.bdst);
            glBlendEquation(blend_eq(want.beq));
            argb_vec4(want.bcolor, bc);
            glBlendColor(bc[0], bc[1], bc[2], bc[3]);
            s_raster_calls += 4;
        } else {
            glDisable(GL_BLEND);
            s_raster_calls++;
        }
    }
    if ((s_st_dirty & STATE_DEPTH) || want.depth != s_st.depth || want.dfunc != s_st.dfunc) {
        if (want.depth) {
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(want.dfunc ? want.dfunc : 0x203);
            s_raster_calls += 2;
        } else {
            glDisable(GL_DEPTH_TEST);
            s_raster_calls++;
        }
    }
    if ((s_st_dirty & STATE_DEPTH_MASK) || want.dmask != s_st.dmask) {
        glDepthMask(want.dmask ? 1 : 0);
        s_raster_calls++;
    }
    if ((s_st_dirty & STATE_STENCIL) || want.stencil != s_st.stencil ||
        want.smask != s_st.smask || want.sfunc != s_st.sfunc ||
        want.sref != s_st.sref || want.sread != s_st.sread ||
        memcmp(want.sop, s_st.sop, sizeof want.sop)) {
        if (want.stencil) {
            glEnable(GL_STENCIL_TEST);
            glStencilMask(want.smask & 0xFF);
            glStencilFunc(want.sfunc ? want.sfunc : GL_ALWAYS, (GLint)(want.sref & 0xFF),
                          want.sread & 0xFF);
            glStencilOp(want.sop[0] ? want.sop[0] : GL_KEEP,
                        want.sop[1] ? want.sop[1] : GL_KEEP,
                        want.sop[2] ? want.sop[2] : GL_KEEP);
            s_raster_calls += 4;
        } else {
            glDisable(GL_STENCIL_TEST);
            s_raster_calls++;
        }
    }
    if ((s_st_dirty & STATE_CULL) || want.cull != s_st.cull ||
        want.cullface != s_st.cullface || want.front != s_st.front) {
        if (want.cull) {
            glEnable(GL_CULL_FACE);
            glCullFace(want.cullface ? want.cullface : GL_BACK);
            /* Rows are top-first here, which mirrors the winding. */
            glFrontFace(want.front == GL_CCW ? GL_CW : GL_CCW);
            s_raster_calls += 3;
        } else {
            glDisable(GL_CULL_FACE);
            s_raster_calls++;
        }
    }
    if ((s_st_dirty & STATE_COLOR) || cm != s_st.cm) {
        glColorMask((cm & 0x00010000u) != 0, (cm & 0x00000100u) != 0,
                    (cm & 0x00000001u) != 0, (cm & 0x01000000u) != 0);
        s_raster_calls++;
    }
    if ((s_st_dirty & STATE_SCISSOR) || memcmp(want.sc, s_st.sc, sizeof want.sc)) {
        if (want.sc[2] > 0) {
            glEnable(GL_SCISSOR_TEST);
            glScissor(want.sc[0], want.sc[1], want.sc[2], want.sc[3]);
            s_raster_calls += 2;
        } else {
            glDisable(GL_SCISSOR_TEST);
            s_raster_calls++;
        }
    }
    if (s_st_dirty & STATE_CLAMP) {
        /* The NV2A clamps depth instead of clipping at the near/far planes. */
        glEnable(0x864F); /* GL_DEPTH_CLAMP */
        s_raster_calls++;
    }
    s_st = want;
    s_st_dirty = 0;
}


/* NV097 primitive -> GL. The ring expands the quads core GL lacks. */
static GLenum gl_prim(const Nv2aRawBatch *b, uint32_t *n)
{
    *n = b->index_count;
    switch (b->prim) {
    case 1: return 0x0000;             /* POINTS */
    case 2: return 0x0001;             /* LINES */
    case 3: return 0x0002;             /* LINE_LOOP */
    case 4: return 0x0003;             /* LINE_STRIP */
    case 5: return GL_TRIANGLES;
    case 6: return 0x0005;             /* TRIANGLE_STRIP */
    case 7: case 10: return 0x0006;    /* TRIANGLE_FAN, POLYGON */
    case 9: return 0x0005;             /* QUAD_STRIP == triangle strip */
    case 8:
        *n = b->index_count / 4 * 6;
        return GL_TRIANGLES;
    default:
        *n = 0;
        return GL_TRIANGLES;
    }
}

/* ── Back end entry points ────────────────────────────────────────── */

static uint32_t zmax_of(const uint32_t *r)
{
    return (((r[0x208 / 4] >> 4) & 0xF) == 1) ? 0xFFFFu : 0xFFFFFFu;
}

static void ring_new_buffer(void)
{
    GLuint previous = s_vbo;
    glGenBuffers(1, &s_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s_vbo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_vbo);
    /* A new object leaves queued draws on their old storage. Allocate the
     * new name first so cached attribute bindings can distinguish them. */
    if (previous)
        glDeleteBuffers(1, &previous);
}

static int ring_storage_supported(void)
{
    return glBufferStorage && gl_supports(4, "GL_ARB_buffer_storage");
}

static void ring_delete_fences(void)
{
    for (unsigned i = 0; i < RING_SEGMENTS; i++) {
        if (s_vring.fences[i]) {
            glDeleteSync(s_vring.fences[i]);
            s_vring.fences[i] = NULL;
        }
    }
}

static void ring_use_transient(const char *reason)
{
    fprintf(stderr, "[KFC-GL-RING] transient uploads: %s\n", reason);
    ring_delete_fences();
    s_vring.mapped = NULL;
    s_vring.off = 0;
    s_ring_epoch++;
    geometry_release();
    ring_new_buffer();
    glBufferData(GL_ARRAY_BUFFER, s_vring.cap, NULL, GL_STREAM_DRAW);
}

static void ring_init(void)
{
    const char *setting = getenv("RECOMP_GL_PERSISTENT_RING");
    if (setting && !strcmp(setting, "0")) {
        ring_use_transient("disabled by configuration");
        return;
    }
    if (!ring_storage_supported()) {
        ring_use_transient("buffer storage unavailable");
        return;
    }
    ring_new_buffer();
    GLsizeiptr size = RING_SEGMENTS * RING_SEGMENT_BYTES;
    GLbitfield flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    glBufferStorage(GL_ARRAY_BUFFER, size, NULL, flags);
    s_vring.mapped = glMapBufferRange(GL_ARRAY_BUFFER, 0, size, flags);
    if (!s_vring.mapped) {
        fprintf(stderr, "[KFC-GL-RING] persistent map failed (GL 0x%04X)\n", glGetError());
        ring_use_transient("persistent map unavailable");
        return;
    }
    fprintf(stderr, "[KFC-GL-RING] persistent uploads: %u segments of %u bytes\n",
            RING_SEGMENTS, RING_SEGMENT_BYTES);
    if (s_geometry_mode != GEOMETRY_OFF)
        fprintf(stderr, "[KFC-GL-GEOMETRY] cache armed for %s; streaming allocation %u MiB\n",
                s_geometry_mode == GEOMETRY_MATCH ? "first level effects" : "first draw (diagnostic)",
                (unsigned)(size >> 20));
}

static GLintptr ring_align(GLintptr at, uint32_t stride)
{
    at = (at + 63) & ~(GLintptr)63;
    if (stride) {
        at += stride - 1;
        at -= at % stride;
    }
    return at;
}

static int ring_next_segment(void)
{
    unsigned current = s_vring.segment;
    unsigned segments = s_geometry_active ? GEOMETRY_SEGMENT : RING_SEGMENTS;
    unsigned next = (current + 1) % segments;
    GLsync finished = s_vring.fences[next];
    if (finished) {
        uint64_t begin = hz_now();
        GLenum result = glClientWaitSync(finished, GL_SYNC_FLUSH_COMMANDS_BIT,
                                         RING_REUSE_TIMEOUT_NS);
        s_ring_wait_ns += hz_now() - begin;
        if (result != GL_ALREADY_SIGNALED && result != GL_CONDITION_SATISFIED)
            return 0;
        glDeleteSync(finished);
        s_vring.fences[next] = NULL;
    }
    s_vring.fences[current] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!s_vring.fences[current])
        return 0;
    s_ring_epoch++;
    s_vring.segment = next;
    s_vring.off = next * (GLintptr)RING_SEGMENT_BYTES;
    s_ring_rotations++;
    return 1;
}

/* A failed fence, a slow segment or an oversized batch uses the original
 * NFS orphan-on-wrap path. Pending draws keep their old backing storage. */
static GLintptr ring_alloc(GLsizeiptr size, uint32_t stride, void **ptr)
{
    GLintptr at = ring_align(s_vring.off, stride);
    if (s_vring.mapped) {
        GLintptr end = (s_vring.segment + 1) * (GLintptr)RING_SEGMENT_BYTES;
        if (at + size > end && size <= RING_SEGMENT_BYTES && ring_next_segment()) {
            at = ring_align(s_vring.off, stride);
            end = (s_vring.segment + 1) * (GLintptr)RING_SEGMENT_BYTES;
        }
        if (at + size <= end) {
            s_vring.off = at + size;
            *ptr = s_vring.mapped + at;
            s_ring_persistent_draws++;
            return at;
        }
        ring_use_transient(size > RING_SEGMENT_BYTES ? "batch exceeds one segment" :
                           "no safe segment within the reuse budget");
        at = 0;
    }
    if (size > s_vring.cap) {
        s_vring.cap = size * 2;
        at = s_vring.cap;
    }
    if (at + size > s_vring.cap) {
        glBufferData(GL_ARRAY_BUFFER, s_vring.cap, NULL, GL_STREAM_DRAW);
        at = 0;
    }
    s_vring.off = at + size;
    s_ring_maps++;
    *ptr = glMapBufferRange(GL_ARRAY_BUFFER, at, size,
                            GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT
                            );
    /* No GL_MAP_INVALIDATE_RANGE_BIT: nothing the GPU may still read is
     * ever overwritten, and with it nouveau gave each map a staging buffer
     * of its own (nouveau_bo_new + map + free: ~3% of the GL thread). */
    return at;
}

static void ring_done(GLintptr at, GLsizeiptr size, void *ptr,
                      const void *fallback)
{
    if (s_vring.mapped)
        return;
    if (ptr)
        glUnmapBuffer(GL_ARRAY_BUFFER);
    else if (fallback)
        glBufferSubData(GL_ARRAY_BUFFER, at, size, fallback);
}

/* Which vertex attribute arrays are enabled in s_vao (only this file
 * touches it): enable and disable only on change. */
static uint32_t s_attr_on;
static void attr_enable(uint32_t a, int on)
{
    uint32_t bit = 1u << a;
    if (!!(s_attr_on & bit) == !!on)
        return;
    if (on) { glEnableVertexAttribArray(a); s_attr_on |= bit; }
    else    { glDisableVertexAttribArray(a); s_attr_on &= ~bit; }
}

/* Vertex data for one draw, in one ring allocation.
 *
 * Attributes in b->attr_direct go up as the title stored them: every NV097
 * type but the packed CMP normal is a GL vertex format with the same
 * meaning (D3DCOLOR is GL_BGRA; S1 normalises with GL's max(c/32767, -1)).
 * Attributes that share a vertex buffer -- interleaved, the usual case --
 * are copied once, as the byte range they span together, from a 4-aligned
 * start so each keeps its alignment. The rest (CMP, and every attribute for
 * a back end without direct batches) become packed float4 from their
 * guest source or an existing b->attrs array. */
/* The byte ranges the direct attributes of `b` span, merged where they
 * overlap (interleaved attributes share one), each from a 4-aligned start;
 * of_run[a] says which range attribute a is in. Returns the range count. */
typedef struct { const uint8_t *lo, *hi; GLintptr at; } VRun;
static uint32_t vertex_runs(const Nv2aRawBatch *b, uint16_t direct, VRun *run, int *of_run)
{
    uint32_t nv = b->vertex_count, nrun = 0, a, i;

    for (a = 0; a < NV2A_RAW_ATTRS; a++) {
        const uint8_t *lo, *hi;
        uint32_t elem;
        if (!(direct & (1u << a)))
            continue;
        switch (b->direct[a].type) {
        case NV2A_VTX_CMP:
        case 0: elem = 4; break;
        case 2: elem = 4 * b->direct[a].size; break;
        case 4: elem = b->direct[a].size; break;
        default: elem = 2 * b->direct[a].size; break;
        }
        lo = (const uint8_t *)((uintptr_t)b->direct[a].ptr & ~(uintptr_t)3);
        hi = b->direct[a].ptr + (size_t)(nv - 1) * b->direct[a].stride + elem;
        for (i = 0; i < nrun; i++)
            if (lo <= run[i].hi && run[i].lo <= hi)
                break;
        if (i == nrun) {
            run[nrun].lo = lo;
            run[nrun].hi = hi;
            nrun++;
        } else {
            if (lo < run[i].lo) run[i].lo = lo;
            if (hi > run[i].hi) run[i].hi = hi;
        }
        of_run[a] = (int)i;
    }
    /* A widened run can now overlap another: merge until none do. */
    for (i = 0; i + 1 < nrun; ) {
        uint32_t j;
        for (j = i + 1; j < nrun; j++)
            if (run[j].lo <= run[i].hi && run[i].lo <= run[j].hi)
                break;
        if (j == nrun) { i++; continue; }
        /* Fold run j into run i, then move the last run into slot j. */
        if (run[j].lo < run[i].lo) run[i].lo = run[j].lo;
        if (run[j].hi > run[i].hi) run[i].hi = run[j].hi;
        for (a = 0; a < NV2A_RAW_ATTRS; a++) {
            if (!(direct & (1u << a)))
                continue;
            if (of_run[a] == (int)j)
                of_run[a] = (int)i;
            else if (of_run[a] == (int)(nrun - 1))
                of_run[a] = (int)j;
        }
        run[j] = run[nrun - 1];
        nrun--;
    }
    return nrun;
}

/* Point each enabled attribute at the start of its layout in the ring.
 * DrawElementsBaseVertex (or DrawArrays first) moves all attributes by the
 * same number of vertices. A draw with independent strides or mixed packed
 * and direct data retains the original byte-offset path. */
static uint32_t shared_vertex_stride(const Nv2aRawBatch *b, uint16_t direct,
                                     uint32_t nrun, uint32_t packed)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char *setting = getenv("RECOMP_GL_BASE_VERTEX");
        enabled = !setting || strcmp(setting, "0");
    }
    if (!enabled)
        return 0;
    if (!direct)
        return packed * 4 * sizeof(float);
    if (nrun != 1 || packed)
        return 0;
    uint32_t stride = b->direct[__builtin_ctz(direct)].stride;
    if (!stride || (stride & 3))
        return 0;
    for (uint32_t bits = direct; bits; bits &= bits - 1)
        if (b->direct[__builtin_ctz(bits)].stride != stride)
            return 0;
    return stride;
}

static void bind_vertex_attribute(GLuint attr, GLint size, GLenum type,
                                  GLboolean norm, GLsizei stride, GLintptr offset)
{
    static struct {
        GLintptr offset;
        GLuint buffer;
        GLsizei stride;
        GLenum type;
        GLint size;
        GLboolean norm;
    } current[NV2A_RAW_ATTRS];
    if (current[attr].buffer == s_vbo && current[attr].offset == offset && current[attr].stride == stride &&
        current[attr].type == type && current[attr].size == size &&
        current[attr].norm == norm)
        return;
    current[attr].offset = offset;
    current[attr].buffer = s_vbo;
    current[attr].stride = stride;
    current[attr].type = type;
    current[attr].size = size;
    current[attr].norm = norm;
    if (type == GL_UNSIGNED_INT)
        glVertexAttribIPointer(attr, size, type, stride, (const void *)(uintptr_t)offset);
    else
        glVertexAttribPointer(attr, size, type, norm, stride, (const void *)(uintptr_t)offset);
    s_array_attr_writes++;
}

typedef struct {
    GLintptr offset;
    GLsizei stride;
} VertexStream;

/* Like SCDA's separate GL formats and buffers, with persistent state cached
 * across draws. A copied range may contain attributes of different strides
 * or with distant starts. Only share a binding when its stride and base
 * agree. Use a private binding if the relative offset exceeds GL's limit. */
static void bind_stream_attribute(VertexStream *streams, GLuint *count, GLuint attr,
                                  GLint size, GLenum type, GLboolean norm, GLsizei stride,
                                  GLintptr base, GLuint relative)
{
    static struct {
        VertexStream stream;
        GLuint buffer;
    } bound[NV2A_RAW_ATTRS];
    static struct {
        GLuint stream, relative;
        GLint size;
        GLenum type;
        GLboolean norm;
    } format[NV2A_RAW_ATTRS];
    GLuint slot = 0;
    if (relative > (GLuint)s_stream_relative_limit) {
        base += relative;
        relative = 0;
    }
    while (slot < *count && (streams[slot].offset != base || streams[slot].stride != stride))
        slot++;
    if (slot == *count) {
        streams[slot] = (VertexStream){base, stride};
        (*count)++;
        if (bound[slot].buffer != s_vbo || bound[slot].stream.offset != base ||
            bound[slot].stream.stride != stride) {
            glBindVertexBuffer(slot, s_vbo, base, stride);
            bound[slot].stream = streams[slot];
            bound[slot].buffer = s_vbo;
            s_stream_binds++;
        }
    }
    int first_use = !format[attr].size;
    if (format[attr].size != size || format[attr].type != type ||
        format[attr].norm != norm || format[attr].relative != relative) {
        if (type == GL_UNSIGNED_INT)
            glVertexAttribIFormat(attr, size, type, relative);
        else
            glVertexAttribFormat(attr, size, type, norm, relative);
        format[attr].size = size;
        format[attr].type = type;
        format[attr].norm = norm;
        format[attr].relative = relative;
        s_stream_formats++;
    }
    /* The initial VAO maps each attribute to the binding of the same index. */
    if ((first_use ? attr : format[attr].stream) != slot) {
        glVertexAttribBinding(attr, slot);
        s_stream_assignments++;
    }
    format[attr].stream = slot;
}

/* NV2A indices are already 16-bit. Preserve wraparound in each lane
 * while rebasing into the mapped GL index buffer. */
static void rebase_indices(uint16_t *out, const uint16_t *src, uint32_t n, uint16_t base)
{
    uint32_t i = 0;
#if defined(__aarch64__)
    uint16x8_t bias = vdupq_n_u16(base);
    for (; n - i >= 8; i += 8)
        vst1q_u16(out + i, vsubq_u16(vld1q_u16(src + i), bias));
#endif
    for (; i < n; i++)
        out[i] = (uint16_t)(src[i] - base);
}

static uint64_t s_upload_cmp_values, s_upload_cmp_fast, s_upload_cmp_simd;
static uint64_t s_cmp_reuse_values;
static unsigned s_cmp_reuse_candidates, s_cmp_reuse_checks, s_cmp_reuse_hits;

static uint32_t cmp_word(const uint8_t *src)
{
    uint32_t word;
    memcpy(&word, src, sizeof word);
    return word;
}

static void pack_cmp_vertices(float *out, const uint8_t *src, size_t stride,
                              uint32_t count)
{
#if defined(__aarch64__)
    if (s_cmp_simd) {
        const float32x4_t xy_scale = vdupq_n_f32(1023.0f);
        const float32x4_t z_scale = vdupq_n_f32(511.0f);
        s_upload_cmp_simd += count & ~3u;
        for (; count >= 4; count -= 4, src += 4 * stride, out += 16) {
            uint32x4_t packed;
            if (stride == sizeof(uint32_t)) {
                packed = vreinterpretq_u32_u8(vld1q_u8(src));
            } else {
                packed = vdupq_n_u32(cmp_word(src));
                packed = vsetq_lane_u32(cmp_word(src + stride), packed, 1);
                packed = vsetq_lane_u32(cmp_word(src + 2 * stride), packed, 2);
                packed = vsetq_lane_u32(cmp_word(src + 3 * stride), packed, 3);
            }
            int32x4_t x = vshrq_n_s32(vreinterpretq_s32_u32(vshlq_n_u32(packed, 21)), 21);
            int32x4_t y = vshrq_n_s32(vreinterpretq_s32_u32(vshlq_n_u32(packed, 10)), 21);
            int32x4_t z = vshrq_n_s32(vreinterpretq_s32_u32(packed), 22);
            float32x4x4_t values = {{
                vdivq_f32(vcvtq_f32_s32(x), xy_scale),
                vdivq_f32(vcvtq_f32_s32(y), xy_scale),
                vdivq_f32(vcvtq_f32_s32(z), z_scale),
                vdupq_n_f32(1.0f)
            }};
            vst4q_f32(out, values);
        }
    }
#endif
    for (; count; --count, src += stride, out += 4)
        nv2a_vtx_decode_cmp(src, out);
}

/* Raw words corresponding to a packed upload in the current ring segment.
 * Keep the snapshot in ordinary CPU memory and never read the GL mapping. */
#define CMP_REUSE_SLOTS 16u
#define CMP_REUSE_MAX_VERTICES 2048u
typedef struct {
    const uint8_t *source;
    uint32_t stride, vertices;
    int rounding;
    uint64_t epoch;
    GLintptr offset;
    uint32_t words[CMP_REUSE_MAX_VERTICES];
} CmpUpload;
static CmpUpload s_cmp_uploads[CMP_REUSE_SLOTS];


static int cmp_upload_matches(const CmpUpload *cached, const uint8_t *src,
                              uint32_t stride, uint32_t vertices, int rounding)
{
    if (cached->epoch != s_ring_epoch || cached->source != src ||
        cached->stride != stride || cached->vertices != vertices || cached->rounding != rounding)
        return 0;
    s_cmp_reuse_checks++;
    if (stride == sizeof(uint32_t))
        return memcmp(src, cached->words, (size_t)vertices * sizeof(uint32_t)) == 0;
    for (uint32_t i = 0; i < vertices; i++, src += stride)
        if (cmp_word(src) != cached->words[i])
            return 0;
    return 1;
}

static void pack_decoded_vertices(float *out, const Nv2aRawBatch *b,
                                  const uint32_t *slots, uint32_t count,
                                  const uint8_t *const *decoded, const float *legacy)
{
    const uint8_t *cmp_src[NV2A_RAW_ATTRS];
    uint32_t cmp_stride[NV2A_RAW_ATTRS];
    uint32_t cmp_count = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t a = slots[i];
        if ((b->attr_decode & (1u << a)) && b->direct[a].type == NV2A_VTX_CMP) {
            cmp_src[i] = decoded ? decoded[i] : b->direct[a].ptr;
            cmp_stride[i] = b->direct[a].stride;
            cmp_count++;
        }
    }
    s_upload_cmp_values += (uint64_t)b->vertex_count * cmp_count;
    if (cmp_count == count) {
        s_upload_cmp_fast += (uint64_t)b->vertex_count * count;
        if (count == 1) {
            pack_cmp_vertices(out, cmp_src[0], cmp_stride[0], b->vertex_count);
        } else {
            for (uint32_t v = 0; v < b->vertex_count; v++)
                for (uint32_t i = 0; i < count; i++, out += 4)
                    nv2a_vtx_decode_cmp(cmp_src[i] + (size_t)v * cmp_stride[i], out);
        }
        return;
    }
    for (uint32_t v = 0; v < b->vertex_count; v++) {
        for (uint32_t i = 0; i < count; i++, out += 4) {
            uint32_t a = slots[i];
            if (b->attr_decode & (1u << a)) {
                const uint8_t *src = decoded ? decoded[i] : b->direct[a].ptr;
                src += (size_t)v * b->direct[a].stride;
                if (!nv2a_vtx_decode(b->direct[a].type, b->direct[a].size, src, out))
                    abort();
            } else {
                memcpy(out, legacy + ((size_t)v * NV2A_RAW_ATTRS + a) * 4,
                       4 * sizeof(float));
            }
        }
    }
}

typedef struct {
    GLintptr base;
    GLuint relative;
    GLint size;
    GLenum type;
    GLsizei stride;
    GLboolean norm;
} GeometryAttribute;

typedef struct {
    GeometryAttribute attr[NV2A_RAW_ATTRS];
    uint16_t arrays;
    GLint first;
    GLintptr indices;
    GLsizeiptr bytes;
} GeometryLayout;

typedef struct {
    const uint8_t *ptr;
    uint32_t type, size, stride;
} GeometrySource;

typedef struct {
    GeometrySource attr[NV2A_RAW_ATTRS];
    const float *legacy;
    uint32_t vertices, prim, index_base, index_count;
    uint16_t arrays, direct, decode;
    int indexed, rounding;
} GeometryKey;

typedef struct {
    const uint8_t *source;
    size_t bytes, offset;
} GeometryRange;

typedef struct {
    GeometryKey key;
    GeometryLayout layout;
    GeometryRange range[NV2A_RAW_ATTRS + 2];
    unsigned ranges;
    size_t snapshot_bytes;
    uint32_t last_use, retry_frame;
    GLsync fence;
    int seen, valid, blocked;
} PreparedGeometry;

static PreparedGeometry s_prepared[GEOMETRY_SLOTS];
static uint8_t *s_geometry_snapshots;
static PreparedGeometry *s_bound_geometry;
static int s_geometry_announced_fill;

/* File I/O can run on a guest worker. Publish the marker only. GL stays
 * on the executor and the existing FileOpenHook remains available. */
void nv2a_gl_note_file_open(const char *path)
{
    if (__atomic_load_n(&s_level_effects_opened, __ATOMIC_RELAXED))
        return;
    static const char prefix[] = "d:\\effects\\";
    if (strncasecmp(path, prefix, sizeof prefix - 1))
        return;
    const char *name = path + sizeof prefix - 1;
    size_t length = strlen(name);
    if (length > 4 && !strcasecmp(name + length - 4, ".efx") && strcasecmp(name, "global.efx"))
        __atomic_store_n(&s_level_effects_opened, 1, __ATOMIC_RELEASE);
}

/* Called only on the executor. Until the final segment is idle, ordinary
 * streaming continues with all four segments and no waiting is introduced. */
static int geometry_activate(void)
{
    if (s_geometry_mode == GEOMETRY_OFF || !s_vring.mapped ||
        (s_geometry_mode == GEOMETRY_MATCH &&
         !__atomic_load_n(&s_level_effects_opened, __ATOMIC_ACQUIRE)))
        return 0;
    if (s_vring.segment == GEOMETRY_SEGMENT)
        return 0;
    if (s_vring.fences[GEOMETRY_SEGMENT]) {
        /* At most one zero-time poll per frame while handing over. */
        static uint32_t previous_poll;
        static int polled;
        if (polled && previous_poll == s_frame)
            return 0;
        previous_poll = s_frame;
        polled = 1;
        GLsync fence = s_vring.fences[GEOMETRY_SEGMENT];
        GLenum result = glClientWaitSync(fence, 0, 0);
        if (result == GL_WAIT_FAILED) {
            s_geometry_mode = GEOMETRY_OFF;
            fprintf(stderr, "[KFC-GL-GEOMETRY] segment handoff fence failed; keeping streaming\n");
            return 0;
        }
        if (result != GL_ALREADY_SIGNALED && result != GL_CONDITION_SATISFIED)
            return 0;
        glDeleteSync(fence);
        s_vring.fences[GEOMETRY_SEGMENT] = NULL;
    }
    s_geometry_snapshots = malloc(GEOMETRY_SLOTS * GEOMETRY_SLOT_BYTES);
    if (!s_geometry_snapshots) {
        s_geometry_mode = GEOMETRY_OFF;
        fprintf(stderr, "[KFC-GL-GEOMETRY] snapshot allocation failed; keeping streaming\n");
        return 0;
    }
    s_geometry_active = 1;
    fprintf(stderr, "[KFC-GL-GEOMETRY] active at frame %u (%s); %u streaming segments\n",
            s_frame, s_geometry_mode == GEOMETRY_MATCH ? "level effects" : "early diagnostic",
            GEOMETRY_SEGMENT);
    return 1;
}
static uint32_t s_geometry_serial;
static struct { uint64_t hash; uint32_t serial; } s_geometry_history[256];
static unsigned s_geometry_checks, s_geometry_hits, s_geometry_fills;
static unsigned s_geometry_changed, s_geometry_busy, s_geometry_binding_skips;
static uint64_t s_geometry_verified, s_geometry_upload_saved;

static void geometry_release(void)
{
    for (unsigned i = 0; i < GEOMETRY_SLOTS; i++)
        if (s_prepared[i].fence)
            glDeleteSync(s_prepared[i].fence);
    memset(s_prepared, 0, sizeof s_prepared);
    memset(s_geometry_history, 0, sizeof s_geometry_history);
    free(s_geometry_snapshots);
    s_geometry_snapshots = NULL;
    s_bound_geometry = NULL;
    s_geometry_active = 0;
    s_geometry_announced_fill = 0;
}

static void geometry_bind(const GeometryLayout *layout)
{
    uint32_t changed = s_attr_on ^ layout->arrays;
    for (; changed; changed &= changed - 1) {
        unsigned a = __builtin_ctz(changed);
        attr_enable(a, layout->arrays & (1u << a));
    }
    VertexStream streams[NV2A_RAW_ATTRS];
    GLuint count = 0;
    for (uint32_t bits = layout->arrays; bits; bits &= bits - 1) {
        unsigned a = __builtin_ctz(bits);
        const GeometryAttribute *v = &layout->attr[a];
        if (s_stream_relative_limit)
            bind_stream_attribute(streams, &count, a, v->size, v->type, v->norm,
                                  v->stride, v->base, v->relative);
        else
            bind_vertex_attribute(a, v->size, v->type, v->norm,
                                  v->stride, v->base + v->relative);
    }
}

static uint8_t *geometry_snapshot(const PreparedGeometry *entry)
{
    return s_geometry_snapshots + (size_t)(entry - s_prepared) * GEOMETRY_SLOT_BYTES;
}

/* Retire only on replacement. An unchanged resident draw can keep using the
 * slot indefinitely, including across stream-ring rotations. */
static void geometry_retire(PreparedGeometry *entry)
{
    entry->valid = 0;
    if (s_bound_geometry == entry)
        s_bound_geometry = NULL;
    entry->fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    entry->blocked = !entry->fence;
}

static PreparedGeometry *geometry_candidate(const Nv2aRawBatch *b, uint16_t arrays,
                                            uint16_t packed, uint32_t n)
{
    GeometryKey key;
    memset(&key, 0, sizeof key);
    key.arrays = arrays;
    key.direct = arrays & (b->attr_direct | packed);
    key.decode = arrays & b->attr_decode & ~packed;
    key.legacy = (arrays & ~(key.direct | key.decode)) ? b->attrs : NULL;
    key.vertices = b->vertex_count;
    key.prim = b->prim;
    key.indexed = b->indices != NULL;
    key.index_count = n;
    key.index_base = key.indexed ? b->index_base : 0;
    key.rounding = key.decode ? fegetround() : 0;
    uint64_t hash = (uintptr_t)key.legacy ^ ((uint64_t)arrays << 32) ^ n ^ b->vertex_count;
    for (uint32_t bits = key.direct | key.decode; bits; bits &= bits - 1) {
        unsigned a = __builtin_ctz(bits);
        key.attr[a].ptr = b->direct[a].ptr;
        key.attr[a].type = b->direct[a].type;
        key.attr[a].size = b->direct[a].size;
        key.attr[a].stride = b->direct[a].stride;
        hash = (hash * 33) ^ ((uintptr_t)key.attr[a].ptr >> 2) ^ key.attr[a].stride;
    }
    hash ^= (uint64_t)key.prim << 48 ^ (uint64_t)key.index_base << 16 ^
            (uint64_t)key.indexed << 40 ^ (unsigned)key.rounding;
    hash ^= hash >> 29;
    hash *= UINT64_C(0x9E3779B97F4A7C15);
    unsigned start = (unsigned)(hash >> 58);
    PreparedGeometry *victim = NULL;
    uint32_t serial = ++s_geometry_serial;
    for (unsigned i = 0; i < 4; i++) {
        PreparedGeometry *entry = &s_prepared[(start + i) & (GEOMETRY_SLOTS - 1)];
        if (entry->blocked)
            continue;
        if (entry->seen && !memcmp(&entry->key, &key, sizeof key)) {
            entry->last_use = serial;
            return entry;
        }
        if (!victim || !entry->seen || (victim->seen &&
            ((!entry->valid && victim->valid) || (entry->valid == victim->valid &&
             serial - entry->last_use > serial - victim->last_use))))
            victim = entry;
    }
    /* Cold shapes do not evict resident data. The history hash only controls
     * admission. Every reuse still compares the full key and payload. */
    unsigned history = (unsigned)hash & 255;
    int recurring = s_geometry_history[history].serial &&
                    s_geometry_history[history].hash == hash &&
                    serial - s_geometry_history[history].serial < 4096;
    s_geometry_history[history].hash = hash;
    s_geometry_history[history].serial = serial;
    if (!victim || !recurring)
        return NULL;
    if (victim->valid)
        geometry_retire(victim);
    memcpy(&victim->key, &key, sizeof key);
    victim->seen = 1;
    victim->last_use = serial;
    victim->retry_frame = s_frame;
    return victim;
}

static int geometry_matches(PreparedGeometry *entry, const uint16_t *indices)
{
    const uint8_t *saved = geometry_snapshot(entry);
    s_geometry_checks++;
    for (unsigned i = 0; i < entry->ranges; i++) {
        const GeometryRange *range = &entry->range[i];
        const void *source = range->source ? (const void *)range->source : indices;
        s_geometry_verified += range->bytes;
        if (memcmp(source, saved + range->offset, range->bytes))
            return 0;
    }
    return 1;
}

/* A NULL source identifies the executor's index list, which can move even
 * when its data matches. Snapshots use 16-byte aligned offsets. */
static size_t geometry_range(PreparedGeometry *entry, const uint8_t *ptr, size_t bytes)
{
    if (ptr) {
        for (unsigned i = 0; i < entry->ranges; i++) {
            const GeometryRange *range = &entry->range[i];
            uintptr_t delta = (uintptr_t)ptr - (uintptr_t)range->source;
            if (range->source && delta <= range->bytes && bytes <= range->bytes - delta)
                return range->offset + delta;
        }
    }
    size_t offset = (entry->snapshot_bytes + 15) & ~(size_t)15;
    if (!bytes || bytes > GEOMETRY_SLOT_BYTES - offset)
        return SIZE_MAX;
    entry->range[entry->ranges++] = (GeometryRange){ptr, bytes, offset};
    entry->snapshot_bytes = offset + bytes;
    return offset;
}

static unsigned decoded_source_bytes(const Nv2aRawBatch *b, unsigned a)
{
    unsigned size = b->direct[a].size < 4 ? b->direct[a].size : 4;
    switch (b->direct[a].type) {
    case NV2A_VTX_CMP:
    case NV2A_VTX_D3DCOLOR: return 4;
    case NV2A_VTX_FLOAT: return 4 * size;
    case NV2A_VTX_S1:
    case NV2A_VTX_S32K: return 2 * size;
    case NV2A_VTX_UBYTE: return size;
    default: return 0;
    }
}

static int geometry_capture(PreparedGeometry *entry, const Nv2aRawBatch *b,
                            const VRun *run, unsigned nrun, unsigned *slot, unsigned np,
                            const uint8_t **direct, const uint8_t **decoded,
                            const float **legacy, const uint16_t **indices, uint32_t n)
{
    entry->snapshot_bytes = 0;
    entry->ranges = 0;
    uint8_t *saved = geometry_snapshot(entry);
    for (unsigned i = 0; i < nrun; i++) {
        size_t at = geometry_range(entry, run[i].lo, run[i].hi - run[i].lo);
        if (at == SIZE_MAX)
            return 0;
        direct[i] = saved + at;
    }
    for (unsigned i = 0; i < np; i++) {
        unsigned a = slot[i];
        if (!(b->attr_decode & (1u << a)))
            continue;
        unsigned elem = decoded_source_bytes(b, a);
        size_t bytes = (size_t)(b->vertex_count - 1) * b->direct[a].stride + elem;
        size_t at = geometry_range(entry, b->direct[a].ptr, bytes);
        if (!elem || at == SIZE_MAX)
            return 0;
        decoded[i] = saved + at;
    }
    if (entry->key.legacy) {
        size_t bytes = (size_t)b->vertex_count * NV2A_RAW_ATTRS * 4 * sizeof(float);
        size_t at = geometry_range(entry, (const uint8_t *)b->attrs, bytes);
        if (at == SIZE_MAX)
            return 0;
        *legacy = (const float *)(saved + at);
    }
    if (b->indices) {
        size_t bytes = (size_t)(b->prim == 8 ? n / 6 * 4 : n) * sizeof(uint16_t);
        size_t at = geometry_range(entry, NULL, bytes);
        if (at == SIZE_MAX)
            return 0;
        *indices = (const uint16_t *)(saved + at);
    }
    for (unsigned i = 0; i < entry->ranges; i++) {
        const GeometryRange *range = &entry->range[i];
        const void *source = range->source ? (const void *)range->source : b->indices;
        memcpy(saved + range->offset, source, range->bytes);
    }
    return 1;
}

static int upload_geometry(const Nv2aRawBatch *b, uint16_t arrays, uint16_t packed, uint32_t n,
                           GLintptr *idx_at, GLint *first, GlDrawDetail *detail)
{
    VRun run[NV2A_RAW_ATTRS];
    int of_run[NV2A_RAW_ATTRS];
    uint32_t slot[NV2A_RAW_ATTRS], np = 0, nrun = 0, a, i;
    uint32_t nv = b->vertex_count;
    uint16_t direct = arrays & (b->attr_direct | packed);
    uint16_t conv = arrays & (uint16_t)~direct;
    GLsizeiptr bytes = 0, pack_at;
    GLintptr at = 0;
    uint8_t *dst;
    void *map;
    static uint8_t *staging;
    static size_t staging_cap;

    if (!nv || !b->attr_present)
        return 0;
    PreparedGeometry *resident = NULL;
    if (arrays && nv >= 3 && (s_geometry_active || geometry_activate()))
        resident = geometry_candidate(b, arrays, packed, n);
    if (resident && resident->valid) {
        uint64_t mark = detail ? hz_now() : 0;
        int match = geometry_matches(resident, b->indices);
        if (detail)
            detail->verify_geometry += hz_now() - mark;
        if (match) {
            *idx_at = resident->layout.indices;
            *first = resident->layout.first;
            if (s_bound_geometry != resident) {
                geometry_bind(&resident->layout);
                s_bound_geometry = resident;
            } else {
                s_geometry_binding_skips++;
            }
            s_geometry_hits++;
            s_geometry_upload_saved += resident->layout.bytes;
            return 1;
        }
        s_geometry_changed++;
        geometry_retire(resident);
        resident->retry_frame = s_frame + 2;
    }
    if (resident && (resident->blocked || s_frame < resident->retry_frame))
        resident = NULL;
    if (resident && resident->fence) {
        GLenum result = glClientWaitSync(resident->fence, 0, 0);
        if (result == GL_ALREADY_SIGNALED || result == GL_CONDITION_SATISFIED) {
            glDeleteSync(resident->fence);
            resident->fence = NULL;
        } else {
            s_geometry_busy++;
            if (result == GL_WAIT_FAILED)
                resident->blocked = 1;
            resident = NULL;
        }
    }
    nrun = vertex_runs(b, direct, run, of_run);
    for (i = 0; i < nrun; i++) {
        run[i].at = bytes;
        bytes += ((GLsizeiptr)(run[i].hi - run[i].lo) + 15) & ~(GLsizeiptr)15;
    }
    for (a = 0; a < NV2A_RAW_ATTRS; a++)
        if (conv & (1u << a))
            slot[np++] = a;
    pack_at = bytes;
    uint32_t stride = shared_vertex_stride(b, direct, nrun, np);
    size_t index_bytes = b->indices ? (size_t)n * sizeof(uint16_t) : 0;
    uint64_t mark = detail ? hz_now() : 0;
    CmpUpload *cmp_upload = NULL;
    int cmp_hit = 0;
    const uint8_t *cmp_source = NULL;
    uint32_t cmp_stride = 0;
    int cmp_rounding = 0;
    /* Mixed direct/CMP batches use absolute attribute offsets. Reuse only
     * inside the current persistent segment, so its fence still covers
     * every draw that reads the allocation. */
    if (s_cmp_reuse && !resident && s_vring.mapped && direct && !stride && np == 1 &&
        nv >= 32 && nv <= CMP_REUSE_MAX_VERTICES &&
        (b->attr_decode & (1u << slot[0])) && b->direct[slot[0]].type == NV2A_VTX_CMP) {
        s_cmp_reuse_candidates++;
        cmp_source = b->direct[slot[0]].ptr;
        cmp_stride = b->direct[slot[0]].stride;
        cmp_rounding = fegetround();
        uintptr_t key = (uintptr_t)cmp_source;
        cmp_upload = &s_cmp_uploads[((key >> 4) ^ (key >> 12)) & (CMP_REUSE_SLOTS - 1)];
        GLintptr end = (s_vring.segment + 1) * (GLintptr)RING_SEGMENT_BYTES;
        cmp_hit = ring_align(s_vring.off, stride) + bytes + (GLsizeiptr)index_bytes <= end &&
                  cmp_upload_matches(cmp_upload, cmp_source, cmp_stride, nv, cmp_rounding);
        if (detail) {
            uint64_t now = hz_now();
            detail->decode += now - mark;
            mark = now;
        }
    }
    bytes += cmp_hit ? 0 : (GLsizeiptr)nv * np * 4 * sizeof(float);
    GLsizeiptr index_offset = bytes;
    bytes += index_bytes;

    const uint8_t *direct_snapshot[NV2A_RAW_ATTRS], *decoded_snapshot[NV2A_RAW_ATTRS];
    const float *legacy = b->attrs;
    const uint16_t *indices = b->indices;
    if (resident) {
        GLintptr base = GEOMETRY_RING_BASE + (resident - s_prepared) * GEOMETRY_SLOT_BYTES;
        at = ring_align(base, stride);
        if (at - base + bytes > GEOMETRY_SLOT_BYTES ||
            !geometry_capture(resident, b, run, nrun, slot, np,
                              direct_snapshot, decoded_snapshot, &legacy, &indices, n)) {
            resident->retry_frame = s_frame + 120;
            resident = NULL;
            legacy = b->attrs;
            indices = b->indices;
        }
    }
    if (bytes) {
        if (resident)
            map = s_vring.mapped + at;
        else
            at = ring_alloc(bytes, stride, &map);
        dst = (uint8_t *)map;
        if (!dst) {
            if ((size_t)bytes > staging_cap) {
                free(staging);
                staging_cap = (size_t)bytes + 65536;
                staging = (uint8_t *)malloc(staging_cap);
                if (!staging) { staging_cap = 0; return 0; }
            }
            dst = staging;
        }
        if (detail) {
            uint64_t now = hz_now();
            detail->ring += now - mark;
            mark = now;
        }
        for (i = 0; i < nrun; i++)
            memcpy(dst + run[i].at, resident ? direct_snapshot[i] : run[i].lo,
                   (size_t)(run[i].hi - run[i].lo));
        if (detail) {
            uint64_t now = hz_now();
            detail->copy += now - mark;
            mark = now;
        }
        if (cmp_hit) {
            s_cmp_reuse_hits++;
            s_cmp_reuse_values += nv;
        } else if (cmp_upload && s_vring.mapped) {
            const uint8_t *source = cmp_source;
            for (uint32_t v = 0; v < nv; v++, source += cmp_stride)
                cmp_upload->words[v] = cmp_word(source);
            pack_cmp_vertices((float *)(dst + pack_at),
                              (const uint8_t *)cmp_upload->words, sizeof(uint32_t), nv);
            cmp_upload->source = cmp_source;
            cmp_upload->stride = cmp_stride;
            cmp_upload->vertices = nv;
            cmp_upload->rounding = cmp_rounding;
            cmp_upload->offset = at + pack_at;
            cmp_upload->epoch = s_ring_epoch;
            s_upload_cmp_fast += nv;
            s_upload_cmp_values += nv;
        } else if (np) {
            pack_decoded_vertices((float *)(dst + pack_at), b, slot, np,
                                  resident ? decoded_snapshot : NULL, legacy);
        }
        if (detail) {
            uint64_t now = hz_now();
            detail->decode += now - mark;
            mark = now;
            if (b->indices && nv > b->index_count)
                detail->unused_span_values = (uint64_t)(nv - b->index_count) * np;
        }
        if (b->attr_decode) {
            if (!cmp_hit)
                s_upload_decoded += (uint64_t)nv * __builtin_popcount(b->attr_decode & conv);
            s_upload_decode_skips += (uint64_t)nv * __builtin_popcount(b->attr_decode & ~arrays);
        }
        if (b->indices) {
            /* Rebase directly into the mapped GL range. The NV2A list is
             * already 16-bit, so it needs no intermediate widened copy. */
            uint16_t *out = (uint16_t *)(dst + index_offset);
            const uint16_t *src = indices;
            uint32_t base = b->index_base;
            if (b->prim == 8) {
                for (i = 0; i < n / 6; i++, src += 4, out += 6) {
                    out[0] = out[3] = (uint16_t)(src[0] - base);
                    out[1] = (uint16_t)(src[1] - base);
                    out[2] = out[4] = (uint16_t)(src[2] - base);
                    out[5] = (uint16_t)(src[3] - base);
                }
            } else if (base) {
                rebase_indices(out, src, n, (uint16_t)base);
            } else {
                memcpy(out, src, index_bytes);
            }
            *idx_at = at + index_offset;
            s_index_bytes += index_bytes;
        }
        if (detail) {
            uint64_t now = hz_now();
            detail->index += now - mark;
            mark = now;
        }
        ring_done(at, bytes, map, staging);
        if (detail)
            detail->ring += hz_now() - mark;
    }

    GLintptr vertex_offset = at;
    if (stride) {
        *first = (GLint)(at / stride);
        vertex_offset = 0;
        s_base_vertex_draws++;
    }
    GeometryLayout temporary;
    GeometryLayout *layout = resident ? &resident->layout : &temporary;
    layout->arrays = arrays;
    layout->indices = *idx_at;
    layout->first = *first;
    layout->bytes = bytes;
    for (uint32_t bits = direct; bits; bits &= bits - 1) {
        a = __builtin_ctz(bits);
        GeometryAttribute *v = &layout->attr[a];
        v->base = vertex_offset + run[of_run[a]].at;
        v->relative = (GLuint)(b->direct[a].ptr - run[of_run[a]].lo);
        v->size = (GLint)b->direct[a].size;
        v->stride = (GLsizei)b->direct[a].stride;
        switch (b->direct[a].type) {
        case NV2A_VTX_CMP: v->size = 1; v->type = GL_UNSIGNED_INT; v->norm = GL_FALSE; break;
        case 0:  v->size = GL_BGRA; v->type = GL_UNSIGNED_BYTE; v->norm = GL_TRUE; break;
        case 1:  v->type = GL_SHORT; v->norm = GL_TRUE; break;
        case 2:  v->type = GL_FLOAT; v->norm = GL_FALSE; break;
        case 4:  v->type = GL_UNSIGNED_BYTE; v->norm = GL_TRUE; break;
        default: v->type = GL_SHORT; v->norm = GL_FALSE; break;
        }
    }
    s_array_attr_slots += (unsigned)__builtin_popcount(b->attr_present);
    GLsizei packed_stride = (GLsizei)(np * 4 * sizeof(float));
    GLintptr packed_offset = cmp_hit ? cmp_upload->offset : vertex_offset + pack_at;
    for (i = 0; i < np; i++)
        layout->attr[slot[i]] = (GeometryAttribute){
            packed_offset, i * 4 * sizeof(float), 4, GL_FLOAT, packed_stride, GL_FALSE
        };
    geometry_bind(layout);
    s_bound_geometry = resident;
    if (resident) {
        resident->valid = 1;
        s_geometry_fills++;
        if (!s_geometry_announced_fill) {
            s_geometry_announced_fill = 1;
            fprintf(stderr, "[KFC-GL-GEOMETRY] first upload frame %u: %u vertices %u indices %u bytes\n",
                    s_frame, nv, b->indices ? n : 0, (unsigned)bytes);
        }
    }
    return 1;
}

static unsigned s_draw_pairs, s_draw_pairs_same_state, s_draw_pairs_same_constants;

static void count_draw_reuse(const Nv2aRawBatch *b, const GlProg *p, const GlSurf *surface,
                             uint16_t arrays, GLenum mode)
{
    static struct {
        uint32_t frame, depth, vp_constants, attr_constants;
        GLuint framebuffer, program;
        GLuint textures[2][4];
        unsigned known[2];
        GlState raster;
        GLenum mode;
        uint16_t arrays;
        int valid;
    } last;
    if (last.valid && last.frame == s_frame) {
        s_draw_pairs++;
        if (last.framebuffer == surface->fbo && last.depth == b->zeta_va &&
            last.program == p->prog && last.mode == mode && last.arrays == arrays &&
            !memcmp(last.known, s_bound_known, sizeof last.known) &&
            !memcmp(last.textures, s_bound, sizeof last.textures) &&
            !memcmp(&last.raster, &s_st, sizeof s_st)) {
            s_draw_pairs_same_state++;
            if (last.vp_constants == b->vp_const_gen && last.attr_constants == b->attr_const_gen)
                s_draw_pairs_same_constants++;
        }
    }
    last.frame = s_frame;
    last.framebuffer = surface->fbo;
    last.depth = b->zeta_va;
    last.program = p->prog;
    last.mode = mode;
    last.arrays = arrays;
    last.vp_constants = b->vp_const_gen;
    last.attr_constants = b->attr_const_gen;
    memcpy(last.known, s_bound_known, sizeof last.known);
    memcpy(last.textures, s_bound, sizeof last.textures);
    last.raster = s_st;
    last.valid = 1;
}

/* The register ranges consumed by psh_key, shader uniforms and apply_state.
 * Texture methods and resolved DMA addresses are tracked independently. */
#define DRAW_STATE_REGISTERS(X) \
    X(0x0200, 3) X(0x0260, 13) X(0x02A8, 1) X(0x0300, 41) \
    X(0x0A60, 32) X(0x17F8, 1) X(0x1E20, 2) X(0x1E40, 15)

static struct {
    GlProg *program;
    GLuint framebuffer, program_id;
    uint32_t xform, vp_prog_gen, vp_const_gen, depth;
    uint32_t w, h, pw, ph, aa_sx, aa_sy;
    float scale[2], offset[4], composite[16];
    int fog_enable;
    uint32_t fog_mode;
    float fog[2];
#define STATE_FIELD(base, n) uint32_t reg_##base[n];
    DRAW_STATE_REGISTERS(STATE_FIELD)
#undef STATE_FIELD
} s_prepared_state;

static struct {
    uint32_t frame, surface_epoch, mode;
    uint64_t binding_epoch, texture_gen;
    unsigned samplers;
    int valid, has_stages;
    uint32_t regs[64], va[4], palette[4];
    struct nv2a_stage stages[4];
    float scale[4][2];
} s_prepared_textures;
static unsigned s_state_checks, s_state_hits, s_texture_checks, s_texture_hits, s_combined_hits;

static unsigned program_samplers(const GlProg *p)
{
    return (p->u_t[0] >= 0) | ((p->u_t[1] >= 0) << 1) |
           ((p->u_t[2] >= 0) << 2) | ((p->u_t[3] >= 0) << 3);
}

static int prepared_textures_match(const Nv2aRawBatch *b, unsigned samplers)
{
    if (!s_prepared_textures.valid || s_prepared_textures.frame != s_frame ||
        s_prepared_textures.surface_epoch != s_surface_epoch ||
        s_prepared_textures.binding_epoch != s_texture_binding_epoch ||
        s_prepared_textures.samplers != samplers ||
        s_prepared_textures.has_stages != (b->stages != NULL))
        return 0;
    /* The adapter versions the raw sampler words and resolved descriptors. */
    if (b->texture_state_gen)
        return s_prepared_textures.texture_gen == b->texture_state_gen &&
               (!samplers || s_prepared_textures.mode == b->regs[0x1E70 / 4]);
    if (s_prepared_textures.texture_gen)
        return 0;
    /* External raw batches can still use the exact snapshot path. */
    if (b->stages && memcmp(s_prepared_textures.stages, b->stages,
                            sizeof s_prepared_textures.stages))
        return 0;
    return !samplers || (s_prepared_textures.mode == b->regs[0x1E70 / 4] &&
        !memcmp(s_prepared_textures.va, b->tex_va, sizeof b->tex_va) &&
        !memcmp(s_prepared_textures.palette, b->pal_va, sizeof b->pal_va) &&
        !memcmp(s_prepared_textures.regs, b->regs + 0x1B00 / 4, sizeof s_prepared_textures.regs));
}

static void save_prepared_textures(const Nv2aRawBatch *b, unsigned samplers, const float scale[4][2])
{
    s_prepared_textures.valid = s_preparing_ordinary_textures;
    if (!s_prepared_textures.valid)
        return;
    s_prepared_textures.frame = s_frame;
    s_prepared_textures.surface_epoch = s_surface_epoch;
    s_prepared_textures.binding_epoch = s_texture_binding_epoch;
    s_prepared_textures.samplers = samplers;
    s_prepared_textures.mode = b->regs[0x1E70 / 4];
    s_prepared_textures.has_stages = b->stages != NULL;
    s_prepared_textures.texture_gen = b->texture_state_gen;
    if (!b->texture_state_gen && b->stages)
        memcpy(s_prepared_textures.stages, b->stages, sizeof s_prepared_textures.stages);
    if (!b->texture_state_gen && samplers) {
        memcpy(s_prepared_textures.va, b->tex_va, sizeof b->tex_va);
        memcpy(s_prepared_textures.palette, b->pal_va, sizeof b->pal_va);
        memcpy(s_prepared_textures.regs, b->regs + 0x1B00 / 4, sizeof s_prepared_textures.regs);
    }
    memcpy(s_prepared_textures.scale, scale, sizeof s_prepared_textures.scale);
}

static int prepared_state_matches(const Nv2aRawBatch *b, const GlSurf *s, uint16_t cmp_mask, uint32_t mode)
{
    const GlProg *p = s_prepared_state.program;
    if (!p || p->cmp_mask != cmp_mask || s_st_dirty || s_prepared_state.program_id != s_cur_prog ||
        mode != (p->pkey.w_depth_max & NV2A_PSH_EARLY_MASK) ||
        s_clip_zero != ((mode & NV2A_PSH_W_VERTEX) != 0) ||
        s_prepared_state.framebuffer != s->fbo || s_prepared_state.depth != b->zeta_va ||
        s_prepared_state.w != s->w || s_prepared_state.h != s->h ||
        s_prepared_state.pw != s->pw || s_prepared_state.ph != s->ph ||
        s_prepared_state.aa_sx != s->aa_sx || s_prepared_state.aa_sy != s->aa_sy ||
        s_prepared_state.xform != b->xform ||
        (b->xform == 2 && (!b->vp_prog_gen || s_prepared_state.vp_prog_gen != b->vp_prog_gen)) ||
        (p->u_c >= 0 && (!b->vp_const_gen || s_prepared_state.vp_const_gen != b->vp_const_gen)) ||
        (s_prepared_state.scale[0] != b->aa_sx || s_prepared_state.scale[1] != b->aa_sy) ||
        memcmp(s_prepared_state.offset, b->vp_offset, sizeof b->vp_offset) ||
        (p->u_m >= 0 && memcmp(s_prepared_state.composite, b->composite, sizeof b->composite)))
        return 0;
    if (p->u_vfog >= 0) {
        const struct nv2a_pb_vsh *v = nv2a_pb_vsh_state();
        if (s_prepared_state.fog_enable != v->fog_enable ||
            (v->fog_enable && (s_prepared_state.fog_mode != v->fog_mode ||
             memcmp(s_prepared_state.fog, v->fog_param, sizeof s_prepared_state.fog))))
            return 0;
    }
#define STATE_COMPARE(base, n) \
    if (memcmp(s_prepared_state.reg_##base, b->regs + base / 4, n * sizeof(uint32_t))) return 0;
    DRAW_STATE_REGISTERS(STATE_COMPARE)
#undef STATE_COMPARE
    return prepared_textures_match(b, program_samplers(p));
}

static void save_prepared_state(const Nv2aRawBatch *b, GlProg *p, const GlSurf *s)
{
    if (!s_prepared_textures.valid)
        return;
    s_prepared_state.program = p;
    s_prepared_state.program_id = p->prog;
    s_prepared_state.framebuffer = s->fbo;
    s_prepared_state.depth = b->zeta_va;
    s_prepared_state.w = s->w;
    s_prepared_state.h = s->h;
    s_prepared_state.pw = s->pw;
    s_prepared_state.ph = s->ph;
    s_prepared_state.aa_sx = s->aa_sx;
    s_prepared_state.aa_sy = s->aa_sy;
    s_prepared_state.xform = b->xform;
    s_prepared_state.vp_prog_gen = b->vp_prog_gen;
    s_prepared_state.vp_const_gen = b->vp_const_gen;
    s_prepared_state.scale[0] = b->aa_sx;
    s_prepared_state.scale[1] = b->aa_sy;
    memcpy(s_prepared_state.offset, b->vp_offset, sizeof b->vp_offset);
    if (p->u_m >= 0)
        memcpy(s_prepared_state.composite, b->composite, sizeof b->composite);
    if (p->u_vfog >= 0) {
        const struct nv2a_pb_vsh *v = nv2a_pb_vsh_state();
        s_prepared_state.fog_enable = v->fog_enable;
        s_prepared_state.fog_mode = v->fog_mode;
        memcpy(s_prepared_state.fog, v->fog_param, sizeof s_prepared_state.fog);
    }
#define STATE_COPY(base, n) memcpy(s_prepared_state.reg_##base, b->regs + base / 4, n * sizeof(uint32_t));
    DRAW_STATE_REGISTERS(STATE_COPY)
#undef STATE_COPY
}
#undef DRAW_STATE_REGISTERS

static uint16_t packed_cmp_mask(const Nv2aRawBatch *b)
{
    uint16_t mask = 0;
    if (!s_cmp_raw || !b->attr_decode || fegetround() != FE_TONEAREST)
        return 0;
    for (uint32_t bits = b->attr_decode; bits; bits &= bits - 1) {
        unsigned a = __builtin_ctz(bits);
        /* Guest-aligned streams can use the integer input without repacking. */
        if (b->direct[a].type == NV2A_VTX_CMP &&
            !(((uintptr_t)b->direct[a].ptr | b->direct[a].stride) & 3u))
            mask |= 1u << a;
    }
    return mask;
}

/* Count submitted draws using the same raw state as the fragment generator.
 * Categories other than the top-level modes can overlap. This is a workload
 * census. It does not infer clipping or hidden pixels from vertex data. */
static void audit_w_depth_draw(const Nv2aRawBatch *b)
{
    const uint32_t *r = b->regs;
    s_w_audit.draws++;
    if (!b->zeta_va || !r[0x30C / 4]) {
        s_w_audit.no_test++;
        return;
    }
    int w = (r[0x290 / 4] & 0x10000u) != 0;
    if (s_active_depth) {
        unsigned previous = s_active_depth->audit_depth_kinds;
        unsigned kinds = previous | (w ? 1u : 2u);
        s_active_depth->audit_depth_kinds = kinds;
        s_w_audit.mixed_targets += kinds == 3 && previous != 3;
    }
    if (!w) {
        s_w_audit.plain_z++;
        return;
    }
    s_w_audit.w++;
    unsigned func = r[0x354 / 4] ? r[0x354 / 4] : 0x203;
    if (func >= 0x200 && func <= 0x207)
        s_w_audit.depth_func[func - 0x200]++;
    else
        s_w_audit.other_func++;
    uint32_t format = (r[0x208 / 4] >> 4) & 0xF;
    int shared_z24 = s_active_depth && format == 2;
    int offset = r[0x338 / 4] != 0;
    uint32_t min_bits = r[0x394 / 4] & 0x7FFFFFFFu;
    uint32_t max_bits = r[0x398 / 4];
    uint32_t control = r[0x1D78 / 4];
    /* Zero max in the current raw shadow can also mean never written. */
    int range = min_bits != 0 || (max_bits && max_bits != 0x4B7FFFFFu);
    int clamp = (control & 0xF0u) != 0;
    uint32_t stages = r[0x1E70 / 4];
    int clip_kill = 0;
    for (unsigned stage = 0; stage < 4; stage++, stages >>= 5)
        clip_kill |= (stages & 31u) == 5;
    unsigned alpha_func = r[0x33C / 4];
    int alpha_kill = r[0x300 / 4] && alpha_func >= 0x200 && alpha_func < 0x207;
    int candidate = shared_z24 && !offset && !range && !clamp;
    s_w_audit.candidates += candidate;
    s_w_audit.no_kill_candidates += candidate && !alpha_kill && !clip_kill;
    s_w_audit.shared_z24 += shared_z24;
    s_w_audit.unshared += !s_active_depth;
    s_w_audit.other_format += format != 2;
    s_w_audit.offset += offset;
    s_w_audit.clip_range += range;
    s_w_audit.clamp += clamp;
    if ((range || clamp) && !s_w_audit.have_clip_example) {
        s_w_audit.have_clip_example = 1;
        s_w_audit.clip_min = r[0x394 / 4];
        s_w_audit.clip_max = max_bits;
        s_w_audit.clip_control = control;
    }
    s_w_audit.alpha_kill += alpha_kill;
    s_w_audit.plane_kill += clip_kill;
    s_w_audit.blended += r[0x304 / 4] != 0;
    s_w_audit.stencil += r[0x32C / 4] != 0;
    s_w_audit.write += r[0x35C / 4] != 0;
    s_w_audit.programmable += b->xform == 2;
}

static int w_vertex_eligible(const uint32_t *r)
{
    uint32_t max_w = r[0x398 / 4];
    return !r[0x338 / 4] && !(r[0x394 / 4] & 0x7FFFFFFFu) &&
           (!max_w || max_w == 0x4B7FFFFFu) && !(r[0x1D78 / 4] & 0xF0u);
}

static void gl_draw_raw(const Nv2aRawBatch *b)
{
    GlSurf *s;
    GlProg *p;
    Nv2aPshKey pk;
    const uint32_t *r = b->regs;
    uint32_t n, a, i;
    GLintptr idx_at = 0;
    GLenum mode;
    float tscale[4][2], fog[4], surf[4], aa[2];
    uint64_t begin = 0, target_done = 0, state_done = 0, geometry_done = 0;

    if (!ready())
        return;
    gpu_timing_scene_begin();
    s_regs = r;
    s_batch = b;
    /* Sample on the executor thread with no GL sync. Report driver-facing
     * wall time, including any waits inside those calls. */
    if ((++s_draw_sequence & 31u) == 0)
        begin = hz_now();
    GlDrawDetail detail;
    GlDrawDetail *sample = begin && s_draw_detail ? &detail : NULL;
    if (sample)
        detail = (GlDrawDetail){0};
    s = surf_bind(&b->surface, b->zeta_va);
    if (!s)
        return;
    if (begin) target_done = hz_now();
    s_drew_any = 1;
    int depth_test = b->zeta_va && r[0x30C / 4];
    int w_depth = depth_test && (r[0x290 / 4] & 0x10000u);
    int can_vertex = s_recip_pack.program && w_depth && s_active_depth &&
                     ((r[0x208 / 4] >> 4) & 15u) == 2 && w_vertex_eligible(r);
    uint32_t depth_mode = 0;
    if (s->ds_reciprocal && depth_test) {
        depth_mode = !w_depth ? NV2A_PSH_Z_RECIPROCAL :
                     can_vertex ? NV2A_PSH_W_VERTEX : NV2A_PSH_W_RECIPROCAL;
        if (can_vertex && s_early_z_no_discard &&
            (!r[0x300 / 4] || r[0x33C / 4] == GL_ALWAYS))
            depth_mode |= NV2A_PSH_NO_ALPHA;
    } else if (s_legacy_no_discard && (!r[0x300 / 4] || r[0x33C / 4] == GL_ALWAYS)) {
        depth_mode |= NV2A_PSH_NO_ALPHA;
    }
    int state_hit = 0;
    uint16_t cmp_mask = packed_cmp_mask(b);
    if (s_state_reuse) {
        s_state_checks++;
        if (prepared_state_matches(b, s, cmp_mask, depth_mode)) {
            p = s_prepared_state.program;
            s_hz_draws++;
            s_state_hits++;
            state_hit = 1;
            goto prepared;
        }
        s_prepared_state.program = NULL;
    }
    /* Constants, vertex streams and raster state can change with identical
     * combiner inputs. Only the raw clip selector lives outside the adapter's
     * combiner revision. External raw batches take the full construction. */
    static uint64_t combiner_gen;
    static uint32_t clip_selector;
    static Nv2aPshKey base_key;
    if (!b->combiner_state_gen || combiner_gen != b->combiner_state_gen ||
        clip_selector != r[0x17F8 / 4]) {
        nv2a_gl_psh_key_from_regs(r, &base_key);
        combiner_gen = b->combiner_state_gen;
        clip_selector = r[0x17F8 / 4];
    }
    pk = base_key;
    if (w_depth) {
        pk.w_depth_max = zmax_of(r);
        if (r[0x338 / 4]) {
            memcpy(&pk.w_offset_scale, &r[0x384 / 4], sizeof(float));
            memcpy(&pk.w_offset_units, &r[0x388 / 4], sizeof(float));
            pk.w_offset_scale *= (float)s_scale;
        }
    }
    pk.w_depth_max |= depth_mode;
    early_z_clip((depth_mode & NV2A_PSH_W_VERTEX) != 0);
    if (s_trace) {
        /* Report bump draws and uncommon texture modes once per program. */
        static uint32_t seen[32];
        static int nseen;
        uint32_t sp = pk.shader_program, t, odd = 0;
        int k2;
        for (t = 0; t < 4; t++) {
            uint32_t m = (sp >> (5 * t)) & 0x1F;
            if ((m >= 6 && m <= 14 && m != 12) || m >= 18)
                odd = 1;
        }
        for (k2 = 0; k2 < nseen && seen[k2] != sp; k2++) { }
        if (odd && k2 == nseen && nseen < 32) {
            seen[nseen++] = sp;
            fprintf(stderr, "  [GL] texture modes 0x%05X (stages %u %u %u %u) prim %u n %u"
                    " fmt %02X %02X %02X %02X bumpmat1 %08X %08X %08X %08X\n",
                    sp, sp & 0x1F, (sp >> 5) & 0x1F, (sp >> 10) & 0x1F, (sp >> 15) & 0x1F,
                    b->prim, b->index_count,
                    (r[0x1B04 / 4] >> 8) & 0xFF, (r[0x1B44 / 4] >> 8) & 0xFF,
                    (r[0x1B84 / 4] >> 8) & 0xFF, (r[0x1BC4 / 4] >> 8) & 0xFF,
                    r[0x1B68 / 4], r[0x1B6C / 4], r[0x1B70 / 4], r[0x1B74 / 4]);
        }
    }
    {
        p = prog_get(b, &pk, cmp_mask);
        if (!p && cmp_mask) {
            s_cmp_raw = 0;
            cmp_mask = 0;
            s_state = 1;
            fprintf(stderr, "[KFC-GL-RAW-CMP] shader rejected, using CPU conversion\n");
            p = prog_get(b, &pk, 0);
        }
    }
    if (!p)
        return;
    s_hz_draws++;
    if (p->prog != s_cur_prog) {
        glUseProgram(p->prog);
        s_cur_prog = p->prog;
    }

    unsigned samplers = program_samplers(p);
    if (s_state_reuse)
        s_texture_checks++;
    if (s_state_reuse && prepared_textures_match(b, samplers)) {
        memcpy(tscale, s_prepared_textures.scale, sizeof tscale);
        s_texture_hits++;
    } else {
        uint32_t texs = s_hz_texs;
        uint64_t t0 = hz_now();
        s_preparing_ordinary_textures = 1;
        uint64_t binding_epoch = s_texture_binding_epoch;
        s_prepared_textures.valid = 0;
        if (sample) s_texture_sample = sample;
        for (i = 0; i < 4; i++) {
            if (p->u_t[i] < 0) {
                tscale[i][0] = tscale[i][1] = 1.0f;
                s_sampler_skips++;
                continue;
            }
            bind_stage(r, (int)i, tscale[i]);
            if (s_state < 0) break;
        }
        if (sample) s_texture_sample = NULL;
        if (s_state < 0)
            return;
        /* A later stage can evict an object an earlier stage bound. Run
         * preparation again if any binding was invalidated in the loop. */
        if (s_state_reuse && binding_epoch == s_texture_binding_epoch)
            save_prepared_textures(b, samplers, tscale);
        if (sample || s_hz_texs != texs) {
            uint64_t elapsed = hz_now() - t0;
            if (sample) detail.texture = elapsed;
            if (s_hz_texs != texs) s_hz_tex_ns += elapsed;
        }
    }
    upload_combiner_colors(p->u_c0, r + 0xA60 / 4, p->combiner[0], p->uni_valid);
    upload_combiner_colors(p->u_c1, r + 0xA80 / 4, p->combiner[1], p->uni_valid);
    {
        uint32_t fc = r[0x2A8 / 4];            /* R in the low byte */
        fog[0] = byte_f(fc, 0); fog[1] = byte_f(fc, 8);
        fog[2] = byte_f(fc, 16); fog[3] = byte_f(fc, 24);
    }
    surf[0] = 2.0f / (float)s->w;
    surf[1] = 2.0f / (float)s->h;
    surf[2] = 1.0f / (float)zmax_of(r);
    surf[3] = 0.5f - 0.5f * (float)s->w / (float)s->pw;   /* see nv2a_snap */
    aa[0] = b->aa_sx > 0 ? b->aa_sx : 1.0f;
    aa[1] = b->aa_sy > 0 ? b->aa_sy : 1.0f;

    if (p->u_bump >= 0) {
        float bump[4][4];
        for (i = 0; i < 4; i++)
            memcpy(bump[i], b->stages[i].bump, sizeof bump[i]);
        if (!p->uni_valid || memcmp(bump, p->bump, sizeof bump) != 0) {
            memcpy(p->bump, bump, sizeof bump);
            glUniform4fv(p->u_bump, 4, &bump[0][0]);
        }
    }
    if (p->u_bumpls >= 0) {
        float lum[4][2];
        for (i = 0; i < 4; i++) {
            lum[i][0] = b->stages[i].bump_scale;
            lum[i][1] = b->stages[i].bump_offset;
        }
        if (!p->uni_valid || memcmp(lum, p->bumpls, sizeof lum) != 0) {
            memcpy(p->bumpls, lum, sizeof lum);
            glUniform2fv(p->u_bumpls, 4, &lum[0][0]);
        }
    }

    /* Only the linked constant prefix can affect this program. When it
     * changed, retain the NFS upload of contiguous runs of differing rows. */
    if (p->u_c >= 0 && !(p->vpc_valid && p->vpc_gen == b->vp_const_gen)) {
        int count = p->vpc_count;
        size_t bytes = (size_t)count * sizeof p->vpc[0];
        s_vpc_prefix += (unsigned)count;
        s_vpc_old_prefix += NV2A_VSH_CONSTANTS;
        if (!p->vpc_valid || memcmp(p->vpc, b->vp_consts, bytes)) {
            if (!p->vpc_valid || !p->vpc_rows) {
                memcpy(p->vpc, b->vp_consts, bytes);
                glUniform4fv(p->u_c, count, &b->vp_consts[0][0]);
            } else {
                int row = 0;
                while (row < count) {
                    int end;
                    if (!memcmp(p->vpc[row], b->vp_consts[row], 16)) { row++; continue; }
                    for (end = row + 1; end < count && memcmp(p->vpc[end], b->vp_consts[end], 16); end++) { }
                    memcpy(p->vpc[row], b->vp_consts[row], (size_t)(end - row) * 16);
                    glUniform4fv(p->u_c + row, end - row, &b->vp_consts[row][0]);
                    row = end;
                }
            }
        }
        p->vpc_valid = 1;
        p->vpc_gen = b->vp_const_gen;
    }
    {
        /* The rest, likewise: set only when something differs from what this
         * program already holds. */
        struct GlUni u;
        memset(&u, 0, sizeof u);
        memcpy(u.surf, surf, sizeof u.surf);
        memcpy(u.aa, aa, sizeof u.aa);
        if (p->u_m >= 0)
            memcpy(u.m, b->composite, sizeof u.m);
        memcpy(u.vpoff, b->vp_offset, sizeof u.vpoff);
        memcpy(u.tscale, tscale, sizeof u.tscale);
        memcpy(u.fog, fog, sizeof u.fog);
        if (p->u_vfog >= 0) {
            const struct nv2a_pb_vsh *v = nv2a_pb_vsh_state();
            uint32_t function, absolute, edge_one;
            u.vfog[2] = -1.0f;
            if (v->fog_enable && nv2a_fog_mode(v->fog_mode, &function, &absolute, &edge_one)) {
                u.vfog[0] = v->fog_param[0];
                u.vfog[1] = v->fog_param[1];
                u.vfog[2] = (float)function;
                u.vfog[3] = (float)(absolute | (edge_one << 1));
            }
        }
        argb_vec4(r[0x1E20 / 4], u.fc[0]);      /* SPECULAR_FOG_FACTOR0/1 */
        argb_vec4(r[0x1E24 / 4], u.fc[1]);
        u.aref = (float)(r[0x340 / 4] & 0xFF);
        u.xform = b->xform == 1 ? 1 : 0;
        u.afunc = r[0x300 / 4] ? (GLint)r[0x33C / 4] : 0x207;
        if (!p->uni_valid || memcmp(&u, &p->uni, sizeof u) != 0) {
#define UPDATE_UNIFORM(loc, field, upload) do { \
    if ((loc) >= 0) { \
        s_uniform_slots++; \
        if (!p->uni_valid || memcmp(&u.field, &p->uni.field, sizeof u.field)) { \
            upload; \
            s_uniform_calls++; \
        } \
    } \
} while (0)
            UPDATE_UNIFORM(p->u_surf, surf, glUniform4fv(p->u_surf, 1, u.surf));
            UPDATE_UNIFORM(p->u_aa, aa, glUniform2fv(p->u_aa, 1, u.aa));
            UPDATE_UNIFORM(p->u_m, m, glUniform4fv(p->u_m, 4, u.m));
            UPDATE_UNIFORM(p->u_vpoff, vpoff, glUniform4fv(p->u_vpoff, 1, u.vpoff));
            UPDATE_UNIFORM(p->u_vfog, vfog, glUniform4fv(p->u_vfog, 1, u.vfog));
            UPDATE_UNIFORM(p->u_xform, xform, glUniform1i(p->u_xform, u.xform));
            UPDATE_UNIFORM(p->u_tscale, tscale, glUniform2fv(p->u_tscale, 4, &u.tscale[0][0]));
            UPDATE_UNIFORM(p->u_fogcolor, fog, glUniform4fv(p->u_fogcolor, 1, u.fog));
            UPDATE_UNIFORM(p->u_fc0, fc[0], glUniform4fv(p->u_fc0, 1, u.fc[0]));
            UPDATE_UNIFORM(p->u_fc1, fc[1], glUniform4fv(p->u_fc1, 1, u.fc[1]));
            UPDATE_UNIFORM(p->u_afunc, afunc, glUniform1i(p->u_afunc, u.afunc));
            UPDATE_UNIFORM(p->u_aref, aref, glUniform1f(p->u_aref, u.aref));
#undef UPDATE_UNIFORM
            p->uni = u;
            p->uni_valid = 1;
        }
    }

    {
        /* RECOMP_GL_WATCH=<hex va>: the state of draws that render into or
         * sample that surface/texture (first 24). */
        static int watch_init, watch_n;
        static uint32_t watch_va;
        if (!watch_init) {
            const char *w = getenv("RECOMP_GL_WATCH");
            watch_init = 1;
            watch_va = w ? (uint32_t)strtoul(w, NULL, 16) : 0;
        }
        if (watch_va && watch_n < 24 &&
            (s->va == watch_va || b->tex_va[0] == watch_va || b->tex_va[1] == watch_va ||
             b->tex_va[2] == watch_va || b->tex_va[3] == watch_va)) {
            watch_n++;
            fprintf(stderr, "  [WATCH] surf %08X %ux%u prim %u n %u xform %u attrs %04X direct %04X"
                    " modes %05X other %08X ctl %08X\n"
                    "          c0 icw %08X ocw %08X a icw %08X ocw %08X final %08X %08X\n",
                    s->va, s->w, s->h, b->prim, b->index_count, b->xform, b->attr_present,
                    b->attr_direct, pk.shader_program, pk.other_input, pk.control,
                    pk.color_icw[0], pk.color_ocw[0], pk.alpha_icw[0], pk.alpha_ocw[0],
                    pk.final0, pk.final1);
            for (i = 0; i < 4; i++) {
                uint32_t base = (0x1B00u + i * 0x40u) / 4;
                if (!(r[base + 3] & 0x40000000u))
                    continue;
                fprintf(stderr, "          t%u va %08X%s fmt %08X ctl0 %08X ctl1 %08X filt %08X rect %08X"
                        " tscale %g %g\n", i, b->tex_va[i], surf_find(b->tex_va[i]) ? " (surface)" : "",
                        r[base + 1], r[base + 3], r[base + 4], r[base + 5], r[base + 7],
                        tscale[i][0], tscale[i][1]);
            }
            fprintf(stderr, "          4UB spec %08X diff %08X 4F spec %08X %08X %08X %08X fog en %u fc0 %08X fc1 %08X\n",
                    r[0x1940 / 4 + 4], r[0x1940 / 4 + 3], r[0x1A40 / 4], r[0x1A44 / 4],
                    r[0x1A48 / 4], r[0x1A4C / 4], r[0x29C / 4], r[0x1E20 / 4], r[0x1E24 / 4]);
            fprintf(stderr, "          blend %u %04X %04X alphatest %u func %X ref %u zmask %u ztest %u cmask %08X\n",
                    r[0x304 / 4], r[0x344 / 4], r[0x348 / 4], r[0x300 / 4], r[0x33C / 4], r[0x340 / 4],
                    r[0x35C / 4], r[0x30C / 4], r[0x358 / 4]);
            s_watch_hit = 1;
            {
                /* Stage 0's image where v0's texcoords point, if it is a surface. */
                GlSurf *src = surf_find(b->tex_va[0]);
                float u0 = 0, v0 = 0;
                if (src && (b->attr_direct & 0x200) && b->direct[9].type == 2 && b->direct[9].ptr) {
                    uint8_t px[4];
                    int q;
                    memcpy(&u0, b->direct[9].ptr, 4);
                    memcpy(&v0, b->direct[9].ptr + 4, 4);
                    bind_framebuffer(GL_READ_FRAMEBUFFER, src->fbo);         /* GL_READ_FRAMEBUFFER */
                    fprintf(stderr, "          src %ux%u at (%g,%g)+4/12/20/28:", src->w, src->h, u0, v0);
                    for (q = 0; q < 4; q++) {
                        GLint xx = (GLint)u0 + 4 + q * 8, yy = (GLint)v0 + 4 + q * 8;
                        if (xx < 0 || yy < 0 || xx >= (GLint)src->w || yy >= (GLint)src->h) continue;
                        glReadPixels(to_stored((uint32_t)xx, src->pw, src->w), to_stored((uint32_t)yy, src->ph, src->h), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
                        fprintf(stderr, " %02X%02X%02X%02X", px[0], px[1], px[2], px[3]);
                    }
                    fprintf(stderr, "\n");
                    bind_framebuffer(GL_READ_FRAMEBUFFER, s->fbo);
                }
            }
            {
                static const int wa[4] = { 0, 3, 9, 10 };
                uint32_t v, j;
                for (v = 0; v < b->vertex_count && v < 4; v++) {
                    fprintf(stderr, "          v%u", v);
                    for (j = 0; j < 4; j++) {
                        int a2 = wa[j];
                        if (!((b->attr_direct | b->attr_decode) & (1u << a2)))
                            continue;
                        const uint8_t *q = b->direct[a2].ptr + (size_t)v * b->direct[a2].stride;
                        if (b->attr_decode & (1u << a2)) {
                            float f4[4];
                            if (nv2a_vtx_decode(b->direct[a2].type, b->direct[a2].size, q, f4))
                                fprintf(stderr, " a%d(%g %g %g %g)", a2, f4[0], f4[1], f4[2], f4[3]);
                        } else if (b->direct[a2].type == 2) {
                            float f4[4] = { 0 };
                            memcpy(f4, q, 4 * (b->direct[a2].size < 4 ? b->direct[a2].size : 4));
                            fprintf(stderr, " a%d(%g %g %g %g)", a2, f4[0], f4[1], f4[2], f4[3]);
                        } else {
                            uint32_t w4;
                            memcpy(&w4, q, 4);
                            fprintf(stderr, " a%d(t%u %08X)", a2, b->direct[a2].type, w4);
                        }
                    }
                    fprintf(stderr, "\n");
                }
            }
            if (b->attrs && !(b->attr_direct & 0x0209)) {
                uint32_t v;
                for (v = 0; v < b->vertex_count && v < 4; v++) {
                    const float *at = b->attrs + (size_t)v * 64;
                    fprintf(stderr, "          v%u pos %g %g %g %g d %g %g %g %g t0 %g %g %g %g t1 %g %g\n", v,
                            at[0], at[1], at[2], at[3], at[12], at[13], at[14], at[15],
                            at[36], at[37], at[38], at[39], at[40], at[41]);
                }
            }
        }
    }

    apply_state(r, b->zeta_va != 0, s);
    if (s_state_reuse)
        save_prepared_state(b, p, s);
prepared:
    if (begin) state_done = hz_now();

    mode = gl_prim(b, &n);
    if (!n)
        return;
    uint16_t arrays = p->inputs & b->attr_present;
    GLint first = 0;
    unsigned geometry_hits_before = s_geometry_hits;
    if (!upload_geometry(b, arrays, cmp_mask, n, &idx_at, &first, sample))
        return;
    if (arrays & cmp_mask) {
        s_cmp_raw_draws++;
        s_cmp_raw_values += (uint64_t)b->vertex_count * __builtin_popcount(arrays & cmp_mask);
    }
    if (state_hit && s_geometry_hits != geometry_hits_before)
        s_combined_hits++;
    {
        /* The absent attributes read the title's SET_VERTEX_DATA* values
         * (Nv2aRawBatch.attr_const); set them only when those or the set of
         * attributes changed. A fixed (0,0,0,1) gave NFSU2's lens drops a
         * specular alpha, so fog 1, of 1 instead of 0: their screen copy
         * came out as the fog colour -- grey squares. */
        static uint32_t last_arrays, last_constants, last_gen, known;
        static float last[NV2A_RAW_ATTRS][4];
        uint32_t constants = p->inputs & ~arrays;
        s_attr_slots += NV2A_RAW_ATTRS - (unsigned)__builtin_popcount(b->attr_present);
        if (arrays != last_arrays || constants != last_constants || b->attr_const_gen != last_gen) {
            last_arrays = arrays;
            last_constants = constants;
            last_gen = b->attr_const_gen;
            /* After a draw, GL may have changed current values for slots
             * it read from arrays. Rewrite them when they become constants. */
            known &= ~arrays;
            for (a = 0; a < NV2A_RAW_ATTRS; a++) {
                uint32_t bit = 1u << a;
                if (!(constants & bit)) continue;
                if ((known & bit) && !memcmp(last[a], b->attr_const[a], sizeof last[a]))
                    continue;
                memcpy(last[a], b->attr_const[a], sizeof last[a]);
                glVertexAttrib4f(a, last[a][0], last[a][1], last[a][2], last[a][3]);
                known |= bit;
                ++s_attr_writes;
            }
        }
    }
    {
        /* RECOMP_GL_FINISH=1: name each draw before it is submitted and wait
         * for the GPU to finish it. With a synchronous log, the last line
         * of a hard GPU hang is the draw that caused it. Slow. */
        static uint32_t draws;
        if (s_finish < 0)
            s_finish = getenv("RECOMP_GL_FINISH") != NULL;
        ++draws;
        if (!state_hit && s_finish && s_new_obj)
            fprintf(stderr, "  [GL] draw %u: surf %08X %ux%u prim %u idx %u verts %u attrs %04X"
                    " xform %u vp %u shaders %08X combiners %08X tex0 %08X/%02X\n",
                    draws, s->va, s->w, s->h, b->prim, n, b->vertex_count,
                    b->attr_present, b->xform, b->vp_start, p->pkey.shader_program, p->pkey.control,
                    r[0x1B00 / 4], (r[0x1B04 / 4] >> 8) & 0xFF);
        if (s_draw_reuse_probe)
            count_draw_reuse(b, p, s, arrays, mode);
        if (begin) geometry_done = hz_now();
        if (b->indices) {
            const void *indices = (const void *)(uintptr_t)idx_at;
            if (first)
                glDrawElementsBaseVertex(mode, (GLsizei)n, GL_UNSIGNED_SHORT, indices, first);
            else
                glDrawElements(mode, (GLsizei)n, GL_UNSIGNED_SHORT, indices);
            s_draw_indexed++;
        } else {
            glDrawArrays(mode, first, (GLsizei)n);
            s_draw_arrays++;
        }
        if (s_w_depth_audit)
            audit_w_depth_draw(b);
        if (can_vertex)
            s_active_depth->saw_w = 1;
        if (s_legacy_no_discard)
            s_legacy_no_discard_draws += !!(depth_mode & NV2A_PSH_NO_ALPHA);
        else if (depth_mode) {
            s_early_z.fast += (depth_mode & NV2A_PSH_W_VERTEX) != 0;
            s_early_z.no_discard += (depth_mode & NV2A_PSH_NO_ALPHA) != 0;
            s_early_z.w_fallback += depth_mode == NV2A_PSH_W_RECIPROCAL;
            s_early_z.z_fallback += depth_mode == NV2A_PSH_Z_RECIPROCAL;
        }
        if (begin) {
            s_target_sample_ns += target_done - begin;
            s_state_sample_ns += state_done - target_done;
            s_geometry_sample_ns += geometry_done - state_done;
            s_submit_sample_ns += hz_now() - geometry_done;
            s_draw_samples++;
        }
        if (sample) {
            s_draw_detail_samples++;
            s_draw_detail_total.texture += detail.texture;
            s_draw_detail_total.verify_geometry += detail.verify_geometry;
            s_draw_detail_total.verification += detail.verification;
            s_draw_detail_total.ownership += detail.ownership;
            s_draw_detail_total.copy += detail.copy;
            s_draw_detail_total.decode += detail.decode;
            s_draw_detail_total.index += detail.index;
            s_draw_detail_total.ring += detail.ring;
            s_draw_detail_total.unused_span_values += detail.unused_span_values;
        }
        s->revision = ++s_surface_revision;
        int stencil_written = s_st.stencil && s_st.smask &&
                (s_st.sop[0] != GL_KEEP || s_st.sop[1] != GL_KEEP || s_st.sop[2] != GL_KEEP);
        if (stencil_written && s_active_depth && s_recip_pack.program)
            s_active_depth->stencil_value = -1;
        if ((s_st.depth && s_st.dmask) || stencil_written)
            depth_written(r, s);
        gl_step_done("draw");
        if (s_watch_hit) {
            /* What the watched draw left: the target's centre and corner. */
            uint8_t px[4];
            float x0 = 0, y0 = 0;
            int q;
            s_watch_hit = 0;
            if ((b->attr_direct & 1) && b->direct[0].type == 2 && b->direct[0].ptr) {
                memcpy(&x0, b->direct[0].ptr, 4);
                memcpy(&y0, b->direct[0].ptr + 4, 4);
            }
            fprintf(stderr, "          after (x,y from v0 + 4/12/20/28):");
            for (q = 0; q < 4; q++) {
                GLint xx = (GLint)(x0 + 0.5f) + 4 + q * 8, yy = (GLint)(y0 + 0.5f) + 4 + q * 8;
                if (xx < 0 || yy < 0 || xx >= (GLint)s->w || yy >= (GLint)s->h) continue;
                glReadPixels(to_stored((uint32_t)xx, s->pw, s->w), to_stored((uint32_t)yy, s->ph, s->h), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
                fprintf(stderr, " %02X%02X%02X%02X", px[0], px[1], px[2], px[3]);
            }
            fprintf(stderr, "\n");
        }
    }
}

static void gl_clear(const Nv2aSurface *sf, const Nv2aRenderState *rs,
                     uint32_t flags, uint32_t argb, uint32_t zstencil)
{
    GlSurf *s;
    GLbitfield bits = 0;
    float c[4];

    state_dirty(STATE_SCISSOR | ((flags & 0xF0) ? STATE_COLOR : 0) |
                ((flags & 1) ? STATE_DEPTH_MASK : 0) | ((flags & 2) ? STATE_STENCIL : 0));

    if (!ready())
        return;
    gpu_timing_scene_begin();
    s = surf_bind(sf, rs ? rs->zeta_va : 0);
    if (!s)
        return;
    glDisable(GL_SCISSOR_TEST);
    int partial = 0;
    if (s_regs) {
        uint32_t hz = s_regs[0x1D98 / 4], vt = s_regs[0x1D9C / 4];
        /* The clear rectangle is in logical pixels, like SURFACE_CLIP; the
         * surface is larger by the anti-aliasing factor. Unscaled, a 2x1
         * surface cleared only its left half, and stale depth on the right
         * kept old frames of a moving car alive behind the background. */
        uint32_t x0 = (hz & 0xFFFF) * s->aa_sx, x1 = ((hz >> 16) + 1) * s->aa_sx;
        uint32_t y0 = (vt & 0xFFFF) * s->aa_sy, y1 = ((vt >> 16) + 1) * s->aa_sy;
        if (x1 > s->w) x1 = s->w;
        if (y1 > s->h) y1 = s->h;
        if (x1 > x0 && y1 > y0 && (x1 - x0 < s->w || y1 - y0 < s->h)) {
            partial = 1;
            GLint px0 = to_stored(x0, s->pw, s->w), py0 = to_stored(y0, s->ph, s->h);
            glEnable(GL_SCISSOR_TEST);
            glScissor(px0, py0, to_stored(x1, s->pw, s->w) - px0,
                      to_stored(y1, s->ph, s->h) - py0);
        }
    }
    GlDepth *d = s_active_depth;
    if (d && s_recip_pack.program && !partial && (flags & 1) && !d->reciprocal &&
        d->saw_w && !d->unsupported && d->is_texture && s_regs &&
        ((s_regs[0x208 / 4] >> 4) & 15u) == 2) {
        if (change_depth_encoding(s,d,1,(flags & 2) != 0)) {
            s_early_z.upgrades++;
            set_surface_viewport(s->pw,s->ph);
        } else {
            d->unsupported = 1;
            s_early_z.allocation_failures++;
        }
    }
    if (flags & 0xF0) {
        argb_vec4(argb, c);
        glColorMask((flags & 0x10) != 0, (flags & 0x20) != 0,
                    (flags & 0x40) != 0, (flags & 0x80) != 0);
        glClearColor(c[0], c[1], c[2], c[3]);
        bits |= GL_COLOR_BUFFER_BIT;
    }
    uint32_t depth = 0;
    if (flags & 0x1) {
        uint32_t zmax = s_regs ? zmax_of(s_regs) : 0xFFFFFFu;
        depth = zmax == 0xFFFFu ? (zstencil & 0xFFFF) : (zstencil >> 8);
        glDepthMask(1);
        glClearDepth(d && d->reciprocal ? nv2a_zeta_recip_clear(depth) : (double)depth / (double)zmax);
        bits |= GL_DEPTH_BUFFER_BIT;
    }
    if (flags & 0x2) {
        glStencilMask(0xFF);
        int stencil = (int)(zstencil & 0xFF);
        glClearStencil(stencil);
        if (d && s_recip_pack.program && (!partial || d->stencil_value != stencil))
            d->stencil_value = partial ? -1 : stencil;
        bits |= GL_STENCIL_BUFFER_BIT;
    }
    if ((bits & GL_DEPTH_BUFFER_BIT) && d && d->reciprocal && partial) {
        GLbitfield other = bits & ~GL_DEPTH_BUFFER_BIT;
        if (other)
            glClear(other);
        nv2a_zeta_recip_draw_clear(&s_recip_pack,depth);
        glBindVertexArray(s_vao);
        glUseProgram(s_cur_prog);
        state_dirty(STATE_COLOR | STATE_CULL | STATE_STENCIL | STATE_DEPTH | STATE_DEPTH_MASK);
    } else if (bits) {
        glClear(bits);
    }
    if (bits & GL_COLOR_BUFFER_BIT)
        s->revision = ++s_surface_revision;
    if (s_w_depth_audit && s_active_depth) {
        if (bits & GL_DEPTH_BUFFER_BIT) {
            if (partial)
                s_w_audit.clears_partial++;
            else {
                s_w_audit.clears_full++;
                s_active_depth->audit_depth_kinds = 0;
            }
        } else if (bits & GL_STENCIL_BUFFER_BIT) {
            s_w_audit.clears_stencil_only++;
        }
    }
    if (s_regs && (bits & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)))
        depth_written(s_regs, s);
    gl_step_done("clear");
    glDisable(GL_SCISSOR_TEST);
}

static void dump_bmp(const char *path, const uint8_t *bgra, uint32_t w, uint32_t h)
{
    FILE *f = fopen(path, "wb");
    uint8_t hdr[54] = { 'B', 'M' };
    uint32_t row = w * 3, pad = (4 - (row & 3)) & 3, size = 54 + (row + pad) * h, y, x;

    if (!f)
        return;
    memcpy(hdr + 2, &size, 4);
    hdr[10] = 54; hdr[14] = 40;
    memcpy(hdr + 18, &w, 4);
    memcpy(hdr + 22, &h, 4);
    hdr[26] = 1; hdr[28] = 24;
    fwrite(hdr, 1, 54, f);
    /* BMP rows are bottom-first; the surface is top-first. */
    for (y = h; y-- > 0; ) {
        const uint8_t *p = bgra + (size_t)y * w * 4;
        for (x = 0; x < w; x++)
            fwrite(p + x * 4, 1, 3, f);
        fwrite("\0\0\0", 1, pad, f);
    }
    fclose(f);
}

/* The host's per-frame hook (switch_saltynx.c: the frame rate for SaltyNX
 * overlays), with the rendered picture's size. Weak and undefined
 * elsewhere: the call is skipped. */
extern void nv2a_host_frame_presented(uint32_t width, uint32_t height) __attribute__((weak));

#ifdef __SWITCH__
#include "gl_clock_panel.h"
extern unsigned kfc_nx_clock_status(void);
extern int kfc_nx_settings_visible(void);
static GLuint s_settings_tex, s_settings_fbo;

static void settings_blit(int w, int h, GLuint previous_read)
{
    static unsigned last_status = ~0u;
    unsigned status = kfc_nx_clock_status();
    if (!s_settings_tex || last_status != status) {
        static uint32_t pixels[CLOCK_PANEL_W * CLOCK_PANEL_H];
        clock_panel_pixels(pixels, status);
        glActiveTexture(GL_TEXTURE0 + 5);
        if (!s_settings_tex) {
            glGenTextures(1, &s_settings_tex);
            glGenFramebuffers(1, &s_settings_fbo);
        }
        glBindTexture(GL_TEXTURE_2D, s_settings_tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, CLOCK_PANEL_W, CLOCK_PANEL_H, 0,
                     GL_BGRA, GL_UNSIGNED_BYTE, pixels);
        restore_guest_texture_unit();
        bind_framebuffer(GL_READ_FRAMEBUFFER, s_settings_fbo);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_settings_tex, 0);
        last_status = status;
    } else {
        bind_framebuffer(GL_READ_FRAMEBUFFER, s_settings_fbo);
    }
    int scale = h >= 640 && w >= 800 ? 3 : 2;
    if (w < CLOCK_PANEL_W * scale || h < CLOCK_PANEL_H * scale) scale = 1;
    int dw = CLOCK_PANEL_W * scale, dh = CLOCK_PANEL_H * scale;
    int x = (w - dw) / 2, y = (h - dh) / 2;
    glEnable(GL_SCISSOR_TEST);
    glScissor(x, y, dw, dh);
    glBlitFramebuffer(0, CLOCK_PANEL_H, CLOCK_PANEL_W, 0, x, y, x + dw, y + dh,
                      GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glDisable(GL_SCISSOR_TEST);
    bind_framebuffer(GL_READ_FRAMEBUFFER, previous_read);
}
#endif

static void gl_flip(void)
{
    if (s_pending_recipes)
        prog_cache_flush();
    state_dirty(STATE_SCISSOR | STATE_COLOR);
    static int dump_every = -1;
    static char dump_prefix[256];
    static uint8_t *pix;
    static size_t pix_cap;
    int ww, wh;
    uint32_t shown_w = 0, shown_h = 0;
    GlSurf *s = s_last;

    if (!ready())
        return;
    uint64_t present_start = hz_now();
    GpuTimingSlot *timing = s_gpu_timing_current;
    if (timing)
        glQueryCounter(timing->query[GPU_SCENE_END], GL_TIMESTAMP);
    else if (s_gpu_timing_period && !(s_frame % s_gpu_timing_period))
        s_gpu_skipped++;
    s_frame++;
    gpu_timing_poll();
    if (timing)
        glQueryCounter(timing->query[GPU_PRESENT_START], GL_TIMESTAMP);
    {
        /* A frame over 50 ms (a hitch): say what it did -- compiling programs
         * (Mesa, at first use), uploading textures (decode + glTexImage), or
         * neither (the game or the executor). At most 30 lines per 10 s. */
        static uint64_t last_ns, window_ns;
        static int lines;
        uint64_t now = hz_now();
        if (last_ns) {
            uint64_t dt = now - last_ns;
            if (now - window_ns > 10000000000ull) { window_ns = now; lines = 0; }
            if (dt > 50000000ull && lines++ < 30)
                fprintf(stderr, "[hitch] frame %u: %.0f ms -- %u programs compiled (%.0f ms),"
                        " %u textures %.1f MB (%.0f ms), %u draws\n", s_frame, dt / 1e6,
                        s_hz_progs, s_hz_prog_ns / 1e6, s_hz_texs,
                        s_hz_tex_bytes / 1048576.0, s_hz_tex_ns / 1e6, s_hz_draws);
        }
        last_ns = now;
        s_hz_progs = s_hz_texs = s_hz_draws = 0;
        s_hz_prog_ns = s_hz_tex_ns = s_hz_tex_bytes = 0;
    }
    {
        /* RECOMP_FPS_LOG=1: presented frames per 10 s on stderr (the Switch
         * build has its own [perf] report). */
        static int on = -1;
        static uint32_t last_frame;
        static struct timespec last;
        struct timespec now;
        if (on < 0) {
            const char *e = getenv("RECOMP_FPS_LOG");
            on = e && *e == '1';
            clock_gettime(CLOCK_MONOTONIC, &last);
        }
        if (on) {
            double dt;
            clock_gettime(CLOCK_MONOTONIC, &now);
            dt = (double)(now.tv_sec - last.tv_sec) + (now.tv_nsec - last.tv_nsec) / 1e9;
            if (dt >= 10.0) {
                extern void xbox_vblank_report(double, char *, size_t);
                char vb[128];
                xbox_vblank_report(dt, vb, sizeof vb);
                fprintf(stderr, "[fps] %.1f fps (frame %u), %s\n",
                        (s_frame - last_frame) / dt, s_frame, vb);
                last_frame = s_frame;
                last = now;
            }
        }
    }
    if (dump_every < 0) {
        const char *d = getenv("RECOMP_GL_DUMP");
        dump_every = 0;
        if (d && *d) {
            const char *comma = strchr(d, ',');
            size_t n = comma ? (size_t)(comma - d) : strlen(d);
            if (n >= sizeof dump_prefix) n = sizeof dump_prefix - 1;
            memcpy(dump_prefix, d, n);
            dump_prefix[n] = 0;
            dump_every = comma ? atoi(comma + 1) : 60;
            if (dump_every <= 0) dump_every = 60;
        }
    }
    if (!s || !s_drew_any) {
        /* Nothing to show yet -- no surface, or only cleared ones (a title
         * clears to black long before its first frame): the host's
         * placeholder (a loading screen), or
         * at least a clear -- a buffer never drawn to reaches the screen as
         * whatever the driver left in it. */
        bind_framebuffer(GL_DRAW_FRAMEBUFFER, 0);
        glDisable(GL_SCISSOR_TEST);
        glColorMask(1, 1, 1, 1);
        if (!nv2a_gl_draw_placeholder()) {
            glClearColor(0, 0, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);
        } else {
            s_read_fbo_valid = s_draw_fbo_valid = 0;
            s_view_w = s_view_h = 0;
            state_dirty(STATE_ALL);
            tex_bind_forget();
            glBindVertexArray(s_vao);
            glBindBuffer(GL_ARRAY_BUFFER, s_vbo);
        }
        glDisable(GL_SCISSOR_TEST);
        goto swap;
    }

    if (dump_every && (s_frame % (uint32_t)dump_every) == 0) {
        size_t need = (size_t)s->pw * s->ph * 4;
        if (need > pix_cap) {
            free(pix);
            pix_cap = need;
            pix = (uint8_t *)malloc(pix_cap);
        }
        if (pix) {
            char path[320];
            bind_framebuffer(GL_READ_FRAMEBUFFER, s->fbo);
            glPixelStorei(GL_PACK_ALIGNMENT, 4);
            glReadPixels(0, 0, (GLsizei)s->pw, (GLsizei)s->ph, GL_BGRA,
                         GL_UNSIGNED_BYTE, pix);
            snprintf(path, sizeof path, "%s%05u.bmp", dump_prefix, s_frame);
            dump_bmp(path, pix, s->pw, s->ph);
        }
    }

    /* Present: the logical aspect (surface / AA factor; 16:9 for a
     * widescreen title), letterboxed, with
     * the top-first rows turned the right way up. */
    /* The host may know the real on-screen size better than SDL (the
     * Switch's EGL surface follows the display, SDL keeps the window's
     * creation size). */
    if (!nv2a_gl_screen_size(&ww, &wh) || ww <= 0 || wh <= 0)
        SDL_GL_GetDrawableSize(s_win, &ww, &wh);
    bind_framebuffer(GL_READ_FRAMEBUFFER, s->fbo);
    bind_framebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(1, 1, 1, 1);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    {
        shown_w = s_present_w && s_present_w < s->w ? s_present_w : s->w;
        shown_h = s_present_h && s_present_h < s->h ? s_present_h : s->h;
        float lw = (float)shown_w / (float)s->aa_sx;
        float lh = (float)shown_h / (float)s->aa_sy;
        /* A field occupies the full scanout height. As in the D3D11
         * presenter, use that height for placement and sample the field. */
        if (s_present_field)
            lh *= 2.0f;
        /* A widescreen title renders 640x480 anamorphic: show it at 16:9. */
        if (xbox_video_widescreen() && lw < lh * 1.5f)
            lw = lh * 16.0f / 9.0f;
        float scale = (float)ww / lw < (float)wh / lh ? (float)ww / lw : (float)wh / lh;
        int dw = (int)(lw * scale), dh = (int)(lh * scale);
        int dx = (ww - dw) / 2, dy = (wh - dh) / 2;
        static int last_field = -1, last_dw, last_dh;
        if (last_field != s_present_field || last_dw != dw || last_dh != dh) {
            fprintf(stderr, "[KFC-GL-SCANOUT] source %ux%u field %d logical %.0fx%.0f drawable %dx%d destination %dx%d at %d,%d filter %s\n",
                    shown_w, shown_h, s_present_field, lw, lh, ww, wh, dw, dh, dx, dy,
                    s_present_filter == GL_LINEAR ? "linear" : "nearest");
            last_field = s_present_field;
            last_dw = dw;
            last_dh = dh;
        }
        /* Scissored to the picture: Switch Mesa (nouveau) runs a scaled,
         * flipped blit over more than the destination rectangle, and the
         * pillarbox bars filled with the source's edge columns stretched
         * sideways. Blits obey the scissor test, so the bars stay cleared. */
        glEnable(GL_SCISSOR_TEST);
        glScissor(dx, dy, dw, dh);
        glBlitFramebuffer(0, 0, to_stored(shown_w,s->pw,s->w),to_stored(shown_h,s->ph,s->h),
                          dx, dy + dh, dx + dw, dy, GL_COLOR_BUFFER_BIT, s_present_filter);
        glDisable(GL_SCISSOR_TEST);
    }
#ifdef __SWITCH__
    if (kfc_nx_settings_visible())
        settings_blit(ww, wh, s->fbo);
#endif
swap:
    if (timing) {
        glQueryCounter(timing->query[GPU_PRESENT_END], GL_TIMESTAMP);
        timing->submitted = s_frame;
        timing->pending = 1;
        s_gpu_timing_current = NULL;
        s_gpu_timing_next = (s_gpu_timing_next + 1) % GPU_TIMING_SLOTS;
    }
    gl_step_done("present");
    uint64_t swap_start = hz_now();
    SDL_GL_SwapWindow(s_win);
    uint64_t presented = hz_now();
    s_swap_ns += presented - swap_start;
    s_present_wall += presented - present_start;
    if (nv2a_host_frame_presented)
        nv2a_host_frame_presented(shown_w, shown_h);
    gl_step_done("swap");
    /* The existing KFC main thread owns event/controller pumping. */
}

void nv2a_gl_collect_surface_work(unsigned frames, KfcFrameLog *log)
{
#ifdef __SWITCH__
    extern void xbox_Nv2aGuestKickStats(uint32_t *guest, uint32_t *executor);
    extern void xbox_Nv2aGuestKickTimingReport(KfcFrameLog *);
    uint32_t guest_kicks, executor_kicks;
    xbox_Nv2aGuestKickStats(&guest_kicks, &executor_kicks);
    if (guest_kicks || executor_kicks)
        kfc_frame_log_printf(log, "[KFC-KICK] guest acks %u executor acks %u\n", guest_kicks, executor_kicks);
    xbox_Nv2aGuestKickTimingReport(log);
#endif
    if (s_shape_hits || s_shape_misses) {
        kfc_frame_log_printf(log, "[KFC-GL-MIPS] layout hits %u misses %u stage hint hits %u\n",
                             s_shape_hits, s_shape_misses, s_chain_hint_hits);
        s_shape_hits = s_shape_misses = s_chain_hint_hits = 0;
    }
    static uint32_t previous_vertex_compiles, previous_vertex_reuses;
    if (s_vertex_compiles != previous_vertex_compiles || s_vertex_reuses != previous_vertex_reuses) {
        kfc_frame_log_printf(log, "[KFC-GL-SHADERS] total vertex compiles %u reuses %u\n",
                s_vertex_compiles, s_vertex_reuses);
        kfc_frame_log_printf(log, "[KFC-GL-SHADERS] total fragment compiles %u reuses %u\n",
                s_fragment_compiles, s_fragment_reuses);
        previous_vertex_compiles = s_vertex_compiles;
        previous_vertex_reuses = s_vertex_reuses;
    }
    kfc_frame_log_printf(log, "[KFC-GL-SURF] flips %u allocations %u reuses %u"
                    " rebuild wall %.3f ms/flip swap wall %.3f ms/flip\n",
            frames, s_surface_allocs, s_surface_reuses,
            s_surface_ns / (1e6 * frames), s_swap_ns / (1e6 * frames));
    kfc_frame_log_printf(log, "[KFC-GL-STATE] surface imports %.2f KiB/flip"
                    " constant attribute writes %u/%u zero margins %.2f KiB/flip\n",
            s_surface_import_bytes / (1024.0 * frames), s_attr_writes, s_attr_slots,
            s_surface_zero_bytes / (1024.0 * frames));
    kfc_frame_log_printf(log, "[KFC-GL-SUBMIT] arrays %u indexed %u ring maps %u"
                    " index upload %.2f KiB/flip active units %u array attributes %u/%u shared vertex offsets %u\n",
            s_draw_arrays, s_draw_indexed, s_ring_maps,
            s_index_bytes / (1024.0 * frames), s_unit_switches,
            s_array_attr_writes, s_array_attr_slots, s_base_vertex_draws);
    if (s_stream_relative_limit)
        kfc_frame_log_printf(log, "[KFC-GL-STREAM] binds %u formats %u assignments %u\n",
                s_stream_binds, s_stream_formats, s_stream_assignments);
    s_stream_binds = s_stream_formats = s_stream_assignments = 0;
    s_array_attr_writes = s_array_attr_slots = s_base_vertex_draws = 0;
    s_draw_arrays = s_draw_indexed = s_ring_maps = s_unit_switches = 0;
    if (s_ring_persistent_draws || s_ring_wait_ns) {
        kfc_frame_log_printf(log, "[KFC-GL-RING] persistent draws %u segment turns %u wait %.3f ms/flip\n",
                s_ring_persistent_draws, s_ring_rotations, s_ring_wait_ns / (1e6 * frames));
        s_ring_persistent_draws = s_ring_rotations = 0;
        s_ring_wait_ns = 0;
    }
    s_index_bytes = 0;
    if (s_draw_pairs)
        kfc_frame_log_printf(log, "[KFC-GL-DRAW-REUSE] adjacent %u same structural state %u"
                        " same tracked constants %u\n",
                s_draw_pairs, s_draw_pairs_same_state, s_draw_pairs_same_constants);
    s_draw_pairs = s_draw_pairs_same_state = s_draw_pairs_same_constants = 0;
    if (s_cmp_raw_draws) {
        kfc_frame_log_printf(log, "[KFC-GL-RAW-CMP] draws %u values %.0f/flip CPU expansion bypassed\n",
                             s_cmp_raw_draws, (double)s_cmp_raw_values / frames);
        s_cmp_raw_draws = 0;
        s_cmp_raw_values = 0;
    }
    if (s_upload_cmp_simd || s_cmp_reuse_candidates)
        kfc_frame_log_printf(log, "[KFC-GL-CMP] SIMD %llu values/flip reuse %llu values/flip"
                        " exact matches %u/%u eligible %u\n",
                (unsigned long long)(s_upload_cmp_simd / frames),
                (unsigned long long)(s_cmp_reuse_values / frames),
                s_cmp_reuse_hits, s_cmp_reuse_checks, s_cmp_reuse_candidates);
    s_upload_cmp_simd = s_cmp_reuse_values = 0;
    s_cmp_reuse_candidates = s_cmp_reuse_checks = s_cmp_reuse_hits = 0;
    if (s_upload_decoded || s_upload_decode_skips) {
        kfc_frame_log_printf(log, "[KFC-GL-PACKED] direct decoded values %.0f/flip skipped unused %.0f/flip"
                        " intermediate float4 round-trip avoided %.2f KiB/flip CMP fast %.0f/%.0f values/flip\n",
                (double)s_upload_decoded / frames, (double)s_upload_decode_skips / frames,
                s_upload_decoded * (2.0 * 4 * sizeof(float) / 1024.0) / frames,
                (double)s_upload_cmp_fast / frames, (double)s_upload_cmp_values / frames);
        s_upload_decoded = s_upload_decode_skips = s_upload_cmp_values = s_upload_cmp_fast = 0;
    }
    kfc_frame_log_printf(log, "[KFC-GL-TARGET] framebuffer binds %u/%u viewport writes %u/%u"
                    " rebuild clears %u/%u\n",
            s_fbo_calls, s_fbo_requests, s_view_calls, s_view_requests,
            s_rebuild_clears, s_rebuilds);
    s_fbo_calls = s_fbo_requests = s_view_calls = s_view_requests = 0;
    s_rebuild_clears = s_rebuilds = 0;
    kfc_frame_log_printf(log, "[KFC-GL-UNIFORM] fixed writes %u/%u unused sampler stages %u"
                    " linked constant rows %u/%u combiner colors decoded %u/%u\n",
            s_uniform_calls, s_uniform_slots, s_sampler_skips, s_vpc_prefix, s_vpc_old_prefix,
            s_combiner_decodes, s_combiner_candidates);
    s_uniform_calls = s_uniform_slots = s_sampler_skips = 0;
    s_combiner_decodes = s_combiner_candidates = 0;
    s_vpc_prefix = s_vpc_old_prefix = 0;
    kfc_frame_log_printf(log, "[KFC-GL-RASTER] state calls %u/%u\n", s_raster_calls, s_raster_slots);
    s_raster_calls = s_raster_slots = 0;
    if (s_sync_reads || s_sync_writes) {
        kfc_frame_log_printf(log, "[KFC-GL-SYNC] reads %u writes %u transfer %.2f KiB/flip wall %.3f ms/flip\n",
                s_sync_reads, s_sync_writes, s_sync_bytes / (1024.0 * frames),
                s_sync_ns / (1e6 * frames));
        s_sync_reads = s_sync_writes = 0;
        s_sync_bytes = s_sync_ns = 0;
    }
    if (s_recip_pack.program) {
        kfc_frame_log_printf(log, "[KFC-W-EARLYZ] fast %u no-alpha-discard %u W fallback %u Z fallback %u"
                " upgrades %u downgrades %u overlap-copies %u allocation-failures %u packs %u\n",
                s_early_z.fast, s_early_z.no_discard, s_early_z.w_fallback, s_early_z.z_fallback,
                s_early_z.upgrades, s_early_z.downgrades, s_early_z.overlap_copies,
                s_early_z.allocation_failures, s_early_z.packs);
        memset(&s_early_z,0,sizeof s_early_z);
    }
    if (s_legacy_no_discard) {
        kfc_frame_log_printf(log, "[KFC-GL-NO-ALPHA] specialized draws %u\n", s_legacy_no_discard_draws);
        s_legacy_no_discard_draws = 0;
    }
    if (s_pending_recipes)
        prog_cache_flush();
    if (s_recipe_writes) {
        kfc_frame_log_printf(log, "[KFC-GL-SHADERS] saved %u recipes in %u appends\n",
                             s_recipe_written, s_recipe_writes);
        s_recipe_written = s_recipe_writes = 0;
    }
    if (s_w_depth_audit) {
        kfc_frame_log_printf(log, "[KFC-W-AUDIT] flip %u draws %u no-test %u plain-Z %u W %u"
                " candidates %u no-kill candidates %u shared-Z24 %u unshared %u other-format %u"
                " offset %u clip-range %u clamp %u alpha-kill %u plane-kill %u"
                " blend %u stencil %u depth-write %u programmable %u\n",
                s_frame, s_w_audit.draws, s_w_audit.no_test, s_w_audit.plain_z, s_w_audit.w,
                s_w_audit.candidates, s_w_audit.no_kill_candidates, s_w_audit.shared_z24,
                s_w_audit.unshared, s_w_audit.other_format, s_w_audit.offset, s_w_audit.clip_range,
                s_w_audit.clamp, s_w_audit.alpha_kill, s_w_audit.plane_kill, s_w_audit.blended,
                s_w_audit.stencil, s_w_audit.write, s_w_audit.programmable);
        kfc_frame_log_printf(log, "[KFC-W-DEPTH] W funcs NEVER %u LESS %u EQUAL %u LEQUAL %u"
                " GREATER %u NOTEQUAL %u GEQUAL %u ALWAYS %u other %u; fresh %u other-size %u"
                " shared-growth %u mixed %u full-clear %u partial-clear %u stencil-only %u"
                " guest-overwrite %u clip-example %08X/%08X/%08X\n",
                s_w_audit.depth_func[0], s_w_audit.depth_func[1], s_w_audit.depth_func[2],
                s_w_audit.depth_func[3], s_w_audit.depth_func[4], s_w_audit.depth_func[5],
                s_w_audit.depth_func[6], s_w_audit.depth_func[7], s_w_audit.other_func,
                s_w_audit.new_targets, s_w_audit.resized_targets, s_w_audit.growth_blits,
                s_w_audit.mixed_targets, s_w_audit.clears_full, s_w_audit.clears_partial,
                s_w_audit.clears_stencil_only, s_w_audit.guest_overwrites,
                s_w_audit.clip_min, s_w_audit.clip_max, s_w_audit.clip_control);
        memset(&s_w_audit, 0, sizeof s_w_audit);
    }
    if (s_depth_gpu_packs || s_depth_pbo_reads || s_depth_reuses) {
        kfc_frame_log_printf(log, "[KFC-GL-ZETA] GPU packs %u PBO reads %u reused %u payload %.2f KiB/flip wall %.3f ms/flip\n",
                s_depth_gpu_packs, s_depth_pbo_reads, s_depth_reuses,
                s_depth_bytes / (1024.0 * frames), s_depth_ns / (1e6 * frames));
        s_depth_gpu_packs = s_depth_pbo_reads = s_depth_reuses = 0;
        s_depth_bytes = s_depth_ns = 0;
    }
    if (s_draw_samples) {
        double us = 1e3 * s_draw_samples;
        kfc_frame_log_printf(log, "[KFC-GL-DRAW] samples %u target %.2f state %.2f geometry %.2f"
                        " submit %.2f us/draw\n",
                s_draw_samples, s_target_sample_ns / us, s_state_sample_ns / us,
                s_geometry_sample_ns / us, s_submit_sample_ns / us);
        s_draw_samples = 0;
        s_target_sample_ns = s_state_sample_ns = s_geometry_sample_ns = s_submit_sample_ns = 0;
    }
    if (s_present_wall)
        kfc_frame_log_printf(log, "[KFC-GL-PRESENT] total CPU wall %.3f ms/flip including swap\n",
                            s_present_wall / (1e6 * frames));
    s_present_wall = 0;
    if (s_gpu_samples || s_gpu_skipped || s_gpu_invalid) {
        kfc_frame_log_printf(log, "[KFC-GL-GPU] completed %u skipped %u invalid %u"
                             " scene span %.3f ms mean %.3f max present commands %.3f ms mean"
                             " first depth pack %.3f ms mean (%u samples)\n",
                             s_gpu_samples, s_gpu_skipped, s_gpu_invalid,
                             s_gpu_samples ? s_gpu_scene_ns / (1e6 * s_gpu_samples) : 0.0,
                             s_gpu_scene_max / 1e6,
                             s_gpu_samples ? s_gpu_present_ns / (1e6 * s_gpu_samples) : 0.0,
                             s_gpu_depth_samples ? s_gpu_depth_ns / (1e6 * s_gpu_depth_samples) : 0.0,
                             s_gpu_depth_samples);
        s_gpu_samples = s_gpu_skipped = s_gpu_invalid = s_gpu_depth_samples = 0;
        s_gpu_scene_ns = s_gpu_depth_ns = s_gpu_present_ns = s_gpu_scene_max = 0;
        if (s_gpu_two_packs)
            kfc_frame_log_printf(log,"[KFC-W-PACK] first two depth packs %.3f ms mean per flip (%u samples)"
                                  " extra packs not timed %u\n",
                                  s_gpu_two_packs_ns / (1e6 * s_gpu_two_packs),
                                  s_gpu_two_packs, s_gpu_extra_packs);
        s_gpu_two_packs = s_gpu_extra_packs = 0;
        s_gpu_two_packs_ns = 0;
    }
    if (s_state_checks) {
        kfc_frame_log_printf(log, "[KFC-GL-STATE-REUSE] full %u/%u additional texture %u/%u"
                             " full state and geometry %u\n",
                             s_state_hits, s_state_checks, s_texture_hits, s_texture_checks,
                             s_combined_hits);
        s_state_checks = s_state_hits = s_texture_checks = s_texture_hits = s_combined_hits = 0;
    }
    if (s_geometry_checks || s_geometry_fills || s_geometry_busy) {
        kfc_frame_log_printf(log, "[KFC-GL-GEOMETRY-REUSE] hits %u/%u fills %u changed %u busy %u"
                             " VAO skips %u verified %.2f KiB/flip upload saved %.2f KiB/flip"
                             " verification %.2f us/sample\n",
                             s_geometry_hits, s_geometry_checks, s_geometry_fills, s_geometry_changed,
                             s_geometry_busy, s_geometry_binding_skips,
                             s_geometry_verified / (1024.0 * frames),
                             s_geometry_upload_saved / (1024.0 * frames),
                             s_draw_detail_samples ? s_draw_detail_total.verify_geometry /
                                 (1e3 * s_draw_detail_samples) : 0.0);
        s_geometry_hits = s_geometry_checks = s_geometry_fills = s_geometry_changed = 0;
        s_geometry_busy = s_geometry_binding_skips = 0;
        s_geometry_verified = s_geometry_upload_saved = 0;
    }
    if (s_draw_detail_samples) {
        double us = 1e3 * s_draw_detail_samples;
        kfc_frame_log_printf(log, "[KFC-GL-DRAW-DETAIL] samples %u texture %.2f (verify %.2f ownership %.2f)"
                        " vertex-copy %.2f decoded-pack %.2f index %.2f ring %.2f us/draw"
                        " unused span at least %.1f values/draw\n",
                s_draw_detail_samples, s_draw_detail_total.texture / us,
                s_draw_detail_total.verification / us, s_draw_detail_total.ownership / us,
                s_draw_detail_total.copy / us, s_draw_detail_total.decode / us,
                s_draw_detail_total.index / us, s_draw_detail_total.ring / us,
                (double)s_draw_detail_total.unused_span_values / s_draw_detail_samples);
        s_draw_detail_samples = 0;
        s_draw_detail_total = (GlDrawDetail){0};
    }
    s_surface_allocs = s_surface_reuses = s_attr_slots = s_attr_writes = 0;
    if (s_surf_lookup_hits || s_surf_lookup_misses) {
        kfc_frame_log_printf(log, "[KFC-GL-SURF-LOOKUP] live %u absent %u bucket probes %u\n",
                s_surf_lookup_hits, s_surf_lookup_misses, s_surf_lookup_probes);
        s_surf_lookup_hits = s_surf_lookup_misses = s_surf_lookup_probes = 0;
    }
    s_surface_ns = s_swap_ns = s_surface_import_bytes = s_surface_zero_bytes = 0;
}

void nv2a_gl_report_surface_work(unsigned frames)
{
    nv2a_gl_collect_surface_work(frames, NULL);
}

/* KFC adapter: retain the existing synchronous path; no queue/worker. */
static const Nv2aBackend s_backend_gl = {
    gl_clear, NULL, gl_flip, gl_draw_raw, NV2A_BACKEND_RAW_DIRECT
};
void nv2a_gl_install(void) {
    nv2a_backend_register(&s_backend_gl);
    fprintf(stderr,"[KFC-GL] pinned NFS OpenGL renderer registered; synchronous executor thread\n");
}
void nv2a_gl_set_state(const uint32_t *r) { s_regs=r; }
void nv2a_gl_select_present(uint32_t va,uint32_t w,uint32_t h,uint32_t pitch,uint32_t bpp,int field) {
    if(!ready())return;GlSurf *s=surf_find(va);
    if(s && s->bpp)bpp=s->bpp;
    if(w && h && (!s || s->w<w || s->h<h)) {
        s_alloc_pitch=pitch;s_alloc_bpp=bpp;
        uint32_t tw=s && s->w>w?s->w:w,th=s && s->h>h?s->h:h;
        s=surf_get(va,tw,th,1,1);s->pitch=pitch;s->bpp=bpp;
    }
    if(s){s_last=s;s_drew_any=1;}s_present_w=w;s_present_h=h;s_present_field=field;
}
int nv2a_gl_status(void) { return s_state; }
const char *nv2a_gl_error(void) { return s_error; }
/* Read/write only for explicit guest access and mixed 2D transfers, never
 * on every flip. GL surfaces and guest memory use the same top-first rows. */
int nv2a_gl_sync(uint32_t va, uint32_t pitch, uint32_t bpp, int upload)
{
    GlSurf *s = surf_find(va);
    if (!s || s_state <= 0) return 0;
    if (s->pitch) pitch = s->pitch;
    if (s->bpp) bpp = s->bpp;
    if (s->pw != s->w || s->ph != s->h || (bpp != 2 && bpp != 4)) return 0;
    uint64_t start = hz_now();
    uint8_t *mem = (uint8_t *)xbox_GetMemoryOffset() + va;
    if (bpp == 4 && !(pitch & 3) && pitch / 4 >= s->w) {
        /* Native guest bytes are BGRA. OpenGL can pack or unpack the
         * guest rows directly, including padding between the rows. */
        if (upload) {
            glBindTexture(GL_TEXTURE_2D, s->tex);
            upload_bgra_rect(0, 0, s->w, s->h, pitch, mem);
        } else {
            bind_framebuffer(GL_READ_FRAMEBUFFER, s->fbo);
            glPixelStorei(GL_PACK_ALIGNMENT, 4);
            glPixelStorei(GL_PACK_ROW_LENGTH, (GLint)(pitch / 4));
            glReadPixels(0, 0, (GLsizei)s->w, (GLsizei)s->h, GL_BGRA, GL_UNSIGNED_BYTE, mem);
            glPixelStorei(GL_PACK_ROW_LENGTH, 0);
        }
    } else {
        /* Keep the conversion for RGB565 and unusual 32-bit pitches. */
        uint8_t *rgba = malloc((size_t)s->w * s->h * 4);
        if (!rgba) return 0;
        if (!upload) {
            bind_framebuffer(GL_READ_FRAMEBUFFER, s->fbo);
            glReadPixels(0, 0, (GLsizei)s->w, (GLsizei)s->h, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        }
        for (uint32_t y = 0; y < s->h; y++) {
            for (uint32_t x = 0; x < s->w; x++) {
                uint8_t *p = mem + (size_t)y * pitch + (size_t)x * bpp;
                uint8_t *q = rgba + ((size_t)y * s->w + x) * 4;
                if (upload) {
                    uint32_t c;
                    if (bpp == 4) {
                        memcpy(&c, p, 4);
                    } else {
                        uint16_t v;
                        memcpy(&v, p, 2);
                        c = 0xFF000000u | ((v >> 11) * 255u / 31u << 16) |
                            (((v >> 5) & 63) * 255u / 63u << 8) | ((v & 31) * 255u / 31u);
                    }
                    q[0] = c >> 16; q[1] = c >> 8; q[2] = c; q[3] = c >> 24;
                } else if (bpp == 4) {
                    uint32_t c = ((uint32_t)q[3] << 24) | ((uint32_t)q[0] << 16) |
                                 ((uint32_t)q[1] << 8) | q[2];
                    memcpy(p, &c, 4);
                } else {
                    uint16_t c = (uint16_t)(((uint32_t)q[0] >> 3) << 11 |
                                           ((uint32_t)q[1] >> 2) << 5 | ((uint32_t)q[2] >> 3));
                    memcpy(p, &c, 2);
                }
            }
        }
        if (upload) {
            glBindTexture(GL_TEXTURE_2D, s->tex);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)s->w, (GLsizei)s->h,
                            GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        }
        free(rgba);
    }
    if (upload) {
        tex_bind_forget();
        s->revision = ++s_surface_revision;
        nv2a_rt_own_drawn(&s->ownership, s_frame);
        s_sync_writes++;
    } else {
        uint64_t extent = s->h ? (uint64_t)(s->h - 1) * pitch + (uint64_t)s->w * bpp : 0;
        kfc_gl_note_guest_write(va, extent, KFC_TEX_SURFACE);
        s_sync_reads++;
    }
    nv2a_rt_own_reset(&s->ownership, (const uint8_t *)xbox_GetMemoryOffset(),
                      va, pitch, s->h, s_frame);
    s_sync_bytes += (uint64_t)s->w * s->h * bpp;
    s_sync_ns += hz_now() - start;
    return 1;
}
int nv2a_gl_copy(uint32_t src,uint32_t sx,uint32_t sy,uint32_t dst,uint32_t dx,uint32_t dy,uint32_t w,uint32_t h) {
    GlSurf *a=surf_find(src),*b=surf_find(dst);
    if(!a || !b || a==b || s_state<=0)return 0;
    if(sx+w>a->w || sy+h>a->h || dx+w>b->w || dy+h>b->h)return 0;
    bind_framebuffer(GL_READ_FRAMEBUFFER,a->fbo);bind_framebuffer(GL_DRAW_FRAMEBUFFER,b->fbo);
    glDisable(GL_SCISSOR_TEST);glColorMask(1,1,1,1);
    glBlitFramebuffer((GLint)sx,(GLint)sy,(GLint)(sx+w),(GLint)(sy+h),(GLint)dx,(GLint)dy,(GLint)(dx+w),(GLint)(dy+h),GL_COLOR_BUFFER_BIT,GL_NEAREST);
    b->revision = ++s_surface_revision;
    nv2a_rt_own_drawn(&b->ownership, s_frame);
    state_dirty(STATE_SCISSOR | STATE_COLOR);return 1;
}

void nv2a_gl_release(void)
{
    if (!s_win || !s_ctx || SDL_GL_GetCurrentContext() != s_ctx)
        return;
    if (glFinish)
        glFinish();
    ring_delete_fences();
#ifdef __SWITCH__
    if (s_settings_tex) glDeleteTextures(1, &s_settings_tex);
    if (s_settings_fbo) glDeleteFramebuffers(1, &s_settings_fbo);
    s_settings_tex = s_settings_fbo = 0;
#endif
    geometry_release();
    if (s_pending_recipes)
        prog_cache_flush();
    if (s_recip_pack.program) {
        early_z_clip(0);
        nv2a_zeta_recip_release(&s_recip_pack);
        s_recip_pack = (Nv2aZetaReciprocal){0};
    }
    if (s_gpu_timing_period) {
        for (unsigned i = 0; i < GPU_TIMING_SLOTS; i++)
            glDeleteQueries(GPU_QUERY_COUNT, s_gpu_timing[i].query);
        s_gpu_timing_period = 0;
        s_gpu_timing_current = NULL;
    }
    for (unsigned i = 0; i < GL_VERTEX_SHADER_CACHE_SIZE; i++) {
        if (s_vertex_shaders[i].shader)
            glDeleteShader(s_vertex_shaders[i].shader);
        s_vertex_shaders[i].shader = 0;
        s_vertex_shaders[i].used = 0;
    }
    for (unsigned i = 0; i < GL_FRAGMENT_SHADER_CACHE_SIZE; i++) {
        if (s_fragment_shaders[i].shader)
            glDeleteShader(s_fragment_shaders[i].shader);
        s_fragment_shaders[i].shader = 0;
        s_fragment_shaders[i].used = 0;
    }
    SDL_GL_MakeCurrent(s_win, NULL);
}
