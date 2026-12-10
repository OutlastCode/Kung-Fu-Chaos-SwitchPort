/* gl_psh.h -- NV2A register combiners as GLSL (see gl_psh.c). */
#ifndef NV2A_GL_PSH_H
#define NV2A_GL_PSH_H

#include <stddef.h>
#include <stdint.h>

/* Everything that changes the generated code, and nothing that does not
 * (factors, fog colour and the alpha reference are uniforms). Compared with
 * memcmp, so fill every field. */
typedef struct {
    uint32_t color_icw[8], color_ocw[8];
    uint32_t alpha_icw[8], alpha_ocw[8];
    uint32_t control;          /* NV097_SET_COMBINER_CONTROL */
    uint32_t final0, final1;   /* SPECULAR_FOG_CW0 / CW1 */
    uint32_t shader_program;   /* NV097_SET_SHADER_STAGE_PROGRAM */
    uint32_t clip_plane_mode; /* KFC: per-stage/component sign tests. */
    uint32_t other_input;      /* NV097_SET_SHADER_OTHER_STAGE_INPUT */
    uint32_t w_depth_max;      /* Zero for the normal Z path. */
    float w_offset_scale, w_offset_units;
} Nv2aPshKey;

/* The low 24 bits remain the legacy W max so old recipe files keep
 * their binary layout. Experimental recipes use a separate file. */
#define NV2A_PSH_ZMAX_MASK 0xFFFFFFu
#define NV2A_PSH_W_VERTEX (1u << 24)
#define NV2A_PSH_W_RECIPROCAL (1u << 25)
#define NV2A_PSH_Z_RECIPROCAL (1u << 26)
#define NV2A_PSH_NO_ALPHA (1u << 27)
#define NV2A_PSH_EARLY_MASK (NV2A_PSH_W_VERTEX | NV2A_PSH_W_RECIPROCAL | \
                             NV2A_PSH_Z_RECIPROCAL | NV2A_PSH_NO_ALPHA)

/* Nonzero: emit Vulkan GLSL (nv2a_vk) instead of GLSL 3.30 (gl_vsh.c). */
extern int nv2a_shader_vk;

/* Strip registers that the generator cannot read. Old on-disk recipes can
 * contain previous draws' values in disabled combiner stages. */
void nv2a_gl_psh_key_from_regs(const uint32_t *regs, Nv2aPshKey *key);
void nv2a_gl_psh_canonicalize(Nv2aPshKey *key);

/* Fragment shader source for `k`. Returns bytes written, -1 on overflow. */
int nv2a_gl_psh(const Nv2aPshKey *k, char *buf, size_t cap);

/* The same without the alpha test (ALPHA_TEST_ENABLE 0 or ALPHA_FUNC ALWAYS). */
int nv2a_gl_psh_no_alpha_test(const Nv2aPshKey *k, char *buf, size_t cap);

#endif
