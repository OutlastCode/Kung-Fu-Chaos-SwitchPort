#ifndef NV2A_GL_ZETA_H
#define NV2A_GL_ZETA_H

#include "gl_api.h"

typedef struct {
    GLuint program, far_program, vao, fbo;
} Nv2aZetaPack;

int nv2a_zeta_pack_init(Nv2aZetaPack *pack);
GLuint nv2a_zeta_storage(GLsizei width, GLsizei height);
GLuint nv2a_zeta_stencil_view(GLuint depth);
/* Uses texture units 4 and 5. The caller restores its draw state. */
void nv2a_zeta_pack_draw(const Nv2aZetaPack *pack, GLuint depth, GLuint stencil,
                         GLuint rgba, GLsizei width, GLsizei height);

typedef struct {
    GLuint program, forward, transfer, clear, vao, fbo;
    GLint fast, transfer_fast, transfer_bit, forward_bit, clear_value;
    int fast_decode;
} Nv2aZetaReciprocal;

int nv2a_zeta_recip_init(Nv2aZetaReciprocal *pack, int try_fast);
void nv2a_zeta_recip_release(const Nv2aZetaReciprocal *pack);
GLuint nv2a_zeta_recip_storage(GLsizei width, GLsizei height);
GLuint nv2a_zeta_recip_stencil(GLuint depth);
void nv2a_zeta_recip_pack(const Nv2aZetaReciprocal *pack, GLuint depth, GLuint stencil,
                         GLuint rgba, GLsizei width, GLsizei height);
/* Draw into the current FBO. Source textures must be detached from it.
 * forward copies only stencil, as a full clear supplies the new depth. */
void nv2a_zeta_recip_transfer(const Nv2aZetaReciprocal *pack, GLuint depth, GLuint stencil,
                             GLsizei width, GLsizei height, int stencil_value, int forward);
void nv2a_zeta_recip_draw_clear(const Nv2aZetaReciprocal *pack, uint32_t depth);
double nv2a_zeta_recip_clear(uint32_t depth);

#endif
