#include "gl_zeta.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The viewport and source have the same size. Fetch exact texels and make
 * RGBA from the Xbox word (depth << 8) | stencil, read as A8R8G8B8. */
static const char *const s_vertex =
    "#version 430 core\n"
    "void main() {\n"
    "    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);\n"
    "    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
    "}\n";
static const char *const s_fragment =
    "#version 430 core\n"
    "layout(binding=4) uniform sampler2D z_image;\n"
    "layout(binding=5) uniform usampler2D s_image;\n"
    "uniform bool reciprocal;\n"
    "layout(location=0) out vec4 rgba;\n"
    "void main() {\n"
    "    ivec2 p = ivec2(gl_FragCoord.xy);\n"
    "    float depth = texelFetch(z_image, p, 0).r;\n"
    "    uint z = uint(roundEven(depth * (reciprocal ? 16777214.0 : 16777215.0)));\n"
    "    if (reciprocal && depth == 0.75) z = 0xBFFFFFu;\n"
    "    uint s = texelFetch(s_image, p, 0).r;\n"
    "    rgba = vec4((z >> 8u) & 255u, z & 255u, s, z >> 16u) / 255.0;\n"
    "}\n";

/* Some UNORM samplers multiply by a rounded reciprocal. Their largest
 * two depths both sample as 1.0. The depth test still distinguishes them. */
static const char *const s_far_fragment =
    "#version 430 core\n"
    "out vec4 rgba;\n"
    "void main() { gl_FragDepth = 1.0; rgba = vec4(1.0); }\n";

static GLuint compile_shader(GLenum type, const char *source)
{
    GLuint shader = glCreateShader(type);
    GLint ok = 0;
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        glGetShaderInfoLog(shader, sizeof log, NULL, log);
        fprintf(stderr, "[KFC-GL-ZETA] pack shader failed: %s\n", log);
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

static GLuint link_program(GLuint vertex, const char *source)
{
    GLuint fragment = compile_shader(GL_FRAGMENT_SHADER, source);
    if (!fragment)
        return 0;
    GLuint program = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    glDeleteShader(fragment);
    GLint linked = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked)
        return program;
    char log[1024] = {0};
    glGetProgramInfoLog(program, sizeof log, NULL, log);
    fprintf(stderr, "[KFC-GL-ZETA] pack program failed: %s\n", log);
    glDeleteProgram(program);
    return 0;
}

static int verify_pack(const Nv2aZetaPack *pack, GLuint depth, GLuint stencil, GLuint rgba,
                       const uint32_t *expected, GLsizei count)
{
    uint32_t actual[count];
    nv2a_zeta_pack_draw(pack, depth, stencil, rgba, count, 1);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, pack->fbo);
    glReadPixels(0, 0, count, 1, GL_BGRA, GL_UNSIGNED_BYTE, actual);
    if (glGetError() != GL_NO_ERROR)
        return 0;
    for (GLsizei i = 0; i < count; i++)
        if (actual[i] != expected[i])
            return 0;
    return 1;
}

int nv2a_zeta_pack_init(Nv2aZetaPack *pack)
{
    static const uint32_t expected[] = {
        0x000000A5, 0x0000015A, 0x0000FFFF, 0x00010000, 0x00FFFF80, 0x0100000F,
        0x1234569A, 0x345678DE, 0x7FFFFE31, 0x7FFFFF32, 0x80000033, 0x80000134,
        0x80000235, 0xA0000136, 0xBFFFFE37, 0xBFFFFF38, 0xC0000039, 0xC000013A,
        0xD000013B, 0xFFFFFC3C, 0xFFFFFD3D, 0xFFFFFE3E, 0xFFFFFF3F, 0xFFFFFF40,
    };
    const GLsizei count = sizeof expected / sizeof *expected;
    GLuint vertex = compile_shader(GL_VERTEX_SHADER, s_vertex);
    if (!vertex)
        return 0;
    pack->program = link_program(vertex, s_fragment);
    if (!pack->program) {
        glDeleteShader(vertex);
        return 0;
    }
    glGenVertexArrays(1, &pack->vao);
    glGenFramebuffers(1, &pack->fbo);
    glGetError();
    GLuint depth = nv2a_zeta_storage(count, 1);
    GLuint stencil = depth ? nv2a_zeta_stencil_view(depth) : 0;
    GLuint rgba = 0;
    int exact = 0;
    if (stencil) {
        glBindTexture(GL_TEXTURE_2D, depth);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, count, 1,
                        GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, expected);
        glGenTextures(1, &rgba);
        glBindTexture(GL_TEXTURE_2D, rgba);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, count, 1, 0, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
        exact = verify_pack(pack, depth, stencil, rgba, expected, count);
        if (!exact) {
            pack->far_program = link_program(vertex, s_far_fragment);
            if (pack->far_program) {
                glUseProgram(pack->program);
                glUniform1i(glGetUniformLocation(pack->program, "reciprocal"), 1);
                exact = verify_pack(pack, depth, stencil, rgba, expected, count);
            }
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, pack->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindVertexArray(0);
    glUseProgram(0);
    glActiveTexture(GL_TEXTURE0);
    glDeleteTextures(1, &rgba);
    glDeleteTextures(1, &stencil);
    glDeleteTextures(1, &depth);
    glDeleteShader(vertex);
    if (!exact) {
        fprintf(stderr, "[KFC-GL-ZETA] GPU pack calibration failed; using packed readback\n");
        glDeleteFramebuffers(1, &pack->fbo);
        glDeleteProgram(pack->program);
        if (pack->far_program)
            glDeleteProgram(pack->far_program);
        glDeleteVertexArrays(1, &pack->vao);
        *pack = (Nv2aZetaPack){0};
        return 0;
    }
    fprintf(stderr, "[KFC-GL-ZETA] GPU pack calibration passed (%s)\n",
            pack->far_program ? "reciprocal with far-depth fix" : "one pass");
    return 1;
}

static void nearest(void)
{
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
}

static GLuint storage(GLenum format, GLsizei width, GLsizei height)
{
    GLuint depth;
    glGenTextures(1, &depth);
    glBindTexture(GL_TEXTURE_2D, depth);
    glTexStorage2D(GL_TEXTURE_2D, 1, format, width, height);
    nearest();
    if (glGetError() == GL_NO_ERROR)
        return depth;
    glDeleteTextures(1, &depth);
    return 0;
}

static GLuint stencil_view(GLenum format, GLuint depth)
{
    GLuint stencil;
    glGenTextures(1, &stencil);
    glTextureView(stencil, GL_TEXTURE_2D, depth, format, 0, 1, 0, 1);
    glBindTexture(GL_TEXTURE_2D, stencil);
    glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_STENCIL_TEXTURE_MODE, GL_STENCIL_INDEX);
    nearest();
    if (glGetError() == GL_NO_ERROR)
        return stencil;
    glDeleteTextures(1, &stencil);
    return 0;
}

GLuint nv2a_zeta_storage(GLsizei width, GLsizei height)
{
    return storage(GL_DEPTH24_STENCIL8, width, height);
}

GLuint nv2a_zeta_stencil_view(GLuint depth)
{
    return stencil_view(GL_DEPTH24_STENCIL8, depth);
}

GLuint nv2a_zeta_recip_storage(GLsizei width, GLsizei height)
{
    return storage(GL_DEPTH32F_STENCIL8, width, height);
}

GLuint nv2a_zeta_recip_stencil(GLuint depth)
{
    return stencil_view(GL_DEPTH32F_STENCIL8, depth);
}

void nv2a_zeta_pack_draw(const Nv2aZetaPack *pack, GLuint depth, GLuint stencil,
                         GLuint rgba, GLsizei width, GLsizei height)
{
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, pack->fbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rgba, 0);
    glViewport(0, 0, width, height);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_DITHER);
    glColorMask(1, 1, 1, 1);
    glActiveTexture(GL_TEXTURE0 + 4);
    glBindTexture(GL_TEXTURE_2D, depth);
    glActiveTexture(GL_TEXTURE0 + 5);
    glBindTexture(GL_TEXTURE_2D, stencil);
    glUseProgram(pack->program);
    glBindVertexArray(pack->vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    if (pack->far_program) {
        /* Restore the low depth byte for actual max-depth texels. No
         * sampler in this program can read the attached depth image. */
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                              GL_TEXTURE_2D, depth, 0);
        glUseProgram(pack->far_program);
        glColorMask(0, 1, 0, 0);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_EQUAL);
        glDepthMask(0);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glDepthMask(1);
        glDisable(GL_DEPTH_TEST);
        glColorMask(1, 1, 1, 1);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                              GL_TEXTURE_2D, 0, 0);
    }
    glEnable(GL_DITHER);
}

#define RECIP_INPUTS \
    "#version 430 core\n" \
    "layout(binding=4) uniform sampler2D z_image;\n" \
    "layout(binding=5) uniform usampler2D s_image;\n"
#define RECIP_DECODE \
    "uniform bool fast_decode;\n" \
    "uint unpack_depth(float e) {\n" \
    "    if (e <= 0.0) return 16777215u;\n" \
    "    if (e >= 1.0) return 0u;\n" \
    "    if (fast_decode) {\n" \
    "        const float hi = 1.0 / 16777215.0;\n" \
    "        const float lo = float(1.0lf / 16777215.0lf - double(hi));\n" \
    "        precise float a = e * 1024.0;\n" \
    "        precise float d = a + hi;\n" \
    "        precise float err = (a >= hi ? hi-(d-a) : a-(d-hi)) + lo;\n" \
    "        precise float q = 1.0 / d;\n" \
    "        uint qb = floatBitsToUint(q), db = floatBitsToUint(d);\n" \
    "        uint low = ((qb & 0x7fffffu) | 0x800000u) * ((db & 0x7fffffu) | 0x800000u);\n" \
    "        float unit = uintBitsToFloat(((qb >> 23u) + (db >> 23u) - 173u) << 23u);\n" \
    "        precise float r = float(int(0u-low))*unit - q*err;\n" \
    "        float b = roundEven(q);\n" \
    "        precise float c = fma(q,r,q-b);\n" \
    "        float step = roundEven(c);\n" \
    "        if (abs(abs(c-step)-0.5) >= 0.00001) return uint(b+step);\n" \
    "    }\n" \
    "    return uint(roundEven(1.0lf/(double(e)*1024.0lf + 1.0lf/16777215.0lf)));\n" \
    "}\n"

/* q*d is within a few ulps of one. In units of the exact product of the
 * two significands, one has 32 low bits clear and the entire signed error
 * fits in those low bits. Recover it with a wrapping multiply, even on a
 * driver that lowers explicit fma to two instructions. Keep the correction
 * separate from the large integer quotient until the final rounding. */
static const char s_recip_fragment[] =
    RECIP_INPUTS RECIP_DECODE
    "layout(location=0) out vec4 rgba;\n"
    "void main() {\n"
    "    ivec2 p = ivec2(gl_FragCoord.xy);\n"
    "    uint z = unpack_depth(texelFetch(z_image,p,0).r);\n"
    "    uint s = texelFetch(s_image,p,0).r;\n"
    "    rgba = vec4((z>>8u)&255u,z&255u,s,z>>16u)/255.0;\n"
    "}\n";

static const char s_transfer_fragment[] =
    RECIP_INPUTS RECIP_DECODE
    "uniform int stencil_bit;\n"
    "void main() {\n"
    "    ivec2 p = ivec2(gl_FragCoord.xy);\n"
    "    if (stencil_bit != 0) {\n"
    "        if ((texelFetch(s_image,p,0).r & uint(stencil_bit)) == 0u) discard;\n"
    "        gl_FragDepth = 0.0;\n"
    "    } else {\n"
    "        uint z = unpack_depth(texelFetch(z_image,p,0).r);\n"
    "        gl_FragDepth = float(z) / 16777215.0;\n"
    "    }\n"
    "}\n";

static const char s_stencil_fragment[] =
    RECIP_INPUTS
    "uniform int stencil_bit;\n"
    "void main() {\n"
    "    if ((texelFetch(s_image,ivec2(gl_FragCoord.xy),0).r & uint(stencil_bit)) == 0u) discard;\n"
    "}\n";

static const char s_clear_fragment[] =
    "#version 430 core\n"
    "uniform float depth_value;\n"
    "void main() {gl_FragDepth = depth_value;}\n";

double nv2a_zeta_recip_clear(uint32_t depth)
{
    if (!depth)
        return 1.0;
    return (1.0 / (double)depth - 1.0 / 16777215.0) / 1024.0;
}

void nv2a_zeta_recip_release(const Nv2aZetaReciprocal *pack)
{
    if (pack->program) glDeleteProgram(pack->program);
    if (pack->transfer) glDeleteProgram(pack->transfer);
    if (pack->forward) glDeleteProgram(pack->forward);
    if (pack->clear) glDeleteProgram(pack->clear);
    glDeleteVertexArrays(1, &pack->vao);
    glDeleteFramebuffers(1, &pack->fbo);
}

static void bind_recip_inputs(GLuint vao, GLuint depth, GLuint stencil)
{
    glActiveTexture(GL_TEXTURE0 + 4);
    glBindTexture(GL_TEXTURE_2D, depth);
    glActiveTexture(GL_TEXTURE0 + 5);
    glBindTexture(GL_TEXTURE_2D, stencil);
    glBindVertexArray(vao);
}

void nv2a_zeta_recip_pack(const Nv2aZetaReciprocal *pack, GLuint depth, GLuint stencil,
                         GLuint rgba, GLsizei width, GLsizei height)
{
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, pack->fbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rgba, 0);
    glViewport(0, 0, width, height);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_DITHER);
    glColorMask(1, 1, 1, 1);
    bind_recip_inputs(pack->vao, depth, stencil);
    glUseProgram(pack->program);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glEnable(GL_DITHER);
}

void nv2a_zeta_recip_transfer(const Nv2aZetaReciprocal *pack, GLuint depth, GLuint stencil,
                             GLsizei width, GLsizei height, int stencil_value, int forward)
{
    glViewport(0, 0, width, height);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_CULL_FACE);
    glColorMask(0, 0, 0, 0);
    bind_recip_inputs(pack->vao, depth, stencil);
    GLint bit = forward ? pack->forward_bit : pack->transfer_bit;
    glUseProgram(forward ? pack->forward : pack->transfer);
    if (!forward) {
        glDisable(GL_STENCIL_TEST);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_ALWAYS);
        glDepthMask(1);
        glUniform1i(bit, 0);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, width, height);
    glStencilMask(0xFF);
    glClearStencil(stencil_value < 0 ? 0 : stencil_value);
    glClear(GL_STENCIL_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    if (stencil_value >= 0)
        return;

    glDisable(GL_DEPTH_TEST);
    glDepthMask(0);
    glEnable(GL_STENCIL_TEST);
    glStencilOp(GL_KEEP, GL_KEEP, 0x1E01);
    for (unsigned mask = 1; mask <= 0x80; mask <<= 1) {
        glStencilMask(mask);
        glStencilFunc(GL_ALWAYS, (GLint)mask, 0xFF);
        glUniform1i(bit, (GLint)mask);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
}

/* Driver scissored clears can go through an NDC vertex path that rounds
 * small depth values to zero. A fragment depth write preserves those bits. */
void nv2a_zeta_recip_draw_clear(const Nv2aZetaReciprocal *pack, uint32_t depth)
{
    glDisable(GL_CULL_FACE);
    glDisable(GL_STENCIL_TEST);
    glColorMask(0,0,0,0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glDepthMask(1);
    glUseProgram(pack->clear);
    glUniform1f(pack->clear_value,(GLfloat)nv2a_zeta_recip_clear(depth));
    glBindVertexArray(pack->vao);
    glDrawArrays(GL_TRIANGLES,0,3);
}

int nv2a_zeta_recip_init(Nv2aZetaReciprocal *pack, int try_fast)
{
    GLuint vertex = compile_shader(GL_VERTEX_SHADER, s_vertex);
    if (!vertex)
        return 0;
    pack->program = link_program(vertex, s_recip_fragment);
    pack->transfer = link_program(vertex, s_transfer_fragment);
    pack->forward = link_program(vertex, s_stencil_fragment);
    pack->clear = link_program(vertex, s_clear_fragment);
    glDeleteShader(vertex);
    if (!pack->program || !pack->transfer || !pack->forward || !pack->clear)
        goto fail;
    glGenVertexArrays(1, &pack->vao);
    glGenFramebuffers(1, &pack->fbo);
    pack->fast = glGetUniformLocation(pack->program, "fast_decode");
    pack->transfer_bit = glGetUniformLocation(pack->transfer, "stencil_bit");
    pack->transfer_fast = glGetUniformLocation(pack->transfer, "fast_decode");
    pack->forward_bit = glGetUniformLocation(pack->forward, "stencil_bit");
    pack->clear_value = glGetUniformLocation(pack->clear,"depth_value");

    enum { count = 128 };
    struct { float e; uint32_t stencil; } f[count];
    uint32_t expected[count], actual[count];
    static const uint32_t edge[] = {
        0, 1, 2, 255, 256, 65535, 65536, 200000, 690000, 4195191,
        8388607, 8388608, 12582911, 12582912, 16777213, 16777214, 16777215
    };
    for (unsigned i = 0; i < count; i++) {
        uint32_t z = i < sizeof edge / sizeof *edge ? edge[i] : (i * 0x9E3779u) & 0xFFFFFFu;
        f[i].e = (float)nv2a_zeta_recip_clear(z);
        f[i].stencil = (i * 19u + 7u) & 255u;
        expected[i] = (z << 8) | f[i].stencil;
    }

    glGetError();
    GLuint depth = nv2a_zeta_recip_storage(count, 1);
    GLuint stencil = depth ? nv2a_zeta_recip_stencil(depth) : 0;
    GLuint rgba = 0;
    int passed = 0;
    if (stencil) {
        glBindTexture(GL_TEXTURE_2D, depth);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, count, 1, GL_DEPTH_STENCIL,
                        GL_FLOAT_32_UNSIGNED_INT_24_8_REV, f);
        glGenTextures(1, &rgba);
        glBindTexture(GL_TEXTURE_2D, rgba);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, count, 1, 0, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
        for (int fast = try_fast; fast >= 0; fast--) {
            glUseProgram(pack->program);
            glUniform1i(pack->fast, fast);
            nv2a_zeta_recip_pack(pack, depth, stencil, rgba, count, 1);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, pack->fbo);
            glReadPixels(0, 0, count, 1, GL_BGRA, GL_UNSIGNED_BYTE, actual);
            GLenum error = glGetError();
            if (error == GL_NO_ERROR && !memcmp(expected, actual, sizeof expected)) {
                pack->fast_decode = fast;
                glUseProgram(pack->transfer);
                glUniform1i(pack->transfer_fast, fast);
                passed = 1;
                break;
            }
            for (unsigned i = 0; i < count; i++) {
                if (expected[i] != actual[i]) {
                    fprintf(stderr,"[KFC-W-EARLYZ] %s calibration mismatch: E %g expected %08X got %08X (GL %04X)\n",
                            fast ? "compensated FP32" : "FP64", (double)f[i].e, expected[i], actual[i], error);
                    break;
                }
            }
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, pack->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindVertexArray(0);
    glUseProgram(0);
    glActiveTexture(GL_TEXTURE0);
    glDeleteTextures(1, &rgba);
    glDeleteTextures(1, &stencil);
    glDeleteTextures(1, &depth);
    if (passed)
        return 1;
fail:
    nv2a_zeta_recip_release(pack);
    *pack = (Nv2aZetaReciprocal){0};
    return 0;
}
