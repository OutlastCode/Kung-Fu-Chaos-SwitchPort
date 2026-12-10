/* Exercise reciprocal W depth with the Switch driver's actual rasterizer. */
#include "gl_zeta.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define WIDTH 640
#define HEIGHT 480
#define PIXELS (WIDTH * HEIGHT)
#define ZMAX 16777215u
#define DEPTH32F_STENCIL8 0x8CAD
#define FLOAT_32_UNSIGNED_INT_24_8_REV 0x8DAD
#define CLIP_DEPTH_MODE 0x935D
#define NEGATIVE_ONE_TO_ONE 0x935E
#define ZERO_TO_ONE 0x935F
#define LOWER_LEFT 0x8CA1

typedef struct {
    GLuint depth, stencil, color, words, draw_fbo, pack_fbo, vao, draw, pack;
    GLint w_location, negative_location, fp64_location;
} Probe;

static struct { float depth; uint32_t stencil; } upload[PIXELS];
static uint32_t words[PIXELS];

static const char triangle[] =
    "vec2 corners[3] = vec2[3](vec2(-1,-1),vec2(3,-1),vec2(-1,3));\n";

static GLuint make_shader(FILE *log, GLenum kind, const char *const *pieces, GLsizei count)
{
    GLuint shader = glCreateShader(kind);
    glShaderSource(shader, count, pieces, NULL);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok)
        return shader;
    char error[1024] = {0};
    glGetShaderInfoLog(shader, sizeof error, NULL, error);
    fprintf(log, "Shader %04X failed: %s\n", kind, error);
    glDeleteShader(shader);
    return 0;
}

static GLuint make_program(FILE *log, const char *vertex, const char *fragment)
{
    const char *vs[] = {"#version 430 core\n", triangle, vertex};
    const char *fs[] = {"#version 430 core\n", fragment};
    GLuint v = make_shader(log, GL_VERTEX_SHADER, vs, 3);
    GLuint f = make_shader(log, GL_FRAGMENT_SHADER, fs, 2);
    GLuint program = 0;
    if (v && f) {
        program = glCreateProgram();
        glAttachShader(program, v);
        glAttachShader(program, f);
        glLinkProgram(program);
        GLint ok = 0;
        glGetProgramiv(program, GL_LINK_STATUS, &ok);
        if (!ok) {
            char error[1024] = {0};
            glGetProgramInfoLog(program, sizeof error, NULL, error);
            fprintf(log, "Program failed: %s\n", error);
            glDeleteProgram(program);
            program = 0;
        }
    }
    if (v)
        glDeleteShader(v);
    if (f)
        glDeleteShader(f);
    return program;
}

static void nearest(void)
{
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
}

static int init_probe(FILE *log, Probe *p)
{
    p->draw = make_program(log,
        "uniform vec4 vertex_w; uniform int negative;\n"
        "void main() {\n"
        "  float w = vertex_w[gl_VertexID];\n"
        "  float z = negative != 0 ? -0.5*w : fma(-w, 0.0009765625/16777215.0, 0.0009765625);\n"
        "  gl_Position = vec4(corners[gl_VertexID]*w,z,w);\n"
        "}\n",
        "out vec4 color; void main() {color = vec4(1,0,0,1);}\n");
    p->pack = make_program(log,
        "void main() {gl_Position = vec4(corners[gl_VertexID],0,1);}\n",
        "layout(binding=4) uniform sampler2D depth_image;\n"
        "layout(binding=5) uniform usampler2D stencil_image;\n"
        "uniform int fp64; out vec4 color;\n"
        "void main() {\n"
        "  ivec2 p = ivec2(gl_FragCoord.xy);\n"
        "  float e = texelFetch(depth_image,p,0).r;\n"
        "  uint z;\n"
        "  if (e <= 0.0) z = 16777215u;\n"
        "  else if (e >= 1.0) z = 0u;\n"
        "  else if (fp64 != 0) z = uint(roundEven(1.0lf/(double(e)*1024.0lf + 1.0lf/16777215.0lf)));\n"
        "  else z = uint(roundEven(1.0/(e*1024.0 + 1.0/16777215.0)));\n"
        "  uint s = texelFetch(stencil_image,p,0).r;\n"
        "  color = vec4((z>>8u)&255u,z&255u,s,z>>16u)/255.0;\n"
        "}\n");
    if (!p->draw || !p->pack)
        return 0;
    p->w_location = glGetUniformLocation(p->draw, "vertex_w");
    p->negative_location = glGetUniformLocation(p->draw, "negative");
    p->fp64_location = glGetUniformLocation(p->pack, "fp64");
    glGenVertexArrays(1, &p->vao);
    glBindVertexArray(p->vao);

    glGenTextures(1, &p->depth);
    glBindTexture(GL_TEXTURE_2D, p->depth);
    glTexStorage2D(GL_TEXTURE_2D, 1, DEPTH32F_STENCIL8, WIDTH, HEIGHT);
    nearest();
    glGenTextures(1, &p->stencil);
    glTextureView(p->stencil, GL_TEXTURE_2D, p->depth, DEPTH32F_STENCIL8, 0, 1, 0, 1);
    glBindTexture(GL_TEXTURE_2D, p->stencil);
    glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_STENCIL_TEXTURE_MODE, GL_STENCIL_INDEX);
    nearest();
    glGenTextures(1, &p->color);
    glBindTexture(GL_TEXTURE_2D, p->color);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, WIDTH, HEIGHT, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenTextures(1, &p->words);
    glBindTexture(GL_TEXTURE_2D, p->words);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, WIDTH, HEIGHT, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    glGenFramebuffers(1, &p->draw_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, p->draw_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, p->color, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, p->depth, 0);
    GLenum draw_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);

    glGenFramebuffers(1, &p->pack_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, p->pack_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, p->words, 0);
    GLenum pack_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    GLenum error = glGetError();
    fprintf(log, "D32FS8 draw FBO %04X, RGBA8 pack FBO %04X, GL error %04X\n",
            draw_status, pack_status, error);
    return draw_status == GL_FRAMEBUFFER_COMPLETE && pack_status == GL_FRAMEBUFFER_COMPLETE &&
           error == GL_NO_ERROR;
}

static void release_probe(const Probe *p)
{
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindVertexArray(0);
    glUseProgram(0);
    glActiveTexture(GL_TEXTURE0);
    const GLuint textures[] = {p->depth, p->stencil, p->color, p->words};
    const GLuint fbos[] = {p->draw_fbo, p->pack_fbo};
    glDeleteTextures(4, textures);
    glDeleteFramebuffers(2, fbos);
    glDeleteVertexArrays(1, &p->vao);
    if (p->draw)
        glDeleteProgram(p->draw);
    if (p->pack)
        glDeleteProgram(p->pack);
}

static double encode(double w)
{
    return w == 0 ? 1 : (1.0 / w - 1.0 / ZMAX) / 1024.0;
}

static void pack_words(const Probe *p, int fp64)
{
    glBindFramebuffer(GL_FRAMEBUFFER, p->pack_fbo);
    glViewport(0, 0, WIDTH, HEIGHT);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DITHER);
    glActiveTexture(GL_TEXTURE0 + 4);
    glBindTexture(GL_TEXTURE_2D, p->depth);
    glActiveTexture(GL_TEXTURE0 + 5);
    glBindTexture(GL_TEXTURE_2D, p->stencil);
    glUseProgram(p->pack);
    glUniform1i(p->fp64_location, fp64);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

static void read_words(const Probe *p, int fp64)
{
    pack_words(p, fp64);
    glReadPixels(0, 0, WIDTH, HEIGHT, GL_BGRA, GL_UNSIGNED_BYTE, words);
}

static uint32_t test_depth(unsigned i, uint32_t seed)
{
    static const uint32_t edge[] = {
        0, 1, 2, 255, 256, 65535, 65536, 200000, 400000, 690000,
        4195191, 4195193, 8388607, 8388608, 12582911, 12582912, ZMAX-2, ZMAX-1, ZMAX
    };
    return i < sizeof edge / sizeof *edge ? edge[i] : (i * 0x9E3779u + seed) & ZMAX;
}

static unsigned check_upload(FILE *log, const Probe *p, uint32_t seed, int fp64, int *gl_ok,
                             const Nv2aZetaReciprocal *runtime)
{
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, p->depth);
    for (unsigned i = 0; i < PIXELS; i++) {
        upload[i].depth = (float)encode(test_depth(i, seed));
        upload[i].stencil = ((i >> 8) ^ i ^ seed) & 255;
    }
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, WIDTH, HEIGHT, GL_DEPTH_STENCIL,
                    FLOAT_32_UNSIGNED_INT_24_8_REV, upload);
    if (runtime) {
        nv2a_zeta_recip_pack(runtime,p->depth,p->stencil,p->words,WIDTH,HEIGHT);
        glBindFramebuffer(GL_READ_FRAMEBUFFER,runtime->fbo);
        glReadPixels(0,0,WIDTH,HEIGHT,GL_BGRA,GL_UNSIGNED_BYTE,words);
    } else {
        read_words(p, fp64);
    }
    unsigned different = 0;
    for (unsigned i = 0; i < PIXELS; i++) {
        uint32_t expected = (test_depth(i, seed) << 8) | upload[i].stencil;
        if (words[i] != expected && different++ < 3)
            fprintf(log, "  uploaded sample %u expected %08X got %08X\n", i, expected, words[i]);
    }
    GLenum error = glGetError();
    *gl_ok &= error == GL_NO_ERROR;
    fprintf(log, "Uploaded reciprocal values, %s seed %06X: %u/%u exact, GL error %04X\n",
            runtime ? "production calibrated" : fp64 ? "FP64 reference" : "naive FP32",
            seed, PIXELS - different, PIXELS, error);
    return different;
}

static void draw_w(const Probe *p, float a, float b, float c, GLenum cmp, int stencil, int negative)
{
    const GLfloat w[4] = {a, b, c, 0};
    glUseProgram(p->draw);
    glUniform4fv(p->w_location, 1, w);
    glUniform1i(p->negative_location, negative);
    glDepthFunc(cmp);
    glStencilFunc(GL_ALWAYS, stencil, 0xFF);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

static void begin_raster(const Probe *p, uint32_t z, GLint stencil)
{
    glBindFramebuffer(GL_FRAMEBUFFER, p->draw_fbo);
    glViewport(0, 0, WIDTH, HEIGHT);
    glDisable(GL_SCISSOR_TEST);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_STENCIL_TEST);
    glDepthMask(GL_TRUE);
    glStencilMask(0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, 0x1E01); /* REPLACE on depth pass */
    glClearDepth(encode(z));
    glClearStencil(stencil);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
}

static int compare_raster(FILE *log, const Probe *p)
{
    begin_raster(p, 690000, 7);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, WIDTH / 4, HEIGHT);
    draw_w(p, 200000, 200000, 200000, 0x206, 0xB2, 0); /* GEQUAL */
    glScissor(WIDTH / 4, 0, WIDTH / 4, HEIGHT);
    draw_w(p, 200000, 200000, 200000, GL_ALWAYS, 0xE1, 1); /* clipped in zero-to-one */
    glScissor(WIDTH / 2, 0, WIDTH / 4, HEIGHT);
    draw_w(p, 400000, 400000, 400000, 0x204, 0x51, 0); /* GREATER */
    glDisable(GL_SCISSOR_TEST);
    draw_w(p, 1000000, 1000000, 1000000, 0x206, 0xFF, 0);
    read_words(p, 1);
    unsigned wrong_stencil = 0, wrong_depth = 0, max_delta = 0;
    for (unsigned i = 0; i < PIXELS; i++) {
        unsigned band = (i % WIDTH) / (WIDTH / 4);
        uint32_t expected = band == 0 ? 200000 : band == 2 ? 400000 : 690000;
        uint32_t stencil = band == 0 ? 0xB2 : band == 2 ? 0x51 : 7;
        wrong_stencil += (words[i] & 255u) != stencil;
        uint32_t z = words[i] >> 8;
        unsigned delta = z > expected ? z - expected : expected - z;
        wrong_depth += delta != 0;
        if (delta > max_delta)
            max_delta = delta;
    }
    fprintf(log, "Raster compare / negative clip / stencil: %s, depth exact %u/%u, max depth delta %u\n",
            wrong_stencil ? "FAIL" : "PASS", PIXELS - wrong_depth, PIXELS, max_delta);

    begin_raster(p, ZMAX, 0);
    draw_w(p, 200000, 400000, 800000, 0x206, 0xA7, 0);
    read_words(p, 1);
    unsigned rounded_diff = 0, rounded_max = 0, missing = 0;
    for (unsigned i = 0; i < PIXELS; i++) {
        double x = ((i % WIDTH) + 0.5) / (2 * WIDTH);
        double y = ((i / WIDTH) + 0.5) / (2 * HEIGHT);
        uint32_t expected = (uint32_t)nearbyint(1.0 / ((1.0-x-y)/200000 + x/400000 + y/800000));
        uint32_t z = words[i] >> 8;
        unsigned delta = z > expected ? z - expected : expected - z;
        missing += (words[i] & 255u) != 0xA7;
        rounded_diff += delta != 0;
        if (delta > rounded_max)
            rounded_max = delta;
    }
    fprintf(log, "Varying-W triangle vs analytical depth: %u/%u exact, max delta %u, missing pixels %u\n",
            PIXELS - rounded_diff, PIXELS, rounded_max, missing);
    return !wrong_stencil && !missing;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void time_pack(FILE *log, const Probe *p, int fp64, const Nv2aZetaReciprocal *runtime)
{
    enum { repeats = 16 };
    if (runtime)
        nv2a_zeta_recip_pack(runtime,p->depth,p->stencil,p->words,WIDTH,HEIGHT);
    else
        pack_words(p, fp64);
    glFinish();
    double start = now_ms();
    for (unsigned i = 0; i < repeats; i++) {
        if (runtime)
            nv2a_zeta_recip_pack(runtime,p->depth,p->stencil,p->words,WIDTH,HEIGHT);
        else
            pack_words(p, fp64);
    }
    double queued = now_ms();
    glFinish();
    fprintf(log, "%s full pack, %u passes: %.3f ms submit, %.3f ms through completion per pass\n",
            runtime ? "production calibrated" : fp64 ? "FP64 reference" : "naive FP32", repeats,
            (queued - start) / repeats, (now_ms() - start) / repeats);
}

int kfc_w_depth_probe(FILE *log)
{
    GLint major = 0, minor = 0, count = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    int clip_control = major > 4 || (major == 4 && minor >= 5);
    glGetIntegerv(GL_NUM_EXTENSIONS, &count);
    for (int i = 0; !clip_control && i < count; i++) {
        const char *extension = (const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i);
        if (extension && !strcmp(extension, "GL_ARB_clip_control"))
            clip_control = 1;
    }
    fprintf(log, "GL %d.%d, clip control advertised %d, entry point %d\n",
            major, minor, clip_control, glClipControl != NULL);
    fflush(log);
    if (!(major > 4 || (major == 4 && minor >= 3)) ||
        !glTexStorage2D || !glTextureView)
        return 0;

    Nv2aZetaReciprocal runtime = {0};
    int runtime_ok = nv2a_zeta_recip_init(&runtime,1);
    fprintf(log,"Production depth pack calibration: %s\n", !runtime_ok ? "FAIL" :
            runtime.fast_decode ? "compensated FP32" : "FP64");
    Probe p = {0};
    int passed = init_probe(log, &p);
    fflush(log);
    if (passed) {
        int gl_ok = 1;
        unsigned exact_diff = check_upload(log, &p, 0x42, 1, &gl_ok,NULL);
        exact_diff += check_upload(log, &p, 0xABC123, 1, &gl_ok,NULL);
        check_upload(log, &p, 0x42, 0, &gl_ok,NULL);
        if (runtime_ok) {
            exact_diff += check_upload(log,&p,0x42,1,&gl_ok,&runtime);
            exact_diff += check_upload(log,&p,0xABC123,1,&gl_ok,&runtime);
        }
        fflush(log);
        int raster = 0;
        GLint mode = 0, restored = 0;
        if (clip_control && glClipControl) {
            glClipControl(LOWER_LEFT, ZERO_TO_ONE);
            glGetIntegerv(CLIP_DEPTH_MODE, &mode);
            fprintf(log, "Zero-to-one clip mode readback %04X\n", mode);
            fflush(log);
            if (mode == ZERO_TO_ONE)
                raster = compare_raster(log, &p);
            glClipControl(LOWER_LEFT, NEGATIVE_ONE_TO_ONE);
            glGetIntegerv(CLIP_DEPTH_MODE, &restored);
            fprintf(log, "Restored clip mode %04X\n", restored);
        } else {
            fputs("Zero-to-one raster test skipped: clip control unavailable\n", log);
        }
        fflush(log);
        time_pack(log, &p, 0, NULL);
        time_pack(log, &p, 1, NULL);
        if (runtime_ok) time_pack(log, &p, 1, &runtime);
        GLenum error = glGetError();
        fprintf(log, "Final GL error %04X\n", error);
        passed = runtime_ok && mode == ZERO_TO_ONE && restored == NEGATIVE_ONE_TO_ONE &&
                 !exact_diff && raster && gl_ok && error == GL_NO_ERROR;
    }
    release_probe(&p);
    nv2a_zeta_recip_release(&runtime);
    return passed;
}
