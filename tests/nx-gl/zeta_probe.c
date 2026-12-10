/* Exercise the production packer with the game's actual attachment size. */
#include "gl_zeta.h"

#include <SDL.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __SWITCH__
#include <switch.h>
#endif

enum { WIDTH = 640, HEIGHT = 480, PIXELS = WIDTH * HEIGHT, PAIRS = 8 };
static FILE *report;
static int exhaustive, w_depth = 1;
int kfc_w_depth_probe(FILE *log);
static uint32_t input[PIXELS], expected[PIXELS], actual[PIXELS];

typedef struct {
    GLuint depth, stencil, fbo, rgba;
} Target;

static int target_init(Target *target)
{
    target->depth = nv2a_zeta_storage(WIDTH, HEIGHT);
    if (!target->depth)
        return 0;
    target->stencil = nv2a_zeta_stencil_view(target->depth);
    if (!target->stencil)
        return 0;
    glGenFramebuffers(1, &target->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, target->fbo);
    glReadBuffer(GL_NONE);
    glDrawBuffer(GL_NONE);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                          GL_TEXTURE_2D, target->depth, 0);
    glGenTextures(1, &target->rgba);
    glBindTexture(GL_TEXTURE_2D, target->rgba);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, WIDTH, HEIGHT, 0, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
    return glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE &&
           glGetError() == GL_NO_ERROR;
}

static int validate(const Nv2aZetaPack *pack, const Target *target, uint32_t seed)
{
    static const uint32_t boundaries[] = {
        0, 1, 2, 0xFE, 0xFF, 0x100, 0x101, 0xFFFE, 0xFFFF, 0x10000, 0x10001,
        0x7FFFFE, 0x7FFFFF, 0x800000, 0x800001, 0x800002, 0xBFFFFE, 0xBFFFFF,
        0xC00000, 0xC00001, 0xFFFFFC, 0xFFFFFD, 0xFFFFFE, 0xFFFFFF,
    };
    for (uint32_t i = 0; i < PIXELS; i++) {
        uint32_t depth = exhaustive ? ((i + seed) & 0xFFFFFF) : ((i * 0x9E3779u + seed) & 0xFFFFFF);
        if (!exhaustive && i < sizeof boundaries / sizeof *boundaries)
            depth = boundaries[i];
        input[i] = (depth << 8) | ((i ^ (i >> 8) ^ seed) & 255);
    }
    glBindTexture(GL_TEXTURE_2D, target->depth);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, WIDTH, HEIGHT, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, input);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, target->fbo);
    glReadPixels(0, 0, WIDTH, HEIGHT, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, expected);
    nv2a_zeta_pack_draw(pack, target->depth, target->stencil, target->rgba, WIDTH, HEIGHT);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, pack->fbo);
    glReadPixels(0, 0, WIDTH, HEIGHT, GL_BGRA, GL_UNSIGNED_BYTE, actual);
    unsigned different = 0, upload_different = 0;
    for (unsigned i = 0; i < PIXELS; i++) {
        upload_different += expected[i] != input[i];
        if (actual[i] == expected[i])
            continue;
        if (different++ < 4)
            fprintf(report, "Word %u expected %08X, got %08X\n", i, expected[i], actual[i]);
    }
    GLenum error = glGetError();
    fprintf(report, "Exact packed words %u/%u, input mismatches %u, GL error %04X\n",
           PIXELS - different, PIXELS, upload_different, error);
    return !different && !upload_different && error == GL_NO_ERROR;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int benchmark(const Nv2aZetaPack *pack, const Target targets[2], int gpu)
{
    GLuint pbo = 0;
    if (!gpu) {
        glGenBuffers(1, &pbo);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
        glBufferData(GL_PIXEL_PACK_BUFFER, sizeof expected, NULL, GL_STREAM_COPY);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    }
    glFinish();
    double start = now_ms();
    for (unsigned i = 0; i < 2 * PAIRS; i++) {
        const Target *target = &targets[i & 1];
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, target->fbo);
        glEnable(GL_SCISSOR_TEST);
        glScissor(i, i, 1, 1);
        glClearDepth(0.5);
        glClearStencil((GLint)i);
        glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        if (gpu) {
            nv2a_zeta_pack_draw(pack, target->depth, target->stencil, target->rgba, WIDTH, HEIGHT);
        } else {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, target->fbo);
            glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
            glReadPixels(0, 0, WIDTH, HEIGHT, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, NULL);
            glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
            glBindTexture(GL_TEXTURE_2D, target->rgba);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, WIDTH, HEIGHT, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        }
    }
    double submitted = now_ms();
    glFinish();
    double completed = now_ms();
    glDeleteBuffers(1, &pbo);
    GLenum error = glGetError();
    fprintf(report, "%s, %u pairs: submission wall %.3f ms/pair, wall including GPU completion %.3f ms/pair, GL error %04X\n",
           gpu ? "GPU packing" : "0.4.8 PBO reference", PAIRS,
           (submitted - start) / PAIRS, (completed - start) / PAIRS, error);
    return error == GL_NO_ERROR;
}

static int run(SDL_Window **window, SDL_GLContext *context)
{
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        fprintf(report, "SDL video unavailable: %s\n", SDL_GetError());
        return 0;
    }
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    /* Match the game renderer's context request. */
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    *window = SDL_CreateWindow("KFC depth probe", 0, 0, WIDTH, HEIGHT, SDL_WINDOW_OPENGL);
    *context = *window ? SDL_GL_CreateContext(*window) : NULL;
    if (!*context || nv2a_gl_load(SDL_GL_GetProcAddress)) {
        fprintf(report, "OpenGL context or entry points unavailable: %s\n", SDL_GetError());
        return 0;
    }
    fprintf(report, "%s / %s / %s\n", glGetString(GL_VENDOR), glGetString(GL_RENDERER), glGetString(GL_VERSION));
    if (w_depth)
        return kfc_w_depth_probe(report);
    if (!glTexStorage2D || !glTextureView || !glReadBuffer || !glDrawBuffer) {
        fputs("Legacy packed depth functions unavailable\n", report);
        return 0;
    }
    Nv2aZetaPack pack = {0};
    Target targets[2] = {{0}};
    if (!nv2a_zeta_pack_init(&pack) || !target_init(&targets[0]) || !target_init(&targets[1])) {
        fputs("Depth test setup failed\n", report);
        return 0;
    }
    int exact = 1;
    if (exhaustive) {
        for (uint32_t base = 0; base < 0x1000000u && exact; base += PIXELS)
            exact = validate(&pack, &targets[(base / PIXELS) & 1], base);
    } else {
        exact = validate(&pack, &targets[0], 0x42) & validate(&pack, &targets[1], 0xABC123);
    }
    int timing = benchmark(&pack, targets, 1) & benchmark(&pack, targets, 0);
    return exact && timing;
}

#ifdef __SWITCH__
static void log_clocks(void)
{
    fprintf(report, "Applet type %u\n", (unsigned)appletGetAppletType());
    Result result = clkrstInitialize();
    if (R_FAILED(result)) {
        fprintf(report, "Clock service unavailable %08X\n", (unsigned)result);
        return;
    }
    static const PcvModuleId modules[] = {PcvModuleId_CpuBus, PcvModuleId_GPU, PcvModuleId_EMC};
    static const char *const names[] = {"CPU", "GPU", "EMC"};
    for (unsigned i = 0; i < sizeof modules / sizeof *modules; i++) {
        ClkrstSession session;
        result = clkrstOpenSession(&session, modules[i], 3);
        if (R_SUCCEEDED(result)) {
            u32 hz = 0;
            result = clkrstGetClockRate(&session, &hz);
            if (R_SUCCEEDED(result))
                fprintf(report, "%s clock %u Hz\n", names[i], (unsigned)hz);
            clkrstCloseSession(&session);
        }
        if (R_FAILED(result))
            fprintf(report, "%s clock unavailable %08X\n", names[i], (unsigned)result);
    }
    clkrstExit();
}
#endif

int main(int argc, char **argv)
{
    exhaustive = argc > 1 && !strcmp(argv[1], "--exhaustive");
    w_depth = !exhaustive && !(argc > 1 && !strcmp(argv[1], "--legacy"));
    const char *name = w_depth ? "W-depth capability probe" : "Packed depth probe";
#ifdef __SWITCH__
    const char *path = "sdmc:/switch/kungfuchaos/w-depth-probe.log";
    report = fopen(path, "w");
    if (!report)
        path = NULL;
#endif
    if (!report)
        report = stdout;
#ifdef __SWITCH__
    log_clocks();
#endif
    SDL_Window *window = NULL;
    SDL_GLContext context = NULL;
    int passed = run(&window, &context);
    fprintf(report, "%s %s\n", name, passed ? "PASS" : "FAIL");
    fflush(report);

    if (context) {
        fputs("Releasing OpenGL context\n", report);
        fflush(report);
        SDL_GL_DeleteContext(context);
    }
    if (window) {
        fputs("Closing SDL window\n", report);
        fflush(report);
        SDL_DestroyWindow(window);
    }
    fputs("Stopping SDL video\n", report);
    fflush(report);
    SDL_Quit();
    fputs("SDL shutdown complete\n", report);
    fflush(report);
#ifdef __SWITCH__
    if (!consoleInit(NULL)) {
        fputs("Result console unavailable\n", report);
        if (path)
            fclose(report);
        return passed ? 0 : 1;
    }
    fputs("Result console ready\n", report);
    if (path)
        fclose(report);
    printf("%s %s\n%s\nPress + to exit.\n", name, passed ? "PASS" : "FAIL",
           path ? path : "Log could not be opened");
    PadState pad;
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    padInitializeDefault(&pad);
    while (appletMainLoop()) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus)
            break;
        consoleUpdate(NULL);
    }
    consoleExit(NULL);
#endif
    return passed ? 0 : 1;
}
