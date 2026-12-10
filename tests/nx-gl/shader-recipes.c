/* Check recorded NVP4 shader recipes against the draw and prewarm paths.
 * Build with gl_psh.c and supply a privately recorded recipe file as argv[1]. */
#include "../../third_party/xboxrecomp-kfc/src/nv2a_gl/gl_psh.h"
#include <stdio.h>
#include <string.h>

int nv2a_shader_vk;
static char reference[65536], candidate[65536];

static int check(const Nv2aPshKey *raw)
{
    uint32_t r[0x2000 / 4] = {0};
    memcpy(r + 0xAC0 / 4, raw->color_icw, sizeof raw->color_icw);
    memcpy(r + 0x1E40 / 4, raw->color_ocw, sizeof raw->color_ocw);
    memcpy(r + 0x260 / 4, raw->alpha_icw, sizeof raw->alpha_icw);
    memcpy(r + 0xAA0 / 4, raw->alpha_ocw, sizeof raw->alpha_ocw);
    r[0x1E60 / 4] = raw->control;
    r[0x288 / 4] = raw->final0;
    r[0x28C / 4] = raw->final1;
    r[0x1E70 / 4] = raw->shader_program;
    r[0x17F8 / 4] = raw->clip_plane_mode;
    r[0x1E78 / 4] = raw->other_input;
    Nv2aPshKey live, cached = *raw;
    nv2a_gl_psh_key_from_regs(r, &live);
    live.w_depth_max = raw->w_depth_max;
    live.w_offset_scale = raw->w_offset_scale;
    live.w_offset_units = raw->w_offset_units;
    nv2a_gl_psh_canonicalize(&cached);
    if (memcmp(&live, &cached, sizeof live))
        return 0;
    for (int vk = 0; vk < 2; vk++) {
        nv2a_shader_vk = vk;
        for (int alpha = 0; alpha < 2; alpha++) {
            int (*emit)(const Nv2aPshKey *, char *, size_t) =
                alpha ? nv2a_gl_psh : nv2a_gl_psh_no_alpha_test;
            int len = emit(raw, reference, sizeof reference);
            if (len < 0 || len != emit(&live, candidate, sizeof candidate) ||
                memcmp(reference, candidate, (size_t)len))
                return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    FILE *file = fopen(argv[1], "rb");
    if (!file)
        return 2;
    struct { uint32_t header[4]; Nv2aPshKey key; uint32_t program[136][4]; } record;
    unsigned count = 0;
    size_t bytes;
    while ((bytes = fread(&record, 1, sizeof record, file))) {
        if (bytes != sizeof record || record.header[0] != 0x3450564Eu ||
            !check(&record.key)) {
            fprintf(stderr, "Invalid or mismatched recipe %u\n", count);
            fclose(file);
            return 1;
        }
        count++;
    }
    int ok = !ferror(file) && count;
    fclose(file);
    if (ok)
        printf("%u archived keys, %u identical GLSL comparisons\n", count, count * 4);
    return !ok;
}
