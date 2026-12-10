/*
 * nv2a_gl.h -- OpenGL renderer for the NV2A pushbuffer executor.
 *
 * Call nv2a_gl_install() before the title starts rendering, with the
 * executor enabled (RECOMP_PB_EXEC). The window and GL context are created
 * on the executor's thread on first use.
 */
#ifndef NV2A_GL_H
#define NV2A_GL_H

#include <stdint.h>

void nv2a_gl_install(void);

/* Successful guest open, possibly from a guest worker. */
void nv2a_gl_note_file_open(const char *path);

enum KfcTextureWriter { KFC_TEX_FILE, KFC_TEX_SURFACE };
void kfc_gl_note_guest_write(uint32_t va, uint64_t bytes, enum KfcTextureWriter writer);

/* Called by the presenter after each timing window on the GL thread. */
struct KfcFrameLog;
void nv2a_gl_collect_surface_work(unsigned frames, struct KfcFrameLog *log);
void nv2a_gl_report_surface_work(unsigned frames);

#endif
