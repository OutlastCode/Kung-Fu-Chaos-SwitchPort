/* A display-only card drawn on the final host framebuffer. Guest surfaces
 * and their screenshots never contain the settings panel. */
#ifndef KFC_GL_CLOCK_PANEL_H
#define KFC_GL_CLOCK_PANEL_H
enum { CLOCK_PANEL_W = 224, CLOCK_PANEL_H = 64 };

static void clock_panel_text(uint32_t *pixels, unsigned x, unsigned y,
                             const char *text, uint32_t color)
{
    static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    static const uint8_t columns[][5] = {
        {126,17,17,17,126},{127,73,73,73,54},{62,65,65,65,34},{127,65,65,34,28},
        {127,73,73,73,65},{127,9,9,9,1},{62,65,73,73,122},{127,8,8,8,127},
        {65,65,127,65,65},{32,64,65,63,1},{127,8,20,34,65},{127,64,64,64,64},
        {127,2,12,2,127},{127,4,8,16,127},{62,65,65,65,62},{127,9,9,9,6},
        {62,65,81,33,94},{127,9,25,41,70},{70,73,73,73,49},{1,1,127,1,1},
        {63,64,64,64,63},{31,32,64,32,31},{63,64,56,64,63},{99,20,8,20,99},
        {3,4,120,4,3},{97,81,73,69,67},{62,81,73,69,62},{0,66,127,64,0},
        {98,81,73,73,70},{34,65,73,73,54},{24,20,18,127,16},{39,69,69,69,57},
        {60,74,73,73,48},{1,113,9,5,3},{54,73,73,73,54},{6,73,73,41,30}
    };
    for (; *text && x + 5 <= CLOCK_PANEL_W; text++, x += 6) {
        const char *found = strchr(alphabet, *text);
        if (!found) continue;
        const uint8_t *glyph = columns[found - alphabet];
        for (unsigned col = 0; col < 5; col++)
            for (unsigned row = 0; row < 7; row++)
                if (glyph[col] & (1u << row))
                    pixels[(y + row) * CLOCK_PANEL_W + x + col] = color;
    }
}

static void clock_panel_pixels(uint32_t *pixels, unsigned status)
{
    for (unsigned i = 0; i < CLOCK_PANEL_W * CLOCK_PANEL_H; i++)
        pixels[i] = i < CLOCK_PANEL_W * 2 ? 0xFFF6B74B : 0xFF17202A;
    clock_panel_text(pixels, 8, 8, "PORT SETTINGS", 0xFFF6B74B);
    clock_panel_text(pixels, 8, 22, status & (1u << 16) ? "CPU BOOST   ON" : "CPU BOOST   OFF", ~0u);
    char line[40];
    unsigned rate = status & 0xffffu;
    if (!(status & (1u << 17)))
        snprintf(line, sizeof line, "CLOCK SERVICE UNAVAILABLE");
    else if (status & (1u << 18))
        snprintf(line, sizeof line, "CLOCK CHANGE UNCONFIRMED");
    else if (rate)
        snprintf(line, sizeof line, "CPU CLOCK   %u MHZ", rate);
    else
        snprintf(line, sizeof line, "CLOCK READBACK UNAVAILABLE");
    clock_panel_text(pixels, 8, 35, line, ~0u);
    clock_panel_text(pixels, 8, 51, "A  TOGGLE       B  CLOSE", 0xFFB1CBDE);
}
#endif
