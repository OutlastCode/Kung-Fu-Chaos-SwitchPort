#include "disc_import.h"
#include <stdio.h>
#include <stdlib.h>
static bool progress(uint64_t done, uint64_t total)
{
    (void)total;
    const char *stop = getenv("KFC_TEST_STOP_AT");
    return !stop || done < strtoull(stop, NULL, 10);
}
int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    char error[256];
    enum DiscResult r = kfc_prepare_disc(argv[1], progress, error);
    if (!r)
        fprintf(stderr, "%s\n", error);
    else
        puts(r == DISC_IMPORTED ? "imported" : "existing");
    return r ? 0 : 1;
}
