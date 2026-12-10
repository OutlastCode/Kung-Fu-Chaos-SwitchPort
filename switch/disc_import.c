/* First-run importer. All writable paths come from trusted retail metadata. */
#include "disc_import.h"
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#ifdef __SWITCH__
#include <switch.h>
#else
#include <CommonCrypto/CommonDigest.h>
typedef CC_SHA256_CTX Sha256Context;
#define sha256ContextCreate(c) CC_SHA256_Init(c)
#define sha256ContextUpdate(c, p, n) CC_SHA256_Update(c, p, (CC_LONG)(n))
#define sha256ContextGetHash(c, p) CC_SHA256_Final(p, c)
#endif

_Static_assert(sizeof(off_t) >= 8, "Disc images require 64-bit file offsets");

typedef struct {
    const char *path;
    uint32_t size;
    const char *hash;
} DiscFile;
static const DiscFile files[] = {
#include "disc_manifest.inc"
};
enum { FILES = sizeof(files) / sizeof(files[0]), SECTOR = 2048, PATH_CAP = 1024 };
typedef struct {
    uint32_t sector, size;
} Extent;
typedef struct {
    FILE *image;
    uint64_t base, length;
    Extent root;
} Disc;

static uint32_t le32(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static bool join(char out[PATH_CAP], const char *dir, const char *name)
{
    int n = snprintf(out, PATH_CAP, "%s/%s", dir, name);
    return n > 0 && n < PATH_CAP;
}

static bool seek_extent(Disc *d, Extent e)
{
    uint64_t pos = d->base + (uint64_t)e.sector * SECTOR;
    return pos <= d->length && e.size <= d->length - pos && fseeko(d->image, pos, SEEK_SET) == 0;
}

static bool open_partition(Disc *d)
{
    static const uint32_t bases[] = {0, 0xfd90, 0x30600, 0xfd90000, 0x18300000};
    unsigned char desc[SECTOR];
    if (fseeko(d->image, 0, SEEK_END))
        return false;
    off_t end = ftello(d->image);
    if (end < 0)
        return false;
    d->length = end;
    for (size_t i = 0; i < sizeof(bases) / sizeof(*bases); ++i) {
        d->base = bases[i];
        if (seek_extent(d, (Extent){32, SECTOR}) && fread(desc, 1, SECTOR, d->image) == SECTOR &&
            !memcmp(desc, "MICROSOFT*XBOX*MEDIA", 20)) {
            d->root = (Extent){le32(desc + 20), le32(desc + 24)};
            return true;
        }
    }
    return false;
}

/* Only follow a component from the known manifest, never an image-supplied path. */
static bool locate(Disc *d, const char *path, Extent *result)
{
    Extent dir = d->root;
    unsigned char sector[SECTOR];
    while (*path) {
        const char *slash = strchr(path, '/');
        size_t len = slash ? (size_t)(slash - path) : strlen(path);
        if (dir.size > 1024 * 1024 || !seek_extent(d, dir))
            return false;
        bool found = false;
        for (uint32_t done = 0; done < dir.size && !found; done += SECTOR) {
            size_t n = dir.size - done;
            if (n > SECTOR)
                n = SECTOR;
            if (fread(sector, 1, n, d->image) != n)
                return false;
            for (size_t i = 0; i + 14 <= n;) {
                const unsigned char *p = sector + i;
                size_t namesize = p[13];
                if (!namesize || le32(p) == UINT32_MAX || i + 14 + namesize > n)
                    break;
                if (namesize == len && !strncasecmp((const char *)p + 14, path, len) &&
                    !!(p[12] & 16) == !!slash) {
                    *result = (Extent){le32(p + 4), le32(p + 8)};
                    found = true;
                    break;
                }
                i += (14 + namesize + 3) & ~(size_t)3;
            }
        }
        if (!found)
            return false;
        if (!slash)
            return seek_extent(d, *result);
        dir = *result;
        path = slash + 1;
    }
    return false;
}

static bool parents(char *path, size_t prefix)
{
    for (char *p = path + prefix + 1; (p = strchr(p, '/')); ++p) {
        *p = 0;
        int rc = mkdir(path, 0777);
        *p = '/';
        if (rc && errno != EEXIST)
            return false;
    }
    return true;
}

static bool transfer(FILE *in, FILE *out, const DiscFile *f, unsigned char *buf,
                     DiscProgress progress, uint64_t done, uint64_t total)
{
    Sha256Context ctx;
    sha256ContextCreate(&ctx);
    for (uint32_t copied = 0; copied < f->size;) {
        size_t n = f->size - copied;
        if (n > 262144)
            n = 262144;
        if (fread(buf, 1, n, in) != n || (out && fwrite(buf, 1, n, out) != n))
            return false;
        sha256ContextUpdate(&ctx, buf, n);
        copied += n;
        if (progress && !progress(done + copied, total))
            return false;
    }
    unsigned char hash[32];
    char hex[65];
    sha256ContextGetHash(&ctx, hash);
    for (unsigned i = 0; i < 32; ++i)
        snprintf(hex + i * 2, 3, "%02x", hash[i]);
    return !strcmp(hex, f->hash);
}

static bool completed(const char *path, const DiscFile *f, unsigned char *buf,
                      DiscProgress progress, uint64_t done, uint64_t total)
{
    struct stat s;
    if (stat(path, &s) || !S_ISREG(s.st_mode) || s.st_size != f->size)
        return false;
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return false;
    bool ok = transfer(fp, NULL, f, buf, progress, done, total);
    fclose(fp);
    return ok;
}

static bool free_space(const char *stage, uint64_t *available)
{
#ifdef __SWITCH__
    (void)stage;
    FsFileSystem *sd = fsdevGetDeviceFileSystem("sdmc");
    s64 bytes = 0;
    if (!sd || R_FAILED(fsFsGetFreeSpace(sd, "/", &bytes)) || bytes < 0)
        return false;
    *available = (uint64_t)bytes;
#else
    struct statvfs fs;
    if (statvfs(stage, &fs))
        return false;
    *available = (uint64_t)fs.f_bavail * (fs.f_frsize ? fs.f_frsize : fs.f_bsize);
#endif
    return true;
}

static bool extract(Disc *d, const char *stage, DiscProgress progress, char error[256])
{
    Extent extents[FILES];
    uint64_t total = 0, done = 0, needed = 0;
    unsigned char *buf = NULL;
    bool ok = false;
    char path[PATH_CAP], part[PATH_CAP];
    if (!join(part, stage, ".partial"))
        return false;
    if (!open_partition(d)) {
        snprintf(error, 256, "Unsupported disc image. Supply an uncompressed Xbox XISO.");
        return false;
    }
    for (unsigned i = 0; i < FILES; ++i) {
        if (!locate(d, files[i].path, &extents[i]) || extents[i].size != files[i].size) {
            snprintf(error, 256, "Unsupported or incomplete disc: %.170s", files[i].path);
            return false;
        }
        total += files[i].size;
    }
    buf = malloc(262144);
    if (!buf)
        return false;
    if (!seek_extent(d, extents[0]) || !transfer(d->image, NULL, &files[0], buf, NULL, 0, total)) {
        snprintf(error, 256, "Wrong default.xbe. Use the supported USA/Asia retail revision.");
        goto finish;
    }
    if (mkdir(stage, 0777) && errno != EEXIST)
        goto finish;
    if (unlink(part) && errno != ENOENT)
        goto finish;
    for (unsigned i = 0; i < FILES; ++i) {
        struct stat s;
        if (!join(path, stage, files[i].path))
            goto finish;
        if (stat(path, &s) || s.st_size != files[i].size)
            needed += files[i].size;
    }
    uint64_t available;
    if (!free_space(stage, &available)) {
        snprintf(error, 256, "Could not read free space on the SD card.");
        goto finish;
    }
    if (available < needed + 4 * 1024 * 1024) {
        snprintf(error, 256,
                 "Check SD space. Import needs about %llu MiB more free while keeping your ISO.",
                 (unsigned long long)((needed + 4 * 1024 * 1024 + 1048575) / 1048576));
        goto finish;
    }
    for (unsigned i = 0; i < FILES; ++i) {
        const DiscFile *f = &files[i];
        if (!join(path, stage, f->path) || !parents(path, strlen(stage)))
            goto finish;
        if (!completed(path, f, buf, progress, done, total)) {
            if (!progress(done, total) || !seek_extent(d, extents[i]))
                goto finish;
            FILE *out = fopen(part, "wb");
            if (!out)
                goto finish;
            bool copied = transfer(d->image, out, f, buf, progress, done, total);
            int closed = fclose(out);
            /* Some FAT drivers refuse to rename over an existing damaged staged file. */
            if (!copied || closed || (unlink(path) && errno != ENOENT) || rename(part, path)) {
                snprintf(error, 256,
                         "Import stopped at %.150s. Check your disc and SD card, then relaunch.",
                         f->path);
                goto finish;
            }
        }
        done += f->size;
    }
    ok = true;
finish:
    free(buf);
    return ok;
}

enum DiscResult kfc_prepare_disc(const char *game, DiscProgress progress, char error[256])
{
    char path[PATH_CAP], installed[PATH_CAP], stage[PATH_CAP], image[PATH_CAP] = "";
    snprintf(error, 256, "Could not prepare the disc. Check the SD card and relaunch.");
    if (!join(path, game, "default.xbe"))
        return DISC_ERROR;
    if (access(path, F_OK) == 0)
        return DISC_EXISTING;
    if (!join(installed, game, "imported") || !join(stage, game, ".kfc-importing") ||
        !join(path, installed, "default.xbe"))
        return DISC_ERROR;
    if (access(path, F_OK) == 0)
        return DISC_IMPORTED;
    DIR *dir = opendir(game);
    if (dir) {
        struct dirent *ent;
        while ((ent = readdir(dir))) {
            if (ent->d_name[0] == '.')
                continue;
            const char *ext = strrchr(ent->d_name, '.');
            if (!ext || (strcasecmp(ext, ".iso") && strcasecmp(ext, ".xiso")))
                continue;
            if (*image || !join(image, game, ent->d_name)) {
                closedir(dir);
                snprintf(error, 256, "Place exactly one Xbox ISO in the game folder.");
                return DISC_ERROR;
            }
        }
        closedir(dir);
    }
    if (!*image) {
        snprintf(error, 256,
                 "Place your Xbox ISO or extracted default.xbe and disc files in "
                 "/switch/kungfuchaos/game/.");
        return DISC_ERROR;
    }
    Disc disc = {.image = fopen(image, "rb")};
    if (!disc.image)
        return DISC_ERROR;
    bool ok = progress(0, 0) && extract(&disc, stage, progress, error);
    fclose(disc.image);
    if (!ok || rename(stage, installed))
        return DISC_ERROR;
    return DISC_IMPORTED;
}
