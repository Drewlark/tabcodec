/* tabc: the tabcodec C core's command line.
     tabc encode [--model M] [--band 32] [--backend cpu|metal] [--threads N] [--stats DIR] -o OUT.njf FILE...
         prints JSON: names coded, bytes attributed to each, index bytes, files skipped (with the reason);
         --stats DIR: per photo DIR/<name>.bits, the ideal bits of every block per coefficient group (see tc_codec.c)
     tabc decode [--model M] [--backend cpu|metal] [--threads N] (-o DIR | --sha256) CHUNK.njf
         -o: writes each file via a temp name + rename, never overwriting; --sha256: prints "sha256  name" lines
   The default model is ../weights/fastC-int-v1/model.bin next to the executable's directory. */
#include "tc_codec.h"
#include "tc_util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>
#include <sys/stat.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#ifdef TC_METAL
tc_backend *tc_backend_metal(const tc_model *m, char *err, int errlen);
#endif

static void default_model(char *out, size_t n) {
    char exe[PATH_MAX] = "."; uint32_t sz = sizeof exe;
#ifdef __APPLE__
    if (_NSGetExecutablePath(exe, &sz) != 0) strcpy(exe, ".");
#else
    ssize_t l = readlink("/proc/self/exe", exe, sizeof exe - 1); if (l > 0) exe[l] = 0;
#endif
    char *s = strrchr(exe, '/'); if (s) *s = 0;
    snprintf(out, n, "%s/../../weights/fastC-int-v1/model.bin", exe);    /* src/build/tabc -> tools/tabcodec/weights */
}
static void json_esc(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) { if (*s == '"' || *s == '\\') fprintf(f, "\\%c", *s); else if ((unsigned char)*s < 0x20) fprintf(f, "\\u%04x", *s); else fputc(*s, f); }
    fputc('"', f);
}
static int usage(void) { fprintf(stderr, "usage: tabc encode [--model M] [--band B] [--backend cpu|metal] [--threads N] [--groups G] -o OUT.njf FILE...\n"
                                         "       tabc decode [--model M] [--backend cpu|metal] [--threads N] [--groups G] (-o DIR | --sha256) CHUNK.njf\n"); return 2; }

int main(int argc, char **argv) {
    if (argc < 2) return usage();
    const char *cmd = argv[1], *out = NULL, *backend = "cpu", *stats = NULL; char model[PATH_MAX]; default_model(model, sizeof model);
    int band = 32, sha = 0, i = 2, groups = 0;
    for (; i < argc && argv[i][0] == '-'; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) snprintf(model, sizeof model, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--band") && i + 1 < argc) band = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) tc_set_nthreads(atoi(argv[++i]));
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--sha256")) sha = 1;
        else if (!strcmp(argv[i], "--stats") && i + 1 < argc) stats = argv[++i];
        else if (!strcmp(argv[i], "--groups") && i + 1 < argc) groups = atoi(argv[++i]);
        else return usage();
    }
    tc_model m; char err[256];
    if (tc_model_load(&m, model, err, sizeof err)) { fprintf(stderr, "tabc: %s\n", err); return 1; }
    int metal = !strcmp(backend, "metal");
    if (!metal && strcmp(backend, "cpu")) return usage();
    if (groups <= 0) groups = metal ? 4 : 1;                     /* photo groups pipelined (CPU work overlaps the GPU) */
    if (groups > 16) groups = 16;
    tc_backend *bes[16] = {0}, *be = NULL;
    for (int g = 0; g < groups; g++) {
        if (!metal) bes[g] = tc_backend_cpu(&m);
        else {
#ifdef TC_METAL
            bes[g] = tc_backend_metal(&m, err, sizeof err); if (!bes[g]) { fprintf(stderr, "tabc: metal: %s\n", err); return 1; }
#else
            fprintf(stderr, "tabc: built without Metal\n"); return 1;
#endif
        }
    }
    be = bes[0];
    int rc = 0;
    if (!strcmp(cmd, "encode")) {
        if (!out || i >= argc) return usage();
        uint8_t *blob; int64_t bl; tc_encstats st;
        rc = tc_encode_chunk_stats(bes, groups, band, argc - i, (const char *const *)(argv + i), &blob, &bl, &st, stats);
        if (rc) { fprintf(stderr, "tabc: encode failed (%d)\n", rc); return 1; }
        char tmp[PATH_MAX]; snprintf(tmp, sizeof tmp, "%s.part", out);
        FILE *f = fopen(tmp, "wb"); if (!f || fwrite(blob, 1, bl, f) != (size_t)bl) { fprintf(stderr, "tabc: cannot write %s\n", tmp); return 1; }
        fclose(f); rename(tmp, out);
        printf("{\"bytes\": %lld, \"index_bytes\": %lld, \"names\": [", (long long)bl, (long long)st.index_bytes);
        for (int k = 0; k < st.nfiles; k++) { if (k) printf(", "); json_esc(stdout, st.names[k]); }
        printf("], \"attributed\": [");
        for (int k = 0; k < st.nfiles; k++) printf("%s%lld", k ? ", " : "", (long long)st.attributed[k]);
        printf("], \"skipped\": [");
        for (int k = 0; k < st.nskipped; k++) { printf("%s{\"name\": ", k ? ", " : ""); json_esc(stdout, st.skipped[k]); printf(", \"why\": "); json_esc(stdout, st.why[k]); printf("}"); }
        printf("]}\n");
        free(blob); tc_encstats_free(&st);
    } else if (!strcmp(cmd, "decode")) {
        if ((!out && !sha) || i != argc - 1) return usage();
        FILE *f = fopen(argv[i], "rb"); if (!f) { fprintf(stderr, "tabc: cannot open %s\n", argv[i]); return 1; }
        fseek(f, 0, SEEK_END); int64_t bl = ftell(f); fseek(f, 0, SEEK_SET); uint8_t *blob = (uint8_t *)malloc(bl);
        if (fread(blob, 1, bl, f) != (size_t)bl) { fprintf(stderr, "tabc: short read\n"); return 1; }
        fclose(f);
        tc_decoded d; rc = tc_decode_chunk_groups(bes, groups, blob, bl, &d); free(blob);
        if (rc == -9) { fprintf(stderr, "tabc: the chunk's decode order (\"order\" in its index) needs a %s model\n", m.checker ? "row-parallel" : "checkerboard"); return 1; }
        if (rc == -7) { fprintf(stderr, "tabc: chunk written by a newer tabcodec\n"); return 1; }
        if (rc) { fprintf(stderr, "tabc: decode failed (%d)\n", rc); return 1; }
        for (int k = 0; k < d.nfiles; k++) {
            if (sha) { uint8_t h[32]; tc_sha256(d.data[k], d.len[k], h); for (int q = 0; q < 32; q++) printf("%02x", h[q]); printf("  %s\n", d.names[k]); }
            if (out) {
                if (strchr(d.names[k], '/') || !strcmp(d.names[k], "..")) { fprintf(stderr, "tabc: unsafe name %s\n", d.names[k]); rc = 1; continue; }
                char dst[PATH_MAX], tmp[PATH_MAX]; struct stat sb;
                snprintf(dst, sizeof dst, "%s/%s", out, d.names[k]); snprintf(tmp, sizeof tmp, "%s/.%s.part", out, d.names[k]);
                if (stat(dst, &sb) == 0) { fprintf(stderr, "tabc: refusing to overwrite %s\n", dst); rc = 1; continue; }
                FILE *g = fopen(tmp, "wb"); if (!g || fwrite(d.data[k], 1, d.len[k], g) != (size_t)d.len[k]) { fprintf(stderr, "tabc: cannot write %s\n", tmp); rc = 1; if (g) fclose(g); continue; }
                fclose(g); rename(tmp, dst);
            }
        }
        tc_decoded_free(&d);
    } else return usage();
    for (int g = 0; g < groups; g++) tc_backend_free(bes[g]);
    (void)be; tc_model_free(&m);
    return rc;
}
