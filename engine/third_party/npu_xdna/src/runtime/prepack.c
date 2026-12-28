/* Phase 3.2: GGUF -> NPU int8 weight prepack tool (format: design doc §6). */
#include "prepack.h"
#include "gguf_reader.h"

/* Bit-exact IQ quant tables from llama.cpp. Header-only; no ggml link needed. */
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "third_party/llama.cpp/ggml/src/ggml-common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <inttypes.h>

#ifdef _WIN32
#include <windows.h> /* LoadLibraryA / GetProcAddress (selftest) */
#include <io.h>      /* _fseeki64 / _ftelli64: models exceed 2 GB */
#include <direct.h>  /* _mkdir */
#define pp_fseek _fseeki64
#define pp_mkdir(p) _mkdir(p)
#else
#include <sys/stat.h>
#define pp_fseek fseeko
#define pp_mkdir(p) mkdir(p, 0755)
#endif

/* ggml type ids we prepack (ggml.h) */
#define PP_TYPE_Q4_K   12u
#define PP_TYPE_Q6_K   14u
#define PP_TYPE_IQ3_XXS 18u
#define PP_TYPE_IQ3_S  21u
#define PP_TYPE_IQ4_XS 23u
#define PP_QK_K 256
#define PP_BLOCK_Q4_K_BYTES   144u /* d(2)+dmin(2)+scales[12]+qs[128] */
#define PP_BLOCK_Q6_K_BYTES   210u /* ql[128]+qh[64]+scales[16]+d(2) */
#define PP_BLOCK_IQ3_XXS_BYTES  98u /* d(2)+qs[64]+scales_and_signs[32] */
#define PP_BLOCK_IQ3_S_BYTES   110u /* d(2)+qs[128]+qh[8]+signs[32]+scales[4] */
#define PP_BLOCK_IQ4_XS_BYTES  136u /* d(2)+scales_h(2)+scales_l[4]+qs[128] */

/* ------------------------------------------------------------------ */
/* fp16 <-> fp32 bit helpers (MSVC has no __builtin_clz etc.)         */
/* ------------------------------------------------------------------ */

static float pp_fp32_from_bits(uint32_t b) {
    union { float f; uint32_t u; } v;
    v.u = b;
    return v.f;
}

static uint32_t pp_fp32_to_bits(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}

/* Bit-exact port of ggml_compute_fp16_to_fp32 (ggml-impl.h). */
static float pp_fp16_to_fp32(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;

    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float exp_scale = pp_fp32_from_bits(UINT32_C(0x7800000)); /* 0x1.0p-112f */
    const float normalized_value = pp_fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;

    const uint32_t magic_mask = UINT32_C(126) << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = pp_fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;

    const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    const uint32_t result = sign |
        (two_w < denormalized_cutoff ? pp_fp32_to_bits(denormalized_value) : pp_fp32_to_bits(normalized_value));
    return pp_fp32_from_bits(result);
}

/* ------------------------------------------------------------------ */
/* Dequantization ports of ggml-quants.c (bit-exact, see selftest)    */
/* ------------------------------------------------------------------ */

static void pp_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

/* One Q4_K block -> 256 floats. blk: PP_BLOCK_Q4_K_BYTES raw bytes. */
static void pp_dequant_row_q4_K(const uint8_t *blk, float *y) {
    uint16_t d_h, dmin_h;
    memcpy(&d_h, blk + 0, 2);
    memcpy(&dmin_h, blk + 2, 2);
    const float d   = pp_fp16_to_fp32(d_h);
    const float min = pp_fp16_to_fp32(dmin_h);

    const uint8_t *scales = blk + 4;
    const uint8_t *q = blk + 16;

    int is = 0;
    for (int j = 0; j < PP_QK_K; j += 64) {
        uint8_t sc, m;
        pp_get_scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * sc; const float m1 = min * m;
        pp_get_scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * sc; const float m2 = min * m;
        for (int l = 0; l < 32; ++l) y[l +  0] = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) y[l + 32] = d2 * (q[l] >> 4) - m2;
        q += 32; is += 2;
        y += 64;
    }
}

/* One Q6_K block -> 256 floats. blk: PP_BLOCK_Q6_K_BYTES raw bytes. */
static void pp_dequant_row_q6_K(const uint8_t *blk, float *y) {
    uint16_t d_h;
    memcpy(&d_h, blk + 208, 2);
    const float d = pp_fp16_to_fp32(d_h);

    const uint8_t *ql = blk + 0;
    const uint8_t *qh = blk + 128;
    const int8_t  *sc = (const int8_t *)(blk + 192);

    for (int n = 0; n < PP_QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l +  0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l +  0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

/* One IQ3_XXS block -> 256 floats (port of ggml-quants.c). */
static void pp_dequant_row_iq3_xxs(const uint8_t *blk, float *y) {
    const block_iq3_xxs *x = (const block_iq3_xxs *)blk;
    const float d = pp_fp16_to_fp32(x->d);
    const uint8_t *qs = x->qs;
    const uint8_t *ss = x->qs + QK_K / 4;
    uint32_t aux;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        memcpy(&aux, ss + 4 * ib, sizeof(aux));
        const float db = d * (0.5f + (aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t sign = ksigns_iq2xs[(aux >> (7 * l)) & 127];
            const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * g1[j] * (sign & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db * g2[j] * (sign & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

/* One IQ3_S block -> 256 floats (port of ggml-quants.c). */
static void pp_dequant_row_iq3_s(const uint8_t *blk, float *y) {
    const block_iq3_s *x = (const block_iq3_s *)blk;
    const float d = pp_fp16_to_fp32(x->d);
    const uint8_t *qs = x->qs;
    const uint8_t *qh = x->qh;
    const uint8_t *signs = x->signs;

    for (int ib = 0; ib < QK_K / 32; ib += 2) {
        const float db1 = d * (1 + 2 * (x->scales[ib / 2] & 0xf));
        const float db2 = d * (1 + 2 * (x->scales[ib / 2] >> 4));
        for (int l = 0; l < 4; ++l) {
            const uint8_t *g1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[0] << (8 - 2*l)) & 256)));
            const uint8_t *g2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[0] << (7 - 2*l)) & 256)));
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db1 * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db1 * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8; signs += 4;
        for (int l = 0; l < 4; ++l) {
            const uint8_t *g1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[1] << (8 - 2*l)) & 256)));
            const uint8_t *g2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[1] << (7 - 2*l)) & 256)));
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db2 * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db2 * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qh += 2; qs += 8; signs += 4;
    }
}

/* One IQ4_XS block -> 256 floats (port of ggml-quants.c). */
static void pp_dequant_row_iq4_xs(const uint8_t *blk, float *y) {
    const block_iq4_xs *x = (const block_iq4_xs *)blk;
    const uint8_t *qs = x->qs;
    const float d = pp_fp16_to_fp32(x->d);
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const int ls = ((x->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
                     | (((x->scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
        }
        y += 32; qs += 16;
    }
}

static size_t pp_block_bytes(uint32_t type) {
    switch (type) {
        case PP_TYPE_Q4_K:    return PP_BLOCK_Q4_K_BYTES;
        case PP_TYPE_Q6_K:    return PP_BLOCK_Q6_K_BYTES;
        case PP_TYPE_IQ3_XXS: return PP_BLOCK_IQ3_XXS_BYTES;
        case PP_TYPE_IQ3_S:   return PP_BLOCK_IQ3_S_BYTES;
        case PP_TYPE_IQ4_XS:  return PP_BLOCK_IQ4_XS_BYTES;
        default: return 0;
    }
}

static void pp_dequant_block(uint32_t type, const uint8_t *blk, float *y) {
    switch (type) {
        case PP_TYPE_Q4_K:    pp_dequant_row_q4_K(blk, y); break;
        case PP_TYPE_Q6_K:    pp_dequant_row_q6_K(blk, y); break;
        case PP_TYPE_IQ3_XXS: pp_dequant_row_iq3_xxs(blk, y); break;
        case PP_TYPE_IQ3_S:   pp_dequant_row_iq3_s(blk, y); break;
        case PP_TYPE_IQ4_XS:  pp_dequant_row_iq4_xs(blk, y); break;
        default: break;
    }
}

/* ------------------------------------------------------------------ */
/* Optional selftest reference: prebuilt ggml.dll dequantizers        */
/* ------------------------------------------------------------------ */

typedef struct {
    void *dlls[4];          /* loaded handles (never freed; process-lifetime) */
    int n_dlls;
    void (*q4_K)(const void *blocks, float *y, int64_t k);
    void (*q6_K)(const void *blocks, float *y, int64_t k);
    void (*iq3_xxs)(const void *blocks, float *y, int64_t k);
    void (*iq3_s)(const void *blocks, float *y, int64_t k);
    void (*iq4_xs)(const void *blocks, float *y, int64_t k);
} pp_ref_t;

#ifdef _WIN32
/* Try to resolve both dequantizers from one DLL. */
static int pp_try_dll(HMODULE dll, pp_ref_t *ref) {
    void *q4 = (void *)GetProcAddress(dll, "dequantize_row_q4_K");
    void *q6 = (void *)GetProcAddress(dll, "dequantize_row_q6_K");
    if (!q4 || !q6) return -1;
    ref->dlls[ref->n_dlls++] = dll;
    ref->q4_K = (void (*)(const void *, float *, int64_t))q4;
    ref->q6_K = (void (*)(const void *, float *, int64_t))q6;
    /* IQ dequantizers live in ggml-base.dll on recent builds. Optional: older
     * DLLs still work for Q4_K/Q6_K selftests. */
    ref->iq3_xxs = (void (*)(const void *, float *, int64_t))
        GetProcAddress(dll, "dequantize_row_iq3_xxs");
    ref->iq3_s = (void (*)(const void *, float *, int64_t))
        GetProcAddress(dll, "dequantize_row_iq3_s");
    ref->iq4_xs = (void (*)(const void *, float *, int64_t))
        GetProcAddress(dll, "dequantize_row_iq4_xs");
    return 0;
}

static int pp_load_ggml(const char *path, pp_ref_t *ref) {
    /* Split into directory + file name. Dependencies of an absolute-path
     * LoadLibrary are NOT searched in the DLL's own directory, so register it
     * via SetDllDirectory (ggml.dll needs ggml-base/ggml-cpu siblings). */
    char dir[1024];
    const char *slash = NULL;
    for (const char *p = path; *p; ++p) {
        if (*p == '\\' || *p == '/') slash = p;
    }
    if (slash && (size_t)(slash - path) < sizeof(dir)) {
        memcpy(dir, path, (size_t)(slash - path));
        dir[slash - path] = '\0';
        SetDllDirectoryA(dir);
    } else {
        dir[0] = '\0';
    }

    /* The dequantizers live in ggml.dll on some builds and in the sibling
     * ggml-base.dll on newer ones — try the requested DLL, then siblings. */
    char sib_base[1152], sib_ggml[1152];
    const char *cands[3];
    cands[0] = path;
    if (dir[0]) {
        snprintf(sib_base, sizeof(sib_base), "%s\\ggml-base.dll", dir);
        snprintf(sib_ggml, sizeof(sib_ggml), "%s\\ggml.dll", dir);
        cands[1] = sib_base;
        cands[2] = sib_ggml;
    } else {
        cands[1] = "ggml-base.dll";
        cands[2] = "ggml.dll";
    }

    for (int i = 0; i < 3 && ref->q4_K == NULL; ++i) {
        HMODULE dll = LoadLibraryA(cands[i]);
        if (!dll) {
            fprintf(stderr, "prepack: LoadLibraryA(%s) failed (err=%lu)\n", cands[i], GetLastError());
            continue;
        }
        if (pp_try_dll(dll, ref) == 0) return 0;
    }
    fprintf(stderr,
            "prepack: no ggml DLL provides dequantize_row_q4_K/q6_K exports\n"
            "         (tried %s and siblings in its directory)\n", path);
    return -1;
}
#else
static int pp_load_ggml(const char *path, pp_ref_t *ref) {
    (void)path; (void)ref;
    fprintf(stderr, "prepack: selftest requires ggml.dll (Windows)\n");
    return -1;
}
#endif

/* ------------------------------------------------------------------ */
/* Per-tensor prepack                                                 */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t blocks_compared;   /* selftest: blocks checked vs ggml.dll */
    uint64_t blocks_mismatch;   /* selftest: bit-exactness failures      */
    double   max_abs_diff;      /* selftest: worst |ours - ref|          */
    double   sum_e2;            /* int8 requant error: sum (w - s*q)^2   */
    double   sum_w2;            /* int8 requant error: sum w^2           */
} pp_stats_t;

typedef void (*pp_ref_fn)(const void *blocks, float *y, int64_t k);

/* Reference dequantizer for a ggml type id, or NULL (selftest off / DLL too old). */
static pp_ref_fn pp_ref_for(const pp_ref_t *ref, uint32_t type) {
    if (!ref) return NULL;
    switch (type) {
        case PP_TYPE_Q4_K:    return ref->q4_K;
        case PP_TYPE_Q6_K:    return ref->q6_K;
        case PP_TYPE_IQ3_XXS: return ref->iq3_xxs;
        case PP_TYPE_IQ3_S:   return ref->iq3_s;
        case PP_TYPE_IQ4_XS:  return ref->iq4_xs;
        default:              return NULL;
    }
}

/* Optional v2 output sink (P3b): when set, int8/fp32 data is written into the
 * caller's shared .bin/.scale handles at the given element offsets instead of
 * per-matrix files, and no .meta is emitted (the caller writes one for the
 * whole [E][N][K] block). */
typedef struct {
    FILE   *fb;         /* open <name>.bin  (v2 shared)          */
    size_t  bin_off;    /* int8 write offset within fb           */
    FILE   *fs;         /* open <name>.scale (v2 shared)         */
    size_t  scale_off;  /* fp32 write offset within fs           */
} pp_sink_t;

/* Read one output channel's K source blocks (file order is [N][kblocks], so
 * channel n is contiguous at data_off + n*kblocks*bsz) into `row` and return
 * max|w|. Shared by the offline file emitter and the on-the-fly memory path
 * so both produce bit-identical payloads. */
static int pp_read_channel_row(FILE *f, uint64_t K, uint32_t type, long long data_off,
                               uint64_t n, float *row, uint8_t *blk,
                               pp_ref_fn ref_fn, pp_stats_t *st, float *cmax_out) {
    const size_t bsz = pp_block_bytes(type);
    const uint64_t kblocks = K / PP_QK_K;
    const long long off = data_off + (long long)n * (long long)kblocks * (long long)bsz;
    if (pp_fseek(f, off, SEEK_SET) != 0) return -1;
    float cmax = 0.0f;
    float rbuf[PP_QK_K];
    for (uint64_t kb = 0; kb < kblocks; kb++) {
        if (fread(blk, 1, bsz, f) != bsz) return -1;
        float *dst = row + (size_t)kb * PP_QK_K;
        pp_dequant_block(type, blk, dst);
        if (ref_fn) {
            ref_fn(blk, rbuf, PP_QK_K);
            st->blocks_compared++;
            for (int j = 0; j < PP_QK_K; j++) {
                if (memcmp(&dst[j], &rbuf[j], sizeof(float)) != 0) {
                    st->blocks_mismatch++;
                    double ad = fabs((double)dst[j] - (double)rbuf[j]);
                    if (ad > st->max_abs_diff) st->max_abs_diff = ad;
                }
            }
        }
        for (int j = 0; j < PP_QK_K; j++) {
            const float a = fabsf(dst[j]);
            if (a > cmax) cmax = a;
            st->sum_w2 += (double)dst[j] * (double)dst[j];
        }
    }
    *cmax_out = cmax;
    return 0;
}

/* Symmetric int8 quantize one channel: s = max|w|/127, q in [-127,127]. */
static int pp_int8_channel(FILE *f, uint64_t K, uint32_t type, long long data_off,
                           uint64_t n, float *row, uint8_t *blk, pp_ref_fn ref_fn,
                           pp_stats_t *st, float *scale_out, int8_t *out_row) {
    float cmax = 0.0f;
    if (pp_read_channel_row(f, K, type, data_off, n, row, blk, ref_fn, st, &cmax) != 0)
        return -1;
    const float s = cmax > 0.0f ? cmax / 127.0f : 0.0f;
    *scale_out = s;
    if (s > 0.0f) {
        for (uint64_t k = 0; k < K; k++) {
            long q = lrintf(row[k] / s);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out_row[k] = (int8_t)q;
            const double e = (double)row[k] - (double)s * (double)q;
            st->sum_e2 += e * e;
        }
    } else {
        memset(out_row, 0, (size_t)K);
    }
    return 0;
}

/* Prepack one [K,N] matrix of quant type `type` (256-element blocks along K)
 * from file offset data_off into <out_name>.bin/.scale/.meta in out_dir.
 * With v2 != NULL the payload goes to the shared sink instead (see above). */
static int prepack_matrix_impl(FILE *f, const char *out_dir, const char *out_name,
                               uint64_t K, uint64_t N, uint32_t type, long long data_off,
                               pp_ref_t *ref, pp_stats_t *st, const pp_sink_t *v2) {
    const size_t bsz = pp_block_bytes(type);
    if (!bsz) return -1;

    float *scale = (float *)calloc((size_t)N, sizeof(float));
    float *row   = (float *)malloc((size_t)K * sizeof(float));
    int8_t *qbuf = (int8_t *)malloc((size_t)K);
    if (!scale || !row || !qbuf) {
        free(scale); free(row); free(qbuf);
        return -1;
    }

    union { uint64_t align; uint8_t b[PP_BLOCK_Q6_K_BYTES]; } blk_u;
    uint8_t *blk = blk_u.b;
    char path[1024];
    const pp_ref_fn ref_fn = pp_ref_for(ref, type);

    FILE *fb = NULL;
    if (v2) {
        fb = v2->fb; /* shared [E][N][K] block; caller owns the handle */
    } else {
        snprintf(path, sizeof(path), "%s/%s.bin", out_dir, out_name);
        fb = fopen(path, "wb");
        if (!fb) {
            fprintf(stderr, "prepack: cannot write %s\n", path);
            free(scale); free(row); free(qbuf);
            return -1;
        }
    }
    if (v2 && pp_fseek(fb, (long long)v2->bin_off, SEEK_SET) != 0) {
        fprintf(stderr, "prepack: seek failed in shared .bin\n");
        free(scale); free(row); free(qbuf);
        return -1;
    }

    for (uint64_t n = 0; n < N; n++) {
        if (pp_int8_channel(f, K, type, data_off, n, row, blk, ref_fn, st,
                            &scale[n], qbuf) != 0) {
            if (!v2) fclose(fb);
            free(scale); free(row); free(qbuf);
            return -1;
        }
        if (fwrite(qbuf, 1, (size_t)K, fb) != (size_t)K) {
            if (!v2) fclose(fb);
            free(scale); free(row); free(qbuf);
            return -1;
        }
    }
    if (!v2) fclose(fb);

    /* ---- scales: fp32 per output channel (native little-endian) ---- */
    FILE *fs = NULL;
    if (v2) {
        fs = v2->fs;
    } else {
        snprintf(path, sizeof(path), "%s/%s.scale", out_dir, out_name);
        fs = fopen(path, "wb");
        if (!fs) {
            fprintf(stderr, "prepack: cannot write %s\n", path);
            free(scale); free(row); free(qbuf);
            return -1;
        }
    }
    if (v2 && pp_fseek(fs, (long long)v2->scale_off * (long long)sizeof(float), SEEK_SET) != 0) {
        fprintf(stderr, "prepack: seek failed in shared .scale\n");
        free(scale); free(row); free(qbuf);
        return -1;
    }
    if (fwrite(scale, sizeof(float), (size_t)N, fs) != (size_t)N) {
        if (!v2) fclose(fs);
        free(scale); free(row); free(qbuf);
        return -1;
    }
    if (!v2) fclose(fs);

    /* ---- .meta (v1 only; v2 writes one meta for the whole block) ---- */
    if (!v2) {
        snprintf(path, sizeof(path), "%s/%s.meta", out_dir, out_name);
        FILE *fm = fopen(path, "w");
        if (!fm) {
            fprintf(stderr, "prepack: cannot write %s\n", path);
            free(scale); free(row); free(qbuf);
            return -1;
        }
        fprintf(fm, "K=%" PRIu64 "\nN=%" PRIu64 "\nquant_src=%s\ntile_m=16\ntile_n=64\n",
                K, N, gguf_type_name(type));
        fclose(fm);
    }

    free(scale); free(row); free(qbuf);
    return 0;
}

static int prepack_matrix(FILE *f, const char *out_dir, const char *out_name,
                          uint64_t K, uint64_t N, uint32_t type, long long data_off,
                          pp_ref_t *ref, pp_stats_t *st) {
    return prepack_matrix_impl(f, out_dir, out_name, K, N, type, data_off, ref, st, NULL);
}

/* MSE of symmetric int4 quantization of one row at scale s (q in [-7,7]). */
static double pp_u4n_row_mse(const float *w, uint64_t K, float s) {
    if (!(s > 0.0f)) return 0.0;
    const float inv = 1.0f / s;
    double mse = 0.0;
    for (uint64_t k = 0; k < K; k++) {
        long q = lrintf(w[k] * inv);
        if (q > 7) q = 7;
        if (q < -7) q = -7;
        const double e = (double)w[k] - (double)s * (double)q;
        mse += e * e;
    }
    return mse;
}

/* Per-channel symmetric int4 scale search.  Plain max|w|/7 clips nothing
 * but is dominated by outliers; lowering the scale by alpha and clipping
 * tails reduces MSE (offline sim: ~10-27% lower relRMSE on expert rows).
 * Grid search over alpha + two least-squares refinement steps, constrained
 * to s <= max|w|/7 so every non-zero channel still uses |q| = 7. */
static float pp_u4n_pick_scale(const float *w, uint64_t K, float cmax) {
    if (!(cmax > 0.0f)) return 0.0f;
    const float base = cmax / 7.0f;
    static const float alphas[] = { 0.65f, 0.75f, 0.85f, 0.95f, 1.0f };
    float best_s = base;
    double best_mse = pp_u4n_row_mse(w, K, base);
    for (size_t i = 0; i < sizeof(alphas) / sizeof(alphas[0]); i++) {
        const float s = base * alphas[i];
        const double mse = pp_u4n_row_mse(w, K, s);
        if (mse < best_mse) { best_mse = mse; best_s = s; }
    }
    for (int it = 0; it < 2; it++) {
        double num = 0.0, den = 0.0;
        const float inv = 1.0f / best_s;
        for (uint64_t k = 0; k < K; k++) {
            long q = lrintf(w[k] * inv);
            if (q > 7) q = 7;
            if (q < -7) q = -7;
            num += (double)w[k] * (double)q;
            den += (double)q * (double)q;
        }
        if (!(den > 0.0) || !(num > 0.0)) break;
        double s2d = num / den;
        if (s2d > (double)base) s2d = (double)base;
        if (!(s2d > 0.0)) break;
        const float s2 = (float)s2d;
        const double mse = pp_u4n_row_mse(w, K, s2);
        if (mse < best_mse) { best_mse = mse; best_s = s2; }
        else break;
    }
    return best_s;
}

/* Quantize one channel pair (2*np, 2*np+1) to packed uint4 N-pair bytes.
 * `scale_out` receives the two fp32 scales, `out_pack` the K packed bytes. */
static int pp_u4n_pair(FILE *f, uint64_t K, uint32_t type, long long data_off,
                       uint64_t np, float *row, int8_t *qprev, int8_t *qcur,
                       uint8_t *blk, pp_ref_fn ref_fn, pp_stats_t *st,
                       float *scale_out, uint8_t *out_pack) {
    for (int half = 0; half < 2; half++) {
        const uint64_t n = 2 * np + (uint64_t)half;
        float cmax = 0.0f;
        if (pp_read_channel_row(f, K, type, data_off, n, row, blk, ref_fn, st, &cmax) != 0)
            return -1;
        const float s = pp_u4n_pick_scale(row, K, cmax);
        scale_out[half] = s;
        int8_t *q = half == 0 ? qprev : qcur;
        if (s > 0.0f) {
            for (uint64_t k = 0; k < K; k++) {
                long qv = lrintf(row[k] / s);
                if (qv > 7) qv = 7;
                if (qv < -7) qv = -7;
                q[k] = (int8_t)qv;
                const double e = (double)row[k] - (double)s * (double)qv;
                st->sum_e2 += e * e;
            }
        } else {
            memset(q, 0, (size_t)K);
        }
    }
    for (uint64_t k = 0; k < K; k++) {
        const uint8_t lo = (uint8_t)((int)qprev[k] + 8);
        const uint8_t hi = (uint8_t)((int)qcur[k] + 8);
        out_pack[k] = (uint8_t)(lo | (hi << 4));
    }
    return 0;
}

/* Packed uint4 N-pair variant (option 3, W4A8-ish): per-channel symmetric
 * int4 q in [-7,7] (scale <= max|w|/7, MSE-selected clip factor), stored
 * offset-binary u=q+8 in [0,15] with adjacent output channels paired along N:
 *
 *   <name>.bin    uint8 [N/2][K] (per expert [E][N/2][K]): byte (np,k) has
 *                 low nibble = channel 2*np, high nibble = channel 2*np+1
 *   <name>.scale  fp32 [N] (per expert [E][N]), s_n = pick_scale(w[:,n])
 *   <name>.meta   adds "pack=u4n" (v2 meta also has v=2)
 *
 * The NPU kernel unpacks u to int8 and computes C = sum a_k * (q_k + 8);
 * the host epilogue removes the +8 bias per row with (C - 8*sum(a_k)). */
static int prepack_matrix_u4n_impl(FILE *f, const char *out_dir, const char *out_name,
                                   uint64_t K, uint64_t N, uint32_t type, long long data_off,
                                   pp_ref_t *ref, pp_stats_t *st, const pp_sink_t *v2) {
    const size_t bsz = pp_block_bytes(type);
    if (!bsz || (N & 1u) != 0) return -1;

    float *scale = (float *)calloc((size_t)N, sizeof(float));
    float *row   = (float *)malloc((size_t)K * sizeof(float));
    int8_t *qprev = (int8_t *)malloc((size_t)K);
    int8_t *qcur  = (int8_t *)malloc((size_t)K);
    uint8_t *pack = (uint8_t *)malloc((size_t)K);
    if (!scale || !row || !qprev || !qcur || !pack) {
        free(scale); free(row); free(qprev); free(qcur); free(pack);
        return -1;
    }

    union { uint64_t align; uint8_t b[PP_BLOCK_Q6_K_BYTES]; } blk_u;
    uint8_t *blk = blk_u.b;
    char path[1024];
    const pp_ref_fn ref_fn = pp_ref_for(ref, type);

    FILE *fb = NULL;
    if (v2) {
        fb = v2->fb;
    } else {
        snprintf(path, sizeof(path), "%s/%s.bin", out_dir, out_name);
        fb = fopen(path, "wb");
        if (!fb) { fprintf(stderr, "prepack: cannot write %s\n", path); goto fail; }
    }
    if (v2 && pp_fseek(fb, (long long)v2->bin_off, SEEK_SET) != 0) {
        fprintf(stderr, "prepack: seek failed in shared .bin\n");
        goto fail;
    }

    for (uint64_t np = 0; np < N / 2; np++) {
        if (pp_u4n_pair(f, K, type, data_off, np, row, qprev, qcur, blk,
                        ref_fn, st, &scale[2 * np], pack) != 0) {
            if (!v2) fclose(fb);
            goto fail;
        }
        if (fwrite(pack, 1, (size_t)K, fb) != (size_t)K) {
            if (!v2) fclose(fb);
            goto fail;
        }
    }
    if (!v2) fclose(fb);

    /* ---- scales: fp32 per output channel (native little-endian) ---- */
    FILE *fs = NULL;
    if (v2) {
        fs = v2->fs;
    } else {
        snprintf(path, sizeof(path), "%s/%s.scale", out_dir, out_name);
        fs = fopen(path, "wb");
        if (!fs) { fprintf(stderr, "prepack: cannot write %s\n", path); goto fail; }
    }
    if (v2 && pp_fseek(fs, (long long)v2->scale_off * (long long)sizeof(float), SEEK_SET) != 0) {
        fprintf(stderr, "prepack: seek failed in shared .scale\n");
        goto fail;
    }
    if (fwrite(scale, sizeof(float), (size_t)N, fs) != (size_t)N) { if (!v2) fclose(fs); goto fail; }
    if (!v2) fclose(fs);

    /* ---- .meta (v1 only; v2 writes one meta for the whole block) ---- */
    if (!v2) {
        snprintf(path, sizeof(path), "%s/%s.meta", out_dir, out_name);
        FILE *fm = fopen(path, "w");
        if (!fm) { fprintf(stderr, "prepack: cannot write %s\n", path); goto fail; }
        fprintf(fm, "K=%" PRIu64 "\nN=%" PRIu64 "\nquant_src=%s\ntile_m=16\ntile_n=64\npack=u4n\n",
                K, N, gguf_type_name(type));
        fclose(fm);
    }

    free(scale); free(row); free(qprev); free(qcur); free(pack);
    return 0;

fail:
    free(scale); free(row); free(qprev); free(qcur); free(pack);
    return -1;
}

/* Write one v2 .meta: K/N/E + quant_src + tiling + "v=2" (appendix A.1). */
static int pp_write_meta_v2(const char *out_dir, const char *name,
                            uint64_t K, uint64_t N, uint64_t E, uint32_t type,
                            int int4) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.meta", out_dir, name);
    FILE *fm = fopen(path, "w");
    if (!fm) { fprintf(stderr, "prepack: cannot write %s\n", path); return -1; }
    fprintf(fm, "K=%" PRIu64 "\nN=%" PRIu64 "\nE=%" PRIu64 "\nquant_src=%s\ntile_m=16\ntile_n=64\nv=2\n",
            K, N, E, gguf_type_name(type));
    if (int4) fprintf(fm, "pack=u4n\n");
    fclose(fm);
    return 0;
}

/* v2 (P3b): one triple per 3D expert tensor. Experts are concatenated
 * expert-major into a single [E][N][K] int8 block + [E][N] fp32 scale block;
 * each expert slice is bit-identical to the v1 <name>_e<id>.* output because
 * it goes through the very same prepack_matrix_impl() two-pass path. */
static int prepack_tensor_v2(FILE *f, const gguf_model_t *m, const gguf_tensor_t *t,
                             const char *out_dir, pp_ref_t *ref, pp_stats_t *st,
                             int int4) {
    const uint64_t K = t->dims[0], N = t->dims[1], E = t->dims[2];
    const size_t mat_bytes = int4 ? (size_t)(N / 2) * (size_t)K
                                  : (size_t)N * (size_t)K;

    char bin_path[1024], scale_path[1024];
    snprintf(bin_path, sizeof(bin_path), "%s/%s.bin", out_dir, t->name);
    snprintf(scale_path, sizeof(scale_path), "%s/%s.scale", out_dir, t->name);

    FILE *fb = fopen(bin_path, "wb");
    if (!fb) { fprintf(stderr, "prepack: cannot write %s\n", bin_path); return -1; }
    FILE *fs = fopen(scale_path, "wb");
    if (!fs) { fclose(fb); fprintf(stderr, "prepack: cannot write %s\n", scale_path); return -1; }

    const size_t bsz = pp_block_bytes(t->type);
    const long long slice = (long long)(N * (K / PP_QK_K)) * (long long)bsz;
    int rc = 0;
    for (uint64_t e = 0; e < E && rc == 0; e++) {
        pp_sink_t sink;
        memset(&sink, 0, sizeof(sink));
        sink.fb = fb;
        sink.bin_off = (size_t)e * mat_bytes;
        sink.fs = fs;
        sink.scale_off = (size_t)e * (size_t)N;
        int r;
        if (int4) {
            r = prepack_matrix_u4n_impl(f, out_dir, t->name, K, N, t->type,
                                        (long long)(m->data_base + t->offset) + (long long)e * slice,
                                        ref, st, &sink);
        } else {
            r = prepack_matrix_impl(f, out_dir, t->name, K, N, t->type,
                                    (long long)(m->data_base + t->offset) + (long long)e * slice,
                                    ref, st, &sink);
        }
        if (r != 0) rc = -1;
    }
    fclose(fb);
    fclose(fs);
    if (rc != 0) return -1;
    return pp_write_meta_v2(out_dir, t->name, K, N, E, t->type, int4);
}

/* Dispatch a GGUF tensor to prepack_matrix. 2D tensors map 1:1; 3D expert
 * tensors [K, N, E] are stored as E contiguous [K, N] slices (expert-major,
 * matching ggml strides and the llama-quant.cpp row order). Default (v2):
 * one <name>.{bin,scale,meta} triple with all experts concatenated. With
 * opts->expert_v1: legacy per-expert <name>_e<id>.* file sets. int4 selects
 * the packed uint4 N-pair emitter for this tensor (3D experts only). */
static int prepack_tensor(FILE *f, const gguf_model_t *m, const gguf_tensor_t *t,
                          const char *out_dir, pp_ref_t *ref, pp_stats_t *st,
                          int expert_v1, int int4) {
    if (t->n_dims == 2) {
        return prepack_matrix(f, out_dir, t->name, t->dims[0], t->dims[1], t->type,
                              (long long)(m->data_base + t->offset), ref, st);
    }

    const uint64_t K = t->dims[0], N = t->dims[1], E = t->dims[2];
    const size_t bsz = pp_block_bytes(t->type);
    if (!bsz || K % PP_QK_K != 0) return -1;
    if (int4 && (N & 1u) != 0) {
        fprintf(stderr, "prepack: int4 needs even N (%s N=%" PRIu64 ")\n", t->name, N);
        return -1;
    }

    if (!expert_v1) {
        return prepack_tensor_v2(f, m, t, out_dir, ref, st, int4);
    }

    const long long slice = (long long)(N * (K / PP_QK_K)) * (long long)bsz;
    char name[512];
    for (uint64_t e = 0; e < E; e++) {
        snprintf(name, sizeof(name), "%s_e%" PRIu64, t->name, e);
        int r;
        if (int4) {
            r = prepack_matrix_u4n_impl(f, out_dir, name, K, N, t->type,
                                        (long long)(m->data_base + t->offset) + (long long)e * slice,
                                        ref, st, NULL);
        } else {
            r = prepack_matrix(f, out_dir, name, K, N, t->type,
                               (long long)(m->data_base + t->offset) + (long long)e * slice,
                               ref, st);
        }
        if (r != 0) return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Entry point                                                         */
/* ------------------------------------------------------------------ */

int npu_prepack_run(const npu_prepack_opts_t *opts) {
    if (!opts || !opts->model_path || !opts->out_dir) {
        fprintf(stderr, "prepack: --model and --out are required\n");
        return -1;
    }

    gguf_model_t *m = NULL;
    if (gguf_open(opts->model_path, &m) != 0) {
        fprintf(stderr, "prepack: failed to open %s\n", opts->model_path);
        return -1;
    }
    printf("model : %s (%s)\n", m->gen_name[0] ? m->gen_name : "?", m->arch);
    printf("tensors: %zu, data_base=%" PRIu64 ", alignment=%" PRIu64 "\n",
           m->n_tensors, m->data_base, m->alignment);

    pp_ref_t ref;
    memset(&ref, 0, sizeof(ref));
    int have_ref = 0;
    if (opts->selftest) {
        const char *dll = opts->ggml_dll && opts->ggml_dll[0]
                        ? opts->ggml_dll : "build-llama/bin/Release/ggml.dll";
        if (pp_load_ggml(dll, &ref) != 0) { gguf_close(m); return -1; }
        have_ref = 1;
        printf("selftest: llama.cpp reference dequantizers resolved (requested %s)\n", dll);
    }

    pp_mkdir(opts->out_dir); /* ok if it already exists */

    FILE *f = fopen(opts->model_path, "rb");
    if (!f) { fprintf(stderr, "prepack: cannot open %s for reading\n", opts->model_path); gguf_close(m); return -1; }

    pp_stats_t st;
    memset(&st, 0, sizeof(st));
    uint64_t n_done = 0, bytes_out = 0;
    int rc = 0;

    for (size_t i = 0; i < m->n_tensors; i++) {
        const gguf_tensor_t *t = &m->tensors[i];

        if (opts->only && !strstr(t->name, opts->only)) continue;
        if (t->n_dims != 2 && t->n_dims != 3) continue;
        if (!pp_block_bytes(t->type)) continue; /* unsupported quant type */
        if (strncmp(t->name, "token_embd", 10) == 0) continue; /* embeddings stay on CPU */

        const uint64_t K = t->dims[0], N = t->dims[1];
        const uint64_t E = t->n_dims == 3 ? t->dims[2] : 1;
        if (K % PP_QK_K != 0) {
            fprintf(stderr, "prepack: SKIP %s (K=%" PRIu64 " not a multiple of 256)\n", t->name, K);
            continue;
        }

        /* Option 3 candidate mix: 3D expert tensors that are not Q6_K are
         * packed as int4 (IQ3/IQ4/Q4_K block formats); Q6_K stays int8. */
        const int use_u4n = opts->int4 && t->n_dims == 3 && t->type != PP_TYPE_Q6_K;

        printf("prepack: %-48s K=%-6" PRIu64 " N=%-6" PRIu64 " E=%-3" PRIu64 " %s%s ... ",
               t->name, K, N, E, gguf_type_name(t->type), use_u4n ? "->u4n" : "");
        fflush(stdout);

        const double w2_before = st.sum_w2, e2_before = st.sum_e2;

        if (prepack_tensor(f, m, t, opts->out_dir, have_ref ? &ref : NULL, &st,
                           opts->expert_v1, use_u4n) != 0) {
            fprintf(stderr, "\nprepack: FAILED on %s\n", t->name);
            rc = -1;
            break;
        }

        /* per-tensor honest requant error (relative Frobenius norm) */
        const double dw2 = st.sum_w2 - w2_before, de2 = st.sum_e2 - e2_before;
        const uint64_t out_bytes = use_u4n ? (K * N * E) / 2 : K * N * E;
        printf("%.1f MB, rel_err=%.5f\n",
               (double)out_bytes / (1024.0 * 1024.0),
               dw2 > 0.0 ? sqrt(de2 / dw2) : 0.0);

        n_done++;
        bytes_out += out_bytes;
    }
    fclose(f);
    gguf_close(m);

    printf("\nprepacked %llu tensors, %.1f MB weights -> %s\n",
           (unsigned long long)n_done, (double)bytes_out / (1024.0 * 1024.0), opts->out_dir);

    if (have_ref) {
        printf("selftest: %" PRIu64 " blocks compared vs llama.cpp reference, %" PRIu64 " mismatches",
               st.blocks_compared, st.blocks_mismatch);
        if (st.max_abs_diff > 0.0) printf(" (max |diff| = %g)", st.max_abs_diff);
        printf("\n");
    }

    if (st.sum_w2 > 0.0) {
        printf("requant: global relative Frobenius error = %.6f "
               "(honest cost of int8/int4 vs source quant; not a bug)\n",
               sqrt(st.sum_e2 / st.sum_w2));
    }

    return rc;
}

/* ------------------------------------------------------------------ */
/* v1 -> v2 migration (appendix A.2): pure file concat, no model read  */
/* ------------------------------------------------------------------ */

#ifdef _WIN32
#include <io.h> /* _findfirst / _findnext */
#else
#include <dirent.h>
#endif

typedef struct {
    char prefix[480]; /* tensor base name without the _e<id> suffix */
    long long id;     /* expert id parsed from the suffix           */
} pp_v1_member_t;

static int pp_cmp_v1(const void *a, const void *b) {
    const pp_v1_member_t *x = a, *y = b;
    const int c = strcmp(x->prefix, y->prefix);
    if (c != 0) return c;
    return x->id < y->id ? -1 : (x->id > y->id ? 1 : 0);
}

/* Read K=/N=/quant_src= from a v1 .meta file. */
static int pp_meta_read_kn(const char *path, long long *K, long long *N, char *qsrc, size_t qs_sz) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[256];
    *K = 0; *N = 0;
    if (qsrc && qs_sz) qsrc[0] = '\0';
    while (fgets(line, sizeof(line), f)) {
        if (!strncmp(line, "K=", 2))      *K = atoll(line + 2);
        else if (!strncmp(line, "N=", 2)) *N = atoll(line + 2);
        else if (!strncmp(line, "quant_src=", 10) && qsrc) {
            size_t n = strlen(line + 10);
            while (n && (line[10 + n - 1] == '\r' || line[10 + n - 1] == '\n')) line[10 + --n] = '\0';
            snprintf(qsrc, qs_sz, "%s", line + 10);
        }
    }
    fclose(f);
    return (*K > 0 && *N > 0) ? 0 : -1;
}

static long long pp_file_size(FILE *f) {
    /* the position indicator starts at 0 on a freshly opened file: seek to
     * the end first, otherwise every size comes back as 0 */
#ifdef _WIN32
    if (_fseeki64(f, 0, SEEK_END) != 0) return -1;
    return _ftelli64(f);
#else
    if (fseeko(f, 0, SEEK_END) != 0) return -1;
    return ftello(f);
#endif
}

/* Concatenate one <prefix>_e<id> group into <prefix>.{bin,scale,meta} (v2).
 * `members` is sorted by id and must cover 0..n-1 exactly. Pure file concat:
 * no dequantization, so the result is bit-identical to a fresh v2 prepack. */
static int pp_migrate_group(const char *dir, const char *prefix,
                            const pp_v1_member_t *members, int n) {
    long long K = 0, N = 0;
    char qsrc[32] = "unknown";
    char path[640], meta_path[640];

    snprintf(meta_path, sizeof(meta_path), "%s/%s_e%d.meta", dir, prefix, (int)members[0].id);
    if (pp_meta_read_kn(meta_path, &K, &N, qsrc, sizeof(qsrc)) != 0) {
        fprintf(stderr, "migrate: %s: cannot read K/N from %s\n", prefix, meta_path);
        return -1;
    }

    /* validate every member before writing anything: .bin == N*K bytes,
     * .scale == N fp32 values */
    for (int i = 0; i < n; i++) {
        snprintf(path, sizeof(path), "%s/%s_e%d.bin", dir, prefix, (int)members[i].id);
        FILE *f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "migrate: %s: missing member %s\n", prefix, path); return -1; }
        const long long sz = pp_file_size(f);
        fclose(f);
        if (sz != (long long)K * N) {
            fprintf(stderr, "migrate: %s: %s size %lld != K*N=%lld\n", prefix, path, sz, (long long)K * N);
            return -1;
        }
        snprintf(path, sizeof(path), "%s/%s_e%d.scale", dir, prefix, (int)members[i].id);
        f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "migrate: %s: missing member %s\n", prefix, path); return -1; }
        const long long ssz = pp_file_size(f);
        fclose(f);
        if (ssz != (long long)N * (long long)sizeof(float)) {
            fprintf(stderr, "migrate: %s: %s size %lld != N*4=%lld\n", prefix, path, ssz, (long long)N * 4);
            return -1;
        }
    }

    /* concat .bin then .scale (streaming, 1 MiB chunks) */
    static char buf[1 << 20];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, prefix);
    FILE *fb = fopen(path, "wb");
    if (!fb) { fprintf(stderr, "migrate: cannot write %s\n", path); return -1; }
    for (int i = 0; i < n && !ferror(fb); i++) {
        snprintf(meta_path, sizeof(meta_path), "%s/%s_e%d.bin", dir, prefix, (int)members[i].id);
        FILE *fi = fopen(meta_path, "rb");
        if (!fi) { fclose(fb); fprintf(stderr, "migrate: cannot open %s\n", meta_path); return -1; }
        size_t r;
        while ((r = fread(buf, 1, sizeof(buf), fi)) > 0 && !ferror(fb)) {
            if (fwrite(buf, 1, r, fb) != r) break;
        }
        fclose(fi);
    }
    const int bin_rc = ferror(fb) ? -1 : 0;
    fclose(fb);
    if (bin_rc != 0) return -1;

    snprintf(path, sizeof(path), "%s/%s.scale", dir, prefix);
    FILE *fs = fopen(path, "wb");
    if (!fs) { fprintf(stderr, "migrate: cannot write %s\n", path); return -1; }
    for (int i = 0; i < n && !ferror(fs); i++) {
        snprintf(meta_path, sizeof(meta_path), "%s/%s_e%d.scale", dir, prefix, (int)members[i].id);
        FILE *fi = fopen(meta_path, "rb");
        if (!fi) { fclose(fs); fprintf(stderr, "migrate: cannot open %s\n", meta_path); return -1; }
        size_t r;
        while ((r = fread(buf, 1, sizeof(buf), fi)) > 0 && !ferror(fs)) {
            if (fwrite(buf, 1, r, fs) != r) break;
        }
        fclose(fi);
    }
    const int scale_rc = ferror(fs) ? -1 : 0;
    fclose(fs);
    if (scale_rc != 0) return -1;

    /* v2 meta: K/N/quant_src from member 0, E = group size */
    snprintf(meta_path, sizeof(meta_path), "%s/%s.meta", dir, prefix);
    FILE *fm = fopen(meta_path, "w");
    if (!fm) { fprintf(stderr, "migrate: cannot write %s\n", meta_path); return -1; }
    fprintf(fm, "K=%lld\nN=%lld\nE=%d\nquant_src=%s\ntile_m=16\ntile_n=64\nv=2\n", K, N, n, qsrc);
    fclose(fm);

    printf("migrate: %s -> v2 (E=%d, K=%lld, N=%lld)\n", prefix, n, K, N);
    return 0;
}

/* True when `stem` ends with "_e<digits>" (at least one digit). On success
 * fills *prefix (NUL-terminated copy of the part before "_e") and *id. */
static int pp_split_expert_suffix(const char *stem, char *prefix, size_t prefix_sz, long long *id) {
    const char *us = strrchr(stem, '_');
    if (!us || us == stem) return 0;
    if (us[1] != 'e' || us[2] == '\0') return 0;
    for (const char *p = us + 2; *p; p++) {
        if (*p < '0' || *p > '9') return 0;
    }
    char *end = NULL;
    const long long v = strtoll(us + 2, &end, 10);
    if (!end || *end != '\0' || v < 0) return 0;
    size_t plen = (size_t)(us - stem);
    if (plen >= prefix_sz) return 0;
    memcpy(prefix, stem, plen);
    prefix[plen] = '\0';
    *id = v;
    return 1;
}

int npu_prepack_migrate_v1(const char *dir) {
    if (!dir || !*dir) {
        fprintf(stderr, "migrate: directory is required\n");
        return -1;
    }

    /* ---- collect every *.meta stem in dir ---- */
    char pat[1200];
    snprintf(pat, sizeof(pat), "%s/*.meta", dir);

    int cap = 256, n_stems = 0;
    char **stems = (char **)malloc((size_t)cap * sizeof(*stems));
    if (!stems) { fprintf(stderr, "migrate: out of memory\n"); return -1; }

#ifdef _WIN32
    {
        struct _finddata_t fd;
        intptr_t h = _findfirst(pat, &fd);
        if (h == -1) {
            /* no .meta at all vs scan error are indistinguishable here; the
             * caller-visible outcome is the same: nothing to migrate */
            free(stems);
            printf("migrate: no *.meta files under %s\n", dir);
            return 0;
        }
        do {
            if (!(fd.attrib & _A_SUBDIR)) {
                const char *dot = strrchr(fd.name, '.');
                if (dot && !strcmp(dot, ".meta")) {
                    if (n_stems == cap) {
                        cap *= 2;
                        char **ns = (char **)realloc(stems, (size_t)cap * sizeof(*ns));
                        if (!ns) { _findclose(h); free(stems); return -1; }
                        stems = ns;
                    }
                    stems[n_stems] = (char *)malloc(strlen(fd.name) + 1);
                    if (!stems[n_stems]) { _findclose(h); for (int i = 0; i < n_stems; i++) free(stems[i]); free(stems); return -1; }
                    strcpy(stems[n_stems], fd.name);
                    n_stems++;
                }
            }
        } while (_findnext(h, &fd) == 0);
        _findclose(h);
    }
#else
    {
        DIR *d = opendir(dir);
        if (!d) {
            fprintf(stderr, "migrate: cannot open directory %s\n", dir);
            free(stems);
            return -1;
        }
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            const char *dot = strrchr(de->d_name, '.');
            if (!dot || strcmp(dot, ".meta") != 0) continue;
            if (n_stems == cap) {
                cap *= 2;
                char **ns = (char **)realloc(stems, (size_t)cap * sizeof(*ns));
                if (!ns) { closedir(d); for (int i = 0; i < n_stems; i++) free(stems[i]); free(stems); return -1; }
                stems = ns;
            }
            stems[n_stems] = (char *)malloc(strlen(de->d_name) + 1);
            if (!stems[n_stems]) { closedir(d); for (int i = 0; i < n_stems; i++) free(stems[i]); free(stems); return -1; }
            strcpy(stems[n_stems], de->d_name);
            n_stems++;
        }
        closedir(d);
    }
#endif

    /* ---- keep only *_e<id> members, sort by (prefix, id) ---- */
    pp_v1_member_t *mem = (pp_v1_member_t *)calloc((size_t)n_stems > 0 ? n_stems : 1, sizeof(*mem));
    if (!mem) { for (int i = 0; i < n_stems; i++) free(stems[i]); free(stems); return -1; }
    int n_mem = 0;
    for (int i = 0; i < n_stems; i++) {
        /* strip ".meta" */
        stems[i][strlen(stems[i]) - 5] = '\0';
        char prefix[480];
        long long id = 0;
        if (pp_split_expert_suffix(stems[i], prefix, sizeof(prefix), &id)) {
            snprintf(mem[n_mem].prefix, sizeof(mem[n_mem].prefix), "%s", prefix);
            mem[n_mem].id = id;
            n_mem++;
        }
        free(stems[i]);
    }
    free(stems);

    if (n_mem == 0) {
        printf("migrate: no v1 expert groups (*_e<id>.meta) under %s\n", dir);
        free(mem);
        return 0;
    }
    qsort(mem, (size_t)n_mem, sizeof(*mem), pp_cmp_v1);

    /* ---- migrate group by group ---- */
    int rc = 0, n_done = 0, n_skipped = 0;
    char meta_path[1200];
    for (int i = 0; i < n_mem; ) {
        int j = i;
        while (j < n_mem && !strcmp(mem[j].prefix, mem[i].prefix)) j++;
        const int n = j - i;

        /* ids must be exactly 0..n-1 in order */
        int contiguous = 1;
        for (int k = 0; k < n; k++) {
            if (mem[i + k].id != k) { contiguous = 0; break; }
        }

        snprintf(meta_path, sizeof(meta_path), "%s/%s.meta", dir, mem[i].prefix);
        FILE *probe = fopen(meta_path, "rb");
        if (probe) {
            fclose(probe);
            printf("migrate: %s already has v2 meta, skipping group of %d\n", mem[i].prefix, n);
            n_skipped++;
        } else if (!contiguous) {
            fprintf(stderr, "migrate: %s: expert ids are not 0..%d (partial directory?), skipping\n",
                    mem[i].prefix, n - 1);
            rc = -1;
        } else if (pp_migrate_group(dir, mem[i].prefix, &mem[i], n) != 0) {
            rc = -1;
        } else {
            n_done++;
        }
        i = j;
    }

    printf("migrate: %d group(s) migrated, %d skipped, %d error(s)\n", n_done, n_skipped, rc ? 1 : 0);
    free(mem);
    return rc;
}

/* ------------------------------------------------------------------ */
/* On-the-fly prepack into caller memory                              */
/* ------------------------------------------------------------------ */

static void pp_set_err(char *err, size_t errsz, const char *msg) {
    if (err && errsz) snprintf(err, errsz, "%s", msg);
}

/* One worker job for the on-the-fly memory path. When split_experts is set
 * (E > 1) the job owns experts [begin, end); otherwise it owns channels
 * (int8) or channel pairs (u4n) [begin, end) of the single matrix. Each
 * worker opens its own FILE* and writes disjoint output slices, so the
 * result is bit-identical to the sequential offline emitter. */
typedef struct {
    const char *model_path;
    uint64_t K, N, E;
    uint32_t type;
    int int4;
    long long data_off;
    int8_t *out_w;
    float *out_s;
    uint64_t begin, end;
    int split_experts;
    int rc;
} pp_mem_job_t;

static void pp_mem_job_run(pp_mem_job_t *job) {
    job->rc = -1;
    const size_t bsz = pp_block_bytes(job->type);
    if (!bsz) return;
    FILE *f = fopen(job->model_path, "rb");
    if (!f) return;

    const uint64_t K = job->K, N = job->N;
    const uint64_t kblocks = K / PP_QK_K;
    const long long slice = (long long)(N * kblocks) * (long long)bsz;
    float *row = (float *)malloc((size_t)K * sizeof(float));
    int8_t *qprev = job->int4 ? (int8_t *)malloc((size_t)K) : NULL;
    int8_t *qcur  = job->int4 ? (int8_t *)malloc((size_t)K) : NULL;
    int8_t *qbuf  = job->int4 ? NULL : (int8_t *)malloc((size_t)K);
    union { uint64_t align; uint8_t b[PP_BLOCK_Q6_K_BYTES]; } blk_u;
    uint8_t *blk = blk_u.b;
    if (!row || (job->int4 && (!qprev || !qcur)) || (!job->int4 && !qbuf)) {
        free(row); free(qprev); free(qcur); free(qbuf);
        fclose(f);
        return;
    }

    pp_stats_t st;
    memset(&st, 0, sizeof(st));
    int ok = 1;
    if (job->split_experts) {
        const size_t mat_bytes = job->int4
            ? (size_t)(N / 2) * (size_t)K
            : (size_t)N * (size_t)K;
        for (uint64_t e = job->begin; e < job->end && ok; e++) {
            const long long base = job->data_off + (long long)e * slice;
            int8_t *w = job->out_w + (size_t)e * mat_bytes;
            float *s = job->out_s + (size_t)e * (size_t)N;
            if (job->int4) {
                for (uint64_t np = 0; np < N / 2; np++) {
                    if (pp_u4n_pair(f, K, job->type, base, np, row, qprev, qcur, blk,
                                    NULL, &st, &s[2 * np],
                                    (uint8_t *)(w + (size_t)np * (size_t)K)) != 0) {
                        ok = 0;
                        break;
                    }
                }
            } else {
                for (uint64_t n = 0; n < N; n++) {
                    if (pp_int8_channel(f, K, job->type, base, n, row, blk, NULL, &st,
                                        &s[n], w + (size_t)n * (size_t)K) != 0) {
                        ok = 0;
                        break;
                    }
                }
            }
        }
    } else if (job->int4) {
        for (uint64_t np = job->begin; np < job->end; np++) {
            if (pp_u4n_pair(f, K, job->type, job->data_off, np, row, qprev, qcur, blk,
                            NULL, &st, &job->out_s[2 * np],
                            (uint8_t *)(job->out_w + (size_t)np * (size_t)K)) != 0) {
                ok = 0;
                break;
            }
        }
    } else {
        for (uint64_t n = job->begin; n < job->end; n++) {
            if (pp_int8_channel(f, K, job->type, job->data_off, n, row, blk, NULL, &st,
                                &job->out_s[n], job->out_w + (size_t)n * (size_t)K) != 0) {
                ok = 0;
                break;
            }
        }
    }

    free(row); free(qprev); free(qcur); free(qbuf);
    fclose(f);
    job->rc = ok ? 0 : -1;
}

/* Worker count: NPU_PREPACK_THREADS overrides; otherwise small tensors stay
 * single-threaded and large ones use up to 16 hardware threads. */
static int pp_thread_count(uint64_t work_units, uint64_t work_bytes) {
    if (work_units == 0) return 1;
    const char *env = getenv("NPU_PREPACK_THREADS");
    if (env && env[0]) {
        long v = strtol(env, NULL, 10);
        if (v > 0) {
            if ((uint64_t)v > work_units) v = (long)work_units;
            if (v > 64) v = 64;
            return (int)v;
        }
    }
    if (work_bytes < (1u << 20)) return 1;
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    long hw = (long)si.dwNumberOfProcessors;
#else
    long hw = 1;
#endif
    if (hw < 1) hw = 1;
    if (hw > 16) hw = 16;
    if ((uint64_t)hw > work_units) hw = (long)work_units;
    return (int)hw;
}

#ifdef _WIN32
static DWORD WINAPI pp_mem_thread_proc(LPVOID arg) {
    pp_mem_job_run((pp_mem_job_t *)arg);
    return 0;
}
#endif

static int pp_prepack_mem_parallel(const char *model_path, uint64_t data_off,
                                   uint64_t K, uint64_t N, uint64_t E,
                                   uint32_t type, int int4,
                                   int8_t *out_w, float *out_s,
                                   char *err, size_t errsz) {
    const int split_experts = E > 1;
    const uint64_t work_units = split_experts ? E : (int4 ? N / 2 : N);
    const size_t mat_bytes = int4
        ? (size_t)(N / 2) * (size_t)K
        : (size_t)N * (size_t)K;
    const uint64_t work_bytes = (uint64_t)mat_bytes * E;
    int T = pp_thread_count(work_units, work_bytes);
    if (T < 1) T = 1;
    if ((uint64_t)T > work_units) T = (int)work_units;

    if (T == 1) {
        pp_mem_job_t job;
        memset(&job, 0, sizeof(job));
        job.model_path = model_path;
        job.K = K; job.N = N; job.E = E;
        job.type = type; job.int4 = int4;
        job.data_off = (long long)data_off;
        job.out_w = out_w; job.out_s = out_s;
        job.begin = 0; job.end = work_units;
        job.split_experts = split_experts;
        pp_mem_job_run(&job);
        if (job.rc != 0) {
            pp_set_err(err, errsz, "prepack_memory: failed to read/prepack tensor data");
            return -1;
        }
        return 0;
    }

#ifdef _WIN32
    pp_mem_job_t jobs[64];
    HANDLE handles[64];
    int n_handles = 0;
    for (int t = 0; t < T; t++) {
        pp_mem_job_t *job = &jobs[t];
        memset(job, 0, sizeof(*job));
        job->model_path = model_path;
        job->K = K; job->N = N; job->E = E;
        job->type = type; job->int4 = int4;
        job->data_off = (long long)data_off;
        job->out_w = out_w; job->out_s = out_s;
        job->begin = work_units * (uint64_t)t / (uint64_t)T;
        job->end = work_units * (uint64_t)(t + 1) / (uint64_t)T;
        job->split_experts = split_experts;
        job->rc = -1;
        if (t == T - 1) {
            pp_mem_job_run(job);
        } else {
            HANDLE h = CreateThread(NULL, 0, pp_mem_thread_proc, job, 0, NULL);
            if (h) handles[n_handles++] = h;
            else pp_mem_job_run(job);
        }
    }
    if (n_handles > 0) WaitForMultipleObjects((DWORD)n_handles, handles, TRUE, INFINITE);
    for (int i = 0; i < n_handles; i++) CloseHandle(handles[i]);
    int rc = 0;
    for (int t = 0; t < T; t++) {
        if (jobs[t].rc != 0) rc = -1;
    }
    if (rc != 0) {
        pp_set_err(err, errsz, "prepack_memory: failed to read/prepack tensor data");
        return -1;
    }
    return 0;
#else
    /* Non-Windows: sequential fallback (no pthread dependency). */
    pp_mem_job_t job;
    memset(&job, 0, sizeof(job));
    job.model_path = model_path;
    job.K = K; job.N = N; job.E = E;
    job.type = type; job.int4 = int4;
    job.data_off = (long long)data_off;
    job.out_w = out_w; job.out_s = out_s;
    job.begin = 0; job.end = work_units;
    job.split_experts = split_experts;
    pp_mem_job_run(&job);
    if (job.rc != 0) {
        pp_set_err(err, errsz, "prepack_memory: failed to read/prepack tensor data");
        return -1;
    }
    return 0;
#endif
}

int npu_prepack_matrix_to_memory(const char *model_path, uint64_t data_off,
                                 uint64_t K, uint64_t N, uint64_t E,
                                 uint32_t quant_type, int int4,
                                 int8_t *out_weights, size_t weights_bytes,
                                 float *out_scales, size_t scales_count,
                                 char *err, size_t errsz) {
    if (!model_path || !model_path[0]) {
        pp_set_err(err, errsz, "prepack_memory: model path is required");
        return -1;
    }
    if (!out_weights || !out_scales || K == 0 || N == 0 || E == 0) {
        pp_set_err(err, errsz, "prepack_memory: missing output buffers or shape");
        return -1;
    }
    if (K % PP_QK_K != 0) {
        pp_set_err(err, errsz, "prepack_memory: K is not a multiple of 256");
        return -1;
    }
    const size_t bsz = pp_block_bytes(quant_type);
    if (!bsz) {
        pp_set_err(err, errsz, "prepack_memory: unsupported source quant type");
        return -1;
    }
    if (int4 && (N & 1u) != 0) {
        pp_set_err(err, errsz, "prepack_memory: int4 pack needs even N");
        return -1;
    }
    if (K > (uint64_t)SIZE_MAX || N > (uint64_t)SIZE_MAX || E > (uint64_t)SIZE_MAX) {
        pp_set_err(err, errsz, "prepack_memory: shape does not fit size_t");
        return -1;
    }
    const size_t mat_bytes = int4
        ? (size_t)(N / 2) * (size_t)K
        : (size_t)N * (size_t)K;
    if (mat_bytes == 0 || (size_t)E > SIZE_MAX / mat_bytes) {
        pp_set_err(err, errsz, "prepack_memory: weight size overflow");
        return -1;
    }
    const size_t expected_w = mat_bytes * (size_t)E;
    if ((size_t)N > SIZE_MAX / (size_t)E) {
        pp_set_err(err, errsz, "prepack_memory: scale size overflow");
        return -1;
    }
    const size_t expected_s = (size_t)N * (size_t)E;
    if (weights_bytes != expected_w || scales_count != expected_s) {
        char m[256];
        snprintf(m, sizeof(m),
                 "prepack_memory: buffer sizes weights=%zu scales=%zu, need %zu/%zu",
                 weights_bytes, scales_count, expected_w, expected_s);
        pp_set_err(err, errsz, m);
        return -1;
    }

    return pp_prepack_mem_parallel(model_path, data_off, K, N, E, quant_type, int4,
                                   out_weights, out_scales, err, errsz);
}