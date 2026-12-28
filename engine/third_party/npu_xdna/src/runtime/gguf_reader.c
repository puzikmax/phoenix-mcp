#include "gguf_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h> /* _ftelli64: 64-bit file position (models can exceed 2 GB) */
#endif

#define GGUF_DEFAULT_ALIGNMENT 32u

/* GGUF on-disk format (llama.cpp gguf-py/gguf/constants.py):
 *   magic u32 ("GGUF"), version u32, tensor_count u64, kv_count u64,
 *   kv metadata..., then per tensor: name str, n_dims u32, dims u64[n],
 *   type u32, offset u64 (relative to the start of the tensor data section).
 * KV value types: 0..7 scalars, 8 string, 9 array, 10..12 wide scalars. */

#define GGUF_MAGIC 0x46554747u /* 'G','G','U','F' little-endian */

enum {
    GGFT_UINT8 = 0, GGFT_INT8 = 1, GGFT_UINT16 = 2, GGFT_INT16 = 3,
    GGFT_UINT32 = 4, GGFT_INT32 = 5, GGFT_FLOAT32 = 6, GGFT_BOOL = 7,
    GGFT_STRING = 8, GGFT_ARRAY = 9, GGFT_UINT64 = 10, GGFT_INT64 = 11,
    GGFT_FLOAT64 = 12,
};

static const char *const k_type_names[] = {
    /*   0 */ "F32",     /*   1 */ "F16",      /*   2 */ "Q4_0",
    /*   3 */ "Q4_1",    /*   4 */ "(res4)",   /*   5 */ "(res5)",
    /*   6 */ "Q5_0",    /*   7 */ "Q5_1",     /*   8 */ "Q8_0",
    /*   9 */ "Q8_1",    /*  10 */ "Q2_K",     /*  11 */ "Q3_K",
    /*  12 */ "Q4_K",    /*  13 */ "Q5_K",     /*  14 */ "Q6_K",
    /*  15 */ "Q8_K",    /*  16 */ "IQ2_XXS",  /*  17 */ "IQ2_XS",
    /*  18 */ "IQ3_XXS", /*  19 */ "IQ1_S",    /*  20 */ "IQ4_NL",
    /*  21 */ "IQ3_S",   /*  22 */ "IQ2_S",    /*  23 */ "IQ4_XS",
    /*  24 */ "I8",      /*  25 */ "I16",      /*  26 */ "I32",
    /*  27 */ "I64",     /*  28 */ "F64",
};

const char *gguf_type_name(uint32_t type) {
    size_t n = sizeof(k_type_names) / sizeof(k_type_names[0]);
    if (type < n && k_type_names[type][0] != '?') return k_type_names[type];
    static char buf[16];
    snprintf(buf, sizeof(buf), "type%u", type);
    return buf;
}

uint64_t gguf_numel(const gguf_tensor_t *t) {
    uint64_t n = 1;
    for (uint32_t i = 0; i < t->n_dims && i < GGUF_MAX_DIMS; i++) n *= t->dims[i];
    return n;
}

/* ---- low-level readers -------------------------------------------------- */

static int read_u32(FILE *f, uint32_t *out) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) return -1;
    *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 0;
}

static int read_u64(FILE *f, uint64_t *out) {
    unsigned char b[8];
    if (fread(b, 1, 8, f) != 8) return -1;
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | b[i];
    *out = v;
    return 0;
}

static int read_str(FILE *f, char *dst, size_t dstsz) {
    uint64_t len;
    if (read_u64(f, &len) != 0) return -1;
    if (len > (16u << 20)) return -1; /* sanity: 16 MB max string */
    if (dst && dstsz) {
        size_t n = len < dstsz - 1 ? (size_t)len : dstsz - 1;
        if (n && fread(dst, 1, n, f) != n) return -1;
        dst[n] = 0;
    } else if (len) {
        /* skip */
        long cur = ftell(f);
        if (cur < 0 || fseek(f, (long)len, SEEK_CUR) != 0) return -1;
    }
    return 0;
}

static int skip_value(FILE *f, uint32_t type) {
    unsigned char tmp[8];
    switch (type) {
    case GGFT_UINT8: case GGFT_INT8: case GGFT_BOOL:
        return fread(tmp, 1, 1, f) == 1 ? 0 : -1;
    case GGFT_UINT16: case GGFT_INT16:
        return fread(tmp, 1, 2, f) == 2 ? 0 : -1;
    case GGFT_UINT32: case GGFT_INT32: case GGFT_FLOAT32:
        return fread(tmp, 1, 4, f) == 4 ? 0 : -1;
    case GGFT_UINT64: case GGFT_INT64: case GGFT_FLOAT64:
        return fread(tmp, 1, 8, f) == 8 ? 0 : -1;
    case GGFT_STRING: {
        uint64_t len;
        if (read_u64(f, &len) != 0) return -1;
        if (len > (256ull << 20)) return -1;
        if (len && fseek(f, (long)len, SEEK_CUR) != 0) return -1;
        return 0;
    }
    case GGFT_ARRAY: {
        uint32_t elem_type;
        uint64_t count;
        if (read_u32(f, &elem_type) != 0) return -1;
        if (read_u64(f, &count) != 0) return -1;
        for (uint64_t i = 0; i < count; i++) {
            if (skip_value(f, elem_type) != 0) return -1;
        }
        return 0;
    }
    default:
        return -1; /* unknown KV type */
    }
}

/* ---- public API --------------------------------------------------------- */

int gguf_open(const char *path, gguf_model_t **out) {
    if (!path || !out) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    gguf_model_t *m = (gguf_model_t *)calloc(1, sizeof(*m));
    if (!m) { fclose(f); return -1; }

    uint32_t magic = 0;
    unsigned char mb[4];
    if (fread(mb, 1, 4, f) != 4 || memcmp(mb, "GGUF", 4) != 0) {
        fprintf(stderr, "gguf: bad magic in %s\n", path);
        goto fail;
    }
    (void)magic;
    if (read_u32(f, &m->version) != 0 || read_u64(f, &m->tensor_count) != 0 ||
        read_u64(f, &m->kv_count) != 0) {
        fprintf(stderr, "gguf: truncated header\n");
        goto fail;
    }
    if (m->version < 2 || m->version > 3) {
        fprintf(stderr, "gguf: unsupported version %u\n", m->version);
        goto fail;
    }
    if (m->tensor_count == 0 || m->tensor_count > GGUF_MAX_TENSORS) {
        fprintf(stderr, "gguf: implausible tensor count %llu\n",
                (unsigned long long)m->tensor_count);
        goto fail;
    }

    /* KV metadata: we only need general.architecture / general.name. */
    uint32_t align = GGUF_DEFAULT_ALIGNMENT;
    for (uint64_t i = 0; i < m->kv_count; i++) {
        char key[128];
        if (read_str(f, key, sizeof(key)) != 0) goto fail;
        uint32_t vtype;
        if (read_u32(f, &vtype) != 0) goto fail;
        if (vtype == GGFT_STRING && strcmp(key, "general.architecture") == 0) {
            char arch[64];
            if (read_str(f, arch, sizeof(arch)) != 0) goto fail;
            strncpy(m->arch, arch, sizeof(m->arch) - 1);
        } else if (vtype == GGFT_STRING && strcmp(key, "general.name") == 0) {
            char nm[128];
            if (read_str(f, nm, sizeof(nm)) != 0) goto fail;
            strncpy(m->gen_name, nm, sizeof(m->gen_name) - 1);
        } else if (vtype == GGFT_UINT32 && strcmp(key, "general.alignment") == 0) {
            if (read_u32(f, &align) != 0) goto fail;
        } else if (skip_value(f, vtype) != 0) {
            fprintf(stderr, "gguf: bad KV at entry %llu (key=%s type=%u)\n",
                    (unsigned long long)i, key, vtype);
            goto fail;
        }
    }

    /* Tensor table. */
    m->tensors = (gguf_tensor_t *)calloc(m->tensor_count, sizeof(*m->tensors));
    if (!m->tensors) goto fail;

    for (uint64_t i = 0; i < m->tensor_count; i++) {
        gguf_tensor_t *t = &m->tensors[i];
        uint32_t nd;
        if (read_str(f, t->name, sizeof(t->name)) != 0) goto fail;
        if (read_u32(f, &nd) != 0 || nd > GGUF_MAX_DIMS) {
            fprintf(stderr, "gguf: bad dim count for %s\n", t->name);
            goto fail;
        }
        t->n_dims = nd;
        for (uint32_t d = 0; d < nd; d++) {
            if (read_u64(f, &t->dims[d]) != 0) goto fail;
        }
        if (read_u32(f, &t->type) != 0 || read_u64(f, &t->offset) != 0) goto fail;
    }

    /* Data section base: align_up(end of tensor table, alignment), matching
     * llama.cpp gguf.cpp ("we require the data section to be aligned"). */
    if (align == 0 || (align & (align - 1)) != 0) {
        fprintf(stderr, "gguf: general.alignment %u is not a power of 2\n", align);
        goto fail;
    }
    {
        long long pos;
#ifdef _WIN32
        pos = _ftelli64(f);
#else
        pos = ftell(f);
#endif
        if (pos < 0) goto fail;
        m->alignment = align;
        m->data_base = (uint64_t)((pos + (long long)align - 1) & ~((long long)align - 1));
    }

    /* Exact byte sizes from offsets: sort indices by offset, size[i] is the
     * gap to the next tensor. The last tensor in offset order has no
     * successor, so estimate it from its ggml type (exact for the common
     * types; <=64B alignment padding makes every other size exact). */
    {
        uint64_t *idx = (uint64_t *)malloc(m->tensor_count * sizeof(*idx));
        if (!idx) goto fail;
        for (uint64_t i = 0; i < m->tensor_count; i++) idx[i] = i;
        /* insertion sort: offsets are already nearly sorted in file order */
        for (uint64_t i = 1; i < m->tensor_count; i++) {
            uint64_t v = idx[i];
            uint64_t j = i;
            while (j > 0 && m->tensors[idx[j - 1]].offset > m->tensors[v].offset) {
                idx[j] = idx[j - 1];
                j--;
            }
            idx[j] = v;
        }
        for (uint64_t i = 0; i < m->tensor_count; i++) {
            gguf_tensor_t *t = &m->tensors[idx[i]];
            if (i + 1 < m->tensor_count) {
                t->size_bytes = m->tensors[idx[i + 1]].offset - t->offset;
            } else {
                uint64_t n = gguf_numel(t);
                switch (t->type) {
                case 0:  t->size_bytes = n * 4; break;              /* F32 */
                case 1:  t->size_bytes = n * 2; break;              /* F16 */
                case 8:  t->size_bytes = ((n + 31) / 32) * 34; break; /* Q8_0 */
                case 12: t->size_bytes = ((n + 255) / 256) * 144; break; /* Q4_K */
                case 14: t->size_bytes = ((n + 255) / 256) * 210; break; /* Q6_K */
                default: t->size_bytes = n * 2; break;              /* ~F16 est. */
                }
            }
        }
        free(idx);
    }

    m->n_tensors = (size_t)m->tensor_count;
    fclose(f);
    *out = m;
    return 0;

fail:
    free(m->tensors);
    free(m);
    fclose(f);
    return -1;
}

void gguf_close(gguf_model_t *m) {
    if (!m) return;
    free(m->tensors);
    free(m);
}