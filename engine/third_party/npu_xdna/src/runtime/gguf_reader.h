#pragma once
/* Minimal read-only GGUF parser (header + KV metadata + tensor table).
 * Enough for architecture detection, per-tensor shapes/types and exact
 * weight byte sizes (from data offsets). Used by `npu-engine hotops` and,
 * later, by the Phase 3.2 weight-prepack tool. */
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGUF_MAX_DIMS 8
#define GGUF_MAX_TENSORS 4096

typedef struct {
    char     name[192];
    uint32_t n_dims;
    uint64_t dims[GGUF_MAX_DIMS]; /* as stored; 2D matmul weights are [in_features, out_features] */
    uint32_t type;                /* ggml type id (see gguf_type_name) */
    uint64_t offset;              /* data offset relative to tensor-data base */
    uint64_t size_bytes;          /* exact byte size, derived from offsets */
} gguf_tensor_t;

typedef struct {
    char     arch[64];        /* general.architecture (e.g. "qwen2") */
    char     gen_name[128];   /* general.name */
    uint32_t version;         /* GGUF format version (2 or 3) */
    uint64_t tensor_count;
    uint64_t kv_count;
    size_t   n_tensors;       /* <= tensor_count actually loaded */
    gguf_tensor_t *tensors;   /* owned by the model, in file order */
    uint64_t alignment;       /* general.alignment KV (default 32), power of 2 */
    uint64_t data_base;       /* absolute file offset of the tensor data section:
                                 align_up(end of tensor table, alignment);
                                 tensor i lives at data_base + tensors[i].offset */
} gguf_model_t;

/* Open and parse a GGUF file. Returns 0 on success (out is malloc'd), <0 on error. */
int  gguf_open(const char *path, gguf_model_t **out);
void gguf_close(gguf_model_t *m);

/* Static name for a ggml type id ("Q4_K", "F16", ...). Never NULL. */
const char *gguf_type_name(uint32_t type);

/* Product of dims (element count). 0-dim tensors return 1. */
uint64_t gguf_numel(const gguf_tensor_t *t);

#ifdef __cplusplus
}
#endif