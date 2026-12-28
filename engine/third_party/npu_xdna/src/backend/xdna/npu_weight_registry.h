#pragma once
/* Phase 3.4 step 3b: NPU weight registry.
 *
 * Loads the prepacked int8 weights produced by src/runtime/prepack.c (Phase 3.2)
 * from a directory and keeps them addressable by GGUF tensor name, so the
 * ggml-npu backend can answer supports_op()/graph_compute() without touching
 * the filesystem in the hot path:
 *
 *   <name>.bin    int8 weights, [N][K] row-major (output channel n contiguous)
 *   <name>.scale  fp32 per output channel, N values (native little-endian)
 *   <name>.meta   key=value text: K=, N=, quant_src=Q4_K|Q6_K, tile_m=, tile_n=
 *
 * Prepack v2 (P3b, docs/ARCHIVE.md appendix A): 3D MoE expert
 * tensors are stored as ONE triple per tensor with all experts concatenated:
 *
 *   <name>.bin    int8 [E][N][K]; expert e at byte e*N*K (v1 layout inside)
 *   <name>.scale  fp32 [E][N]
 *   <name>.meta   K=, N=, E=, quant_src=, tile_m=, tile_n=, v=2
 *
 * A v2 entry reports its expert count in `E` (> 0); `weights`/`scales` then
 * address the whole block and expert e's matrix is weights + (size_t)e*N*K /
 * scales + (size_t)e*N. For every v2 entry with E > 1 the registry also
 * registers read-only per-expert aliases "<base>_e<id>" (find() resolves them;
 * they report E == 0 and address a single expert matrix) so existing v1-style
 * call sites keep working during the transition. upload_all() creates ONE BO
 * per v2 entry, never one per expert.
 *
 * The registry owns the host copies of weights and scales for the lifetime of
 * the model. npu_weight_registry_upload_all() / npu_weight_registry_upload_shape()
 * additionally create one npu_xdna_weight_bo_t per entry on a dev ctx (weights
 * synced to the device exactly once); after that the hot path never reads these
 * files again. upload_shape() is used when different (K,N) shapes live on
 * different xclbin/dev ctx objects.
 *
 * Threading: load/destroy are single-threaded setup operations; find() is
 * read-only and safe from any thread while the registry lives. */

#include <stddef.h>
#include <stdint.h>

#include "backend/xdna/xdna_runtime.h" /* npu_xdna_dev_ctx_t, npu_xdna_weight_bo_t */

#ifdef __cplusplus
extern "C" {
#endif

#define NPU_WEIGHT_MAX_NAME 192
#define NPU_WEIGHT_MAX_QUANT_SRC 8

/* One parsed prepacked tensor. Memory is owned by the registry; entries stay
 * valid until npu_weight_registry_destroy(). weight_bo is set by
 * npu_weight_registry_upload_all() and stays NULL until then (or if upload was
 * never called).
 *
 * Budget-skipped entries (see npu_weight_registry_load_budgeted()) are
 * metadata-only: weights == scales == NULL, no per-expert alias views exist.
 * After npu_weight_registry_release_host_weights() the same holds for every
 * entry whose weight_bo is set: its host int8 copy is freed and weights becomes
 * NULL (scales stay resident - the dequant epilogue reads them per token). */
typedef struct npu_weight_entry {
    char  name[NPU_WEIGHT_MAX_NAME];   /* base name without extension */
    int   K;                           /* from .meta, > 0 (per expert for v2) */
    int   N;                           /* from .meta, > 0 (per expert for v2) */
    int   E;                           /* prepack v2: expert count (> 0); 0 = plain matrix.
                                        * Per-expert alias views report E == 0. */
    char  quant_src[NPU_WEIGHT_MAX_QUANT_SRC]; /* "Q4_K" / "Q6_K" (informational) */
    float *scales;                     /* [N] fp32 per output channel; v2: [E][N] block */
    int8_t *weights;                   /* [N*K] int8 (or [N/2*K] packed uint4 if int4=1),
                                        * row-major over N; v2: [E][N][K] (or [E][N/2][K]) */
    int   int4;                        /* 0 = int8 per-channel; 1 = packed uint4 N-pair
                                        * (meta "pack=u4n": [N/2][K] bytes per expert,
                                        * low nibble channel 2*p, high 2*p+1, u=q+8) */
    npu_xdna_weight_bo_t *weight_bo;   /* owned by the registry after upload_all() */
    /* P1.1 paired gate+up BO layout (0 = plain [E][N][K] layout; for int4 the
     * matrix size is K*N/2 packed bytes):
     * expert e starts at weight_bo byte e*expert_stride + weight_offset.
     * A paired gate/up entry shares ONE interleaved [E][gate(mat)|up(mat)] BO:
     * expert_stride = 2*mat, gate weight_offset = 0, up weight_offset = mat. */
    size_t expert_stride;              /* bytes between experts in weight_bo; 0 => mat */
    size_t weight_offset;              /* byte offset of this entry's expert 0 */
    int   pending_load;                /* 1 = streaming load: payload not read yet,
                                        * in-budget entry that will be uploaded */
} npu_weight_entry_t;

typedef struct npu_weight_registry npu_weight_registry_t;

/* Scan `dir` for *.meta files and parse every entry. Returns 0 on success.
 * Fails (non-zero, message in err) on: dir not scannable, no .meta files,
 * malformed/missing K/N, file size mismatch vs meta, duplicate base name, or
 * an unreadable .bin/.scale. On failure the registry is freed and *out_reg is
 * left NULL. */
int npu_weight_registry_load(const char *dir,
                             npu_weight_registry_t **out_reg,
                             char *err, size_t errsz);

/* Budgeted variant of npu_weight_registry_load(): at most `max_int8_bytes`
 * bytes of int8 weight data (K*N*E per entry) are read from .bin files. Entries
 * are considered in natural load order (non-blk tensors first, then blk.* by
 * numeric layer index - NOT lexicographic, where blk.10 would sort before
 * blk.2); once the running total would exceed the budget, loading stops: this
 * entry and every later one stays metadata-only (weights == scales == NULL, no
 * alias views) and is reported as skipped via the out params (any may be NULL).
 * max_int8_bytes == 0 means unlimited (identical to npu_weight_registry_load()).
 * Skipped entries have weight_bo == NULL forever, so supports_op() leaves them
 * on the CPU. */
int npu_weight_registry_load_budgeted(const char *dir,
                                      size_t max_int8_bytes,
                                      npu_weight_registry_t **out_reg,
                                      size_t *out_loaded_entries,
                                      uint64_t *out_loaded_bytes,
                                      size_t *out_skipped_entries,
                                      uint64_t *out_skipped_bytes,
                                      char *err, size_t errsz);

/* Streaming variant of npu_weight_registry_load_budgeted(): load only parses
 * .meta and validates .bin/.scale sizes; each entry's payload is read from disk
 * on first upload (npu_weight_registry_upload_*), uploaded to its BO, and then
 * released by the normal *free_after_upload* path. Keeps host RAM peak at ~1
 * tensor instead of the full model size during init, so Windows does not page
 * the weight BOs out while allocating them. find()/supports_op() calls must
 * not require e->weights/e->scales before upload; after upload those fields
 * follow the usual release_host_weights() rules. */
int npu_weight_registry_load_budgeted_streaming(const char *dir,
                                                size_t max_int8_bytes,
                                                npu_weight_registry_t **out_reg,
                                                size_t *out_loaded_entries,
                                                uint64_t *out_loaded_bytes,
                                                size_t *out_skipped_entries,
                                                uint64_t *out_skipped_bytes,
                                                char *err, size_t errsz);

/* On-the-fly variant of load_budgeted_streaming(): no prepack directory is
 * needed. `gguf_path` is the same GGUF file passed to llama.cpp (first shard;
 * as with the offline prepack tool, all prepacked tensors must live in that
 * file). Only the GGUF tensor table is parsed at load time; each in-budget
 * entry is prepacked directly from the GGUF into a per-tensor host buffer on
 * its first upload (npu_weight_registry_upload_*), then released by the normal
 * free_after_upload path exactly like dir streaming. `int4` mirrors
 * `npu-engine prepack --int4`: 3D expert tensors whose source type is not
 * Q6_K use packed u4n [E][N/2][K], 2D/Q6_K stay int8. Tensor eligibility,
 * natural load order, budget statistics and entry layout are identical to an
 * offline prepack directory built with the matching --int4 setting. */
int npu_weight_registry_load_gguf_streaming(const char *gguf_path,
                                            int int4,
                                            size_t max_int8_bytes,
                                            npu_weight_registry_t **out_reg,
                                            size_t *out_loaded_entries,
                                            uint64_t *out_loaded_bytes,
                                            size_t *out_skipped_entries,
                                            uint64_t *out_skipped_bytes,
                                            char *err, size_t errsz);

void npu_weight_registry_destroy(npu_weight_registry_t *reg);

/* Free the host int8 weight copies (w_buf) of every entry that already has a
 * weight_bo: after the BO memcpy the registry copy is dead weight (~1x model
 * size in anonymous RAM). Scales stay resident. Alias views of uploaded entries
 * get weights == NULL as well. Entries without a BO (budget-skipped or not yet
 * uploaded) keep their buffers, so this is safe to call repeatedly and before
 * any later find()/upload() that only needs metadata. Call once after all
 * uploads succeeded; the registry must not be used for re-upload afterwards. */
void npu_weight_registry_release_host_weights(npu_weight_registry_t *reg);

/* Opt-in streaming variant of the release above, applied inside upload_all()/
 * upload_shape(): right after an entry's BO memcpy succeeds, its w_buf is freed
 * (weights -> NULL, alias views too). This keeps peak dirty host RAM at ~1x
 * budget + the largest single tensor instead of 2x budget during a full upload
 * pass. Default off: tests and tools that read e->weights after upload keep
 * working. Caveat: if a LATER entry in the same upload call fails, rollback
 * destroys BOs but cannot restore already-freed w_bufs; those entries stay
 * weight_bo == NULL (CPU fallback) and must not be re-uploaded. */
void npu_weight_registry_set_free_after_upload(npu_weight_registry_t *reg, bool on);

/* Number of entries and indexed access (order = load order). Counts real
 * entries only; per-expert alias views are not enumerated here. */
size_t npu_weight_registry_count(const npu_weight_registry_t *reg);
const npu_weight_entry_t *npu_weight_registry_get(const npu_weight_registry_t *reg, size_t idx);

/* Lookup by tensor name; NULL when absent. O(1) hash lookup. Resolves both
 * real entry names and v2 per-expert aliases "<base>_e<id>" (the returned
 * view addresses one expert matrix and reports E == 0). */
const npu_weight_entry_t *npu_weight_registry_find(const npu_weight_registry_t *reg, const char *name);

/* P1.1: link a gate/up pair of v2 entries (gate_name/up_name are base names).
 * upload_all()/upload_shape() then upload BOTH entries as ONE interleaved
 * [E][gate(N,K) | up(N,K)] BO instead of two separate BOs (same total device
 * memory). The entries expose expert_stride=2*K*N and weight_offset 0 / K*N so
 * per-expert sub-BO views select either projection. Requires both entries to
 * exist, be v2 with E>0 and share K/N/E. Returns 0 on success; -1 otherwise.
 * Idempotent for the same pair. Call before any upload. */
int npu_weight_registry_pair_entries(npu_weight_registry_t *reg,
                                     const char *gate_name,
                                     const char *up_name,
                                     char *err, size_t errsz);

/* Create one weight BO per entry on `dev` (each weight synced to the device
 * exactly once). Idempotent: entries that already have a weight_bo are skipped.
 * Fails if any entry's K/N exceeds the dev ctx capacity or an upload fails;
 * on failure every BO created by this call is destroyed and its weight_bo reset
 * to NULL (entries uploaded by earlier calls keep theirs). */
int npu_weight_registry_upload_all(npu_weight_registry_t *reg,
                                   npu_xdna_dev_ctx_t *dev,
                                   char *err, size_t errsz);

/* Like upload_all(), but only uploads entries whose (K,N) matches the dev ctx
 * compiled for that shape. Entries of other shapes keep weight_bo == NULL and
 * stay host-resident; supports_op() must not claim them. */
int npu_weight_registry_upload_shape(npu_weight_registry_t *reg,
                                     npu_xdna_dev_ctx_t *dev,
                                     int K, int N,
                                     char *err, size_t errsz);

/* Like upload_shape(), additionally filtering by packing: int4 == 1 uploads
 * only uint4 N-pair entries, int4 == 0 only int8 entries, int4 < 0 accepts
 * both (same as upload_shape()). Needed when an int8 and an int4 dev ctx are
 * created for the same (K,N) shape (mixed Q6_K int8 + expert int4 model). */
int npu_weight_registry_upload_shape_ex(npu_weight_registry_t *reg,
                                        npu_xdna_dev_ctx_t *dev,
                                        int K, int N, int int4,
                                        char *err, size_t errsz);

#ifdef __cplusplus
}
#endif