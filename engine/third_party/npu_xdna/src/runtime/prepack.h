#pragma once
/* Phase 3.2: GGUF -> NPU int8 weight prepack tool.
 *
 * Converts every supported 2D matmul tensor of a GGUF model into the
 * prepacked format consumed by the int8 GEMV/GEMM NPU kernels
 * (docs/ARCHIVE.md section 6). Supported quant types:
 * Q4_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_XS.
 *
 * 2D tensors always map to one <name>.{bin,scale,meta} triple (v1 layout):
 *
 *   <name>.bin    int8 weights, [N][K] row-major: output channel n is a
 *                 contiguous run of K elements; each column starts at a
 *                 64-byte boundary (guaranteed by K % 256 == 0)
 *   <name>.scale  fp32 per output channel, s_n = max|w[:,n]| / 127
 *                 (symmetric int8; w_q = round(w / s_n))
 *   <name>.meta   key=value text: K, N, quant_src, tile_m, tile_n
 *
 * 3D MoE expert tensors [K, N, E] use the v2 layout by default (P3b, see
 * docs/ARCHIVE.md appendix A): ONE triple per tensor with
 * all experts concatenated expert-major, so a whole layer projection is a
 * single contiguous BO:
 *
 *   <name>.bin    int8 [E][N][K]; expert e starts at byte e*N*K and keeps
 *                 the v1 [N][K] layout inside (bit-identical to the v1
 *                 per-expert file of the same expert)
 *   <name>.scale  fp32 [E][N]; expert e channel n at float offset e*N + n
 *   <name>.meta   K, N, E, quant_src, tile_m, tile_n plus "v=2"
 *
 * --expert-v1 restores the legacy behavior: per-expert <name>_e<id>.* file
 * sets (one triple per expert). npu_prepack_migrate_v1() converts an existing
 * v1 directory to v2 by pure file concatenation (no model re-read).
 *
 * Dequantization is a bit-exact C port of ggml-quants.c (Q4_K/Q6_K) and the
 * fp16->fp32 converter from ggml-impl.h. --selftest cross-checks the port
 * against a prebuilt ggml.dll (LoadLibrary + GetProcAddress). */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *model_path; /* input GGUF file */
    const char *out_dir;    /* output directory for .bin/.scale/.meta files */
    int selftest;           /* also verify dequant port against ggml.dll */
    const char *ggml_dll;   /* path to prebuilt ggml.dll (selftest) */
    const char *only;       /* substring filter on tensor name (NULL = all) */
    int expert_v1;          /* 0 (default): 3D tensors -> one v2 [E][N][K] block;
                             * 1: legacy per-expert <name>_e<id>.* file sets   */
    int int4;               /* 0 (default): int8 per-channel [N][K] for all tensors;
                             * 1: 3D expert tensors whose source quant type is not
                             * Q6_K are packed as per-channel symmetric int4 (qmax 7),
                             * offset-binary nibbles u=q+8 in N pairs: [E][N/2][K]
                             * bytes (low nibble channel 2*p, high 2*p+1), meta adds
                             * "pack=u4n"; 2D/Q6_K tensors stay int8. */
} npu_prepack_opts_t;

/* Run the prepack tool. Returns 0 on success, <0 on error. */
int npu_prepack_run(const npu_prepack_opts_t *opts);

/* Migrate a v1 prepack directory in place: every group of <base>_e<id>.*
 * triples is concatenated (id order) into one v2 <base>.{bin,scale,meta}
 * with E=/v=2 meta. Pure file concat - the GGUF model is not read and no
 * requantization happens, so results are bit-identical to a fresh v2 run.
 * Original _e<id> files are left in place (the registry ignores them once
 * <base>.meta exists). Returns 0 on success, <0 on error. */
int npu_prepack_migrate_v1(const char *dir);

/* On-the-fly prepack: read one tensor slice directly from the GGUF file
 * (absolute file offset data_off = data_base + tensor.offset) and write the
 * exact same payload bytes that offline prepack v2 would emit into caller
 * memory: out_weights is [E][N][K] int8 (or [E][N/2][K] packed u4n when
 * int4 != 0), out_scales is [E][N] fp32. `quant_type` is the source ggml
 * type id (Q4_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS); E=1 for a plain 2D matrix.
 * `int4` selects u4n; it is valid only for 3D expert tensors with even N.
 * Buffer sizes (weights_bytes/scales_count) are validated against K/N/E.
 * Returns 0 on success, <0 with a message in err otherwise. */
int npu_prepack_matrix_to_memory(const char *model_path, uint64_t data_off,
                                 uint64_t K, uint64_t N, uint64_t E,
                                 uint32_t quant_type, int int4,
                                 int8_t *out_weights, size_t weights_bytes,
                                 float *out_scales, size_t scales_count,
                                 char *err, size_t errsz);

#ifdef __cplusplus
}
#endif