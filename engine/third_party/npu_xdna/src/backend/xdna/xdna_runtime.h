#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int ok;
    char message[512];
    char device_name[128];
    char xclbin_path[512];
    char uuid[64];
    int kernels_found;
} npu_xdna_smoke_result_t;

/* Real XRT runtime smoke test:
 * - dynamically loads xrt_coreutil.dll
 * - opens NPU device (index 0)
 * - runs BO alloc/map/sync roundtrip
 * - optionally loads an xclbin file (if path provided)
 * - closes handles
 * Returns 0 on API call completion (see result.ok/message). */
int npu_xdna_smoke(const char *xclbin_path, npu_xdna_smoke_result_t *out);

/* Real NPU activity test.
 * Runs xrt-smi validate --run <test> (latency|throughput|all).
 * This actually executes work on the NPU. */
int npu_xdna_validate(const char *test, int timeout_ms, npu_xdna_smoke_result_t *out);

/* Back-compat: latency test. */
int npu_xdna_validate_latency(int timeout_ms, npu_xdna_smoke_result_t *out);


/* Generic kernel execution (real XRT C API).
 * Loads xclbin, opens kernel by name, allocates one BO arg, sets args,
 * starts run and waits. Intended for custom Phoenix xclbins. */
typedef struct {
    int ok;
    char message[512];
    char kernel_name[128];
    unsigned int ert_cmd_state; /* 4=COMPLETED typical */
} npu_xdna_kernel_result_t;

int npu_xdna_run_kernel(const char *xclbin_path, const char *kernel_name,
                        unsigned int iterations, npu_xdna_kernel_result_t *out);

/* Run a MLIR-AIE style matrix-multiply kernel (Phoenix/NPU).
 * The instruction stream is loaded from instr_bin_path and passed as a BO,
 * followed by the A/B/C buffer BOs.  Data is compared with a CPU reference
 * when verify != 0.  Returns 0 on API completion; check out->ok. */
typedef struct {
    int ok;
    char message[512];
    char kernel_name[128];
    unsigned int ert_cmd_state;
    double npu_ms;
    int mismatches;
} npu_xdna_gemm_result_t;

int npu_xdna_run_gemm_i16(const char *xclbin_path,
                          const char *instr_bin_path,
                          const char *kernel_name,
                          int M, int K, int N,
                          int verify,
                          npu_xdna_gemm_result_t *out);

/* --- Persistent GEMM context (C++ XRT bridge, preferred on Windows/NPU) ---
 * Keeps device/xclbin/hw_context/kernel/BOs alive across calls (critical for LLM
 * where hundreds of matmuls run per token). Implemented in xdna_bridge.cpp via
 * xrt::device::register_xclbin + xrt::hw_context + xrt::kernel (the C-API
 * xrtDeviceLoadXclbin* is not supported by this driver/XRT build). */
typedef struct npu_xdna_gemm_ctx npu_xdna_gemm_ctx_t;

int npu_xdna_gemm_ctx_create(const char *xclbin_path,
                             const char *instr_bin_path,
                             const char *kernel_name,
                             int maxM, int maxK, int maxN,
                             npu_xdna_gemm_ctx_t **out_ctx,
                             char *err, size_t errsz);

int npu_xdna_gemm_ctx_run(npu_xdna_gemm_ctx_t *ctx,
                          const int16_t *A, const int16_t *B, int32_t *C_out,
                          int M, int K, int N, int verify,
                          npu_xdna_gemm_result_t *out);

void npu_xdna_gemm_ctx_destroy(npu_xdna_gemm_ctx_t *ctx);

/* One-shot convenience: create context, run once, destroy. */
int npu_xdna_run_gemm_xrt(const char *xclbin_path,
                          const char *instr_bin_path,
                          const char *kernel_name,
                          int M, int K, int N,
                          int verify,
                          npu_xdna_gemm_result_t *out);

/* --- int8 GEMV / small-M matmul context (Phase 3.1 skeleton kernel) ---------
 * Datapath: A [M,K] int8 row-major x B [N,K] int8 col-major -> C [M,N] int32.
 * Weights column-major ([N,K], each out-channel contiguous over K), matching
 * the prepack contract in docs/ARCHIVE.md. Same XRT ABI as the
 * i16 GEMM ctx (opcode/instr/ninst/A/B/C). */
typedef struct npu_xdna_gemv_i8_ctx npu_xdna_gemv_i8_ctx_t;

int npu_xdna_gemv_i8_ctx_create(const char *xclbin_path,
                                const char *instr_bin_path,
                                const char *kernel_name,
                                int maxM, int maxK, int maxN,
                                npu_xdna_gemv_i8_ctx_t **out_ctx,
                                char *err, size_t errsz);

/* Static-B variant: if B_static != nullptr (b_bytes > 0), the prepacked weight
 * block [maxN x maxK] is uploaded into bo_b once at create time; subsequent
 * npu_xdna_gemv_i8_ctx_run() calls must pass B == nullptr and skip per-call
 * weight traffic. With B_static == nullptr this is identical to
 * npu_xdna_gemv_i8_ctx_create(). */
int npu_xdna_gemv_i8_ctx_create_with_b(const char *xclbin_path,
                                       const char *instr_bin_path,
                                       const char *kernel_name,
                                       int maxM, int maxK, int maxN,
                                       const int8_t *B_static, size_t b_bytes,
                                       npu_xdna_gemv_i8_ctx_t **out_ctx,
                                       char *err, size_t errsz);

int npu_xdna_gemv_i8_ctx_run(npu_xdna_gemv_i8_ctx_t *ctx,
                             const int8_t *A, const int8_t *B, int32_t *C_out,
                             int M, int K, int N, int verify,
                             npu_xdna_gemm_result_t *out);

void npu_xdna_gemv_i8_ctx_destroy(npu_xdna_gemv_i8_ctx_t *ctx);

/* --- Shared device context (Phase 3.4 step 3) ---------------------------------
 * One npu_xdna_dev_ctx_t per xclbin+kernel shape owns the expensive XRT state:
 * device, hw_context, kernel, instruction BO and the shared A/C scratch BOs.
 * Lightweight weight objects (npu_xdna_weight_bo_t) each own only their bo_b
 * (HOST_ONLY, synced once at load time), so loading ~100 prepacked tensors no
 * longer needs ~100 hw_contexts (WDDM caps them at roughly 16-32 per process).
 *
 * Threading: npu_xdna_dev_ctx_run() serializes on an internal mutex, so a single
 * dev ctx may be shared by several weight objects and called from any thread;
 * concurrent runs on the same ctx are safe but not faster (one NPU queue). */
typedef struct npu_xdna_dev_ctx npu_xdna_dev_ctx_t;
typedef struct npu_xdna_weight_bo npu_xdna_weight_bo_t;

int npu_xdna_dev_ctx_create(const char *xclbin_path,
                            const char *instr_bin_path,
                            const char *kernel_name,
                            int maxM, int maxK, int maxN,
                            npu_xdna_dev_ctx_t **out_ctx,
                            char *err, size_t errsz);

/* Refcounted release; the XRT state is destroyed when the count reaches 0. */
void npu_xdna_dev_ctx_retain(npu_xdna_dev_ctx_t *ctx);
int npu_xdna_dev_ctx_release(npu_xdna_dev_ctx_t *ctx);

/* Upload one prepacked weight block [N,K] int8 (row-major, N*K bytes) into its
 * own bo_b. The block is synced TO_DEVICE exactly once here; run() never
 * touches it again (zero weight traffic in the hot path). */
int npu_xdna_weight_bo_create(npu_xdna_dev_ctx_t *dev,
                              const int8_t *B, size_t b_bytes,
                              int K, int N,
                              npu_xdna_weight_bo_t **out_w,
                              char *err, size_t errsz);

/* Like npu_xdna_weight_bo_create() but for prepack v2 expert blocks: B is the
 * whole [E][N][K] concatenation (b_bytes must equal (size_t)E*K*N). K/N stay
 * per-expert so capacity checks and the P3c multi-B kernel ABI (B base +
 * ids[s]*N*K, appendix A.4 of docs/ARCHIVE.md) keep working.
 * One BO per v2 entry - never one per expert. */
int npu_xdna_weight_bo_create_v2(npu_xdna_dev_ctx_t *dev,
                                 const int8_t *B, size_t b_bytes,
                                 int K, int N, int E,
                                 npu_xdna_weight_bo_t **out_w,
                                 char *err, size_t errsz);

/* P1.1: upload a paired gate+up v2 bank as ONE interleaved BO:
 * expert e occupies [e*2*N*K, (e+1)*2*N*K) with gate(N*K) first and up(N*K)
 * second. Bg and Bu are the separate [E][N][K] host blocks (b_bytes each =
 * E*K*N). Device memory is identical to two separate v2 BOs; the interleaved
 * layout lets the fused kernel bind ONE 2*N*K sub-BO per slot and keep the
 * proven 6-buffer ABI (A, B0..B{maxE-1}, C). */
int npu_xdna_weight_bo_create_v2_pair(npu_xdna_dev_ctx_t *dev,
                                      const int8_t *Bg, const int8_t *Bu,
                                      size_t b_bytes_each,
                                      int K, int N, int E,
                                      npu_xdna_weight_bo_t **out_w,
                                      char *err, size_t errsz);

/* --- Packed uint4 N-pair weights (option 3, pack=u4n) -----------------------
 * Same APIs as the int8 create/v2/sub family, but the weight bytes are packed
 * per-channel symmetric uint4 N-pairs: per expert [N/2][K] bytes, byte (p,k)
 * holds low nibble = channel 2p and high nibble = channel 2p+1 as offset-binary
 * u = q+8 (q in [-7,7]). Sizes: single K*(N/2), v2 E*K*(N/2), pair BO keeps
 * the interleaved [E][gate(mat)|up(mat)] layout with mat = K*(N/2); sub views
 * are K*(N/2) and 2*K*(N/2) = K*N bytes. */
int npu_xdna_weight_bo_create_u4n(npu_xdna_dev_ctx_t *dev,
                                  const int8_t *B, size_t b_bytes,
                                  int K, int N,
                                  npu_xdna_weight_bo_t **out_w,
                                  char *err, size_t errsz);
int npu_xdna_weight_bo_create_v2_u4n(npu_xdna_dev_ctx_t *dev,
                                     const int8_t *B, size_t b_bytes,
                                     int K, int N, int E,
                                     npu_xdna_weight_bo_t **out_w,
                                     char *err, size_t errsz);
int npu_xdna_weight_bo_create_v2_pair_u4n(npu_xdna_dev_ctx_t *dev,
                                          const int8_t *Bg, const int8_t *Bu,
                                          size_t b_bytes_each,
                                          int K, int N, int E,
                                          npu_xdna_weight_bo_t **out_w,
                                          char *err, size_t errsz);
int npu_xdna_weight_bo_sub_u4n(npu_xdna_dev_ctx_t *dev,
                               npu_xdna_weight_bo_t *parent,
                               size_t offset_bytes, int K, int N,
                               npu_xdna_weight_bo_t **out_w,
                               char *err, size_t errsz);
int npu_xdna_weight_bo_sub_pair_u4n(npu_xdna_dev_ctx_t *dev,
                                    npu_xdna_weight_bo_t *parent,
                                    size_t offset_bytes, int K, int N,
                                    npu_xdna_weight_bo_t **out_w,
                                    char *err, size_t errsz);

/* Lightweight weight view on top of an existing weight BO: bo_b becomes
 * xrt::bo(*parent->bo_b, K*N, offset_bytes) - a sub-buffer sharing the parent's
 * physical pages and memory group. No copy, no sync (the parent was synced
 * TO_DEVICE once at load time; B is read-only in run()). The view does not own
 * the underlying memory: destroy views before the parent BO.
 * Host-side mechanism for P3c multi-slot dispatch: one v2 [E_total][N][K] BO,
 * per-expert sub-BO views at e*N*K offsets - no TXN patching, no extra uploads. */
int npu_xdna_weight_bo_sub(npu_xdna_dev_ctx_t *dev,
                           npu_xdna_weight_bo_t *parent,
                           size_t offset_bytes, int K, int N,
                           npu_xdna_weight_bo_t **out_w,
                           char *err, size_t errsz);

/* Like npu_xdna_weight_bo_sub() but the view covers BOTH halves of a paired
 * gate+up bank: 2*K*N bytes at offset_bytes (expert e at e*2*K*N). */
int npu_xdna_weight_bo_sub_pair(npu_xdna_dev_ctx_t *dev,
                                npu_xdna_weight_bo_t *parent,
                                size_t offset_bytes, int K, int N,
                                npu_xdna_weight_bo_t **out_w,
                                char *err, size_t errsz);

void npu_xdna_weight_bo_destroy(npu_xdna_weight_bo_t *w);

/* Run one GEMV through the shared dev ctx: C[m,n] = sum_k A[m,k]*W[n*K+k].
 * M must be <= maxM (rows M..maxM-1 of bo_a are zero-padded by the bridge).
 * Returns 0 on API completion; check out->ok. */
int npu_xdna_dev_ctx_run(npu_xdna_dev_ctx_t *dev,
                         npu_xdna_weight_bo_t *w,
                         const int8_t *A, int32_t *C_out,
                         int M, int K, int N,
                         npu_xdna_gemm_result_t *out);

/* --- P3c (MoE mb8): full-ELF + scratchpad multi-B GEMV -----------------------
 * mb8 kernels are compiled as full ELF (not xclbin+insts) because the xclbin/
 * hrx path rejects scratchpad params. Runtime expert selection patches B DMA BD
 * base addresses via addr-kind scratchpad slots (e_id_0..e_id_{maxE-1}).
 *   - elf_path:    <stem>.elf
 *   - params_path: <stem>.params.txt (aiecc --get-scratchpad-parameters)
 *   - kernel_name: runtime sequence name, e.g. "mb8:sequence"
 * A/C scratch is sized for [maxM,maxK] and [maxM,maxE*maxN] (slot-major). */
int npu_xdna_dev_ctx_create_elf(const char *elf_path,
                                const char *params_path,
                                const char *kernel_name,
                                int maxM, int maxK, int maxN, int maxE,
                                npu_xdna_dev_ctx_t **out_ctx,
                                char *err, size_t errsz);

/* Run mb8: selects e_sel experts (ids[0..e_sel-1], values in [0,E_total)).
 * C_out receives slot-major int32: C[m, s*maxN + n] = GEMV(A[m], B[ids[s]]).
 * Unused slots (s>=e_sel) are clamped to ids[e_sel-1] for valid DMA but their
 * output should be ignored by the caller. */
int npu_xdna_dev_ctx_run_mb8(npu_xdna_dev_ctx_t *dev,
                             npu_xdna_weight_bo_t *w,
                             const int8_t *A, int32_t *C_out,
                             int M, int K, int N,
                             const int32_t *expert_ids, int e_sel,
                             npu_xdna_gemm_result_t *out);

/* --- P3c-3 section B: xclbin+insts multi-slot GEMV (no scratchpad) ----------
 * 4-slot kernel (gemv_mslot.py): A shared, one B arg per slot (sub-BO view of a
 * v2 [E][N][K] parent BO), slot-major C [M, maxE*N]. Expert selection is
 * host-side (pick which sub-BO to bind per slot) - no TXN patching, no ELF.
 *
 * NOTE (bringup risk): buffer args are A,B0..B{maxE-1},C => C is buffer arg
 * index maxE (6th when maxE==4). Firmware folds DDR addr offset for only the
 * first 5 buffer args; the compiled insts must fold C themselves. Verify on HW
 * early (see ARCHIVE.md section B notes). */
int npu_xdna_dev_ctx_create_mslot(const char *xclbin_path,
                                  const char *insts_path,
                                  const char *kernel_name,
                                  int maxM, int maxK, int maxN, int maxE,
                                  npu_xdna_dev_ctx_t **out_ctx,
                                  char *err, size_t errsz);

/* Run mslot: b_slots[s] is the weight BO (or sub-BO) for slot s, s in [0,n_slots).
 * C_out receives slot-major int32 [M, n_slots*N] (n_slots must equal dev->maxE). */
int npu_xdna_dev_ctx_run_mslot(npu_xdna_dev_ctx_t *dev,
                               npu_xdna_weight_bo_t *const *b_slots,
                               int n_slots,
                               const int8_t *A, int32_t *C_out,
                               int M, int K, int N,
                               npu_xdna_gemm_result_t *out);

/* --- per-slot-A int4 mslot GEMV (gemv_int4_mslot_perslot.py) ----------------
 * Same 6-buffer ABI and slot-major C as run_mslot, but A is [maxE, M, K] int8
 * (one activation slice per slot). Used for decode ffn_down_exps where every
 * expert slot has its own activation column (rb>1). */
int npu_xdna_dev_ctx_create_mslot_perslot(const char *xclbin_path,
                                          const char *insts_path,
                                          const char *kernel_name,
                                          int maxM, int maxK, int maxN, int maxE,
                                          npu_xdna_dev_ctx_t **out_ctx,
                                          char *err, size_t errsz);

int npu_xdna_dev_ctx_run_mslot_perslot(npu_xdna_dev_ctx_t *dev,
                                       npu_xdna_weight_bo_t *const *b_slots,
                                       int n_slots,
                                       const int8_t *A_slots, int32_t *C_out,
                                       int M, int K, int N,
                                       npu_xdna_gemm_result_t *out);

/* --- P1.1 fused gate+up mslot GEMV (gemv_mslot_gateup.py) -------------------
 * Same topology and 6-buffer ABI as mslot: A, B0..B{maxE-1}, C. Each B slot is
 * ONE 2*N*K view of an interleaved pair BO (gate half then up half) created
 * with npu_xdna_weight_bo_create_v2_pair() / bound with _sub_pair(). C_out
 * receives slot-major int32 [M, n_slots*2N]: slot s has gate at
 * [s*2N, s*2N+N) and up at [s*2N+N, (s+1)*2N). */
int npu_xdna_dev_ctx_create_mslot_gateup(const char *xclbin_path,
                                         const char *insts_path,
                                         const char *kernel_name,
                                         int maxM, int maxK, int maxN, int maxE,
                                         npu_xdna_dev_ctx_t **out_ctx,
                                         char *err, size_t errsz);

int npu_xdna_dev_ctx_run_mslot_gateup(npu_xdna_dev_ctx_t *dev,
                                      npu_xdna_weight_bo_t *const *b_slots,
                                      int n_slots,
                                      const int8_t *A, int32_t *C_out,
                                      int M, int K, int N,
                                      npu_xdna_gemm_result_t *out);

/* --- unified single-PDI int4 MoE kernel (gemv_int4_unified.py) -------------
 * One xclbin/PDI + two instruction streams (gateup and down) on one
 * hw_context. Compiled for maxM=16, maxE=8 (4 columns x 2 experts time-muxed
 * by host-patched B-arg DDR_PATCH addends). The returned dev ctx is driven by
 * npu_xdna_dev_ctx_run_unified_gateup8() and
 * npu_xdna_dev_ctx_run_unified_down8(), which pass one parent expert-bank BO
 * per column (B0..B3) plus 8 per-slot expert byte offsets. */
int npu_xdna_dev_ctx_create_mslot_unified(const char *xclbin_path,
                                          const char *gateup_inst_path,
                                          const char *down_inst_path,
                                          const char *kernel_name,
                                          int maxM,
                                          int guK, int guN,
                                          int dnK, int dnN,
                                          int maxE,
                                          npu_xdna_dev_ctx_t **out_ctx,
                                          char *err, size_t errsz);

/* maxE=8 time-mux launches. slot_offsets[8] are byte offsets of each slot's
 * expert inside b_parent (gateup: expert stride = K*N bytes pair bank;
 * down: K*N/2 bytes). gateup A is [M,K]; down A_slots is [8][M*K] int8.
 * C_out is [M][8*2*N] (gateup: per slot gate|up) or [M][8*N] (down) int32. */
int npu_xdna_dev_ctx_run_unified_gateup8(npu_xdna_dev_ctx_t *dev,
                                         npu_xdna_weight_bo_t *b_parent,
                                         const uint64_t *slot_offsets,
                                         const int8_t *A, int32_t *C_out,
                                         int M, int K, int N,
                                         npu_xdna_gemm_result_t *out);

int npu_xdna_dev_ctx_run_unified_down8(npu_xdna_dev_ctx_t *dev,
                                       npu_xdna_weight_bo_t *b_parent,
                                       const uint64_t *slot_offsets,
                                       const int8_t *A_slots, int32_t *C_out,
                                       int M, int K, int N,
                                       npu_xdna_gemm_result_t *out);

/* Slot count of an mslot/mb8 dev ctx (0 for plain xclbin or null dev). Callers
 * use it to size slot-major C [maxM, maxE*N] before run_mslot()/run_mb8(), or
 * [maxM, maxE*2N] before run_mslot_gateup(). */
int npu_xdna_dev_ctx_max_e(const npu_xdna_dev_ctx_t *dev);

/* Returns 1 when dev is the unified single-PDI maxE=8 MoE context (caller
 * must use run_unified_gateup8 / run_unified_down8 instead of the legacy
 * slot-per-B run_mslot_gateup / run_mslot_perslot entry points). */
int npu_xdna_dev_ctx_is_unified(const npu_xdna_dev_ctx_t *dev);

#ifdef __cplusplus
}
#endif





