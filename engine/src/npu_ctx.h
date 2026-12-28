// Single-hw_context XRT driver for the unified e5-small int8 GEMM kernel.
//
// Why engine-local instead of npu_xdna_bridge's dev_ctx: the unified kernel
// (engine/kernels/gemm_i8_unified.py) holds 12 instruction streams on ONE
// xclbin/PDI. The bridge's dev_ctx binds one instruction stream per context;
// loading 4 shape contexts hit the WDDM hw_context cap (5 on the test system)
// and alternating contexts costs ~1.3 ms per launch. This wrapper keeps ONE
// hw_context and selects the per-mode instruction BO per launch (no switch
// tax, same 6-buffer ABI: opcode, instr, ninst, A, B, C).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct NpuWeightHandle {
  int index = -1;
  bool valid() const { return index >= 0; }
};

class NpuUnifiedCtx {
 public:
  NpuUnifiedCtx();
  ~NpuUnifiedCtx();
  NpuUnifiedCtx(const NpuUnifiedCtx&) = delete;
  NpuUnifiedCtx& operator=(const NpuUnifiedCtx&) = delete;

  // Creates device 0 + xclbin + ONE hw_context + kernel + A/C scratch BOs and
  // uploads one instruction stream per entry of instr_paths.
  bool create(const std::string& xclbin_path, const std::vector<std::string>& instr_paths,
              int max_m, int max_k, int max_n, std::string& err);

  // Uploads one int8 weight matrix [N, K] (row-major, N*K bytes) to its own BO.
  bool add_weight(const int8_t* data, size_t bytes, int K, int N, NpuWeightHandle& out,
                  std::string& err);

  // Runs one mode: C[M,N] int32 = A[M,K] int8 * W[N,K]^T int8 (W static BO).
  // M/K/N must match a compiled mode for `instr_index`.
  bool run(int instr_index, NpuWeightHandle w, const int8_t* A, int32_t* C_out, int M, int K,
           int N, double* npu_ms, std::string& err);

  // Same as run(), but returns a host view of the synced C BO instead of
  // copying it into C_out. The view stays valid only until the next
  // run()/run_view() call on this context.
  bool run_view(int instr_index, NpuWeightHandle w, const int8_t* A, const int32_t** C_view,
                int M, int K, int N, double* npu_ms, std::string& err);

  int num_instr() const;
  int num_weights() const;
  size_t weight_bytes() const;
  bool ready() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
