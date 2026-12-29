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
  // run()/run_view()/submit_async() call on the same slot.
  bool run_view(int instr_index, NpuWeightHandle w, const int8_t* A, const int32_t** C_view,
                int M, int K, int N, double* npu_ms, std::string& err);

  // Number of independent A/C buffer slots available for async execution.
  // Slot 0 is the default slot used by run()/run_view(). Independent slots
  // let the caller keep up to num_slots() kernels in flight, so NPU work for
  // one batch can overlap host epilogues for another.
  int num_slots() const;

  // Returns a host-writable pointer to the int8 input BO of `slot` (nullptr if
  // the context/slot is invalid or the slot is already pending). The caller
  // may write A[M,K] directly here to avoid an extra staging copy; the buffer
  // stays owned by the slot and is synced to the device by submit_async().
  int8_t* input_ptr(int slot);

  // Submits one GEMM on `slot` without waiting for completion. The slot must
  // not have a pending run; its A BO is overwritten/synced immediately and its
  // C BO must not be read until wait_async(slot) succeeds. If A is null, the
  // caller must have populated input_ptr(slot) with A[M,K] beforehand (the
  // buffer is still synced to the device).
  bool submit_async(int slot, int instr_index, NpuWeightHandle w, const int8_t* A, int M,
                    int K, int N, std::string& err);

  // Waits for the pending kernel on `slot`, syncs its C BO from the device,
  // and returns a host view of C[M,N]. *npu_ms receives the estimated kernel
  // execution time (queue wait for earlier in-order runs excluded).
  bool wait_async(int slot, const int32_t** C_view, double* npu_ms, std::string& err);

  int num_instr() const;
  int num_weights() const;
  size_t weight_bytes() const;
  bool ready() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
