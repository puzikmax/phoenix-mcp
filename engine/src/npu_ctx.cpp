#include "npu_ctx.h"

#include "xrt/experimental/xrt_xclbin.h"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

struct RunProf {
  long calls = 0;
  double acopy = 0, async = 0, runobj = 0, start = 0, wait = 0, csync = 0;
};

RunProf& run_prof() {
  static RunProf p;
  return p;
}

bool run_prof_enabled() {
  static const bool enabled = std::getenv("NPU_RAG_PROFILE") != nullptr;
  return enabled;
}

std::vector<char> read_file_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  f.seekg(0, std::ios::end);
  const std::streamoff n = f.tellg();
  if (n <= 0) throw std::runtime_error("empty file " + path);
  f.seekg(0, std::ios::beg);
  std::vector<char> out(static_cast<size_t>(n));
  f.read(out.data(), n);
  if (!f) throw std::runtime_error("read failed " + path);
  return out;
}

std::string pick_kernel_name(xrt::xclbin& xb, const char* wanted) {
  auto kernels = xb.get_kernels();
  if (kernels.empty()) throw std::runtime_error("xclbin has no kernels");
  if (wanted && wanted[0]) {
    for (auto& k : kernels) {
      auto name = k.get_name();
      if (name == wanted || name.rfind(wanted, 0) == 0) return name;
    }
  }
  for (auto& k : kernels) {
    auto name = k.get_name();
    if (name.rfind("MLIR_AIE", 0) == 0) return name;
  }
  return kernels.front().get_name();
}

}  // namespace

struct NpuUnifiedCtx::Impl {
  struct Instr {
    std::unique_ptr<xrt::bo> bo;
    unsigned int ninst = 0;
    size_t bytes = 0;
  };
  struct Weight {
    std::unique_ptr<xrt::bo> bo;
    int K = 0;
    int N = 0;
    size_t bytes = 0;
  };

  struct Slot {
    std::unique_ptr<xrt::bo> bo_a;
    std::unique_ptr<xrt::bo> bo_c;
    int8_t* a_map = nullptr;
    int32_t* c_map = nullptr;
    std::unique_ptr<xrt::run> run;
    bool pending = false;
    double submit_ms = 0.0;
    long long seq = -1;
    long long c_sz = 0;
  };

  static constexpr int kNumSlots = 2;

  int max_m = 0, max_k = 0, max_n = 0;
  std::unique_ptr<xrt::device> device;
  xrt::xclbin xclbin;
  std::unique_ptr<xrt::hw_context> context;
  std::unique_ptr<xrt::kernel> kernel;
  std::unique_ptr<Slot> slots[kNumSlots];
  size_t a_cap = 0;
  size_t c_cap = 0;
  long long next_seq = 0;
  long long next_wait_seq = 0;
  double last_exec_end_ms = 0.0;
  std::string kernel_name;
  std::vector<Instr> instrs;
  std::vector<Weight> weights;

  void destroy() {
    weights.clear();
    instrs.clear();
    for (auto& s : slots) s.reset();
    kernel.reset();
    context.reset();
  }

  // xrt::run is reused across submissions; only recreate it after an error,
  // since set_arg(0, 3u) is invariant for all kernel launches.
  void recreate_run(Slot& sl) {
    sl.pending = false;
    if (!kernel) {
      sl.run.reset();
      return;
    }
    try {
      sl.run = std::make_unique<xrt::run>(*kernel);
      sl.run->set_arg(0, 3u);
    } catch (...) {
      sl.run.reset();
    }
  }
};

NpuUnifiedCtx::NpuUnifiedCtx() = default;
NpuUnifiedCtx::~NpuUnifiedCtx() {
  if (impl_) {
    try {
      impl_->destroy();
    } catch (...) {
    }
  }
}

bool NpuUnifiedCtx::create(const std::string& xclbin_path,
                           const std::vector<std::string>& instr_paths, int max_m, int max_k,
                           int max_n, std::string& err) {
  impl_.reset();
  if (instr_paths.empty()) {
    err = "no instruction streams";
    return false;
  }
  try {
    auto p = std::make_unique<Impl>();
    p->max_m = max_m;
    p->max_k = max_k;
    p->max_n = max_n;
    p->a_cap = static_cast<size_t>(max_m) * static_cast<size_t>(max_k);
    p->c_cap = static_cast<size_t>(max_m) * static_cast<size_t>(max_n) * sizeof(int32_t);

    p->device = std::make_unique<xrt::device>(0);
    p->xclbin = xrt::xclbin(xclbin_path);
    p->kernel_name = pick_kernel_name(p->xclbin, "MLIR_AIE");
    p->device->register_xclbin(p->xclbin);
    p->context = std::make_unique<xrt::hw_context>(*p->device, p->xclbin.get_uuid());
    p->kernel = std::make_unique<xrt::kernel>(*p->context, p->kernel_name);

    for (int i = 0; i < Impl::kNumSlots; ++i) {
      auto s = std::make_unique<Impl::Slot>();
      s->bo_a = std::make_unique<xrt::bo>(*p->device, p->a_cap, XRT_BO_FLAGS_HOST_ONLY,
                                          p->kernel->group_id(3));
      s->bo_c = std::make_unique<xrt::bo>(*p->device, p->c_cap, XRT_BO_FLAGS_HOST_ONLY,
                                          p->kernel->group_id(5));
      s->a_map = s->bo_a->map<int8_t*>();
      s->c_map = s->bo_c->map<int32_t*>();
      if (!s->a_map || !s->c_map) throw std::runtime_error("bo map returned null");
      s->run = std::make_unique<xrt::run>(*p->kernel);
      s->run->set_arg(0, 3u);
      p->slots[i] = std::move(s);
    }

    p->instrs.reserve(instr_paths.size());
    for (const auto& path : instr_paths) {
      auto bytes = read_file_bytes(path);
      if (bytes.size() % 4 != 0) {
        throw std::runtime_error("instruction stream not 4-byte aligned: " + path);
      }
      Impl::Instr in;
      in.bytes = bytes.size();
      in.ninst = static_cast<unsigned int>(bytes.size() / 4);
      in.bo = std::make_unique<xrt::bo>(*p->device, in.bytes,
                                       xrt::bo::flags::cacheable, p->kernel->group_id(1));
      void* map = in.bo->map<void*>();
      if (!map) throw std::runtime_error("instr bo map returned null: " + path);
      std::memcpy(map, bytes.data(), bytes.size());
      in.bo->sync(XCL_BO_SYNC_BO_TO_DEVICE, in.bytes, 0);
      p->instrs.push_back(std::move(in));
    }

    impl_ = std::move(p);
    return true;
  } catch (const std::exception& e) {
    err = std::string("npu ctx create: ") + e.what();
    return false;
  } catch (...) {
    err = "npu ctx create: unknown exception";
    return false;
  }
}

bool NpuUnifiedCtx::add_weight(const int8_t* data, size_t bytes, int K, int N,
                               NpuWeightHandle& out, std::string& err) {
  out = NpuWeightHandle();
  if (!impl_) {
    err = "npu ctx not created";
    return false;
  }
  if (!data || K <= 0 || N <= 0 || bytes != static_cast<size_t>(K) * static_cast<size_t>(N)) {
    err = "add_weight: bad shape/bytes";
    return false;
  }
  if (K > impl_->max_k || N > impl_->max_n) {
    err = "add_weight: shape exceeds context capacity";
    return false;
  }
  try {
    Impl::Weight w;
    w.K = K;
    w.N = N;
    w.bytes = bytes;
    w.bo = std::make_unique<xrt::bo>(*impl_->device, bytes,
                                     XRT_BO_FLAGS_HOST_ONLY, impl_->kernel->group_id(4));
    int8_t* map = w.bo->map<int8_t*>();
    if (!map) throw std::runtime_error("weight bo map returned null");
    std::memcpy(map, data, bytes);
    w.bo->sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
    out.index = static_cast<int>(impl_->weights.size());
    impl_->weights.push_back(std::move(w));
    return true;
  } catch (const std::exception& e) {
    err = std::string("add_weight: ") + e.what();
    return false;
  }
}

int NpuUnifiedCtx::num_slots() const { return impl_ ? Impl::kNumSlots : 0; }

bool NpuUnifiedCtx::run(int instr_index, NpuWeightHandle w, const int8_t* A, int32_t* C_out,
                        int M, int K, int N, double* npu_ms, std::string& err) {
  const int32_t* view = nullptr;
  if (!run_view(instr_index, w, A, &view, M, K, N, npu_ms, err)) return false;
  const size_t c_sz = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(int32_t);
  std::memcpy(C_out, view, c_sz);
  return true;
}

bool NpuUnifiedCtx::run_view(int instr_index, NpuWeightHandle w, const int8_t* A,
                             const int32_t** C_view, int M, int K, int N, double* npu_ms,
                             std::string& err) {
  if (!submit_async(0, instr_index, w, A, M, K, N, err)) return false;
  return wait_async(0, C_view, npu_ms, err);
}

int8_t* NpuUnifiedCtx::input_ptr(int slot) {
  if (!impl_) return nullptr;
  Impl& p = *impl_;
  if (slot < 0 || slot >= Impl::kNumSlots) return nullptr;
  Impl::Slot& sl = *p.slots[static_cast<size_t>(slot)];
  if (sl.pending) return nullptr;
  return sl.a_map;
}

bool NpuUnifiedCtx::submit_async(int slot, int instr_index, NpuWeightHandle w, const int8_t* A,
                                 int M, int K, int N, std::string& err) {
  if (!impl_) {
    err = "npu ctx not created";
    return false;
  }
  Impl& p = *impl_;
  if (slot < 0 || slot >= Impl::kNumSlots) {
    err = "bad slot index";
    return false;
  }
  Impl::Slot& sl = *p.slots[static_cast<size_t>(slot)];
  if (sl.pending) {
    err = "submit_async: slot already has a pending run";
    return false;
  }
  if (instr_index < 0 || instr_index >= static_cast<int>(p.instrs.size())) {
    err = "bad instruction index";
    return false;
  }
  if (!w.valid() || w.index >= static_cast<int>(p.weights.size())) {
    err = "bad weight handle";
    return false;
  }
  if (M <= 0 || K <= 0 || N <= 0 || M > p.max_m || K > p.max_k || N > p.max_n) {
    err = "run: shape exceeds context capacity";
    return false;
  }
  Impl::Weight& wb = p.weights[static_cast<size_t>(w.index)];
  if (wb.K != K || wb.N != N) {
    err = "run: weight shape mismatch";
    return false;
  }
  const size_t a_sz = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t c_sz = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(int32_t);
  if (a_sz > p.a_cap || c_sz > p.c_cap) {
    err = "run: scratch overflow";
    return false;
  }
  try {
    using clk = std::chrono::high_resolution_clock;
    const bool prof = run_prof_enabled();
    RunProf& rp = run_prof();
    auto t = clk::now();
    // The unified kernel overwrites every element of C[M,N] (each active core
    // zeroes its L1 accumulator, accumulates over K, then drains C), so no C
    // pre-zeroing / TO_DEVICE sync is needed; only the A input is uploaded.
    // A == nullptr means the caller already wrote input_ptr(slot) directly.
    if (A) {
      std::memcpy(sl.a_map, A, a_sz);
    }
    if (prof) {
      auto n = clk::now();
      if (A) rp.acopy += std::chrono::duration<double, std::milli>(n - t).count();
      t = n;
    }
    sl.bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_sz, 0);
    if (prof) {
      auto n = clk::now();
      rp.async += std::chrono::duration<double, std::milli>(n - t).count();
      t = n;
    }

    Impl::Instr& in = p.instrs[static_cast<size_t>(instr_index)];
    if (!sl.run) {
      sl.run = std::make_unique<xrt::run>(*p.kernel);
      sl.run->set_arg(0, 3u);
    }
    sl.run->set_arg(1, *in.bo);
    sl.run->set_arg(2, in.ninst);
    sl.run->set_arg(3, *sl.bo_a);
    sl.run->set_arg(4, *wb.bo);
    sl.run->set_arg(5, *sl.bo_c);
    if (prof) {
      auto n = clk::now();
      rp.runobj += std::chrono::duration<double, std::milli>(n - t).count();
      t = n;
    }
    sl.submit_ms = std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
    sl.c_sz = static_cast<long long>(c_sz);
    auto t_start = prof ? clk::now() : clk::time_point();
    sl.run->start();
    if (prof) {
      rp.start += std::chrono::duration<double, std::milli>(clk::now() - t_start).count();
    }
    // Commit the FIFO sequence only after start() succeeded so a failed launch
    // does not leave a gap in next_wait_seq accounting.
    sl.seq = p.next_seq++;
    sl.pending = true;
    return true;
  } catch (const std::exception& e) {
    err = std::string("run: ") + e.what();
    p.recreate_run(sl);
    return false;
  } catch (...) {
    err = "run: unknown exception";
    p.recreate_run(sl);
    return false;
  }
}

bool NpuUnifiedCtx::wait_async(int slot, const int32_t** C_view, double* npu_ms,
                               std::string& err) {
  if (!C_view) {
    err = "run_view: null C_view";
    return false;
  }
  *C_view = nullptr;
  if (!impl_) {
    err = "npu ctx not created";
    return false;
  }
  Impl& p = *impl_;
  if (slot < 0 || slot >= Impl::kNumSlots) {
    err = "bad slot index";
    return false;
  }
  Impl::Slot& sl = *p.slots[static_cast<size_t>(slot)];
  if (!sl.pending || !sl.run) {
    err = "wait_async: slot has no pending run";
    return false;
  }
  try {
    using clk = std::chrono::high_resolution_clock;
    const bool prof = run_prof_enabled();
    RunProf& rp = run_prof();
    auto t = clk::now();
    auto state = sl.run->wait(10000);
    auto t_end = clk::now();
    const double end_ms =
        std::chrono::duration<double, std::milli>(t_end.time_since_epoch()).count();
    if (prof) {
      rp.wait += std::chrono::duration<double, std::milli>(t_end - t).count();
    }
    // The device executes submissions in FIFO order. When waits follow
    // submission order, the kernel could only start after the previous
    // submitted kernel finished; using max(submit, previous end) gives a
    // queue-wait-free execution estimate. Out-of-order waits fall back to
    // submit-to-wait elapsed.
    double startMs = sl.submit_ms;
    if (sl.seq == p.next_wait_seq && p.last_exec_end_ms > startMs) {
      startMs = p.last_exec_end_ms;
    }
    double execMs = end_ms - startMs;
    if (execMs < 0.0) execMs = 0.0;
    if (npu_ms) *npu_ms = execMs;
    if (sl.seq == p.next_wait_seq) {
      p.last_exec_end_ms = end_ms;
      p.next_wait_seq = sl.seq + 1;
    } else if (end_ms > p.last_exec_end_ms) {
      p.last_exec_end_ms = end_ms;
      p.next_wait_seq = sl.seq + 1;
    }
    sl.pending = false;
    if (state != ERT_CMD_STATE_COMPLETED) {
      p.recreate_run(sl);
      char msg[128];
      std::snprintf(msg, sizeof(msg), "run wait returned state=%d (slot %d)", static_cast<int>(state),
                    slot);
      err = msg;
      return false;
    }
    if (prof) {
      t = clk::now();
    }
    sl.bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, static_cast<size_t>(sl.c_sz), 0);
    if (prof) {
      auto n = clk::now();
      rp.csync += std::chrono::duration<double, std::milli>(n - t).count();
      ++rp.calls;
      if (rp.calls % 112 == 0) {
        const double inv = 1.0 / 112.0;
        std::fprintf(stderr,
                     "[npu-prof] avg ms/launch over 112: acopy=%.4f async=%.4f "
                     "runobj=%.4f start=%.4f waitcall=%.4f csync=%.4f\n",
                     rp.acopy * inv, rp.async * inv, rp.runobj * inv, rp.start * inv,
                     rp.wait * inv, rp.csync * inv);
        rp = RunProf();
      }
    }
    *C_view = sl.c_map;
    return true;
  } catch (const std::exception& e) {
    p.recreate_run(sl);
    err = std::string("run: ") + e.what();
    return false;
  } catch (...) {
    p.recreate_run(sl);
    err = "run: unknown exception";
    return false;
  }
}

int NpuUnifiedCtx::num_instr() const { return impl_ ? static_cast<int>(impl_->instrs.size()) : 0; }
int NpuUnifiedCtx::num_weights() const {
  return impl_ ? static_cast<int>(impl_->weights.size()) : 0;
}
size_t NpuUnifiedCtx::weight_bytes() const {
  if (!impl_) return 0;
  size_t n = 0;
  for (const auto& w : impl_->weights) n += w.bytes;
  return n;
}
bool NpuUnifiedCtx::ready() const { return impl_ != nullptr; }
