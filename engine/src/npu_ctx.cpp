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
  double acopy = 0, async = 0, runobj = 0, wait = 0, csync = 0;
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

  int max_m = 0, max_k = 0, max_n = 0;
  std::unique_ptr<xrt::device> device;
  xrt::xclbin xclbin;
  std::unique_ptr<xrt::hw_context> context;
  std::unique_ptr<xrt::kernel> kernel;
  std::unique_ptr<xrt::bo> bo_a;
  std::unique_ptr<xrt::bo> bo_c;
  int8_t* a_map = nullptr;
  int32_t* c_map = nullptr;
  size_t a_cap = 0;
  size_t c_cap = 0;
  std::string kernel_name;
  std::vector<Instr> instrs;
  std::vector<Weight> weights;

  void destroy() {
    weights.clear();
    instrs.clear();
    c_map = nullptr;
    a_map = nullptr;
    bo_c.reset();
    bo_a.reset();
    kernel.reset();
    context.reset();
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

    p->bo_a = std::make_unique<xrt::bo>(*p->device, p->a_cap,
                                        XRT_BO_FLAGS_HOST_ONLY, p->kernel->group_id(3));
    p->bo_c = std::make_unique<xrt::bo>(*p->device, p->c_cap,
                                        XRT_BO_FLAGS_HOST_ONLY, p->kernel->group_id(5));
    p->a_map = p->bo_a->map<int8_t*>();
    p->c_map = p->bo_c->map<int32_t*>();
    if (!p->a_map || !p->c_map) throw std::runtime_error("bo map returned null");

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
    std::memcpy(p.a_map, A, a_sz);
    if (prof) {
      auto n = clk::now();
      rp.acopy += std::chrono::duration<double, std::milli>(n - t).count();
      t = n;
    }
    p.bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_sz, 0);
    if (prof) {
      auto n = clk::now();
      rp.async += std::chrono::duration<double, std::milli>(n - t).count();
      t = n;
    }

    Impl::Instr& in = p.instrs[static_cast<size_t>(instr_index)];
    xrt::run run(*p.kernel);
    run.set_arg(0, 3u);
    run.set_arg(1, *in.bo);
    run.set_arg(2, in.ninst);
    run.set_arg(3, *p.bo_a);
    run.set_arg(4, *wb.bo);
    run.set_arg(5, *p.bo_c);
    if (prof) {
      auto n = clk::now();
      rp.runobj += std::chrono::duration<double, std::milli>(n - t).count();
      t = n;
    }
    const auto t_start = clk::now();
    run.start();
    auto state = run.wait(10000);
    const auto t_end = clk::now();
    if (prof) {
      rp.wait += std::chrono::duration<double, std::milli>(t_end - t).count();
    }
    if (npu_ms) {
      *npu_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }
    if (state != ERT_CMD_STATE_COMPLETED) {
      char msg[128];
      std::snprintf(msg, sizeof(msg), "run wait returned state=%d (instr %d, %dx%dx%d)",
                    static_cast<int>(state), instr_index, M, K, N);
      err = msg;
      return false;
    }
    if (prof) {
      t = clk::now();
    }
    p.bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_sz, 0);
    if (prof) {
      auto n = clk::now();
      rp.csync += std::chrono::duration<double, std::milli>(n - t).count();
      ++rp.calls;
      if (rp.calls % 112 == 0) {
        const double inv = 1.0 / 112.0;
        std::fprintf(stderr,
                     "[npu-prof] avg ms/launch over 112: acopy=%.4f async=%.4f "
                     "runobj=%.4f startwait=%.4f csync=%.4f\n",
                     rp.acopy * inv, rp.async * inv, rp.runobj * inv, rp.wait * inv,
                     rp.csync * inv);
        rp = RunProf();
      }
    }
    *C_view = p.c_map;
    return true;
  } catch (const std::exception& e) {
    err = std::string("run: ") + e.what();
    return false;
  } catch (...) {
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
