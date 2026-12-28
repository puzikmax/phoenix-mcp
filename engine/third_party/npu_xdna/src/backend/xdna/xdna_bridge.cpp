#include "backend/xdna/xdna_runtime.h"

#include "xrt/experimental/xrt_elf.h"
#include "xrt/experimental/xrt_xclbin.h"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#  include <windows.h>
#  include <psapi.h>
#endif

static void set_msg(char *dst, size_t dstsz, const std::string &s) {
  if (!dst || !dstsz) return;
  std::snprintf(dst, dstsz, "%s", s.c_str());
}

static void copy_msg(char dst[512], const std::string &s) {
  set_msg(dst, 512, s);
}

/* Weight BO allocation flags. Default host_only matches the proven upload
 * path; NPU_WEIGHT_BO_FLAGS=normal|cacheable|device_only|host_only|carveout
 * overrides it for WDDM paging experiments (first-touch ~1 s stalls). */
static xrt::bo::flags weight_bo_flags() {
  static const xrt::bo::flags f = []() {
    const char *ev = std::getenv("NPU_WEIGHT_BO_FLAGS");
    if (!ev || !*ev) return xrt::bo::flags::host_only;
    xrt::bo::flags fl = xrt::bo::flags::host_only;
    if (std::strcmp(ev, "normal") == 0) fl = xrt::bo::flags::normal;
    else if (std::strcmp(ev, "cacheable") == 0) fl = xrt::bo::flags::cacheable;
    else if (std::strcmp(ev, "device_only") == 0) fl = xrt::bo::flags::device_only;
    else if (std::strcmp(ev, "host_only") == 0) fl = xrt::bo::flags::host_only;
    else if (std::strcmp(ev, "carveout") == 0) fl = xrt::bo::flags::carveout;
    std::fprintf(stderr, "[xdna] weight BO flags: %s\n", ev);
    return fl;
  }();
  return f;
}

#if defined(_WIN32)
/* Weight BO pinning (Windows): on a 31 GiB host the GGUF mmap (27.8 GiB)
 * + NPU weight BOs (16.8 GiB) exceed RAM, so the OS evicts BO pages and the
 * first device touch of each layer pages in for ~1 s inside run.wait().
 * VirtualLock keeps the uploaded BO pages resident; the page trimmer instead
 * drops clean file-backed GGUF pages. VirtualLock's quota is the process
 * minimum working set; raising that minimum incrementally near the RAM
 * ceiling fails with ERROR_NO_SYSTEM_RESOURCES (1450), so raise it ONCE
 * up front to cover the weight budget before any BO is pinned.
 * Opt out with NPU_PIN_BO=0; cap override NPU_PIN_MAX_MB. */
static bool g_pin_disabled = false;
static bool g_pin_announced = false;
static bool g_pin_ws_set = false;
static size_t g_pin_total = 0;
static size_t g_pin_cap = 0;        /* max bytes allowed to pin */
static size_t g_pin_ws_target = 0;  /* process min working set target */

static void pin_state_init() {
  if (g_pin_cap != 0) return;
  const char *ev = std::getenv("NPU_PIN_BO");
  /* Pinning is opt-in: raising the process min working set near the RAM
   * ceiling makes WDDM submit fail (0xc01e0200) on this 31 GiB host. */
  if (!ev || std::atoi(ev) != 1) {
    g_pin_disabled = true;
    g_pin_cap = 1;
    return;
  }
  MEMORYSTATUSEX ms;
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    g_pin_cap = (size_t)((unsigned long long)ms.ullTotalPhys * 70ull / 100ull);
  } else {
    g_pin_cap = (size_t)22ull * 1024 * 1024 * 1024;
  }
  const char *cap_mb = std::getenv("NPU_PIN_MAX_MB");
  if (cap_mb && std::atoi(cap_mb) > 0) {
    g_pin_cap = (size_t)std::atoi(cap_mb) * 1024u * 1024u;
  }
  size_t target = g_pin_cap;
  const char *budget_mb = std::getenv("NPU_WEIGHT_BUDGET_MB");
  if (budget_mb && std::atoll(budget_mb) > 0) {
    const size_t b = (size_t)std::atoll(budget_mb) * 1024u * 1024u;
    const size_t headroom = (size_t)1024u * 1024u * 1024u;
    if (b + headroom < target) target = b + headroom;
  }
  g_pin_ws_target = target;
}

static bool pin_weight_bo_map(int8_t *map, size_t bytes) {
  if (!map || bytes < 64u * 1024u) return false;
  pin_state_init();
  if (g_pin_disabled) return false;
  const size_t headroom = (size_t)512u * 1024u * 1024u;
  const size_t usable = g_pin_ws_target > headroom ? g_pin_ws_target - headroom : 0;
  if (g_pin_total + bytes > g_pin_cap || g_pin_total + bytes > usable) {
    g_pin_disabled = true;
    std::fprintf(stderr,
                 "[xdna] weight BO pinning stopped: need %zu MiB, pinned %zu MiB, "
                 "cap %zu MiB, target %zu MiB\n",
                 bytes >> 20, g_pin_total >> 20, g_pin_cap >> 20,
                 g_pin_ws_target >> 20);
    return false;
  }
  HANDLE h = GetCurrentProcess();
  if (!g_pin_ws_set) {
    SIZE_T cur_min = 0, cur_max = 0;
    if (!GetProcessWorkingSetSize(h, &cur_min, &cur_max)) {
      g_pin_disabled = true;
      std::fprintf(stderr, "[xdna] weight BO pinning disabled: "
                   "GetProcessWorkingSetSize err=%lu\n", (unsigned long)GetLastError());
      return false;
    }
    const size_t need_min = g_pin_total + bytes + headroom;
    SIZE_T new_min = (SIZE_T)std::max<size_t>(g_pin_ws_target, (size_t)cur_min);
    SIZE_T new_max = (SIZE_T)std::max<size_t>((size_t)cur_max,
                                               (size_t)new_min + (size_t)2u * 1024u * 1024u * 1024u);
    DWORD werr = 0;
    bool ok = SetProcessWorkingSetSize(h, new_min, new_max) != 0;
    if (!ok) {
      werr = GetLastError();
      /* Fallback: smaller minimum (still covering required pinned bytes). */
      size_t try_min = g_pin_ws_target;
      for (int i = 0; i < 8; i++) {
        if (try_min <= need_min) { try_min = need_min; }
        else { try_min = need_min + (try_min - need_min) * 3 / 4; }
        SIZE_T tm = (SIZE_T)std::max<size_t>(try_min, (size_t)cur_min);
        SIZE_T tx = (SIZE_T)std::max<size_t>((size_t)cur_max,
                                             (size_t)tm + (size_t)2u * 1024u * 1024u * 1024u);
        if (SetProcessWorkingSetSize(h, tm, tx)) {
          g_pin_ws_target = (size_t)tm;
          ok = true;
          break;
        }
        if (try_min == need_min) break;
      }
      if (ok) {
        std::fprintf(stderr,
                     "[xdna] weight BO pinning min WS reduced to %zu MiB (err=%lu)\n",
                     g_pin_ws_target >> 20, (unsigned long)werr);
      }
    }
    if (!ok) {
      g_pin_disabled = true;
      std::fprintf(stderr,
                   "[xdna] weight BO pinning disabled: SetProcessWorkingSetSize err=%lu "
                   "(target %zu MiB, pinned %zu MiB, first BO %zu MiB)\n",
                   (unsigned long)werr, g_pin_ws_target >> 20,
                   g_pin_total >> 20, bytes >> 20);
      return false;
    }
    g_pin_ws_set = true;
  }
  if (!VirtualLock(map, bytes)) {
    g_pin_disabled = true;
    std::fprintf(stderr,
                 "[xdna] weight BO VirtualLock failed for %zu MiB (err=%lu, pinned %zu MiB); "
                 "pinning disabled\n",
                 bytes >> 20, (unsigned long)GetLastError(), g_pin_total >> 20);
    return false;
  }
  g_pin_total += bytes;
  if (!g_pin_announced) {
    g_pin_announced = true;
    std::fprintf(stderr,
                 "[xdna] weight BO pinning enabled (cap %zu MiB, target %zu MiB, first BO %zu MiB)\n",
                 g_pin_cap >> 20, g_pin_ws_target >> 20, bytes >> 20);
  }
  return true;
}

static void unpin_weight_bo_map(int8_t *map, size_t bytes) {
  if (!map || bytes == 0) return;
  VirtualUnlock(map, bytes);
  if (g_pin_total >= bytes) g_pin_total -= bytes;
  else g_pin_total = 0;
}

/* NPU_PROF diagnostic: percentage of sampled pages of a mapped BO that are
 * currently resident (Valid bit). 100 = fully resident, 0 = paged out. */
static int bo_res_pct(const int8_t *map, size_t bytes) {
  if (!map || bytes < 4096) return -1;
  typedef BOOL (WINAPI *qws_fn)(HANDLE, PVOID, DWORD);
  static qws_fn fn = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    fn = (qws_fn)(void *)GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "K32QueryWorkingSetEx");
  }
  if (!fn) return -1;
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  const size_t ps = (size_t)si.dwPageSize;
  const size_t np = bytes / ps;
  if (np == 0) return -1;
  const int n = 32;
  PSAPI_WORKING_SET_EX_INFORMATION in[32];
  for (int i = 0; i < n; i++) {
    size_t pi = (size_t)i * (np - 1) / (size_t)(n - 1);
    std::memset(&in[i], 0, sizeof(in[i]));
    in[i].VirtualAddress = (PVOID)(map + pi * ps);
  }
  if (!fn(GetCurrentProcess(), in, (DWORD)(n * sizeof(in[0])))) return -1;
  int res = 0;
  for (int i = 0; i < n; i++) {
    if (in[i].VirtualAttributes.Valid) res++;
  }
  return res * 100 / n;
}
#else
static bool pin_weight_bo_map(int8_t *, size_t) { return false; }
static void unpin_weight_bo_map(int8_t *, size_t) {}
static int bo_res_pct(const int8_t *, size_t) { return -1; }
#endif

/* Weight BO page prefetch: the GGUF mmap / load traffic can push uploaded
 * weight BO pages out of the process working set; the first kernel touching
 * each parent BO then stalls ~1 s in run.wait() while WDDM pages it back in.
 * Touch one byte per 4 KiB page of every parent BO once before the first
 * kernel launch so the whole weight set is resident up front. Opt out with
 * NPU_PREFETCH=0. */
static std::mutex g_wbo_mu;
static std::vector<std::pair<int8_t *, size_t>> g_wbo_maps;
static std::once_flag g_prefetch_once;

static void register_weight_bo_map(int8_t *map, size_t bytes) {
  if (!map || bytes == 0) return;
  std::lock_guard<std::mutex> lk(g_wbo_mu);
  g_wbo_maps.emplace_back(map, bytes);
}

static void unregister_weight_bo_map(int8_t *map) {
  if (!map) return;
  std::lock_guard<std::mutex> lk(g_wbo_mu);
  for (size_t i = 0; i < g_wbo_maps.size(); i++) {
    if (g_wbo_maps[i].first == map) {
      g_wbo_maps.erase(g_wbo_maps.begin() + (std::ptrdiff_t)i);
      break;
    }
  }
}

static void prefetch_weight_bos_once() {
  std::call_once(g_prefetch_once, []() {
    const char *ev = std::getenv("NPU_PREFETCH");
    if (ev && std::atoi(ev) == 0) return;
    std::lock_guard<std::mutex> lk(g_wbo_mu);
    if (g_wbo_maps.empty()) return;
    using pc = std::chrono::steady_clock;
    const auto t0 = pc::now();
    size_t total = 0, pages = 0;
    volatile uint8_t sink = 0;
    for (const auto &m : g_wbo_maps) {
      const int8_t *p = m.first;
      const size_t n = m.second;
      uint8_t acc = 0;
      for (size_t off = 0; off < n; off += 4096u) acc ^= (uint8_t)p[off];
      sink = (uint8_t)(sink ^ acc);
      total += n;
      pages += (n + 4095u) / 4096u;
    }
    (void)sink;
    const double ms = std::chrono::duration<double, std::milli>(pc::now() - t0).count();
    std::fprintf(stderr,
                 "[xdna] weight BO prefetch: %zu BOs, %zu MiB, %zu pages, %.1f ms\n",
                 g_wbo_maps.size(), total >> 20, pages, ms);
  });
}

static std::string read_file(const char *path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(std::string("cannot open file: ") + (path ? path : "(null)"));
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static const char *ert_state_name(unsigned int st) {
  switch (st) {
    case 0: return "UNKNOWN(0)";
    case 1: return "NEW(1)";
    case 2: return "QUEUED(2)";
    case 3: return "RUNNING(3)";
    case 4: return "COMPLETED(4)";
    case 5: return "ERROR(5)";
    case 6: return "ABORT(6)";
    case 7: return "SUBMITTED(7)";
    case 8: return "TIMEOUT(8)";
    default: return "STATE(?)";
  }
}

#if defined(_WIN32)
static void append_xrt_smi_diag(std::string &msg, const char *report) {
  const char *smi = "C:\\Windows\\System32\\AMD\\xrt-smi.exe";
  DWORD attrs = GetFileAttributesA(smi);
  if (attrs == INVALID_FILE_ATTRIBUTES) return;
  SECURITY_ATTRIBUTES sa; std::memset(&sa, 0, sizeof(sa)); sa.nLength = sizeof(sa); sa.bInheritHandle = TRUE;
  HANDLE rd = NULL, wr = NULL;
  if (!CreatePipe(&rd, &wr, &sa, 0)) return;
  SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
  STARTUPINFOA si; PROCESS_INFORMATION pi; std::memset(&si,0,sizeof(si)); std::memset(&pi,0,sizeof(pi));
  si.cb = sizeof(si); si.hStdOutput = wr; si.hStdError = wr; si.dwFlags |= STARTF_USESTDHANDLES;
  char cmd[256];
  std::snprintf(cmd, sizeof(cmd), "\"%s\" examine -r %s", smi, report);
  BOOL ok = CreateProcessA(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
  CloseHandle(wr);
  if (!ok) { CloseHandle(rd); return; }
  char buf[4096]; DWORD total = 0;
  for (;;) {
    DWORD n = 0;
    if (!ReadFile(rd, buf + total, (DWORD)(sizeof(buf) - 1 - total), &n, NULL) || n == 0) break;
    total += n;
    if (total >= sizeof(buf) - 1) break;
  }
  buf[total] = 0;
  CloseHandle(rd);
  WaitForSingleObject(pi.hProcess, 5000);
  CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
  if (total > 0) {
    msg += "\n[";
    msg += report;
    msg += "]\n";
    // keep tail to avoid blowing up message
    const size_t keep = 800;
    if (total > keep) { msg.append(buf + (total - keep), keep); }
    else msg.append(buf, total);
  }
}
static void capture_aie_diagnostics(std::string &msg) {
  append_xrt_smi_diag(msg, "aie-partitions");
  append_xrt_smi_diag(msg, "platform");
}
#else
static void capture_aie_diagnostics(std::string &) {}
#endif

/* NPU_PROF_AGG=1: aggregate per-kernel-launch timing for the fused gate+up
 * mslot kernel, emitted as a single line at process exit. Avoids per-call
 * stderr perturbation of NPU_PROF. npu_ms is run.start()+wait(); wall_ms is
 * the whole bridge call incl. prep/sync_to/ctor/back. */
namespace {
struct gu_launch_agg {
  struct series {
    std::vector<double> v;
    double sum = 0.0;
    void add(double x) { v.push_back(x); sum += x; }
  };
  bool enabled = false;
  long long count = 0;
  long long every = 10;
  std::mutex mu;
  series npu_ms, wall_ms, prep_us, sync_us, ctor_us, exec_us, back_us;
  series npu_odd, npu_even, wall_odd, wall_even;

  gu_launch_agg() {
    const char *e = std::getenv("NPU_PROF_AGG");
    enabled = (e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0);
    const char *ev = std::getenv("NPU_PROF_AGG_EVERY");
    if (ev && ev[0]) {
      long long v = std::atoll(ev);
      if (v > 0) every = v;
    }
  }
  static double quantile(const series &s, double q) {
    if (s.v.empty()) return 0.0;
    std::vector<double> t = s.v;
    std::sort(t.begin(), t.end());
    size_t idx = (size_t)(q * (double)(t.size() - 1) + 0.5);
    if (idx >= t.size()) idx = t.size() - 1;
    return t[idx];
  }
  static double mean(const series &s) {
    return s.v.empty() ? 0.0 : s.sum / (double)s.v.size();
  }
  static double maxval(const series &s) {
    return s.v.empty() ? 0.0 : *std::max_element(s.v.begin(), s.v.end());
  }
  static double minval(const series &s) {
    return s.v.empty() ? 0.0 : *std::min_element(s.v.begin(), s.v.end());
  }
  void emit(const char *kind) {
    /* All time fields in microseconds (us); npu_us is run.start()+wait(),
     * wall_us is the whole bridge call. odd = 1st launch of a 2-launch
     * logical gateup call, even = 2nd launch (for paired e2e calls). */
    std::fprintf(stderr,
        "[NPU_PROF_AGG_GU_LAUNCH] kind=%s count=%lld every=%lld "
        "npu_us med=%.1f p90=%.1f max=%.1f p99=%.1f mean=%.1f min=%.1f | "
        "wall_us med=%.1f p90=%.1f max=%.1f p99=%.1f mean=%.1f | "
        "odd_launch npu_us med=%.1f wall_us med=%.1f | "
        "even_launch npu_us med=%.1f wall_us med=%.1f | "
        "phases_us med: prep=%.1f sync_to=%.1f ctor=%.1f exec=%.1f back=%.1f | "
        "clock=n/a\n",
        kind, count, every,
        quantile(npu_ms, 0.5), quantile(npu_ms, 0.9), maxval(npu_ms),
        quantile(npu_ms, 0.99), mean(npu_ms), minval(npu_ms),
        quantile(wall_ms, 0.5), quantile(wall_ms, 0.9), maxval(wall_ms),
        quantile(wall_ms, 0.99), mean(wall_ms),
        quantile(npu_odd, 0.5), quantile(wall_odd, 0.5),
        quantile(npu_even, 0.5), quantile(wall_even, 0.5),
        quantile(prep_us, 0.5), quantile(sync_us, 0.5),
        quantile(ctor_us, 0.5), quantile(exec_us, 0.5), quantile(back_us, 0.5));
    std::fflush(stderr);
  }
  void record(double npu_us, double wall_us, double prep, double sync,
              double ctor, double exec, double back) {
    if (!enabled) return;
    std::lock_guard<std::mutex> lk(mu);
    count++;
    npu_ms.add(npu_us);
    wall_ms.add(wall_us);
    if ((count & 1) == 1) { npu_odd.add(npu_us); wall_odd.add(wall_us); }
    else                  { npu_even.add(npu_us); wall_even.add(wall_us); }
    prep_us.add(prep);
    sync_us.add(sync);
    ctor_us.add(ctor);
    exec_us.add(exec);
    back_us.add(back);
    /* Periodic cumulative snapshots: DLL static destructors are not relied on
     * (they did not emit under llama-cli's dynamic backend load). Print is
     * outside the recorded wall (after wall end) so it does not perturb the
     * next sample: wall0 is sampled fresh per call. */
    if (count == 1) emit("first");
    if (every > 0 && (count % every) == 0) emit("snap");
  }
  ~gu_launch_agg() {
    if (!enabled || count == 0) return;
    emit("final");
  }
};
gu_launch_agg &gu_launch_agg_state() {
  static gu_launch_agg s;
  return s;
}
} // namespace

struct npu_xdna_gemm_ctx {
  std::string kernel_name;
  std::string xclbin_path;
  int maxM = 0, maxK = 0, maxN = 0;
  size_t instr_bytes = 0;
  size_t a_cap = 0, b_cap = 0, c_cap = 0;

  xrt::device device;
  xrt::xclbin xclbin;
  std::unique_ptr<xrt::hw_context> context;
  std::unique_ptr<xrt::kernel> kernel;

  std::unique_ptr<xrt::bo> bo_instr;
  std::unique_ptr<xrt::bo> bo_a;
  std::unique_ptr<xrt::bo> bo_b;
  std::unique_ptr<xrt::bo> bo_c;

  int16_t *a_map = nullptr;
  int16_t *b_map = nullptr;
  int32_t *c_map = nullptr;
  void *instr_map = nullptr;
};

static std::string pick_kernel_name(xrt::xclbin &xb, const char *wanted) {
  auto kernels = xb.get_kernels();
  if (kernels.empty()) throw std::runtime_error("xclbin has no kernels");
  if (wanted && wanted[0]) {
    for (auto &k : kernels) {
      auto name = k.get_name();
      if (name == wanted || name.rfind(wanted, 0) == 0) return name;
    }
    throw std::runtime_error(std::string("kernel not found: ") + wanted);
  }
  for (auto &k : kernels) {
    auto name = k.get_name();
    if (name.rfind("MLIR_AIE", 0) == 0) return name;
  }
  return kernels.front().get_name();
}

extern "C" int npu_xdna_gemm_ctx_create(const char *xclbin_path,
                                        const char *instr_bin_path,
                                        const char *kernel_name,
                                        int maxM, int maxK, int maxN,
                                        npu_xdna_gemm_ctx_t **out_ctx,
                                        char *err, size_t errsz) {
  if (out_ctx) *out_ctx = nullptr;
  if (!xclbin_path || !instr_bin_path || !out_ctx) {
    set_msg(err, errsz, "xclbin_path, instr_bin_path and out_ctx are required");
    return -1;
  }
  if (maxM <= 0 || maxK <= 0 || maxN <= 0) {
    set_msg(err, errsz, "maxM/maxK/maxN must be > 0");
    return -1;
  }
  try {
    std::string instr = read_file(instr_bin_path);
    if (instr.empty() || (instr.size() % 4) != 0)
      throw std::runtime_error("instruction binary is empty or not 4-byte aligned");

    auto ctx = std::make_unique<npu_xdna_gemm_ctx>();
    ctx->xclbin_path = xclbin_path;
    ctx->maxM = maxM; ctx->maxK = maxK; ctx->maxN = maxN;
    ctx->instr_bytes = instr.size();
    ctx->a_cap = (size_t)maxM * (size_t)maxK * sizeof(int16_t);
    ctx->b_cap = (size_t)maxK * (size_t)maxN * sizeof(int16_t);
    ctx->c_cap = (size_t)maxM * (size_t)maxN * sizeof(int32_t);

    ctx->device = xrt::device(0);
    ctx->xclbin = xrt::xclbin(std::string(xclbin_path));
    ctx->kernel_name = pick_kernel_name(ctx->xclbin, kernel_name);
    ctx->device.register_xclbin(ctx->xclbin);
    ctx->context = std::make_unique<xrt::hw_context>(ctx->device, ctx->xclbin.get_uuid());
    ctx->kernel = std::make_unique<xrt::kernel>(*ctx->context, ctx->kernel_name);

    /* Instr BO must be cacheable: the NPU/ERT firmware reads the instruction stream
     * from a cacheable BO (matches MLIR-AIE test.cpp). A/B/C use HOST_ONLY.
     * NOTE: CACHEABLE (0x01000000) was observed to AV via the C-API xrtBOAlloc path
     * on this driver, but works here via C++ xrt::bo after register_xclbin+hw_context
     * (verified by isolated probe). */
    ctx->bo_instr = std::make_unique<xrt::bo>(ctx->device, ctx->instr_bytes,
                                              xrt::bo::flags::cacheable, ctx->kernel->group_id(1));
    ctx->bo_a = std::make_unique<xrt::bo>(ctx->device, ctx->a_cap,
                                          XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(3));
    ctx->bo_b = std::make_unique<xrt::bo>(ctx->device, ctx->b_cap,
                                          XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(4));
    ctx->bo_c = std::make_unique<xrt::bo>(ctx->device, ctx->c_cap,
                                          XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(5));

    ctx->instr_map = ctx->bo_instr->map<void*>();
    ctx->a_map = ctx->bo_a->map<int16_t*>();
    ctx->b_map = ctx->bo_b->map<int16_t*>();
    ctx->c_map = ctx->bo_c->map<int32_t*>();
    if (!ctx->instr_map || !ctx->a_map || !ctx->b_map || !ctx->c_map)
      throw std::runtime_error("xrt::bo::map returned null");

    std::memcpy(ctx->instr_map, instr.data(), instr.size());
    ctx->bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE, ctx->instr_bytes, 0);

    *out_ctx = ctx.release();
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string("xdna_gemm_ctx_create: ") + e.what());
    return -1;
  } catch (...) {
    set_msg(err, errsz, "xdna_gemm_ctx_create: unknown exception");
    return -1;
  }
}

extern "C" void npu_xdna_gemm_ctx_destroy(npu_xdna_gemm_ctx_t *ctx) {
  delete ctx;
}

extern "C" int npu_xdna_gemm_ctx_run(npu_xdna_gemm_ctx_t *ctx,
                                     const int16_t *A, const int16_t *B, int32_t *C_out,
                                     int M, int K, int N, int verify,
                                     npu_xdna_gemm_result_t *out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  if (!ctx) { out->ok = 0; copy_msg(out->message, "ctx is null"); return 0; }
  copy_msg(out->kernel_name, ctx->kernel_name);
  if (M <= 0 || K <= 0 || N <= 0) { out->ok = 0; copy_msg(out->message, "M/K/N must be > 0"); return 0; }
  const size_t a_sz = (size_t)M * (size_t)K * sizeof(int16_t);
  const size_t b_sz = (size_t)K * (size_t)N * sizeof(int16_t);
  const size_t c_sz = (size_t)M * (size_t)N * sizeof(int32_t);
  if (a_sz > ctx->a_cap || b_sz > ctx->b_cap || c_sz > ctx->c_cap) {
    out->ok = 0;
    char m[256]; std::snprintf(m, sizeof(m), "shape %dx%dx%d exceeds context capacity %dx%dx%d", M,K,N, ctx->maxM,ctx->maxK,ctx->maxN);
    copy_msg(out->message, m);
    return 0;
  }
  if (!A || !B || !C_out) { out->ok = 0; copy_msg(out->message, "A/B/C_out must be non-null"); return 0; }

  try {
    /* Zero-copy write: copy into mapped BO memory, then sync to device. */
    std::memcpy(ctx->a_map, A, a_sz);
    std::memcpy(ctx->b_map, B, b_sz);
    std::memset(ctx->c_map, 0, c_sz);
    ctx->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_sz, 0);
    ctx->bo_b->sync(XCL_BO_SYNC_BO_TO_DEVICE, b_sz, 0);
    ctx->bo_c->sync(XCL_BO_SYNC_BO_TO_DEVICE, c_sz, 0);

    unsigned int opcode = 3u;
    unsigned int ninst = (unsigned int)(ctx->instr_bytes / 4);

    xrt::run run(*ctx->kernel);
    run.set_arg(0, opcode);
    run.set_arg(1, *ctx->bo_instr);
    run.set_arg(2, ninst);
    run.set_arg(3, *ctx->bo_a);
    run.set_arg(4, *ctx->bo_b);
    run.set_arg(5, *ctx->bo_c);

    auto t0 = std::chrono::high_resolution_clock::now();
    run.start();
    /* wait2 throws on error; wait returns state. Use wait with timeout (ms). */
    auto state = run.wait(10000);
    auto t1 = std::chrono::high_resolution_clock::now();
    out->npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out->ert_cmd_state = (unsigned int)state;

    if (state != ERT_CMD_STATE_COMPLETED) {
      std::string msg = std::string("run wait returned state=") + std::to_string((int)state) +
                        " (" + ert_state_name((unsigned int)state) + ")";
      capture_aie_diagnostics(msg);
      out->ok = 0; copy_msg(out->message, msg); return 0;
    }

    ctx->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_sz, 0);
    std::memcpy(C_out, ctx->c_map, c_sz);

    out->mismatches = 0;
    if (verify) {
      for (int i = 0; i < M && out->mismatches < 10000; i++) {
        for (int j = 0; j < N; j++) {
          int acc = 0;
          const int16_t *a_row = A + (size_t)i * K;
          for (int k = 0; k < K; k++) acc += (int)a_row[k] * (int)B[(size_t)k * N + j];
          if (C_out[(size_t)i * N + j] != acc) out->mismatches++;
        }
      }
    }

    out->ok = (out->mismatches == 0) ? 1 : 0;
    char m[256];
    if (out->ok) std::snprintf(m, sizeof(m), "GEMM %dx%dx%d on NPU OK (%.2f ms, verify=%s)", M,K,N,out->npu_ms, verify?"yes":"no");
    else std::snprintf(m, sizeof(m), "GEMM %dx%dx%d NPU ran but mismatches=%d (%.2f ms, state=%s)", M,K,N,out->mismatches,out->npu_ms, ert_state_name(out->ert_cmd_state));
    copy_msg(out->message, m);
    return 0;
  } catch (const std::exception &e) {
    std::string msg = std::string("xdna_gemm_ctx_run: ") + e.what();
    capture_aie_diagnostics(msg);
    out->ok = 0; copy_msg(out->message, msg); return 0;
  } catch (...) {
    out->ok = 0; copy_msg(out->message, "xdna_gemm_ctx_run: unknown exception"); return 0;
  }
}

extern "C" int npu_xdna_run_gemm_xrt(const char *xclbin_path,
                                     const char *instr_bin_path,
                                     const char *kernel_name,
                                     int M, int K, int N,
                                     int verify,
                                     npu_xdna_gemm_result_t *out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  if (M <= 0 || K <= 0 || N <= 0) { out->ok = 0; copy_msg(out->message, "M/K/N must be > 0"); return 0; }

  std::vector<int16_t> A((size_t)M * (size_t)K);
  std::vector<int16_t> B((size_t)K * (size_t)N);
  std::vector<int32_t> C((size_t)M * (size_t)N, 0);
  for (size_t i = 0; i < A.size(); i++) A[i] = (int16_t)((int)(i % 13) - 6);
  for (size_t i = 0; i < B.size(); i++) B[i] = (int16_t)((int)(i % 7) - 3);

  npu_xdna_gemm_ctx_t *ctx = nullptr;
  char err[512] = {0};
  if (npu_xdna_gemm_ctx_create(xclbin_path, instr_bin_path, kernel_name, M, K, N, &ctx, err, sizeof(err)) != 0 || !ctx) {
    out->ok = 0; copy_msg(out->message, err[0] ? err : "ctx create failed"); return 0;
  }
  int rc = npu_xdna_gemm_ctx_run(ctx, A.data(), B.data(), C.data(), M, K, N, verify, out);
  npu_xdna_gemm_ctx_destroy(ctx);
  return rc;
}

/* ---------------------------------------------------------------------------
 * int8 GEMV / small-M matmul (Phase 3.1 skeleton kernel: kernels/xdna/phoenix)
 *
 * Datapath: A [M, K] int8 row-major x B [N, K] int8 col-major -> C [M, N] int32.
 * Weights are column-major ([N, K], each output channel contiguous over K),
 * matching the prepack contract in docs/ARCHIVE.md.
 * Same XRT ABI as the i16 GEMM ctx (opcode/instr/ninst/A/B/C).
 * ------------------------------------------------------------------------- */

struct npu_xdna_gemv_i8_ctx {
  std::string kernel_name;
  int maxM = 0, maxK = 0, maxN = 0;
  size_t instr_bytes = 0;
  size_t a_cap = 0, b_cap = 0, c_cap = 0;
  bool static_b = false;       /* weights pre-uploaded at create time (run() takes B == nullptr) */
  size_t b_static_bytes = 0;   /* uploaded weight block size in bytes (static_b only) */

  xrt::device device;
  xrt::xclbin xclbin;
  std::unique_ptr<xrt::hw_context> context;
  std::unique_ptr<xrt::kernel> kernel;

  std::unique_ptr<xrt::bo> bo_instr;
  std::unique_ptr<xrt::bo> bo_a;
  std::unique_ptr<xrt::bo> bo_b;
  std::unique_ptr<xrt::bo> bo_c;

  int8_t *a_map = nullptr;
  int8_t *b_map = nullptr;
  int32_t *c_map = nullptr;
  void *instr_map = nullptr;
};

/* Create an int8 GEMV context. If B_static != nullptr (and b_bytes > 0), the
 * prepacked weight block is copied into bo_b and synced TO_DEVICE exactly once;
 * subsequent npu_xdna_gemv_i8_ctx_run() calls must then pass B == nullptr
 * (static-B mode: zero weight traffic in the hot path). With B_static == nullptr
 * the context behaves as a plain dynamic-weight context (B uploaded per run). */
extern "C" int npu_xdna_gemv_i8_ctx_create_with_b(const char *xclbin_path,
                                                  const char *instr_bin_path,
                                                  const char *kernel_name,
                                                  int maxM, int maxK, int maxN,
                                                  const int8_t *B_static, size_t b_bytes,
                                                  npu_xdna_gemv_i8_ctx_t **out_ctx,
                                                  char *err, size_t errsz) {
  if (out_ctx) *out_ctx = nullptr;
  if (!xclbin_path || !instr_bin_path || !out_ctx) {
    set_msg(err, errsz, "xclbin_path, instr_bin_path and out_ctx are required");
    return -1;
  }
  if (maxM <= 0 || maxK <= 0 || maxN <= 0) {
    set_msg(err, errsz, "maxM/maxK/maxN must be > 0");
    return -1;
  }
  const bool static_b = (B_static != nullptr);
  if (static_b && b_bytes == 0) {
    set_msg(err, errsz, "b_bytes must be > 0 when B_static is provided");
    return -1;
  }
  try {
    std::string instr = read_file(instr_bin_path);
    if (instr.empty() || (instr.size() % 4) != 0)
      throw std::runtime_error("instruction binary is empty or not 4-byte aligned");

    auto ctx = std::make_unique<npu_xdna_gemv_i8_ctx>();
    ctx->kernel_name = kernel_name && kernel_name[0] ? kernel_name : "";
    ctx->maxM = maxM; ctx->maxK = maxK; ctx->maxN = maxN;
    ctx->instr_bytes = instr.size();
    ctx->a_cap = (size_t)maxM * (size_t)maxK;          /* int8  */
    ctx->b_cap = (size_t)maxK * (size_t)maxN;          /* int8  */
    ctx->c_cap = (size_t)maxM * (size_t)maxN * sizeof(int32_t);

    ctx->device = xrt::device(0);
    ctx->xclbin = xrt::xclbin(std::string(xclbin_path));
    ctx->kernel_name = pick_kernel_name(ctx->xclbin, kernel_name);
    ctx->device.register_xclbin(ctx->xclbin);
    ctx->context = std::make_unique<xrt::hw_context>(ctx->device, ctx->xclbin.get_uuid());
    ctx->kernel = std::make_unique<xrt::kernel>(*ctx->context, ctx->kernel_name);

    /* Same BO layout as the i16 GEMM path: instr CACHEABLE (group 1),
     * A/B/C HOST_ONLY (groups 3/4/5). */
    ctx->bo_instr = std::make_unique<xrt::bo>(ctx->device, ctx->instr_bytes,
                                              xrt::bo::flags::cacheable, ctx->kernel->group_id(1));
    ctx->bo_a = std::make_unique<xrt::bo>(ctx->device, ctx->a_cap,
                                          XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(3));
    ctx->bo_b = std::make_unique<xrt::bo>(ctx->device, ctx->b_cap,
                                          XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(4));
    ctx->bo_c = std::make_unique<xrt::bo>(ctx->device, ctx->c_cap,
                                          XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(5));

    ctx->instr_map = ctx->bo_instr->map<void*>();
    ctx->a_map = ctx->bo_a->map<int8_t*>();
    ctx->b_map = ctx->bo_b->map<int8_t*>();
    ctx->c_map = ctx->bo_c->map<int32_t*>();
    if (!ctx->instr_map || !ctx->a_map || !ctx->b_map || !ctx->c_map)
      throw std::runtime_error("xrt::bo::map returned null");

    std::memcpy(ctx->instr_map, instr.data(), instr.size());
    ctx->bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE, ctx->instr_bytes, 0);

    /* Static-B mode: upload weights once here; run() will never touch bo_b. */
    if (static_b) {
      const size_t b_cap = (size_t)maxK * (size_t)maxN;
      if (b_bytes > b_cap) {
        char m[128]; std::snprintf(m, sizeof(m), "B_static of %zu bytes exceeds capacity %zu", b_bytes, b_cap);
        throw std::runtime_error(m);
      }
      std::memcpy(ctx->b_map, B_static, b_bytes);
      ctx->bo_b->sync(XCL_BO_SYNC_BO_TO_DEVICE, b_bytes, 0);
      ctx->static_b = true;
      ctx->b_static_bytes = b_bytes;
    }

    *out_ctx = ctx.release();
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string("gemv_i8_ctx_create: ") + e.what());
    return -1;
  } catch (...) {
    set_msg(err, errsz, "gemv_i8_ctx_create: unknown exception");
    return -1;
  }
}

/* Back-compat wrapper: dynamic-weight context (B uploaded on every run). */
extern "C" int npu_xdna_gemv_i8_ctx_create(const char *xclbin_path,
                                           const char *instr_bin_path,
                                           const char *kernel_name,
                                           int maxM, int maxK, int maxN,
                                           npu_xdna_gemv_i8_ctx_t **out_ctx,
                                           char *err, size_t errsz) {
  return npu_xdna_gemv_i8_ctx_create_with_b(xclbin_path, instr_bin_path, kernel_name,
                                            maxM, maxK, maxN, nullptr, 0, out_ctx, err, errsz);
}

extern "C" void npu_xdna_gemv_i8_ctx_destroy(npu_xdna_gemv_i8_ctx_t *ctx) {
  delete ctx;
}

extern "C" int npu_xdna_gemv_i8_ctx_run(npu_xdna_gemv_i8_ctx_t *ctx,
                                        const int8_t *A, const int8_t *B, int32_t *C_out,
                                        int M, int K, int N, int verify,
                                        npu_xdna_gemm_result_t *out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  if (!ctx) { out->ok = 0; copy_msg(out->message, "ctx is null"); return 0; }
  copy_msg(out->kernel_name, ctx->kernel_name);
  if (M <= 0 || K <= 0 || N <= 0) { out->ok = 0; copy_msg(out->message, "M/K/N must be > 0"); return 0; }
  const size_t a_sz = (size_t)M * (size_t)K;
  const size_t b_sz = (size_t)K * (size_t)N;
  const size_t c_sz = (size_t)M * (size_t)N * sizeof(int32_t);
  if (a_sz > ctx->a_cap || b_sz > ctx->b_cap || c_sz > ctx->c_cap) {
    out->ok = 0;
    char m[256]; std::snprintf(m, sizeof(m), "shape %dx%dx%d exceeds context capacity %dx%dx%d", M,K,N, ctx->maxM,ctx->maxK,ctx->maxN);
    copy_msg(out->message, m);
    return 0;
  }
  if (!A || !C_out) { out->ok = 0; copy_msg(out->message, "A/C_out must be non-null"); return 0; }
  /* B-pointer contract: static-B contexts take no per-call weights (B == nullptr);
   * dynamic contexts require them. Fail fast instead of memcpy-ing garbage or
   * silently ignoring a stray weight pointer during inference. */
  if (ctx->static_b) {
    if (B != nullptr) { out->ok = 0; copy_msg(out->message, "gemv_i8_ctx_run: static_b context requires B == nullptr"); return 0; }
    if ((size_t)K * (size_t)N != ctx->b_static_bytes) {
      out->ok = 0;
      char m[160]; std::snprintf(m, sizeof(m), "gemv_i8_ctx_run: K*N (%d) does not match uploaded weight block (%zu bytes)", K * N, ctx->b_static_bytes);
      copy_msg(out->message, m);
      return 0;
    }
  } else if (!B) {
    out->ok = 0; copy_msg(out->message, "gemv_i8_ctx_run: B must be non-null for dynamic-weight context"); return 0;
  }

  try {
    std::memcpy(ctx->a_map, A, a_sz);
    /* Padding rows M..maxM-1 of bo_a: zero them so kernel lanes never read
     * stale/garbage bytes (deterministic int32 accumulation on padded rows). */
    size_t a_sync_sz = a_sz;
    if (M < ctx->maxM) {
      const size_t pad_end = std::min((size_t)ctx->maxM * (size_t)K, ctx->a_cap);
      if (pad_end > a_sz) {
        std::memset(ctx->a_map + a_sz, 0, pad_end - a_sz);
        a_sync_sz = pad_end;
      }
    }
    if (!ctx->static_b) {
      std::memcpy(ctx->b_map, B, b_sz);
      ctx->bo_b->sync(XCL_BO_SYNC_BO_TO_DEVICE, b_sz, 0);
    }
    /* C: zero + TO_DEVICE sync cover only the useful M*N region. The AIE kernel
     * zeroes its accumulators internally (zero_kernel before the K loop) and
     * overwrites all maxM rows in device memory, so stale padding rows are
     * harmless; FROM_DEVICE below pulls back strictly c_sz bytes as well. */
    std::memset(ctx->c_map, 0, c_sz);
    ctx->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_sync_sz, 0);
    ctx->bo_c->sync(XCL_BO_SYNC_BO_TO_DEVICE, c_sz, 0);

    unsigned int opcode = 3u;
    unsigned int ninst = (unsigned int)(ctx->instr_bytes / 4);

    xrt::run run(*ctx->kernel);
    run.set_arg(0, opcode);
    run.set_arg(1, *ctx->bo_instr);
    run.set_arg(2, ninst);
    run.set_arg(3, *ctx->bo_a);
    run.set_arg(4, *ctx->bo_b);
    run.set_arg(5, *ctx->bo_c);

    auto t0 = std::chrono::high_resolution_clock::now();
    run.start();
    auto state = run.wait(10000);
    auto t1 = std::chrono::high_resolution_clock::now();
    out->npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out->ert_cmd_state = (unsigned int)state;

    if (state != ERT_CMD_STATE_COMPLETED) {
      std::string msg = std::string("run wait returned state=") + std::to_string((int)state) +
                        " (" + ert_state_name((unsigned int)state) + ")";
      capture_aie_diagnostics(msg);
      out->ok = 0; copy_msg(out->message, msg); return 0;
    }

    ctx->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_sz, 0);
    std::memcpy(C_out, ctx->c_map, c_sz);

    /* CPU reference: C[m,n] = sum_k A[m,k] * B[n*K + k]  (B col-major [N,K]).
     * In static-B mode the weights live in bo_b's mapped host memory. */
    const int8_t *B_ref = ctx->static_b ? ctx->b_map : B;
    out->mismatches = 0;
    if (verify) {
      int printed = 0;
      for (int i = 0; i < M && out->mismatches < 10000; i++) {
        for (int j = 0; j < N; j++) {
          int acc = 0;
          const int8_t *a_row = A + (size_t)i * K;
          const int8_t *b_col = B_ref + (size_t)j * K;
          for (int k = 0; k < K; k++) acc += (int)a_row[k] * (int)b_col[k];
          if (C_out[(size_t)i * N + j] != acc) {
            out->mismatches++;
            if (printed < 5) {
              fprintf(stderr, "first@(r,c): got=%d exp=%d at (%d,%d)\n",
                      C_out[(size_t)i * N + j], acc, i, j);
              printed++;
            }
          }
        }
      }
    }

    out->ok = (out->mismatches == 0) ? 1 : 0;
    char m[256];
    if (out->ok) std::snprintf(m, sizeof(m), "GEMV i8 %dx%dx%d on NPU OK (%.2f ms, verify=%s)", M,K,N,out->npu_ms, verify?"yes":"no");
    else std::snprintf(m, sizeof(m), "GEMV i8 %dx%dx%d NPU ran but mismatches=%d (%.2f ms, state=%s)", M,K,N,out->mismatches,out->npu_ms, ert_state_name(out->ert_cmd_state));
    copy_msg(out->message, m);
    return 0;
  } catch (const std::exception &e) {
    std::string msg = std::string("gemv_i8_ctx_run: ") + e.what();
    capture_aie_diagnostics(msg);
    out->ok = 0; copy_msg(out->message, msg); return 0;
  } catch (...) {
    out->ok = 0; copy_msg(out->message, "gemv_i8_ctx_run: unknown exception"); return 0;
  }
}

/* ---------------------------------------------------------------------------
 * Shared device context layer (Phase 3.4 step 3)
 *
 * One npu_xdna_dev_ctx_t per xclbin+kernel shape owns the expensive XRT state
 * (device, hw_context, kernel, instr BO, shared A/C scratch). Weight objects
 * own only their bo_b and are synced once at load time, so ~100 prepacked
 * tensors cost 1 hw_context instead of ~100 (WDDM caps them per process).
 *
 * run() serializes on dev->run_mu: safe to share one ctx across weights and
 * threads; concurrent runs are correct but not faster (single NPU queue).
 * ------------------------------------------------------------------------- */

struct npu_xdna_scratch_param {
  std::string name;
  unsigned index = 0;
  std::string type;
  std::string kind;   // "core" | "addr" | "repeat"
  int32_t minv = 0;
  int32_t maxv = 0;
};

struct npu_xdna_dev_ctx {
  enum class mode_t { XCLBIN, ELF_MB8, XCLBIN_MSLOT, XCLBIN_MSLOT_PERSLOT, XCLBIN_MSLOT_GATEUP, XCLBIN_MSLOT_UNIFIED };

  mode_t mode = mode_t::XCLBIN;
  std::mutex run_mu;             /* run() uses shared A/C scratch */
  int refcount = 1;
  int maxE = 0;                  /* mb8/mslot: number of expert slots (0 for plain xclbin) */
  int maxM = 0, maxK = 0, maxN = 0;
  /* Unified ctx: compiled gateup shape (guK,guN) and down shape (dnK,dnN). */
  int guK = 0, guN = 0, dnK = 0, dnN = 0;
  size_t a_cap = 0, c_cap = 0;   /* A bytes: [maxM*maxK] int8. C bytes: [maxM*maxN] i32 (xclbin) or [maxM*maxE*maxN] i32 (mb8/mslot) or [maxM*maxE*2*maxN] i32 (gateup). */

  /* Unified maxE=8 time-mux: host-patched B-arg DDR_PATCH addends. Each op
   * is (word position of the uint64 plus inside the mapped instr BO, slot
   * index 0..maxE-1, static plus from the compiled stream). */
  struct b_patch_op {
    size_t word_pos = 0;
    int slot = 0;
    uint64_t base_plus = 0;
  };
  std::vector<b_patch_op> gu_b_patches;
  std::vector<b_patch_op> dn_b_patches;

  /* XCLBIN mode (also XCLBIN_MSLOT/GATEUP use xclbin+instr fields) */
  xrt::xclbin xclbin;
  std::string kernel_name;
  size_t instr_bytes = 0;
  size_t instr2_bytes = 0;       /* unified: down instruction stream (bo_instr = gateup) */

  /* ELF_MB8 mode */
  std::unique_ptr<xrt::elf> elf;
  std::string kernel_group;
  int arg_a = -1, arg_b = -1, arg_c = -1;
  std::vector<unsigned> slot_indices; /* e_id_s -> scratchpad slot index */
  std::map<std::string, npu_xdna_scratch_param> scratch_params;
  size_t scratchpad_size_bytes = 0;

  /* Common XRT handles */
  xrt::device device;
  std::unique_ptr<xrt::hw_context> context;
  std::unique_ptr<xrt::kernel> kernel;
  std::unique_ptr<xrt::bo> bo_a;   /* shared activation scratch */
  std::unique_ptr<xrt::bo> bo_c;   /* shared output scratch */
  std::unique_ptr<xrt::bo> bo_instr; /* XCLBIN modes only */
  std::unique_ptr<xrt::bo> bo_instr2; /* unified: down instruction stream */
  int8_t *a_map = nullptr;
  int32_t *c_map = nullptr;
  void *instr_map = nullptr;      /* XCLBIN modes only */
  void *instr2_map = nullptr;     /* unified: down instruction stream */
};

struct npu_xdna_weight_bo {
  npu_xdna_dev_ctx *dev = nullptr;   /* borrowed; kept alive by the registry */
  std::unique_ptr<xrt::bo> bo_b;     /* [E*K*N] or [K*N] int8, HOST_ONLY, synced once */
  int8_t *b_map = nullptr;           /* host view of the uploaded weights */
  size_t b_bytes = 0;
  int K = 0;
  int N = 0;
  int E = 1;                         /* 1 for single-matrix, >1 for v2 expert block */
  int int4 = 0;                      /* 0 = int8 [N*K]; 1 = packed uint4 N-pair [N/2*K] */
  bool pinned = false;               /* parent BO pages held by VirtualLock */
  npu_xdna_weight_bo *parent = nullptr; /* sub-BO view owner (for diagnostics) */
  size_t parent_offset = 0;          /* byte offset inside parent BO */
  ~npu_xdna_weight_bo() {
    if (b_map) unregister_weight_bo_map(b_map);
    if (pinned && b_map) unpin_weight_bo_map(b_map, b_bytes);
  }
};


static int parse_scratchpad_params(const std::string &path,
                                   npu_xdna_dev_ctx_t *ctx,
                                   const char *expected_kernel_name,
                                   std::string &err) {
  std::ifstream f(path);
  if (!f.is_open()) { err = std::string("cannot open params file: ") + path; return -1; }

  unsigned numParams = 0, numSlots = 0;
  if (!(f >> numParams >> numSlots)) { err = "params: missing header <numParams> <numSlots>"; return -1; }
  ctx->scratchpad_size_bytes = (size_t)numSlots * 4u;

  for (unsigned i = 0; i < numParams; i++) {
    std::string name, slot, type, kind, minv, maxv;
    if (!(f >> name >> slot >> type >> kind >> minv >> maxv)) {
      err = "params: malformed parameter entry " + std::to_string(i);
      return -1;
    }
    if (slot == "-") continue; // unslotted
    unsigned long idx = 0;
    try { idx = std::stoul(slot); }
    catch (...) { err = "params: bad slot for " + name; return -1; }
    if (idx >= numSlots) { err = "params: slot out of range for " + name; return -1; }

    npu_xdna_scratch_param p;
    p.name = name;
    p.index = (unsigned)idx;
    p.type = type;
    p.kind = kind;
    auto parse_i32 = [](const std::string &s, int32_t &out) -> bool {
      if (s == "-") { out = 0; return true; }
      try { long long v = std::stoll(s);
            if (v < (long long)INT32_MIN || v > (long long)INT32_MAX) return false;
            out = (int32_t)v; return true; }
      catch (...) { return false; }
    };
    if (!parse_i32(minv, p.minv) || !parse_i32(maxv, p.maxv)) {
      err = "params: bad min/max for " + name; return -1;
    }
    ctx->scratch_params[name] = p;
  }

  unsigned numJoint = 0;
  if (!(f >> numJoint)) { err = "params: missing joint-bounds count"; return -1; }
  for (unsigned i = 0; i < numJoint; i++) {
    std::string len, off, step, mx;
    if (!(f >> len >> off >> step >> mx)) { err = "params: malformed joint bound"; return -1; }
    (void)len; (void)off; (void)step; (void)mx;
  }

  unsigned numCommands = 0;
  if (!(f >> numCommands)) { err = "params: missing command count"; return -1; }
  bool saw_expected = false;
  for (unsigned i = 0; i < numCommands; i++) {
    std::string cmd;
    unsigned nread = 0;
    if (!(f >> cmd >> nread)) { err = "params: malformed command header"; return -1; }
    std::vector<std::string> names;
    for (unsigned j = 0; j < nread; j++) {
      std::string pn; if (!(f >> pn)) { err = "params: malformed command param list"; return -1; }
      names.push_back(pn);
    }
    if (!expected_kernel_name || !expected_kernel_name[0] || cmd == expected_kernel_name) {
      saw_expected = true;
      int max_eid = -1;
      for (auto &pn : names) {
        if (pn.rfind("e_id_", 0) == 0) {
          int v = std::atoi(pn.c_str() + 5);
          if (v > max_eid) max_eid = v;
        }
      }
      if (max_eid >= 0) {
        ctx->slot_indices.assign((size_t)max_eid + 1, 0u);
        for (int s = 0; s <= max_eid; s++) {
          std::string key = std::string("e_id_") + std::to_string(s);
          auto it = ctx->scratch_params.find(key);
          if (it == ctx->scratch_params.end()) {
            err = "params: command references missing param " + key;
            return -1;
          }
          if (it->second.kind != "addr") {
            err = "params: " + key + " must be addr kind";
            return -1;
          }
          ctx->slot_indices[(size_t)s] = it->second.index;
        }
      }
      if (!expected_kernel_name || !expected_kernel_name[0]) ctx->kernel_name = cmd;
    }
  }
  if (!saw_expected) {
    err = std::string("params: command not found: ") + (expected_kernel_name ? expected_kernel_name : "(default)");
    return -1;
  }

  // optional offset multiples section (consumed/ignored; range check is enough for mb8)
  unsigned numMult = 0;
  if (f >> numMult) {
    for (unsigned i = 0; i < numMult; i++) {
      std::string pn; int32_t mult = 0;
      if (!(f >> pn >> mult)) break;
      (void)pn; (void)mult;
    }
  }
  return 0;
}

extern "C" int npu_xdna_dev_ctx_create(const char *xclbin_path,
                                       const char *instr_bin_path,
                                       const char *kernel_name,
                                       int maxM, int maxK, int maxN,
                                       npu_xdna_dev_ctx_t **out_ctx,
                                       char *err, size_t errsz) {
  if (out_ctx) *out_ctx = nullptr;
  if (!xclbin_path || !instr_bin_path || !out_ctx) {
    set_msg(err, errsz, "xclbin_path, instr_bin_path and out_ctx are required");
    return -1;
  }
  if (maxM <= 0 || maxK <= 0 || maxN <= 0) {
    set_msg(err, errsz, "maxM/maxK/maxN must be > 0");
    return -1;
  }
  try {
    std::string instr = read_file(instr_bin_path);
    if (instr.empty() || (instr.size() % 4) != 0)
      throw std::runtime_error("instruction binary is empty or not 4-byte aligned");

    auto ctx = std::make_unique<npu_xdna_dev_ctx>();
    ctx->mode = npu_xdna_dev_ctx::mode_t::XCLBIN;
    ctx->kernel_name = kernel_name && kernel_name[0] ? kernel_name : "";
    ctx->maxM = maxM; ctx->maxK = maxK; ctx->maxN = maxN;
    ctx->instr_bytes = instr.size();
    ctx->a_cap = (size_t)maxM * (size_t)maxK;          /* int8 */
    ctx->c_cap = (size_t)maxM * (size_t)maxN * sizeof(int32_t);

    ctx->device = xrt::device(0);
    ctx->xclbin = xrt::xclbin(std::string(xclbin_path));
    ctx->kernel_name = pick_kernel_name(ctx->xclbin, kernel_name);
    ctx->device.register_xclbin(ctx->xclbin);
    ctx->context = std::make_unique<xrt::hw_context>(ctx->device, ctx->xclbin.get_uuid());
    ctx->kernel = std::make_unique<xrt::kernel>(*ctx->context, ctx->kernel_name);

    /* Same BO layout as the gemv_i8 path: instr CACHEABLE (group 1),
     * A/C HOST_ONLY (groups 3/5). Weight bo_b uses group 4 at create time. */
    ctx->bo_instr = std::make_unique<xrt::bo>(ctx->device, ctx->instr_bytes,
                                              xrt::bo::flags::cacheable, ctx->kernel->group_id(1));
    ctx->bo_a = std::make_unique<xrt::bo>(ctx->device, ctx->a_cap,
                                          XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(3));
    ctx->bo_c = std::make_unique<xrt::bo>(ctx->device, ctx->c_cap,
                                          XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(5));

    ctx->instr_map = ctx->bo_instr->map<void*>();
    ctx->a_map = ctx->bo_a->map<int8_t*>();
    ctx->c_map = ctx->bo_c->map<int32_t*>();
    if (!ctx->instr_map || !ctx->a_map || !ctx->c_map)
      throw std::runtime_error("xrt::bo::map returned null");

    std::memcpy(ctx->instr_map, instr.data(), instr.size());
    ctx->bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE, ctx->instr_bytes, 0);

    *out_ctx = ctx.release();
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string("dev_ctx_create: ") + e.what());
    return -1;
  } catch (...) {
    set_msg(err, errsz, "dev_ctx_create: unknown exception");
    return -1;
  }
}

extern "C" int npu_xdna_dev_ctx_create_elf(const char *elf_path,
                                           const char *params_path,
                                           const char *kernel_name,
                                           int maxM, int maxK, int maxN, int maxE,
                                           npu_xdna_dev_ctx_t **out_ctx,
                                           char *err, size_t errsz) {
  if (out_ctx) *out_ctx = nullptr;
  if (!elf_path || !params_path || !out_ctx) {
    set_msg(err, errsz, "elf_path, params_path and out_ctx are required");
    return -1;
  }
  if (maxM <= 0 || maxK <= 0 || maxN <= 0 || maxE <= 0) {
    set_msg(err, errsz, "maxM/maxK/maxN/maxE must be > 0");
    return -1;
  }
  try {
    auto ctx = std::make_unique<npu_xdna_dev_ctx>();
    ctx->mode = npu_xdna_dev_ctx::mode_t::ELF_MB8;
    ctx->kernel_name = kernel_name && kernel_name[0] ? kernel_name : "";
    ctx->maxM = maxM; ctx->maxK = maxK; ctx->maxN = maxN; ctx->maxE = maxE;
    ctx->a_cap = (size_t)maxM * (size_t)maxK; /* int8 */
    ctx->c_cap = (size_t)maxM * (size_t)maxE * (size_t)maxN * sizeof(int32_t); /* slot-major */

    std::string perr;
    if (parse_scratchpad_params(params_path, ctx.get(), kernel_name, perr) != 0) {
      set_msg(err, errsz, std::string("dev_ctx_create_elf: ") + perr);
      return -1;
    }
    if ((int)ctx->slot_indices.size() != maxE) {
      char m[256];
      std::snprintf(m, sizeof(m),
                    "dev_ctx_create_elf: params expose %zu e_id slots but maxE=%d",
                    ctx->slot_indices.size(), maxE);
      set_msg(err, errsz, m);
      return -1;
    }
    if (ctx->kernel_name.empty()) {
      set_msg(err, errsz, "dev_ctx_create_elf: kernel_name is empty (params did not name a command)");
      return -1;
    }

    ctx->device = xrt::device(0);
    ctx->elf = std::make_unique<xrt::elf>(std::string(elf_path));
    ctx->context = std::make_unique<xrt::hw_context>(ctx->device, *ctx->elf);
    ctx->kernel = std::make_unique<xrt::kernel>(*ctx->context, ctx->kernel_name);

    /* Full-ELF mb8 sequence args: (A, B, C) => indices 0,1,2. */
    ctx->arg_a = 0; ctx->arg_b = 1; ctx->arg_c = 2;
    ctx->bo_a = std::make_unique<xrt::bo>(ctx->device, ctx->a_cap,
                                          XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(ctx->arg_a));
    ctx->bo_c = std::make_unique<xrt::bo>(ctx->device, ctx->c_cap,
                                          XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(ctx->arg_c));

    ctx->a_map = ctx->bo_a->map<int8_t*>();
    ctx->c_map = ctx->bo_c->map<int32_t*>();
    if (!ctx->a_map || !ctx->c_map)
      throw std::runtime_error("xrt::bo::map returned null");

    *out_ctx = ctx.release();
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string("dev_ctx_create_elf: ") + e.what());
    return -1;
  } catch (...) {
    set_msg(err, errsz, "dev_ctx_create_elf: unknown exception");
    return -1;
  }
}

void npu_xdna_dev_ctx_retain(npu_xdna_dev_ctx_t *ctx) {
  if (ctx) ctx->refcount++;
}

int npu_xdna_dev_ctx_release(npu_xdna_dev_ctx_t *ctx) {
  if (!ctx) return 0;
  if (--ctx->refcount > 0) return ctx->refcount;
  /* Explicit child->parent teardown (spike #1 AV fix): release every XRT handle
   * in dependency order - BOs first, then kernel, hw_context, elf, and finally
   * the by-value xclbin/device members with `delete ctx`. reset() makes each
   * step idempotent and turns the implicit member destruction below into a
   * no-op for these fields, so teardown order never depends on declaration
   * order. (The old hand-rolled attempt crashed because it reset kernel/context
   * while BOs were still attached; this order is strictly children-first.) */
  if (ctx->bo_instr) { ctx->instr_map = nullptr; ctx->bo_instr.reset(); }
  if (ctx->bo_instr2) { ctx->instr2_map = nullptr; ctx->bo_instr2.reset(); }
  ctx->bo_a.reset(); ctx->a_map = nullptr;
  ctx->bo_c.reset(); ctx->c_map = nullptr;
  ctx->kernel.reset();
  ctx->context.reset();
  ctx->elf.reset();   /* ELF_MB8 mode only; no-op in XCLBIN mode */
  delete ctx;         /* xclbin/device are by-value members: die here, last */
  return 0;
}

/* Shared body of npu_xdna_weight_bo_create()/_v2(): the caller has already
 * validated b_bytes against its own layout rule (K*N vs E*K*N). */
static int weight_bo_create_core(npu_xdna_dev_ctx_t *dev,
                                 const int8_t *B, size_t b_bytes,
                                 int K, int N, int E, int int4,
                                 npu_xdna_weight_bo_t **out_w,
                                 char *err, size_t errsz) {
  if (K > dev->maxK || N > dev->maxN) {
    char m[160]; std::snprintf(m, sizeof(m), "weight_bo_create: K=%d N=%d exceeds dev ctx capacity %dx%d", K, N, dev->maxK, dev->maxN);
    set_msg(err, errsz, m);
    return -1;
  }
  /* Note: E is the number of experts in the weight bank (E_total for v2),
   * NOT the kernel slot count (dev->maxE). A v2 bank may hold many more
   * experts than the multi-slot kernel has slots, so do not cap E by maxE. */
  try {
    auto w = std::make_unique<npu_xdna_weight_bo>();
    /* BO group_id is mode-dependent: xclbin path uses (opcode,instr,ninst,A,B,C) => B arg 4;
     * full-ELF mb8 uses (A,B,C) => B arg index 1. */
    const int b_arg = (dev->mode == npu_xdna_dev_ctx::mode_t::ELF_MB8) ? dev->arg_b : 4;
    w->bo_b = std::make_unique<xrt::bo>(dev->device, b_bytes,
                                        weight_bo_flags(), dev->kernel->group_id(b_arg));
    w->b_map = w->bo_b->map<int8_t*>();
    if (!w->b_map) throw std::runtime_error("xrt::bo::map returned null");

    std::memcpy(w->b_map, B, b_bytes);
    w->bo_b->sync(XCL_BO_SYNC_BO_TO_DEVICE, b_bytes, 0);   /* once, at load time */
    w->dev = dev;
    w->b_bytes = b_bytes;
    w->K = K; w->N = N; w->E = E; w->int4 = int4;
    register_weight_bo_map(w->b_map, b_bytes);
    w->pinned = pin_weight_bo_map(w->b_map, b_bytes);

    *out_w = w.release();
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string("weight_bo_create: ") + e.what());
    return -1;
  } catch (...) {
    set_msg(err, errsz, "weight_bo_create: unknown exception");
    return -1;
  }
}

extern "C" int npu_xdna_weight_bo_create(npu_xdna_dev_ctx_t *dev,
                                         const int8_t *B, size_t b_bytes,
                                         int K, int N,
                                         npu_xdna_weight_bo_t **out_w,
                                         char *err, size_t errsz) {
  if (out_w) *out_w = nullptr;
  if (!dev || !B || !out_w) {
    set_msg(err, errsz, "dev, B and out_w are required");
    return -1;
  }
  if (K <= 0 || N <= 0) {
    set_msg(err, errsz, "K/N must be > 0");
    return -1;
  }
  const size_t need = (size_t)K * (size_t)N;
  if (b_bytes != need) {
    char m[160]; std::snprintf(m, sizeof(m), "weight_bo_create: b_bytes=%zu does not match K*N=%zu", b_bytes, need);
    set_msg(err, errsz, m);
    return -1;
  }
  return weight_bo_create_core(dev, B, b_bytes, K, N, 1, 0, out_w, err, errsz);
}

/* Packed uint4 N-pair weight BO: b_bytes = K*(N/2) (layout [N/2][K] bytes,
 * low nibble channel 2p, high nibble 2p+1, offset-binary u=q+8). */
extern "C" int npu_xdna_weight_bo_create_u4n(npu_xdna_dev_ctx_t *dev,
                                             const int8_t *B, size_t b_bytes,
                                             int K, int N,
                                             npu_xdna_weight_bo_t **out_w,
                                             char *err, size_t errsz) {
  if (out_w) *out_w = nullptr;
  if (!dev || !B || !out_w) {
    set_msg(err, errsz, "dev, B and out_w are required");
    return -1;
  }
  if (K <= 0 || N <= 0 || (N & 1)) {
    set_msg(err, errsz, "K/N must be > 0 and N even for uint4 N-pair");
    return -1;
  }
  const size_t need = (size_t)K * (size_t)(N / 2);
  if (b_bytes != need) {
    char m[192]; std::snprintf(m, sizeof(m),
        "weight_bo_create_u4n: b_bytes=%zu does not match K*(N/2)=%zu", b_bytes, need);
    set_msg(err, errsz, m);
    return -1;
  }
  return weight_bo_create_core(dev, B, b_bytes, K, N, 1, 1, out_w, err, errsz);
}

extern "C" int npu_xdna_weight_bo_create_v2(npu_xdna_dev_ctx_t *dev,
                                            const int8_t *B, size_t b_bytes,
                                            int K, int N, int E,
                                            npu_xdna_weight_bo_t **out_w,
                                            char *err, size_t errsz) {
  if (out_w) *out_w = nullptr;
  if (!dev || !B || !out_w) {
    set_msg(err, errsz, "dev, B and out_w are required");
    return -1;
  }
  if (K <= 0 || N <= 0 || E <= 0) {
    set_msg(err, errsz, "K/N/E must be > 0");
    return -1;
  }
  const size_t need = (size_t)E * (size_t)K * (size_t)N;
  if (b_bytes != need) {
    char m[160]; std::snprintf(m, sizeof(m), "weight_bo_create_v2: b_bytes=%zu does not match E*K*N=%zu", b_bytes, need);
    set_msg(err, errsz, m);
    return -1;
  }
  return weight_bo_create_core(dev, B, b_bytes, K, N, E, 0, out_w, err, errsz);
}

/* Packed uint4 v2 block: b_bytes = E*K*(N/2). */
extern "C" int npu_xdna_weight_bo_create_v2_u4n(npu_xdna_dev_ctx_t *dev,
                                                const int8_t *B, size_t b_bytes,
                                                int K, int N, int E,
                                                npu_xdna_weight_bo_t **out_w,
                                                char *err, size_t errsz) {
  if (out_w) *out_w = nullptr;
  if (!dev || !B || !out_w) {
    set_msg(err, errsz, "dev, B and out_w are required");
    return -1;
  }
  if (K <= 0 || N <= 0 || E <= 0 || (N & 1)) {
    set_msg(err, errsz, "K/N/E must be > 0 and N even for uint4 N-pair");
    return -1;
  }
  const size_t need = (size_t)E * (size_t)K * (size_t)(N / 2);
  if (b_bytes != need) {
    char m[192]; std::snprintf(m, sizeof(m),
        "weight_bo_create_v2_u4n: b_bytes=%zu does not match E*K*(N/2)=%zu", b_bytes, need);
    set_msg(err, errsz, m);
    return -1;
  }
  return weight_bo_create_core(dev, B, b_bytes, K, N, E, 1, out_w, err, errsz);
}

/* Shared pair-BO builder: interleave [E][gate(mat)|up(mat)] where mat is the
 * per-expert matrix size in bytes (K*N int8 or K*(N/2) packed uint4). */
static int weight_bo_create_pair_core(npu_xdna_dev_ctx_t *dev,
                                      const int8_t *Bg, const int8_t *Bu,
                                      size_t b_bytes_each, size_t mat,
                                      int K, int N, int E, int int4,
                                      const char *api,
                                      npu_xdna_weight_bo_t **out_w,
                                      char *err, size_t errsz) {
  if (out_w) *out_w = nullptr;
  if (!dev || !Bg || !Bu || !out_w) {
    set_msg(err, errsz, "dev, Bg, Bu and out_w are required");
    return -1;
  }
  if (K <= 0 || N <= 0 || E <= 0 || (int4 && (N & 1))) {
    set_msg(err, errsz, "K/N/E must be > 0 (N even for uint4 N-pair)");
    return -1;
  }
  const size_t need = (size_t)E * mat;
  if (b_bytes_each != need) {
    char m[224]; std::snprintf(m, sizeof(m),
        "%s: b_bytes_each=%zu does not match E*%s=%zu",
        api, b_bytes_each, int4 ? "K*(N/2)" : "K*N", need);
    set_msg(err, errsz, m);
    return -1;
  }
  if (K > dev->maxK || N > dev->maxN) {
    char m[160]; std::snprintf(m, sizeof(m),
        "%s: K=%d N=%d exceeds dev ctx capacity %dx%d",
        api, K, N, dev->maxK, dev->maxN);
    set_msg(err, errsz, m);
    return -1;
  }
  const size_t total = 2u * need;
  try {
    auto w = std::make_unique<npu_xdna_weight_bo>();
    const int b_arg = (dev->mode == npu_xdna_dev_ctx::mode_t::ELF_MB8) ? dev->arg_b : 4;
    w->bo_b = std::make_unique<xrt::bo>(dev->device, total,
                                        weight_bo_flags(), dev->kernel->group_id(b_arg));
    w->b_map = w->bo_b->map<int8_t*>();
    if (!w->b_map) throw std::runtime_error("xrt::bo::map returned null");

    /* Interleave per expert: [gate(mat) | up(mat)]. */
    for (int e = 0; e < E; e++) {
      int8_t *dst = w->b_map + (size_t)e * 2u * mat;
      std::memcpy(dst, Bg + (size_t)e * mat, mat);
      std::memcpy(dst + mat, Bu + (size_t)e * mat, mat);
    }
    w->bo_b->sync(XCL_BO_SYNC_BO_TO_DEVICE, total, 0);
    w->dev = dev;
    w->b_bytes = total;
    w->K = K; w->N = N; w->E = E; w->int4 = int4;
    register_weight_bo_map(w->b_map, total);
    w->pinned = pin_weight_bo_map(w->b_map, total);

    *out_w = w.release();
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string(api) + ": " + e.what());
    return -1;
  } catch (...) {
    set_msg(err, errsz, std::string(api) + ": unknown exception");
    return -1;
  }
}

extern "C" int npu_xdna_weight_bo_create_v2_pair(npu_xdna_dev_ctx_t *dev,
                                                  const int8_t *Bg, const int8_t *Bu,
                                                  size_t b_bytes_each,
                                                  int K, int N, int E,
                                                  npu_xdna_weight_bo_t **out_w,
                                                  char *err, size_t errsz) {
  return weight_bo_create_pair_core(dev, Bg, Bu, b_bytes_each,
                                    (size_t)K * (size_t)N, K, N, E, 0,
                                    "weight_bo_create_v2_pair", out_w, err, errsz);
}

extern "C" int npu_xdna_weight_bo_create_v2_pair_u4n(npu_xdna_dev_ctx_t *dev,
                                                       const int8_t *Bg, const int8_t *Bu,
                                                       size_t b_bytes_each,
                                                       int K, int N, int E,
                                                       npu_xdna_weight_bo_t **out_w,
                                                       char *err, size_t errsz) {
  const size_t mat = (K > 0 && N > 0) ? (size_t)K * (size_t)(N / 2) : 0u;
  return weight_bo_create_pair_core(dev, Bg, Bu, b_bytes_each, mat, K, N, E, 1,
                                    "weight_bo_create_v2_pair_u4n", out_w, err, errsz);
}

static int weight_bo_sub_core(npu_xdna_dev_ctx_t *dev,
                              npu_xdna_weight_bo_t *parent,
                              size_t offset_bytes, int K, int N,
                              size_t mat, int int4, const char *api,
                              npu_xdna_weight_bo_t **out_w,
                              char *err, size_t errsz) {
  if (out_w) *out_w = nullptr;
  if (!dev || !parent || !out_w) {
    set_msg(err, errsz, "dev, parent and out_w are required");
    return -1;
  }
  if (K <= 0 || N <= 0) {
    set_msg(err, errsz, "K/N must be > 0");
    return -1;
  }
  const size_t view_bytes = mat;
  if (offset_bytes + view_bytes > parent->b_bytes) {
    char m[224]; std::snprintf(m, sizeof(m),
        "%s: offset %zu + view %zu exceeds parent b_bytes %zu",
        api, offset_bytes, view_bytes, parent->b_bytes);
    set_msg(err, errsz, m);
    return -1;
  }
  try {
    auto w = std::make_unique<npu_xdna_weight_bo>();
    /* Sub-buffer of the parent BO: shares physical pages + memory group with it.
     * No map/sync here - run() only needs the handle for set_arg(4, ...). */
    w->bo_b = std::make_unique<xrt::bo>(*parent->bo_b, view_bytes, offset_bytes);
    w->dev = dev;
    w->b_map = nullptr;
    w->b_bytes = view_bytes;
    w->K = K; w->N = N; w->E = 1; w->int4 = int4;
    w->parent = parent;
    w->parent_offset = offset_bytes;
    *out_w = w.release();
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string(api) + ": " + e.what());
    return -1;
  } catch (...) {
    set_msg(err, errsz, std::string(api) + ": unknown exception");
    return -1;
  }
}

extern "C" int npu_xdna_weight_bo_sub(npu_xdna_dev_ctx_t *dev,
                                      npu_xdna_weight_bo_t *parent,
                                      size_t offset_bytes, int K, int N,
                                      npu_xdna_weight_bo_t **out_w,
                                      char *err, size_t errsz) {
  return weight_bo_sub_core(dev, parent, offset_bytes, K, N,
                            (size_t)K * (size_t)N, 0, "weight_bo_sub",
                            out_w, err, errsz);
}

extern "C" int npu_xdna_weight_bo_sub_u4n(npu_xdna_dev_ctx_t *dev,
                                          npu_xdna_weight_bo_t *parent,
                                          size_t offset_bytes, int K, int N,
                                          npu_xdna_weight_bo_t **out_w,
                                          char *err, size_t errsz) {
  if (N <= 0 || (N & 1)) {
    if (out_w) *out_w = nullptr;
    set_msg(err, errsz, "weight_bo_sub_u4n: N must be > 0 and even");
    return -1;
  }
  return weight_bo_sub_core(dev, parent, offset_bytes, K, N,
                            (size_t)K * (size_t)(N / 2), 1, "weight_bo_sub_u4n",
                            out_w, err, errsz);
}

extern "C" int npu_xdna_weight_bo_sub_pair(npu_xdna_dev_ctx_t *dev,
                                           npu_xdna_weight_bo_t *parent,
                                           size_t offset_bytes, int K, int N,
                                           npu_xdna_weight_bo_t **out_w,
                                           char *err, size_t errsz) {
  return weight_bo_sub_core(dev, parent, offset_bytes, K, N,
                            2u * (size_t)K * (size_t)N, 0, "weight_bo_sub_pair",
                            out_w, err, errsz);
}

extern "C" int npu_xdna_weight_bo_sub_pair_u4n(npu_xdna_dev_ctx_t *dev,
                                               npu_xdna_weight_bo_t *parent,
                                               size_t offset_bytes, int K, int N,
                                               npu_xdna_weight_bo_t **out_w,
                                               char *err, size_t errsz) {
  if (N <= 0 || (N & 1)) {
    if (out_w) *out_w = nullptr;
    set_msg(err, errsz, "weight_bo_sub_pair_u4n: N must be > 0 and even");
    return -1;
  }
  return weight_bo_sub_core(dev, parent, offset_bytes, K, N,
                            (size_t)K * (size_t)N, 1, "weight_bo_sub_pair_u4n",
                            out_w, err, errsz);
}

void npu_xdna_weight_bo_destroy(npu_xdna_weight_bo_t *w) {
  delete w;
}

extern "C" int npu_xdna_dev_ctx_run(npu_xdna_dev_ctx_t *dev,
                                    npu_xdna_weight_bo_t *w,
                                    const int8_t *A, int32_t *C_out,
                                    int M, int K, int N,
                                    npu_xdna_gemm_result_t *out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  if (!dev || !w) { out->ok = 0; copy_msg(out->message, "dev/w is null"); return 0; }
  if (dev->mode != npu_xdna_dev_ctx::mode_t::XCLBIN) { out->ok = 0; copy_msg(out->message, "dev_ctx_run: called on non-xclbin (ELF) context; use run_mb8"); return 0; }
  copy_msg(out->kernel_name, dev->kernel_name);
  if (M <= 0 || K <= 0 || N <= 0) { out->ok = 0; copy_msg(out->message, "M/K/N must be > 0"); return 0; }
  const size_t a_sz = (size_t)M * (size_t)K;
  const size_t c_sz = (size_t)M * (size_t)N * sizeof(int32_t);
  if (a_sz > dev->a_cap || c_sz > dev->c_cap) {
    out->ok = 0;
    char m[192]; std::snprintf(m, sizeof(m), "shape %dx%dx%d exceeds dev ctx capacity %dx%dx%d", M,K,N, dev->maxM,dev->maxK,dev->maxN);
    copy_msg(out->message, m);
    return 0;
  }
  if (!A || !C_out) { out->ok = 0; copy_msg(out->message, "A/C_out must be non-null"); return 0; }
  {
    const size_t want = w->int4 ? (size_t)K * (size_t)(N / 2) : (size_t)K * (size_t)N;
    if (w->int4 && (N & 1)) { out->ok = 0; copy_msg(out->message, "dev_ctx_run: uint4 N-pair needs even N"); return 0; }
    if (w->b_bytes != want) {
      char m[192]; std::snprintf(m, sizeof(m),
          "dev_ctx_run: weight BO b_bytes=%zu != expected %zu (%s)", w->b_bytes, want,
          w->int4 ? "K*N/2 uint4" : "K*N int8");
      out->ok = 0; copy_msg(out->message, m); return 0;
    }
  }

  prefetch_weight_bos_once();
  std::lock_guard<std::mutex> lk(dev->run_mu);
  /* NPU_PROF=1: per-phase host timing for the dispatch-overhead spike
   * (docs/ARCHIVE.md). prep = A copy/pad + C memset,
   * sync_to = TO_DEVICE BO syncs, ctor = xrt::run build + set_args,
   * exec = start+wait (== npu_ms), back = FROM_DEVICE sync + C copy-out. */
  static const bool prof = getenv("NPU_PROF") != nullptr;
  using prof_clk = std::chrono::steady_clock;
  auto prof_us = [](prof_clk::time_point a, prof_clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
  };
  const auto wall0 = prof_clk::now();
  try {
    /* A: copy + zero-pad rows M..maxM-1 so kernel lanes never read stale bytes. */
    std::memcpy(dev->a_map, A, a_sz);
    size_t a_sync_sz = a_sz;
    if (M < dev->maxM) {
      const size_t pad_end = std::min((size_t)dev->maxM * (size_t)K, dev->a_cap);
      if (pad_end > a_sz) {
        std::memset(dev->a_map + a_sz, 0, pad_end - a_sz);
        a_sync_sz = pad_end;
      }
    }
    /* C: zero + TO_DEVICE sync cover only the useful M*N region (kernel zeroes
     * its accumulators internally and overwrites all maxM rows in device mem). */
    std::memset(dev->c_map, 0, c_sz);
    const auto t_prep = prof_clk::now();
    dev->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_sync_sz, 0);
    dev->bo_c->sync(XCL_BO_SYNC_BO_TO_DEVICE, c_sz, 0);
    const auto t_sync = prof_clk::now();
    const int8_t *rmap = w->parent ? w->parent->b_map : w->b_map;
    const size_t rbytes = w->parent ? w->parent->b_bytes : w->b_bytes;
    const int wres_pre = prof ? bo_res_pct(rmap, rbytes) : -1;

    unsigned int opcode = 3u;
    unsigned int ninst = (unsigned int)(dev->instr_bytes / 4);

    xrt::run run(*dev->kernel);
    run.set_arg(0, opcode);
    run.set_arg(1, *dev->bo_instr);
    run.set_arg(2, ninst);
    run.set_arg(3, *dev->bo_a);
    run.set_arg(4, *w->bo_b);
    run.set_arg(5, *dev->bo_c);
    const auto t_ctor = prof_clk::now();

    auto t0 = std::chrono::high_resolution_clock::now();
    run.start();
    const auto t_started = prof_clk::now();
    auto state = run.wait(10000);
    auto t1 = std::chrono::high_resolution_clock::now();
    const auto t_waited = prof_clk::now();
    out->npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out->ert_cmd_state = (unsigned int)state;
    const auto t_exec = t_waited;

    if (state != ERT_CMD_STATE_COMPLETED) {
      std::string msg = std::string("run wait returned state=") + std::to_string((int)state) +
                        " (" + ert_state_name((unsigned int)state) + ")";
      capture_aie_diagnostics(msg);
      out->ok = 0; copy_msg(out->message, msg); return 0;
    }

    dev->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_sz, 0);
    std::memcpy(C_out, dev->c_map, c_sz);
    if (prof) {
      const auto t_back = prof_clk::now();
      const int wres = bo_res_pct(rmap, rbytes);
      std::fprintf(stderr,
                   "[NPU_PROF] M=%d K=%d N=%d prep=%.1f sync_to=%.1f ctor=%.1f "
                   "start=%.1f wait=%.1f exec=%.1f back=%.1f wall=%.1f wres_pre=%d wres=%d us\n",
                   M, K, N, prof_us(wall0, t_prep), prof_us(t_prep, t_sync),
                   prof_us(t_sync, t_ctor), prof_us(t_ctor, t_started),
                   prof_us(t_started, t_waited), prof_us(t_ctor, t_exec),
                   prof_us(t_exec, t_back), prof_us(wall0, t_back), wres_pre, wres);
    }
    out->mismatches = 0;
    out->ok = 1;
    char m[192]; std::snprintf(m, sizeof(m), "GEMV %s %dx%dx%d on NPU OK (%.2f ms)",
                               w->int4 ? "u4n" : "i8", M,K,N,out->npu_ms);
    copy_msg(out->message, m);
    return 0;
  } catch (const std::exception &e) {
    std::string msg = std::string("dev_ctx_run: ") + e.what();
    capture_aie_diagnostics(msg);
    out->ok = 0; copy_msg(out->message, msg); return 0;
  } catch (...) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run: unknown exception"); return 0;
  }
}

extern "C" int npu_xdna_dev_ctx_run_mb8(npu_xdna_dev_ctx_t *dev,
                                        npu_xdna_weight_bo_t *w,
                                        const int8_t *A, int32_t *C_out,
                                        int M, int K, int N,
                                        const int32_t *expert_ids, int e_sel,
                                        npu_xdna_gemm_result_t *out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  if (!dev || !w) { out->ok = 0; copy_msg(out->message, "dev/w is null"); return 0; }
  copy_msg(out->kernel_name, dev->kernel_name);
  if (dev->mode != npu_xdna_dev_ctx::mode_t::ELF_MB8) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run_mb8: context is not ELF_MB8"); return 0;
  }
  if (!expert_ids || e_sel <= 0) { out->ok = 0; copy_msg(out->message, "expert_ids/e_sel invalid"); return 0; }
  if (M <= 0 || K <= 0 || N <= 0) { out->ok = 0; copy_msg(out->message, "M/K/N must be > 0"); return 0; }
  if (e_sel > dev->maxE) {
    char m[160]; std::snprintf(m, sizeof(m), "e_sel=%d exceeds dev ctx maxE=%d", e_sel, dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (M > dev->maxM || K > dev->maxK || N > dev->maxN) {
    out->ok = 0;
    char m[192]; std::snprintf(m, sizeof(m), "shape %dx%dx%d (maxE=%d) exceeds dev ctx capacity %dx%dx%d (maxE=%d)",
                               M, K, N, dev->maxE, dev->maxM, dev->maxK, dev->maxN, dev->maxE);
    copy_msg(out->message, m); return 0;
  }
  if (w->E <= 0 || w->K != K || w->N != N) {
    char m[192]; std::snprintf(m, sizeof(m), "weight BO shape mismatch: w(E=%d,K=%d,N=%d) vs run(K=%d,N=%d)", w->E, w->K, w->N, K, N);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  const size_t a_sz = (size_t)M * (size_t)K;
  const size_t c_elems = (size_t)M * (size_t)dev->maxE * (size_t)N;
  const size_t c_sz = c_elems * sizeof(int32_t);
  if (a_sz > dev->a_cap || c_sz > dev->c_cap) {
    out->ok = 0; copy_msg(out->message, "run_mb8: scratch exceeds dev ctx caps"); return 0;
  }
  if (!A || !C_out) { out->ok = 0; copy_msg(out->message, "A/C_out must be non-null"); return 0; }

  prefetch_weight_bos_once();
  std::lock_guard<std::mutex> lk(dev->run_mu);
  try {
    std::memcpy(dev->a_map, A, a_sz);
    size_t a_sync_sz = a_sz;
    if (M < dev->maxM) {
      const size_t pad_end = std::min((size_t)dev->maxM * (size_t)K, dev->a_cap);
      if (pad_end > a_sz) {
        std::memset(dev->a_map + a_sz, 0, pad_end - a_sz);
        a_sync_sz = pad_end;
      }
    }
    std::memset(dev->c_map, 0, c_sz);
    dev->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_sync_sz, 0);
    dev->bo_c->sync(XCL_BO_SYNC_BO_TO_DEVICE, c_sz, 0);

    xrt::run run(*dev->kernel);
    run.set_arg(dev->arg_a, *dev->bo_a);
    run.set_arg(dev->arg_b, *w->bo_b);
    run.set_arg(dev->arg_c, *dev->bo_c);

    auto sp = run.get_ctrl_scratchpad_bo();
    uint32_t *sp_map = sp.map<uint32_t*>();
    if (!sp_map) throw std::runtime_error("ctrl_scratchpad map returned null");
    if (sp.size() < dev->scratchpad_size_bytes)
      throw std::runtime_error("ctrl_scratchpad BO smaller than params.txt scratchpad size");

    /* Zero full scratchpad then write addr-kind slots (raw element offsets). */
    const size_t nslots = dev->scratchpad_size_bytes / 4u;
    for (size_t i = 0; i < nslots && (i * 4u) < sp.size(); i++) sp_map[i] = 0;

    for (int s = 0; s < dev->maxE; s++) {
      const int32_t id = (s < e_sel) ? expert_ids[s] : expert_ids[e_sel - 1];
      if (id < 0 || id >= w->E) {
        char m[160]; std::snprintf(m, sizeof(m), "expert id %d out of range [0,%d) at slot %d", (int)id, w->E, s);
        out->ok = 0; copy_msg(out->message, m); return 0;
      }
      const int64_t off64 = (int64_t)id * (int64_t)N * (int64_t)K;
      if (off64 < (int64_t)INT32_MIN || off64 > (int64_t)INT32_MAX) {
        out->ok = 0; copy_msg(out->message, "expert offset overflows int32"); return 0;
      }
      const int32_t off = (int32_t)off64;
      const std::string key = std::string("e_id_") + std::to_string(s);
      auto pit = dev->scratch_params.find(key);
      if (pit == dev->scratch_params.end()) {
        std::string msg = "missing scratchpad param " + key;
        out->ok = 0; copy_msg(out->message, msg); return 0;
      }
      if (off < pit->second.minv || off > pit->second.maxv) {
        char m[200]; std::snprintf(m, sizeof(m), "slot %d offset %d outside [%d,%d]", s, (int)off, (int)pit->second.minv, (int)pit->second.maxv);
        out->ok = 0; copy_msg(out->message, m); return 0;
      }
      const unsigned slot = dev->slot_indices[(size_t)s];
      sp_map[slot] = (uint32_t)off; /* addr kind: raw, no shift */
    }

    sp.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto t0 = std::chrono::high_resolution_clock::now();
    run.start();
    auto state = run.wait(10000);
    auto t1 = std::chrono::high_resolution_clock::now();
    out->npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out->ert_cmd_state = (unsigned int)state;

    if (state != ERT_CMD_STATE_COMPLETED) {
      std::string msg = std::string("run wait returned state=") + std::to_string((int)state) +
                        " (" + ert_state_name((unsigned int)state) + ")";
      capture_aie_diagnostics(msg);
      out->ok = 0; copy_msg(out->message, msg); return 0;
    }

    dev->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_sz, 0);
    /* Copy out full slot-major block [M rows x maxE*N cols]. */
    std::memcpy(C_out, dev->c_map, c_sz);
    out->mismatches = 0;
    out->ok = 1;
    char m[224]; std::snprintf(m, sizeof(m), "GEMV mb8 %dx%dx%d e_sel=%d/%d on NPU OK (%.2f ms)", M, K, N, e_sel, dev->maxE, out->npu_ms);
    copy_msg(out->message, m);
    return 0;
  } catch (const std::exception &e) {
    std::string msg = std::string("dev_ctx_run_mb8: ") + e.what();
    capture_aie_diagnostics(msg);
    out->ok = 0; copy_msg(out->message, msg); return 0;
  } catch (...) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run_mb8: unknown exception"); return 0;
  }
}
extern "C" int npu_xdna_dev_ctx_max_e(const npu_xdna_dev_ctx_t *dev) {
  /* Slot count of an mslot/mb8 dev ctx (the <E> in gemv_mslot<E>_...); the ggml
   * backend needs it to size slot-major C [maxM, maxE*N] before run_mslot(). */
  return dev ? dev->maxE : 0;
}

extern "C" int npu_xdna_dev_ctx_is_unified(const npu_xdna_dev_ctx_t *dev) {
  return dev && dev->mode == npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT_UNIFIED ? 1 : 0;
}

extern "C" int npu_xdna_dev_ctx_create_mslot(const char *xclbin_path,
                                             const char *instr_bin_path,
                                             const char *kernel_name,
                                             int maxM, int maxK, int maxN, int maxE,
                                             npu_xdna_dev_ctx_t **out_ctx,
                                             char *err, size_t errsz) {
  if (!xclbin_path || !instr_bin_path || !out_ctx) {
    set_msg(err, errsz, "xclbin_path, instr_bin_path and out_ctx are required");
    return -1;
  }
  if (maxM <= 0 || maxK <= 0 || maxN <= 0 || maxE <= 0) {
    set_msg(err, errsz, "maxM/maxK/maxN/maxE must be > 0");
    return -1;
  }
  *out_ctx = nullptr;
  std::string instr;
  {
    try {
      instr = read_file(instr_bin_path);
    } catch (const std::exception &e) {
      set_msg(err, errsz, e.what());
      return -1;
    }
    if (instr.empty() || (instr.size() % 4) != 0) {
      set_msg(err, errsz, "instruction binary is empty or not 4-byte aligned");
      return -1;
    }
  }

  auto *ctx = new npu_xdna_dev_ctx();
  ctx->mode = npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT;
  ctx->maxM = maxM; ctx->maxK = maxK; ctx->maxN = maxN; ctx->maxE = maxE;
  ctx->a_cap = (size_t)maxM * (size_t)maxK;
  ctx->c_cap = (size_t)maxM * (size_t)maxE * (size_t)maxN * sizeof(int32_t); /* slot-major */
  ctx->instr_bytes = instr.size();

  try {
    ctx->device = xrt::device(0);
    ctx->xclbin = xrt::xclbin(std::string(xclbin_path));
    ctx->kernel_name = pick_kernel_name(ctx->xclbin, kernel_name);
    ctx->device.register_xclbin(ctx->xclbin);
    ctx->context = std::make_unique<xrt::hw_context>(ctx->device, ctx->xclbin.get_uuid());
    ctx->kernel = std::make_unique<xrt::kernel>(*ctx->context, ctx->kernel_name);

    /* BO args layout for gemv_mslot.py:
     *   0 opcode, 1 instr, 2 ninst, 3 A, 4 B0, ..., 3+maxE B{maxE-1}, 4+maxE C.
     * C is buffer arg index maxE (6th when maxE==4) - see plan B note about
     * firmware DDR-addr fold covering only the first 5 buffer args. */
    ctx->bo_instr = std::make_unique<xrt::bo>(ctx->device, ctx->instr_bytes,
                      xrt::bo::flags::cacheable, ctx->kernel->group_id(1));
    ctx->bo_a = std::make_unique<xrt::bo>(ctx->device, ctx->a_cap,
                      XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(3));
    ctx->bo_c = std::make_unique<xrt::bo>(ctx->device, ctx->c_cap,
                      XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(4 + maxE));

    ctx->instr_map = ctx->bo_instr->map<uint32_t*>();
    ctx->a_map = ctx->bo_a->map<int8_t*>();
    ctx->c_map = ctx->bo_c->map<int32_t*>();
    if (!ctx->instr_map || !ctx->a_map || !ctx->c_map) throw std::runtime_error("bo.map() returned null");
    std::memcpy(ctx->instr_map, instr.data(), instr.size());
    ctx->bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE, ctx->instr_bytes, 0);

    *out_ctx = ctx;
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string("dev_ctx_create_mslot: ") + e.what());
    npu_xdna_dev_ctx_release(ctx);
    return -1;
  } catch (...) {
    set_msg(err, errsz, "dev_ctx_create_mslot: unknown exception");
    npu_xdna_dev_ctx_release(ctx);
    return -1;
  }
}

extern "C" int npu_xdna_dev_ctx_run_mslot(npu_xdna_dev_ctx_t *dev,
                                          npu_xdna_weight_bo_t *const *b_slots,
                                          int n_slots,
                                          const int8_t *A, int32_t *C_out,
                                          int M, int K, int N,
                                          npu_xdna_gemm_result_t *out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  if (!dev) { out->ok = 0; copy_msg(out->message, "dev is null"); return 0; }
  copy_msg(out->kernel_name, dev->kernel_name);
  if (dev->mode != npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run_mslot: context is not XCLBIN_MSLOT"); return 0;
  }
  if (!b_slots || n_slots != dev->maxE) {
    char m[160]; std::snprintf(m, sizeof(m), "run_mslot: n_slots=%d must equal dev->maxE=%d", n_slots, dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  for (int s = 0; s < n_slots; s++) {
    if (!b_slots[s] || !b_slots[s]->bo_b) { out->ok = 0; copy_msg(out->message, "run_mslot: null b_slots entry"); return 0; }
    if (b_slots[s]->K != K || b_slots[s]->N != N) {
      char m[192]; std::snprintf(m, sizeof(m), "run_mslot: slot %d shape mismatch w(K=%d,N=%d) vs run(K=%d,N=%d)", s, b_slots[s]->K, b_slots[s]->N, K, N);
      out->ok = 0; copy_msg(out->message, m); return 0;
    }
    if (b_slots[s]->int4 != b_slots[0]->int4) {
      out->ok = 0; copy_msg(out->message, "run_mslot: slots mix int8 and uint4 weight BOs"); return 0;
    }
    const size_t want = b_slots[s]->int4
        ? (size_t)K * (size_t)(N / 2) : (size_t)K * (size_t)N;
    if (b_slots[s]->b_bytes != want) {
      char m[192]; std::snprintf(m, sizeof(m),
          "run_mslot: slot %d b_bytes=%zu != expected %zu (%s)",
          s, b_slots[s]->b_bytes, want, b_slots[s]->int4 ? "K*N/2 uint4" : "K*N int8");
      out->ok = 0; copy_msg(out->message, m); return 0;
    }
  }
  if (M <= 0 || K <= 0 || N <= 0) { out->ok = 0; copy_msg(out->message, "M/K/N must be > 0"); return 0; }
  const size_t a_sz = (size_t)M * (size_t)K;
  const size_t c_sz = (size_t)M * (size_t)dev->maxE * (size_t)N * sizeof(int32_t);
  if (a_sz > dev->a_cap || c_sz > dev->c_cap) {
    char m[192]; std::snprintf(m, sizeof(m), "shape %dx%dx%d (maxE=%d) exceeds dev ctx capacity %dx%dx%d (maxE=%d)", M,K,N,dev->maxE, dev->maxM,dev->maxK,dev->maxN,dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!A || !C_out) { out->ok = 0; copy_msg(out->message, "A/C_out must be non-null"); return 0; }

  prefetch_weight_bos_once();
  std::lock_guard<std::mutex> lk(dev->run_mu);
  static const bool prof = getenv("NPU_PROF") != nullptr;
  using prof_clk = std::chrono::steady_clock;
  auto prof_us = [](prof_clk::time_point a, prof_clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
  };
  const auto wall0 = prof_clk::now();
  try {
    std::memcpy(dev->a_map, A, a_sz);
    size_t a_sync_sz = a_sz;
    if (M < dev->maxM) {
      const size_t pad_end = std::min((size_t)dev->maxM * (size_t)K, dev->a_cap);
      if (pad_end > a_sz) {
        std::memset(dev->a_map + a_sz, 0, pad_end - a_sz);
        a_sync_sz = pad_end;
      }
    }
    std::memset(dev->c_map, 0, c_sz);
    const auto t_prep = prof_clk::now();
    dev->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_sync_sz, 0);
    dev->bo_c->sync(XCL_BO_SYNC_BO_TO_DEVICE, c_sz, 0);
    const auto t_sync = prof_clk::now();
    const int8_t *rmap = b_slots[0]->parent ? b_slots[0]->parent->b_map : b_slots[0]->b_map;
    const size_t rbytes = b_slots[0]->parent ? b_slots[0]->parent->b_bytes : b_slots[0]->b_bytes;
    const int wres_pre = prof ? bo_res_pct(rmap, rbytes) : -1;

    unsigned int opcode = 3u;
    unsigned int ninst = (unsigned int)(dev->instr_bytes / 4);
    xrt::run run(*dev->kernel);
    run.set_arg(0, opcode);
    run.set_arg(1, *dev->bo_instr);
    run.set_arg(2, ninst);
    run.set_arg(3, *dev->bo_a);
    for (int s = 0; s < n_slots; s++) {
      run.set_arg(4 + s, *b_slots[s]->bo_b);
    }
    run.set_arg(4 + n_slots, *dev->bo_c);
    const auto t_ctor = prof_clk::now();

    auto t0 = std::chrono::high_resolution_clock::now();
    run.start();
    const auto t_started = prof_clk::now();
    auto state = run.wait(10000);
    auto t1 = std::chrono::high_resolution_clock::now();
    const auto t_waited = prof_clk::now();
    out->npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out->ert_cmd_state = (unsigned int)state;
    const auto t_exec = t_waited;

    if (state != ERT_CMD_STATE_COMPLETED) {
      std::string msg = std::string("run wait returned state=") + std::to_string((int)state) +
                        " (" + ert_state_name((unsigned int)state) + ")";
      capture_aie_diagnostics(msg);
      out->ok = 0; copy_msg(out->message, msg); return 0;
    }

    dev->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_sz, 0);
    std::memcpy(C_out, dev->c_map, c_sz);
    if (prof) {
      const auto t_back = prof_clk::now();
      const int wres = bo_res_pct(rmap, rbytes);
      std::fprintf(stderr,
                   "[NPU_PROF_MSLOT] M=%d K=%d N=%d E=%d prep=%.1f sync_to=%.1f ctor=%.1f start=%.1f wait=%.1f exec=%.1f back=%.1f wall=%.1f wres_pre=%d wres=%d us\n",
                   M, K, N, n_slots, prof_us(wall0, t_prep), prof_us(t_prep, t_sync),
                   prof_us(t_sync, t_ctor), prof_us(t_ctor, t_started),
                   prof_us(t_started, t_waited), prof_us(t_ctor, t_exec),
                   prof_us(t_exec, t_back), prof_us(wall0, t_back), wres_pre, wres);
    }
    out->mismatches = 0;
    out->ok = 1;
    char m[224]; std::snprintf(m, sizeof(m), "GEMV mslot %dx%dx%d slots=%d on NPU OK (%.2f ms)", M, K, N, n_slots, out->npu_ms);
    copy_msg(out->message, m);
    return 0;
  } catch (const std::exception &e) {
    std::string msg = std::string("dev_ctx_run_mslot: ") + e.what();
    capture_aie_diagnostics(msg);
    out->ok = 0; copy_msg(out->message, msg); return 0;
  } catch (...) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run_mslot: unknown exception"); return 0;
  }
}

extern "C" int npu_xdna_dev_ctx_create_mslot_perslot(const char *xclbin_path,
                                                     const char *instr_bin_path,
                                                     const char *kernel_name,
                                                     int maxM, int maxK, int maxN, int maxE,
                                                     npu_xdna_dev_ctx_t **out_ctx,
                                                     char *err, size_t errsz) {
  if (!xclbin_path || !instr_bin_path || !out_ctx) {
    set_msg(err, errsz, "xclbin_path, instr_bin_path and out_ctx are required");
    return -1;
  }
  if (maxM <= 0 || maxK <= 0 || maxN <= 0 || maxE <= 0) {
    set_msg(err, errsz, "maxM/maxK/maxN/maxE must be > 0");
    return -1;
  }
  *out_ctx = nullptr;
  std::string instr;
  {
    try {
      instr = read_file(instr_bin_path);
    } catch (const std::exception &e) {
      set_msg(err, errsz, e.what());
      return -1;
    }
    if (instr.empty() || (instr.size() % 4) != 0) {
      set_msg(err, errsz, "instruction binary is empty or not 4-byte aligned");
      return -1;
    }
  }

  auto *ctx = new npu_xdna_dev_ctx();
  ctx->mode = npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT_PERSLOT;
  ctx->maxM = maxM; ctx->maxK = maxK; ctx->maxN = maxN; ctx->maxE = maxE;
  /* Per-slot A: [maxE, maxM, maxK] int8 (one activation slice per slot). */
  ctx->a_cap = (size_t)maxE * (size_t)maxM * (size_t)maxK;
  ctx->c_cap = (size_t)maxM * (size_t)maxE * (size_t)maxN * sizeof(int32_t);
  ctx->instr_bytes = instr.size();

  try {
    ctx->device = xrt::device(0);
    ctx->xclbin = xrt::xclbin(std::string(xclbin_path));
    ctx->kernel_name = pick_kernel_name(ctx->xclbin, kernel_name);
    ctx->device.register_xclbin(ctx->xclbin);
    ctx->context = std::make_unique<xrt::hw_context>(ctx->device, ctx->xclbin.get_uuid());
    ctx->kernel = std::make_unique<xrt::kernel>(*ctx->context, ctx->kernel_name);

    /* Same 6-buffer ABI as mslot: 0 opcode, 1 instr, 2 ninst, 3 A,
     * 4..4+maxE-1 B0..B{maxE-1}, 4+maxE C. */
    ctx->bo_instr = std::make_unique<xrt::bo>(ctx->device, ctx->instr_bytes,
                      xrt::bo::flags::cacheable, ctx->kernel->group_id(1));
    ctx->bo_a = std::make_unique<xrt::bo>(ctx->device, ctx->a_cap,
                      XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(3));
    ctx->bo_c = std::make_unique<xrt::bo>(ctx->device, ctx->c_cap,
                      XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(4 + maxE));

    ctx->instr_map = ctx->bo_instr->map<uint32_t*>();
    ctx->a_map = ctx->bo_a->map<int8_t*>();
    ctx->c_map = ctx->bo_c->map<int32_t*>();
    if (!ctx->instr_map || !ctx->a_map || !ctx->c_map) throw std::runtime_error("bo.map() returned null");
    std::memcpy(ctx->instr_map, instr.data(), instr.size());
    ctx->bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE, ctx->instr_bytes, 0);

    *out_ctx = ctx;
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string("dev_ctx_create_mslot_perslot: ") + e.what());
    npu_xdna_dev_ctx_release(ctx);
    return -1;
  } catch (...) {
    set_msg(err, errsz, "dev_ctx_create_mslot_perslot: unknown exception");
    npu_xdna_dev_ctx_release(ctx);
    return -1;
  }
}

extern "C" int npu_xdna_dev_ctx_run_mslot_perslot(npu_xdna_dev_ctx_t *dev,
                                                  npu_xdna_weight_bo_t *const *b_slots,
                                                  int n_slots,
                                                  const int8_t *A_slots, int32_t *C_out,
                                                  int M, int K, int N,
                                                  npu_xdna_gemm_result_t *out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  if (!dev) { out->ok = 0; copy_msg(out->message, "dev is null"); return 0; }
  copy_msg(out->kernel_name, dev->kernel_name);
  const bool unified = dev->mode == npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT_UNIFIED;
  if (dev->mode != npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT_PERSLOT && !unified) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run_mslot_perslot: context is not XCLBIN_MSLOT_PERSLOT/UNIFIED"); return 0;
  }
  if (unified && (K != dev->dnK || N != dev->dnN)) {
    char m[192]; std::snprintf(m, sizeof(m),
        "run_mslot_perslot: unified ctx compiled for down K=%d N=%d, got K=%d N=%d",
        dev->dnK, dev->dnN, K, N);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (unified && dev->maxE != 4) {
    char m[192]; std::snprintf(m, sizeof(m),
        "run_mslot_perslot: unified ctx maxE=%d requires run_unified_down8",
        dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!b_slots || n_slots != dev->maxE) {
    char m[160]; std::snprintf(m, sizeof(m), "run_mslot_perslot: n_slots=%d must equal dev->maxE=%d", n_slots, dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  for (int s = 0; s < n_slots; s++) {
    if (!b_slots[s] || !b_slots[s]->bo_b) { out->ok = 0; copy_msg(out->message, "run_mslot_perslot: null b_slots entry"); return 0; }
    if (b_slots[s]->K != K || b_slots[s]->N != N) {
      char m[192]; std::snprintf(m, sizeof(m), "run_mslot_perslot: slot %d shape mismatch w(K=%d,N=%d) vs run(K=%d,N=%d)", s, b_slots[s]->K, b_slots[s]->N, K, N);
      out->ok = 0; copy_msg(out->message, m); return 0;
    }
    if (b_slots[s]->int4 != b_slots[0]->int4) {
      out->ok = 0; copy_msg(out->message, "run_mslot_perslot: slots mix int8 and uint4 weight BOs"); return 0;
    }
    const size_t want = b_slots[s]->int4
        ? (size_t)K * (size_t)(N / 2) : (size_t)K * (size_t)N;
    if (b_slots[s]->b_bytes != want) {
      char m[192]; std::snprintf(m, sizeof(m),
          "run_mslot_perslot: slot %d b_bytes=%zu != expected %zu (%s)",
          s, b_slots[s]->b_bytes, want, b_slots[s]->int4 ? "K*N/2 uint4" : "K*N int8");
      out->ok = 0; copy_msg(out->message, m); return 0;
    }
  }
  if (M <= 0 || K <= 0 || N <= 0) { out->ok = 0; copy_msg(out->message, "M/K/N must be > 0"); return 0; }
  const size_t a_slot_sz = (size_t)M * (size_t)K;
  const size_t c_sz = (size_t)M * (size_t)dev->maxE * (size_t)N * sizeof(int32_t);
  if (a_slot_sz > (size_t)dev->maxM * (size_t)K || c_sz > dev->c_cap ||
      M > dev->maxM || K > dev->maxK || N > dev->maxN) {
    char m[192]; std::snprintf(m, sizeof(m), "shape %dx%dx%d (maxE=%d) exceeds dev ctx capacity %dx%dx%d (maxE=%d)",
                                M,K,N,dev->maxE, dev->maxM,dev->maxK,dev->maxN,dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!A_slots || !C_out) { out->ok = 0; copy_msg(out->message, "A_slots/C_out must be non-null"); return 0; }

  prefetch_weight_bos_once();
  std::lock_guard<std::mutex> lk(dev->run_mu);
  static const bool prof = getenv("NPU_PROF") != nullptr;
  using prof_clk = std::chrono::steady_clock;
  auto prof_us = [](prof_clk::time_point a, prof_clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
  };
  const auto wall0 = prof_clk::now();
  try {
    /* Per-slot A: each slot occupies dev->maxM*K bytes in the BO so the
     * compiled [maxE, maxM, K] tile walk sees its own activation slice. */
    const size_t slot_stride = (size_t)dev->maxM * (size_t)K;
    for (int s = 0; s < dev->maxE; s++) {
      const int8_t * src = (s < n_slots) ? (A_slots + (size_t)s * a_slot_sz) : nullptr;
      int8_t * dst = dev->a_map + (size_t)s * slot_stride;
      if (src != nullptr) std::memcpy(dst, src, a_slot_sz);
      else std::memset(dst, 0, a_slot_sz);
      if (slot_stride > a_slot_sz) std::memset(dst + a_slot_sz, 0, slot_stride - a_slot_sz);
    }
    std::memset(dev->c_map, 0, c_sz);
    const auto t_prep = prof_clk::now();
    dev->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, dev->a_cap, 0);
    dev->bo_c->sync(XCL_BO_SYNC_BO_TO_DEVICE, c_sz, 0);
    const auto t_sync = prof_clk::now();
    const int8_t *rmap = b_slots[0]->parent ? b_slots[0]->parent->b_map : b_slots[0]->b_map;
    const size_t rbytes = b_slots[0]->parent ? b_slots[0]->parent->b_bytes : b_slots[0]->b_bytes;
    const int wres_pre = prof ? bo_res_pct(rmap, rbytes) : -1;

    unsigned int opcode = 3u;
    const xrt::bo & instr_bo = unified ? *dev->bo_instr2 : *dev->bo_instr;
    unsigned int ninst = (unsigned int)((unified ? dev->instr2_bytes : dev->instr_bytes) / 4);
    xrt::run run(*dev->kernel);
    run.set_arg(0, opcode);
    run.set_arg(1, instr_bo);
    run.set_arg(2, ninst);
    run.set_arg(3, *dev->bo_a);
    for (int s = 0; s < n_slots; s++) {
      run.set_arg(4 + s, *b_slots[s]->bo_b);
    }
    run.set_arg(4 + n_slots, *dev->bo_c);
    const auto t_ctor = prof_clk::now();

    auto t0 = std::chrono::high_resolution_clock::now();
    run.start();
    const auto t_started = prof_clk::now();
    auto state = run.wait(10000);
    auto t1 = std::chrono::high_resolution_clock::now();
    const auto t_waited = prof_clk::now();
    out->npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out->ert_cmd_state = (unsigned int)state;
    const auto t_exec = t_waited;

    if (state != ERT_CMD_STATE_COMPLETED) {
      std::string msg = std::string("run wait returned state=") + std::to_string((int)state) +
                        " (" + ert_state_name((unsigned int)state) + ")";
      capture_aie_diagnostics(msg);
      out->ok = 0; copy_msg(out->message, msg); return 0;
    }

    dev->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_sz, 0);
    std::memcpy(C_out, dev->c_map, c_sz);
    if (prof) {
      const auto t_back = prof_clk::now();
      const int wres = bo_res_pct(rmap, rbytes);
      std::fprintf(stderr,
                   "[NPU_PROF_MSLOTP] M=%d K=%d N=%d E=%d%s prep=%.1f sync_to=%.1f ctor=%.1f start=%.1f wait=%.1f exec=%.1f back=%.1f wall=%.1f wres_pre=%d wres=%d us\n",
                   M, K, N, n_slots, unified ? " uni=1" : "",
                   prof_us(wall0, t_prep), prof_us(t_prep, t_sync),
                   prof_us(t_sync, t_ctor), prof_us(t_ctor, t_started),
                   prof_us(t_started, t_waited), prof_us(t_ctor, t_exec),
                   prof_us(t_exec, t_back), prof_us(wall0, t_back), wres_pre, wres);
    }
    out->mismatches = 0;
    out->ok = 1;
    char m[224]; std::snprintf(m, sizeof(m), "GEMV mslot perslot %dx%dx%d slots=%d on NPU OK (%.2f ms)", M, K, N, n_slots, out->npu_ms);
    copy_msg(out->message, m);
    return 0;
  } catch (const std::exception &e) {
    std::string msg = std::string("dev_ctx_run_mslot_perslot: ") + e.what();
    capture_aie_diagnostics(msg);
    out->ok = 0; copy_msg(out->message, msg); return 0;
  } catch (...) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run_mslot_perslot: unknown exception"); return 0;
  }
}

extern "C" int npu_xdna_dev_ctx_create_mslot_gateup(const char *xclbin_path,
                                                     const char *instr_bin_path,
                                                     const char *kernel_name,
                                                     int maxM, int maxK, int maxN, int maxE,
                                                     npu_xdna_dev_ctx_t **out_ctx,
                                                     char *err, size_t errsz) {
  if (!xclbin_path || !instr_bin_path || !out_ctx) {
    set_msg(err, errsz, "xclbin_path, instr_bin_path and out_ctx are required");
    return -1;
  }
  if (maxM <= 0 || maxK <= 0 || maxN <= 0 || maxE <= 0) {
    set_msg(err, errsz, "maxM/maxK/maxN/maxE must be > 0");
    return -1;
  }
  *out_ctx = nullptr;
  std::string instr;
  {
    try {
      instr = read_file(instr_bin_path);
    } catch (const std::exception &e) {
      set_msg(err, errsz, e.what());
      return -1;
    }
    if (instr.empty() || (instr.size() % 4) != 0) {
      set_msg(err, errsz, "instruction binary is empty or not 4-byte aligned");
      return -1;
    }
  }

  auto *ctx = new npu_xdna_dev_ctx();
  ctx->mode = npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT_GATEUP;
  ctx->maxM = maxM; ctx->maxK = maxK; ctx->maxN = maxN; ctx->maxE = maxE;
  ctx->a_cap = (size_t)maxM * (size_t)maxK;
  /* Slot-major [M, maxE*2N] int32: per slot [gate(N) | up(N)]. */
  ctx->c_cap = (size_t)maxM * (size_t)maxE * 2u * (size_t)maxN * sizeof(int32_t);
  ctx->instr_bytes = instr.size();

  try {
    ctx->device = xrt::device(0);
    ctx->xclbin = xrt::xclbin(std::string(xclbin_path));
    ctx->kernel_name = pick_kernel_name(ctx->xclbin, kernel_name);
    ctx->device.register_xclbin(ctx->xclbin);
    ctx->context = std::make_unique<xrt::hw_context>(ctx->device, ctx->xclbin.get_uuid());
    ctx->kernel = std::make_unique<xrt::kernel>(*ctx->context, ctx->kernel_name);

    /* BO args layout for gemv_mslot_gateup.py (same 6-buffer ABI as mslot):
     *   0 opcode, 1 instr, 2 ninst, 3 A, 4..4+maxE-1 B0..B{maxE-1}, 4+maxE C.
     * Each B slot is a 2*N*K sub-BO view of an interleaved [gate|up] pair BO,
     * so C stays at buffer arg index maxE (6th when maxE==4) - the proven ABI. */
    ctx->bo_instr = std::make_unique<xrt::bo>(ctx->device, ctx->instr_bytes,
                      xrt::bo::flags::cacheable, ctx->kernel->group_id(1));
    ctx->bo_a = std::make_unique<xrt::bo>(ctx->device, ctx->a_cap,
                      XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(3));
    ctx->bo_c = std::make_unique<xrt::bo>(ctx->device, ctx->c_cap,
                      XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(4 + maxE));

    ctx->instr_map = ctx->bo_instr->map<uint32_t*>();
    ctx->a_map = ctx->bo_a->map<int8_t*>();
    ctx->c_map = ctx->bo_c->map<int32_t*>();
    if (!ctx->instr_map || !ctx->a_map || !ctx->c_map) throw std::runtime_error("bo.map() returned null");
    std::memcpy(ctx->instr_map, instr.data(), instr.size());
    ctx->bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE, ctx->instr_bytes, 0);

    *out_ctx = ctx;
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string("dev_ctx_create_mslot_gateup: ") + e.what());
    npu_xdna_dev_ctx_release(ctx);
    return -1;
  } catch (...) {
    set_msg(err, errsz, "dev_ctx_create_mslot_gateup: unknown exception");
    npu_xdna_dev_ctx_release(ctx);
    return -1;
  }
}

extern "C" int npu_xdna_dev_ctx_run_mslot_gateup(npu_xdna_dev_ctx_t *dev,
                                                  npu_xdna_weight_bo_t *const *b_slots,
                                                  int n_slots,
                                                  const int8_t *A, int32_t *C_out,
                                                  int M, int K, int N,
                                                  npu_xdna_gemm_result_t *out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  if (!dev) { out->ok = 0; copy_msg(out->message, "dev is null"); return 0; }
  copy_msg(out->kernel_name, dev->kernel_name);
  const bool unified = dev->mode == npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT_UNIFIED;
  if (dev->mode != npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT_GATEUP && !unified) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run_mslot_gateup: context is not XCLBIN_MSLOT_GATEUP/UNIFIED"); return 0;
  }
  if (unified && (K != dev->guK || N != dev->guN)) {
    char m[192]; std::snprintf(m, sizeof(m),
        "run_mslot_gateup: unified ctx compiled for gateup K=%d N=%d, got K=%d N=%d",
        dev->guK, dev->guN, K, N);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (unified && dev->maxE != 4) {
    char m[192]; std::snprintf(m, sizeof(m),
        "run_mslot_gateup: unified ctx maxE=%d requires run_unified_gateup8",
        dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!b_slots || n_slots != dev->maxE) {
    char m[160]; std::snprintf(m, sizeof(m), "run_mslot_gateup: n_slots=%d must equal dev->maxE=%d", n_slots, dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  int int4 = 0;
  size_t slot_bytes = 2u * (size_t)K * (size_t)N;
  for (int s = 0; s < n_slots; s++) {
    if (!b_slots[s] || !b_slots[s]->bo_b) {
      out->ok = 0; copy_msg(out->message, "run_mslot_gateup: null b_slots entry"); return 0;
    }
    if (s == 0) {
      int4 = b_slots[0]->int4;
      /* Paired gate+up view: int8 = 2*K*N bytes; packed uint4 = 2*(K*N/2) = K*N. */
      slot_bytes = int4 ? (size_t)K * (size_t)N : 2u * (size_t)K * (size_t)N;
    } else if (b_slots[s]->int4 != int4) {
      out->ok = 0; copy_msg(out->message, "run_mslot_gateup: slots mix int8 and uint4 weight BOs"); return 0;
    }
    if (b_slots[s]->K != K || b_slots[s]->N != N || b_slots[s]->b_bytes != slot_bytes) {
      char m[224]; std::snprintf(m, sizeof(m),
          "run_mslot_gateup: slot %d shape mismatch w(K=%d,N=%d,bytes=%zu) vs run(K=%d,N=%d,bytes=%zu)",
          s, b_slots[s]->K, b_slots[s]->N, b_slots[s]->b_bytes, K, N, slot_bytes);
      out->ok = 0; copy_msg(out->message, m); return 0;
    }
  }
  if (M <= 0 || K <= 0 || N <= 0) { out->ok = 0; copy_msg(out->message, "M/K/N must be > 0"); return 0; }
  const size_t a_sz = (size_t)M * (size_t)K;
  const size_t c_sz = (size_t)M * (size_t)dev->maxE * 2u * (size_t)N * sizeof(int32_t);
  if (a_sz > dev->a_cap || c_sz > dev->c_cap) {
    char m[192]; std::snprintf(m, sizeof(m), "shape %dx%dx%d (maxE=%d) exceeds dev ctx capacity %dx%dx%d (maxE=%d)", M,K,N,dev->maxE, dev->maxM,dev->maxK,dev->maxN,dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!A || !C_out) { out->ok = 0; copy_msg(out->message, "A/C_out must be non-null"); return 0; }

  prefetch_weight_bos_once();
  std::lock_guard<std::mutex> lk(dev->run_mu);
  static const bool prof = getenv("NPU_PROF") != nullptr;
  using prof_clk = std::chrono::steady_clock;
  auto prof_us = [](prof_clk::time_point a, prof_clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
  };
  const auto wall0 = prof_clk::now();
  try {
    std::memcpy(dev->a_map, A, a_sz);
    size_t a_sync_sz = a_sz;
    if (M < dev->maxM) {
      const size_t pad_end = std::min((size_t)dev->maxM * (size_t)K, dev->a_cap);
      if (pad_end > a_sz) {
        std::memset(dev->a_map + a_sz, 0, pad_end - a_sz);
        a_sync_sz = pad_end;
      }
    }
    std::memset(dev->c_map, 0, c_sz);
    const auto t_prep = prof_clk::now();
    dev->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_sync_sz, 0);
    dev->bo_c->sync(XCL_BO_SYNC_BO_TO_DEVICE, c_sz, 0);
    const auto t_sync = prof_clk::now();
    const int8_t *rmap = b_slots[0]->parent ? b_slots[0]->parent->b_map : b_slots[0]->b_map;
    const size_t rbytes = b_slots[0]->parent ? b_slots[0]->parent->b_bytes : b_slots[0]->b_bytes;
    const int wres_pre = prof ? bo_res_pct(rmap, rbytes) : -1;

    unsigned int opcode = 3u;
    unsigned int ninst = (unsigned int)(dev->instr_bytes / 4);
    xrt::run run(*dev->kernel);
    run.set_arg(0, opcode);
    run.set_arg(1, *dev->bo_instr);
    run.set_arg(2, ninst);
    run.set_arg(3, *dev->bo_a);
    for (int s = 0; s < n_slots; s++) {
      run.set_arg(4 + s, *b_slots[s]->bo_b);
    }
    run.set_arg(4 + n_slots, *dev->bo_c);
    const auto t_ctor = prof_clk::now();

    auto t0 = std::chrono::high_resolution_clock::now();
    run.start();
    const auto t_started = prof_clk::now();
    auto state = run.wait(10000);
    auto t1 = std::chrono::high_resolution_clock::now();
    const auto t_waited = prof_clk::now();
    out->npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out->ert_cmd_state = (unsigned int)state;
    const auto t_exec = t_waited;

    if (state != ERT_CMD_STATE_COMPLETED) {
      std::string msg = std::string("run wait returned state=") + std::to_string((int)state) +
                        " (" + ert_state_name((unsigned int)state) + ")";
      capture_aie_diagnostics(msg);
      out->ok = 0; copy_msg(out->message, msg); return 0;
    }

    dev->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_sz, 0);
    std::memcpy(C_out, dev->c_map, c_sz);
    const auto t_back = prof_clk::now();
    if (prof) {
      const int wres = bo_res_pct(rmap, rbytes);
      std::fprintf(stderr,
                   "[NPU_PROF_MSLOT_GU] M=%d K=%d N=%d E=%d%s prep=%.1f sync_to=%.1f ctor=%.1f start=%.1f wait=%.1f exec=%.1f back=%.1f wall=%.1f wres_pre=%d wres=%d us\n",
                   M, K, N, n_slots, unified ? " uni=1" : "",
                   prof_us(wall0, t_prep), prof_us(t_prep, t_sync),
                   prof_us(t_sync, t_ctor), prof_us(t_ctor, t_started),
                   prof_us(t_started, t_waited), prof_us(t_ctor, t_exec),
                   prof_us(t_exec, t_back), prof_us(wall0, t_back), wres_pre, wres);
    }
    gu_launch_agg_state().record(
        out->npu_ms * 1000.0, prof_us(wall0, t_back), /* us */
        prof_us(wall0, t_prep), prof_us(t_prep, t_sync),
        prof_us(t_sync, t_ctor), prof_us(t_ctor, t_exec),
        prof_us(t_exec, t_back));
    out->mismatches = 0;
    out->ok = 1;
    char m[224]; std::snprintf(m, sizeof(m), "GEMV mslot gateup %dx%dx%d slots=%d on NPU OK (%.2f ms)", M, K, N, n_slots, out->npu_ms);
    copy_msg(out->message, m);
    return 0;
  } catch (const std::exception &e) {
    std::string msg = std::string("dev_ctx_run_mslot_gateup: ") + e.what();
    capture_aie_diagnostics(msg);
    out->ok = 0; copy_msg(out->message, msg); return 0;
  } catch (...) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run_mslot_gateup: unknown exception"); return 0;
  }
}

/* Parse the TXN instruction stream of the unified maxE=8 kernel and collect
 * the B-arg (TXN arg 1..4 = B0..B3) DDR_PATCH addends. Stream layout is the
 * one txn_trace.py decodes: header 4 words, then ops with opcode in the low
 * byte. DDR_PATCH (0x81) is 12 words: w[pos+8]=arg index, w[pos+10..11]=plus.
 * Static phase order (validated below):
 *   gateup: per arg 4 ops = pass0 gate, pass0 up, pass1 gate, pass1 up
 *   down:   per arg 8 ops = pass0 n-tiles 0..3, pass1 n-tiles 0..3 */
static int parse_unified_b_patches(const std::string &raw, bool gateup,
                                   int guK, int guN, int dnK, int dnN,
                                   int maxE,
                                   std::vector<npu_xdna_dev_ctx::b_patch_op> &out,
                                   std::string &err) {
  out.clear();
  if (maxE != 8) { err = "patch parser expects maxE=8"; return -1; }
  if (raw.size() < 16 || (raw.size() % 4) != 0) {
    err = "instruction stream is empty or not 4-byte aligned";
    return -1;
  }
  const size_t nwords = raw.size() / 4;
  const uint32_t *w = reinterpret_cast<const uint32_t *>(raw.data());
  struct raw_patch { size_t word_pos; int arg; uint64_t plus; };
  std::vector<raw_patch> raws;
  size_t pos = 4; /* skip 4-word TXN header */
  while (pos < nwords) {
    const uint32_t opc = w[pos];
    const uint32_t base = opc & 0xFFu;
    size_t len = 0;
    if (base == 0x00u) {
      len = 6;
    } else if (base == 0x03u || base == 0x04u) {
      len = 7;
    } else if (base == 0x01u) {
      if (pos + 3 >= nwords) { err = "truncated BLOCKWRITE"; return -1; }
      len = (size_t)(w[pos + 3] / 4u);
      if (len < 4) { err = "short BLOCKWRITE"; return -1; }
    } else if (base == 0x80u) { /* TCT */
      if (pos + 1 >= nwords) { err = "truncated TCT"; return -1; }
      len = (size_t)(w[pos + 1] / 4u);
      if (len < 4) { err = "short TCT"; return -1; }
    } else if (base == 0x81u) { /* DDR_PATCH */
      if (pos + 11 >= nwords) { err = "truncated DDR_PATCH"; return -1; }
      len = (size_t)(w[pos + 1] / 4u);
      if (len != 12) { err = "unexpected DDR_PATCH length"; return -1; }
      const int arg = (int)w[pos + 8];
      const uint64_t plus = (uint64_t)w[pos + 10] | ((uint64_t)w[pos + 11] << 32);
      if (arg >= 1 && arg <= 4) raws.push_back({pos + 10, arg, plus});
    } else if (base == 0x08u) { /* LOADPDI */
      len = 4;
    } else if (base == 0x06u) { /* PREEMPT */
      len = 1;
    } else if (base == 0x0au) { /* CREATE_SCRATCHPAD */
      len = 4;
    } else if (base == 0x0cu) { /* UPDATE_REG */
      len = 3;
    } else {
      char m[96];
      std::snprintf(m, sizeof(m), "unknown TXN opcode 0x%x at word %zu",
                    (unsigned)opc, pos);
      err = m;
      return -1;
    }
    if (len == 0 || pos + len > nwords) {
      err = "TXN op runs past stream";
      return -1;
    }
    pos += len;
  }
  if (pos != nwords) { err = "TXN stream word count mismatch"; return -1; }

  if (gateup) {
    if (raws.size() != 16) {
      char m[96]; std::snprintf(m, sizeof(m), "expected 16 B patches, got %zu", raws.size());
      err = m; return -1;
    }
    const uint64_t up_off = (uint64_t)(guN / 2) * (uint64_t)guK;
    int seen[4] = {0, 0, 0, 0};
    std::vector<npu_xdna_dev_ctx::b_patch_op> mapped;
    mapped.reserve(raws.size());
    for (const auto & rp : raws) {
      const int col = rp.arg - 1;
      const int k = seen[col]++;
      if (k >= 4) { err = "gateup B patch count per arg exceeds 4"; return -1; }
      const uint64_t want = (k % 2) ? up_off : 0u;
      if (rp.plus != want) {
        char m[160];
        std::snprintf(m, sizeof(m),
                      "gateup B patch arg %d #%d plus=0x%llx != expected 0x%llx",
                      rp.arg, k, (unsigned long long)rp.plus, (unsigned long long)want);
        err = m; return -1;
      }
      npu_xdna_dev_ctx::b_patch_op op;
      op.word_pos = rp.word_pos;
      op.slot = col + (k / 2) * 4; /* pass = k/2, slot = col + pass*4 */
      op.base_plus = rp.plus;
      mapped.push_back(op);
    }
    for (int c = 0; c < 4; c++) {
      if (seen[c] != 4) {
        char m[96]; std::snprintf(m, sizeof(m), "gateup B arg %d has %d patches, expected 4", c + 1, seen[c]);
        err = m; return -1;
      }
    }
    out.swap(mapped);
    return 0;
  }

  if (raws.size() != 32) {
    char m[96]; std::snprintf(m, sizeof(m), "expected 32 B patches, got %zu", raws.size());
    err = m; return -1;
  }
  const uint64_t n_tile_bytes = (uint64_t)dnK * 64u; /* (n/2)*K for n=128 */
  int seen[4] = {0, 0, 0, 0};
  std::vector<npu_xdna_dev_ctx::b_patch_op> mapped;
  mapped.reserve(raws.size());
  for (const auto & rp : raws) {
    const int col = rp.arg - 1;
    const int k = seen[col]++;
    if (k >= 8) { err = "down B patch count per arg exceeds 8"; return -1; }
    const int pass = k / 4;
    const int nt = k % 4;
    const uint64_t want = (uint64_t)nt * n_tile_bytes;
    if (rp.plus != want) {
      char m[160];
      std::snprintf(m, sizeof(m),
                    "down B patch arg %d #%d plus=0x%llx != expected 0x%llx",
                    rp.arg, k, (unsigned long long)rp.plus, (unsigned long long)want);
      err = m; return -1;
    }
    npu_xdna_dev_ctx::b_patch_op op;
    op.word_pos = rp.word_pos;
    op.slot = col + pass * 4;
    op.base_plus = rp.plus;
    mapped.push_back(op);
  }
  for (int c = 0; c < 4; c++) {
    if (seen[c] != 8) {
      char m[96]; std::snprintf(m, sizeof(m), "down B arg %d has %d patches, expected 8", c + 1, seen[c]);
      err = m; return -1;
    }
  }
  out.swap(mapped);
  return 0;
}

/* -------------------------------------------------------------------------
 * Unified single-PDI int4 MoE ctx (gemv_int4_unified.py): one xclbin with
 * one worker image (PDI) and two instruction streams (gateup + down). The
 * two modes are selected by swapping arg1 (instruction BO) at launch; both
 * run on the same hw_context/kernel so gate<->down switches pay no PDI
 * reload tax (measured ~1.3 ms/switch on separate PDIs, ~0 here).
 * ------------------------------------------------------------------------- */
extern "C" int npu_xdna_dev_ctx_create_mslot_unified(const char *xclbin_path,
                                                      const char *gateup_inst_path,
                                                      const char *down_inst_path,
                                                      const char *kernel_name,
                                                      int maxM,
                                                      int guK, int guN,
                                                      int dnK, int dnN,
                                                      int maxE,
                                                      npu_xdna_dev_ctx_t **out_ctx,
                                                      char *err, size_t errsz) {
  if (!xclbin_path || !gateup_inst_path || !down_inst_path || !out_ctx) {
    set_msg(err, errsz, "xclbin_path, gateup_inst_path, down_inst_path and out_ctx are required");
    return -1;
  }
  if (maxM <= 0 || guK <= 0 || guN <= 0 || dnK <= 0 || dnN <= 0 || maxE <= 0) {
    set_msg(err, errsz, "maxM/guK/guN/dnK/dnN/maxE must be > 0");
    return -1;
  }
  if (maxM != 16 || maxE != 8) {
    set_msg(err, errsz, "unified kernel is compiled for M=16 maxE=8");
    return -1;
  }
  *out_ctx = nullptr;
  std::string instr_gate, instr_down;
  try {
    instr_gate = read_file(gateup_inst_path);
    instr_down = read_file(down_inst_path);
  } catch (const std::exception &e) {
    set_msg(err, errsz, e.what());
    return -1;
  }
  if (instr_gate.empty() || (instr_gate.size() % 4) != 0) {
    set_msg(err, errsz, "gateup instruction binary is empty or not 4-byte aligned");
    return -1;
  }
  if (instr_down.empty() || (instr_down.size() % 4) != 0) {
    set_msg(err, errsz, "down instruction binary is empty or not 4-byte aligned");
    return -1;
  }
  std::vector<npu_xdna_dev_ctx::b_patch_op> gu_patches, dn_patches;
  {
    std::string perr;
    if (parse_unified_b_patches(instr_gate, true, guK, guN, dnK, dnN, maxE,
                                gu_patches, perr) != 0) {
      set_msg(err, errsz, ("unified gateup instr: " + perr).c_str());
      return -1;
    }
    if (parse_unified_b_patches(instr_down, false, guK, guN, dnK, dnN, maxE,
                                dn_patches, perr) != 0) {
      set_msg(err, errsz, ("unified down instr: " + perr).c_str());
      return -1;
    }
  }

  auto *ctx = new npu_xdna_dev_ctx();
  ctx->mode = npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT_UNIFIED;
  ctx->maxM = maxM; ctx->maxE = maxE;
  ctx->guK = guK; ctx->guN = guN; ctx->dnK = dnK; ctx->dnN = dnN;
  ctx->maxK = std::max(guK, dnK);
  ctx->maxN = std::max(guN, dnN);
  /* A: gateup [M,K] shared; down [maxE,M,K] per-slot.
   * C: gateup [M, maxE*2N] int32; down [M, maxE*N] int32. */
  const size_t a_gate = (size_t)maxM * (size_t)guK;
  const size_t a_down = (size_t)maxE * (size_t)maxM * (size_t)dnK;
  const size_t c_gate = (size_t)maxM * (size_t)maxE * 2u * (size_t)guN * sizeof(int32_t);
  const size_t c_down = (size_t)maxM * (size_t)maxE * (size_t)dnN * sizeof(int32_t);
  ctx->a_cap = std::max(a_gate, a_down);
  ctx->c_cap = std::max(c_gate, c_down);
  ctx->instr_bytes = instr_gate.size();
  ctx->instr2_bytes = instr_down.size();
  ctx->gu_b_patches = std::move(gu_patches);
  ctx->dn_b_patches = std::move(dn_patches);

  try {
    ctx->device = xrt::device(0);
    ctx->xclbin = xrt::xclbin(std::string(xclbin_path));
    ctx->kernel_name = pick_kernel_name(ctx->xclbin, kernel_name);
    ctx->device.register_xclbin(ctx->xclbin);
    ctx->context = std::make_unique<xrt::hw_context>(ctx->device, ctx->xclbin.get_uuid());
    ctx->kernel = std::make_unique<xrt::kernel>(*ctx->context, ctx->kernel_name);

    /* Same 9-arg ABI as the standalone kernels, but maxE=8 time-mux keeps
     * the 4 B args (one parent bank per column) and C stays at arg 8:
     *   0 opcode, 1 instr, 2 ninst, 3 A, 4..7 B0..B3, 8 C. */
    ctx->bo_instr = std::make_unique<xrt::bo>(ctx->device, ctx->instr_bytes,
                      xrt::bo::flags::cacheable, ctx->kernel->group_id(1));
    ctx->bo_instr2 = std::make_unique<xrt::bo>(ctx->device, ctx->instr2_bytes,
                       xrt::bo::flags::cacheable, ctx->kernel->group_id(1));
    ctx->bo_a = std::make_unique<xrt::bo>(ctx->device, ctx->a_cap,
                      XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(3));
    ctx->bo_c = std::make_unique<xrt::bo>(ctx->device, ctx->c_cap,
                      XRT_BO_FLAGS_HOST_ONLY, ctx->kernel->group_id(8));

    ctx->instr_map = ctx->bo_instr->map<uint32_t*>();
    ctx->instr2_map = ctx->bo_instr2->map<uint32_t*>();
    ctx->a_map = ctx->bo_a->map<int8_t*>();
    ctx->c_map = ctx->bo_c->map<int32_t*>();
    if (!ctx->instr_map || !ctx->instr2_map || !ctx->a_map || !ctx->c_map) {
      throw std::runtime_error("bo.map() returned null");
    }
    std::memcpy(ctx->instr_map, instr_gate.data(), instr_gate.size());
    ctx->bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE, ctx->instr_bytes, 0);
    std::memcpy(ctx->instr2_map, instr_down.data(), instr_down.size());
    ctx->bo_instr2->sync(XCL_BO_SYNC_BO_TO_DEVICE, ctx->instr2_bytes, 0);

    *out_ctx = ctx;
    return 0;
  } catch (const std::exception &e) {
    set_msg(err, errsz, std::string("dev_ctx_create_mslot_unified: ") + e.what());
    npu_xdna_dev_ctx_release(ctx);
    return -1;
  } catch (...) {
    set_msg(err, errsz, "dev_ctx_create_mslot_unified: unknown exception");
    npu_xdna_dev_ctx_release(ctx);
    return -1;
  }
}

/* Unified maxE=8 time-mux launch: parent gate+up pair bank in B0..B3, with
 * per-slot expert byte offsets patched into the mapped gateup instruction BO
 * (DDR_PATCH addends) and synced TO_DEVICE before launch. Each call runs all
 * 8 slots (2 experts x 4 columns) in one launch. */
extern "C" int npu_xdna_dev_ctx_run_unified_gateup8(
    npu_xdna_dev_ctx_t *dev,
    npu_xdna_weight_bo_t *b_parent,
    const uint64_t *slot_offsets,
    const int8_t *A, int32_t *C_out,
    int M, int K, int N,
    npu_xdna_gemm_result_t *out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  if (!dev) { out->ok = 0; copy_msg(out->message, "dev is null"); return 0; }
  copy_msg(out->kernel_name, dev->kernel_name);
  if (dev->mode != npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT_UNIFIED) {
    out->ok = 0; copy_msg(out->message, "run_unified_gateup8: context is not XCLBIN_MSLOT_UNIFIED"); return 0;
  }
  if (dev->maxE != 8) {
    char m[160]; std::snprintf(m, sizeof(m), "run_unified_gateup8: dev maxE=%d, expected 8", dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (K != dev->guK || N != dev->guN) {
    char m[192]; std::snprintf(m, sizeof(m),
        "run_unified_gateup8: compiled gateup K=%d N=%d, got K=%d N=%d",
        dev->guK, dev->guN, K, N);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!b_parent || !b_parent->bo_b) {
    out->ok = 0; copy_msg(out->message, "run_unified_gateup8: null b_parent"); return 0;
  }
  if (b_parent->int4 != 1 || b_parent->K != K || b_parent->N != N) {
    char m[192]; std::snprintf(m, sizeof(m),
        "run_unified_gateup8: parent must be packed uint4 pair bank K=%d N=%d (got K=%d N=%d int4=%d)",
        K, N, b_parent->K, b_parent->N, b_parent->int4);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!slot_offsets) {
    out->ok = 0; copy_msg(out->message, "run_unified_gateup8: null slot_offsets"); return 0;
  }
  /* Packed uint4 gate+up pair per expert = 2 * K*(N/2) = K*N bytes. */
  const size_t expert_bytes = (size_t)K * (size_t)N;
  for (int s = 0; s < 8; s++) {
    if (slot_offsets[s] > b_parent->b_bytes ||
        expert_bytes > b_parent->b_bytes - slot_offsets[s]) {
      char m[224]; std::snprintf(m, sizeof(m),
          "run_unified_gateup8: slot %d offset %llu + %zu exceeds parent b_bytes %zu",
          s, (unsigned long long)slot_offsets[s], expert_bytes, b_parent->b_bytes);
      out->ok = 0; copy_msg(out->message, m); return 0;
    }
  }
  if (M <= 0 || K <= 0 || N <= 0) { out->ok = 0; copy_msg(out->message, "M/K/N must be > 0"); return 0; }
  const size_t a_sz = (size_t)M * (size_t)K;
  const size_t c_sz = (size_t)M * (size_t)dev->maxE * 2u * (size_t)N * sizeof(int32_t);
  if (M > dev->maxM || a_sz > dev->a_cap || c_sz > dev->c_cap) {
    char m[192]; std::snprintf(m, sizeof(m),
        "shape %dx%dx%d (maxE=%d) exceeds dev ctx capacity %dx%dx%d (maxE=%d)",
        M, K, N, dev->maxE, dev->maxM, dev->maxK, dev->maxN, dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!A || !C_out) { out->ok = 0; copy_msg(out->message, "A/C_out must be non-null"); return 0; }
  if (dev->gu_b_patches.empty() || !dev->instr_map) {
    out->ok = 0; copy_msg(out->message, "run_unified_gateup8: missing patch metadata/map"); return 0;
  }

  prefetch_weight_bos_once();
  std::lock_guard<std::mutex> lk(dev->run_mu);
  static const bool prof = getenv("NPU_PROF") != nullptr;
  using prof_clk = std::chrono::steady_clock;
  auto prof_us = [](prof_clk::time_point a, prof_clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
  };
  const auto wall0 = prof_clk::now();
  try {
    std::memcpy(dev->a_map, A, a_sz);
    size_t a_sync_sz = a_sz;
    if (M < dev->maxM) {
      const size_t pad_end = std::min((size_t)dev->maxM * (size_t)K, dev->a_cap);
      if (pad_end > a_sz) {
        std::memset(dev->a_map + a_sz, 0, pad_end - a_sz);
        a_sync_sz = pad_end;
      }
    }
    std::memset(dev->c_map, 0, c_sz);
    const auto t_prep = prof_clk::now();
    dev->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_sync_sz, 0);
    dev->bo_c->sync(XCL_BO_SYNC_BO_TO_DEVICE, c_sz, 0);
    uint32_t *instr = static_cast<uint32_t *>(dev->instr_map);
    for (const auto & op : dev->gu_b_patches) {
      const uint64_t val = op.base_plus + slot_offsets[op.slot];
      instr[op.word_pos] = (uint32_t)(val & 0xFFFFFFFFu);
      instr[op.word_pos + 1] = (uint32_t)(val >> 32);
    }
    dev->bo_instr->sync(XCL_BO_SYNC_BO_TO_DEVICE, dev->instr_bytes, 0);
    const auto t_sync = prof_clk::now();
    const int8_t *rmap = b_parent->b_map;
    const size_t rbytes = b_parent->b_bytes;
    const int wres_pre = prof ? bo_res_pct(rmap, rbytes) : -1;

    unsigned int opcode = 3u;
    unsigned int ninst = (unsigned int)(dev->instr_bytes / 4);
    xrt::run run(*dev->kernel);
    run.set_arg(0, opcode);
    run.set_arg(1, *dev->bo_instr);
    run.set_arg(2, ninst);
    run.set_arg(3, *dev->bo_a);
    for (int col = 0; col < 4; col++) run.set_arg(4 + col, *b_parent->bo_b);
    run.set_arg(8, *dev->bo_c);
    const auto t_ctor = prof_clk::now();

    auto t0 = std::chrono::high_resolution_clock::now();
    run.start();
    const auto t_started = prof_clk::now();
    auto state = run.wait(10000);
    auto t1 = std::chrono::high_resolution_clock::now();
    const auto t_waited = prof_clk::now();
    out->npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out->ert_cmd_state = (unsigned int)state;
    const auto t_exec = t_waited;

    if (state != ERT_CMD_STATE_COMPLETED) {
      std::string msg = std::string("run wait returned state=") + std::to_string((int)state) +
                        " (" + ert_state_name((unsigned int)state) + ")";
      capture_aie_diagnostics(msg);
      out->ok = 0; copy_msg(out->message, msg); return 0;
    }

    dev->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_sz, 0);
    std::memcpy(C_out, dev->c_map, c_sz);
    const auto t_back = prof_clk::now();
    if (prof) {
      const int wres = bo_res_pct(rmap, rbytes);
      std::fprintf(stderr,
                   "[NPU_PROF_MSLOT_GU] M=%d K=%d N=%d E=%d uni=1 prep=%.1f sync_to=%.1f ctor=%.1f start=%.1f wait=%.1f exec=%.1f back=%.1f wall=%.1f wres_pre=%d wres=%d us\n",
                   M, K, N, dev->maxE,
                   prof_us(wall0, t_prep), prof_us(t_prep, t_sync),
                   prof_us(t_sync, t_ctor), prof_us(t_ctor, t_started),
                   prof_us(t_started, t_waited), prof_us(t_ctor, t_exec),
                   prof_us(t_exec, t_back), prof_us(wall0, t_back), wres_pre, wres);
    }
    gu_launch_agg_state().record(
        out->npu_ms * 1000.0, prof_us(wall0, t_back), /* us */
        prof_us(wall0, t_prep), prof_us(t_prep, t_sync),
        prof_us(t_sync, t_ctor), prof_us(t_ctor, t_exec),
        prof_us(t_exec, t_back));
    out->mismatches = 0;
    out->ok = 1;
    char m[224]; std::snprintf(m, sizeof(m), "GEMV unified gateup8 %dx%dx%d slots=%d on NPU OK (%.2f ms)", M, K, N, dev->maxE, out->npu_ms);
    copy_msg(out->message, m);
    return 0;
  } catch (const std::exception &e) {
    std::string msg = std::string("dev_ctx_run_unified_gateup8: ") + e.what();
    capture_aie_diagnostics(msg);
    out->ok = 0; copy_msg(out->message, msg); return 0;
  } catch (...) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run_unified_gateup8: unknown exception"); return 0;
  }
}

/* Unified maxE=8 time-mux down launch: A_slots = [maxE][M*K] int8 contiguous
 * per slot, parent down uint4 bank in B0..B3 with patched per-slot offsets. */
extern "C" int npu_xdna_dev_ctx_run_unified_down8(
    npu_xdna_dev_ctx_t *dev,
    npu_xdna_weight_bo_t *b_parent,
    const uint64_t *slot_offsets,
    const int8_t *A_slots, int32_t *C_out,
    int M, int K, int N,
    npu_xdna_gemm_result_t *out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  if (!dev) { out->ok = 0; copy_msg(out->message, "dev is null"); return 0; }
  copy_msg(out->kernel_name, dev->kernel_name);
  if (dev->mode != npu_xdna_dev_ctx::mode_t::XCLBIN_MSLOT_UNIFIED) {
    out->ok = 0; copy_msg(out->message, "run_unified_down8: context is not XCLBIN_MSLOT_UNIFIED"); return 0;
  }
  if (dev->maxE != 8) {
    char m[160]; std::snprintf(m, sizeof(m), "run_unified_down8: dev maxE=%d, expected 8", dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (K != dev->dnK || N != dev->dnN) {
    char m[192]; std::snprintf(m, sizeof(m),
        "run_unified_down8: compiled down K=%d N=%d, got K=%d N=%d",
        dev->dnK, dev->dnN, K, N);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!b_parent || !b_parent->bo_b) {
    out->ok = 0; copy_msg(out->message, "run_unified_down8: null b_parent"); return 0;
  }
  if (b_parent->int4 != 1 || b_parent->K != K || b_parent->N != N) {
    char m[192]; std::snprintf(m, sizeof(m),
        "run_unified_down8: parent must be packed uint4 bank K=%d N=%d (got K=%d N=%d int4=%d)",
        K, N, b_parent->K, b_parent->N, b_parent->int4);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!slot_offsets) {
    out->ok = 0; copy_msg(out->message, "run_unified_down8: null slot_offsets"); return 0;
  }
  const size_t expert_bytes = (size_t)K * (size_t)(N / 2);
  for (int s = 0; s < 8; s++) {
    if (slot_offsets[s] > b_parent->b_bytes ||
        expert_bytes > b_parent->b_bytes - slot_offsets[s]) {
      char m[224]; std::snprintf(m, sizeof(m),
          "run_unified_down8: slot %d offset %llu + %zu exceeds parent b_bytes %zu",
          s, (unsigned long long)slot_offsets[s], expert_bytes, b_parent->b_bytes);
      out->ok = 0; copy_msg(out->message, m); return 0;
    }
  }
  if (M <= 0 || K <= 0 || N <= 0) { out->ok = 0; copy_msg(out->message, "M/K/N must be > 0"); return 0; }
  const size_t a_slot_sz = (size_t)M * (size_t)K;
  const size_t slot_stride = (size_t)dev->maxM * (size_t)K;
  const size_t a_sync_sz = (size_t)dev->maxE * slot_stride;
  const size_t c_sz = (size_t)M * (size_t)dev->maxE * (size_t)N * sizeof(int32_t);
  if (M > dev->maxM || a_sync_sz > dev->a_cap || c_sz > dev->c_cap) {
    char m[192]; std::snprintf(m, sizeof(m),
        "shape %dx%dx%d (maxE=%d) exceeds dev ctx capacity %dx%dx%d (maxE=%d)",
        M, K, N, dev->maxE, dev->maxM, dev->maxK, dev->maxN, dev->maxE);
    out->ok = 0; copy_msg(out->message, m); return 0;
  }
  if (!A_slots || !C_out) { out->ok = 0; copy_msg(out->message, "A_slots/C_out must be non-null"); return 0; }
  if (dev->dn_b_patches.empty() || !dev->instr2_map) {
    out->ok = 0; copy_msg(out->message, "run_unified_down8: missing patch metadata/map"); return 0;
  }

  prefetch_weight_bos_once();
  std::lock_guard<std::mutex> lk(dev->run_mu);
  static const bool prof = getenv("NPU_PROF") != nullptr;
  using prof_clk = std::chrono::steady_clock;
  auto prof_us = [](prof_clk::time_point a, prof_clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
  };
  const auto wall0 = prof_clk::now();
  try {
    for (int s = 0; s < dev->maxE; s++) {
      const int8_t *src = A_slots + (size_t)s * a_slot_sz;
      int8_t *dst = dev->a_map + (size_t)s * slot_stride;
      std::memcpy(dst, src, a_slot_sz);
      if (slot_stride > a_slot_sz) std::memset(dst + a_slot_sz, 0, slot_stride - a_slot_sz);
    }
    std::memset(dev->c_map, 0, c_sz);
    const auto t_prep = prof_clk::now();
    dev->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE, a_sync_sz, 0);
    dev->bo_c->sync(XCL_BO_SYNC_BO_TO_DEVICE, c_sz, 0);
    uint32_t *instr = static_cast<uint32_t *>(dev->instr2_map);
    for (const auto & op : dev->dn_b_patches) {
      const uint64_t val = op.base_plus + slot_offsets[op.slot];
      instr[op.word_pos] = (uint32_t)(val & 0xFFFFFFFFu);
      instr[op.word_pos + 1] = (uint32_t)(val >> 32);
    }
    dev->bo_instr2->sync(XCL_BO_SYNC_BO_TO_DEVICE, dev->instr2_bytes, 0);
    const auto t_sync = prof_clk::now();
    const int8_t *rmap = b_parent->b_map;
    const size_t rbytes = b_parent->b_bytes;
    const int wres_pre = prof ? bo_res_pct(rmap, rbytes) : -1;

    unsigned int opcode = 3u;
    unsigned int ninst = (unsigned int)(dev->instr2_bytes / 4);
    xrt::run run(*dev->kernel);
    run.set_arg(0, opcode);
    run.set_arg(1, *dev->bo_instr2);
    run.set_arg(2, ninst);
    run.set_arg(3, *dev->bo_a);
    for (int col = 0; col < 4; col++) run.set_arg(4 + col, *b_parent->bo_b);
    run.set_arg(8, *dev->bo_c);
    const auto t_ctor = prof_clk::now();

    auto t0 = std::chrono::high_resolution_clock::now();
    run.start();
    const auto t_started = prof_clk::now();
    auto state = run.wait(10000);
    auto t1 = std::chrono::high_resolution_clock::now();
    const auto t_waited = prof_clk::now();
    out->npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out->ert_cmd_state = (unsigned int)state;
    const auto t_exec = t_waited;

    if (state != ERT_CMD_STATE_COMPLETED) {
      std::string msg = std::string("run wait returned state=") + std::to_string((int)state) +
                        " (" + ert_state_name((unsigned int)state) + ")";
      capture_aie_diagnostics(msg);
      out->ok = 0; copy_msg(out->message, msg); return 0;
    }

    dev->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_sz, 0);
    std::memcpy(C_out, dev->c_map, c_sz);
    if (prof) {
      const auto t_back = prof_clk::now();
      const int wres = bo_res_pct(rmap, rbytes);
      std::fprintf(stderr,
                   "[NPU_PROF_MSLOTP] M=%d K=%d N=%d E=%d uni=1 prep=%.1f sync_to=%.1f ctor=%.1f start=%.1f wait=%.1f exec=%.1f back=%.1f wall=%.1f wres_pre=%d wres=%d us\n",
                   M, K, N, dev->maxE,
                   prof_us(wall0, t_prep), prof_us(t_prep, t_sync),
                   prof_us(t_sync, t_ctor), prof_us(t_ctor, t_started),
                   prof_us(t_started, t_waited), prof_us(t_ctor, t_exec),
                   prof_us(t_exec, t_back), prof_us(wall0, t_back), wres_pre, wres);
    }
    out->mismatches = 0;
    out->ok = 1;
    char m[224]; std::snprintf(m, sizeof(m), "GEMV unified down8 %dx%dx%d slots=%d on NPU OK (%.2f ms)", M, K, N, dev->maxE, out->npu_ms);
    copy_msg(out->message, m);
    return 0;
  } catch (const std::exception &e) {
    std::string msg = std::string("dev_ctx_run_unified_down8: ") + e.what();
    capture_aie_diagnostics(msg);
    out->ok = 0; copy_msg(out->message, msg); return 0;
  } catch (...) {
    out->ok = 0; copy_msg(out->message, "dev_ctx_run_unified_down8: unknown exception"); return 0;
  }
}
