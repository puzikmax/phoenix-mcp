// unified_bench: verify + benchmark all 12 modes of the single-PDI unified
// int8 GEMM kernel (parametric engine/kernels/gemm_i8_unified.py, --preset
// e5-small for e5, qwen3-embedding-0.6b for Qwen3) on ONE hw_context through
// the engine-local NpuUnifiedCtx driver.
//
// Usage:
//   unified_bench [--preset e5|qwen3] [--kernels-dir DIR] [--mode N]
//                 [--iters R] [--warmup W] [--seed S] [--no-verify]
//                 [--verify-only] [--no-switch]
//
// Protocol (PLAN.md / npu AGENTS.md):
//   * verification runs BEFORE timing, for every mode: structural
//     scale_mode=ones (A=B=1) and real scale_mode=full (A,B in [-127,127]),
//     full M*N output compared against an int64 CPU reference, strict exact;
//   * timing: median + p90 over >= 3 runs, kernel-only (XRT start+wait) and
//     e2e (whole NpuUnifiedCtx::run: copies + BO syncs + launch + readback);
//   * mode-switch measurement: same-mode baseline vs cycling all 12 modes vs
//     the realistic 48-launch layer order (QKV,O,UP,DOWN) per M variant.
//
// Exit code 0 = ok; 1 = run/verify failure; 2 = bad usage.

#include "npu_ctx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

static double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct stats_t {
  double min = 0, med = 0, p90 = 0, max = 0, mean = 0;
};

// Nearest-rank percentile on a sorted vector.
static stats_t summarize(std::vector<double> v) {
  stats_t s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  auto pct = [&](double p) {
    size_t idx = (size_t)std::ceil(p * (double)n) - 1;
    if (idx >= n) idx = n - 1;
    return v[idx];
  };
  s.min = v.front();
  s.max = v.back();
  s.med = pct(0.5);
  s.p90 = pct(0.9);
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / (double)n;
  return s;
}

struct ModeShape {
  int M, K, N;
};

// MODE = variant * 4 + shape; variants M=(64,256,512).
// e5 shapes:   QKV(384,1152), O(384,384), UP(384,1536), DOWN(1536,384).
// qwen3 shapes: QKV(1024,4096), O(2048,1024), UP(1024,6144), DOWN(3072,1024).
static const ModeShape kModesE5[12] = {
    {64, 384, 1152},  {64, 384, 384},   {64, 384, 1536},  {64, 1536, 384},
    {256, 384, 1152}, {256, 384, 384},  {256, 384, 1536}, {256, 1536, 384},
    {512, 384, 1152}, {512, 384, 384},  {512, 384, 1536}, {512, 1536, 384},
};
static const ModeShape kModesQwen3[12] = {
    {64, 1024, 4096},  {64, 2048, 1024},  {64, 1024, 6144},  {64, 3072, 1024},
    {256, 1024, 4096}, {256, 2048, 1024}, {256, 1024, 6144}, {256, 3072, 1024},
    {512, 1024, 4096}, {512, 2048, 1024}, {512, 1024, 6144}, {512, 3072, 1024},
};

static const char *kShapeNames[4] = {"QKV", "O", "UP", "DOWN"};

// Max |acc| for int8 dot over K <= 3072 is 127*127*3072 = 49.5M << INT32_MAX.
static int64_t ref_dot(const int8_t *a, const int8_t *w, int K) {
  int32_t acc = 0;
  for (int k = 0; k < K; k++) acc += (int32_t)a[k] * (int32_t)w[k];
  return (int64_t)acc;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IONBF, 0);

  std::string kernels_dir = "engine/build/kernels";
  std::string preset = "e5";
  int only_mode = -1;
  int iters = 30, warmup = 3;
  unsigned seed = 42;
  bool verify = true;
  bool verify_only = false;
  bool run_switch = true;

  for (int i = 1; i < argc; i++) {
    auto need = [&](const char *flag) -> const char * {
      if (i + 1 >= argc) {
        fprintf(stderr, "unified_bench: %s requires a value\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (!strcmp(argv[i], "--preset")) preset = need("--preset");
    else if (!strcmp(argv[i], "--kernels-dir")) kernels_dir = need("--kernels-dir");
    else if (!strcmp(argv[i], "--mode")) only_mode = atoi(need("--mode"));
    else if (!strcmp(argv[i], "--iters")) iters = atoi(need("--iters"));
    else if (!strcmp(argv[i], "--warmup")) warmup = atoi(need("--warmup"));
    else if (!strcmp(argv[i], "--seed")) seed = (unsigned)atoi(need("--seed"));
    else if (!strcmp(argv[i], "--no-verify")) verify = false;
    else if (!strcmp(argv[i], "--verify-only")) verify_only = true;
    else if (!strcmp(argv[i], "--no-switch")) run_switch = false;
    else {
      fprintf(stderr, "unified_bench: unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  if (iters <= 0 || warmup < 0 || only_mode < -1 || only_mode >= 12 ||
      (preset != "e5" && preset != "qwen3")) {
    fprintf(stderr,
            "usage: unified_bench [--preset e5|qwen3] [--kernels-dir DIR] "
            "[--mode 0..11] [--iters R] [--warmup W] [--seed S] [--no-verify] "
            "[--verify-only] [--no-switch]\n");
    return 2;
  }
  const bool is_qwen3 = (preset == "qwen3");
  const ModeShape *kModes = is_qwen3 ? kModesQwen3 : kModesE5;
  const int max_k = is_qwen3 ? 3072 : 1536;
  const int max_n = is_qwen3 ? 6144 : 1536;
  const char *prefix = is_qwen3 ? "/gemm_i8_q3u_" : "/gemm_i8_e5u_";

  const std::string xclbin = kernels_dir + prefix + "64x64x32.xclbin";
  std::vector<std::string> instrs;
  for (int m = 0; m < 12; m++) {
    char name[64];
    std::snprintf(name, sizeof(name), "%sm%02d.bin", prefix, m);
    instrs.push_back(kernels_dir + name);
  }

  NpuUnifiedCtx ctx;
  std::string err;
  const double t_create0 = now_ms();
  if (!ctx.create(xclbin, instrs, 512, max_k, max_n, err)) {
    fprintf(stderr, "FAIL ctx create: %s\n", err.c_str());
    return 1;
  }
  const double create_ms = now_ms() - t_create0;
  printf("ctx: xclbin=%s instr_streams=%d contexts=1 create_ms=%.2f\n", xclbin.c_str(),
         ctx.num_instr(), create_ms);

  // Weights: ones weight per unique shape (for structural verify) + random
  // full-range weight per mode (for real-scale verify and timing).
  NpuWeightHandle ones_w[4];
  for (int s = 0; s < 4; s++) {
    const ModeShape &ms = kModes[s];
    std::vector<int8_t> w((size_t)ms.K * ms.N, (int8_t)1);
    const double t0 = now_ms();
    if (!ctx.add_weight(w.data(), w.size(), ms.K, ms.N, ones_w[s], err)) {
      fprintf(stderr, "FAIL add ones weight shape %d: %s\n", s, err.c_str());
      return 1;
    }
    (void)t0;
  }
  std::vector<NpuWeightHandle> full_w(12);
  std::vector<std::vector<int8_t>> host_w(12);
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> dist(-127, 127);
  for (int mode = 0; mode < 12; mode++) {
    const ModeShape &ms = kModes[mode];
    host_w[mode].resize((size_t)ms.K * ms.N);
    for (auto &x : host_w[mode]) x = (int8_t)dist(rng);
    if (!ctx.add_weight(host_w[mode].data(), host_w[mode].size(), ms.K, ms.N,
                        full_w[mode], err)) {
      fprintf(stderr, "FAIL add full weight mode %d: %s\n", mode, err.c_str());
      return 1;
    }
  }
  printf("weights: ones_bos=4 full_bos=12 total_weight_bytes=%zu\n", ctx.weight_bytes());

  // Scratch buffers sized to the largest mode.
  std::vector<int8_t> A((size_t)512 * max_k);
  std::vector<int32_t> C((size_t)512 * max_n);

  const int mode_first = only_mode >= 0 ? only_mode : 0;
  const int mode_last = only_mode >= 0 ? only_mode : 11;
  int failures = 0;
  double mode_kmed[12] = {0}, mode_emed[12] = {0};

  for (int mode = mode_first; mode <= mode_last; mode++) {
    const ModeShape &ms = kModes[mode];
    const size_t a_elems = (size_t)ms.M * ms.K;
    const size_t c_elems = (size_t)ms.M * ms.N;

    // ---- 1) Verify BEFORE timing --------------------------------------
    if (verify) {
      for (int sm = 0; sm < 2; sm++) {
        const bool ones = (sm == 0);
        std::mt19937 r2(seed + 1000u + (unsigned)mode * 17u + (unsigned)sm);
        std::uniform_int_distribution<int> d2(-127, 127);
        if (ones)
          std::fill(A.begin(), A.begin() + a_elems, (int8_t)1);
        else
          for (size_t i = 0; i < a_elems; i++) A[i] = (int8_t)d2(r2);
        std::fill(C.begin(), C.begin() + c_elems, (int32_t)-1);

        const NpuWeightHandle w = ones ? ones_w[mode % 4] : full_w[mode];
        double npu_ms = 0.0;
        if (!ctx.run(mode, w, A.data(), C.data(), ms.M, ms.K, ms.N, &npu_ms, err)) {
          fprintf(stderr, "FAIL verify run mode %d (%s): %s\n", mode,
                  ones ? "ones" : "full", err.c_str());
          return 1;
        }

        // Reference: for ones want=K; for full compute int64 dot per (m,n).
        int64_t bad = 0, max_abs_diff = 0;
        if (ones) {
          const int64_t want = ms.K;
          for (size_t i = 0; i < c_elems; i++) {
            const int64_t got = C[i];
            const int64_t diff = got > want ? got - want : want - got;
            if (diff > max_abs_diff) max_abs_diff = diff;
            if (diff != 0) {
              if (bad < 4)
                fprintf(stderr, "verify mismatch mode %d ones at %zu: got %lld want %lld\n",
                        mode, i, (long long)got, (long long)want);
              bad++;
            }
          }
        } else {
          const std::vector<int8_t> &W = host_w[mode];
          for (int m = 0; m < ms.M; m++) {
            const int8_t *a_row = A.data() + (size_t)m * ms.K;
            const int32_t *c_row = C.data() + (size_t)m * ms.N;
            for (int n = 0; n < ms.N; n++) {
              const int64_t want = ref_dot(a_row, W.data() + (size_t)n * ms.K, ms.K);
              const int64_t got = (int64_t)c_row[n];
              const int64_t diff = got > want ? got - want : want - got;
              if (diff > max_abs_diff) max_abs_diff = diff;
              if (diff != 0) {
                if (bad < 4)
                  fprintf(stderr,
                          "verify mismatch mode %d full at (%d,%d): got %lld want %lld\n",
                          mode, m, n, (long long)got, (long long)want);
                bad++;
              }
            }
          }
        }
        if (bad != 0) {
          fprintf(stderr,
                  "FAIL verify mode %d shape=(%d,%d,%d): %lld/%zu wrong "
                  "(verify=strict scale_mode=%s max_abs_diff=%lld)\n",
                  mode, ms.M, ms.K, ms.N, (long long)bad, c_elems, ones ? "ones" : "full",
                  (long long)max_abs_diff);
          failures++;
        } else {
          printf("verify: ok mode=%d shape=(%d,%d,%d) tile=(64,64,32) | verify=strict "
                 "scale_mode=%s exact %zu/%zu max_abs_diff=0\n",
                 mode, ms.M, ms.K, ms.N, ones ? "ones" : "full", c_elems, c_elems);
        }
      }
      if (failures) return 1;
    }
    if (verify_only) continue;

    // ---- 2) Warmup, then timed runs -----------------------------------
    std::vector<int8_t> A_t((size_t)ms.M * ms.K);
    std::mt19937 rt(seed + 1000u + (unsigned)mode * 17u + 1u);
    std::uniform_int_distribution<int> dt(-127, 127);
    for (auto &x : A_t) x = (int8_t)dt(rt);
    double npu_ms = 0.0;
    for (int i = 0; i < warmup; i++) {
      if (!ctx.run(mode, full_w[mode], A_t.data(), C.data(), ms.M, ms.K, ms.N, &npu_ms,
                   err)) {
        fprintf(stderr, "FAIL warmup mode %d: %s\n", mode, err.c_str());
        return 1;
      }
    }
    std::vector<double> kern_ms, e2e_ms;
    kern_ms.reserve((size_t)iters);
    e2e_ms.reserve((size_t)iters);
    for (int i = 0; i < iters; i++) {
      const double t0 = now_ms();
      if (!ctx.run(mode, full_w[mode], A_t.data(), C.data(), ms.M, ms.K, ms.N, &npu_ms,
                   err)) {
        fprintf(stderr, "FAIL run mode %d iter %d: %s\n", mode, i, err.c_str());
        return 1;
      }
      e2e_ms.push_back(now_ms() - t0);
      kern_ms.push_back(npu_ms);
    }
    const stats_t ks = summarize(kern_ms);
    const stats_t es = summarize(e2e_ms);
    mode_kmed[mode] = ks.med;
    mode_emed[mode] = es.med;
    const double flops = 2.0 * (double)ms.M * (double)ms.K * (double)ms.N;
    printf("mode=%2d %-4s shape=(%3d,%4d,%4d) tile=(64,64,32) | kernel-only med=%.4f "
           "p90=%.4f ms | e2e med=%.4f p90=%.4f ms | %.2f TOPS(med)\n",
           mode, kShapeNames[mode % 4], ms.M, ms.K, ms.N, ks.med, ks.p90, es.med, es.p90,
           flops / (ks.med * 1e9));
  }

  if (!run_switch || only_mode >= 0 || verify_only) return 0;

  // ---- 3) Mode-switch cost on the single hw_context --------------------
  // Compare each mode's latency sampled inside a switching sequence against
  // its own same-mode median from section 2 (same work, only instr BO/weight
  // BO selection changes between launches within ONE hw_context). This avoids
  // the apples-to-oranges comparison across shapes with different FLOPs.
  std::vector<int8_t> A_cycle((size_t)512 * max_k);
  std::vector<int32_t> C_cycle((size_t)512 * max_n);
  std::mt19937 rc(seed + 7u);
  std::uniform_int_distribution<int> dc(-127, 127);
  for (auto &x : A_cycle) x = (int8_t)dc(rc);

  auto bench_sequence = [&](const std::vector<int> &seq, int reps, const char *label) {
    for (int i = 0; i < 2; i++) {
      for (int mode : seq) {
        const ModeShape &ms = kModes[mode];
        double dummy = 0.0;
        ctx.run(mode, full_w[mode], A_cycle.data(), C_cycle.data(), ms.M, ms.K, ms.N,
                &dummy, err);
      }
    }
    std::vector<std::vector<double>> kms(12), ems(12);
    for (int r = 0; r < reps; r++) {
      for (int mode : seq) {
        const ModeShape &ms = kModes[mode];
        double nms = 0.0;
        const double t0 = now_ms();
        ctx.run(mode, full_w[mode], A_cycle.data(), C_cycle.data(), ms.M, ms.K, ms.N,
                &nms, err);
        ems[mode].push_back(now_ms() - t0);
        kms[mode].push_back(nms);
      }
    }
    double delta_k = 0, delta_e = 0, max_dk = 0, max_de = 0;
    double kmin = 1e30, kmax = 0, emin = 1e30, emax = 0;
    int modes_seen = 0;
    size_t launches = 0;
    for (int m = 0; m < 12; m++) {
      if (kms[m].empty()) continue;
      const stats_t ks = summarize(kms[m]);
      const stats_t es = summarize(ems[m]);
      kmin = std::min(kmin, ks.med);
      kmax = std::max(kmax, ks.med);
      emin = std::min(emin, es.med);
      emax = std::max(emax, es.med);
      launches += kms[m].size();
      const double dk = ks.med - mode_kmed[m];
      const double de = es.med - mode_emed[m];
      delta_k += dk;
      delta_e += de;
      if (fabs(dk) > fabs(max_dk)) max_dk = dk;
      if (fabs(de) > fabs(max_de)) max_de = de;
      modes_seen++;
    }
    printf("switch: %-16s launches=%zu per-mode kernel med range=%.4f..%.4f ms, "
           "e2e med range=%.4f..%.4f ms\n",
           label, launches, kmin, kmax, emin, emax);
    return std::make_tuple(delta_k / modes_seen, max_dk, delta_e / modes_seen, max_de);
  };

  std::vector<int> all;
  for (int m = 0; m < 12; m++) all.push_back(m);
  const int cyc_reps = std::max(3, iters / 2);
  const auto cyc = bench_sequence(all, cyc_reps, "cycle(0..11)");
  std::vector<int> layer;
  for (int vi = 0; vi < 3; vi++)
    for (int rep = 0; rep < 12; rep++)
      for (int s = 0; s < 4; s++) layer.push_back(vi * 4 + s);
  const auto lay = bench_sequence(layer, 3, "layer-order(48x3)");
  printf("switch-overhead: cycle vs per-mode same-mode baseline: kernel-only mean=%+.4f "
         "max=%+.4f ms, e2e mean=%+.4f max=%+.4f ms\n",
         std::get<0>(cyc), std::get<1>(cyc), std::get<2>(cyc), std::get<3>(cyc));
  printf("switch-overhead: layer-order vs per-mode same-mode baseline: kernel-only "
         "mean=%+.4f max=%+.4f ms, e2e mean=%+.4f max=%+.4f ms\n",
         std::get<0>(lay), std::get<1>(lay), std::get<2>(lay), std::get<3>(lay));

  return failures ? 1 : 0;
}
