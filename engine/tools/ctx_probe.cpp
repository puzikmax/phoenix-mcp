// ctx_probe: probe WDDM hw_context limits and cross-context launch cost for the
// e5-small batched int8 GEMM kernels.
//
// Usage:
//   ctx_probe --kernels-dir DIR [--limit 16] [--alt 48] [--m 64]
//
// 1) Creates dev contexts (cycling the 4 e5-small shapes at M) until failure or
//    `limit`, printing each result. Destroys nothing until the end.
// 2) If at least 4 contexts exist, uploads weights for the first four contexts
//    (one per shape) and times `alt` launches alternating QKV/O/UP/DOWN
//    (one e5-small layer) vs the same number of launches on a single context.

#include "backend/xdna/xdna_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Shape {
  int K, N;
};

int main(int argc, char** argv) {
  std::string kdir = "engine/build/kernels";
  int limit = 16;
  int alt = 48;
  int M = 64;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&]() -> const char* {
      if (i + 1 >= argc) std::exit(2);
      return argv[++i];
    };
    if (a == "--kernels-dir") kdir = need();
    else if (a == "--limit") limit = std::atoi(need());
    else if (a == "--alt") alt = std::atoi(need());
    else if (a == "--m") M = std::atoi(need());
    else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  const Shape shapes[4] = {{384, 1152}, {384, 384}, {384, 1536}, {1536, 384}};

  struct Ctx {
    npu_xdna_dev_ctx_t* dev = nullptr;
    int shape = 0;
    npu_xdna_weight_bo_t* w = nullptr;
    std::vector<int8_t> a;
    std::vector<int32_t> c;
  };
  std::vector<Ctx> ctxs;

  std::printf("--- context creation (M=%d, limit=%d) ---\n", M, limit);
  for (int i = 0; i < limit; ++i) {
    const Shape& s = shapes[i % 4];
    std::string stem = "gemm_i8_" + std::to_string(M) + "x" + std::to_string(s.K) + "x" +
                       std::to_string(s.N) + "_64x64x32";
    std::string xcl = kdir + "/" + stem + ".xclbin";
    std::string ins = kdir + "/" + stem + ".bin";
    char e[512] = {0};
    Ctx c;
    c.shape = i % 4;
    const double t0 = now_ms();
    int rc = npu_xdna_dev_ctx_create(xcl.c_str(), ins.c_str(), "MLIR_AIE", M, s.K, s.N, &c.dev, e,
                                     sizeof(e));
    const double dt = now_ms() - t0;
    if (rc != 0 || !c.dev) {
      std::printf("[%2d] %s  FAIL (%.1f ms): %s\n", i, stem.c_str(), dt, e);
      break;
    }
    std::printf("[%2d] %s  ok (%.1f ms)\n", i, stem.c_str(), dt);
    ctxs.push_back(std::move(c));
  }
  std::printf("created %zu contexts\n", ctxs.size());

  if (ctxs.size() >= 4) {
    // Upload one weight BO per context (deterministic pattern).
    bool ok = true;
    for (size_t i = 0; i < 4; ++i) {
      Ctx& c = ctxs[i];
      const Shape& s = shapes[c.shape];
      std::vector<int8_t> w((size_t)s.K * s.N);
      for (size_t j = 0; j < w.size(); ++j) w[j] = (int8_t)((j * 31 + i * 7) % 17 - 8);
      char e[512] = {0};
      const double t0 = now_ms();
      if (npu_xdna_weight_bo_create(c.dev, w.data(), w.size(), s.K, s.N, &c.w, e, sizeof(e)) != 0 ||
          !c.w) {
        std::printf("weight BO %zu FAIL: %s\n", i, e);
        ok = false;
        break;
      }
      std::printf("weight BO ctx %zu: %.1f ms (%.2f MiB)\n", i, now_ms() - t0,
                  (double)w.size() / (1024.0 * 1024.0));
      c.a.assign((size_t)M * s.K, 1);
      c.c.assign((size_t)M * s.N, 0);
    }
    if (ok) {
      npu_xdna_gemm_result_t gr;
      // Warmup: one round on all four contexts.
      for (int r = 0; r < 4; ++r) {
        Ctx& c = ctxs[(size_t)r];
        const Shape& s = shapes[c.shape];
        npu_xdna_dev_ctx_run(c.dev, c.w, c.a.data(), c.c.data(), M, s.K, s.N, &gr);
      }
      std::vector<double> alt_wall, alt_npu;
      for (int i = 0; i < alt; ++i) {
        Ctx& c = ctxs[(size_t)(i % 4)];
        const Shape& s = shapes[c.shape];
        double t0 = now_ms();
        if (npu_xdna_dev_ctx_run(c.dev, c.w, c.a.data(), c.c.data(), M, s.K, s.N, &gr) != 0 ||
            !gr.ok) {
          std::printf("alt run FAIL: %s\n", gr.message);
          break;
        }
        alt_wall.push_back(now_ms() - t0);
        alt_npu.push_back(gr.npu_ms);
      }
      // Same number of launches on a single context (ctx 0, QKV shape).
      std::vector<double> one_wall, one_npu;
      {
        Ctx& c = ctxs[0];
        const Shape& s = shapes[c.shape];
        for (int i = 0; i < alt; ++i) {
          double t0 = now_ms();
          if (npu_xdna_dev_ctx_run(c.dev, c.w, c.a.data(), c.c.data(), M, s.K, s.N, &gr) != 0 ||
              !gr.ok) {
            std::printf("single run FAIL: %s\n", gr.message);
            break;
          }
          one_wall.push_back(now_ms() - t0);
          one_npu.push_back(gr.npu_ms);
        }
      }
      auto med = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      auto sum = [](const std::vector<double>& v) {
        double s = 0;
        for (double x : v) s += x;
        return s;
      };
      std::printf("--- alternating 4 contexts (%d launches, one e5-small layer per 4) ---\n", alt);
      std::printf("alt:    total wall=%.2f ms (med %.3f/launch), sum npu=%.2f ms\n", sum(alt_wall),
                  med(alt_wall), sum(alt_npu));
      std::printf("single: total wall=%.2f ms (med %.3f/launch), sum npu=%.2f ms\n", sum(one_wall),
                  med(one_wall), sum(one_npu));
    }
  }

  for (auto& c : ctxs) {
    if (c.w) npu_xdna_weight_bo_destroy(c.w);
    if (c.dev) npu_xdna_dev_ctx_release(c.dev);
  }
  return 0;
}
