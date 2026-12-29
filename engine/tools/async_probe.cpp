// async_probe: verifies that NpuUnifiedCtx can keep two kernels in flight on
// independent A/C BO slots on the same hw_context and measures NPU/host overlap.
//
// Usage:
//   async_probe [--kernels-dir DIR] [--mode N] [--iters R] [--host-ms D]
//
// Exit code 0 = ok; 1 = failure; 2 = bad usage.

#include "npu_ctx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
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

static void busy_ms(double ms) {
  if (ms <= 0.0) return;
  const double end = now_ms() + ms;
  volatile double x = 0.0;
  while (now_ms() < end) {
    for (int i = 0; i < 512; ++i) x += std::sqrt(static_cast<double>(i + 1));
  }
  (void)x;
}

int main(int argc, char** argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  std::string kernels_dir = "engine/build/kernels";
  int mode = 8;  // QKV, M=512
  int iters = 20;
  double host_ms = 1.0;
  for (int i = 1; i < argc; ++i) {
    auto need = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        fprintf(stderr, "async_probe: %s requires a value\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (!strcmp(argv[i], "--kernels-dir")) kernels_dir = need("--kernels-dir");
    else if (!strcmp(argv[i], "--mode")) mode = atoi(need("--mode"));
    else if (!strcmp(argv[i], "--iters")) iters = atoi(need("--iters"));
    else if (!strcmp(argv[i], "--host-ms")) host_ms = atof(need("--host-ms"));
    else {
      fprintf(stderr, "async_probe: unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  if (mode < 0 || mode >= 12 || iters < 2) {
    fprintf(stderr, "usage: async_probe [--kernels-dir DIR] [--mode 0..11] [--iters R] [--host-ms D]\n");
    return 2;
  }
  static const int shapes[12][3] = {
      {64, 1024, 4096},  {64, 2048, 1024},  {64, 1024, 6144},  {64, 3072, 1024},
      {256, 1024, 4096}, {256, 2048, 1024}, {256, 1024, 6144}, {256, 3072, 1024},
      {512, 1024, 4096}, {512, 2048, 1024}, {512, 1024, 6144}, {512, 3072, 1024},
  };
  const int M = shapes[mode][0], K = shapes[mode][1], N = shapes[mode][2];
  const std::string prefix = "/gemm_i8_q3u_";
  const std::string xclbin = kernels_dir + prefix + "64x64x32.xclbin";
  std::vector<std::string> instrs;
  for (int m = 0; m < 12; ++m) {
    char name[64];
    std::snprintf(name, sizeof(name), "%sm%02d.bin", prefix.c_str(), m);
    instrs.push_back(kernels_dir + name);
  }

  NpuUnifiedCtx ctx;
  std::string err;
  if (!ctx.create(xclbin, instrs, 512, 3072, 6144, err)) {
    fprintf(stderr, "FAIL ctx create: %s\n", err.c_str());
    return 1;
  }
  if (ctx.num_slots() < 2) {
    fprintf(stderr, "FAIL: context has %d slots\n", ctx.num_slots());
    return 1;
  }
  std::vector<int8_t> W((size_t)K * N, (int8_t)1);
  NpuWeightHandle w;
  if (!ctx.add_weight(W.data(), W.size(), K, N, w, err)) {
    fprintf(stderr, "FAIL add_weight: %s\n", err.c_str());
    return 1;
  }
  std::vector<int8_t> A((size_t)M * K, (int8_t)1);
  const size_t c_elems = (size_t)M * N;

  // Correctness: async submit on both slots, wait both, compare against K.
  const int32_t* view0 = nullptr;
  const int32_t* view1 = nullptr;
  double npu0 = 0.0, npu1 = 0.0;
  if (!ctx.submit_async(0, mode, w, A.data(), M, K, N, err)) {
    fprintf(stderr, "FAIL submit slot 0: %s\n", err.c_str());
    return 1;
  }
  if (!ctx.submit_async(1, mode, w, A.data(), M, K, N, err)) {
    fprintf(stderr, "FAIL submit slot 1: %s\n", err.c_str());
    return 1;
  }
  if (!ctx.wait_async(0, &view0, &npu0, err) || !ctx.wait_async(1, &view1, &npu1, err)) {
    fprintf(stderr, "FAIL wait async: %s\n", err.c_str());
    return 1;
  }
  long long bad = 0;
  for (size_t i = 0; i < c_elems; ++i) {
    if (view0[i] != K || view1[i] != K) {
      if (bad < 4)
        fprintf(stderr, "verify mismatch at %zu: slot0=%d slot1=%d want=%d\n", i, view0[i],
                view1[i], K);
      ++bad;
    }
  }
  if (bad) {
    fprintf(stderr, "FAIL async verify: %lld mismatches\n", bad);
    return 1;
  }
  printf("verify: OK (%zu elems, slots=%d, npu0=%.2f ms, npu1=%.2f ms)\n", c_elems,
         ctx.num_slots(), npu0, npu1);

  // Zero-copy staged input: write A directly into slot 0's input BO.
  int8_t* staged = ctx.input_ptr(0);
  if (!staged) {
    fprintf(stderr, "FAIL input_ptr(0) returned null\n");
    return 1;
  }
  std::memcpy(staged, A.data(), A.size());
  if (!ctx.submit_async(0, mode, w, nullptr, M, K, N, err)) {
    fprintf(stderr, "FAIL submit zero-copy: %s\n", err.c_str());
    return 1;
  }
  if (ctx.input_ptr(0) != nullptr) {
    fprintf(stderr, "FAIL input_ptr(0) non-null while slot is pending\n");
    return 1;
  }
  if (!ctx.wait_async(0, &view0, &npu0, err)) {
    fprintf(stderr, "FAIL wait zero-copy: %s\n", err.c_str());
    return 1;
  }
  for (size_t i = 0; i < c_elems; ++i) {
    if (view0[i] != K) {
      fprintf(stderr, "FAIL zero-copy mismatch at %zu: got=%d want=%d\n", i, view0[i], K);
      return 1;
    }
  }
  if (ctx.input_ptr(0) == nullptr || ctx.input_ptr(-1) != nullptr ||
      ctx.input_ptr(ctx.num_slots()) != nullptr) {
    fprintf(stderr, "FAIL input_ptr post-wait/bounds check\n");
    return 1;
  }
  printf("zero-copy input_ptr: OK (npu=%.2f ms)\n", npu0);

  // Warmup.
  for (int i = 0; i < 2; ++i) {
    const int32_t* v = nullptr;
    if (!ctx.run_view(mode, w, A.data(), &v, M, K, N, &npu0, err)) {
      fprintf(stderr, "FAIL warmup: %s\n", err.c_str());
      return 1;
    }
  }

  // Sequential baseline with `host_ms` of CPU work after each kernel.
  const double t_sync0 = now_ms();
  double sum_npu = 0.0;
  for (int i = 0; i < iters; ++i) {
    const int32_t* v = nullptr;
    double nms = 0.0;
    if (!ctx.run_view(mode, w, A.data(), &v, M, K, N, &nms, err)) {
      fprintf(stderr, "FAIL sync run: %s\n", err.c_str());
      return 1;
    }
    sum_npu += nms;
    busy_ms(host_ms);
  }
  const double sync_ms = now_ms() - t_sync0;

  // Two-slot pipeline: keep the other slot's kernel in flight while the CPU
  // does `host_ms` of work for the slot that just completed.
  const double t_pipe0 = now_ms();
  double pipe_npu = 0.0;
  if (!ctx.submit_async(0, mode, w, A.data(), M, K, N, err) ||
      !ctx.submit_async(1, mode, w, A.data(), M, K, N, err)) {
    fprintf(stderr, "FAIL pipeline submit: %s\n", err.c_str());
    return 1;
  }
  for (int i = 0; i < iters; ++i) {
    const int slot = i & 1;
    const int32_t* v = nullptr;
    double nms = 0.0;
    if (!ctx.wait_async(slot, &v, &nms, err)) {
      fprintf(stderr, "FAIL pipeline wait: %s\n", err.c_str());
      return 1;
    }
    pipe_npu += nms;
    busy_ms(host_ms);
    if (i + 2 < iters && !ctx.submit_async(slot, mode, w, A.data(), M, K, N, err)) {
      fprintf(stderr, "FAIL pipeline resubmit: %s\n", err.c_str());
      return 1;
    }
  }
  const double pipe_ms = now_ms() - t_pipe0;

  const double ideal_sync = sum_npu + iters * host_ms;
  printf("mode=%d (%dx%dx%d) iters=%d host_ms=%.2f\n", mode, M, K, N, iters, host_ms);
  printf("sync: wall=%.1f ms npu_sum=%.1f ms host=%.1f ms\n", sync_ms, sum_npu,
         sync_ms - sum_npu);
  printf("pipe: wall=%.1f ms npu_sum=%.1f ms other=%.1f ms\n", pipe_ms, pipe_npu,
         pipe_ms - pipe_npu);
  printf("speedup=%.2fx overlap_saved=%.1f ms (ideal sequential=%.1f ms)\n",
         sync_ms / std::max(pipe_ms, 0.001), sync_ms - pipe_ms, ideal_sync);
  return 0;
}
