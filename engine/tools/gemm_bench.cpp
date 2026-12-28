// gemm_bench: verify + benchmark one compiled batched int8 GEMM kernel on the
// Phoenix NPU through the npu_xdna_bridge shared dev-ctx API.
//
// Usage:
//   gemm_bench --xclbin <p> --inst <p> --m M --k K --n N
//              [--tile m,k,n] [--iters R] [--warmup W] [--seed S]
//              [--scale-mode ones|small|full] [--no-verify]
//
// Protocol (see PLAN.md / npu AGENTS.md):
//   * verification runs BEFORE timing and compares the full M*N output
//     against an int64 CPU reference (exact int32 GEMM -> must be bit-exact);
//   * scale modes: ones (A=B=1, catches addressing/shape bugs), small
//     (|A|,|B| <= 32), full (|A|,|B| <= 127, real int8 scale);
//   * median and p90 over >= 3 runs, separately kernel-only (XRT start+wait,
//     gr.npu_ms) and e2e (whole dev_ctx_run call: copies + BO syncs + run).
//
// Exit code 0 = ok; 1 = run/verify failure; 2 = bad usage.

#include "backend/xdna/xdna_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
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

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);

    const char *xclbin_path = nullptr;
    const char *inst_path = nullptr;
    int M = 0, K = 0, N = 0, iters = 30, warmup = 3;
    unsigned seed = 42;
    bool verify = true;
    const char *scale_mode = "full";
    const char *tile = "";

    for (int i = 1; i < argc; i++) {
        auto need = [&](const char *flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "gemm_bench: %s requires a value\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (!strcmp(argv[i], "--xclbin")) xclbin_path = need("--xclbin");
        else if (!strcmp(argv[i], "--inst")) inst_path = need("--inst");
        else if (!strcmp(argv[i], "--m")) M = atoi(need("--m"));
        else if (!strcmp(argv[i], "--k")) K = atoi(need("--k"));
        else if (!strcmp(argv[i], "--n")) N = atoi(need("--n"));
        else if (!strcmp(argv[i], "--iters")) iters = atoi(need("--iters"));
        else if (!strcmp(argv[i], "--warmup")) warmup = atoi(need("--warmup"));
        else if (!strcmp(argv[i], "--seed")) seed = (unsigned)atoi(need("--seed"));
        else if (!strcmp(argv[i], "--scale-mode")) scale_mode = need("--scale-mode");
        else if (!strcmp(argv[i], "--tile")) tile = need("--tile");
        else if (!strcmp(argv[i], "--no-verify")) verify = false;
        else {
            fprintf(stderr, "gemm_bench: unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (!xclbin_path || !inst_path || M <= 0 || K <= 0 || N <= 0 || iters <= 0 || warmup < 0) {
        fprintf(stderr,
                "usage: gemm_bench --xclbin <p> --inst <p> --m M --k K --n N "
                "[--tile m,k,n] [--iters R] [--warmup W] [--seed S] "
                "[--scale-mode ones|small|full] [--no-verify]\n");
        return 2;
    }
    int mode = 2;  // 0=ones, 1=small, 2=full
    if (!strcmp(scale_mode, "ones")) mode = 0;
    else if (!strcmp(scale_mode, "small")) mode = 1;
    else if (!strcmp(scale_mode, "full")) mode = 2;
    else {
        fprintf(stderr, "gemm_bench: bad --scale-mode %s\n", scale_mode);
        return 2;
    }

    std::mt19937 rng(seed);
    std::vector<int8_t> W((size_t)K * N), A((size_t)M * K);
    if (mode == 0) {
        std::fill(W.begin(), W.end(), (int8_t)1);
        std::fill(A.begin(), A.end(), (int8_t)1);
    } else {
        int lim = (mode == 1) ? 32 : 127;
        std::uniform_int_distribution<int> d(-lim, lim);
        for (auto &x : W) x = (int8_t)d(rng);
        for (auto &x : A) x = (int8_t)d(rng);
    }
    std::vector<int32_t> C((size_t)M * N, -1);

    char err[512] = {0};
    npu_xdna_dev_ctx_t *dev = nullptr;
    if (npu_xdna_dev_ctx_create(xclbin_path, inst_path, "MLIR_AIE", M, K, N,
                                &dev, err, sizeof(err)) != 0 || !dev) {
        fprintf(stderr, "FAIL dev ctx create: %s\n", err);
        return 1;
    }
    npu_xdna_weight_bo_t *w = nullptr;
    if (npu_xdna_weight_bo_create(dev, W.data(), W.size(), K, N, &w, err, sizeof(err)) != 0 || !w) {
        fprintf(stderr, "FAIL weight bo create: %s\n", err);
        npu_xdna_dev_ctx_release(dev);
        return 1;
    }

    npu_xdna_gemm_result_t gr;
    std::memset(&gr, 0, sizeof(gr));

    // 1) Verify before timing: full M*N exact comparison against int64 CPU ref.
    if (verify) {
        if (npu_xdna_dev_ctx_run(dev, w, A.data(), C.data(), M, K, N, &gr) != 0 || !gr.ok) {
            fprintf(stderr, "FAIL verify run: %s\n", gr.message);
            npu_xdna_weight_bo_destroy(w);
            npu_xdna_dev_ctx_release(dev);
            return 1;
        }
        int64_t bad = 0;
        int64_t max_abs_diff = 0;
        const int64_t want_ones = (int64_t)K;
        for (int m = 0; m < M; m++) {
            const int8_t *a_row = A.data() + (size_t)m * K;
            const int32_t *c_row = C.data() + (size_t)m * N;
            for (int n = 0; n < N; n++) {
                int64_t want;
                if (mode == 0) {
                    want = want_ones;
                } else {
                    const int8_t *w_row = W.data() + (size_t)n * K;
                    int64_t acc = 0;
                    for (int k = 0; k < K; k++) acc += (int64_t)a_row[k] * (int64_t)w_row[k];
                    want = acc;
                }
                const int64_t got = (int64_t)c_row[n];
                const int64_t diff = got > want ? got - want : want - got;
                if (diff > max_abs_diff) max_abs_diff = diff;
                if (diff != 0) {
                    if (bad < 4)
                        fprintf(stderr, "verify mismatch at (%d,%d): got %lld want %lld\n",
                                m, n, (long long)got, (long long)want);
                    bad++;
                }
            }
        }
        const int64_t total = (int64_t)M * N;
        if (bad != 0) {
            fprintf(stderr, "FAIL verify: %lld/%lld elements wrong (scale_mode=%s, verify=strict, max_abs_diff=%lld)\n",
                    (long long)bad, (long long)total, scale_mode, (long long)max_abs_diff);
            npu_xdna_weight_bo_destroy(w);
            npu_xdna_dev_ctx_release(dev);
            return 1;
        }
        std::string tile_s = tile[0] ? (std::string(" tile=(") + tile + ")") : std::string();
        printf("verify: ok %lld/%lld exact | verify=strict scale_mode=%s max_abs_diff=0 shape=(%d,%d,%d)%s\n",
               (long long)total, (long long)total, scale_mode, M, K, N, tile_s.c_str());
    }

    // 2) Warmup, then timed runs: kernel-only (gr.npu_ms) + e2e (whole call).
    for (int i = 0; i < warmup; i++) {
        if (npu_xdna_dev_ctx_run(dev, w, A.data(), C.data(), M, K, N, &gr) != 0 || !gr.ok) {
            fprintf(stderr, "FAIL warmup run %d: %s\n", i, gr.message);
            npu_xdna_weight_bo_destroy(w);
            npu_xdna_dev_ctx_release(dev);
            return 1;
        }
    }
    std::vector<double> kern_ms;
    std::vector<double> e2e_ms;
    kern_ms.reserve((size_t)iters);
    e2e_ms.reserve((size_t)iters);
    for (int i = 0; i < iters; i++) {
        const double t0 = now_ms();
        if (npu_xdna_dev_ctx_run(dev, w, A.data(), C.data(), M, K, N, &gr) != 0 || !gr.ok) {
            fprintf(stderr, "FAIL run %d/%d: %s\n", i + 1, iters, gr.message);
            npu_xdna_weight_bo_destroy(w);
            npu_xdna_dev_ctx_release(dev);
            return 1;
        }
        e2e_ms.push_back(now_ms() - t0);
        kern_ms.push_back(gr.npu_ms);
    }
    const stats_t ks = summarize(kern_ms);
    const stats_t es = summarize(e2e_ms);
    const double flops = 2.0 * (double)M * (double)K * (double)N;
    const double w_mib = (double)K * N / (1024.0 * 1024.0);
    printf("kernel-only: iters=%d min=%.4f med=%.4f p90=%.4f max=%.4f mean=%.4f ms | %.2f TOPS(med) | W=%.2f MiB %.2f GiB/s(med)\n",
           iters, ks.min, ks.med, ks.p90, ks.max, ks.mean,
           flops / (ks.med * 1e9),
           w_mib, ((double)K * N / (1024.0 * 1024.0 * 1024.0)) / (ks.med / 1000.0));
    printf("e2e: iters=%d min=%.4f med=%.4f p90=%.4f max=%.4f mean=%.4f ms\n",
           iters, es.min, es.med, es.p90, es.max, es.mean);

    npu_xdna_weight_bo_destroy(w);
    npu_xdna_dev_ctx_release(dev);
    return 0;
}
