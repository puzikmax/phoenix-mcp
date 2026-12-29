#include "qwen3.h"

#include "json.h"
#include "npu_ctx.h"
#include "safetensors.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <immintrin.h>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kNumShapes = 4;
enum ShapeId { SH_QKV = 0, SH_O = 1, SH_GATEUP = 2, SH_DOWN = 3 };

struct ShapeSpec {
  int K;
  int N;
};

// Qwen3-0.6B projections (embedding and reranker share these exact shapes):
// fused QKV, attention output, fused gate+up, FFN down.
const ShapeSpec kShapes[kNumShapes] = {
    {1024, 4096},  // QKV: Q(2048)+K(1024)+V(1024)
    {2048, 1024},  // O: [hidden, q_dim]
    {1024, 6144},  // gate(3072)+up(3072)
    {3072, 1024},  // down
};

constexpr int kTileM = 64, kTileK = 64, kTileN = 32;

constexpr int kNumVariants = 3;
constexpr int kMVariants[kNumVariants] = {64, 256, 512};
constexpr int kNumModes = kNumVariants * kNumShapes;
constexpr int kMaxM = 512;
constexpr int kMaxK = 3072;
constexpr int kMaxN = 6144;
constexpr int kMaxSeqLen = 512;
constexpr int kHiddenDim = 1024;  // Qwen3-0.6B hidden (validated in load_config)
constexpr int kFfnDim = 3072;     // Qwen3-0.6B FFN (validated in load_config)
constexpr int kRerankTrueTokenId = 9693;   // "yes"
constexpr int kRerankFalseTokenId = 2152;  // "no"

// Unified kernel mode table (must match engine/kernels/gemm_i8_unified.py --preset qwen3-embedding-0.6b):
// MODE = variant_index * 4 + shape_index.
constexpr int mode_index(int vi, int shape) { return vi * kNumShapes + shape; }

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

struct LinearW {
  int K = 0, N = 0;
  std::vector<int8_t> q;     // [N, K] row-major int8
  std::vector<float> scale;  // [N] per-output-channel scale
};

struct LayerW {
  LinearW qkv, o, gateup, down;
  NpuWeightHandle npu[kNumShapes];
  std::vector<float> in_norm_w, post_norm_w, q_norm_w, k_norm_w;
};

LinearW& linear_for(LayerW& lw, int shape) {
  switch (shape) {
    case SH_QKV: return lw.qkv;
    case SH_O: return lw.o;
    case SH_GATEUP: return lw.gateup;
    default: return lw.down;
  }
}

// --- host math helpers (fp32, AVX2) ------------------------------------------

inline float hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
}

inline float hmax256_ps(__m256 v) {
  __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}

// Vectorized exp(x) for float lanes (AVX2, ~1e-7 rel. error on the clamped
// range). Used for softmax and SiLU where the argument is bounded well inside
// [-87, 88] after the max subtraction / abs folding below.
inline __m256 exp256_ps(__m256 x) {
  x = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
  const __m256 fx = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f));
  const __m256 z =
      _mm256_round_ps(fx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(z, _mm256_set1_ps(0.693359375f), x);
  r = _mm256_fnmadd_ps(z, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
  p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
  __m256i e = _mm256_cvtps_epi32(z);
  e = _mm256_add_epi32(e, _mm256_set1_epi32(127));
  e = _mm256_slli_epi32(e, 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

void rmsnorm_row_to(const float* x, int dim, const float* w, float eps, float* out) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256 x0 = _mm256_loadu_ps(x + i);
    const __m256 x1 = _mm256_loadu_ps(x + i + 8);
    const __m256 x2 = _mm256_loadu_ps(x + i + 16);
    const __m256 x3 = _mm256_loadu_ps(x + i + 24);
    s0 = _mm256_fmadd_ps(x0, x0, s0);
    s1 = _mm256_fmadd_ps(x1, x1, s1);
    s2 = _mm256_fmadd_ps(x2, x2, s2);
    s3 = _mm256_fmadd_ps(x3, x3, s3);
  }
  float ss = hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
  for (; i < dim; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
  const __m256 vinv = _mm256_set1_ps(inv);
  i = 0;
  for (; i + 8 <= dim; i += 8) {
    const __m256 xv = _mm256_loadu_ps(x + i);
    const __m256 wv = _mm256_loadu_ps(w + i);
    _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(xv, vinv), wv));
  }
  for (; i < dim; ++i) out[i] = x[i] * inv * w[i];
}

void rmsnorm_inplace(float* x, int dim, const float* w, float eps) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 32 <= dim; i += 32) {
    const __m256 x0 = _mm256_loadu_ps(x + i);
    const __m256 x1 = _mm256_loadu_ps(x + i + 8);
    const __m256 x2 = _mm256_loadu_ps(x + i + 16);
    const __m256 x3 = _mm256_loadu_ps(x + i + 24);
    s0 = _mm256_fmadd_ps(x0, x0, s0);
    s1 = _mm256_fmadd_ps(x1, x1, s1);
    s2 = _mm256_fmadd_ps(x2, x2, s2);
    s3 = _mm256_fmadd_ps(x3, x3, s3);
  }
  float ss = hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
  for (; i < dim; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
  const __m256 vinv = _mm256_set1_ps(inv);
  i = 0;
  for (; i + 8 <= dim; i += 8) {
    const __m256 xv = _mm256_loadu_ps(x + i);
    const __m256 wv = _mm256_loadu_ps(w + i);
    _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(xv, vinv), wv));
  }
  for (; i < dim; ++i) x[i] = x[i] * inv * w[i];
}

inline float silu(float x) {
  if (x >= 0.0f) return x / (1.0f + std::exp(-x));
  const float e = std::exp(x);
  return x * e / (1.0f + e);
}

// Symmetric int8 per-row quantization: q = round(x / (amax/127)), scale = amax/127.
void quantize_row_with_amax(const float* row, int K, float amax, int8_t* out, float& scale) {
  scale = amax / 127.0f;
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  const __m256 vinv = _mm256_set1_ps(inv);
  const __m256 vlo = _mm256_set1_ps(-127.0f);
  const __m256 vhi = _mm256_set1_ps(127.0f);
  int i = 0;
  for (; i + 32 <= K; i += 32) {
    auto cvt8 = [&](int off) {
      __m256 x = _mm256_mul_ps(_mm256_loadu_ps(row + i + off), vinv);
      x = _mm256_min_ps(vhi, _mm256_max_ps(vlo, x));
      return _mm256_cvtps_epi32(x);
    };
    __m256i p01 = _mm256_packs_epi32(cvt8(0), cvt8(8));
    p01 = _mm256_permute4x64_epi64(p01, 0xD8);
    __m256i p23 = _mm256_packs_epi32(cvt8(16), cvt8(24));
    p23 = _mm256_permute4x64_epi64(p23, 0xD8);
    __m256i bytes = _mm256_packs_epi16(p01, p23);
    bytes = _mm256_permute4x64_epi64(bytes, 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), bytes);
  }
  for (; i < K; ++i) {
    long v = std::lrintf(row[i] * inv);
    if (v > 127) v = 127;
    else if (v < -127) v = -127;
    out[i] = static_cast<int8_t>(v);
  }
}

void quantize_row(const float* row, int K, int8_t* out, float& scale) {
  const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  __m256 vmax = _mm256_setzero_ps();
  int k = 0;
  for (; k + 8 <= K; k += 8) {
    const __m256 v = _mm256_and_ps(_mm256_loadu_ps(row + k), absmask);
    vmax = _mm256_max_ps(vmax, v);
  }
  float amax = hmax256_ps(vmax);
  for (; k < K; ++k) {
    const float a = std::fabs(row[k]);
    if (a > amax) amax = a;
  }
  quantize_row_with_amax(row, K, amax, out, scale);
}

// out[i] = (float)acc[i] * sa * sc[i]
inline void dequant_to(const int32_t* acc, float sa, const float* sc, int n, float* out) {
  const __m256 vsa = _mm256_set1_ps(sa);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 v = _mm256_cvtepi32_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i)));
    v = _mm256_mul_ps(_mm256_mul_ps(v, vsa), _mm256_loadu_ps(sc + i));
    _mm256_storeu_ps(out + i, v);
  }
  for (; i < n; ++i) out[i] = static_cast<float>(acc[i]) * sa * sc[i];
}

// out[i] += (float)acc[i] * sa * sc[i]
inline void dequant_residual_add(const int32_t* acc, float sa, const float* sc, int n,
                                 float* out) {
  const __m256 vsa = _mm256_set1_ps(sa);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 v = _mm256_cvtepi32_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i)));
    v = _mm256_mul_ps(_mm256_mul_ps(v, vsa), _mm256_loadu_ps(sc + i));
    v = _mm256_add_ps(_mm256_loadu_ps(out + i), v);
    _mm256_storeu_ps(out + i, v);
  }
  for (; i < n; ++i) out[i] += static_cast<float>(acc[i]) * sa * sc[i];
}

// RMSNorm of one hidden row followed by int8 per-row quantization.
void rmsnorm_quant_row(const float* x, int dim, const float* w, float eps, int8_t* out,
                       float& scale) {
  alignas(32) float tmp[kHiddenDim];
  rmsnorm_row_to(x, dim, w, eps, tmp);
  quantize_row(tmp, dim, out, scale);
}

// Gate/up dequant + SwiGLU + int8 quantization for one token row.
void swiglu_quant_row(const int32_t* acc, float sa, const float* sc, int F, int8_t* out,
                      float& scale) {
  alignas(32) float row[kFfnDim];
  const __m256 vsa = _mm256_set1_ps(sa);
  const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 zero = _mm256_setzero_ps();
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 vmax = zero;
  int n = 0;
  for (; n + 8 <= F; n += 8) {
    __m256 g = _mm256_cvtepi32_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + n)));
    g = _mm256_mul_ps(_mm256_mul_ps(g, vsa), _mm256_loadu_ps(sc + n));
    __m256 u = _mm256_cvtepi32_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + F + n)));
    u = _mm256_mul_ps(_mm256_mul_ps(u, vsa), _mm256_loadu_ps(sc + F + n));
    // Stable SiLU: g >= 0 ? g/(1+exp(-g)) : g*exp(g)/(1+exp(g)).
    const __m256 absg = _mm256_and_ps(g, absmask);
    const __m256 e = exp256_ps(_mm256_sub_ps(zero, absg));
    const __m256 denom = _mm256_add_ps(one, e);
    const __m256 ge0 = _mm256_cmp_ps(g, zero, _CMP_GE_OQ);
    const __m256 numer = _mm256_blendv_ps(_mm256_mul_ps(g, e), g, ge0);
    const __m256 y = _mm256_mul_ps(_mm256_div_ps(numer, denom), u);
    _mm256_store_ps(row + n, y);
    vmax = _mm256_max_ps(vmax, _mm256_and_ps(y, absmask));
  }
  float amax = hmax256_ps(vmax);
  for (; n < F; ++n) {
    const float gate = static_cast<float>(acc[n]) * sa * sc[n];
    const float up = static_cast<float>(acc[F + n]) * sa * sc[F + n];
    const float y = silu(gate) * up;
    row[n] = y;
    const float a = std::fabs(y);
    if (a > amax) amax = a;
  }
  quantize_row_with_amax(row, F, amax, out, scale);
}

// Decodes a BF16/F32 tensor row-major into fp32 `tmp`, then quantizes per row.
void quantize_rows(const void* src, const std::string& dtype, int rows, int cols, int8_t* out,
                   float* scale) {
  std::vector<float> tmp;
  if (dtype == "F32") {
    const float* p = static_cast<const float*>(src);
    for (int r = 0; r < rows; ++r)
      quantize_row(p + static_cast<size_t>(r) * cols, cols,
                   out + static_cast<size_t>(r) * cols, scale[r]);
    return;
  }
  tmp.resize(static_cast<size_t>(cols));
  const uint16_t* p = static_cast<const uint16_t*>(src);
  for (int r = 0; r < rows; ++r) {
    const uint16_t* row = p + static_cast<size_t>(r) * cols;
    for (int k = 0; k < cols; ++k) tmp[static_cast<size_t>(k)] = bf16_to_f32(row[k]);
    quantize_row(tmp.data(), cols, out + static_cast<size_t>(r) * cols, scale[r]);
  }
}

// --- host thread pool --------------------------------------------------------

class ThreadPool {
 public:
  explicit ThreadPool(int nthreads) : total_(std::max(1, nthreads)) {
    for (int i = 0; i < total_ - 1; ++i) {
      workers_.emplace_back([this] { worker_loop(); });
    }
  }

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int threads() const { return total_; }

  void parallel_for(int ntasks, const std::function<void(int)>& fn) {
    if (ntasks <= 0) return;
    if (total_ <= 1 || ntasks == 1) {
      for (int i = 0; i < ntasks; ++i) fn(i);
      return;
    }
    std::lock_guard<std::mutex> run_lk(run_mu_);
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_ = &fn;
      ntasks_ = ntasks;
      next_.store(0, std::memory_order_relaxed);
      done_ = 0;
      active_workers_ = static_cast<int>(workers_.size());
      ++gen_;
    }
    cv_.notify_all();
    for (;;) {
      const int idx = next_.fetch_add(1, std::memory_order_relaxed);
      if (idx >= ntasks) break;
      fn(idx);
    }
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return done_ == active_workers_; });
    job_ = nullptr;
  }

 private:
  void worker_loop() {
    long long seen = 0;
    for (;;) {
      const std::function<void(int)>* fn = nullptr;
      int ntasks = 0;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
        fn = job_;
        ntasks = ntasks_;
      }
      if (fn) {
        for (;;) {
          const int idx = next_.fetch_add(1, std::memory_order_relaxed);
          if (idx >= ntasks) break;
          (*fn)(idx);
        }
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        ++done_;
      }
      done_cv_.notify_one();
    }
  }

  int total_ = 1;
  std::vector<std::thread> workers_;
  std::mutex run_mu_, mu_;
  std::condition_variable cv_, done_cv_;
  const std::function<void(int)>* job_ = nullptr;
  int ntasks_ = 0;
  int done_ = 0;
  int active_workers_ = 0;
  long long gen_ = 0;
  std::atomic<int> next_{0};
  bool stop_ = false;
};

ThreadPool& thread_pool() {
  static ThreadPool pool([] {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    int n = static_cast<int>(std::min<unsigned>(hw, 16));
    if (const char* e = std::getenv("NPU_RAG_THREADS")) {
      const int v = std::atoi(e);
      if (v >= 1 && v <= 64) n = v;
    }
    return n;
  }());
  return pool;
}

// --- AVX2 attention helpers (head_dim = 128) ---------------------------------

inline float dot128(const float* a, const float* b) {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps();
  __m256 s3 = _mm256_setzero_ps();
  for (int d = 0; d < 128; d += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 16), _mm256_loadu_ps(b + d + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 24), _mm256_loadu_ps(b + d + 24), s3);
  }
  __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  return hsum256_ps(s);
}

// Four dot products of one K row against four query rows (head_dim=128),
// reusing each loaded K chunk across the four queries.
inline void dot4_qk(const float* k, const float* q0, const float* q1, const float* q2,
                    const float* q3, float out[4]) {
  __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
  __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
  for (int d = 0; d < 128; d += 16) {
    const __m256 k0 = _mm256_loadu_ps(k + d);
    const __m256 k1 = _mm256_loadu_ps(k + d + 8);
    a0 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(q0 + d), a0);
    b0 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(q0 + d + 8), b0);
    a1 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(q1 + d), a1);
    b1 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(q1 + d + 8), b1);
    a2 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(q2 + d), a2);
    b2 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(q2 + d + 8), b2);
    a3 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(q3 + d), a3);
    b3 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(q3 + d + 8), b3);
  }
  out[0] = hsum256_ps(_mm256_add_ps(a0, b0));
  out[1] = hsum256_ps(_mm256_add_ps(a1, b1));
  out[2] = hsum256_ps(_mm256_add_ps(a2, b2));
  out[3] = hsum256_ps(_mm256_add_ps(a3, b3));
}

// Eight dot products: four queries against two key rows (head_dim=128).
// Loads 4 query + 2 key vectors per 8 FMAs (vs 8+2 per 8 FMAs in dot4_qk).
inline void dot4x2_qk(const float* k0, const float* k1, const float* q0, const float* q1,
                      const float* q2, const float* q3, float out0[4], float out1[4]) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
  __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
  for (int d = 0; d < 128; d += 8) {
    const __m256 vk0 = _mm256_loadu_ps(k0 + d);
    const __m256 vk1 = _mm256_loadu_ps(k1 + d);
    const __m256 vq0 = _mm256_loadu_ps(q0 + d);
    const __m256 vq1 = _mm256_loadu_ps(q1 + d);
    const __m256 vq2 = _mm256_loadu_ps(q2 + d);
    const __m256 vq3 = _mm256_loadu_ps(q3 + d);
    a0 = _mm256_fmadd_ps(vk0, vq0, a0);
    a1 = _mm256_fmadd_ps(vk0, vq1, a1);
    a2 = _mm256_fmadd_ps(vk0, vq2, a2);
    a3 = _mm256_fmadd_ps(vk0, vq3, a3);
    b0 = _mm256_fmadd_ps(vk1, vq0, b0);
    b1 = _mm256_fmadd_ps(vk1, vq1, b1);
    b2 = _mm256_fmadd_ps(vk1, vq2, b2);
    b3 = _mm256_fmadd_ps(vk1, vq3, b3);
  }
  out0[0] = hsum256_ps(a0);
  out0[1] = hsum256_ps(a1);
  out0[2] = hsum256_ps(a2);
  out0[3] = hsum256_ps(a3);
  out1[0] = hsum256_ps(b0);
  out1[1] = hsum256_ps(b1);
  out1[2] = hsum256_ps(b2);
  out1[3] = hsum256_ps(b3);
}

void apply_rope_head(float* v, int head_dim, const float* cos_t, const float* sin_t) {
  const int half = head_dim / 2;
  for (int i = 0; i < half; ++i) {
    const float a = v[i];
    const float b = v[i + half];
    const float c = cos_t[i];
    const float s = sin_t[i];
    v[i] = a * c - b * s;
    v[i + half] = b * c + a * s;
  }
}

// Weighted sum of V rows for a block of 4 query rows. Key rows are streamed
// once per block and reused across all four query rows (dummy rows have zero
// weights and their outputs are not stored).
inline void weighted_sum4(const float* v, const float* const w[4], int nkeys, float* out,
                          int out_stride, int i0, int nq) {
  for (int d0 = 0; d0 < 128; d0 += 16) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    const float* w0 = w[0];
    const float* w1 = w[1];
    const float* w2 = w[2];
    const float* w3 = w[3];
    for (int j = 0; j < nkeys; ++j) {
      const float* vj = v + static_cast<size_t>(j) * 128 + d0;
      const __m256 v0 = _mm256_loadu_ps(vj);
      const __m256 v1 = _mm256_loadu_ps(vj + 8);
      __m256 p = _mm256_set1_ps(w0[j]);
      a00 = _mm256_fmadd_ps(p, v0, a00);
      a01 = _mm256_fmadd_ps(p, v1, a01);
      p = _mm256_set1_ps(w1[j]);
      a10 = _mm256_fmadd_ps(p, v0, a10);
      a11 = _mm256_fmadd_ps(p, v1, a11);
      p = _mm256_set1_ps(w2[j]);
      a20 = _mm256_fmadd_ps(p, v0, a20);
      a21 = _mm256_fmadd_ps(p, v1, a21);
      p = _mm256_set1_ps(w3[j]);
      a30 = _mm256_fmadd_ps(p, v0, a30);
      a31 = _mm256_fmadd_ps(p, v1, a31);
    }
    float* o0 = out + static_cast<size_t>(i0) * out_stride + d0;
    _mm256_storeu_ps(o0, a00);
    _mm256_storeu_ps(o0 + 8, a01);
    if (nq > 1) {
      float* o1 = o0 + out_stride;
      _mm256_storeu_ps(o1, a10);
      _mm256_storeu_ps(o1 + 8, a11);
    }
    if (nq > 2) {
      float* o2 = o0 + 2 * out_stride;
      _mm256_storeu_ps(o2, a20);
      _mm256_storeu_ps(o2 + 8, a21);
    }
    if (nq > 3) {
      float* o3 = o0 + 3 * out_stride;
      _mm256_storeu_ps(o3, a30);
      _mm256_storeu_ps(o3 + 8, a31);
    }
  }
}

// Causal self-attention for ONE query head of one sequence. Q/K/V are
// head-major contiguous slices [L, 128]; RoPE has already been applied to Q/K.
// Processes query rows in blocks of 4: K/V rows are shared across the block,
// then softmax + V weighted sum run in cache-friendly tiles.
void attention_head(const float* q, const float* k, const float* v, float* out, int L,
                    int out_stride) {
  const float scale = 1.0f / std::sqrt(128.0f);
  alignas(32) float scores[4 * kMaxSeqLen];
  float* srow[4] = {scores, scores + kMaxSeqLen, scores + 2 * kMaxSeqLen,
                    scores + 3 * kMaxSeqLen};
  for (int i0 = 0; i0 < L; i0 += 4) {
    const int nq = std::min(4, L - i0);
    const int max_i = i0 + nq - 1;
    const int nkeys = max_i + 1;
    const float* qrows[4];
    for (int a = 0; a < 4; ++a) {
      const int qi = std::min(i0 + a, L - 1);
      qrows[a] = q + static_cast<size_t>(qi) * 128;
    }
    int j = 0;
    for (; j + 1 < nkeys; j += 2) {
      const float* k0 = k + static_cast<size_t>(j) * 128;
      const float* k1 = k0 + 128;
      float d0[4], d1[4];
      dot4x2_qk(k0, k1, qrows[0], qrows[1], qrows[2], qrows[3], d0, d1);
      for (int a = 0; a < 4; ++a) {
        srow[a][j] = d0[a] * scale;
        srow[a][j + 1] = d1[a] * scale;
      }
    }
    if (j < nkeys) {
      const float* kj = k + static_cast<size_t>(j) * 128;
      float dots[4];
      dot4_qk(kj, qrows[0], qrows[1], qrows[2], qrows[3], dots);
      for (int a = 0; a < 4; ++a) srow[a][j] = dots[a] * scale;
    }
    for (int a = 0; a < 4; ++a) {
      float* sr = srow[a];
      if (a >= nq) {
        std::memset(sr, 0, static_cast<size_t>(nkeys) * sizeof(float));
        continue;
      }
      const int len = i0 + a + 1;  // causal keys 0..qi
      __m256 vmax = _mm256_set1_ps(-1e30f);
      int kk = 0;
      for (; kk + 8 <= len; kk += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(sr + kk));
      }
      float mx = hmax256_ps(vmax);
      for (; kk < len; ++kk) {
        if (sr[kk] > mx) mx = sr[kk];
      }
      const __m256 vmx = _mm256_set1_ps(mx);
      __m256 vsum = _mm256_setzero_ps();
      kk = 0;
      for (; kk + 8 <= len; kk += 8) {
        const __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(sr + kk), vmx));
        _mm256_storeu_ps(sr + kk, e);
        vsum = _mm256_add_ps(vsum, e);
      }
      float sum = hsum256_ps(vsum);
      for (; kk < len; ++kk) {
        const float e = std::exp(sr[kk] - mx);
        sr[kk] = e;
        sum += e;
      }
      const float inv = 1.0f / sum;
      const __m256 vinv = _mm256_set1_ps(inv);
      kk = 0;
      for (; kk + 8 <= len; kk += 8) {
        _mm256_storeu_ps(sr + kk, _mm256_mul_ps(_mm256_loadu_ps(sr + kk), vinv));
      }
      for (; kk < len; ++kk) sr[kk] *= inv;
      for (; kk < nkeys; ++kk) sr[kk] = 0.0f;
    }
    const float* wptr[4] = {srow[0], srow[1], srow[2], srow[3]};
    weighted_sum4(v, wptr, nkeys, out, out_stride, i0, nq);
  }
}

// --- safetensors helpers -----------------------------------------------------

const st::TensorInfo* tensor_checked(const st::File& f, const std::string& name,
                                     std::initializer_list<int64_t> dims, std::string& err) {
  const st::TensorInfo* t = f.find(name);
  if (!t) {
    err = "missing tensor: " + name;
    return nullptr;
  }
  if (t->dtype != "BF16" && t->dtype != "F32") {
    err = "tensor " + name + ": unsupported dtype " + t->dtype;
    return nullptr;
  }
  if (t->shape.size() != dims.size()) {
    err = "tensor " + name + ": rank mismatch";
    return nullptr;
  }
  size_t i = 0;
  for (int64_t d : dims) {
    if (t->shape[i++] != d) {
      err = "tensor " + name + ": shape mismatch";
      return nullptr;
    }
  }
  if (!f.data(*t)) {
    err = "tensor " + name + ": data out of range";
    return nullptr;
  }
  return t;
}

bool read_f32_vec(const st::File& f, const std::string& name, int n, std::vector<float>& dst,
                  std::string& err) {
  const st::TensorInfo* t = tensor_checked(f, name, {n}, err);
  if (!t) return false;
  dst.resize(static_cast<size_t>(n));
  const void* p = f.data(*t);
  if (t->dtype == "F32") {
    std::memcpy(dst.data(), p, static_cast<size_t>(n) * sizeof(float));
  } else {
    const uint16_t* u = static_cast<const uint16_t*>(p);
    for (int i = 0; i < n; ++i) dst[static_cast<size_t>(i)] = bf16_to_f32(u[i]);
  }
  return true;
}

bool quantize_tensor_into(const st::File& f, const std::string& name, int rows, int cols,
                          int8_t* out, float* scale, std::string& err) {
  const st::TensorInfo* t = tensor_checked(f, name, {rows, cols}, err);
  if (!t) return false;
  quantize_rows(f.data(*t), t->dtype, rows, cols, out, scale);
  return true;
}

}  // namespace

std::unique_ptr<NpuUnifiedCtx> create_qwen3_npu_ctx(const std::string& kernels_dir,
                                                    std::string& err) {
  const std::string xcl = kernels_dir + "/gemm_i8_q3u_" + std::to_string(kTileM) + "x" +
                          std::to_string(kTileK) + "x" + std::to_string(kTileN) + ".xclbin";
  std::vector<std::string> instrs;
  instrs.reserve(kNumModes);
  for (int mode = 0; mode < kNumModes; ++mode) {
    char name[64];
    std::snprintf(name, sizeof(name), "/gemm_i8_q3u_m%02d.bin", mode);
    instrs.push_back(kernels_dir + name);
  }
  int max_k = 0, max_n = 0;
  for (int s = 0; s < kNumShapes; ++s) {
    max_k = std::max(max_k, kShapes[s].K);
    max_n = std::max(max_n, kShapes[s].N);
  }
  auto ctx = std::make_unique<NpuUnifiedCtx>();
  if (!ctx->create(xcl, instrs, kMaxM, max_k, max_n, err)) return nullptr;
  return ctx;
}

// Shared implementation of the Qwen3 decoder (embedding and reranker differ in
// checkpoint tensor prefix, final head and scoring output only).
struct Qwen3Core {
  Qwen3Config cfg;
  st::File st;
  std::string model_dir, kernels_dir, tensor_pfx;
  bool rerank_task = false;

  // Host weights.
  const void* embed_data = nullptr;  // [vocab, H] BF16/F32 inside mapping
  std::string embed_dtype;
  std::vector<float> head_yes, head_no;  // reranker scoring rows (fp32)
  std::vector<float> final_norm_w;
  std::vector<LayerW> layers;

  std::unique_ptr<NpuUnifiedCtx> owned_npu;
  NpuUnifiedCtx* npu = nullptr;
  int model_weight_bos = 0;
  size_t model_weight_bytes = 0;
  bool loaded = false;
  double init_ms = 0.0;

  // Precomputed RoPE tables: [max_pos, head_dim/2].
  std::vector<float> rope_cos, rope_sin;

  // Reusable scratch buffers (sized for the largest M variant). Q/K/V use a
  // head-major layout [head][kMaxM][head_dim] for contiguous attention streams.
  std::vector<float> X, Q, K, V, ctx, row, a_scale;
  std::vector<int8_t> a_i8;
  double npu_acc_ms = 0.0;
  // Optional stage profiler (NPU_RAG_PROFILE=1): host time per stage.
  double prof_ms[12] = {0};  // embed, pre, deq, attn, o+post, swiglu, down, final

  bool load_config(std::string& err);
  bool load_host(std::string& err);
  bool create_npu(const std::string& kdir, NpuUnifiedCtx* shared_ctx, std::string& err);
  void destroy_npu();
  bool process_group(const std::vector<std::vector<int32_t>>& seqs, size_t i0, size_t i1, int vi,
                     EmbedResult* embed_out, RerankResult* rerank_out, std::string& err);
};

struct Qwen3Model::Impl : Qwen3Core {};
struct Qwen3RerankerModel::Impl : Qwen3Core {};

bool Qwen3Core::load_config(std::string& err) {
  std::ifstream f(model_dir + "/config.json", std::ios::binary);
  if (!f) {
    err = "cannot open " + model_dir + "/config.json";
    return false;
  }
  std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  json::Value j;
  std::string jerr;
  if (!json::parse(text, j, jerr) || !j.is_object()) {
    err = "bad config.json: " + jerr;
    return false;
  }
  auto geti = [&](const char* key, int& out) -> bool {
    const json::Value* v = j.find(key);
    if (!v || !v->is_number()) {
      err = std::string("config.json: missing or bad ") + key;
      return false;
    }
    out = static_cast<int>(v->num);
    return true;
  };
  if (!geti("vocab_size", cfg.vocab) || !geti("hidden_size", cfg.hidden) ||
      !geti("num_hidden_layers", cfg.layers) || !geti("num_attention_heads", cfg.heads) ||
      !geti("num_key_value_heads", cfg.kv_heads) || !geti("head_dim", cfg.head_dim) ||
      !geti("intermediate_size", cfg.ffn)) {
    return false;
  }
  const json::Value* eps = j.find("rms_norm_eps");
  if (eps && eps->is_number()) cfg.rms_eps = static_cast<float>(eps->num);
  const json::Value* theta = j.find("rope_theta");
  if (theta && theta->is_number()) cfg.rope_theta = static_cast<float>(theta->num);
  const json::Value* act = j.find("hidden_act");
  if (act && act->is_string() && act->str != "silu") {
    err = "unsupported hidden_act: " + act->str;
    return false;
  }
  const json::Value* attn_bias = j.find("attention_bias");
  if (attn_bias && attn_bias->is_bool() && attn_bias->b) {
    err = "attention_bias=true is not supported";
    return false;
  }
  const json::Value* rope_scaling = j.find("rope_scaling");
  if (rope_scaling && !rope_scaling->is_null()) {
    err = "rope_scaling is not supported";
    return false;
  }
  cfg.max_pos = kMaxSeqLen;
  const int q_dim = cfg.heads * cfg.head_dim;
  const int kv_dim = cfg.kv_heads * cfg.head_dim;
  if (cfg.heads % cfg.kv_heads != 0 || cfg.hidden != kShapes[SH_QKV].K ||
      q_dim + 2 * kv_dim != kShapes[SH_QKV].N ||
      q_dim != kShapes[SH_O].K || cfg.hidden != kShapes[SH_O].N ||
      cfg.hidden != kShapes[SH_GATEUP].K || 2 * cfg.ffn != kShapes[SH_GATEUP].N ||
      cfg.ffn != kShapes[SH_DOWN].K || cfg.hidden != kShapes[SH_DOWN].N ||
      cfg.head_dim != 128) {
    err = "model config does not match the compiled Qwen3-0.6B kernel shapes";
    return false;
  }
  return true;
}

bool Qwen3Core::load_host(std::string& err) {
  const int H = cfg.hidden, F = cfg.ffn, D = cfg.head_dim;
  const int q_dim = cfg.heads * D, kv_dim = cfg.kv_heads * D;
  if (!st.open(model_dir + "/model.safetensors", err)) return false;

  // Embedding checkpoints use bare keys ("layers.0..."), while the reranker
  // wraps the decoder under "model." ("model.layers.0...").
  tensor_pfx = st.find("model.embed_tokens.weight") ? "model." : "";
  if (!rerank_task && tensor_pfx == "model.") {
    err = "expected an embedding checkpoint; got a model.* (reranker?) checkpoint in " +
          model_dir;
    return false;
  }

  const st::TensorInfo* te =
      tensor_checked(st, tensor_pfx + "embed_tokens.weight", {cfg.vocab, H}, err);
  if (!te) return false;
  embed_data = st.data(*te);
  embed_dtype = te->dtype;

  if (rerank_task) {
    if (cfg.vocab <= kRerankTrueTokenId || cfg.vocab <= kRerankFalseTokenId) {
      err = "reranker vocab too small for yes/no token ids";
      return false;
    }
    auto read_embed_row = [&](int row, std::vector<float>& dst) {
      dst.resize(static_cast<size_t>(H));
      if (embed_dtype == "F32") {
        const float* src = static_cast<const float*>(embed_data) + static_cast<size_t>(row) * H;
        std::memcpy(dst.data(), src, static_cast<size_t>(H) * sizeof(float));
      } else {
        const uint16_t* src =
            static_cast<const uint16_t*>(embed_data) + static_cast<size_t>(row) * H;
        for (int h = 0; h < H; ++h) dst[static_cast<size_t>(h)] = bf16_to_f32(src[h]);
      }
    };
    read_embed_row(kRerankTrueTokenId, head_yes);
    read_embed_row(kRerankFalseTokenId, head_no);
  }

  if (!read_f32_vec(st, tensor_pfx + "norm.weight", H, final_norm_w, err)) return false;

  layers.resize(static_cast<size_t>(cfg.layers));
  for (int l = 0; l < cfg.layers; ++l) {
    LayerW& lw = layers[static_cast<size_t>(l)];
    const std::string p = tensor_pfx + "layers." + std::to_string(l) + ".";
    const std::string ap = p + "self_attn.";
    const std::string mp = p + "mlp.";

    // Fused QKV: rows [0,q_dim)=Q, [q_dim,q_dim+kv_dim)=K, [..)=V.
    {
      lw.qkv.K = H;
      lw.qkv.N = q_dim + 2 * kv_dim;
      lw.qkv.q.resize(static_cast<size_t>(lw.qkv.N) * H);
      lw.qkv.scale.resize(static_cast<size_t>(lw.qkv.N));
      int row = 0;
      if (!quantize_tensor_into(st, ap + "q_proj.weight", q_dim, H,
                                lw.qkv.q.data() + static_cast<size_t>(row) * H,
                                lw.qkv.scale.data() + row, err))
        return false;
      row += q_dim;
      if (!quantize_tensor_into(st, ap + "k_proj.weight", kv_dim, H,
                                lw.qkv.q.data() + static_cast<size_t>(row) * H,
                                lw.qkv.scale.data() + row, err))
        return false;
      row += kv_dim;
      if (!quantize_tensor_into(st, ap + "v_proj.weight", kv_dim, H,
                                lw.qkv.q.data() + static_cast<size_t>(row) * H,
                                lw.qkv.scale.data() + row, err))
        return false;
    }

    // Attention output projection: [hidden, q_dim].
    {
      lw.o.K = q_dim;
      lw.o.N = H;
      lw.o.q.resize(static_cast<size_t>(H) * q_dim);
      lw.o.scale.resize(static_cast<size_t>(H));
      if (!quantize_tensor_into(st, ap + "o_proj.weight", H, q_dim, lw.o.q.data(),
                                lw.o.scale.data(), err))
        return false;
    }

    // Fused gate+up: rows [0,F)=gate, [F,2F)=up.
    {
      lw.gateup.K = H;
      lw.gateup.N = 2 * F;
      lw.gateup.q.resize(static_cast<size_t>(2 * F) * H);
      lw.gateup.scale.resize(static_cast<size_t>(2 * F));
      if (!quantize_tensor_into(st, mp + "gate_proj.weight", F, H, lw.gateup.q.data(),
                                lw.gateup.scale.data(), err))
        return false;
      if (!quantize_tensor_into(st, mp + "up_proj.weight", F, H,
                                lw.gateup.q.data() + static_cast<size_t>(F) * H,
                                lw.gateup.scale.data() + F, err))
        return false;
    }

    // FFN down: [hidden, F].
    {
      lw.down.K = F;
      lw.down.N = H;
      lw.down.q.resize(static_cast<size_t>(H) * F);
      lw.down.scale.resize(static_cast<size_t>(H));
      if (!quantize_tensor_into(st, mp + "down_proj.weight", H, F, lw.down.q.data(),
                                lw.down.scale.data(), err))
        return false;
    }

    if (!read_f32_vec(st, p + "input_layernorm.weight", H, lw.in_norm_w, err)) return false;
    if (!read_f32_vec(st, p + "post_attention_layernorm.weight", H, lw.post_norm_w, err))
      return false;
    if (!read_f32_vec(st, ap + "q_norm.weight", D, lw.q_norm_w, err)) return false;
    if (!read_f32_vec(st, ap + "k_norm.weight", D, lw.k_norm_w, err)) return false;
  }

  // Precompute RoPE cos/sin tables (theta=1e6, rotate-half).
  const int half = D / 2;
  rope_cos.resize(static_cast<size_t>(cfg.max_pos) * half);
  rope_sin.resize(static_cast<size_t>(cfg.max_pos) * half);
  std::vector<float> inv_freq(static_cast<size_t>(half));
  for (int i = 0; i < half; ++i) {
    const double exponent = static_cast<double>(2 * i) / static_cast<double>(D);
    inv_freq[static_cast<size_t>(i)] =
        static_cast<float>(1.0 / std::pow(static_cast<double>(cfg.rope_theta), exponent));
  }
  for (int pos = 0; pos < cfg.max_pos; ++pos) {
    for (int i = 0; i < half; ++i) {
      const float angle = static_cast<float>(pos) * inv_freq[static_cast<size_t>(i)];
      rope_cos[static_cast<size_t>(pos) * half + i] = std::cos(angle);
      rope_sin[static_cast<size_t>(pos) * half + i] = std::sin(angle);
    }
  }
  return true;
}

bool Qwen3Core::create_npu(const std::string& kdir, NpuUnifiedCtx* shared_ctx,
                           std::string& err) {
  kernels_dir = kdir;
  if (shared_ctx) {
    if (!shared_ctx->ready()) {
      err = "shared NPU context is not ready";
      return false;
    }
    npu = shared_ctx;
  } else {
    owned_npu = create_qwen3_npu_ctx(kdir, err);
    if (!owned_npu) return false;
    npu = owned_npu.get();
  }
  model_weight_bos = 0;
  model_weight_bytes = 0;
  for (size_t l = 0; l < layers.size(); ++l) {
    LayerW& lw = layers[l];
    for (int s = 0; s < kNumShapes; ++s) {
      const ShapeSpec& sp = kShapes[s];
      LinearW& w = linear_for(lw, s);
      if (w.K != sp.K || w.N != sp.N) {
        err = "internal weight shape mismatch (shape " + std::to_string(s) + ")";
        return false;
      }
      if (!npu->add_weight(w.q.data(), w.q.size(), sp.K, sp.N, lw.npu[s], err)) {
        err = "weight upload layer " + std::to_string(l) + " shape " + std::to_string(s) +
              ": " + err;
        return false;
      }
      ++model_weight_bos;
      model_weight_bytes += w.q.size();
    }
  }
  // Linear weights now live in NPU BOs; drop host copies (~440 MiB per model).
  for (LayerW& lw : layers) {
    for (LinearW* w : {&lw.qkv, &lw.o, &lw.gateup, &lw.down}) {
      w->q.clear();
      w->q.shrink_to_fit();
    }
  }

  // Preallocate reusable scratch buffers.
  const int H = cfg.hidden, F = cfg.ffn, D = cfg.head_dim;
  const int q_dim = cfg.heads * D;
  const int kv_dim = cfg.kv_heads * D;
  X.resize(static_cast<size_t>(kMaxM) * H);
  Q.resize(static_cast<size_t>(cfg.heads) * kMaxM * D);
  K.resize(static_cast<size_t>(cfg.kv_heads) * kMaxM * D);
  V.resize(static_cast<size_t>(cfg.kv_heads) * kMaxM * D);
  ctx.resize(static_cast<size_t>(kMaxM) * q_dim);
  row.resize(static_cast<size_t>(std::max(H, F)));
  a_scale.resize(static_cast<size_t>(kMaxM));
  a_i8.resize(static_cast<size_t>(kMaxM) * kMaxK);
  return true;
}

void Qwen3Core::destroy_npu() {
  owned_npu.reset();
  npu = nullptr;
}

bool Qwen3Core::process_group(const std::vector<std::vector<int32_t>>& seqs, size_t i0,
                              size_t i1, int vi, EmbedResult* embed_out, RerankResult* rerank_out,
                              std::string& err) {
  const int B = static_cast<int>(i1 - i0);
  const int H = cfg.hidden, F = cfg.ffn, D = cfg.head_dim;
  const int q_dim = cfg.heads * D, kv_dim = cfg.kv_heads * D;
  const int M = kMVariants[vi];
  std::vector<int> offsets(static_cast<size_t>(B)), lengths(static_cast<size_t>(B));
  int R = 0;
  for (int b = 0; b < B; ++b) {
    const int L = static_cast<int>(seqs[i0 + static_cast<size_t>(b)].size());
    offsets[static_cast<size_t>(b)] = R;
    lengths[static_cast<size_t>(b)] = L;
    R += L;
  }
  if (R > kMaxM) {
    err = "internal error: group token count exceeds M variant";
    return false;
  }
  const int NL = static_cast<int>(layers.size());
  double tp = now_ms();

  // Embedding lookup (no initial norm in Qwen3).
  for (int b = 0; b < B; ++b) {
    const auto& ids = seqs[i0 + static_cast<size_t>(b)];
    const int off = offsets[static_cast<size_t>(b)];
    const int L = lengths[static_cast<size_t>(b)];
    for (int t = 0; t < L; ++t) {
      const int id = ids[static_cast<size_t>(t)];
      float* xr = X.data() + static_cast<size_t>(off + t) * H;
      if (embed_dtype == "F32") {
        const float* src = static_cast<const float*>(embed_data) + static_cast<size_t>(id) * H;
        std::memcpy(xr, src, static_cast<size_t>(H) * sizeof(float));
      } else {
        const uint16_t* src =
            static_cast<const uint16_t*>(embed_data) + static_cast<size_t>(id) * H;
        for (int h = 0; h < H; ++h) xr[h] = bf16_to_f32(src[h]);
      }
    }
  }
  prof_ms[0] += now_ms() - tp;

  int row_pos[kMaxM];
  for (int b = 0; b < B; ++b) {
    const int off = offsets[static_cast<size_t>(b)];
    const int L = lengths[static_cast<size_t>(b)];
    for (int t = 0; t < L; ++t) row_pos[off + t] = t;
  }
  const bool rows_parallel = R >= 48;
  auto run_rows = [&](const std::function<void(int)>& fn) {
    if (rows_parallel) {
      thread_pool().parallel_for(R, fn);
    } else {
      for (int r = 0; r < R; ++r) fn(r);
    }
  };

  const int32_t* cur_c = nullptr;
  auto gemm = [&](int shape, int layer, int Kdim, int Ndim) -> bool {
    double npu_ms = 0.0;
    const int mode = mode_index(vi, shape);
    if (!npu->run_view(mode, layers[static_cast<size_t>(layer)].npu[shape], a_i8.data(),
                       &cur_c, M, Kdim, Ndim, &npu_ms, err)) {
      err = "NPU run failed (mode " + std::to_string(mode) + ", layer " +
            std::to_string(layer) + "): " + err;
      return false;
    }
    npu_acc_ms += npu_ms;
    return true;
  };

  for (int l = 0; l < NL; ++l) {
    const LayerW& lw = layers[static_cast<size_t>(l)];
    tp = now_ms();

    // 1) Pre-attention RMSNorm, quantize, fused QKV projection on NPU.
    run_rows([&](int r) {
      rmsnorm_quant_row(X.data() + static_cast<size_t>(r) * H, H, lw.in_norm_w.data(),
                        cfg.rms_eps, a_i8.data() + static_cast<size_t>(r) * H,
                        a_scale[static_cast<size_t>(r)]);
    });
    if (M > R)
      std::memset(a_i8.data() + static_cast<size_t>(R) * H, 0,
                  static_cast<size_t>(M - R) * H);
    prof_ms[1] += now_ms() - tp;
    if (!gemm(SH_QKV, l, H, lw.qkv.N)) return false;
    tp = now_ms();

    // Dequantize Q/K/V into head-major slices, fusing per-head Q/K RMSNorm
    // and RoPE into the same pass.
    const float* sc_qkv = lw.qkv.scale.data();
    const int half = D / 2;
    run_rows([&](int r) {
      const float sa = a_scale[static_cast<size_t>(r)];
      const int32_t* acc = cur_c + static_cast<size_t>(r) * lw.qkv.N;
      const float* ct = rope_cos.data() + static_cast<size_t>(row_pos[r]) * half;
      const float* st = rope_sin.data() + static_cast<size_t>(row_pos[r]) * half;
      for (int h = 0; h < cfg.heads; ++h) {
        float* q = Q.data() + (static_cast<size_t>(h) * kMaxM + r) * D;
        const int base = h * D;
        dequant_to(acc + base, sa, sc_qkv + base, D, q);
        rmsnorm_inplace(q, D, lw.q_norm_w.data(), cfg.rms_eps);
        apply_rope_head(q, D, ct, st);
      }
      for (int kh = 0; kh < cfg.kv_heads; ++kh) {
        float* k = K.data() + (static_cast<size_t>(kh) * kMaxM + r) * D;
        const int kbase = q_dim + kh * D;
        dequant_to(acc + kbase, sa, sc_qkv + kbase, D, k);
        rmsnorm_inplace(k, D, lw.k_norm_w.data(), cfg.rms_eps);
        apply_rope_head(k, D, ct, st);
        float* v = V.data() + (static_cast<size_t>(kh) * kMaxM + r) * D;
        const int vbase = q_dim + kv_dim + kh * D;
        dequant_to(acc + vbase, sa, sc_qkv + vbase, D, v);
      }
    });

    prof_ms[2] += now_ms() - tp;
    tp = now_ms();
    // 2) Causal GQA attention per sequence/head on host (parallel over heads
    // and sequences; GQA heads share their KV head slice).
    const int group = cfg.heads / cfg.kv_heads;
    size_t work = 0;
    for (int b = 0; b < B; ++b)
      work += static_cast<size_t>(lengths[static_cast<size_t>(b)]) *
              static_cast<size_t>(lengths[static_cast<size_t>(b)]);
    const bool use_pool = work * static_cast<size_t>(cfg.heads) >= 100000;
    const int ntasks = B * cfg.heads;
    auto attn_task = [&](int task) {
      const int b = task / cfg.heads;
      const int h = task % cfg.heads;
      const int kh = h / group;
      const int off = offsets[static_cast<size_t>(b)];
      const int L = lengths[static_cast<size_t>(b)];
      const float* q = Q.data() + (static_cast<size_t>(h) * kMaxM + off) * D;
      const float* k = K.data() + (static_cast<size_t>(kh) * kMaxM + off) * D;
      const float* v = V.data() + (static_cast<size_t>(kh) * kMaxM + off) * D;
      float* o = ctx.data() + static_cast<size_t>(off) * q_dim + h * D;
      attention_head(q, k, v, o, L, q_dim);
    };
    if (use_pool) {
      thread_pool().parallel_for(ntasks, attn_task);
    } else {
      for (int task = 0; task < ntasks; ++task) attn_task(task);
    }
    prof_ms[3] += now_ms() - tp;
    tp = now_ms();

    // 3) Output projection + residual.
    run_rows([&](int r) {
      quantize_row(ctx.data() + static_cast<size_t>(r) * q_dim, q_dim,
                   a_i8.data() + static_cast<size_t>(r) * q_dim,
                   a_scale[static_cast<size_t>(r)]);
    });
    if (M > R)
      std::memset(a_i8.data() + static_cast<size_t>(R) * q_dim, 0,
                  static_cast<size_t>(M - R) * q_dim);
    if (!gemm(SH_O, l, q_dim, H)) return false;
    tp = now_ms();
    run_rows([&](int r) {
      const float sa = a_scale[static_cast<size_t>(r)];
      const int32_t* acc = cur_c + static_cast<size_t>(r) * H;
      float* x = X.data() + static_cast<size_t>(r) * H;
      dequant_residual_add(acc, sa, lw.o.scale.data(), H, x);
      rmsnorm_quant_row(x, H, lw.post_norm_w.data(), cfg.rms_eps,
                        a_i8.data() + static_cast<size_t>(r) * H,
                        a_scale[static_cast<size_t>(r)]);
    });
    if (M > R)
      std::memset(a_i8.data() + static_cast<size_t>(R) * H, 0,
                  static_cast<size_t>(M - R) * H);
    prof_ms[4] += now_ms() - tp;
    if (!gemm(SH_GATEUP, l, H, lw.gateup.N)) return false;
    tp = now_ms();

    // 4) SwiGLU + quantize (parallel over token rows), down + residual.
    const float* sc_gu = lw.gateup.scale.data();
    run_rows([&](int r) {
      swiglu_quant_row(cur_c + static_cast<size_t>(r) * (2 * F),
                       a_scale[static_cast<size_t>(r)], sc_gu, F,
                       a_i8.data() + static_cast<size_t>(r) * F,
                       a_scale[static_cast<size_t>(r)]);
    });
    if (M > R)
      std::memset(a_i8.data() + static_cast<size_t>(R) * F, 0,
                  static_cast<size_t>(M - R) * F);
    prof_ms[6] += now_ms() - tp;
    if (!gemm(SH_DOWN, l, F, H)) return false;
    tp = now_ms();
    const float* sc_d = lw.down.scale.data();
    run_rows([&](int r) {
      dequant_residual_add(cur_c + static_cast<size_t>(r) * H,
                           a_scale[static_cast<size_t>(r)], sc_d, H,
                           X.data() + static_cast<size_t>(r) * H);
    });
    prof_ms[7] += now_ms() - tp;
  }
  tp = now_ms();

  // Final RMSNorm on last token of each sequence; then either L2-normalize
  // (embedding) or dot with the tied yes/no lm_head rows (reranker).
  for (int b = 0; b < B; ++b) {
    const int off = offsets[static_cast<size_t>(b)];
    const int L = lengths[static_cast<size_t>(b)];
    const float* xlast = X.data() + static_cast<size_t>(off + L - 1) * H;
    rmsnorm_row_to(xlast, H, final_norm_w.data(), cfg.rms_eps, row.data());
    const size_t bi = i0 + static_cast<size_t>(b);
    if (rerank_out) {
      double yes = 0.0, no = 0.0;
      for (int h = 0; h < H; ++h) {
        const double v = static_cast<double>(row[static_cast<size_t>(h)]);
        yes += v * static_cast<double>(head_yes[static_cast<size_t>(h)]);
        no += v * static_cast<double>(head_no[static_cast<size_t>(h)]);
      }
      const float diff = static_cast<float>(yes - no);
      const double z = static_cast<double>(diff);
      float prob;
      if (z >= 0.0) {
        prob = static_cast<float>(1.0 / (1.0 + std::exp(-z)));
      } else {
        const double e = std::exp(z);
        prob = static_cast<float>(e / (1.0 + e));
      }
      rerank_out->logit_diffs[bi] = diff;
      rerank_out->scores[bi] = prob;
    } else if (embed_out) {
      double nrm = 0.0;
      for (int h = 0; h < H; ++h)
        nrm += static_cast<double>(row[static_cast<size_t>(h)]) *
               static_cast<double>(row[static_cast<size_t>(h)]);
      nrm = std::sqrt(nrm);
      const float inv = static_cast<float>(1.0 / std::max(nrm, 1e-12));
      float* e = embed_out->embeddings.data() + bi * H;
      for (int h = 0; h < H; ++h) e[h] = row[static_cast<size_t>(h)] * inv;
    }
  }
  prof_ms[8] += now_ms() - tp;
  return true;
}

static void print_prof(const Qwen3Core& m) {
  if (!std::getenv("NPU_RAG_PROFILE")) return;
  std::fprintf(stderr,
               "[prof] embed=%.1f pre=%.1f deq=%.1f attn=%.1f opost=%.1f swiglu=%.1f "
               "down=%.1f final=%.1f\n",
               m.prof_ms[0], m.prof_ms[1], m.prof_ms[2], m.prof_ms[3], m.prof_ms[4],
               m.prof_ms[6], m.prof_ms[7], m.prof_ms[8]);
  std::fflush(stderr);
}

// --- Qwen3Model public API ---------------------------------------------------

Qwen3Model::Qwen3Model() = default;
Qwen3Model::~Qwen3Model() { release(); }

void Qwen3Model::release() {
  if (!impl_) return;
  impl_->destroy_npu();
  impl_->loaded = false;
  impl_.reset();
}

bool Qwen3Model::load(const std::string& model_dir, const std::string& kernels_dir,
                      std::string& err) {
  return load_with_ctx(model_dir, kernels_dir, nullptr, err);
}

bool Qwen3Model::load_with_ctx(const std::string& model_dir, const std::string& kernels_dir,
                               NpuUnifiedCtx* shared_ctx, std::string& err) {
  const double t0 = now_ms();
  release();
  impl_.reset(new Impl());
  Impl& m = *impl_;
  m.model_dir = model_dir;
  m.kernels_dir = kernels_dir;
  m.rerank_task = false;
  if (!m.load_config(err)) return false;
  if (!m.load_host(err)) return false;
  if (!m.create_npu(kernels_dir, shared_ctx, err)) {
    m.destroy_npu();
    return false;
  }
  m.init_ms = now_ms() - t0;
  m.loaded = true;
  return true;
}

bool Qwen3Model::ready() const { return impl_ && impl_->loaded; }

const char* Qwen3Model::name() const { return "Qwen3-Embedding-0.6B"; }

const Qwen3Config& Qwen3Model::config() const {
  static const Qwen3Config kEmpty;
  return impl_ ? impl_->cfg : kEmpty;
}

double Qwen3Model::init_ms() const { return impl_ ? impl_->init_ms : 0.0; }

std::string Qwen3Model::info_json() const {
  if (!impl_) return "{}";
  const Impl& m = *impl_;
  const bool has_npu = m.npu && m.npu->ready();
  char buf[2048];
  std::snprintf(
      buf, sizeof(buf),
      "{\"model\":\"Qwen3-Embedding-0.6B\",\"kind\":\"embedding\",\"arch\":\"qwen3\",\"dim\":%d,"
      "\"layers\":%d,\"heads\":%d,\"kv_heads\":%d,\"head_dim\":%d,\"ffn\":%d,\"max_pos\":%d,"
      "\"vocab\":%d,\"rope_theta\":%.0f,\"rms_eps\":%.0e,"
      "\"quant\":\"weights=int8-per-channel,activations=int8-per-row\","
      "\"m_variants\":[64,256,512],\"modes\":%d,\"instr_streams\":%d,"
      "\"contexts\":%d,\"weight_bos\":%d,\"weight_bytes\":%zu,"
      "\"loaded\":%s,\"init_ms\":%.1f}",
      m.cfg.hidden, m.cfg.layers, m.cfg.heads, m.cfg.kv_heads, m.cfg.head_dim, m.cfg.ffn,
      m.cfg.max_pos, m.cfg.vocab, static_cast<double>(m.cfg.rope_theta),
      static_cast<double>(m.cfg.rms_eps), kNumModes, has_npu ? m.npu->num_instr() : 0,
      has_npu ? 1 : 0, m.model_weight_bos, m.model_weight_bytes, m.loaded ? "true" : "false",
      m.init_ms);
  return std::string(buf);
}

bool Qwen3Model::embed(const std::vector<std::vector<int32_t>>& inputs, EmbedResult& out,
                       std::string& err) {
  out = EmbedResult();
  if (!impl_ || !impl_->loaded) {
    err = "model not loaded";
    return false;
  }
  Impl& m = *impl_;
  if (m.rerank_task) {
    err = "model is a reranker; use POST /rerank";
    return false;
  }
  if (inputs.empty()) {
    err = "inputs must contain at least one sequence";
    return false;
  }
  if (inputs.size() > 4096) {
    err = "too many sequences in one request (max 4096)";
    return false;
  }
  for (size_t b = 0; b < inputs.size(); ++b) {
    const auto& s = inputs[b];
    if (s.empty()) {
      err = "sequence " + std::to_string(b) + " is empty";
      return false;
    }
    if (static_cast<int>(s.size()) > m.cfg.max_pos) {
      err = "sequence " + std::to_string(b) + " exceeds max length " +
            std::to_string(m.cfg.max_pos);
      return false;
    }
    for (int32_t id : s) {
      if (id < 0 || id >= m.cfg.vocab) {
        err = "token id out of range in sequence " + std::to_string(b);
        return false;
      }
    }
  }

  const double t0 = now_ms();
  m.npu_acc_ms = 0.0;
  std::memset(m.prof_ms, 0, sizeof(m.prof_ms));
  out.dim = m.cfg.hidden;
  out.embeddings.assign(inputs.size() * static_cast<size_t>(m.cfg.hidden), 0.0f);

  size_t i = 0;
  while (i < inputs.size()) {
    size_t j = i;
    int R = 0;
    while (j < inputs.size()) {
      const int L = static_cast<int>(inputs[j].size());
      if (R + L > kMaxM) break;
      R += L;
      ++j;
    }
    int vi = 0;
    while (vi < kNumVariants - 1 && kMVariants[vi] < R) ++vi;
    if (!m.process_group(inputs, i, j, vi, &out, nullptr, err)) return false;
    i = j;
  }

  out.total_ms = now_ms() - t0;
  out.npu_ms = m.npu_acc_ms;
  out.host_ms = out.total_ms - out.npu_ms;
  if (out.host_ms < 0.0) out.host_ms = 0.0;
  print_prof(m);
  return true;
}

// --- Qwen3RerankerModel public API -------------------------------------------

Qwen3RerankerModel::Qwen3RerankerModel() = default;
Qwen3RerankerModel::~Qwen3RerankerModel() { release(); }

void Qwen3RerankerModel::release() {
  if (!impl_) return;
  impl_->destroy_npu();
  impl_->loaded = false;
  impl_.reset();
}

bool Qwen3RerankerModel::load(const std::string& model_dir, const std::string& kernels_dir,
                              std::string& err) {
  return load_with_ctx(model_dir, kernels_dir, nullptr, err);
}

bool Qwen3RerankerModel::load_with_ctx(const std::string& model_dir,
                                       const std::string& kernels_dir,
                                       NpuUnifiedCtx* shared_ctx, std::string& err) {
  const double t0 = now_ms();
  release();
  impl_.reset(new Impl());
  Impl& m = *impl_;
  m.model_dir = model_dir;
  m.kernels_dir = kernels_dir;
  m.rerank_task = true;
  if (!m.load_config(err)) return false;
  if (!m.load_host(err)) return false;
  if (!m.create_npu(kernels_dir, shared_ctx, err)) {
    m.destroy_npu();
    return false;
  }
  m.init_ms = now_ms() - t0;
  m.loaded = true;
  return true;
}

bool Qwen3RerankerModel::ready() const { return impl_ && impl_->loaded; }

const char* Qwen3RerankerModel::name() const { return "Qwen3-Reranker-0.6B"; }

const Qwen3Config& Qwen3RerankerModel::config() const {
  static const Qwen3Config kEmpty;
  return impl_ ? impl_->cfg : kEmpty;
}

double Qwen3RerankerModel::init_ms() const { return impl_ ? impl_->init_ms : 0.0; }

std::string Qwen3RerankerModel::info_json() const {
  if (!impl_) return "{}";
  const Impl& m = *impl_;
  const bool has_npu = m.npu && m.npu->ready();
  char buf[2048];
  std::snprintf(
      buf, sizeof(buf),
      "{\"model\":\"Qwen3-Reranker-0.6B\",\"kind\":\"reranker\",\"arch\":\"qwen3\","
      "\"dim\":%d,\"layers\":%d,\"heads\":%d,\"kv_heads\":%d,\"head_dim\":%d,\"ffn\":%d,"
      "\"max_pos\":%d,\"vocab\":%d,\"true_token_id\":%d,\"false_token_id\":%d,"
      "\"rope_theta\":%.0f,\"rms_eps\":%.0e,"
      "\"quant\":\"weights=int8-per-channel,activations=int8-per-row\","
      "\"m_variants\":[64,256,512],\"modes\":%d,\"instr_streams\":%d,"
      "\"contexts\":%d,\"weight_bos\":%d,\"weight_bytes\":%zu,"
      "\"loaded\":%s,\"init_ms\":%.1f}",
      m.cfg.hidden, m.cfg.layers, m.cfg.heads, m.cfg.kv_heads, m.cfg.head_dim, m.cfg.ffn,
      m.cfg.max_pos, m.cfg.vocab, kRerankTrueTokenId, kRerankFalseTokenId,
      static_cast<double>(m.cfg.rope_theta), static_cast<double>(m.cfg.rms_eps), kNumModes,
      has_npu ? m.npu->num_instr() : 0, has_npu ? 1 : 0, m.model_weight_bos,
      m.model_weight_bytes, m.loaded ? "true" : "false", m.init_ms);
  return std::string(buf);
}

bool Qwen3RerankerModel::rerank(const std::vector<std::vector<int32_t>>& inputs,
                                RerankResult& out, std::string& err) {
  out = RerankResult();
  if (!impl_ || !impl_->loaded) {
    err = "model not loaded";
    return false;
  }
  Impl& m = *impl_;
  if (!m.rerank_task) {
    err = "model is not a reranker";
    return false;
  }
  if (inputs.empty()) {
    err = "inputs must contain at least one sequence";
    return false;
  }
  if (inputs.size() > 4096) {
    err = "too many sequences in one request (max 4096)";
    return false;
  }
  for (size_t b = 0; b < inputs.size(); ++b) {
    const auto& s = inputs[b];
    if (s.empty()) {
      err = "sequence " + std::to_string(b) + " is empty";
      return false;
    }
    if (static_cast<int>(s.size()) > m.cfg.max_pos) {
      err = "sequence " + std::to_string(b) + " exceeds max length " +
            std::to_string(m.cfg.max_pos);
      return false;
    }
    for (int32_t id : s) {
      if (id < 0 || id >= m.cfg.vocab) {
        err = "token id out of range in sequence " + std::to_string(b);
        return false;
      }
    }
  }

  const double t0 = now_ms();
  m.npu_acc_ms = 0.0;
  std::memset(m.prof_ms, 0, sizeof(m.prof_ms));
  out.scores.assign(inputs.size(), 0.0f);
  out.logit_diffs.assign(inputs.size(), 0.0f);

  size_t i = 0;
  while (i < inputs.size()) {
    size_t j = i;
    int R = 0;
    while (j < inputs.size()) {
      const int L = static_cast<int>(inputs[j].size());
      if (R + L > kMaxM) break;
      R += L;
      ++j;
    }
    int vi = 0;
    while (vi < kNumVariants - 1 && kMVariants[vi] < R) ++vi;
    if (!m.process_group(inputs, i, j, vi, nullptr, &out, err)) return false;
    i = j;
  }

  out.total_ms = now_ms() - t0;
  out.npu_ms = m.npu_acc_ms;
  out.host_ms = out.total_ms - out.npu_ms;
  if (out.host_ms < 0.0) out.host_ms = 0.0;
  print_prof(m);
  return true;
}
