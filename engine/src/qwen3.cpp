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

inline void bf16_row_to_f32(const uint16_t* src, int n, float* dst) {
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
  }
  for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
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
  // SmoothQuant inverse scales for projection inputs that are not RMSNorm
  // outputs (empty when calibration scales are not loaded). The QKV and
  // gate/up inverse scales are folded into in_norm_w / post_norm_w at load.
  std::vector<float> o_inv_scale, down_inv_scale;
};

// Per-layer SmoothQuant per-input-channel scales loaded from smoothquant.bin.
struct SmoothLayer {
  std::vector<float> qkv, o, gateup, down;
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

void scale_row_inplace(float* row, const float* col_scale, int K) {
  int i = 0;
  for (; i + 8 <= K; i += 8) {
    const __m256 x = _mm256_loadu_ps(row + i);
    const __m256 s = _mm256_loadu_ps(col_scale + i);
    _mm256_storeu_ps(row + i, _mm256_mul_ps(x, s));
  }
  for (; i < K; ++i) row[i] *= col_scale[i];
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

// Gate/up dequant + SwiGLU + optional SmoothQuant inverse scaling + int8
// quantization for one token row.
void swiglu_quant_row(const int32_t* acc, float sa, const float* sc, int F,
                      const float* inv_scale, int8_t* out, float& scale) {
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
    __m256 y = _mm256_mul_ps(_mm256_div_ps(numer, denom), u);
    if (inv_scale) y = _mm256_mul_ps(y, _mm256_loadu_ps(inv_scale + n));
    _mm256_store_ps(row + n, y);
    vmax = _mm256_max_ps(vmax, _mm256_and_ps(y, absmask));
  }
  float amax = hmax256_ps(vmax);
  for (; n < F; ++n) {
    const float gate = static_cast<float>(acc[n]) * sa * sc[n];
    const float up = static_cast<float>(acc[F + n]) * sa * sc[F + n];
    float y = silu(gate) * up;
    if (inv_scale) y *= inv_scale[n];
    row[n] = y;
    const float a = std::fabs(y);
    if (a > amax) amax = a;
  }
  quantize_row_with_amax(row, F, amax, out, scale);
}

// Decodes a BF16/F32 tensor row-major into fp32 `tmp`, optionally multiplies
// each input column by SmoothQuant scale `col_scale[j]`, then quantizes per
// output row.
void quantize_rows(const void* src, const std::string& dtype, int rows, int cols,
                   const float* col_scale, int8_t* out, float* scale) {
  std::vector<float> tmp;
  if (dtype == "F32" && !col_scale) {
    const float* p = static_cast<const float*>(src);
    for (int r = 0; r < rows; ++r)
      quantize_row(p + static_cast<size_t>(r) * cols, cols,
                   out + static_cast<size_t>(r) * cols, scale[r]);
    return;
  }
  tmp.resize(static_cast<size_t>(cols));
  const uint16_t* p = static_cast<const uint16_t*>(src);
  for (int r = 0; r < rows; ++r) {
    if (dtype == "F32") {
      std::memcpy(tmp.data(),
                  static_cast<const float*>(src) + static_cast<size_t>(r) * cols,
                  static_cast<size_t>(cols) * sizeof(float));
    } else {
      const uint16_t* row = p + static_cast<size_t>(r) * cols;
      bf16_row_to_f32(row, cols, tmp.data());
    }
    if (col_scale) scale_row_inplace(tmp.data(), col_scale, cols);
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
  int i = 0;
  for (; i + 8 <= half; i += 8) {
    const __m256 a = _mm256_loadu_ps(v + i);
    const __m256 b = _mm256_loadu_ps(v + i + half);
    const __m256 c = _mm256_loadu_ps(cos_t + i);
    const __m256 s = _mm256_loadu_ps(sin_t + i);
    const __m256 r0 = _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s));
    const __m256 r1 = _mm256_add_ps(_mm256_mul_ps(b, c), _mm256_mul_ps(a, s));
    _mm256_storeu_ps(v + i, r0);
    _mm256_storeu_ps(v + i + half, r1);
  }
  for (; i < half; ++i) {
    const float a = v[i];
    const float b = v[i + half];
    const float c = cos_t[i];
    const float s = sin_t[i];
    v[i] = a * c - b * s;
    v[i + half] = b * c + a * s;
  }
}

// Per-call attention sub-phase times (nanoseconds), reduced by the caller on
// the main thread into Qwen3Core fields (avoids cross-thread writes/races).
struct AttnProf {
  long long qk_ns = 0;
  long long soft_ns = 0;
  long long pv_ns = 0;
};

constexpr int kAttnBk = 32;

// In-place online-softmax PV update for a block of up to kAttnBk keys:
//   O[a] = alpha[a] * O[a] + sum_j w[a][j] * V[j], a in [0, 4).
// O is row-major [4][128], 32-byte aligned. Weights are already validated for
// causal length by the caller (zero outside the active range).
inline void online_pv_update(const float* v, const float* const w[4], const float alpha[4],
                             int blen, float* o, bool first_block) {
  for (int d0 = 0; d0 < 128; d0 += 16) {
    __m256 a00, a01, a10, a11, a20, a21, a30, a31;
    if (first_block) {
      // Before the first block O is zero, so alpha*O is zero regardless of alpha.
      a00 = a01 = a10 = a11 = a20 = a21 = a30 = a31 = _mm256_setzero_ps();
    } else {
      a00 = _mm256_mul_ps(_mm256_load_ps(o + 0 * 128 + d0), _mm256_set1_ps(alpha[0]));
      a01 = _mm256_mul_ps(_mm256_load_ps(o + 0 * 128 + d0 + 8), _mm256_set1_ps(alpha[0]));
      a10 = _mm256_mul_ps(_mm256_load_ps(o + 1 * 128 + d0), _mm256_set1_ps(alpha[1]));
      a11 = _mm256_mul_ps(_mm256_load_ps(o + 1 * 128 + d0 + 8), _mm256_set1_ps(alpha[1]));
      a20 = _mm256_mul_ps(_mm256_load_ps(o + 2 * 128 + d0), _mm256_set1_ps(alpha[2]));
      a21 = _mm256_mul_ps(_mm256_load_ps(o + 2 * 128 + d0 + 8), _mm256_set1_ps(alpha[2]));
      a30 = _mm256_mul_ps(_mm256_load_ps(o + 3 * 128 + d0), _mm256_set1_ps(alpha[3]));
      a31 = _mm256_mul_ps(_mm256_load_ps(o + 3 * 128 + d0 + 8), _mm256_set1_ps(alpha[3]));
    }
    const float* w0 = w[0];
    const float* w1 = w[1];
    const float* w2 = w[2];
    const float* w3 = w[3];
    for (int j = 0; j < blen; ++j) {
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
    _mm256_store_ps(o + 0 * 128 + d0, a00);
    _mm256_store_ps(o + 0 * 128 + d0 + 8, a01);
    _mm256_store_ps(o + 1 * 128 + d0, a10);
    _mm256_store_ps(o + 1 * 128 + d0 + 8, a11);
    _mm256_store_ps(o + 2 * 128 + d0, a20);
    _mm256_store_ps(o + 2 * 128 + d0 + 8, a21);
    _mm256_store_ps(o + 3 * 128 + d0, a30);
    _mm256_store_ps(o + 3 * 128 + d0 + 8, a31);
  }
}

// Causal self-attention for ONE query head of one sequence. Q/K/V are
// head-major contiguous slices [L, 128]; RoPE has already been applied to Q/K.
// Processes query rows in blocks of 4 and keys online in blocks of kAttnBk:
// QK scores, softmax rescaling (m/l) and the V weighted sum are fused per key
// block, so no full [4][L] score matrix is materialized or re-read.
// `out_scale` (optional, [128]) multiplies the normalized head output in place
// (SmoothQuant inverse scale for the following output projection).
void attention_head(const float* q, const float* k, const float* v, float* out, int L,
                    int out_stride, AttnProf* prof = nullptr,
                    const float* out_scale = nullptr) {
  const float scale = 1.0f / std::sqrt(128.0f);
  alignas(32) float scores[4 * kAttnBk];
  float* srow[4] = {scores, scores + kAttnBk, scores + 2 * kAttnBk,
                    scores + 3 * kAttnBk};
  alignas(32) float o_acc[4 * 128];
  const bool timing = prof != nullptr;
  using aclk = std::chrono::steady_clock;
  long long qk_ns = 0, soft_ns = 0, pv_ns = 0;
  for (int i0 = 0; i0 < L; i0 += 4) {
    const int nq = std::min(4, L - i0);
    const int max_i = i0 + nq - 1;
    const int nkeys = max_i + 1;
    const float* qrows[4];
    for (int a = 0; a < 4; ++a) {
      const int qi = std::min(i0 + a, L - 1);
      qrows[a] = q + static_cast<size_t>(qi) * 128;
    }
    float m_row[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool has[4] = {false, false, false, false};

    for (int j0 = 0; j0 < nkeys; j0 += kAttnBk) {
      const int blen = std::min(kAttnBk, nkeys - j0);
      const float* kb = k + static_cast<size_t>(j0) * 128;
      auto t0 = timing ? aclk::now() : aclk::time_point();

      int j = 0;
      for (; j + 1 < blen; j += 2) {
        float d0[4], d1[4];
        dot4x2_qk(kb + static_cast<size_t>(j) * 128,
                  kb + static_cast<size_t>(j + 1) * 128, qrows[0], qrows[1], qrows[2],
                  qrows[3], d0, d1);
        for (int a = 0; a < 4; ++a) {
          srow[a][j] = d0[a] * scale;
          srow[a][j + 1] = d1[a] * scale;
        }
      }
      if (j < blen) {
        float dots[4];
        dot4_qk(kb + static_cast<size_t>(j) * 128, qrows[0], qrows[1], qrows[2], qrows[3],
                dots);
        for (int a = 0; a < 4; ++a) srow[a][j] = dots[a] * scale;
      }
      auto t1 = timing ? aclk::now() : aclk::time_point();

      // Block online-softmax update per query row.
      float alpha[4];
      for (int a = 0; a < 4; ++a) {
        float* sr = srow[a];
        int avail = 0;
        if (a < nq) {
          const int len = i0 + a + 1;  // causal keys 0..qi
          avail = std::max(0, std::min(blen, len - j0));
        }
        if (avail <= 0) {
          alpha[a] = 1.0f;
          std::memset(sr, 0, static_cast<size_t>(blen) * sizeof(float));
          continue;
        }
        __m256 vmax = _mm256_set1_ps(-1e30f);
        int kk = 0;
        for (; kk + 8 <= avail; kk += 8) {
          vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(sr + kk));
        }
        float mx = hmax256_ps(vmax);
        for (; kk < avail; ++kk) {
          if (sr[kk] > mx) mx = sr[kk];
        }
        const float m_old = has[a] ? m_row[a] : mx;
        const float m_new = has[a] ? std::max(m_old, mx) : mx;
        const float al = has[a] ? std::exp(m_old - m_new) : 0.0f;
        m_row[a] = m_new;
        has[a] = true;
        alpha[a] = al;

        const __m256 vmx = _mm256_set1_ps(m_new);
        __m256 vsum = _mm256_setzero_ps();
        kk = 0;
        for (; kk + 8 <= avail; kk += 8) {
          const __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(sr + kk), vmx));
          _mm256_storeu_ps(sr + kk, e);
          vsum = _mm256_add_ps(vsum, e);
        }
        float sum = hsum256_ps(vsum);
        for (; kk < avail; ++kk) {
          const float e = std::exp(sr[kk] - m_new);
          sr[kk] = e;
          sum += e;
        }
        l_row[a] = l_row[a] * al + sum;
        for (; kk < blen; ++kk) sr[kk] = 0.0f;
      }
      auto t2 = timing ? aclk::now() : aclk::time_point();

      const float* wptr[4] = {srow[0], srow[1], srow[2], srow[3]};
      online_pv_update(v + static_cast<size_t>(j0) * 128, wptr, alpha, blen, o_acc,
                       j0 == 0);
      if (timing) {
        auto t3 = aclk::now();
        qk_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        soft_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
        pv_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count();
      }
    }

    // Final normalization by the online softmax denominator l.
    for (int a = 0; a < nq; ++a) {
      const float inv = 1.0f / l_row[a];
      const __m256 vinv = _mm256_set1_ps(inv);
      const float* oo = o_acc + a * 128;
      float* dst = out + static_cast<size_t>(i0 + a) * out_stride;
      if (out_scale) {
        for (int d = 0; d < 128; d += 8) {
          __m256 x = _mm256_mul_ps(_mm256_load_ps(oo + d), vinv);
          x = _mm256_mul_ps(x, _mm256_loadu_ps(out_scale + d));
          _mm256_storeu_ps(dst + d, x);
        }
      } else {
        for (int d = 0; d < 128; d += 8) {
          _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_load_ps(oo + d), vinv));
        }
      }
    }
  }
  if (prof) {
    prof->qk_ns += qk_ns;
    prof->soft_ns += soft_ns;
    prof->pv_ns += pv_ns;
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
    bf16_row_to_f32(u, n, dst.data());
  }
  return true;
}

bool quantize_tensor_into(const st::File& f, const std::string& name, int rows, int cols,
                          const float* col_scale, int8_t* out, float* scale,
                          std::string& err) {
  const st::TensorInfo* t = tensor_checked(f, name, {rows, cols}, err);
  if (!t) return false;
  quantize_rows(f.data(*t), t->dtype, rows, cols, col_scale, out, scale);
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

  // Host weights. embed_data points into st's lazy file mapping; st stays
  // mapped for the model lifetime because token lookups still read it, while
  // the uploaded linear weight copies are released after create_npu().
  const void* embed_data = nullptr;  // [vocab, H] BF16/F32 inside st mapping
  std::string embed_dtype;
  std::vector<float> head_yes, head_no;  // reranker scoring rows (fp32)
  std::vector<float> final_norm_w;
  std::vector<LayerW> layers;
  std::vector<SmoothLayer> smooth_layers;
  bool smoothquant = false;

  std::unique_ptr<NpuUnifiedCtx> owned_npu;
  NpuUnifiedCtx* npu = nullptr;
  int model_weight_bos = 0;
  size_t model_weight_bytes = 0;
  bool loaded = false;
  double init_ms = 0.0;

  // Precomputed RoPE tables: [max_pos, head_dim/2].
  std::vector<float> rope_cos, rope_sin;

  // Per-slot scratch buffers (sized for the largest M variant). Two sets let
  // two independent M-groups overlap: NPU GEMMs of one group run while the
  // host executes epilogues/attention for the other. Q/K/V use a head-major
  // layout [head][kMaxM][head_dim] for contiguous attention streams. The int8
  // GEMM input is written zero-copy into the NPU slot's A BO via input_ptr().
  struct GroupScratch {
    std::vector<float> X, Q, K, V, ctx, a_scale;
  };
  GroupScratch scratch[2];
  std::vector<float> row;  // shared final-norm scratch (updated on main thread)
  double npu_acc_ms = 0.0;
  // Optional stage profiler (NPU_RAG_PROFILE=1): host time per stage.
  const bool prof_enabled = std::getenv("NPU_RAG_PROFILE") != nullptr;
  double prof_ms[12] = {0};  // embed, pre, deq, attn, o+post, swiglu, down, final
  // Attention sub-phase profiler accumulators (main-thread reduction only).
  long long attn_qk_ns = 0;
  long long attn_softmax_ns = 0;
  long long attn_pv_ns = 0;

  // One M-group driven as a small state machine between async NPU submits.
  struct GroupRunner {
    Qwen3Core* m = nullptr;
    GroupScratch* s = nullptr;
    int slot = -1;
    int vi = 0;
    size_t seq_base = 0;
    EmbedResult* embed_out = nullptr;
    RerankResult* rerank_out = nullptr;
    int B = 0, M = 0, R = 0;
    std::vector<int> offsets, lengths;
    int row_pos[kMaxM] = {0};
    int layer = 0;
    int stage = 0;
    bool done = false;
    bool pending = false;
    bool rows_parallel = false;
    const int32_t* cur_c = nullptr;

    bool init(Qwen3Core* model, GroupScratch* scratch_buf, int slot_index,
              const std::vector<std::vector<int32_t>>& seqs, size_t i0, size_t i1, int variant,
              EmbedResult* eo, RerankResult* ro, std::string& err);
    bool advance(std::string& err);
    bool wait_pending(std::string& err);
    void submit_gemm(int shape, int Kdim, int Ndim, std::string& err, bool& ok);
  };

  bool load_config(std::string& err);
  bool load_smoothquant(std::string& err);
  bool load_host(std::string& err);
  bool create_npu(const std::string& kdir, NpuUnifiedCtx* shared_ctx, std::string& err);
  void destroy_npu();
  bool process_all(const std::vector<std::vector<int32_t>>& seqs, EmbedResult* embed_out,
                   RerankResult* rerank_out, std::string& err);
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

bool Qwen3Core::load_smoothquant(std::string& err) {
  smoothquant = false;
  smooth_layers.clear();
  std::ifstream f(model_dir + "/smoothquant.bin", std::ios::binary);
  if (!f) return true;  // optional calibration file
  std::vector<unsigned char> data((std::istreambuf_iterator<char>(f)),
                                  std::istreambuf_iterator<char>());
  const int q_dim = cfg.heads * cfg.head_dim;
  const size_t per_layer = static_cast<size_t>(cfg.hidden) * 2 +
                           static_cast<size_t>(q_dim) + static_cast<size_t>(cfg.ffn);
  const size_t expected = 32 + static_cast<size_t>(cfg.layers) * per_layer * 2;
  if (data.size() < 32) {
    err = "smoothquant.bin: file too small";
    return false;
  }
  static const unsigned char kMagic[8] = {'N', 'P', 'U', 'S', 'Q', '1', 0, 0};
  if (std::memcmp(data.data(), kMagic, 8) != 0) {
    err = "smoothquant.bin: bad magic";
    return false;
  }
  auto u32 = [&](size_t off) -> uint32_t {
    return static_cast<uint32_t>(data[off]) |
           (static_cast<uint32_t>(data[off + 1]) << 8) |
           (static_cast<uint32_t>(data[off + 2]) << 16) |
           (static_cast<uint32_t>(data[off + 3]) << 24);
  };
  auto u16 = [&](size_t off) -> uint16_t {
    return static_cast<uint16_t>(data[off]) |
           (static_cast<uint16_t>(data[off + 1]) << 8);
  };
  const uint32_t version = u32(8);
  const uint32_t layers_n = u32(12);
  const uint32_t hidden = u32(16);
  const uint32_t q_dim_hdr = u32(20);
  const uint32_t ffn = u32(24);
  if (version != 1 || layers_n != static_cast<uint32_t>(cfg.layers) ||
      hidden != static_cast<uint32_t>(cfg.hidden) || q_dim_hdr != static_cast<uint32_t>(q_dim) ||
      ffn != static_cast<uint32_t>(cfg.ffn)) {
    err = "smoothquant.bin: header does not match model config";
    return false;
  }
  if (data.size() != expected) {
    err = "smoothquant.bin: size mismatch (" + std::to_string(data.size()) + " != " +
          std::to_string(expected) + ")";
    return false;
  }
  smooth_layers.resize(static_cast<size_t>(cfg.layers));
  size_t off = 32;
  bool valid = true;
  auto read_vec = [&](size_t n, std::vector<float>& dst) {
    dst.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const float v = bf16_to_f32(u16(off));
      off += 2;
      if (!std::isfinite(v) || v <= 1e-6f || v > 1e6f) valid = false;
      dst[i] = v;
    }
  };
  for (uint32_t l = 0; l < layers_n; ++l) {
    SmoothLayer& sq = smooth_layers[static_cast<size_t>(l)];
    read_vec(static_cast<size_t>(cfg.hidden), sq.qkv);
    read_vec(static_cast<size_t>(q_dim), sq.o);
    read_vec(static_cast<size_t>(cfg.hidden), sq.gateup);
    read_vec(static_cast<size_t>(cfg.ffn), sq.down);
  }
  if (!valid) {
    err = "smoothquant.bin: scales must be finite and positive";
    return false;
  }
  smoothquant = true;
  return true;
}

bool Qwen3Core::load_host(std::string& err) {
  const int H = cfg.hidden, F = cfg.ffn, D = cfg.head_dim;
  const int q_dim = cfg.heads * D, kv_dim = cfg.kv_heads * D;
  if (!load_smoothquant(err)) return false;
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
        bf16_row_to_f32(src, H, dst.data());
      }
    };
    read_embed_row(kRerankTrueTokenId, head_yes);
    read_embed_row(kRerankFalseTokenId, head_no);
  }

  if (!read_f32_vec(st, tensor_pfx + "norm.weight", H, final_norm_w, err)) return false;

  layers.resize(static_cast<size_t>(cfg.layers));
  for (int l = 0; l < cfg.layers; ++l) {
    LayerW& lw = layers[static_cast<size_t>(l)];
    const SmoothLayer* sq = smoothquant ? &smooth_layers[static_cast<size_t>(l)] : nullptr;
    const float* qkv_s = sq ? sq->qkv.data() : nullptr;
    const float* o_s = sq ? sq->o.data() : nullptr;
    const float* gateup_s = sq ? sq->gateup.data() : nullptr;
    const float* down_s = sq ? sq->down.data() : nullptr;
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
      if (!quantize_tensor_into(st, ap + "q_proj.weight", q_dim, H, qkv_s,
                                lw.qkv.q.data() + static_cast<size_t>(row) * H,
                                lw.qkv.scale.data() + row, err))
        return false;
      row += q_dim;
      if (!quantize_tensor_into(st, ap + "k_proj.weight", kv_dim, H, qkv_s,
                                lw.qkv.q.data() + static_cast<size_t>(row) * H,
                                lw.qkv.scale.data() + row, err))
        return false;
      row += kv_dim;
      if (!quantize_tensor_into(st, ap + "v_proj.weight", kv_dim, H, qkv_s,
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
      if (!quantize_tensor_into(st, ap + "o_proj.weight", H, q_dim, o_s, lw.o.q.data(),
                                lw.o.scale.data(), err))
        return false;
    }

    // Fused gate+up: rows [0,F)=gate, [F,2F)=up.
    {
      lw.gateup.K = H;
      lw.gateup.N = 2 * F;
      lw.gateup.q.resize(static_cast<size_t>(2 * F) * H);
      lw.gateup.scale.resize(static_cast<size_t>(2 * F));
      if (!quantize_tensor_into(st, mp + "gate_proj.weight", F, H, gateup_s,
                                lw.gateup.q.data(), lw.gateup.scale.data(), err))
        return false;
      if (!quantize_tensor_into(st, mp + "up_proj.weight", F, H, gateup_s,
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
      if (!quantize_tensor_into(st, mp + "down_proj.weight", H, F, down_s, lw.down.q.data(),
                                lw.down.scale.data(), err))
        return false;
    }

    if (!read_f32_vec(st, p + "input_layernorm.weight", H, lw.in_norm_w, err)) return false;
    if (!read_f32_vec(st, p + "post_attention_layernorm.weight", H, lw.post_norm_w, err))
      return false;
    if (!read_f32_vec(st, ap + "q_norm.weight", D, lw.q_norm_w, err)) return false;
    if (!read_f32_vec(st, ap + "k_norm.weight", D, lw.k_norm_w, err)) return false;

    if (sq) {
      // X' = X / s is folded into the RMSNorm weights for the QKV and
      // gate/up projections; o and down inverse scales are applied to the
      // activations before their per-row int8 quantization.
      auto inverse = [](const std::vector<float>& s, std::vector<float>& inv) {
        inv.resize(s.size());
        for (size_t i = 0; i < s.size(); ++i) inv[i] = 1.0f / s[i];
      };
      std::vector<float> inv;
      inverse(sq->qkv, inv);
      for (size_t i = 0; i < inv.size(); ++i) lw.in_norm_w[i] *= inv[i];
      inverse(sq->gateup, inv);
      for (size_t i = 0; i < inv.size(); ++i) lw.post_norm_w[i] *= inv[i];
      inverse(sq->o, lw.o_inv_scale);
      inverse(sq->down, lw.down_inv_scale);
    }
  }
  smooth_layers.clear();
  smooth_layers.shrink_to_fit();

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

  // Preallocate one reusable scratch set per async slot.
  const int H = cfg.hidden, D = cfg.head_dim;
  const int q_dim = cfg.heads * D;
  for (GroupScratch& s : scratch) {
    s.X.resize(static_cast<size_t>(kMaxM) * H);
    s.Q.resize(static_cast<size_t>(cfg.heads) * kMaxM * D);
    s.K.resize(static_cast<size_t>(cfg.kv_heads) * kMaxM * D);
    s.V.resize(static_cast<size_t>(cfg.kv_heads) * kMaxM * D);
    s.ctx.resize(static_cast<size_t>(kMaxM) * q_dim);
    s.a_scale.resize(static_cast<size_t>(kMaxM));
  }
  row.resize(static_cast<size_t>(H));
  return true;
}

void Qwen3Core::destroy_npu() {
  owned_npu.reset();
  npu = nullptr;
}

bool Qwen3Core::GroupRunner::init(Qwen3Core* model, GroupScratch* scratch_buf, int slot_index,
                                  const std::vector<std::vector<int32_t>>& seqs, size_t i0,
                                  size_t i1, int variant, EmbedResult* eo, RerankResult* ro,
                                  std::string& err) {
  m = model;
  s = scratch_buf;
  slot = slot_index;
  vi = variant;
  seq_base = i0;
  embed_out = eo;
  rerank_out = ro;
  const Qwen3Config& cfg = m->cfg;
  const int H = cfg.hidden;
  B = static_cast<int>(i1 - i0);
  M = kMVariants[vi];
  offsets.assign(static_cast<size_t>(B), 0);
  lengths.assign(static_cast<size_t>(B), 0);
  R = 0;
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
  rows_parallel = R >= 48;
  for (int b = 0; b < B; ++b) {
    const int off = offsets[static_cast<size_t>(b)];
    const int L = lengths[static_cast<size_t>(b)];
    for (int t = 0; t < L; ++t) row_pos[off + t] = t;
  }

  const double tp = now_ms();
  // Embedding lookup (no initial norm in Qwen3).
  for (int b = 0; b < B; ++b) {
    const auto& ids = seqs[i0 + static_cast<size_t>(b)];
    const int off = offsets[static_cast<size_t>(b)];
    const int L = lengths[static_cast<size_t>(b)];
    for (int t = 0; t < L; ++t) {
      const int id = ids[static_cast<size_t>(t)];
      float* xr = s->X.data() + static_cast<size_t>(off + t) * H;
      if (m->embed_dtype == "F32") {
        const float* src =
            static_cast<const float*>(m->embed_data) + static_cast<size_t>(id) * H;
        std::memcpy(xr, src, static_cast<size_t>(H) * sizeof(float));
      } else {
        const uint16_t* src =
            static_cast<const uint16_t*>(m->embed_data) + static_cast<size_t>(id) * H;
        bf16_row_to_f32(src, H, xr);
      }
    }
  }
  m->prof_ms[0] += now_ms() - tp;

  layer = 0;
  stage = 0;
  done = false;
  pending = false;
  cur_c = nullptr;
  return true;
}

void Qwen3Core::GroupRunner::submit_gemm(int shape, int Kdim, int Ndim, std::string& err,
                                         bool& ok) {
  ok = false;
  const int mode = mode_index(vi, shape);
  if (!m->npu->submit_async(slot, mode, m->layers[static_cast<size_t>(layer)].npu[shape],
                           nullptr, M, Kdim, Ndim, err)) {
    err = "NPU run failed (mode " + std::to_string(mode) + ", layer " +
          std::to_string(layer) + "): " + err;
    return;
  }
  pending = true;
  ok = true;
}

bool Qwen3Core::GroupRunner::wait_pending(std::string& err) {
  if (!pending) {
    err = "internal error: no pending NPU run";
    return false;
  }
  double nms = 0.0;
  if (!m->npu->wait_async(slot, &cur_c, &nms, err)) {
    pending = false;
    err = "NPU wait failed (slot " + std::to_string(slot) + ", layer " +
          std::to_string(layer) + "): " + err;
    return false;
  }
  pending = false;
  m->npu_acc_ms += nms;
  return true;
}

bool Qwen3Core::GroupRunner::advance(std::string& err) {
  if (done || pending) {
    err = "internal error: group runner not ready";
    return false;
  }
  const Qwen3Config& cfg = m->cfg;
  const int H = cfg.hidden, F = cfg.ffn, D = cfg.head_dim;
  const int q_dim = cfg.heads * D, kv_dim = cfg.kv_heads * D;
  const int NL = static_cast<int>(m->layers.size());
  auto run_rows = [&](const std::function<void(int)>& fn) {
    if (rows_parallel) {
      thread_pool().parallel_for(R, fn);
    } else {
      for (int r = 0; r < R; ++r) fn(r);
    }
  };
  auto input_buffer = [&]() -> int8_t* {
    int8_t* p = m->npu->input_ptr(slot);
    if (!p) {
      err = "NPU input buffer unavailable (slot " + std::to_string(slot) + ")";
    }
    return p;
  };
  while (!done) {
    if (stage == 0) {
      const LayerW& lw = m->layers[static_cast<size_t>(layer)];
      double tp = now_ms();
      int8_t* a_in = input_buffer();
      if (!a_in) return false;
      // Pre-attention RMSNorm, quantize directly into the NPU A BO, then run
      // the fused QKV projection.
      run_rows([&](int r) {
        rmsnorm_quant_row(s->X.data() + static_cast<size_t>(r) * H, H, lw.in_norm_w.data(),
                          cfg.rms_eps, a_in + static_cast<size_t>(r) * H,
                          s->a_scale[static_cast<size_t>(r)]);
      });
      if (M > R)
        std::memset(a_in + static_cast<size_t>(R) * H, 0,
                    static_cast<size_t>(M - R) * H);
      m->prof_ms[1] += now_ms() - tp;
      bool ok = false;
      submit_gemm(SH_QKV, H, lw.qkv.N, err, ok);
      if (!ok) return false;
      stage = 1;
      return true;
    }
    if (stage == 1) {
      const LayerW& lw = m->layers[static_cast<size_t>(layer)];
      // Dequantize Q/K/V into head-major slices, fusing per-head Q/K RMSNorm
      // and RoPE into the same pass.
      double tp = now_ms();
      const float* sc_qkv = lw.qkv.scale.data();
      const int half = D / 2;
      run_rows([&](int r) {
        const float sa = s->a_scale[static_cast<size_t>(r)];
        const int32_t* acc = cur_c + static_cast<size_t>(r) * lw.qkv.N;
        const float* ct = m->rope_cos.data() + static_cast<size_t>(row_pos[r]) * half;
        const float* st = m->rope_sin.data() + static_cast<size_t>(row_pos[r]) * half;
        for (int h = 0; h < cfg.heads; ++h) {
          float* q = s->Q.data() + (static_cast<size_t>(h) * kMaxM + r) * D;
          const int base = h * D;
          dequant_to(acc + base, sa, sc_qkv + base, D, q);
          rmsnorm_inplace(q, D, lw.q_norm_w.data(), cfg.rms_eps);
          apply_rope_head(q, D, ct, st);
        }
        for (int kh = 0; kh < cfg.kv_heads; ++kh) {
          float* k = s->K.data() + (static_cast<size_t>(kh) * kMaxM + r) * D;
          const int kbase = q_dim + kh * D;
          dequant_to(acc + kbase, sa, sc_qkv + kbase, D, k);
          rmsnorm_inplace(k, D, lw.k_norm_w.data(), cfg.rms_eps);
          apply_rope_head(k, D, ct, st);
          float* v = s->V.data() + (static_cast<size_t>(kh) * kMaxM + r) * D;
          const int vbase = q_dim + kv_dim + kh * D;
          dequant_to(acc + vbase, sa, sc_qkv + vbase, D, v);
        }
      });
      m->prof_ms[2] += now_ms() - tp;

      // Causal GQA attention per sequence/head on host (parallel over heads
      // and sequences; GQA heads share their KV head slice).
      tp = now_ms();
      const int group = cfg.heads / cfg.kv_heads;
      size_t work = 0;
      for (int b = 0; b < B; ++b)
        work += static_cast<size_t>(lengths[static_cast<size_t>(b)]) *
                static_cast<size_t>(lengths[static_cast<size_t>(b)]);
      const bool use_pool = work * static_cast<size_t>(cfg.heads) >= 100000;
      const int ntasks = B * cfg.heads;
      const bool attn_prof = m->prof_enabled;
      std::vector<AttnProf> attn_profs;
      if (attn_prof) attn_profs.resize(static_cast<size_t>(ntasks));
      const float* o_inv = lw.o_inv_scale.empty() ? nullptr : lw.o_inv_scale.data();
      auto attn_task = [&](int task) {
        const int b = task / cfg.heads;
        const int h = task % cfg.heads;
        const int kh = h / group;
        const int off = offsets[static_cast<size_t>(b)];
        const int L = lengths[static_cast<size_t>(b)];
        const float* q = s->Q.data() + (static_cast<size_t>(h) * kMaxM + off) * D;
        const float* k = s->K.data() + (static_cast<size_t>(kh) * kMaxM + off) * D;
        const float* v = s->V.data() + (static_cast<size_t>(kh) * kMaxM + off) * D;
        float* o = s->ctx.data() + static_cast<size_t>(off) * q_dim + h * D;
        attention_head(q, k, v, o, L, q_dim,
                       attn_prof ? &attn_profs[static_cast<size_t>(task)] : nullptr,
                       o_inv ? o_inv + h * D : nullptr);
      };
      if (use_pool) {
        thread_pool().parallel_for(ntasks, attn_task);
      } else {
        for (int task = 0; task < ntasks; ++task) attn_task(task);
      }
      if (attn_prof) {
        for (const AttnProf& ap : attn_profs) {
          m->attn_qk_ns += ap.qk_ns;
          m->attn_softmax_ns += ap.soft_ns;
          m->attn_pv_ns += ap.pv_ns;
        }
      }
      m->prof_ms[3] += now_ms() - tp;

      // Output projection input (already inverse-scaled by attention_head when
      // SmoothQuant is active), quantized directly into the NPU A BO.
      int8_t* a_in = input_buffer();
      if (!a_in) return false;
      run_rows([&](int r) {
        quantize_row(s->ctx.data() + static_cast<size_t>(r) * q_dim, q_dim,
                     a_in + static_cast<size_t>(r) * q_dim,
                     s->a_scale[static_cast<size_t>(r)]);
      });
      if (M > R)
        std::memset(a_in + static_cast<size_t>(R) * q_dim, 0,
                    static_cast<size_t>(M - R) * q_dim);
      bool ok = false;
      submit_gemm(SH_O, q_dim, H, err, ok);
      if (!ok) return false;
      stage = 2;
      return true;
    }
    if (stage == 2) {
      const LayerW& lw = m->layers[static_cast<size_t>(layer)];
      // Output projection residual + post-attention norm, then gate+up.
      double tp = now_ms();
      int8_t* a_in = input_buffer();
      if (!a_in) return false;
      run_rows([&](int r) {
        const float sa = s->a_scale[static_cast<size_t>(r)];
        const int32_t* acc = cur_c + static_cast<size_t>(r) * H;
        float* x = s->X.data() + static_cast<size_t>(r) * H;
        dequant_residual_add(acc, sa, lw.o.scale.data(), H, x);
        rmsnorm_quant_row(x, H, lw.post_norm_w.data(), cfg.rms_eps,
                          a_in + static_cast<size_t>(r) * H,
                          s->a_scale[static_cast<size_t>(r)]);
      });
      if (M > R)
        std::memset(a_in + static_cast<size_t>(R) * H, 0,
                    static_cast<size_t>(M - R) * H);
      m->prof_ms[4] += now_ms() - tp;
      bool ok = false;
      submit_gemm(SH_GATEUP, H, lw.gateup.N, err, ok);
      if (!ok) return false;
      stage = 3;
      return true;
    }
    if (stage == 3) {
      const LayerW& lw = m->layers[static_cast<size_t>(layer)];
      // SwiGLU + quantize (parallel over token rows), then down projection.
      double tp = now_ms();
      const float* sc_gu = lw.gateup.scale.data();
      int8_t* a_in = input_buffer();
      if (!a_in) return false;
      const float* down_inv = lw.down_inv_scale.empty() ? nullptr : lw.down_inv_scale.data();
      run_rows([&](int r) {
        swiglu_quant_row(cur_c + static_cast<size_t>(r) * (2 * F),
                         s->a_scale[static_cast<size_t>(r)], sc_gu, F, down_inv,
                         a_in + static_cast<size_t>(r) * F,
                         s->a_scale[static_cast<size_t>(r)]);
      });
      if (M > R)
        std::memset(a_in + static_cast<size_t>(R) * F, 0,
                    static_cast<size_t>(M - R) * F);
      m->prof_ms[6] += now_ms() - tp;
      bool ok = false;
      submit_gemm(SH_DOWN, F, H, err, ok);
      if (!ok) return false;
      stage = 4;
      return true;
    }
    if (stage == 4) {
      const LayerW& lw = m->layers[static_cast<size_t>(layer)];
      double tp = now_ms();
      const float* sc_d = lw.down.scale.data();
      run_rows([&](int r) {
        dequant_residual_add(cur_c + static_cast<size_t>(r) * H,
                             s->a_scale[static_cast<size_t>(r)], sc_d, H,
                             s->X.data() + static_cast<size_t>(r) * H);
      });
      m->prof_ms[7] += now_ms() - tp;
      ++layer;
      if (layer < NL) {
        stage = 0;
        continue;
      }

      // Final RMSNorm on last token of each sequence; then either L2-normalize
      // (embedding) or dot with the tied yes/no lm_head rows (reranker).
      tp = now_ms();
      for (int b = 0; b < B; ++b) {
        const int off = offsets[static_cast<size_t>(b)];
        const int L = lengths[static_cast<size_t>(b)];
        const float* xlast = s->X.data() + static_cast<size_t>(off + L - 1) * H;
        rmsnorm_row_to(xlast, H, m->final_norm_w.data(), cfg.rms_eps, m->row.data());
        const size_t bi = seq_base + static_cast<size_t>(b);
        if (rerank_out) {
          __m256 vy = _mm256_setzero_ps();
          __m256 vn = _mm256_setzero_ps();
          int h = 0;
          for (; h + 8 <= H; h += 8) {
            const __m256 v = _mm256_loadu_ps(m->row.data() + h);
            vy = _mm256_fmadd_ps(v, _mm256_loadu_ps(m->head_yes.data() + h), vy);
            vn = _mm256_fmadd_ps(v, _mm256_loadu_ps(m->head_no.data() + h), vn);
          }
          float yes = hsum256_ps(vy);
          float no = hsum256_ps(vn);
          for (; h < H; ++h) {
            const float v = m->row[static_cast<size_t>(h)];
            yes += v * m->head_yes[static_cast<size_t>(h)];
            no += v * m->head_no[static_cast<size_t>(h)];
          }
          const float diff = yes - no;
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
          __m256 vacc = _mm256_setzero_ps();
          int h = 0;
          for (; h + 8 <= H; h += 8) {
            const __m256 v = _mm256_loadu_ps(m->row.data() + h);
            vacc = _mm256_fmadd_ps(v, v, vacc);
          }
          float nrm2 = hsum256_ps(vacc);
          for (; h < H; ++h) {
            const float v = m->row[static_cast<size_t>(h)];
            nrm2 += v * v;
          }
          const double nrm = std::sqrt(static_cast<double>(nrm2));
          const float inv = static_cast<float>(1.0 / std::max(nrm, 1e-12));
          float* e = embed_out->embeddings.data() + bi * H;
          const __m256 vinv = _mm256_set1_ps(inv);
          h = 0;
          for (; h + 8 <= H; h += 8) {
            _mm256_storeu_ps(e + h,
                             _mm256_mul_ps(_mm256_loadu_ps(m->row.data() + h), vinv));
          }
          for (; h < H; ++h) e[h] = m->row[static_cast<size_t>(h)] * inv;
        }
      }
      m->prof_ms[8] += now_ms() - tp;
      done = true;
      return true;
    }
    err = "internal error: bad group stage";
    return false;
  }
  return true;
}

bool Qwen3Core::process_all(const std::vector<std::vector<int32_t>>& seqs,
                            EmbedResult* embed_out, RerankResult* rerank_out,
                            std::string& err) {
  struct GroupDesc {
    size_t i0;
    size_t i1;
    int vi;
  };
  std::vector<GroupDesc> groups;
  size_t i = 0;
  while (i < seqs.size()) {
    size_t j = i;
    int R = 0;
    while (j < seqs.size()) {
      const int L = static_cast<int>(seqs[j].size());
      if (R + L > kMaxM) break;
      R += L;
      ++j;
    }
    int vi = 0;
    while (vi < kNumVariants - 1 && kMVariants[vi] < R) ++vi;
    groups.push_back({i, j, vi});
    i = j;
  }
  if (groups.empty()) {
    err = "internal error: no groups";
    return false;
  }

  GroupRunner runners[2];
  bool active[2] = {false, false};
  size_t next_group = 0;
  auto start_on_slot = [&](int slot) -> bool {
    if (next_group >= groups.size()) {
      active[slot] = false;
      return true;
    }
    const GroupDesc& g = groups[next_group++];
    if (!runners[slot].init(this, &scratch[slot], slot, seqs, g.i0, g.i1, g.vi, embed_out,
                            rerank_out, err))
      return false;
    active[slot] = true;
    if (!runners[slot].advance(err)) return false;
    return true;
  };
  auto drain_pending = [&]() {
    for (int sl = 0; sl < 2; ++sl) {
      if (active[sl] && runners[sl].pending) {
        const int32_t* v = nullptr;
        double nms = 0.0;
        std::string ignored;
        npu->wait_async(sl, &v, &nms, ignored);
        runners[sl].pending = false;
      }
    }
  };

  // Fill both slots with the first independent M-groups. Subsequent groups
  // reuse a slot as soon as its previous group finishes.
  for (int sl = 0; sl < 2; ++sl) {
    if (!start_on_slot(sl)) {
      drain_pending();
      return false;
    }
  }
  int turn = 0;
  while (active[0] || active[1]) {
    const int slot = active[turn] ? turn : (turn ^ 1);
    if (!runners[slot].wait_pending(err)) {
      drain_pending();
      return false;
    }
    if (!runners[slot].advance(err)) {
      drain_pending();
      return false;
    }
    if (runners[slot].done) {
      active[slot] = false;
      if (next_group < groups.size() && !start_on_slot(slot)) {
        drain_pending();
        return false;
      }
    }
    turn = slot ^ 1;
  }
  return true;
}

static void print_prof(Qwen3Core& m) {
  if (!m.prof_enabled) return;
  const double qk_ms = m.attn_qk_ns / 1e6;
  const double soft_ms = m.attn_softmax_ns / 1e6;
  const double pv_ms = m.attn_pv_ns / 1e6;
  m.attn_qk_ns = 0;
  m.attn_softmax_ns = 0;
  m.attn_pv_ns = 0;
  std::fprintf(stderr,
               "[prof] embed=%.1f pre=%.1f deq=%.1f attn=%.1f opost=%.1f swiglu=%.1f "
               "down=%.1f final=%.1f attn_qk=%.1f attn_soft=%.1f attn_pv=%.1f\n",
               m.prof_ms[0], m.prof_ms[1], m.prof_ms[2], m.prof_ms[3], m.prof_ms[4],
               m.prof_ms[6], m.prof_ms[7], m.prof_ms[8], qk_ms, soft_ms, pv_ms);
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
      "\"smoothquant\":%s,"
      "\"m_variants\":[64,256,512],\"modes\":%d,\"instr_streams\":%d,"
      "\"contexts\":%d,\"weight_bos\":%d,\"weight_bytes\":%zu,"
      "\"loaded\":%s,\"init_ms\":%.1f}",
      m.cfg.hidden, m.cfg.layers, m.cfg.heads, m.cfg.kv_heads, m.cfg.head_dim, m.cfg.ffn,
      m.cfg.max_pos, m.cfg.vocab, static_cast<double>(m.cfg.rope_theta),
      static_cast<double>(m.cfg.rms_eps), m.smoothquant ? "true" : "false", kNumModes,
      has_npu ? m.npu->num_instr() : 0, has_npu ? 1 : 0, m.model_weight_bos,
      m.model_weight_bytes, m.loaded ? "true" : "false", m.init_ms);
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

  if (!m.process_all(inputs, &out, nullptr, err)) return false;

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
      "\"smoothquant\":%s,"
      "\"m_variants\":[64,256,512],\"modes\":%d,\"instr_streams\":%d,"
      "\"contexts\":%d,\"weight_bos\":%d,\"weight_bytes\":%zu,"
      "\"loaded\":%s,\"init_ms\":%.1f}",
      m.cfg.hidden, m.cfg.layers, m.cfg.heads, m.cfg.kv_heads, m.cfg.head_dim, m.cfg.ffn,
      m.cfg.max_pos, m.cfg.vocab, kRerankTrueTokenId, kRerankFalseTokenId,
      static_cast<double>(m.cfg.rope_theta), static_cast<double>(m.cfg.rms_eps),
      m.smoothquant ? "true" : "false", kNumModes,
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

  if (!m.process_all(inputs, nullptr, &out, err)) return false;

  out.total_ms = now_ms() - t0;
  out.npu_ms = m.npu_acc_ms;
  out.host_ms = out.total_ms - out.npu_ms;
  if (out.host_ms < 0.0) out.host_ms = 0.0;
  print_prof(m);
  return true;
}
