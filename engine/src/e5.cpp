#include "e5.h"

#include "json.h"
#include "npu_ctx.h"
#include "safetensors.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>
#include <vector>

namespace {

constexpr int kNumShapes = 4;
enum ShapeId { SH_QKV = 0, SH_O = 1, SH_UP = 2, SH_DOWN = 3 };

struct ShapeSpec {
  int K;
  int N;
};

// multilingual-e5-small projections: QKV fused, attention output, FFN up, FFN down.
const ShapeSpec kShapes[kNumShapes] = {
    {384, 1152},
    {384, 384},
    {384, 1536},
    {1536, 384},
};

constexpr int kTileM = 64, kTileK = 64, kTileN = 32;

constexpr int kNumVariants = 3;
constexpr int kMVariants[kNumVariants] = {64, 256, 512};
constexpr int kNumModes = kNumVariants * kNumShapes;
constexpr int kMaxM = 512;

// Unified kernel mode table (must match engine/kernels/gemm_i8_unified.py):
// MODE = variant_index * 4 + shape_index.
constexpr int mode_index(int vi, int shape) { return vi * kNumShapes + shape; }

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct LinearW {
  int K = 0, N = 0;
  std::vector<int8_t> q;     // [N, K] row-major int8 (row n = output channel n)
  std::vector<float> scale;  // [N] per-output-channel scale (dequant: q * scale)
  std::vector<float> bias;   // [N] fp32
};

struct LayerW {
  LinearW qkv, o, up, down;
  NpuWeightHandle npu[kNumShapes];  // uploaded [N,K] int8 weight BO per shape
  std::vector<float> ln_attn_w, ln_attn_b;
  std::vector<float> ln_ffn_w, ln_ffn_b;
};

LinearW& linear_for(LayerW& lw, int shape) {
  switch (shape) {
    case SH_QKV: return lw.qkv;
    case SH_O: return lw.o;
    case SH_UP: return lw.up;
    default: return lw.down;
  }
}

// --- host math helpers (fp32) ------------------------------------------------

void layernorm_row(float* x, int H, const float* w, const float* b, float eps) {
  float sum = 0.0f;
  for (int i = 0; i < H; ++i) sum += x[i];
  const float mean = sum / (float)H;
  float vsum = 0.0f;
  for (int i = 0; i < H; ++i) {
    const float d = x[i] - mean;
    vsum += d * d;
  }
  const float inv = 1.0f / std::sqrt(vsum / (float)H + eps);
  for (int i = 0; i < H; ++i) x[i] = (x[i] - mean) * inv * w[i] + b[i];
}

inline float gelu_erf(float x) {
  return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

// Symmetric int8 per-row quantization: q = round(x / (amax/127)), scale = amax/127.
void quantize_row(const float* row, int K, int8_t* out, float& scale) {
  float amax = 0.0f;
  for (int k = 0; k < K; ++k) {
    const float a = std::fabs(row[k]);
    if (a > amax) amax = a;
  }
  scale = amax / 127.0f;
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  for (int k = 0; k < K; ++k) {
    long v = std::lrintf(row[k] * inv);
    if (v > 127) v = 127;
    else if (v < -127) v = -127;
    out[k] = static_cast<int8_t>(v);
  }
}

// Quantizes `rows` contiguous rows of length K (stride K) into int8.
void quantize_matrix(const float* x, int rows, int K, int8_t* out, float* scale) {
  for (int r = 0; r < rows; ++r) quantize_row(x + static_cast<size_t>(r) * K, K,
                                             out + static_cast<size_t>(r) * K, scale[r]);
}

// Static weight quantization: per output channel (row of [N, K]).
void quantize_weight(const float* w, int N, int K, std::vector<int8_t>& q,
                     std::vector<float>& scale) {
  q.resize(static_cast<size_t>(N) * K);
  scale.resize(static_cast<size_t>(N));
  quantize_matrix(w, N, K, q.data(), scale.data());
}

inline float dot32(const float* a, const float* b) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int i = 0; i < 32; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  return (s0 + s1) + (s2 + s3);
}

// Bidirectional (full, padding-masked) multi-head self-attention for one
// sequence of L tokens starting at row `off` in Q/K/V/ctx ([rows, H]).
void attention_seq(const float* Q, const float* K, const float* V, float* ctx, int off, int L,
                   int H, int heads, int head_dim, float* scores) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  if (head_dim == 32) {
    constexpr int D = 32;
    for (int h = 0; h < heads; ++h) {
      const int base = h * D;
      for (int i = 0; i < L; ++i) {
        const float* qi = Q + static_cast<size_t>(off + i) * H + base;
        float mx = -1e30f;
        for (int j = 0; j < L; ++j) {
          const float* kj = K + static_cast<size_t>(off + j) * H + base;
          const float s = dot32(qi, kj) * scale;
          scores[j] = s;
          if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (int j = 0; j < L; ++j) {
          const float e = std::exp(scores[j] - mx);
          scores[j] = e;
          sum += e;
        }
        const float inv = 1.0f / sum;
        float* oi = ctx + static_cast<size_t>(off + i) * H + base;
        for (int d = 0; d < D; ++d) oi[d] = 0.0f;
        for (int j = 0; j < L; ++j) {
          const float p = scores[j] * inv;
          const float* vj = V + static_cast<size_t>(off + j) * H + base;
          for (int d = 0; d < D; ++d) oi[d] += p * vj[d];
        }
      }
    }
    return;
  }
  for (int h = 0; h < heads; ++h) {
    const int base = h * head_dim;
    for (int i = 0; i < L; ++i) {
      const float* qi = Q + static_cast<size_t>(off + i) * H + base;
      float mx = -1e30f;
      for (int j = 0; j < L; ++j) {
        const float* kj = K + static_cast<size_t>(off + j) * H + base;
        float s = 0.0f;
        for (int d = 0; d < head_dim; ++d) s += qi[d] * kj[d];
        s *= scale;
        scores[j] = s;
        if (s > mx) mx = s;
      }
      float sum = 0.0f;
      for (int j = 0; j < L; ++j) {
        const float e = std::exp(scores[j] - mx);
        scores[j] = e;
        sum += e;
      }
      const float inv = 1.0f / sum;
      float* oi = ctx + static_cast<size_t>(off + i) * H + base;
      for (int d = 0; d < head_dim; ++d) oi[d] = 0.0f;
      for (int j = 0; j < L; ++j) {
        const float p = scores[j] * inv;
        const float* vj = V + static_cast<size_t>(off + j) * H + base;
        for (int d = 0; d < head_dim; ++d) oi[d] += p * vj[d];
      }
    }
  }
}

const float* f32_tensor(const st::File& f, const std::string& name,
                        std::initializer_list<int64_t> dims, std::string& err) {
  const st::TensorInfo* t = f.find(name);
  if (!t) {
    err = "missing tensor: " + name;
    return nullptr;
  }
  if (t->dtype != "F32") {
    err = "tensor " + name + ": expected F32, got " + t->dtype;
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
  const void* p = f.data(*t);
  if (!p) {
    err = "tensor " + name + ": data out of range";
    return nullptr;
  }
  return static_cast<const float*>(p);
}

}  // namespace

struct E5Model::Impl {
  E5Config cfg;
  st::File st;
  std::string model_dir, kernels_dir;

  // Host weights (fp32) + int8 linear weights.
  const float* word_emb = nullptr;  // [vocab, H] inside the safetensors mapping
  std::vector<float> pos_emb;       // [max_pos, H]
  std::vector<float> type_emb0;     // [H] (token_type 0)
  std::vector<float> emb_ln_w, emb_ln_b;
  std::vector<LayerW> layers;

  std::unique_ptr<NpuUnifiedCtx> npu;  // ONE hw_context, 12 instruction streams
  bool loaded = false;
  double init_ms = 0.0;

  // Reusable scratch buffers.
  std::vector<float> X, Q, K, V, ctx, X1, row, a_scale, scores;
  std::vector<int8_t> a_i8;
  std::vector<int32_t> c_i32;
  double npu_acc_ms = 0.0;

  bool load_config(std::string& err);
  bool load_host(std::string& err);
  bool create_npu(std::string& err);
  void destroy_npu();
  bool process_group(const std::vector<std::vector<int32_t>>& seqs, size_t i0, size_t i1, int S,
                     int vi, EmbedResult& out, std::string& err);
};

bool E5Model::Impl::load_config(std::string& err) {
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
      !geti("intermediate_size", cfg.ffn) || !geti("max_position_embeddings", cfg.max_pos)) {
    return false;
  }
  const json::Value* eps = j.find("layer_norm_eps");
  if (eps && eps->is_number()) cfg.ln_eps = static_cast<float>(eps->num);
  const json::Value* act = j.find("hidden_act");
  if (act && act->is_string() && act->str != "gelu") {
    err = "unsupported hidden_act: " + act->str;
    return false;
  }
  const json::Value* pos = j.find("position_embedding_type");
  if (pos && pos->is_string() && pos->str != "absolute") {
    err = "unsupported position_embedding_type: " + pos->str;
    return false;
  }
  if (cfg.hidden != kShapes[SH_QKV].K || cfg.hidden != kShapes[SH_O].K ||
      cfg.hidden != kShapes[SH_UP].K || cfg.ffn != kShapes[SH_UP].N ||
      cfg.ffn != kShapes[SH_DOWN].K || cfg.hidden != kShapes[SH_DOWN].N ||
      3 * cfg.hidden != kShapes[SH_QKV].N || cfg.max_pos > 512 || cfg.heads <= 0 ||
      cfg.hidden % cfg.heads != 0) {
    err = "model config does not match the compiled e5-small kernel shapes";
    return false;
  }
  return true;
}

bool E5Model::Impl::load_host(std::string& err) {
  const int H = cfg.hidden, F = cfg.ffn, P = cfg.max_pos;
  if (!st.open(model_dir + "/model.safetensors", err)) return false;

  const float* we = f32_tensor(st, "embeddings.word_embeddings.weight", {cfg.vocab, H}, err);
  if (!we) return false;
  word_emb = we;

  auto copy_t = [&](const std::string& name, std::initializer_list<int64_t> dims,
                    std::vector<float>& dst) -> bool {
    const float* p = f32_tensor(st, name, dims, err);
    if (!p) return false;
    size_t n = 1;
    for (int64_t d : dims) n *= static_cast<size_t>(d);
    dst.assign(p, p + n);
    return true;
  };

  if (!copy_t("embeddings.position_embeddings.weight", {P, H}, pos_emb)) return false;
  std::vector<float> type_emb;
  if (!copy_t("embeddings.token_type_embeddings.weight", {2, H}, type_emb)) return false;
  type_emb0.assign(type_emb.begin(), type_emb.begin() + H);
  if (!copy_t("embeddings.LayerNorm.weight", {H}, emb_ln_w)) return false;
  if (!copy_t("embeddings.LayerNorm.bias", {H}, emb_ln_b)) return false;

  layers.resize(static_cast<size_t>(cfg.layers));
  for (int l = 0; l < cfg.layers; ++l) {
    LayerW& lw = layers[static_cast<size_t>(l)];
    const std::string pfx = "encoder.layer." + std::to_string(l) + ".";

    // Fused QKV: rows [0,H) = query, [H,2H) = key, [2H,3H) = value.
    const float* qw = f32_tensor(st, pfx + "attention.self.query.weight", {H, H}, err);
    if (!qw) return false;
    const float* kw = f32_tensor(st, pfx + "attention.self.key.weight", {H, H}, err);
    if (!kw) return false;
    const float* vw = f32_tensor(st, pfx + "attention.self.value.weight", {H, H}, err);
    if (!vw) return false;
    const float* qb = f32_tensor(st, pfx + "attention.self.query.bias", {H}, err);
    if (!qb) return false;
    const float* kb = f32_tensor(st, pfx + "attention.self.key.bias", {H}, err);
    if (!kb) return false;
    const float* vb = f32_tensor(st, pfx + "attention.self.value.bias", {H}, err);
    if (!vb) return false;
    lw.qkv.K = H;
    lw.qkv.N = 3 * H;
    lw.qkv.q.resize(static_cast<size_t>(3) * H * H);
    lw.qkv.scale.resize(static_cast<size_t>(3) * H);
    lw.qkv.bias.resize(static_cast<size_t>(3) * H);
    quantize_matrix(qw, H, H, lw.qkv.q.data(), lw.qkv.scale.data());
    quantize_matrix(kw, H, H, lw.qkv.q.data() + static_cast<size_t>(H) * H,
                    lw.qkv.scale.data() + H);
    quantize_matrix(vw, H, H, lw.qkv.q.data() + static_cast<size_t>(2) * H * H,
                    lw.qkv.scale.data() + 2 * H);
    std::memcpy(lw.qkv.bias.data(), qb, static_cast<size_t>(H) * sizeof(float));
    std::memcpy(lw.qkv.bias.data() + H, kb, static_cast<size_t>(H) * sizeof(float));
    std::memcpy(lw.qkv.bias.data() + 2 * H, vb, static_cast<size_t>(H) * sizeof(float));

    // Attention output projection O: [H, H].
    {
      const float* w = f32_tensor(st, pfx + "attention.output.dense.weight", {H, H}, err);
      if (!w) return false;
      lw.o.K = H;
      lw.o.N = H;
      quantize_weight(w, H, H, lw.o.q, lw.o.scale);
      const float* b = f32_tensor(st, pfx + "attention.output.dense.bias", {H}, err);
      if (!b) return false;
      lw.o.bias.assign(b, b + H);
    }
    // FFN up: [F, H].
    {
      const float* w = f32_tensor(st, pfx + "intermediate.dense.weight", {F, H}, err);
      if (!w) return false;
      lw.up.K = H;
      lw.up.N = F;
      quantize_weight(w, F, H, lw.up.q, lw.up.scale);
      const float* b = f32_tensor(st, pfx + "intermediate.dense.bias", {F}, err);
      if (!b) return false;
      lw.up.bias.assign(b, b + F);
    }
    // FFN down: [H, F].
    {
      const float* w = f32_tensor(st, pfx + "output.dense.weight", {H, F}, err);
      if (!w) return false;
      lw.down.K = F;
      lw.down.N = H;
      quantize_weight(w, H, F, lw.down.q, lw.down.scale);
      const float* b = f32_tensor(st, pfx + "output.dense.bias", {H}, err);
      if (!b) return false;
      lw.down.bias.assign(b, b + H);
    }
    if (!copy_t(pfx + "attention.output.LayerNorm.weight", {H}, lw.ln_attn_w)) return false;
    if (!copy_t(pfx + "attention.output.LayerNorm.bias", {H}, lw.ln_attn_b)) return false;
    if (!copy_t(pfx + "output.LayerNorm.weight", {H}, lw.ln_ffn_w)) return false;
    if (!copy_t(pfx + "output.LayerNorm.bias", {H}, lw.ln_ffn_b)) return false;
  }
  return true;
}

bool E5Model::Impl::create_npu(std::string& err) {
  const std::string xcl =
      kernels_dir + "/gemm_i8_e5u_" + std::to_string(kTileM) + "x" + std::to_string(kTileK) +
      "x" + std::to_string(kTileN) + ".xclbin";
  std::vector<std::string> instrs;
  instrs.reserve(kNumModes);
  for (int mode = 0; mode < kNumModes; ++mode) {
    char name[64];
    std::snprintf(name, sizeof(name), "/gemm_i8_e5u_m%02d.bin", mode);
    instrs.push_back(kernels_dir + name);
  }
  int max_k = 0, max_n = 0;
  for (int s = 0; s < kNumShapes; ++s) {
    max_k = std::max(max_k, kShapes[s].K);
    max_n = std::max(max_n, kShapes[s].N);
  }
  npu = std::make_unique<NpuUnifiedCtx>();
  if (!npu->create(xcl, instrs, kMaxM, max_k, max_n, err)) {
    npu.reset();
    return false;
  }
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
    }
  }
  // Linear weights now live in NPU BOs; drop the host copies (~21 MiB).
  for (LayerW& lw : layers) {
    lw.qkv.q.clear();
    lw.qkv.q.shrink_to_fit();
    lw.o.q.clear();
    lw.o.q.shrink_to_fit();
    lw.up.q.clear();
    lw.up.q.shrink_to_fit();
    lw.down.q.clear();
    lw.down.q.shrink_to_fit();
  }
  return true;
}

void E5Model::Impl::destroy_npu() { npu.reset(); }

bool E5Model::Impl::process_group(const std::vector<std::vector<int32_t>>& seqs, size_t i0,
                                  size_t i1, int S, int vi, EmbedResult& out, std::string& err) {
  const int B = static_cast<int>(i1 - i0);
  const int R = B * S;
  const int M = kMVariants[vi];
  const int H = cfg.hidden, F = cfg.ffn;
  const int NL = static_cast<int>(layers.size());
  const int heads = cfg.heads, hd = H / heads;
  const size_t rh = static_cast<size_t>(R) * H;

  if (X.size() < rh) {
    X.resize(rh);
    Q.resize(rh);
    K.resize(rh);
    V.resize(rh);
    ctx.resize(rh);
    X1.resize(rh);
  }
  if (row.size() < static_cast<size_t>(F)) row.resize(static_cast<size_t>(F));
  if (a_scale.size() < static_cast<size_t>(R)) a_scale.resize(static_cast<size_t>(R));
  if (scores.size() < static_cast<size_t>(S)) scores.resize(static_cast<size_t>(S));
  if (a_i8.size() < static_cast<size_t>(M) * F) a_i8.resize(static_cast<size_t>(M) * F);
  if (c_i32.size() < static_cast<size_t>(M) * F) c_i32.resize(static_cast<size_t>(M) * F);

  // Embeddings: word + absolute position + token_type(0), then embedding LN.
  std::fill(X.begin(), X.begin() + rh, 0.0f);
  for (int b = 0; b < B; ++b) {
    const auto& ids = seqs[i0 + static_cast<size_t>(b)];
    const int L = static_cast<int>(ids.size());
    for (int t = 0; t < L; ++t) {
      float* xr = X.data() + static_cast<size_t>(b * S + t) * H;
      const float* we = word_emb + static_cast<size_t>(ids[static_cast<size_t>(t)]) * H;
      const float* pe = pos_emb.data() + static_cast<size_t>(t) * H;
      for (int h = 0; h < H; ++h) xr[h] = we[h] + pe[h] + type_emb0[h];
      layernorm_row(xr, H, emb_ln_w.data(), emb_ln_b.data(), cfg.ln_eps);
    }
  }

  auto gemm = [&](int shape, int layer, int Kdim, int Ndim) -> bool {
    double npu_ms = 0.0;
    const int mode = mode_index(vi, shape);
    if (!npu->run(mode, layers[static_cast<size_t>(layer)].npu[shape], a_i8.data(),
                  c_i32.data(), M, Kdim, Ndim, &npu_ms, err)) {
      err = "NPU run failed (mode " + std::to_string(mode) + ", layer " +
            std::to_string(layer) + "): " + err;
      return false;
    }
    npu_acc_ms += npu_ms;
    return true;
  };

  for (int l = 0; l < NL; ++l) {
    const LayerW& lw = layers[static_cast<size_t>(l)];

    // 1) QKV projection on normalized hidden states X.
    quantize_matrix(X.data(), R, H, a_i8.data(), a_scale.data());
    if (M > R) std::memset(a_i8.data() + rh, 0, (static_cast<size_t>(M) - R) * H);
    if (!gemm(SH_QKV, l, H, 3 * H)) return false;
    for (int r = 0; r < R; ++r) {
      const float sa = a_scale[static_cast<size_t>(r)];
      const int32_t* acc = c_i32.data() + static_cast<size_t>(r) * 3 * H;
      const float* sc = lw.qkv.scale.data();
      const float* bi = lw.qkv.bias.data();
      float* q = Q.data() + static_cast<size_t>(r) * H;
      float* k = K.data() + static_cast<size_t>(r) * H;
      float* v = V.data() + static_cast<size_t>(r) * H;
      for (int n = 0; n < H; ++n) q[n] = static_cast<float>(acc[n]) * sa * sc[n] + bi[n];
      for (int n = 0; n < H; ++n)
        k[n] = static_cast<float>(acc[H + n]) * sa * sc[H + n] + bi[H + n];
      for (int n = 0; n < H; ++n)
        v[n] = static_cast<float>(acc[2 * H + n]) * sa * sc[2 * H + n] + bi[2 * H + n];
    }

    // 2) Multi-head self-attention per sequence (padding-masked, bidirectional).
    std::fill(ctx.begin(), ctx.begin() + rh, 0.0f);
    for (int b = 0; b < B; ++b) {
      const int L = static_cast<int>(seqs[i0 + static_cast<size_t>(b)].size());
      attention_seq(Q.data(), K.data(), V.data(), ctx.data(), b * S, L, H, heads, hd,
                    scores.data());
    }

    // 3) Attention output projection + residual + LayerNorm.
    quantize_matrix(ctx.data(), R, H, a_i8.data(), a_scale.data());
    if (M > R) std::memset(a_i8.data() + rh, 0, (static_cast<size_t>(M) - R) * H);
    if (!gemm(SH_O, l, H, H)) return false;
    for (int r = 0; r < R; ++r) {
      const float sa = a_scale[static_cast<size_t>(r)];
      const int32_t* acc = c_i32.data() + static_cast<size_t>(r) * H;
      const float* sc = lw.o.scale.data();
      const float* bi = lw.o.bias.data();
      const float* x = X.data() + static_cast<size_t>(r) * H;
      float* x1 = X1.data() + static_cast<size_t>(r) * H;
      for (int n = 0; n < H; ++n)
        x1[n] = x[n] + (static_cast<float>(acc[n]) * sa * sc[n] + bi[n]);
      layernorm_row(x1, H, lw.ln_attn_w.data(), lw.ln_attn_b.data(), cfg.ln_eps);
    }

    // 4) FFN up -> GELU -> (row quantize) -> FFN down + residual + LayerNorm.
    quantize_matrix(X1.data(), R, H, a_i8.data(), a_scale.data());
    if (M > R) std::memset(a_i8.data() + rh, 0, (static_cast<size_t>(M) - R) * H);
    if (!gemm(SH_UP, l, H, F)) return false;
    for (int r = 0; r < R; ++r) {
      const float sa = a_scale[static_cast<size_t>(r)];
      const int32_t* acc = c_i32.data() + static_cast<size_t>(r) * F;
      const float* sc = lw.up.scale.data();
      const float* bi = lw.up.bias.data();
      for (int n = 0; n < F; ++n)
        row[static_cast<size_t>(n)] =
            gelu_erf(static_cast<float>(acc[n]) * sa * sc[n] + bi[n]);
      quantize_row(row.data(), F, a_i8.data() + static_cast<size_t>(r) * F,
                   a_scale[static_cast<size_t>(r)]);
    }
    if (M > R)
      std::memset(a_i8.data() + static_cast<size_t>(R) * F, 0,
                  (static_cast<size_t>(M) - R) * F);
    if (!gemm(SH_DOWN, l, F, H)) return false;
    for (int r = 0; r < R; ++r) {
      const float sa = a_scale[static_cast<size_t>(r)];
      const int32_t* acc = c_i32.data() + static_cast<size_t>(r) * H;
      const float* sc = lw.down.scale.data();
      const float* bi = lw.down.bias.data();
      float* x1 = X1.data() + static_cast<size_t>(r) * H;
      float* x = X.data() + static_cast<size_t>(r) * H;
      for (int n = 0; n < H; ++n)
        x1[n] += static_cast<float>(acc[n]) * sa * sc[n] + bi[n];
      layernorm_row(x1, H, lw.ln_ffn_w.data(), lw.ln_ffn_b.data(), cfg.ln_eps);
      std::memcpy(x, x1, static_cast<size_t>(H) * sizeof(float));
    }
  }

  // Mean pooling over real tokens + L2 normalization.
  for (int b = 0; b < B; ++b) {
    const int L = static_cast<int>(seqs[i0 + static_cast<size_t>(b)].size());
    float* e = out.embeddings.data() + (i0 + static_cast<size_t>(b)) * H;
    for (int h = 0; h < H; ++h) e[h] = 0.0f;
    for (int t = 0; t < L; ++t) {
      const float* x = X.data() + static_cast<size_t>(b * S + t) * H;
      for (int h = 0; h < H; ++h) e[h] += x[h];
    }
    const float inv_l = 1.0f / static_cast<float>(L);
    double nrm = 0.0;
    for (int h = 0; h < H; ++h) {
      e[h] *= inv_l;
      nrm += static_cast<double>(e[h]) * static_cast<double>(e[h]);
    }
    nrm = std::sqrt(nrm);
    const double denom = std::max(nrm, 1e-12);
    const float inv = static_cast<float>(1.0 / denom);
    for (int h = 0; h < H; ++h) e[h] *= inv;
  }
  return true;
}

// --- E5Model public API -----------------------------------------------------

E5Model::E5Model() = default;
E5Model::~E5Model() { release(); }

void E5Model::release() {
  if (!impl_) return;
  impl_->destroy_npu();
  impl_->loaded = false;
  impl_.reset();
}

bool E5Model::load(const std::string& model_dir, const std::string& kernels_dir,
                   std::string& err) {
  const double t0 = now_ms();
  release();
  impl_.reset(new Impl());
  Impl& m = *impl_;
  m.model_dir = model_dir;
  m.kernels_dir = kernels_dir;
  if (!m.load_config(err)) return false;
  if (!m.load_host(err)) return false;
  if (!m.create_npu(err)) {
    m.destroy_npu();
    return false;
  }
  m.init_ms = now_ms() - t0;
  m.loaded = true;
  return true;
}

bool E5Model::ready() const { return impl_ && impl_->loaded; }

const char* E5Model::name() const { return "multilingual-e5-small"; }

const E5Config& E5Model::config() const {
  static const E5Config kEmpty;
  return impl_ ? impl_->cfg : kEmpty;
}

double E5Model::init_ms() const { return impl_ ? impl_->init_ms : 0.0; }

std::string E5Model::info_json() const {
  if (!impl_) return "{}";
  const Impl& m = *impl_;
  const bool has_npu = m.npu && m.npu->ready();
  char buf[1200];
  std::snprintf(buf, sizeof(buf),
                "{\"model\":\"multilingual-e5-small\",\"dim\":%d,\"layers\":%d,\"heads\":%d,"
                "\"ffn\":%d,\"max_pos\":%d,\"vocab\":%d,"
                "\"quant\":\"weights=int8-per-channel,activations=int8-per-row\","
                "\"m_variants\":[64,256,512],\"modes\":%d,\"instr_streams\":%d,"
                "\"contexts\":%d,\"weight_bos\":%d,\"weight_bytes\":%zu,"
                "\"loaded\":%s,\"init_ms\":%.1f}",
                m.cfg.hidden, m.cfg.layers, m.cfg.heads, m.cfg.ffn, m.cfg.max_pos, m.cfg.vocab,
                kNumModes, has_npu ? m.npu->num_instr() : 0, has_npu ? 1 : 0,
                has_npu ? m.npu->num_weights() : 0, has_npu ? m.npu->weight_bytes() : 0,
                m.loaded ? "true" : "false", m.init_ms);
  return std::string(buf);
}

bool E5Model::embed(const std::vector<std::vector<int32_t>>& inputs, EmbedResult& out,
                    std::string& err) {
  out = EmbedResult();
  if (!impl_ || !impl_->loaded) {
    err = "model not loaded";
    return false;
  }
  Impl& m = *impl_;
  if (inputs.empty()) {
    err = "inputs must contain at least one sequence";
    return false;
  }
  if (inputs.size() > 4096) {
    err = "too many sequences in one request (max 4096)";
    return false;
  }
  const int max_pos = m.cfg.max_pos;
  for (size_t b = 0; b < inputs.size(); ++b) {
    const auto& s = inputs[b];
    if (s.empty()) {
      err = "sequence " + std::to_string(b) + " is empty";
      return false;
    }
    if (static_cast<int>(s.size()) > max_pos) {
      err = "sequence " + std::to_string(b) + " exceeds max length " + std::to_string(max_pos);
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
  out.dim = m.cfg.hidden;
  out.embeddings.assign(inputs.size() * static_cast<size_t>(m.cfg.hidden), 0.0f);

  size_t i = 0;
  while (i < inputs.size()) {
    size_t j = i;
    int S = 0;
    while (j < inputs.size()) {
      const int nS = std::max(S, static_cast<int>(inputs[j].size()));
      const int nk = static_cast<int>(j - i + 1);
      if (nk * nS > kMaxM) break;
      S = nS;
      ++j;
    }
    const int R = static_cast<int>(j - i) * S;
    int vi = 0;
    while (vi < kNumVariants - 1 && kMVariants[vi] < R) ++vi;
    if (!m.process_group(inputs, i, j, S, vi, out, err)) return false;
    i = j;
  }

  out.total_ms = now_ms() - t0;
  out.npu_ms = m.npu_acc_ms;
  out.host_ms = out.total_ms - out.npu_ms;
  if (out.host_ms < 0.0) out.host_ms = 0.0;
  return true;
}
