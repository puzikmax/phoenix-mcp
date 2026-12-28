// Qwen3-0.6B models: embedding (Qwen3-Embedding-0.6B) and reranker
// (Qwen3-Reranker-0.6B). Host ops: embeddings, per-head Q/K RMSNorm, RoPE,
// causal GQA attention, RMSNorm, SwiGLU, pooling or yes/no scoring; int8
// linears run on the Phoenix NPU (unified batched int8 GEMM kernel).
#pragma once

#include "embed.h"
#include "npu_ctx.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct Qwen3Config {
  int vocab = 0;
  int hidden = 0;
  int layers = 0;
  int heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int ffn = 0;
  int max_pos = 0;  // engine limit (512: matches largest compiled M variant)
  float rms_eps = 1e-6f;
  float rope_theta = 1000000.0f;
};

// Creates one shared NPU context configured for the Qwen3 unified kernel
// (kernel modes M=64/256/512, 4 shapes). Both Qwen3-Embedding-0.6B and
// Qwen3-Reranker-0.6B can load their weights into the same context (one
// hw_context instead of two); the context must outlive both models.
std::unique_ptr<NpuUnifiedCtx> create_qwen3_npu_ctx(const std::string& kernels_dir,
                                                    std::string& err);

class Qwen3Model final : public EmbeddingModel {
 public:
  Qwen3Model();
  ~Qwen3Model() override;
  Qwen3Model(const Qwen3Model&) = delete;
  Qwen3Model& operator=(const Qwen3Model&) = delete;

  bool load(const std::string& model_dir, const std::string& kernels_dir,
            std::string& err) override;
  // Loads into an existing shared Qwen3 context (create_qwen3_npu_ctx).
  bool load_with_ctx(const std::string& model_dir, const std::string& kernels_dir,
                     NpuUnifiedCtx* shared_ctx, std::string& err);
  void release() override;

  bool ready() const override;
  const char* name() const override;
  const Qwen3Config& config() const;
  double init_ms() const override;
  std::string info_json() const override;

  bool embed(const std::vector<std::vector<int32_t>>& inputs, EmbedResult& out,
             std::string& err) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class Qwen3RerankerModel final : public RerankModel {
 public:
  Qwen3RerankerModel();
  ~Qwen3RerankerModel() override;
  Qwen3RerankerModel(const Qwen3RerankerModel&) = delete;
  Qwen3RerankerModel& operator=(const Qwen3RerankerModel&) = delete;

  bool load(const std::string& model_dir, const std::string& kernels_dir,
            std::string& err) override;
  // Loads into an existing shared Qwen3 context (create_qwen3_npu_ctx).
  bool load_with_ctx(const std::string& model_dir, const std::string& kernels_dir,
                     NpuUnifiedCtx* shared_ctx, std::string& err);
  void release() override;

  bool ready() const override;
  const char* name() const override;
  const Qwen3Config& config() const;
  double init_ms() const override;
  std::string info_json() const override;

  bool rerank(const std::vector<std::vector<int32_t>>& inputs, RerankResult& out,
              std::string& err) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
