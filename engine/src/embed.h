// Common embedding-model interface used by npu-encoder: one C++ model wraps
// host ops + NPU linear projections (unified int8 GEMM kernel).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct EmbedResult {
  std::vector<float> embeddings;  // [B * dim], L2-normalized
  int dim = 0;
  double total_ms = 0.0;
  double npu_ms = 0.0;   // sum of kernel-only times (start+wait)
  double host_ms = 0.0;  // total - npu
};

struct RerankResult {
  std::vector<float> scores;       // [B], P("yes") in [0, 1]
  std::vector<float> logit_diffs;  // [B], yes_logit - no_logit (monotone with score)
  double total_ms = 0.0;
  double npu_ms = 0.0;
  double host_ms = 0.0;
};

class EmbeddingModel {
 public:
  virtual ~EmbeddingModel() = default;
  virtual bool load(const std::string& model_dir, const std::string& kernels_dir,
                    std::string& err) = 0;
  virtual void release() = 0;
  virtual bool ready() const = 0;
  virtual const char* name() const = 0;
  virtual double init_ms() const = 0;
  // One-line JSON object with model/device/BO info (for GET /health).
  virtual std::string info_json() const = 0;
  // Embeds token-id sequences (each 1..max_pos ids), returning L2-normalized
  // fp32 embeddings in request order.
  virtual bool embed(const std::vector<std::vector<int32_t>>& inputs, EmbedResult& out,
                     std::string& err) = 0;
};

class RerankModel {
 public:
  virtual ~RerankModel() = default;
  virtual bool load(const std::string& model_dir, const std::string& kernels_dir,
                    std::string& err) = 0;
  virtual void release() = 0;
  virtual bool ready() const = 0;
  virtual const char* name() const = 0;
  virtual double init_ms() const = 0;
  virtual std::string info_json() const = 0;
  // Scores full prompt token-id sequences (each 1..max_pos ids) in request
  // order; returns P("yes") and yes-minus-no logit difference per sequence.
  virtual bool rerank(const std::vector<std::vector<int32_t>>& inputs, RerankResult& out,
                      std::string& err) = 0;
};

// Reads config.json `model_type` from model_dir and creates the matching model
// (`bert` -> E5Model, `qwen3` -> Qwen3Model).
std::unique_ptr<EmbeddingModel> create_embedding_model(const std::string& model_dir,
                                                       std::string& err);

// Creates the reranker model for model_dir (`qwen3` -> Qwen3RerankerModel,
// e.g. Qwen3-Reranker-0.6B). Loading is done via RerankModel::load().
std::unique_ptr<RerankModel> create_reranker_model(const std::string& model_dir,
                                                   std::string& err);
