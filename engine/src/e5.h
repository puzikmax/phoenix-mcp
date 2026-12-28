// multilingual-e5-small encoder: host ops (embeddings, attention, LayerNorm,
// GELU, pooling) + int8 linears on the Phoenix NPU (batched int8 GEMM kernel).
#pragma once

#include "embed.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct E5Config {
  int vocab = 0;
  int hidden = 0;
  int layers = 0;
  int heads = 0;
  int ffn = 0;
  int max_pos = 0;
  float ln_eps = 1e-12f;
};

class E5Model final : public EmbeddingModel {
 public:
  E5Model();
  ~E5Model() override;
  E5Model(const E5Model&) = delete;
  E5Model& operator=(const E5Model&) = delete;

  // Loads config.json + model.safetensors from `model_dir`, quantizes linear
  // weights (per-output-channel symmetric int8) and uploads them to NPU BOs
  // for every compiled M variant found in `kernels_dir`.
  bool load(const std::string& model_dir, const std::string& kernels_dir,
            std::string& err) override;
  void release() override;

  bool ready() const override;
  const char* name() const override;
  const E5Config& config() const;
  double init_ms() const override;
  // One-line JSON object with model/device/BO info (for GET /health).
  std::string info_json() const override;

  // Embeds B token-id sequences (each 1..max_pos ids). Returns L2-normalized
  // fp32 embeddings. Sequences are greedily packed into M-variant batches.
  bool embed(const std::vector<std::vector<int32_t>>& inputs, EmbedResult& out,
             std::string& err) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
