#include "embed.h"

#include "e5.h"
#include "json.h"
#include "qwen3.h"

#include <fstream>
#include <iterator>
#include <string>

namespace {

bool read_model_type(const std::string& model_dir, std::string& model_type, std::string& err) {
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
  const json::Value* mt = j.find("model_type");
  if (!mt || !mt->is_string()) {
    err = "config.json: missing model_type";
    return false;
  }
  model_type = mt->str;
  return true;
}

bool read_text_if_exists(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return true;
}

// Reranker dirs are Qwen3 architectures too; reject them as embedding models
// based on their sentence-transformers module metadata.
bool looks_like_reranker(const std::string& model_dir) {
  std::string modules;
  if (read_text_if_exists(model_dir + "/modules.json", modules)) {
    if (modules.find("LogitScore") != std::string::npos ||
        modules.find("cross_encoder") != std::string::npos) {
      return true;
    }
  }
  std::string st_config;
  if (read_text_if_exists(model_dir + "/config_sentence_transformers.json", st_config)) {
    if (st_config.find("\"CrossEncoder\"") != std::string::npos) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::unique_ptr<EmbeddingModel> create_embedding_model(const std::string& model_dir,
                                                       std::string& err) {
  std::string model_type;
  if (!read_model_type(model_dir, model_type, err)) return nullptr;
  if (looks_like_reranker(model_dir)) {
    err = "model directory is a reranker (CrossEncoder/LogitScore), not an embedding model";
    return nullptr;
  }
  if (model_type == "bert") {
    return std::make_unique<E5Model>();
  }
  if (model_type == "qwen3") {
    return std::make_unique<Qwen3Model>();
  }
  err = "unsupported model_type: " + model_type + " (supported: bert, qwen3)";
  return nullptr;
}

std::unique_ptr<RerankModel> create_reranker_model(const std::string& model_dir,
                                                   std::string& err) {
  std::string model_type;
  if (!read_model_type(model_dir, model_type, err)) return nullptr;
  if (model_type == "qwen3") {
    return std::make_unique<Qwen3RerankerModel>();
  }
  err = "unsupported reranker model_type: " + model_type + " (supported: qwen3)";
  return nullptr;
}
