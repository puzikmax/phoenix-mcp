// npu-encoder: local HTTP daemon that runs an embedding encoder
// (multilingual-e5-small or Qwen3-Embedding-0.6B, auto-detected from
// config.json model_type) with int8 GEMMs on the Phoenix NPU (XDNA1 / AIE2)
// and fp32 host ops. Qwen3-Reranker-0.6B can be loaded alongside the embedding
// model and shares its Qwen3 NPU context when both are Qwen3.
//
// Endpoints (127.0.0.1):
//   GET  /health  -> model/device/BO status (+ reranker info when loaded)
//   POST /embed   -> {"inputs": [[token ids...], ...]} -> normalized embeddings
//   POST /rerank  -> {"inputs": [[token ids...], ...]} -> P(yes) + logit diffs
//   POST /search  -> {"sidecar": path, "query_input_ids": [...], "k": N}
//                    -> AVX2 cosine over mmapped fp16 vector sidecar
//   POST /shutdown -> graceful exit (local management)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "embed.h"
#include "http.h"
#include "json.h"
#include "qwen3.h"
#include "search.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

volatile bool g_stop = false;

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::string to_utf8(const std::wstring& w) {
  if (w.empty()) return std::string();
  int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0,
                              nullptr, nullptr);
  std::string out(static_cast<size_t>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), &out[0], n, nullptr,
                      nullptr);
  return out;
}

std::filesystem::path exe_dir() {
  wchar_t buf[MAX_PATH * 4];
  DWORD n = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])));
  if (n == 0) return std::filesystem::current_path();
  std::filesystem::path p(std::wstring(buf, n));
  return p.parent_path();
}

HttpResponse json_response(int status, std::string body) {
  HttpResponse r;
  r.status = status;
  r.content_type = "application/json";
  r.body = std::move(body);
  return r;
}

std::string error_json(const std::string& msg) {
  return "{\"ok\":false,\"error\":\"" + json::escape_string(msg) + "\"}";
}

std::string health_json(const EmbeddingModel& model, const RerankModel* reranker,
                        int npu_contexts) {
  const std::string info = model.info_json();
  std::string body = "{\"ok\":true,\"service\":\"npu-encoder\",\"pid\":" +
                     std::to_string(static_cast<long long>(GetCurrentProcessId())) +
                     ",\"device\":\"Phoenix NPU (XDNA1/AIE2, XRT)\",";
  if (info.size() > 1 && info.front() == '{') {
    body += info.substr(1);
  } else {
    body += info + "}";
  }
  if (!body.empty() && body.back() == '}') body.pop_back();
  body += ",\"npu_contexts\":" + std::to_string(npu_contexts);
  if (reranker && reranker->ready()) {
    body += ",\"reranker\":" + reranker->info_json();
  } else {
    body += ",\"reranker\":null";
  }
  body += "}";
  return body;
}

// Parses {"inputs": [[id, id, ...], ...]}.
bool parse_embed_request(const std::string& body, std::vector<std::vector<int32_t>>& seqs,
                         std::string& err) {
  json::Value j;
  std::string jerr;
  if (!json::parse(body, j, jerr) || !j.is_object()) {
    err = "invalid JSON body: " + jerr;
    return false;
  }
  const json::Value* inputs = j.find("inputs");
  if (!inputs || !inputs->is_array()) {
    err = "missing 'inputs' array";
    return false;
  }
  if (inputs->arr.empty()) {
    err = "'inputs' must contain at least one sequence";
    return false;
  }
  if (inputs->arr.size() > 4096) {
    err = "too many sequences in 'inputs' (max 4096)";
    return false;
  }
  seqs.clear();
  seqs.reserve(inputs->arr.size());
  for (size_t b = 0; b < inputs->arr.size(); ++b) {
    const json::Value& s = inputs->arr[b];
    if (!s.is_array()) {
      err = "inputs[" + std::to_string(b) + "] is not an array";
      return false;
    }
    if (s.arr.empty()) {
      err = "inputs[" + std::to_string(b) + "] is empty";
      return false;
    }
    std::vector<int32_t> ids;
    ids.reserve(s.arr.size());
    for (const json::Value& e : s.arr) {
      if (!e.is_number()) {
        err = "inputs[" + std::to_string(b) + "] contains a non-number token id";
        return false;
      }
      const double v = e.num;
      if (v != std::floor(v) || v < -2147483648.0 || v > 2147483647.0) {
        err = "inputs[" + std::to_string(b) + "] contains a non-integer token id";
        return false;
      }
      ids.push_back(static_cast<int32_t>(v));
    }
    seqs.push_back(std::move(ids));
  }
  return true;
}

std::string embed_response_json(const EmbedResult& res) {
  std::string body;
  body.reserve(128 + res.embeddings.size() * 12);
  char tmp[256];
  const size_t count = res.dim > 0 ? res.embeddings.size() / static_cast<size_t>(res.dim) : 0;
  std::snprintf(tmp, sizeof(tmp),
                "{\"ok\":true,\"dim\":%d,\"count\":%zu,\"total_ms\":%.3f,\"npu_ms\":%.3f,"
                "\"host_ms\":%.3f,\"embeddings\":[",
                res.dim, count, res.total_ms, res.npu_ms, res.host_ms);
  body += tmp;
  char num[32];
  for (size_t b = 0; b < count; ++b) {
    if (b) body.push_back(',');
    body.push_back('[');
    const size_t base = b * static_cast<size_t>(res.dim);
    for (int h = 0; h < res.dim; ++h) {
      if (h) body.push_back(',');
      float v = res.embeddings[base + static_cast<size_t>(h)];
      if (!std::isfinite(v)) v = 0.0f;
      std::snprintf(num, sizeof(num), "%.9g", static_cast<double>(v));
      body += num;
    }
    body.push_back(']');
  }
  body += "]}";
  return body;
}

std::string rerank_response_json(const RerankModel& model, const RerankResult& res) {
  std::string body;
  const size_t count = res.scores.size();
  body.reserve(256 + count * 40);
  char tmp[256];
  std::snprintf(tmp, sizeof(tmp),
                "{\"ok\":true,\"model\":\"%s\",\"count\":%zu,\"total_ms\":%.3f,"
                "\"npu_ms\":%.3f,\"host_ms\":%.3f,\"scores\":[",
                model.name(), count, res.total_ms, res.npu_ms, res.host_ms);
  body += tmp;
  char num[32];
  for (size_t b = 0; b < count; ++b) {
    if (b) body.push_back(',');
    float v = res.scores[b];
    if (!std::isfinite(v)) v = 0.0f;
    std::snprintf(num, sizeof(num), "%.9g", static_cast<double>(v));
    body += num;
  }
  body += "],\"logit_diffs\":[";
  for (size_t b = 0; b < count; ++b) {
    if (b) body.push_back(',');
    float v = b < res.logit_diffs.size() ? res.logit_diffs[b] : 0.0f;
    if (!std::isfinite(v)) v = 0.0f;
    std::snprintf(num, sizeof(num), "%.9g", static_cast<double>(v));
    body += num;
  }
  body += "]}";
  return body;
}

void usage() {
  std::fprintf(stderr,
               "usage: npu-encoder [--model-dir DIR] [--kernels-dir DIR]\n"
               "                   [--reranker-dir DIR | --no-reranker]\n"
               "                   [--host 127.0.0.1] [--port N]\n"
               "env: NPU_RAG_MODEL_DIR, NPU_RAG_KERNELS_DIR, NPU_RAG_RERANKER_DIR,\n"
               "     NPU_RAG_RERANK (0 disables reranker), NPU_RAG_ENGINE_HOST,\n"
               "     NPU_RAG_ENGINE_PORT (default port 17653)\n");
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stderr, nullptr, _IONBF, 0);
  setvbuf(stdout, nullptr, _IONBF, 0);

  std::filesystem::path ed = exe_dir();
  std::string model_dir = (ed / ".." / ".." / ".." / ".." / "models" / "multilingual-e5-small")
                              .lexically_normal()
                              .string();
  std::string reranker_dir =
      (ed / ".." / ".." / ".." / ".." / "models" / "Qwen3-Reranker-0.6B")
          .lexically_normal()
          .string();
  bool reranker_explicit = false;
  bool reranker_disabled = false;
  std::string kernels_dir =
      (ed / ".." / ".." / ".." / "build" / "kernels").lexically_normal().string();
  std::string host = "127.0.0.1";
  int port = 17653;

  if (const char* e = std::getenv("NPU_RAG_MODEL_DIR")) {
    if (*e) model_dir = e;
  }
  if (const char* e = std::getenv("NPU_RAG_RERANKER_DIR")) {
    if (*e) {
      reranker_dir = e;
      reranker_explicit = true;
    }
  }
  if (const char* e = std::getenv("NPU_RAG_RERANK")) {
    if (std::string(e) == "0") reranker_disabled = true;
  }
  if (const char* e = std::getenv("NPU_RAG_KERNELS_DIR")) kernels_dir = e;
  if (const char* e = std::getenv("NPU_RAG_ENGINE_HOST")) host = e;
  if (const char* e = std::getenv("NPU_RAG_ENGINE_PORT")) port = std::atoi(e);

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "npu-encoder: %s requires a value\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model-dir") model_dir = need("--model-dir");
    else if (a == "--kernels-dir") kernels_dir = need("--kernels-dir");
    else if (a == "--reranker-dir") {
      reranker_dir = need("--reranker-dir");
      reranker_explicit = true;
    } else if (a == "--no-reranker") reranker_disabled = true;
    else if (a == "--host") host = need("--host");
    else if (a == "--port") port = std::atoi(need("--port"));
    else if (a == "--help" || a == "-h") {
      usage();
      return 0;
    } else {
      std::fprintf(stderr, "npu-encoder: unknown argument %s\n", a.c_str());
      usage();
      return 2;
    }
  }
  if (port <= 0 || port > 65535) {
    std::fprintf(stderr, "npu-encoder: bad port %d\n", port);
    return 2;
  }

  bool load_reranker = false;
  if (!reranker_disabled) {
    std::error_code ec;
    const bool exists =
        std::filesystem::exists(reranker_dir, ec) && std::filesystem::is_directory(reranker_dir, ec);
    if (exists) {
      load_reranker = true;
    } else if (reranker_explicit) {
      std::fprintf(stderr, "[npu-encoder] reranker dir not found: %s\n", reranker_dir.c_str());
      return 1;
    } else {
      std::fprintf(stderr,
                   "[npu-encoder] reranker model not found at %s; /rerank disabled "
                   "(pass --reranker-dir DIR)\n",
                   reranker_dir.c_str());
    }
  }

  std::fprintf(stderr, "[npu-encoder] model dir:    %s\n", model_dir.c_str());
  std::fprintf(stderr, "[npu-encoder] kernels dir:  %s\n", kernels_dir.c_str());
  if (load_reranker) std::fprintf(stderr, "[npu-encoder] reranker dir: %s\n", reranker_dir.c_str());
  std::fprintf(stderr, "[npu-encoder] loading model + NPU contexts...\n");

  std::string err;
  std::unique_ptr<NpuUnifiedCtx> shared_ctx;
  std::unique_ptr<EmbeddingModel> model;
  std::unique_ptr<RerankModel> reranker;
  int npu_contexts = 1;

  std::unique_ptr<EmbeddingModel> created = create_embedding_model(model_dir, err);
  if (!created) {
    std::fprintf(stderr, "[npu-encoder] FAILED to create model: %s\n", err.c_str());
    return 1;
  }
  Qwen3Model* q3_embed = dynamic_cast<Qwen3Model*>(created.get());
  if (load_reranker && q3_embed) {
    shared_ctx = create_qwen3_npu_ctx(kernels_dir, err);
    if (!shared_ctx) {
      std::fprintf(stderr, "[npu-encoder] FAILED to create NPU context: %s\n", err.c_str());
      return 1;
    }
    if (!q3_embed->load_with_ctx(model_dir, kernels_dir, shared_ctx.get(), err)) {
      std::fprintf(stderr, "[npu-encoder] FAILED to load model: %s\n", err.c_str());
      return 1;
    }
    model = std::move(created);
    std::fprintf(stderr, "[npu-encoder] loaded in %.1f ms: %s\n", model->init_ms(),
                 model->info_json().c_str());

    std::unique_ptr<RerankModel> created_r = create_reranker_model(reranker_dir, err);
    if (!created_r) {
      std::fprintf(stderr, "[npu-encoder] FAILED to create reranker: %s\n", err.c_str());
      return 1;
    }
    Qwen3RerankerModel* q3_r = dynamic_cast<Qwen3RerankerModel*>(created_r.get());
    if (!q3_r || !q3_r->load_with_ctx(reranker_dir, kernels_dir, shared_ctx.get(), err)) {
      std::fprintf(stderr, "[npu-encoder] FAILED to load reranker: %s\n", err.c_str());
      return 1;
    }
    reranker = std::move(created_r);
    npu_contexts = 1;
    std::fprintf(stderr, "[npu-encoder] loaded reranker in %.1f ms: %s\n", reranker->init_ms(),
                 reranker->info_json().c_str());
    std::fprintf(stderr, "[npu-encoder] NPU contexts: 1 (shared Qwen3 embedding + reranker)\n");
  } else {
    if (!created->load(model_dir, kernels_dir, err)) {
      std::fprintf(stderr, "[npu-encoder] FAILED to load model: %s\n", err.c_str());
      return 1;
    }
    model = std::move(created);
    std::fprintf(stderr, "[npu-encoder] loaded in %.1f ms: %s\n", model->init_ms(),
                 model->info_json().c_str());
    if (load_reranker) {
      std::unique_ptr<RerankModel> created_r = create_reranker_model(reranker_dir, err);
      if (!created_r) {
        std::fprintf(stderr, "[npu-encoder] FAILED to create reranker: %s\n", err.c_str());
        return 1;
      }
      if (!created_r->load(reranker_dir, kernels_dir, err)) {
        std::fprintf(stderr, "[npu-encoder] FAILED to load reranker: %s\n", err.c_str());
        return 1;
      }
      reranker = std::move(created_r);
      npu_contexts = 2;
      std::fprintf(stderr, "[npu-encoder] loaded reranker in %.1f ms: %s\n", reranker->init_ms(),
                   reranker->info_json().c_str());
      std::fprintf(stderr, "[npu-encoder] NPU contexts: 2 (embedding + reranker)\n");
    }
  }

  HttpServer server;
  if (!server.listen(host, port, err)) {
    std::fprintf(stderr, "[npu-encoder] FAILED to listen: %s\n", err.c_str());
    return 1;
  }
  std::fprintf(stderr, "[npu-encoder] listening on http://%s:%d\n", host.c_str(), server.port());

  HttpServer::Handler handler = [&](const HttpRequest& req) -> HttpResponse {
    const double t0 = now_ms();
    HttpResponse resp;
    if (req.method == "GET" && req.path == "/health") {
      resp = json_response(200, health_json(*model, reranker.get(), npu_contexts));
    } else if (req.method == "POST" && req.path == "/embed") {
      std::vector<std::vector<int32_t>> seqs;
      std::string perr;
      if (!parse_embed_request(req.body, seqs, perr)) {
        resp = json_response(400, error_json(perr));
      } else {
        EmbedResult res;
        std::string eerr;
        if (!model->embed(seqs, res, eerr)) {
          const bool runtime = eerr.rfind("NPU run failed", 0) == 0;
          resp = json_response(runtime ? 500 : 400, error_json(eerr));
        } else {
          resp = json_response(200, embed_response_json(res));
          std::fprintf(stderr, "[req] POST /embed count=%zu -> 200 (%.2f ms, npu %.2f ms)\n",
                       seqs.size(), now_ms() - t0, res.npu_ms);
        }
      }
    } else if (req.method == "POST" && req.path == "/rerank") {
      if (!reranker || !reranker->ready()) {
        resp = json_response(
            400, error_json("reranker model not loaded (start npu-encoder with --reranker-dir DIR)"));
      } else {
        std::vector<std::vector<int32_t>> seqs;
        std::string perr;
        if (!parse_embed_request(req.body, seqs, perr)) {
          resp = json_response(400, error_json(perr));
        } else {
          RerankResult res;
          std::string eerr;
          if (!reranker->rerank(seqs, res, eerr)) {
            const bool runtime = eerr.rfind("NPU run failed", 0) == 0;
            resp = json_response(runtime ? 500 : 400, error_json(eerr));
          } else {
            resp = json_response(200, rerank_response_json(*reranker, res));
            std::fprintf(stderr, "[req] POST /rerank count=%zu -> 200 (%.2f ms, npu %.2f ms)\n",
                         seqs.size(), now_ms() - t0, res.npu_ms);
          }
        }
      }
    } else if (req.method == "POST" && req.path == "/search") {
      SearchHttpResponse sr = handle_vector_search(req.body, *model);
      resp = json_response(sr.status, std::move(sr.body));
    } else if (req.method == "POST" && req.path == "/shutdown") {
      resp = json_response(200, "{\"ok\":true,\"shutting_down\":true}");
      g_stop = true;
    } else {
      resp = json_response(404, error_json("not found: " + req.method + " " + req.path));
    }
    const double dt = now_ms() - t0;
    if (!((req.path == "/embed" || req.path == "/rerank") && resp.status == 200)) {
      std::fprintf(stderr, "[req] %s %s -> %d (%.2f ms)\n", req.method.c_str(), req.path.c_str(),
                   resp.status, dt);
    }
    return resp;
  };

  server.serve(handler, &g_stop);
  server.close();
  if (reranker) reranker->release();
  model->release();
  shared_ctx.reset();
  std::fprintf(stderr, "[npu-encoder] stopped\n");
  return 0;
}
