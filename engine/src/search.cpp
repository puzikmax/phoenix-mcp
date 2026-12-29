#include "search.h"

#include "json.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <queue>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr size_t kHeaderSize = 32;
constexpr uint32_t kSidecarVersion = 1;
constexpr char kMagic[8] = {'N', 'P', 'U', 'V', 'E', 'C', '1', '\0'};
constexpr int kMaxK = 256;
constexpr size_t kParallelMinVectors = 4096;
constexpr size_t kParallelVectorsPerThread = 2048;
constexpr unsigned kMaxSearchThreads = 8;

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

SearchHttpResponse error_response(int status, const std::string& msg) {
  SearchHttpResponse r;
  r.status = status;
  r.body = "{\"ok\":false,\"error\":\"" + json::escape_string(msg) + "\"}";
  return r;
}

uint32_t read_u32(const unsigned char* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

uint64_t read_u64(const unsigned char* p) {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// Scalar IEEE 754 half -> float (tail elements / fallback).
inline float half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // Subnormal half: normalize.
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Dot product of fp32 query with fp16 row (dim elements). AVX2 + F16C path
// processes 16 halves (two 8-wide conversions) per iteration; scalar tail.
float dot_fp16(const float* q, const uint16_t* h, int dim) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int d = 0;
  for (; d + 16 <= dim; d += 16) {
    const __m256i hv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + d));
    const __m128i lo = _mm256_castsi256_si128(hv);
    const __m128i hi = _mm256_extracti128_si256(hv, 1);
    const __m256 f0 = _mm256_cvtph_ps(lo);
    const __m256 f1 = _mm256_cvtph_ps(hi);
    acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(q + d), acc0);
    acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(q + d + 8), acc1);
  }
  __m256 acc = _mm256_add_ps(acc0, acc1);
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  float out = _mm_cvtss_f32(sum);
  for (; d < dim; ++d) out += q[d] * half_to_float(h[d]);
  return out;
}

struct MappedFile {
  HANDLE file = INVALID_HANDLE_VALUE;
  HANDLE mapping = nullptr;
  const unsigned char* data = nullptr;
  uint64_t size = 0;

  ~MappedFile() {
    if (data) UnmapViewOfFile(data);
    if (mapping) CloseHandle(mapping);
    if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
  }
};

std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return std::wstring();
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
  if (n <= 0) return std::wstring();
  std::wstring out(static_cast<size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), &out[0], n);
  return out;
}

bool map_readonly(const std::string& path, MappedFile& mf, int& status, std::string& err) {
  const std::wstring wpath = utf8_to_wide(path);
  if (wpath.empty()) {
    status = 400;
    err = "invalid sidecar path";
    return false;
  }
  // FILE_SHARE_DELETE allows the MCP to atomically replace the sidecar while a
  // search is mapping the previous version.
  mf.file = CreateFileW(wpath.c_str(), GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (mf.file == INVALID_HANDLE_VALUE) {
    const DWORD e = GetLastError();
    status = (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) ? 404 : 400;
    err = "cannot open sidecar (" + std::to_string(e) + "): " + path;
    return false;
  }
  LARGE_INTEGER li;
  if (!GetFileSizeEx(mf.file, &li) || li.QuadPart < 0) {
    status = 400;
    err = "cannot stat sidecar: " + path;
    return false;
  }
  mf.size = static_cast<uint64_t>(li.QuadPart);
  if (mf.size < kHeaderSize) {
    status = 400;
    err = "sidecar too small: " + path;
    return false;
  }
  mf.mapping = CreateFileMappingW(mf.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mf.mapping) {
    status = 500;
    err = "CreateFileMapping failed (" + std::to_string(GetLastError()) + "): " + path;
    return false;
  }
  mf.data = static_cast<const unsigned char*>(MapViewOfFile(mf.mapping, FILE_MAP_READ, 0, 0, 0));
  if (!mf.data) {
    status = 500;
    err = "MapViewOfFile failed (" + std::to_string(GetLastError()) + "): " + path;
    return false;
  }
  return true;
}

struct SidecarView {
  const unsigned char* base = nullptr;
  uint32_t dim = 0;
  size_t count = 0;
  const uint16_t* vectors = nullptr;  // [count * dim]
  const unsigned char* ids = nullptr;  // [count * 8]
};

struct Hit {
  int64_t id;
  float score;
};

struct HitBetter {
  bool operator()(const Hit& a, const Hit& b) const {
    if (a.score != b.score) return a.score > b.score;
    return a.id < b.id;
  }
};

using HitHeap = std::priority_queue<Hit, std::vector<Hit>, HitBetter>;

void scan_hit_range(const SidecarView& view, const float* query, int model_dim, size_t begin,
                    size_t end, size_t kk, HitHeap& best) {
  const size_t row_halves = static_cast<size_t>(model_dim);
  const HitBetter better;
  for (size_t r = begin; r < end; ++r) {
    int64_t id = 0;
    std::memcpy(&id, view.ids + r * 8, 8);
    const uint16_t* row = view.vectors + r * row_halves;
    const Hit h{id, dot_fp16(query, row, model_dim)};
    if (best.size() < kk) {
      best.push(h);
    } else if (better(h, best.top())) {
      best.pop();
      best.push(h);
    }
  }
}

bool validate_and_bind(const MappedFile& mf, int model_dim, SidecarView& view, int& status,
                       std::string& err) {
  if (std::memcmp(mf.data, kMagic, 8) != 0) {
    status = 400;
    err = "sidecar magic mismatch";
    return false;
  }
  const uint32_t version = read_u32(mf.data + 8);
  const uint32_t dim = read_u32(mf.data + 12);
  const uint32_t count32 = read_u32(mf.data + 16);
  const uint32_t flags = read_u32(mf.data + 20);
  const uint64_t reserved = read_u64(mf.data + 24);
  if (version != kSidecarVersion) {
    status = 400;
    err = "unsupported sidecar version: " + std::to_string(version);
    return false;
  }
  if (flags != 0 || reserved != 0) {
    status = 400;
    err = "unsupported sidecar flags/reserved fields";
    return false;
  }
  if (dim == 0 || static_cast<int>(dim) != model_dim) {
    status = 400;
    err = "sidecar dim " + std::to_string(dim) + " does not match model dim " +
          std::to_string(model_dim);
    return false;
  }
  const uint64_t count = count32;
  const uint64_t vec_bytes = count * static_cast<uint64_t>(dim) * 2ull;
  const uint64_t id_bytes = count * 8ull;
  const uint64_t expected = kHeaderSize + vec_bytes + id_bytes;
  if (mf.size != expected) {
    status = 400;
    err = "sidecar size mismatch: expected " + std::to_string(expected) + " bytes, got " +
          std::to_string(mf.size);
    return false;
  }
  view.base = mf.data;
  view.dim = dim;
  view.count = static_cast<size_t>(count);
  view.vectors = reinterpret_cast<const uint16_t*>(mf.data + kHeaderSize);
  view.ids = mf.data + kHeaderSize + vec_bytes;
  return true;
}

bool search_sidecar(const SidecarView& view, const float* query, int model_dim, int k,
                    std::vector<Hit>& hits) {
  hits.clear();
  if (view.count == 0) return true;
  const size_t kk = std::min<size_t>(static_cast<size_t>(k), view.count);
  if (kk == 0) return true;
  const HitBetter better;
  // Keep only the k best hits in a heap; the top is the worst retained hit.
  std::vector<Hit> storage;
  storage.reserve(kk);
  HitHeap best(HitBetter{}, std::move(storage));
  size_t nthreads = 1;
  if (view.count >= kParallelMinVectors) {
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t max_threads =
        std::min<size_t>(hw == 0 ? 4u : hw, kMaxSearchThreads);
    nthreads = std::min<size_t>(max_threads, view.count / kParallelVectorsPerThread);
  }
  if (nthreads <= 1) {
    scan_hit_range(view, query, model_dim, 0, view.count, kk, best);
  } else {
    const size_t chunk = (view.count + nthreads - 1) / nthreads;
    const size_t actual_threads = (view.count + chunk - 1) / chunk;
    std::vector<std::vector<Hit>> partials(actual_threads);
    std::vector<std::thread> threads;
    threads.reserve(actual_threads - 1);
    try {
      for (size_t t = 1; t < actual_threads; ++t) {
        const size_t begin = t * chunk;
        const size_t end = std::min(view.count, begin + chunk);
        threads.emplace_back([&, t, begin, end]() {
          HitHeap local;
          scan_hit_range(view, query, model_dim, begin, end, kk, local);
          auto& out = partials[t];
          out.reserve(local.size());
          while (!local.empty()) {
            out.push_back(local.top());
            local.pop();
          }
        });
      }
    } catch (...) {
      for (std::thread& th : threads) {
        if (th.joinable()) th.join();
      }
      throw;
    }
    scan_hit_range(view, query, model_dim, 0, std::min(view.count, chunk), kk, best);
    for (std::thread& th : threads) th.join();
    for (size_t t = 1; t < actual_threads; ++t) {
      for (const Hit& h : partials[t]) {
        if (best.size() < kk) {
          best.push(h);
        } else if (better(h, best.top())) {
          best.pop();
          best.push(h);
        }
      }
    }
  }
  hits.reserve(kk);
  while (!best.empty()) {
    hits.push_back(best.top());
    best.pop();
  }
  std::sort(hits.begin(), hits.end(), better);
  return true;
}

bool parse_query_ids(const json::Value& v, std::vector<int32_t>& ids, std::string& err) {
  if (!v.is_array() || v.arr.empty()) {
    err = "'query_input_ids' must be a non-empty array";
    return false;
  }
  if (v.arr.size() > 4096) {
    err = "'query_input_ids' is too long";
    return false;
  }
  ids.reserve(v.arr.size());
  for (const json::Value& e : v.arr) {
    if (!e.is_number()) {
      err = "'query_input_ids' contains a non-number";
      return false;
    }
    const double d = e.num;
    if (d != std::floor(d) || d < -2147483648.0 || d > 2147483647.0) {
      err = "'query_input_ids' contains a non-integer";
      return false;
    }
    ids.push_back(static_cast<int32_t>(d));
  }
  return true;
}

}  // namespace

SearchHttpResponse handle_vector_search(const std::string& request_body, EmbeddingModel& model) {
  const double t0 = now_ms();
  json::Value j;
  std::string perr;
  if (!json::parse(request_body, j, perr) || !j.is_object()) {
    return error_response(400, "invalid JSON body: " + perr);
  }
  const json::Value* sidecar = j.find("sidecar");
  if (!sidecar || !sidecar->is_string() || sidecar->str.empty()) {
    return error_response(400, "missing 'sidecar' string");
  }
  const json::Value* qids = j.find("query_input_ids");
  if (!qids) qids = j.find("query_ids");
  if (!qids) return error_response(400, "missing 'query_input_ids' array");
  std::vector<int32_t> ids;
  std::string ierr;
  if (!parse_query_ids(*qids, ids, ierr)) return error_response(400, ierr);

  int k = 8;
  if (const json::Value* kv = j.find("k")) {
    if (!kv->is_number()) return error_response(400, "'k' must be a number");
    const double kd = kv->num;
    if (kd != std::floor(kd) || kd < 1 || kd > kMaxK) {
      return error_response(400, "'k' must be an integer in 1.." + std::to_string(kMaxK));
    }
    k = static_cast<int>(kd);
  }

  // Embed the query on the NPU (same model as the indexed passages).
  EmbedResult emb;
  std::string eerr;
  if (!model.embed({ids}, emb, eerr)) {
    const bool runtime = eerr.rfind("NPU run failed", 0) == 0;
    return error_response(runtime ? 500 : 400, eerr);
  }
  if (emb.dim <= 0 || emb.embeddings.size() < static_cast<size_t>(emb.dim)) {
    return error_response(500, "model returned an empty query embedding");
  }
  const int dim = emb.dim;
  const float* q = emb.embeddings.data();

  const double ts = now_ms();
  MappedFile mf;
  int status = 200;
  std::string merr;
  if (!map_readonly(sidecar->str, mf, status, merr)) return error_response(status, merr);
  SidecarView view;
  if (!validate_and_bind(mf, dim, view, status, merr)) return error_response(status, merr);

  std::vector<Hit> hits;
  if (!search_sidecar(view, q, dim, k, hits)) {
    return error_response(500, "vector search failed");
  }
  const double search_ms = now_ms() - ts;
  const double total_ms = now_ms() - t0;

  std::string body;
  body.reserve(256 + hits.size() * 48);
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "{\"ok\":true,\"model\":\"%s\",\"dim\":%d,\"count\":%zu,\"k\":%d,"
                "\"embed_ms\":%.3f,\"npu_ms\":%.3f,\"search_ms\":%.3f,\"total_ms\":%.3f,"
                "\"results\":[",
                json::escape_string(model.name()).c_str(), dim, view.count, k, emb.total_ms,
                emb.npu_ms, search_ms, total_ms);
  body += buf;
  for (size_t i = 0; i < hits.size(); ++i) {
    if (i) body.push_back(',');
    std::snprintf(buf, sizeof(buf), "{\"id\":%lld,\"score\":%.6f}",
                  static_cast<long long>(hits[i].id),
                  std::isfinite(hits[i].score) ? static_cast<double>(hits[i].score) : 0.0);
    body += buf;
  }
  body += "]}";
  SearchHttpResponse resp;
  resp.status = 200;
  resp.body = std::move(body);
  return resp;
}
