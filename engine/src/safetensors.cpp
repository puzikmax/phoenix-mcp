#include "safetensors.h"

#include "json.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstring>
#include <limits>

namespace st {

size_t dtype_size(const std::string& dtype) {
  if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") return 2;
  if (dtype == "I8" || dtype == "U8" || dtype == "F8_E4M3" || dtype == "F8_E5M2" || dtype == "BOOL") return 1;
  return 0;
}

File::~File() { close(); }

void File::close() {
  if (map_) {
    UnmapViewOfFile(map_);
    map_ = nullptr;
  }
  if (map_handle_) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
  size_ = 0;
  data_start_ = 0;
  header_.clear();
  tensors_.clear();
  by_name_.clear();
}

bool File::open(const std::string& path, std::string& err) {
  close();

  // UTF-8 -> UTF-16 for CreateFileW.
  int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  if (wn <= 0) {
    err = "path conversion failed: " + path;
    return false;
  }
  std::wstring wpath(static_cast<size_t>(wn), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wn);

  HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    err = "cannot open " + path + " (winerr " + std::to_string(GetLastError()) + ")";
    return false;
  }
  file_handle_ = h;

  LARGE_INTEGER li;
  if (!GetFileSizeEx(h, &li) || li.QuadPart < 8) {
    err = "cannot get size / file too small: " + path;
    close();
    return false;
  }
  size_ = static_cast<size_t>(li.QuadPart);

  HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!m) {
    err = "CreateFileMapping failed (winerr " + std::to_string(GetLastError()) + ")";
    close();
    return false;
  }
  map_handle_ = m;

  void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
  if (!view) {
    err = "MapViewOfFile failed (winerr " + std::to_string(GetLastError()) + ")";
    close();
    return false;
  }
  map_ = view;

  uint64_t hlen = 0;
  std::memcpy(&hlen, map_, 8);
  if (hlen == 0 || hlen > size_ - 8 || hlen > (256ull << 20)) {
    err = "bad safetensors header length " + std::to_string(hlen);
    close();
    return false;
  }
  data_start_ = 8 + hlen;
  header_.assign(static_cast<const char*>(map_) + 8, static_cast<size_t>(hlen));

  json::Value root;
  std::string jerr;
  if (!json::parse(header_, root, jerr) || !root.is_object()) {
    err = "bad safetensors header json: " + jerr;
    close();
    return false;
  }

  const uint64_t data_size = size_ - data_start_;
  for (const auto& kv : root.obj) {
    if (kv.first == "__metadata__") continue;
    const json::Value& o = kv.second;
    if (!o.is_object()) {
      err = "tensor '" + kv.first + "' is not an object";
      close();
      return false;
    }
    TensorInfo t;
    t.name = kv.first;
    const json::Value* dt = o.find("dtype");
    const json::Value* sh = o.find("shape");
    const json::Value* off = o.find("data_offsets");
    if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() ||
        off->arr.size() != 2 || !off->arr[0].is_number() || !off->arr[1].is_number()) {
      err = "tensor '" + kv.first + "' has malformed header fields";
      close();
      return false;
    }
    t.dtype = dt->str;
    uint64_t elem = 1;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    for (const auto& d : sh->arr) {
      if (!d.is_number() || d.num < 0 ||
          d.num > static_cast<double>(std::numeric_limits<int64_t>::max())) {
        err = "tensor '" + kv.first + "' has bad shape";
        close();
        return false;
      }
      t.shape.push_back(static_cast<int64_t>(d.num));
      const uint64_t dim = static_cast<uint64_t>(d.num);
      if (dim != 0 && elem > kMaxU64 / dim) {
        err = "tensor '" + kv.first + "' shape element count overflow";
        close();
        return false;
      }
      elem *= dim;
    }
    uint64_t begin = static_cast<uint64_t>(off->arr[0].num);
    uint64_t end = static_cast<uint64_t>(off->arr[1].num);
    if (end < begin || end > data_size) {
      err = "tensor '" + kv.first + "' data_offsets out of range";
      close();
      return false;
    }
    t.offset = begin;
    t.nbytes = end - begin;
    size_t es = dtype_size(t.dtype);
    if (es != 0) {
      if (elem > kMaxU64 / static_cast<uint64_t>(es)) {
        err = "tensor '" + kv.first + "' byte size overflow";
        close();
        return false;
      }
      const uint64_t expected = elem * static_cast<uint64_t>(es);
      if (expected != t.nbytes) {
        err = "tensor '" + kv.first + "' byte size mismatch (" + std::to_string(t.nbytes) +
              " vs " + std::to_string(expected) + ")";
        close();
        return false;
      }
    }
    by_name_[t.name] = tensors_.size();
    tensors_.push_back(std::move(t));
  }
  return true;
}

const TensorInfo* File::find(const std::string& name) const {
  auto it = by_name_.find(name);
  if (it == by_name_.end()) return nullptr;
  return &tensors_[it->second];
}

const void* File::data(const TensorInfo& t) const {
  if (!map_) return nullptr;
  if (t.offset + t.nbytes > size_ - data_start_) return nullptr;
  return static_cast<const char*>(map_) + data_start_ + t.offset;
}

}  // namespace st
