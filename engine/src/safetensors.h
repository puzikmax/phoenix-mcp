// Read-only memory-mapped access to HuggingFace .safetensors files.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace st {

struct TensorInfo {
  std::string name;
  std::string dtype;  // "F32", "F16", "I64", ...
  std::vector<int64_t> shape;
  uint64_t offset = 0;  // byte offset from the start of the data section
  uint64_t nbytes = 0;
};

class File {
 public:
  File() = default;
  ~File();
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  // Maps the file read-only and parses the header. Returns false and fills
  // `err` on any I/O or format error.
  bool open(const std::string& path, std::string& err);
  void close();

  const TensorInfo* find(const std::string& name) const;
  // Pointer into the mapping for a tensor's bytes (valid until close()).
  const void* data(const TensorInfo& t) const;

  const std::vector<TensorInfo>& tensors() const { return tensors_; }
  size_t file_size() const { return size_; }

 private:
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
  void* map_ = nullptr;
  size_t size_ = 0;
  uint64_t data_start_ = 0;
  std::string header_;
  std::vector<TensorInfo> tensors_;
  std::unordered_map<std::string, size_t> by_name_;
};

// Bytes per element for common safetensors dtypes; 0 if unknown.
size_t dtype_size(const std::string& dtype);

}  // namespace st
