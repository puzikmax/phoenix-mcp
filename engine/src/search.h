// POST /search for npu-encoder: embeds a query sequence and ranks a workspace
// vector sidecar (fp16 matrix mmapped from disk) by cosine similarity using
// AVX2 + F16C. Sidecar layout (little-endian):
//   offset  0: magic "NPUVEC1\0" (8 bytes)
//   offset  8: uint32 version = 1
//   offset 12: uint32 dim
//   offset 16: uint32 count
//   offset 20: uint32 flags = 0
//   offset 24: uint64 reserved = 0
//   offset 32: fp16 vectors[count * dim] (row-major, L2-normalized)
//   then:      int64 chunk_ids[count]
#pragma once

#include "embed.h"

#include <string>

struct SearchHttpResponse {
  int status = 200;
  std::string body;
};

// Handles a POST /search JSON body:
//   {"sidecar": "...", "query_input_ids": [..], "k": 8}
// Returns JSON response (ok/results/timings or ok=false/error).
SearchHttpResponse handle_vector_search(const std::string& request_body, EmbeddingModel& model);
