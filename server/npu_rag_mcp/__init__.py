"""npu-rag-mcp: local code/doc RAG MCP server for OpenCode (Phase 2.5: rerank).

Stdlib-only on purpose: the MCP process must start instantly. Heavy inference
lives in the separate npu-encoder daemon (embeddings + reranker on NPU; vector
search in C++ over a mmapped fp16 sidecar).
"""

__version__ = "0.3.0"
