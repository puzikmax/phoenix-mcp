# Repository agent instructions

## Local retrieval (npu-rag)

The `npu-rag` MCP server is connected for this repository. Use it before relying on memory, broad grep, or reading many files:

- Call `npu-rag_rag_search` first for questions about the codebase, docs, tests, or benchmark results. Use focused queries and pass `path` to narrow results when useful. In Code Mode, use `tools.npu_rag.rag_search`.
- Open the referenced files at the returned `path:start-end` ranges to verify details before answering or editing.
- After changing files in this repository, call `npu-rag_rag_index` so the index reflects the new state.
- Use `npu-rag_rag_status` to check index, embedding worker, or reranker status.

When answering repository questions, cite the supporting `path:start-end` locations.
