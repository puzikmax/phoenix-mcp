#!/usr/bin/env python3
"""Persistent tokenizer helper subprocess for npu-rag-mcp.

The MCP server itself is stdlib-only; this helper runs under the fastflow
Python (which has `tokenizers`) and talks newline-delimited JSON over stdio so
tokenization stays fast across requests (tokenizer loaded once per model).

Protocol (UTF-8, one JSON object per line):
  -> {"cmd": "ping"}
  <- {"ok": true, "pong": true}
  -> {"cmd": "load", "model_dir": "...", "max_tokens": 512}
  <- {"ok": true, "model_dir": "...", "max_tokens": 512}
  -> {"cmd": "encode", "texts": ["..."], "prefix": "query: "}
  <- {"ok": true, "ids": [[...], ...], "lengths": [n, ...]}
  -> {"cmd": "encode_rerank", "model_dir": "...", "max_tokens": 512,
      "instruction": "...", "query": "...", "documents": ["...", ...],
      "bucket_tokens": 256, "bucket_slack": 32}
  <- {"ok": true, "ids": [[...], ...], "lengths": [n, ...],
      "prefix_tokens": 39, "suffix_tokens": 9, "body_max_tokens": 464,
      "max_tokens": 512, "bucket_trimmed": 0}
  -> {"cmd": "shutdown"}
  <- {"ok": true, "stopping": true}
Errors: {"ok": false, "error": "..."} (the helper stays alive).

Rerank pairs use the Qwen3-Reranker template: a fixed system/user prefix, a
body "<Instruct>: ...\\n<Query>: ...\\n<Document>: ..." truncated to fit inside
max_tokens, and a fixed assistant suffix (think block) at the end. Documents
that exceed the body budget are trimmed head+tail (70% head + "\\n...\\n" +
30% tail) so conclusions/returns at the end of long chunks survive.

This module is executed as a script, never imported by the MCP core.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RERANK_DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
RERANK_PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the '
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
RERANK_SUFFIX = (
    "<|im_end|>\n<|im_start|>assistant\n thinking\n\n\n</think>\n\n"
)
# When a document exceeds the pair budget, keep the beginning and the end so
# return statements / conclusions at the tail of long chunks are not lost.
RERANK_TRUNCATION_SEPARATOR = "\n...\n"
RERANK_HEAD_FRACTION = 0.7


class Helper:
    def __init__(self) -> None:
        self._compiled = None
        self._model_dir: str | None = None
        self._max_tokens = 0
        # Reranker tokenizers are cached independently of the embedding model:
        # model_dir -> (compiled tokenizer, prefix_ids, suffix_ids).
        self._rerank_models: dict[str, tuple[object, list[int], list[int]]] = {}

    def load(self, model_dir: str, max_tokens: int) -> dict:
        from tokenizers import Tokenizer, Truncation

        if not model_dir:
            raise ValueError("'model_dir' is required")
        max_tokens = int(max_tokens)
        if not (1 <= max_tokens <= 32768):
            raise ValueError("'max_tokens' out of range")
        model_path = Path(model_dir)
        tok_file = model_path / "tokenizer.json"
        if not tok_file.is_file():
            raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")
        if self._compiled is not None and self._model_dir == str(model_path) and self._max_tokens == max_tokens:
            return {"ok": True, "model_dir": str(model_path), "max_tokens": max_tokens, "reused": True}
        tok = Tokenizer.from_file(str(tok_file))
        # Truncation keeps special tokens (e5 [CLS]/[SEP], Qwen3 trailing <|endoftext|>)
        # and caps every sequence at max_tokens <= engine max_pos.
        tok.truncation = Truncation(max_length=max_tokens)
        self._compiled = tok.compile()
        self._model_dir = str(model_path)
        self._max_tokens = max_tokens
        return {"ok": True, "model_dir": str(model_path), "max_tokens": max_tokens, "reused": False}

    def encode(self, texts, prefix: str) -> dict:
        if self._compiled is None:
            raise RuntimeError("tokenizer not loaded")
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise ValueError("'texts' must be an array of strings")
        if not isinstance(prefix, str):
            raise ValueError("'prefix' must be a string")
        if not texts:
            return {"ok": True, "ids": [], "lengths": []}
        encs = self._compiled.encode_batch([prefix + t for t in texts])
        ids: list[list[int]] = []
        for enc in encs:
            seq = [int(i) for i in enc.ids]
            if not seq:
                raise ValueError("tokenizer produced an empty sequence")
            ids.append(seq)
        return {"ok": True, "ids": ids, "lengths": [len(s) for s in ids]}

    def _rerank_tokenizer(self, model_dir: str) -> tuple[object, list[int], list[int]]:
        if not model_dir:
            raise ValueError("'model_dir' is required")
        cached = self._rerank_models.get(model_dir)
        if cached is not None:
            return cached
        from tokenizers import Tokenizer
        tok_file = Path(model_dir) / "tokenizer.json"
        if not tok_file.is_file():
            raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")
        tok = Tokenizer.from_file(str(tok_file)).compile()
        prefix_ids = [int(i) for i in tok.encode(RERANK_PREFIX).ids]
        suffix_ids = [int(i) for i in tok.encode(RERANK_SUFFIX).ids]
        cached = (tok, prefix_ids, suffix_ids)
        self._rerank_models[model_dir] = cached
        return cached

    @staticmethod
    def _fit_body_ids(
        full_ids: list[int],
        limit: int,
        prefix_len: int,
        sep_ids: list[int],
    ) -> list[int]:
        """Cap a body to `limit` tokens, preserving prefix and doc head+tail."""
        if len(full_ids) <= limit:
            return full_ids
        prefix_len = min(max(0, prefix_len), len(full_ids))
        available = limit - prefix_len
        doc_ids = full_ids[prefix_len:]
        # For very small budgets (or a prefix that already fills the budget)
        # fall back to the historical head-only truncation.
        if not doc_ids or available < len(sep_ids) + 2:
            return full_ids[:limit]
        budget = available - len(sep_ids)
        head_n = max(1, int(budget * RERANK_HEAD_FRACTION))
        tail_n = budget - head_n
        if tail_n < 1:
            head_n = max(1, budget - 1)
            tail_n = max(1, budget - head_n)
        if len(doc_ids) <= head_n + tail_n:
            return full_ids[:limit]
        return full_ids[:prefix_len] + doc_ids[:head_n] + sep_ids + doc_ids[-tail_n:]

    def encode_rerank(
        self,
        model_dir: str,
        max_tokens: int,
        instruction: str | None,
        query: str,
        documents: list[str],
        bucket_tokens: int = 0,
        bucket_slack: int = 0,
    ) -> dict:
        if not isinstance(query, str):
            raise ValueError("'query' must be a string")
        if not isinstance(documents, list) or not all(isinstance(d, str) for d in documents):
            raise ValueError("'documents' must be an array of strings")
        if instruction is None:
            instruction = RERANK_DEFAULT_INSTRUCTION
        if not isinstance(instruction, str):
            raise ValueError("'instruction' must be a string")
        max_tokens = int(max_tokens)
        if not (1 <= max_tokens <= 32768):
            raise ValueError("'max_tokens' out of range")
        bucket_tokens = max(0, int(bucket_tokens or 0))
        bucket_slack = max(0, int(bucket_slack or 0))
        tok, prefix_ids, suffix_ids = self._rerank_tokenizer(model_dir)
        overhead = len(prefix_ids) + len(suffix_ids)
        body_max = max_tokens - overhead
        if body_max < 1:
            raise ValueError(
                f"'max_tokens' ({max_tokens}) is too small for the reranker template "
                f"({overhead} fixed prefix/suffix tokens)"
            )
        meta = {
            "ok": True,
            "prefix_tokens": len(prefix_ids),
            "suffix_tokens": len(suffix_ids),
            "body_max_tokens": body_max,
            "max_tokens": max_tokens,
        }
        if not documents:
            return {**meta, "ids": [], "lengths": [], "bucket_trimmed": 0}
        body_prefix = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "
        bodies = [body_prefix + doc for doc in documents]
        encs = tok.encode_batch(bodies)
        target_body = bucket_tokens - overhead if bucket_tokens > 0 else 0
        prefix_len: int | None = None
        sep_ids: list[int] = []

        def ensure_split_meta() -> tuple[int, list[int]]:
            nonlocal prefix_len, sep_ids
            if prefix_len is None:
                prefix_len = len(tok.encode(body_prefix).ids)
                sep_ids = [int(i) for i in tok.encode(RERANK_TRUNCATION_SEPARATOR).ids]
            return prefix_len, sep_ids

        trimmed = 0
        ids: list[list[int]] = []
        for enc in encs:
            full_ids = [int(i) for i in enc.ids]
            if len(full_ids) > body_max:
                pl, sp = ensure_split_meta()
                body_ids = self._fit_body_ids(full_ids, body_max, pl, sp)
            else:
                body_ids = full_ids
            total = overhead + len(body_ids)
            if (
                bucket_tokens > 0
                and bucket_slack >= 0
                and bucket_tokens < total <= bucket_tokens + bucket_slack
                and target_body >= 1
                and target_body < len(body_ids)
            ):
                pl, sp = ensure_split_meta()
                # Keep the fixed instruction/query prefix and at least a short
                # document tail; otherwise fall back to the full pair.
                if target_body - pl >= 8:
                    body_ids = self._fit_body_ids(full_ids, target_body, pl, sp)
                    trimmed += 1
            seq = prefix_ids + body_ids + suffix_ids
            if not seq:
                raise ValueError("tokenizer produced an empty sequence")
            ids.append(seq)
        return {
            **meta,
            "ids": ids,
            "lengths": [len(s) for s in ids],
            "bucket_trimmed": trimmed,
            "bucket_tokens": bucket_tokens,
            "bucket_slack": bucket_slack,
        }


def main() -> int:
    helper = Helper()
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    for raw in stdin:
        line = raw.decode("utf-8", errors="strict").strip()
        if not line:
            continue
        resp: dict
        stop = False
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("request must be a JSON object")
            cmd = req.get("cmd")
            if cmd == "ping":
                resp = {"ok": True, "pong": True}
            elif cmd == "load":
                resp = helper.load(str(req.get("model_dir", "")), int(req.get("max_tokens", 512)))
            elif cmd == "encode":
                resp = helper.encode(req.get("texts"), req.get("prefix", ""))
            elif cmd == "encode_rerank":
                resp = helper.encode_rerank(
                    str(req.get("model_dir", "")),
                    int(req.get("max_tokens", 512)),
                    req.get("instruction"),
                    req.get("query", ""),
                    req.get("documents", []),
                    int(req.get("bucket_tokens", 0)),
                    int(req.get("bucket_slack", 0)),
                )
            elif cmd == "shutdown":
                resp = {"ok": True, "stopping": True}
                stop = True
            else:
                raise ValueError(f"unknown cmd: {cmd!r}")
        except Exception as exc:  # noqa: BLE001 - report error and keep serving
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        stdout.write((json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        stdout.flush()
        if stop:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
