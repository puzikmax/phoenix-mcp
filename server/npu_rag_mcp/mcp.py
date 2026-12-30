"""MCP stdio server (legacy JSON-RPC, newline-delimited). Stdlib only."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from . import __version__, config
from .embeddings import EmbeddingService
from .indexer import Indexer
from .search import WorkspaceSource, do_search
from .store import Store

INSTRUCTIONS = (
    "Local workspace RAG (npu-rag-mcp). Use rag_search to find relevant code and docs in the "
    "current workspace before answering questions about it, instead of guessing file contents. "
    "Results are compact snippets formatted as `path:start-end` with line ranges; open the file "
    "at those lines when you need exact context. Search is hybrid: lexical BM25 plus semantic "
    "vectors from the local NPU engine (RRF fusion), then a Qwen3 cross-encoder rerank stage "
    "(top candidates -> top results). It falls back to hybrid RRF or lexical BM25 when the "
    "reranker/embeddings are unavailable or backfilling. Call rag_index after large changes or "
    "switching branches, and rag_status to check indexing progress, embedding coverage, "
    "reranker and engine status. Cross-project questions: pass extra_workspaces (already "
    "indexed repository paths) to search several workspaces with one shared RRF and rerank; "
    "results are tagged with [workspace]. The path filter may start with a workspace label "
    "(e.g. 'other_repo/src/') to restrict the search to that workspace."
)

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "rag_search",
        "description": (
            "Search the current workspace (code and docs) with the local hybrid index: BM25 lexical "
            "candidates + NPU semantic vectors fused with RRF, then reranked by Qwen3-Reranker on "
            "the NPU (falls back to RRF/lexical when the engine is unavailable). Returns compact "
            "snippets with path:line ranges and scores. Best for identifiers, error text, config "
            "keys and natural-language questions about the repository."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords, identifiers, error text, or a natural-language question.",
                },
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": config.MAX_K,
                    "default": config.DEFAULT_K,
                    "description": "Number of snippets to return.",
                },
                "path": {
                    "type": "string",
                    "description": (
                        "Optional substring filter on file paths (e.g. 'src/' or '.cpp'). When "
                        "using extra_workspaces, may start with a workspace label (e.g. "
                        "'other_repo/src/') to search only that workspace."
                    ),
                },
                "extra_workspaces": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional paths of other already-indexed workspaces to search together "
                        "with the current one (shared RRF + rerank; results tagged [workspace])."
                    ),
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "rag_index",
        "description": (
            "Start a background incremental re-index of the workspace (or of specific paths), "
            "including embeddings for changed chunks. Returns immediately; poll rag_status for progress."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional files or directories (relative to the workspace) to refresh.",
                },
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": "Re-index even unchanged files.",
                },
            },
        },
    },
    {
        "name": "rag_status",
        "description": (
            "Report workspace index location, file/chunk counts, indexing progress, embedding "
            "coverage (model/dim/vectors), reranker configuration and npu-encoder engine status."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class RAGServer:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or config.workspace_root()).resolve()
        self.index_path = config.db_path(self.root)
        self.store = Store(self.index_path)
        self.store.meta_set("workspace", str(self.root))
        self.embedder = EmbeddingService(self.store, self.root)
        self.indexer = Indexer(self.store, self.root, on_change=self.embedder.wake)
        self.indexer.start()

    def close(self) -> None:
        self.indexer.stop()
        self.embedder.stop()
        self.store.close()

    # -- tools ------------------------------------------------------------

    def _open_extra_workspaces(
        self, raw_paths: list[str]
    ) -> tuple[list[WorkspaceSource], list[str]]:
        notes: list[str] = []
        candidates: list[tuple[str, Path]] = []
        current_key = os.path.normcase(str(self.root))
        seen = {current_key}
        for raw in raw_paths:
            text = raw.strip()
            if not text:
                notes.append("skipped empty extra workspace path")
                continue
            p = Path(text).expanduser()
            if not p.is_absolute():
                p = self.root / p
            try:
                root = p.resolve()
            except Exception as exc:  # noqa: BLE001
                notes.append(f"skipped {text!r}: {exc}")
                continue
            if not root.is_dir():
                notes.append(f"skipped {root}: directory not found")
                continue
            if config.is_refused_workspace_root(root):
                notes.append(f"skipped {root}: refusing home/drive root as workspace")
                continue
            key = os.path.normcase(str(root))
            if key in seen:
                if key == current_key:
                    notes.append(f"skipped {root}: already the current workspace")
                else:
                    notes.append(f"skipped {root}: duplicate extra workspace")
                continue
            seen.add(key)
            candidates.append((text, root))
        if len(candidates) > config.MAX_EXTRA_WORKSPACES:
            notes.append(
                f"only the first {config.MAX_EXTRA_WORKSPACES} extra workspaces are searched"
            )
            candidates = candidates[: config.MAX_EXTRA_WORKSPACES]
        sources: list[WorkspaceSource] = []
        for _text, root in candidates:
            db = config.db_path(root)
            if not db.is_file():
                notes.append(
                    f"skipped {root}: no index yet (run rag_index with workspace={root})"
                )
                continue
            try:
                extra_store = Store(db)
            except Exception as exc:  # noqa: BLE001
                notes.append(
                    f"skipped {root}: cannot open index ({type(exc).__name__}: {exc})"
                )
                continue
            sources.append(
                WorkspaceSource(
                    root=root,
                    store=extra_store,
                    embedder=self.embedder.for_workspace(extra_store, root),
                )
            )
        return sources, notes

    def tool_search(self, args: dict[str, Any]) -> str:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("'query' must be a non-empty string")
        try:
            k = int(args.get("k", config.DEFAULT_K))
        except (TypeError, ValueError):
            k = config.DEFAULT_K
        path = args.get("path")
        if path is not None and not isinstance(path, str):
            raise ValueError("'path' must be a string")
        raw_extras = args.get("extra_workspaces")
        extra_args: list[str] = []
        if raw_extras is not None:
            if isinstance(raw_extras, str):
                raw_extras = [raw_extras]
            if not isinstance(raw_extras, list) or not all(
                isinstance(p, str) for p in raw_extras
            ):
                raise ValueError("'extra_workspaces' must be an array of strings")
            extra_args = list(raw_extras)
        self.embedder.activate()
        sources, notes = self._open_extra_workspaces(extra_args)
        try:
            return do_search(
                self.store,
                self.indexer,
                query,
                k=k,
                path=path,
                embedder=self.embedder,
                extra_sources=sources,
                notes=notes,
            )
        finally:
            for source in sources:
                try:
                    source.store.close()
                except Exception:  # noqa: BLE001
                    pass

    def tool_index(self, args: dict[str, Any]) -> str:
        paths = args.get("paths")
        if paths is not None:
            if isinstance(paths, str):
                paths = [paths]
            if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
                raise ValueError("'paths' must be an array of strings")
        force = bool(args.get("force", False))
        self.embedder.activate()
        self.indexer.trigger(paths=paths, force=force)
        scope = "whole workspace" if not paths else ", ".join(paths)
        return f"rag_index: scheduled ({scope}{', force' if force else ''}). Poll rag_status for progress."

    def tool_status(self) -> str:
        self.embedder.activate()
        st = self.indexer.snapshot()
        stats = self.store.stats()
        lines = [
            f"server: {config.SERVER_NAME} {config.SERVER_VERSION} (Phase 2.5: hybrid BM25 + NPU embeddings + Qwen3 rerank)",
            f"workspace: {self.root}",
            f"index: {self.index_path}",
            f"files: {stats['files']} · chunks: {stats['chunks']} · indexed bytes: {stats['bytes']}",
            f"phase: {st['phase']} · pending: {st['pending']} · initial_ready: {st['initial_ready']}",
        ]
        if st["busy"] or st["total"]:
            lines.append(f"progress: {st['done']}/{st['total']}" + (f" · {st['current']}" if st["current"] else ""))
        if st["finished_at"]:
            lines.append("last_finish: " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st["finished_at"])))
        if st["last_error"]:
            lines.append(f"last_error: {st['last_error']}")

        es = self.embedder.status()
        if not es["enabled"]:
            lines.append("embeddings: disabled (NPU_RAG_EMBED=0)")
            lines.append("engine: disabled with embeddings")
            lines.append("rerank: disabled with embeddings")
            return "\n".join(lines)
        model = es["model"] or "(not set yet)"
        dim = es["dim"] or 0
        embedded = int(es["embedded"])
        total = int(es["total"])
        pct = f" ({100.0 * embedded / total:.1f}%)" if total else ""
        lines.append(
            f"embeddings: model={model} · dim={dim} · coverage={embedded}/{total}{pct} · "
            f"phase={es['phase']}"
        )
        if es["current"]:
            lines.append(f"embed_current: {es['current']}")
        sidecar_state = "present" if es["sidecar_exists"] else "missing"
        lines.append(
            f"vectors: {es['sidecar_path']} · {es['sidecar_size']} bytes · {sidecar_state}"
        )
        if es["session_chunks"]:
            rate = es["chunks_per_s"]
            lines.append(
                f"embed_stats: {es['session_chunks']} chunks, {es['session_tokens']} tokens in "
                f"{es['session_seconds']:.2f}s ({rate:.2f} chunks/s) · last_batch={es['last_batch_ms']:.1f}ms"
            )
        if es["last_error"]:
            lines.append(f"embed_error: {es['last_error']}")
        health = es["engine_health"]
        if health:
            lines.append(
                f"engine: {es['engine_url']} · running (pid={health.get('pid')}, "
                f"model={health.get('model')}, dim={health.get('dim')}, "
                f"init_ms={health.get('init_ms')}, loaded={health.get('loaded')})"
            )
        else:
            mode = "autostart on" if es["engine_autostart"] else "autostart off"
            detail = f"worker phase={es['phase']}, {mode}"
            lines.append(f"engine: {es['engine_url']} · not running ({detail})")

        rr = es.get("rerank") or {}
        if not rr.get("enabled", True):
            lines.append("rerank: disabled (NPU_RAG_RERANK=0)")
        else:
            dir_state = "present" if rr.get("dir_exists") else "missing"
            lines.append(
                f"rerank: enabled · model={rr.get('model')} · top={rr.get('top')} · "
                f"max_tokens={rr.get('max_tokens')} · dir={rr.get('dir')} ({dir_state})"
            )
            lines.append(
                f"rerank_opts: cache={'on' if rr.get('cache_enabled') else 'off'} "
                f"({rr.get('cache_entries', 0)} entries) · batch={rr.get('batch')} · "
                f"early_exit={'on' if rr.get('early_exit') else 'off'} · "
                f"bucket={'on' if rr.get('bucket') else 'off'} (slack={rr.get('bucket_slack')})"
            )
            rr_health = health.get("reranker") if isinstance(health, dict) else None
            if isinstance(rr_health, dict) and rr_health.get("loaded"):
                shared = health.get("arch") == "qwen3" and health.get("npu_contexts") == 1
                lines.append(
                    f"rerank_engine: loaded (modes={rr_health.get('modes')}, "
                    f"contexts={health.get('npu_contexts')}, shared_context={shared}, "
                    f"init_ms={rr_health.get('init_ms')})"
                )
            elif health:
                lines.append(
                    "rerank_engine: not loaded in running daemon (restart engine to enable)"
                )
            else:
                lines.append("rerank_engine: not running")
        return "\n".join(lines)

    # -- JSON-RPC ---------------------------------------------------------

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
            if name == "rag_search":
                text, is_error = self.tool_search(args), False
            elif name == "rag_index":
                text, is_error = self.tool_index(args), False
            elif name == "rag_status":
                text, is_error = self.tool_status(), False
            else:
                raise ValueError(f"unknown tool: {name}")
        except Exception as exc:  # noqa: BLE001
            text, is_error = f"{type(exc).__name__}: {exc}", True
        return {"content": [{"type": "text", "text": text}], "isError": is_error}

    def handle(self, msg: Any) -> dict[str, Any] | None:
        if not isinstance(msg, dict):
            return _error(None, -32600, "Invalid Request")
        method = msg.get("method")
        msg_id = msg.get("id")
        is_notification = "id" not in msg
        if not isinstance(method, str):
            return None if is_notification else _error(msg_id, -32600, "Invalid Request")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if method == "initialize":
            proto = params.get("protocolVersion")
            result = {
                "protocolVersion": proto if isinstance(proto, str) and proto else "2025-06-18",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": config.SERVER_NAME, "version": __version__},
                "instructions": INSTRUCTIONS,
            }
            return None if is_notification else {"jsonrpc": "2.0", "id": msg_id, "result": result}
        if is_notification:
            # notifications/initialized, notifications/cancelled, ...
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": _TOOLS}}
        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            if not isinstance(name, str):
                return _error(msg_id, -32602, "Invalid params: missing tool name")
            result = self.call_tool(name, args)
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": []}}
        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"prompts": []}}
        return _error(msg_id, -32601, f"Method not found: {method}")


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _write(obj: dict[str, Any]) -> None:
    # MCP stdio is UTF-8 regardless of the Windows console code page (cp1251, ...).
    data = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def serve_stdio(root: Path | None = None) -> int:
    try:
        sys.stderr.reconfigure(errors="backslashreplace")  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        server = RAGServer(root)
    except Exception as exc:  # noqa: BLE001
        print(f"[npu-rag-mcp] failed to start: {exc}", file=sys.stderr, flush=True)
        return 1
    try:
        stdin = sys.stdin.buffer
        for raw in stdin:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                _write(_error(None, -32700, "Parse error"))
                continue
            try:
                resp = server.handle(msg)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                msg_id = msg.get("id") if isinstance(msg, dict) else None
                resp = _error(msg_id, -32603, f"Internal error: {exc}")
            if resp is not None:
                _write(resp)
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0


def main() -> None:
    sys.exit(serve_stdio())
