"""MCP stdio server (legacy JSON-RPC, newline-delimited). Stdlib only."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from . import __version__, cleanup, config, usage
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
    "reranker/embeddings are unavailable or backfilling. rag_search accepts optional mode "
    "(hybrid|lexical|semantic), min_score (rerank-score cutoff), glob (fnmatch path filter) and "
    "max_chars (snippet size) parameters. Use rag_read to fetch the full text of a workspace "
    "file (or a line range) straight from disk when a snippet is truncated. Call rag_index "
    "after large changes or switching branches (rebuild=true resets and re-indexes everything), "
    "rag_status to check indexing progress, embedding coverage, reranker and engine status, and "
    "rag_doctor for an OK/WARN/FAIL self-diagnostics checklist. rag_cleanup removes orphaned "
    "workspace indexes (dry-run by default; confirm=true to delete). Cross-project questions: "
    "pass extra_workspaces (already indexed repository paths) to search several workspaces with "
    "one shared RRF and rerank; results are tagged with [workspace]. The path filter may start "
    "with a workspace label (e.g. 'other_repo/src/') to restrict the search to that workspace. "
    "A .npuignore file in the workspace root (gitignore syntax) excludes files from indexing."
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
                "mode": {
                    "type": "string",
                    "enum": list(config.SEARCH_MODES),
                    "default": "hybrid",
                    "description": (
                        "hybrid (default): BM25 + vector RRF. lexical: BM25 only (skip the "
                        "embedding stage). semantic: vector branch only (skip BM25 candidates); "
                        "falls back to BM25 with a note when vectors are unavailable."
                    ),
                },
                "min_score": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "description": (
                        "Drop final results whose reranker sigmoid score is below this "
                        "threshold. Ignored (with a note) when rerank is disabled or "
                        "unavailable."
                    ),
                },
                "glob": {
                    "type": "string",
                    "description": (
                        "Optional fnmatch pattern post-filter on result paths (e.g. "
                        "'src/*.py' or 'docs/*.md'), applied on top of the path substring "
                        "filter."
                    ),
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": config.MAX_CHARS_LIMIT,
                    "description": (
                        f"Override the snippet character limit (default {config.SNIPPET_MAX_CHARS})."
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
                "rebuild": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Reset all indexed rows (files/chunks/FTS) and the vectors sidecar, "
                        "then run a full force scan. The database file and server are kept."
                    ),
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
    {
        "name": "rag_read",
        "description": (
            "Read the full text of a workspace file (or a line range) straight from disk — the "
            "source of truth, unlike possibly stale index snippets. Refuses paths outside the "
            "workspace and binary files (NUL byte in the first 8 KB); files larger than "
            f"{config.READ_MAX_BYTES} bytes are refused (raise max_bytes up to the same limit)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path, relative to the workspace root or absolute inside it.",
                },
                "start": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "First line to return (1-based, inclusive). Default: 1.",
                },
                "end": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Last line to return (1-based, inclusive). Default: end of file.",
                },
                "max_bytes": {
                    "type": "integer",
                    "minimum": config.READ_MIN_BYTES,
                    "maximum": config.READ_MAX_BYTES,
                    "description": (
                        f"Refuse files larger than this (default and maximum {config.READ_MAX_BYTES})."
                    ),
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "rag_doctor",
        "description": (
            "Read-only self-diagnostics: OK/WARN/FAIL checklist for the workspace, index, "
            "embedding model and directories, npu-encoder daemon (/health), tokenizer helper, "
            "embedding coverage, sidecar, engine.log tail and free disk space, with fix hints."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "rag_cleanup",
        "description": (
            "Scan the index data home for orphaned workspace indexes (their workspace path no "
            "longer exists). Dry-run by default: lists what would be removed. Pass "
            "confirm=true to actually delete orphaned index directories only."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "confirm": {
                    "type": "boolean",
                    "default": False,
                    "description": "Delete orphaned indexes (default false = dry run).",
                },
            },
        },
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
        mode = args.get("mode", "hybrid")
        if mode is not None and not isinstance(mode, str):
            raise ValueError("'mode' must be a string")
        mode = (mode or "hybrid").strip().lower()
        if mode not in config.SEARCH_MODES:
            raise ValueError(
                f"'mode' must be one of: {', '.join(config.SEARCH_MODES)}"
            )
        min_score = args.get("min_score")
        if min_score is not None:
            try:
                min_score = float(min_score)
            except (TypeError, ValueError):
                raise ValueError("'min_score' must be a number")
            if not 0.0 <= min_score <= 1.0:
                raise ValueError("'min_score' must be between 0 and 1")
        glob = args.get("glob")
        if glob is not None and not isinstance(glob, str):
            raise ValueError("'glob' must be a string")
        max_chars = args.get("max_chars")
        if max_chars is not None:
            try:
                max_chars = int(max_chars)
            except (TypeError, ValueError):
                raise ValueError("'max_chars' must be an integer")
            if max_chars < 1 or max_chars > config.MAX_CHARS_LIMIT:
                raise ValueError(
                    f"'max_chars' must be between 1 and {config.MAX_CHARS_LIMIT}"
                )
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
                mode=mode,
                min_score=min_score,
                glob=glob,
                max_chars=max_chars,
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
        rebuild = bool(args.get("rebuild", False))
        self.embedder.activate()
        if rebuild:
            self.embedder.reset()
            self.indexer.reset_for_rebuild()
        self.indexer.trigger(paths=paths, force=force or rebuild)
        scope = "whole workspace" if not paths else ", ".join(paths)
        flags = ", ".join(
            flag
            for flag in (("force" if force else ""), ("rebuild" if rebuild else ""))
            if flag
        )
        return f"rag_index: scheduled ({scope}{', ' + flags if flags else ''}). Poll rag_status for progress."

    def tool_doctor(self) -> str:
        from . import doctor

        self.embedder.activate()
        return doctor.run_doctor(self)

    def tool_cleanup(self, args: dict[str, Any]) -> str:
        confirm = bool(args.get("confirm", False))
        indexes_root = config.data_home() / "indexes"
        if not indexes_root.is_dir():
            return f"rag_cleanup: no index directory at {indexes_root}; nothing to do."
        current_key = config.workspace_key(self.root)
        scan = cleanup.scan_orphans(indexes_root, current_key)
        orphans = scan["orphans"]
        kept = int(scan["kept"])
        if not orphans:
            return (
                f"rag_cleanup: no orphaned indexes ({kept} healthy index dir(s) under "
                f"{indexes_root})."
            )
        total_bytes = int(scan["bytes"])
        listing: list[str] = []
        for item in orphans:
            path = Path(str(item["path"]))
            workspace = str(item.get("workspace") or "")
            size = int(item.get("bytes") or 0)
            listing.append(
                f"  - {path} ({size / (1024 * 1024):.1f} MB)"
                + (f" · workspace={workspace}" if workspace else " · workspace meta unreadable")
            )
        header = (
            f"rag_cleanup: {len(orphans)} orphaned index dir(s), "
            f"{total_bytes / (1024 * 1024):.1f} MB total · {'DELETING' if confirm else 'dry run'}"
        )
        if not confirm:
            return "\n".join([header] + listing + ["(pass confirm=true to delete)"])
        removed = 0
        errors: list[str] = []
        for item in orphans:
            path = Path(str(item["path"]))
            try:
                shutil.rmtree(path)
                removed += 1
            except OSError as exc:
                errors.append(f"  - failed to remove {path}: {type(exc).__name__}: {exc}")
        out = [f"rag_cleanup: removed {removed}/{len(orphans)} orphaned index dir(s)."]
        out.extend(errors)
        return "\n".join(out)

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
        try:
            scan = cleanup.scan_orphans(
                config.data_home() / "indexes", config.workspace_key(self.root)
            )
            if scan["count"]:
                lines.append(
                    f"orphan_indexes: {scan['count']} "
                    f"({scan['bytes'] / (1024 * 1024):.1f} MB) · "
                    "run rag_cleanup with confirm=true"
                )
        except Exception:  # noqa: BLE001 - status must never fail on cleanup scan
            pass
        try:
            us = usage.aggregate_usage(
                ws_key=config.workspace_key(self.root)
            )
            if us["calls"]:
                pct = (
                    f" ({us['saved_pct']}%)"
                    if us["saved_pct"] is not None else ""
                )
                lines.append(
                    f"token_savings: ~{us['saved_tokens']} tokens{pct} · "
                    f"mcp={us['mcp_tokens']} vs baseline={us['baseline_tokens']} · "
                    f"calls={us['calls']} · searches={us['searches']} "
                    "(estimate ~4 chars/token; baseline = full matched files)"
                )
        except Exception:  # noqa: BLE001 - status must never fail on usage stats
            pass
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

    def tool_read(self, args: dict[str, Any]) -> str:
        raw = args.get("path")
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("'path' must be a non-empty string")
        p = Path(raw.strip()).expanduser()
        if not p.is_absolute():
            p = self.root / p
        try:
            resolved = p.resolve()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"cannot resolve path: {type(exc).__name__}: {exc}")
        try:
            common = Path(os.path.commonpath([str(self.root), str(resolved)]))
        except ValueError:
            raise ValueError(f"path is outside the workspace: {resolved}")
        if common != self.root:
            raise ValueError(f"path is outside the workspace: {resolved}")
        if not resolved.is_file():
            raise ValueError(f"not a file: {resolved}")
        max_bytes = args.get("max_bytes")
        if max_bytes is not None:
            try:
                max_bytes = int(max_bytes)
            except (TypeError, ValueError):
                raise ValueError("'max_bytes' must be an integer")
            max_bytes = max(config.READ_MIN_BYTES, min(config.READ_MAX_BYTES, max_bytes))
        limit = max_bytes if max_bytes is not None else config.READ_MAX_BYTES
        size = resolved.stat().st_size
        if size > limit:
            raise ValueError(
                f"file too large: {size} bytes > {limit} "
                f"(max_bytes is capped at {config.READ_MAX_BYTES})"
            )
        data = resolved.read_bytes()
        if b"\x00" in data[:8192]:
            raise ValueError("binary file (NUL byte in the first 8 KB); refusing to read")
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)
        start = args.get("start")
        end = args.get("end")
        if start is not None:
            try:
                start = int(start)
            except (TypeError, ValueError):
                raise ValueError("'start' must be an integer")
            start = max(1, min(start, total)) if total else 1
        else:
            start = 1
        if end is not None:
            try:
                end = int(end)
            except (TypeError, ValueError):
                raise ValueError("'end' must be an integer")
            end = max(start, min(end, total)) if total else start
        else:
            end = total
        rel = resolved.relative_to(self.root).as_posix()
        header = f"{rel}:{start}-{end} · {total} lines · {size} bytes"
        if start == 1 and end == total:
            header += " · full file"
        out = [header]
        if total == 0:
            out.append("(empty file)")
            return "\n".join(out)
        for i in range(start, end + 1):
            out.append(f"{i}: {lines[i - 1]}")
        if end < total:
            out.append(f"... ({total - end} more line(s); pass start/end for another range)")
        return "\n".join(out)

    # -- JSON-RPC ---------------------------------------------------------

    def _usage_roots(self, args: Any) -> list[Path]:
        roots = [self.root]
        raw = args.get("extra_workspaces") if isinstance(args, dict) else None
        if isinstance(raw, str):
            raw = [raw]
        if isinstance(raw, list):
            for item in raw[: config.MAX_EXTRA_WORKSPACES]:
                if not isinstance(item, str) or not item.strip():
                    continue
                p = Path(item.strip()).expanduser()
                if not p.is_absolute():
                    p = self.root / p
                try:
                    roots.append(p.resolve())
                except OSError:
                    roots.append(p)
        return roots

    def _record_usage(self, name: str, args: Any, text: str) -> None:
        try:
            roots = self._usage_roots(args)
            out_chars, base_chars = usage.call_chars(
                name, text, roots, current_workspace=self.root
            )
            usage.record_usage(
                config.workspace_key(self.root),
                name,
                out_chars,
                base_chars,
            )
        except Exception:  # noqa: BLE001 - stats must never break a tool call
            pass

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
            elif name == "rag_read":
                text, is_error = self.tool_read(args), False
            elif name == "rag_doctor":
                text, is_error = self.tool_doctor(), False
            elif name == "rag_cleanup":
                text, is_error = self.tool_cleanup(args), False
            else:
                raise ValueError(f"unknown tool: {name}")
        except Exception as exc:  # noqa: BLE001
            text, is_error = f"{type(exc).__name__}: {exc}", True
        if name in (
            "rag_search", "rag_index", "rag_status",
            "rag_read", "rag_doctor", "rag_cleanup",
        ):
            self._record_usage(name, args, text)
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
