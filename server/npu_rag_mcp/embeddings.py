"""Background chunk embeddings via npu-encoder + vector sidecar (stdlib only).

State model:
  * SQLite meta (`embed_model`, `embed_dim`, `embed_version`, `embed_count`,
    `embed_updated_at`) records which model/dim/version the sidecar belongs to.
  * `vectors.bin` next to `index.sqlite` is an fp16 matrix + chunk id table
    (see vectors.py); the engine mmaps it for AVX2 cosine in POST /search.
  * An in-memory dict {chunk_id: fp16 bytes} mirrors the sidecar; updates are
    batched and written atomically, pruning vectors of deleted/replaced chunks.
  * A background worker lazily starts the daemon (one per machine via fixed
    port + lock file), tokenizes missing chunks via the fastflow helper
    subprocess, calls POST /embed and appends fp16 rows. Model/version change
    resets the sidecar and re-embeds all chunks.

Query path: `search_vectors` talks to the same daemon (`POST /search`), which
embeds the query on the NPU and ranks the sidecar; failures are reported so
the lexical BM25 path keeps working.
"""

from __future__ import annotations

import hashlib
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import config, vectors
from .engine_client import EngineClient
from .store import Store
from .tokenizer_client import TokenizerClient

META_MODEL = "embed_model"
META_DIM = "embed_dim"
META_VERSION = "embed_version"
META_COUNT = "embed_count"
META_UPDATED = "embed_updated_at"

_RERANK_MAX_POS = 512
# Incremental sidecar flushes are full rewrites whose cost grows with the index.
# Rewriting a large sidecar every few batches makes backfill write O(n^2) bytes.
# Flush once pending rows are a small fraction of the table (so the table grows
# geometrically and total write volume is ~linear) or when the staleness bound
# is hit. Very slow rewrites (>6 s) also stretch the bound to keep I/O <=~10%.
_VECTOR_FLUSH_MIN_ROWS = 16
_VECTOR_FLUSH_FRACTION = 0.05
_VECTOR_FLUSH_STALENESS_SECONDS = 60.0
_VECTOR_FLUSH_COST_RATIO = 10.0


def _flush_due(
    pending_rows: int,
    total_rows: int,
    elapsed: float,
    flush_seconds: float,
) -> bool:
    """Whether the dirty sidecar should be flushed now.

    `total_rows` is the current table size (not the target): a 5% growth step
    keeps early flushes small and bounds total rewrite volume to ~constant times
    the final sidecar. The time check is a staleness bound for searches, scaled
    up only when a full rewrite itself is slow.
    """
    max_elapsed = max(
        _VECTOR_FLUSH_STALENESS_SECONDS,
        float(flush_seconds) * _VECTOR_FLUSH_COST_RATIO,
    )
    if elapsed >= max_elapsed:
        return True
    progress = max(
        _VECTOR_FLUSH_MIN_ROWS,
        math.ceil(max(1, total_rows) * _VECTOR_FLUSH_FRACTION),
    )
    return pending_rows >= progress


def _pack_rerank_inputs(inputs: list[list[int]]) -> tuple[list[list[int]], list[int]]:
    """Orders rerank sequences so the engine can pack adjacent pairs into M=512.

    The engine packs consecutive sequences while their total length is <= 512,
    so a greedy two-pointer order (longest + shortest) avoids leaving large
    sequences as solo M=512 passes. Returns (packed_inputs, packed_to_original).
    """
    n = len(inputs)
    if n <= 1:
        return list(inputs), list(range(n))
    by_len = sorted(range(n), key=lambda i: (len(inputs[i]), i))
    lo, hi = 0, n - 1
    order: list[int] = []
    while lo <= hi:
        if lo == hi:
            order.append(by_len[lo])
            break
        short_i = by_len[lo]
        long_i = by_len[hi]
        if len(inputs[short_i]) == len(inputs[long_i]):
            order.extend(by_len[lo : hi + 1])
            break
        if len(inputs[long_i]) + len(inputs[short_i]) <= _RERANK_MAX_POS:
            order.append(long_i)
            order.append(short_i)
            hi -= 1
            lo += 1
        else:
            order.append(long_i)
            hi -= 1
    return [inputs[i] for i in order], order


def chunk_embed_text(row: dict[str, Any]) -> str:
    """Stable text representation of a chunk sent to the embedding model."""
    parts = [str(row.get("path") or "")]
    sym = str(row.get("symbol") or "").strip()
    if sym:
        parts.append(sym)
    parts.append(str(row.get("content") or ""))
    return "\n".join(p for p in parts if p)


def chunk_rerank_text(row: dict[str, Any]) -> str:
    """Document text passed to the cross-encoder reranker for one chunk."""
    return chunk_embed_text(row)


# Bump when tokenizer-side truncation changes the scored token pair for the
# same (model, settings, query, document) tuple, e.g. head-only -> head+tail.
_RERANK_CACHE_FORMAT = "trunc=ht70-v1"


def _rerank_cache_key(
    model: str,
    instruction: str,
    max_tokens: int,
    bucket_tokens: int,
    bucket_slack: int,
    query: str,
    document: str,
) -> str:
    """Stable cache key: any input that changes the scored token pair invalidates it."""
    h = hashlib.sha256()
    parts = (
        model,
        _RERANK_CACHE_FORMAT,
        instruction,
        str(max_tokens),
        str(bucket_tokens),
        str(bucket_slack),
        query,
        document,
    )
    for part in parts:
        raw = part.encode("utf-8", errors="replace")
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return h.hexdigest()


class EmbeddingService:
    def __init__(
        self,
        store: Store,
        root: Path,
        *,
        client: Any | None = None,
        tokenizer: Any | None = None,
        query_only: bool = False,
    ) -> None:
        self.store = store
        self.root = Path(root)
        self.sidecar_path = config.vectors_path(self.root)
        self._client = client if client is not None else EngineClient()
        self._tokenizer = tokenizer if tokenizer is not None else TokenizerClient()
        self._query_only = bool(query_only)
        self._lock = threading.RLock()
        self._cond = threading.Condition()
        self._state_loaded = False
        self._model_name = ""
        self._dim = 0
        self._vectors: dict[int, bytes] = {}
        self._meta_model = ""
        self._meta_dim = 0
        self._meta_version = 0
        self._meta_count = 0
        self._active = False
        self._worker_started = False
        self._stop = False
        self._thread: threading.Thread | None = None
        self._idle = True
        self._wake_gen = 0
        self._retry_at = 0.0
        self._phase = "idle"
        self._current = ""
        self._last_error: str | None = None
        self._engine_health: dict[str, Any] | None = None
        self._session_started_at: float | None = None
        self._session_chunks = 0
        self._session_tokens = 0
        self._session_embed_seconds = 0.0
        self._last_batch_ms = 0.0
        self._last_embed_at: float | None = None

    # -- public lifecycle -------------------------------------------------

    def for_workspace(self, store: Store, root: Path) -> "EmbeddingService":
        """Query-only service for another workspace sharing engine/tokenizer.

        The caller owns the extra store and must not call `stop()` on the
        returned service (that would close the shared tokenizer subprocess).
        """
        return EmbeddingService(
            store,
            root,
            client=self._client,
            tokenizer=self._tokenizer,
            query_only=True,
        )

    def activate(self) -> None:
        """Starts the background embedding worker lazily (first MCP request)."""
        if not config.embed_enabled():
            with self._lock:
                self._phase = "disabled"
            return
        start_thread = False
        with self._cond:
            if self._active and self._worker_started:
                return
            self._active = True
            self._wake_gen += 1
            if not self._worker_started and not self._stop:
                self._worker_started = True
                start_thread = True
                self._thread = threading.Thread(
                    target=self._worker_loop, name="npu-rag-embedder", daemon=True
                )
            self._cond.notify_all()
        if start_thread and self._thread is not None:
            self._thread.start()

    def wake(self) -> None:
        """Signals that the lexical index changed (new/updated/deleted chunks)."""
        with self._cond:
            self._wake_gen += 1
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        try:
            self._tokenizer.close()
        except Exception:
            pass

    def reset(self) -> None:
        """Drop in-memory vector state after a store rebuild (sidecar deleted).

        The next state load re-reads the (now empty) meta, and the background
        worker rebuilds the sidecar from scratch.
        """
        with self._lock:
            self._vectors = {}
            self._model_name = ""
            self._dim = 0
            self._meta_version = 0
            self._meta_count = 0
            self._state_loaded = False

    # -- state helpers ----------------------------------------------------

    def _set_meta_locked(self, model: str, dim: int, count: int) -> None:
        self.store.meta_set_many(
            {
                META_MODEL: model,
                META_DIM: str(dim),
                META_VERSION: str(vectors.VERSION),
                META_COUNT: str(count),
                META_UPDATED: str(time.time()),
            }
        )

    def _load_state_locked(self) -> None:
        if self._state_loaded:
            return
        self._state_loaded = True
        self._model_name = self.store.meta_get(META_MODEL) or ""
        try:
            self._dim = int(self.store.meta_get(META_DIM) or 0)
        except ValueError:
            self._dim = 0
        try:
            self._meta_version = int(self.store.meta_get(META_VERSION) or 0)
        except ValueError:
            self._meta_version = 0
        try:
            self._meta_count = int(self.store.meta_get(META_COUNT) or 0)
        except ValueError:
            self._meta_count = 0
        self._meta_model = self._model_name
        self._meta_dim = self._dim
        self._vectors = {}
        if not self._model_name or self._dim <= 0 or self._meta_version != vectors.VERSION:
            if self._query_only:
                self._meta_count = 0
            return
        if self._query_only:
            # Extra-workspace search only needs the vector count; the daemon
            # mmaps/reads the sidecar itself, so avoid loading all rows into RAM.
            self._meta_count = 0
            try:
                if self.sidecar_path.exists():
                    hdr = vectors.read_sidecar_header(self.sidecar_path)
                    if hdr["dim"] == self._dim:
                        self._meta_count = int(hdr["count"])
            except Exception:  # noqa: BLE001 - bad sidecar -> no vectors
                self._meta_count = 0
            return
        try:
            if self.sidecar_path.exists():
                sdim, rows = vectors.read_sidecar(self.sidecar_path)
                if sdim == self._dim:
                    self._vectors = rows
        except Exception as exc:  # noqa: BLE001 - corrupt sidecar -> rebuild
            print(f"[npu-rag-mcp] ignoring unreadable vector sidecar: {exc}", file=sys.stderr, flush=True)
            self._vectors = {}

    def _sync_with_engine(self, health: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Aligns metadata/sidecar with the model served by the engine."""
        name = str(health.get("model") or "")
        try:
            dim = int(health.get("dim") or 0)
        except (TypeError, ValueError):
            dim = 0
        key = config.MODEL_KEY_BY_NAME.get(name)
        spec = config.MODEL_SPECS.get(key) if key else None
        if spec is None:
            raise RuntimeError(f"engine model {name!r} is not supported by npu-rag-mcp")
        if dim <= 0 or int(spec["dim"]) != dim:
            raise RuntimeError(f"engine dim {dim} does not match model {name} ({spec['dim']})")
        with self._lock:
            self._load_state_locked()
            model_changed = (
                self._model_name != name
                or self._dim != dim
                or self._meta_version != vectors.VERSION
                or not self._vectors and (self._meta_model != name or self._meta_dim != dim)
            )
            if model_changed:
                # Model/version/dim changed -> drop old vectors, re-embed everything.
                self._vectors = {}
                self._model_name = name
                self._dim = dim
                vectors.write_sidecar(self.sidecar_path, dim, [])
                self._set_meta_locked(name, dim, 0)
                self._meta_model, self._meta_dim, self._meta_version, self._meta_count = (
                    name,
                    dim,
                    vectors.VERSION,
                    0,
                )
            else:
                need_write = not self.sidecar_path.exists()
                if not need_write:
                    try:
                        hdr = vectors.read_sidecar_header(self.sidecar_path)
                        need_write = hdr["dim"] != dim or hdr["count"] != len(self._vectors)
                    except Exception:  # noqa: BLE001
                        need_write = True
                if need_write:
                    vectors.write_sidecar(self.sidecar_path, dim, self._vectors.items())
                if (
                    need_write
                    or self._meta_model != name
                    or self._meta_dim != dim
                    or self._meta_count != len(self._vectors)
                    or self._meta_version != vectors.VERSION
                ):
                    self._set_meta_locked(name, dim, len(self._vectors))
                    self._meta_model = name
                    self._meta_dim = dim
                    self._meta_version = vectors.VERSION
                    self._meta_count = len(self._vectors)
        return str(key), spec

    # -- background worker ------------------------------------------------

    def _worker_loop(self) -> None:
        last_gen = -1
        while True:
            with self._cond:
                while not self._stop:
                    if not self._active:
                        self._cond.wait()
                        continue
                    now = time.monotonic()
                    if self._retry_at > now:
                        self._cond.wait(timeout=self._retry_at - now)
                        continue
                    if self._idle and self._wake_gen == last_gen:
                        self._cond.wait()
                        continue
                    last_gen = self._wake_gen
                    break
                if self._stop:
                    break
            try:
                self._run_once()
                with self._cond:
                    self._idle = True
                    self._retry_at = 0.0
            except Exception as exc:  # noqa: BLE001 - keep the worker alive
                msg = f"{type(exc).__name__}: {exc}"
                retry = max(0.5, config.engine_retry_seconds())
                with self._lock:
                    if self._vectors and self._dim > 0 and self._model_name:
                        try:
                            vectors.write_sidecar(
                                self.sidecar_path, self._dim, self._vectors.items()
                            )
                            self._set_meta_locked(
                                self._model_name, self._dim, len(self._vectors)
                            )
                            self._meta_count = len(self._vectors)
                        except Exception:  # noqa: BLE001 - retry flush on next run
                            pass
                with self._cond:
                    self._phase = "waiting"
                    self._current = ""
                    self._last_error = msg
                    # Keep _idle False so the retry timer actually re-runs once it expires.
                    self._idle = False
                    self._retry_at = time.monotonic() + retry
                print(f"[npu-rag-mcp] embedding retry in {retry:.0f}s: {msg}", file=sys.stderr, flush=True)

    def _set_phase(self, phase: str, current: str = "") -> None:
        with self._lock:
            self._phase = phase
            self._current = current

    def _run_once(self) -> None:
        if not config.embed_enabled():
            self._set_phase("disabled")
            return
        raw_key = config.embed_model_key()
        spec = config.model_spec(raw_key)
        if spec is None:
            raise RuntimeError(f"unknown NPU_RAG_EMBED_MODEL: {raw_key!r}")
        self._set_phase("starting")
        health = self._client.ensure(spec)
        with self._lock:
            self._engine_health = health
        model_key, spec = self._sync_with_engine(health)
        doc_prefix = str(spec.get("doc_prefix") or "")
        with self._lock:
            if self._session_started_at is None:
                self._session_started_at = time.time()
            self._last_error = None
        max_tokens = config.embed_max_tokens()
        batch_chunks = config.embed_batch_chunks()
        batch_tokens = config.embed_batch_tokens()
        fetch_limit = max(batch_chunks * 2, batch_chunks + 1)
        flush_rows = 0
        last_flush = time.monotonic()
        last_flush_seconds = 0.0
        dirty = False

        def flush_locked() -> None:
            nonlocal flush_rows, last_flush, last_flush_seconds, dirty
            t0 = time.perf_counter()
            vectors.write_sidecar(self.sidecar_path, self._dim, self._vectors.items())
            last_flush_seconds = time.perf_counter() - t0
            self._set_meta_locked(self._model_name, self._dim, len(self._vectors))
            self._meta_count = len(self._vectors)
            flush_rows = 0
            last_flush = time.monotonic()
            dirty = False

        while not self._stop:
            existing_ids = self.store.all_chunk_ids()
            with self._lock:
                vec_ids = set(self._vectors)
                missing = sorted(existing_ids - vec_ids)
                stale = vec_ids - existing_ids
                if stale:
                    for cid in stale:
                        self._vectors.pop(cid, None)
                    flush_locked()
            if not missing:
                with self._lock:
                    if dirty:
                        flush_locked()
                self._set_phase("idle")
                break

            batch_ids = missing[:fetch_limit]
            rows_map = self.store.get_chunks_by_ids(batch_ids)
            rows = [rows_map[i] for i in batch_ids if i in rows_map]
            if not rows:
                # All candidates disappeared/merged concurrently; recompute.
                continue
            self._set_phase("tokenizing", str(rows[0].get("path") or ""))
            texts = [chunk_embed_text(r) for r in rows]
            encodings = self._tokenizer.encode(texts, doc_prefix, model_key, max_tokens)

            # Pack into requests bounded by chunk count and total tokens.
            groups: list[list[tuple[dict[str, Any], list[int]]]] = []
            cur: list[tuple[dict[str, Any], list[int]]] = []
            cur_tokens = 0
            for row, ids in zip(rows, encodings):
                ntok = len(ids)
                if cur and (len(cur) >= batch_chunks or cur_tokens + ntok > batch_tokens):
                    groups.append(cur)
                    cur = []
                    cur_tokens = 0
                cur.append((row, ids))
                cur_tokens += ntok
            if cur:
                groups.append(cur)

            for group in groups:
                if self._stop:
                    with self._lock:
                        if dirty:
                            flush_locked()
                    return
                self._set_phase("embedding", str(group[0][0].get("path") or ""))
                inputs = [ids for _, ids in group]
                t0 = time.perf_counter()
                resp = self._client.embed(inputs)
                dt = time.perf_counter() - t0
                emb = resp.get("embeddings") if isinstance(resp, dict) else None
                dim = int(resp.get("dim") or 0) if isinstance(resp, dict) else 0
                with self._lock:
                    expect_dim = self._dim
                if dim != expect_dim or not isinstance(emb, list) or len(emb) != len(group):
                    raise RuntimeError(
                        f"engine /embed returned malformed response "
                        f"(dim={dim}, expected={expect_dim}, count={len(emb) if isinstance(emb, list) else None})"
                    )
                new_rows: dict[int, bytes] = {}
                for (row, _ids), vec in zip(group, emb):
                    if not isinstance(vec, list) or len(vec) != expect_dim:
                        raise RuntimeError("engine /embed returned a vector with wrong dim")
                    new_rows[int(row["id"])] = vectors.pack_fp16([float(x) for x in vec])
                with self._lock:
                    self._vectors.update(new_rows)
                    dirty = True
                    flush_rows += len(new_rows)
                    self._session_chunks += len(group)
                    self._session_tokens += sum(len(ids) for _, ids in group)
                    self._session_embed_seconds += dt
                    self._last_batch_ms = dt * 1000.0
                    self._last_embed_at = time.time()
                    if _flush_due(
                        flush_rows,
                        len(self._vectors),
                        time.monotonic() - last_flush,
                        last_flush_seconds,
                    ):
                        flush_locked()
        with self._lock:
            if dirty:
                flush_locked()
            self._phase = "idle" if not self._stop else self._phase
            self._current = ""

    # -- query path -------------------------------------------------------

    def vector_identity(self) -> dict[str, Any]:
        """Model/dim/sidecar version/count without tokenizing or HTTP."""
        with self._lock:
            self._load_state_locked()
            return {
                "model": self._model_name,
                "dim": self._dim,
                "version": self._meta_version,
                "count": self._meta_count if self._query_only else len(self._vectors),
            }

    def coverage(self) -> tuple[int, int]:
        """(embedded chunks, total chunks)."""
        with self._lock:
            self._load_state_locked()
            embedded = self._meta_count if self._query_only else len(self._vectors)
        try:
            total = int(self.store.stats()["chunks"])
        except Exception:  # noqa: BLE001
            total = 0
        return embedded, total

    def search_vectors(
        self,
        query: str,
        k: int,
        path_filter: str | None = None,
    ) -> dict[str, Any]:
        """Semantic candidate search through the daemon (`POST /search`)."""
        out: dict[str, Any] = {
            "ok": False,
            "hits": [],
            "model": "",
            "dim": 0,
            "count": 0,
            "error": None,
            "timings": {},
        }
        if not config.embed_enabled():
            out["error"] = "embeddings disabled"
            return out
        with self._lock:
            try:
                self._load_state_locked()
            except Exception as exc:  # noqa: BLE001
                out["error"] = f"vector state error: {exc}"
                return out
            model_name = self._model_name
            dim = self._dim
            count = self._meta_count if self._query_only else len(self._vectors)
        out["model"] = model_name
        out["dim"] = dim
        out["count"] = count
        if count <= 0 or dim <= 0 or not model_name:
            out["error"] = "no vectors yet"
            return out
        spec = config.model_spec(model_name)
        if spec is None:
            out["error"] = f"unsupported embedding model: {model_name}"
            return out

        timings: dict[str, float] = {}
        t1 = time.perf_counter()
        try:
            q_ids = self._tokenizer.encode(
                [query],
                str(spec.get("query_prefix") or ""),
                str(config.resolve_model_key(model_name) or ""),
                config.embed_max_tokens(),
            )[0]
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"tokenizer unavailable: {exc}"
            return out
        timings["tokenize_ms"] = (time.perf_counter() - t1) * 1000.0

        if path_filter:
            req_k = min(config.VECTOR_SEARCH_MAX_K, max(k * 4, 64))
        else:
            req_k = min(config.VECTOR_SEARCH_MAX_K, max(k, 1))
        # Fast path: one POST /search to the already running daemon (no /health
        # probe on every query). Only spawn/retry if the daemon is unreachable.
        t2 = time.perf_counter()
        try:
            resp = self._client.search(self.sidecar_path, q_ids, req_k)
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "status", None)
            if status is not None and status < 500:
                # Daemon answered with 4xx: usually the sidecar/model changed.
                health = None
                try:
                    health = self._client.health()
                except Exception:  # noqa: BLE001
                    health = None
                if health is not None:
                    h_model = str(health.get("model") or "")
                    try:
                        h_dim = int(health.get("dim") or 0)
                    except (TypeError, ValueError):
                        h_dim = 0
                    if h_model != model_name or h_dim != dim:
                        self.wake()
                        out["error"] = f"model changed: vectors={model_name}, engine={h_model}"
                        return out
                if status in (400, 404):
                    # Sidecar may be stale/corrupt on disk; let the worker rewrite it.
                    self.wake()
                out["error"] = f"vector search failed: {exc}"
                return out
            # Connection refused/reset or 5xx: ensure daemon, then retry once.
            desired = config.model_spec(config.embed_model_key()) or spec
            try:
                health = self._client.ensure(desired)
            except Exception as exc2:  # noqa: BLE001
                out["error"] = f"engine unavailable: {exc2}"
                return out
            timings["ensure_ms"] = (time.perf_counter() - t2) * 1000.0
            h_model = str(health.get("model") or "")
            try:
                h_dim = int(health.get("dim") or 0)
            except (TypeError, ValueError):
                h_dim = 0
            if h_model != model_name or h_dim != dim:
                self.wake()
                out["error"] = f"model changed: vectors={model_name}, engine={h_model}"
                return out
            try:
                resp = self._client.search(self.sidecar_path, q_ids, req_k)
            except Exception as exc3:  # noqa: BLE001
                out["error"] = f"vector search failed: {exc3}"
                return out
        timings["client_ms"] = (time.perf_counter() - t2) * 1000.0
        r_model = str(resp.get("model") or "")
        if r_model and r_model != model_name:
            self.wake()
            out["error"] = f"model changed: vectors={model_name}, engine={r_model}"
            return out
        try:
            r_dim = int(resp.get("dim") or dim)
        except (TypeError, ValueError):
            r_dim = dim
        if r_dim != dim:
            self.wake()
            out["error"] = f"model changed: vectors={model_name} ({dim}d), engine={r_model or '?'} ({r_dim}d)"
            return out
        for src, dst in (
            ("total_ms", "engine_total_ms"),
            ("embed_ms", "engine_embed_ms"),
            ("npu_ms", "engine_npu_ms"),
            ("search_ms", "engine_search_ms"),
        ):
            try:
                timings[dst] = float(resp.get(src, 0.0))
            except (TypeError, ValueError):
                pass
        raw_hits = resp.get("results") or []
        ids = [int(h.get("id", -1)) for h in raw_hits if isinstance(h, dict)]
        rows = self.store.get_chunks_by_ids(ids)
        pf_low = path_filter.lower() if path_filter else None
        hits: list[dict[str, Any]] = []
        for h in raw_hits:
            if not isinstance(h, dict):
                continue
            try:
                cid = int(h.get("id"))
                score = float(h.get("score"))
            except (TypeError, ValueError):
                continue
            row = rows.get(cid)
            if row is None:
                continue
            if pf_low is not None and pf_low not in str(row["path"]).lower():
                continue
            hits.append({"id": cid, "score": score, "path": row["path"]})
            if len(hits) >= k:
                break
        try:
            out["count"] = int(resp.get("count", count))
        except (TypeError, ValueError):
            pass
        out["hits"] = hits
        out["timings"] = timings
        out["ok"] = True
        return out

    def _rerank_settings(self, instruction: str | None) -> tuple[str, int, int, int]:
        effective_instruction = (
            config.rerank_instruction() if instruction is None else instruction
        )
        max_tokens = config.rerank_max_tokens()
        bucket_on = config.rerank_bucket_pack() and max_tokens >= 512
        bucket_tokens = 256 if bucket_on else 0
        bucket_slack = config.rerank_bucket_slack() if bucket_on else 0
        return effective_instruction, max_tokens, bucket_tokens, bucket_slack

    def rerank_cache_lookup(
        self,
        query: str,
        documents: list[str],
        *,
        instruction: str | None = None,
    ) -> dict[str, Any]:
        """Fetches all cached query/document rerank scores without touching NPU."""
        out: dict[str, Any] = {
            "hits": {},
            "model": config.reranker_model_name(),
            "timings": {
                "cache_ms": 0.0,
                "cache_hits": 0,
                "cache_misses": len(documents),
            },
        }
        if (
            not documents
            or not config.rerank_enabled()
            or not config.rerank_cache_enabled()
        ):
            return out
        rdir = config.reranker_dir()
        if not rdir.is_dir():
            return out
        effective_instruction, max_tokens, bucket_tokens, bucket_slack = (
            self._rerank_settings(instruction)
        )
        model_name = config.reranker_model_name()
        cache_keys = [
            _rerank_cache_key(
                model_name,
                effective_instruction,
                max_tokens,
                bucket_tokens,
                bucket_slack,
                query,
                doc,
            )
            for doc in documents
        ]
        t0 = time.perf_counter()
        try:
            cached = self.store.rerank_cache_get(cache_keys)
        except Exception:  # noqa: BLE001 - cache must never break search
            cached = {}
        timings = out["timings"]
        timings["cache_ms"] = (time.perf_counter() - t0) * 1000.0
        hits: dict[int, tuple[float, float]] = {}
        for i, key in enumerate(cache_keys):
            hit = cached.get(key)
            if hit is None:
                continue
            score, diff = hit
            if math.isfinite(score) and math.isfinite(diff):
                hits[i] = (score, diff)
        timings["cache_hits"] = len(hits)
        timings["cache_misses"] = len(documents) - len(hits)
        out["hits"] = hits
        out["model"] = model_name
        return out

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        instruction: str | None = None,
    ) -> dict[str, Any]:
        """Scores query-document pairs via the daemon (`POST /rerank`)."""
        out: dict[str, Any] = {
            "ok": False,
            "model": config.reranker_model_name(),
            "count": 0,
            "scores": [],
            "logit_diffs": [],
            "error": None,
            "timings": {},
        }
        if not config.rerank_enabled():
            out["error"] = "reranker disabled"
            return out
        if not documents:
            out["ok"] = True
            return out
        model_name = config.reranker_model_name()
        rdir = config.reranker_dir()
        if not rdir.is_dir():
            out["error"] = f"reranker model directory not found: {rdir}"
            return out
        effective_instruction, max_tokens, bucket_tokens, bucket_slack = (
            self._rerank_settings(instruction)
        )
        n = len(documents)
        timings: dict[str, Any] = {}

        cache_keys: list[str] = []
        cached: dict[str, tuple[float, float]] = {}
        if config.rerank_cache_enabled():
            cache_keys = [
                _rerank_cache_key(
                    model_name,
                    effective_instruction,
                    max_tokens,
                    bucket_tokens,
                    bucket_slack,
                    query,
                    doc,
                )
                for doc in documents
            ]
            t_cache = time.perf_counter()
            try:
                cached = self.store.rerank_cache_get(cache_keys)
            except Exception:  # noqa: BLE001 - cache must never break search
                cached = {}
            timings["cache_ms"] = (time.perf_counter() - t_cache) * 1000.0
        # Invalid/non-finite cache rows are treated as misses.
        for key, (score, diff) in list(cached.items()):
            if not (math.isfinite(score) and math.isfinite(diff)):
                cached.pop(key, None)

        scores_all: list[float] = [0.0] * n
        diffs_all: list[float] = [0.0] * n
        hit_indices: list[int] = []
        miss_indices: list[int] = []
        for i, key in enumerate(cache_keys):
            hit = cached.get(key)
            if hit is not None:
                hit_indices.append(i)
                scores_all[i], diffs_all[i] = hit
            else:
                miss_indices.append(i)
        if not cache_keys:
            miss_indices = list(range(n))
        timings["cache_hits"] = len(hit_indices)
        timings["cache_misses"] = len(miss_indices)

        if miss_indices:
            miss_docs = [documents[i] for i in miss_indices]
            t0 = time.perf_counter()
            try:
                inputs = self._tokenizer.encode_rerank(
                    query,
                    miss_docs,
                    instruction=effective_instruction,
                    model_dir=rdir,
                    max_tokens=max_tokens,
                    bucket_tokens=bucket_tokens,
                    bucket_slack=bucket_slack,
                )
            except Exception as exc:  # noqa: BLE001
                out["error"] = f"tokenizer unavailable: {exc}"
                return out
            timings["tokenize_ms"] = (time.perf_counter() - t0) * 1000.0
            if not isinstance(inputs, list) or len(inputs) != len(miss_docs):
                out["error"] = "tokenizer returned malformed rerank sequences"
                return out

            # Pack longest+shortest adjacent pairs so the engine can fit two
            # sequences into one M=512 pass; map scores back to miss order below.
            packed_inputs, packed_order = _pack_rerank_inputs(inputs)

            # Fast path: one POST /rerank to the running daemon; only ensure/retry
            # on connection errors or 5xx (matching search_vectors).
            t1 = time.perf_counter()
            try:
                resp = self._client.rerank(packed_inputs, timeout=config.rerank_timeout())
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status", None)
                if status is not None and 400 <= status < 500:
                    err = str(exc)
                    health = None
                    try:
                        health = self._client.health()
                    except Exception:  # noqa: BLE001
                        health = None
                    rr_health = health.get("reranker") if isinstance(health, dict) else None
                    if isinstance(rr_health, dict) and rr_health.get("model") and str(
                        rr_health.get("model")
                    ) != model_name:
                        out["error"] = (
                            f"reranker model mismatch: engine={rr_health.get('model')}, "
                            f"expected={model_name}"
                        )
                    elif isinstance(health, dict) and not rr_health:
                        out["error"] = f"engine has no reranker loaded ({err})"
                    else:
                        out["error"] = f"rerank failed: {err}"
                    return out
                desired = config.model_spec(config.embed_model_key()) or next(
                    iter(config.MODEL_SPECS.values())
                )
                try:
                    health = self._client.ensure(desired)
                except Exception as exc2:  # noqa: BLE001
                    out["error"] = f"engine unavailable: {exc2}"
                    return out
                timings["ensure_ms"] = (time.perf_counter() - t1) * 1000.0
                rr_health = health.get("reranker") if isinstance(health, dict) else None
                if not isinstance(rr_health, dict) or not rr_health.get("loaded"):
                    out["error"] = "engine running without reranker (restart daemon to load it)"
                    return out
                try:
                    resp = self._client.rerank(packed_inputs, timeout=config.rerank_timeout())
                except Exception as exc3:  # noqa: BLE001
                    out["error"] = f"rerank failed: {exc3}"
                    return out
            timings["client_ms"] = (time.perf_counter() - t1) * 1000.0

            if not isinstance(resp, dict):
                out["error"] = "engine returned malformed rerank response"
                return out
            n_miss = len(miss_docs)
            raw_scores = resp.get("scores")
            raw_diffs = resp.get("logit_diffs")
            try:
                raw_scores = (
                    [float(x) for x in raw_scores] if isinstance(raw_scores, list) else []
                )
                raw_diffs = [float(x) for x in raw_diffs] if isinstance(raw_diffs, list) else []
            except (TypeError, ValueError):
                raw_scores, raw_diffs = [], []
            if len(raw_scores) != n_miss or len(raw_diffs) != n_miss:
                out["error"] = (
                    f"engine /rerank returned malformed response (scores={len(raw_scores)}, "
                    f"diffs={len(raw_diffs)}, expected={n_miss})"
                )
                return out
            scores = [0.0] * n_miss
            diffs = [0.0] * n_miss
            for packed_pos, orig_pos in enumerate(packed_order):
                scores[orig_pos] = raw_scores[packed_pos]
                diffs[orig_pos] = raw_diffs[packed_pos]
            for src, dst in (
                ("total_ms", "engine_total_ms"),
                ("npu_ms", "engine_npu_ms"),
                ("host_ms", "engine_host_ms"),
            ):
                try:
                    timings[dst] = float(resp.get(src, 0.0))
                except (TypeError, ValueError):
                    pass
            out["model"] = str(resp.get("model") or model_name)
            for pos, idx in enumerate(miss_indices):
                scores_all[idx] = scores[pos]
                diffs_all[idx] = diffs[pos]
            if cache_keys:
                entries = [
                    (cache_keys[idx], scores[pos], diffs[pos])
                    for pos, idx in enumerate(miss_indices)
                    if math.isfinite(scores[pos]) and math.isfinite(diffs[pos])
                ]
                try:
                    self.store.rerank_cache_put_many(entries)
                except Exception:  # noqa: BLE001 - cache must never break search
                    pass
        out["count"] = n
        out["scores"] = scores_all
        out["logit_diffs"] = diffs_all
        out["timings"] = timings
        out["ok"] = True
        return out

    # -- status -----------------------------------------------------------

    def status(self) -> dict[str, Any]:
        enabled = config.embed_enabled()
        with self._lock:
            try:
                self._load_state_locked()
            except Exception:  # noqa: BLE001
                pass
            model = self._model_name
            dim = self._dim
            embedded = len(self._vectors)
            phase = self._phase
            current = self._current
            last_error = self._last_error
            active = self._active
            session_chunks = self._session_chunks
            session_tokens = self._session_tokens
            session_sec = self._session_embed_seconds
            session_started = self._session_started_at
            last_batch_ms = self._last_batch_ms
            last_embed_at = self._last_embed_at
        if not enabled:
            phase = "disabled"
        health = None
        if enabled and self._active:
            try:
                health = self._client.health()
            except Exception:  # noqa: BLE001
                health = None
        try:
            total = int(self.store.stats()["chunks"])
        except Exception:  # noqa: BLE001
            total = 0
        sidecar_exists = self.sidecar_path.exists()
        try:
            sidecar_size = self.sidecar_path.stat().st_size if sidecar_exists else 0
        except OSError:
            sidecar_size = 0
        rate = (session_chunks / session_sec) if session_sec > 0 else 0.0
        rdir = config.reranker_dir()
        try:
            cache_entries = self.store.rerank_cache_count()
        except Exception:  # noqa: BLE001
            cache_entries = 0
        rerank_info = {
            "enabled": config.rerank_enabled(),
            "model": config.reranker_model_name(),
            "dir": str(rdir),
            "dir_exists": rdir.is_dir(),
            "top": config.rerank_top(),
            "max_tokens": config.rerank_max_tokens(),
            "cache_enabled": config.rerank_cache_enabled(),
            "cache_entries": cache_entries,
            "batch": config.rerank_batch_size(),
            "early_exit": config.rerank_early_exit(),
            "bucket": config.rerank_bucket_pack() and config.rerank_max_tokens() >= 512,
            "bucket_slack": config.rerank_bucket_slack(),
        }
        return {
            "enabled": enabled,
            "active": active,
            "phase": phase,
            "current": current,
            "last_error": last_error,
            "model": model,
            "dim": dim,
            "embedded": embedded,
            "total": total,
            "sidecar_path": str(self.sidecar_path),
            "sidecar_exists": sidecar_exists,
            "sidecar_size": sidecar_size,
            "engine_url": config.engine_url(),
            "engine_health": health,
            "engine_autostart": config.engine_autostart(),
            "session_chunks": session_chunks,
            "session_tokens": session_tokens,
            "session_seconds": session_sec,
            "session_started_at": session_started,
            "chunks_per_s": rate,
            "last_batch_ms": last_batch_ms,
            "last_embed_at": last_embed_at,
            "rerank": rerank_info,
        }
