"""SQLite storage: files, chunks and FTS5 (BM25) index. Stdlib only."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from . import config
from .chunker import Chunk, normalize_text

SCHEMA_VERSION = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    lang TEXT NOT NULL,
    n_chunks INTEGER NOT NULL,
    indexed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    lang TEXT NOT NULL,
    content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    path,
    symbol,
    body,
    tokenize='unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS rerank_cache (
    key TEXT PRIMARY KEY,
    score REAL NOT NULL,
    logit_diff REAL NOT NULL,
    created_at REAL NOT NULL,
    last_used_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rerank_cache_used ON rerank_cache(last_used_at);
"""

# bm25() column weights, in chunks_fts column order: path, symbol, body.
_BM25 = "bm25(chunks_fts, 2.0, 4.0, 1.0)"


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.executescript(_SCHEMA)
            row = self._conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO meta(key, value) VALUES('schema_version', ?)", (SCHEMA_VERSION,)
                )
                self._conn.commit()

    # -- meta -------------------------------------------------------------

    def meta_get(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def meta_set(self, key: str, value: str) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO meta(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, value),
                )

    def meta_set_many(self, items: dict[str, str]) -> None:
        if not items:
            return
        with self._lock:
            with self._conn:
                self._conn.executemany(
                    "INSERT INTO meta(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    [(k, str(v)) for k, v in items.items()],
                )

    # -- files / chunks ---------------------------------------------------

    def get_files_meta(self) -> dict[str, tuple[int, int]]:
        """path -> (mtime_ns, size)."""
        with self._lock:
            rows = self._conn.execute("SELECT path, mtime_ns, size FROM files").fetchall()
        return {r["path"]: (r["mtime_ns"], r["size"]) for r in rows}

    def list_files(self) -> list[dict[str, Any]]:
        """Indexed files ordered by path (path, lang, size, n_chunks)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT path, lang, size, n_chunks FROM files ORDER BY path"
            ).fetchall()
        return [
            {
                "path": str(r["path"]),
                "lang": str(r["lang"]),
                "size": int(r["size"]),
                "n_chunks": int(r["n_chunks"]),
            }
            for r in rows
        ]

    def replace_file(
        self,
        path: str,
        mtime_ns: int,
        size: int,
        lang: str,
        chunks: list[Chunk],
    ) -> None:
        """Replace all chunks of a file (empty chunk list marks it as indexed/skipped)."""
        path_fts = normalize_text(path.replace("/", " "))
        with self._lock:
            with self._conn:
                old_ids = [r[0] for r in self._conn.execute("SELECT id FROM chunks WHERE path=?", (path,))]
                if old_ids:
                    self._conn.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(i,) for i in old_ids])
                    self._conn.execute("DELETE FROM chunks WHERE path=?", (path,))
                for ch in chunks:
                    cur = self._conn.execute(
                        "INSERT INTO chunks(path, start_line, end_line, symbol, lang, content) "
                        "VALUES(?, ?, ?, ?, ?, ?)",
                        (path, ch.start_line, ch.end_line, ch.symbol, lang, ch.content),
                    )
                    self._conn.execute(
                        "INSERT INTO chunks_fts(rowid, path, symbol, body) VALUES(?, ?, ?, ?)",
                        (
                            cur.lastrowid,
                            path_fts,
                            normalize_text(ch.symbol),
                            normalize_text(ch.content),
                        ),
                    )
                self._conn.execute(
                    "INSERT INTO files(path, mtime_ns, size, lang, n_chunks, indexed_at) "
                    "VALUES(?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(path) DO UPDATE SET mtime_ns=excluded.mtime_ns, size=excluded.size, "
                    "lang=excluded.lang, n_chunks=excluded.n_chunks, indexed_at=excluded.indexed_at",
                    (path, mtime_ns, size, lang, len(chunks), time.time()),
                )

    def delete_paths(self, paths: Iterable[str]) -> int:
        paths = list(paths)
        if not paths:
            return 0
        deleted = 0
        with self._lock:
            with self._conn:
                for path in paths:
                    old_ids = [r[0] for r in self._conn.execute("SELECT id FROM chunks WHERE path=?", (path,))]
                    if old_ids:
                        self._conn.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(i,) for i in old_ids])
                        self._conn.execute("DELETE FROM chunks WHERE path=?", (path,))
                    self._conn.execute("DELETE FROM files WHERE path=?", (path,))
                    deleted += 1
        return deleted

    def stats(self) -> dict[str, int]:
        with self._lock:
            files = self._conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            bytes_ = self._conn.execute("SELECT COALESCE(SUM(size), 0) FROM files").fetchone()[0]
            last = self._conn.execute("SELECT MAX(indexed_at) FROM files").fetchone()[0]
        return {"files": int(files), "chunks": int(chunks), "bytes": int(bytes_), "last_indexed_at": last}

    def reset(self) -> None:
        """Delete all indexed rows (files/chunks/FTS/rerank cache) and embedding meta.

        Used by `rag_index rebuild=true`; the database file itself is kept.
        Embedding meta keys mirror embeddings.META_* (kept as literals to avoid
        a circular import).
        """
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM chunks_fts")
                self._conn.execute("DELETE FROM chunks")
                self._conn.execute("DELETE FROM files")
                self._conn.execute("DELETE FROM rerank_cache")
                self._conn.execute(
                    "DELETE FROM meta WHERE key IN (?, ?, ?, ?, ?)",
                    (
                        "embed_model",
                        "embed_dim",
                        "embed_version",
                        "embed_count",
                        "embed_updated_at",
                    ),
                )

    # -- embeddings support ----------------------------------------------

    def all_chunk_ids(self) -> set[int]:
        with self._lock:
            rows = self._conn.execute("SELECT id FROM chunks").fetchall()
        return {int(r[0]) for r in rows}

    def get_chunks_by_ids(self, ids: Iterable[int]) -> dict[int, dict[str, Any]]:
        wanted = [int(i) for i in dict.fromkeys(ids)]
        if not wanted:
            return {}
        out: dict[int, dict[str, Any]] = {}
        with self._lock:
            for start in range(0, len(wanted), 400):
                batch = wanted[start : start + 400]
                marks = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    "SELECT id, path, start_line, end_line, symbol, content "
                    f"FROM chunks WHERE id IN ({marks})",
                    batch,
                ).fetchall()
                for r in rows:
                    out[int(r["id"])] = {
                        "id": int(r["id"]),
                        "path": r["path"],
                        "start_line": int(r["start_line"]),
                        "end_line": int(r["end_line"]),
                        "symbol": r["symbol"],
                        "content": r["content"],
                    }
        return out

    def chunks_for_path(self, path: str) -> list[dict[str, Any]]:
        """All chunks of one indexed file, ordered by start line then id."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, path, start_line, end_line, symbol, content "
                "FROM chunks WHERE path=? ORDER BY start_line, id",
                (path,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "path": str(r["path"]),
                "start_line": int(r["start_line"]),
                "end_line": int(r["end_line"]),
                "symbol": str(r["symbol"]),
                "content": str(r["content"]),
            }
            for r in rows
        ]

    # -- search -----------------------------------------------------------

    def search_bm25(
        self,
        terms: list[str],
        k: int,
        path_filter: str | None = None,
        match: str = "and",
    ) -> list[dict[str, Any]]:
        if not terms:
            return []
        op = " AND " if match == "and" else " OR "
        query = op.join('"' + t.replace('"', '""') + '"' for t in terms)
        sql = (
            f"SELECT c.id AS id, c.path AS path, c.start_line AS start_line, c.end_line AS end_line, "
            f"c.symbol AS symbol, c.content AS content, {_BM25} AS rank "
            f"FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
            f"WHERE chunks_fts MATCH ?"
        )
        params: list[Any] = [query]
        if path_filter:
            esc = path_filter.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            sql += " AND c.path LIKE ? ESCAPE '\\'"
            params.append(f"%{esc}%")
        sql += " ORDER BY rank LIMIT ?"
        params.append(int(k))
        with self._lock:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": int(r["id"]),
                    "path": r["path"],
                    "start_line": int(r["start_line"]),
                    "end_line": int(r["end_line"]),
                    "symbol": r["symbol"],
                    "content": r["content"],
                    "score": -float(r["rank"]),
                }
            )
        return out

    # -- rerank score cache ----------------------------------------------

    def rerank_cache_get(self, keys: Iterable[str]) -> dict[str, tuple[float, float]]:
        """Returns {key: (score, logit_diff)} for cached pairs and bumps LRU."""
        wanted = list(dict.fromkeys(str(k) for k in keys))
        if not wanted:
            return {}
        out: dict[str, tuple[float, float]] = {}
        with self._lock:
            for start in range(0, len(wanted), 400):
                batch = wanted[start : start + 400]
                marks = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT key, score, logit_diff FROM rerank_cache WHERE key IN ({marks})",
                    batch,
                ).fetchall()
                for r in rows:
                    out[str(r["key"])] = (float(r["score"]), float(r["logit_diff"]))
            if out:
                now = time.time()
                with self._conn:
                    self._conn.executemany(
                        "UPDATE rerank_cache SET last_used_at=? WHERE key=?",
                        [(now, k) for k in out],
                    )
        return out

    def rerank_cache_put_many(self, entries: Iterable[tuple[str, float, float]]) -> None:
        """Stores (key, score, logit_diff) pairs and prunes oldest above the cap."""
        items = [(str(k), float(s), float(d), time.time()) for k, s, d in entries]
        if not items:
            return
        with self._lock:
            with self._conn:
                self._conn.executemany(
                    "INSERT INTO rerank_cache(key, score, logit_diff, created_at, last_used_at) "
                    "VALUES(?, ?, ?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET score=excluded.score, "
                    "logit_diff=excluded.logit_diff, last_used_at=excluded.last_used_at",
                    [(k, s, d, now, now) for k, s, d, now in items],
                )
            self.rerank_cache_prune()

    def rerank_cache_prune(self, max_entries: int | None = None) -> int:
        """Trims least-recently-used cache rows above the configured cap."""
        cap = (
            config.rerank_cache_max_entries()
            if max_entries is None
            else max(0, int(max_entries))
        )
        with self._lock:
            count = int(
                self._conn.execute("SELECT COUNT(*) FROM rerank_cache").fetchone()[0]
            )
            if count <= cap:
                return 0
            excess = count - cap
            with self._conn:
                cur = self._conn.execute(
                    "DELETE FROM rerank_cache WHERE key IN ("
                    "SELECT key FROM rerank_cache ORDER BY last_used_at ASC, key ASC LIMIT ?)",
                    (excess,),
                )
            return int(cur.rowcount) if cur.rowcount is not None else excess

    def rerank_cache_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM rerank_cache").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
