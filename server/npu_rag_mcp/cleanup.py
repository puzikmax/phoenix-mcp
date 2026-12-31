"""Read-only discovery of orphaned workspace indexes (stdlib only).

Shared by ``rag_cleanup``, ``rag_status`` and ``tools/opencode_monitor.pyw`` so
the three always agree on what counts as an orphaned index directory:

* a directory under ``<data_home>/indexes`` is healthy when its ``index.sqlite``
  meta names an existing workspace directory;
* the current workspace key is always kept, even when its meta is unreadable;
* everything else (missing workspace dir, empty/unreadable meta, no
  ``index.sqlite``) is an orphan candidate.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


def index_dir_bytes(path: Path) -> int:
    """Best-effort recursive byte size of an index directory."""
    total = 0
    try:
        for f in path.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except OSError:
                pass
    except OSError:
        pass
    return total


def read_workspace_meta(db_path: Path) -> str:
    """Read ``meta['workspace']`` from a SQLite index read-only ('' on failure).

    ``immutable=1`` avoids creating ``-shm``/``-wal`` sidecar files next to a
    closed index; when a non-empty WAL is present (the index is open in a live
    server), fall back to plain read-only so the latest committed meta is seen.
    """
    if not db_path.is_file():
        return ""
    try:
        wal = db_path.with_name(db_path.name + "-wal")
        has_wal = wal.is_file() and wal.stat().st_size > 0
    except OSError:
        has_wal = False
    query = "?mode=ro" if has_wal else "?mode=ro&immutable=1"
    try:
        uri = "file:" + db_path.resolve().as_posix() + query
        con = sqlite3.connect(uri, uri=True, timeout=1.0)
        try:
            row = con.execute(
                "SELECT value FROM meta WHERE key='workspace'"
            ).fetchone()
        finally:
            con.close()
        return str(row[0]) if row and row[0] else ""
    except Exception:  # noqa: BLE001 - unreadable/missing DB -> no meta
        return ""


def scan_orphans(indexes_root: Path, primary_key: str) -> dict[str, Any]:
    """Scan ``indexes_root`` and classify index directories.

    Returns a dict with ``root``, ``kept`` (healthy count), ``count``,
    ``bytes`` and ``orphans`` (list of ``{key, path, workspace, bytes,
    meta_readable}`` sorted by directory name).
    """
    out: dict[str, Any] = {
        "root": str(indexes_root),
        "kept": 0,
        "count": 0,
        "bytes": 0,
        "orphans": [],
    }
    try:
        entries = sorted(indexes_root.iterdir()) if indexes_root.is_dir() else []
    except OSError:
        entries = []
    for entry in entries:
        try:
            if not entry.is_dir():
                continue
        except OSError:
            continue
        workspace = read_workspace_meta(entry / "index.sqlite")
        if workspace:
            try:
                if Path(workspace).is_dir():
                    out["kept"] += 1
                    continue
            except OSError:
                pass
        # Never classify the live/primary workspace as an orphan, even when
        # its workspace meta is missing or its directory is temporarily gone.
        if entry.name == primary_key:
            out["kept"] += 1
            continue
        size = index_dir_bytes(entry)
        out["orphans"].append(
            {
                "key": entry.name,
                "path": str(entry),
                "workspace": workspace,
                "bytes": size,
                "meta_readable": bool(workspace),
            }
        )
        out["count"] += 1
        out["bytes"] += size
    return out
