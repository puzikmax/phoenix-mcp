"""Workspace scanning and incremental background indexing."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import config, ignore
from .chunker import Chunk, chunk_text, language_for
from .store import Store


def _is_binary_name(name: str) -> bool:
    low = name.lower()
    if low in config.SKIP_FILES:
        return True
    if any(low.endswith(ext) for ext in (".min.js", ".min.css", ".map", ".bundle.js")):
        return True
    suffix = Path(low).suffix
    return suffix in config.BINARY_EXTS


def _rel_allowed(rel: str) -> bool:
    parts = rel.split("/")
    for part in parts[:-1]:
        if part in config.SKIP_DIRS:
            return False
    name = parts[-1]
    if not name or _is_binary_name(name):
        return False
    return True


def _git_ls_files(root: Path) -> list[str] | None:
    """Tracked + untracked-but-not-ignored files, or None if git is unavailable."""
    if not (root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            timeout=60,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    raw = proc.stdout.decode("utf-8", errors="replace")
    return [p for p in raw.split("\0") if p]


def _git_status_changed(root: Path, timeout: float) -> list[str] | None:
    """Fast best-effort list of changed paths from `git status --porcelain -z`."""
    if not (root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "status",
                "--porcelain=v1",
                "-z",
                "--untracked-files=all",
                "--no-renames",
                "--ignore-submodules=all",
            ],
            capture_output=True,
            timeout=max(0.005, float(timeout)),
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    changed: list[str] = []
    for raw in proc.stdout.split(b"\0"):
        if len(raw) < 4 or raw[2:3] != b" ":
            continue
        code = raw[:2]
        if code == b"!!":
            continue
        rel = raw[3:].decode("utf-8", errors="replace").replace("\\", "/")
        if rel and _rel_allowed(rel):
            changed.append(rel)
    return changed


def _walk_files(root: Path) -> list[str]:
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in config.SKIP_DIRS)
        rel_dir = os.path.relpath(dirpath, root)
        for fn in sorted(filenames):
            rel = fn if rel_dir == "." else f"{rel_dir}/{fn}"
            out.append(rel.replace("\\", "/"))
    return out


def list_indexable_files(
    root: Path, ignore_rules: ignore.IgnoreRules | None = None
) -> list[str]:
    """Workspace files eligible for indexing (git-tracked/untracked or walk)."""
    rules = ignore_rules if ignore_rules is not None else ignore.IgnoreRules(root)
    rules.refresh()
    files = _git_ls_files(root)
    if files is None:
        files = _walk_files(root)
    out: list[str] = []
    for rel in files:
        rel = rel.replace("\\", "/")
        if not _rel_allowed(rel) or rules.ignored(rel):
            continue
        full = root / rel
        try:
            st = full.stat()
        except OSError:
            continue
        if not full.is_file():
            continue
        if st.st_size <= 0 or st.st_size > config.MAX_FILE_BYTES:
            continue
        out.append(rel)
    return sorted(set(out))


class Indexer(threading.Thread):
    def __init__(self, store: Store, root: Path, on_change: Any = None) -> None:
        super().__init__(name="npu-rag-indexer", daemon=True)
        self.store = store
        self.root = root
        self._on_change = on_change
        self._ignore = ignore.IgnoreRules(root)
        self._cond = threading.Condition()
        self._scan_lock = threading.Lock()
        self._live_lock = threading.Lock()
        self._last_live_check = 0.0
        # Initial request: full incremental scan on startup (cheap if index is fresh).
        self._pending: dict[str, Any] | None = {"paths": None, "force": False}
        self._stop_flag = False
        self.initial_ready = threading.Event()
        self._state_lock = threading.Lock()
        self._phase = "idle"
        self._total = 0
        self._done = 0
        self._current = ""
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._last_error: str | None = None

    # -- public -----------------------------------------------------------

    def trigger(self, paths: list[str] | None = None, force: bool = False) -> None:
        p = list(paths) if paths else None
        with self._cond:
            if self._pending is None:
                self._pending = {"paths": p, "force": bool(force)}
            else:
                cur = self._pending["paths"]
                if cur is None or p is None:
                    self._pending["paths"] = None
                else:
                    merged = list(cur)
                    for item in p:
                        if item not in merged:
                            merged.append(item)
                    self._pending["paths"] = merged
                self._pending["force"] = bool(self._pending["force"] or force)
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop_flag = True
            self._cond.notify_all()

    def reset_for_rebuild(self) -> None:
        """Delete all indexed rows and the vectors sidecar (`rag_index rebuild=true`).

        The database file and the server keep running; the next forced scan
        rebuilds everything from scratch.
        """
        with self._scan_lock:
            self.store.reset()
            try:
                sidecar = config.vectors_path(self.root)
                if sidecar.exists():
                    sidecar.unlink()
            except OSError:
                pass

    def snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            busy = self._phase != "idle"
            return {
                "phase": self._phase,
                "total": self._total,
                "done": self._done,
                "current": self._current,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "last_error": self._last_error,
                "pending": self._pending is not None,
                "initial_ready": self.initial_ready.is_set(),
                "busy": busy,
            }

    # -- worker -----------------------------------------------------------

    def run(self) -> None:
        first = True
        while True:
            with self._cond:
                while self._pending is None and not self._stop_flag:
                    self._cond.wait()
                if self._pending is None and self._stop_flag:
                    break
                req = self._pending
                self._pending = None
            try:
                with self._scan_lock:
                    self._run_scan(req["paths"], req["force"])
                self._set(last_error=None)
            except Exception as exc:  # noqa: BLE001 - keep the worker alive
                msg = f"{type(exc).__name__}: {exc}"
                self._set(phase="idle", current="", last_error=msg, finished_at=time.time())
                print(f"[npu-rag-mcp] index error: {msg}", file=sys.stderr, flush=True)
            finally:
                if self._on_change is not None:
                    try:
                        self._on_change()
                    except Exception:  # noqa: BLE001 - embedding wake must never kill indexing
                        pass
                if first:
                    self.initial_ready.set()
                    first = False

    def _set(self, **kw: Any) -> None:
        with self._state_lock:
            for key, val in kw.items():
                setattr(self, f"_{key}", val)

    def _in_scope(self, rel: str, prefixes: list[str] | None) -> bool:
        if prefixes is None:
            return True
        for pref in prefixes:
            if pref == "" or rel == pref or rel.startswith(pref + "/"):
                return True
        return False

    def _resolve_scope(self, paths: list[str] | None) -> list[str] | None:
        """Turn requested paths into workspace-relative prefixes (None = whole workspace)."""
        if not paths:
            return None
        root_str = str(self.root)
        prefixes: list[str] = []
        for raw in paths:
            try:
                p = Path(raw)
                if not p.is_absolute():
                    p = self.root / p
                rp = os.path.realpath(str(p))
                if os.path.normcase(rp) == os.path.normcase(os.path.realpath(root_str)):
                    return None
                if os.path.commonpath([rp, os.path.realpath(root_str)]) != os.path.realpath(root_str):
                    continue
                rel = os.path.relpath(rp, os.path.realpath(root_str)).replace("\\", "/")
            except Exception:
                continue
            if rel and rel != ".":
                prefixes.append(rel.rstrip("/"))
        # If a prefix is a file, keep as-is; _in_scope matches both exact files and subdirs.
        return prefixes or []

    def _apply_file(self, rel: str) -> str:
        """Indexes one file or deletes its stale rows; returns updated/deleted."""
        full = self.root / rel
        try:
            st = full.stat()
            data = full.read_bytes()
        except OSError:
            self.store.delete_paths([rel])
            return "deleted"
        lang = language_for(rel)
        chunks: list[Chunk] = []
        if b"\x00" not in data[:8192]:
            text = data.decode("utf-8", errors="replace")
            chunks = chunk_text(text, lang)
        self.store.replace_file(rel, st.st_mtime_ns, st.st_size, lang, chunks)
        return "updated"

    def refresh_for_search(self) -> dict[str, Any]:
        """Best-effort synchronous refresh of a few git-modified files before search.

        Only 1..max_sync files are updated inline (lexical index only; embeddings
        still catch up in the background via `on_change`). Bigger change sets wake
        the background worker instead of delaying the search.
        """
        out: dict[str, Any] = {
            "checked": False,
            "updated": 0,
            "deleted": 0,
            "background": False,
            "skipped": "",
        }
        if not config.live_reindex_enabled() or self._stop_flag:
            out["skipped"] = "disabled"
            return out
        if not self.initial_ready.is_set():
            out["skipped"] = "not_ready"
            return out
        now = time.monotonic()
        with self._live_lock:
            if now - self._last_live_check < config.live_reindex_cooldown():
                out["skipped"] = "cooldown"
                return out
            self._last_live_check = now
        if not self._scan_lock.acquire(blocking=False):
            out["skipped"] = "busy"
            return out
        changed_done = False
        try:
            out["checked"] = True
            self._ignore.refresh()
            changed_paths = _git_status_changed(
                self.root, config.live_reindex_timeout_ms() / 1000.0
            )
            if changed_paths is None:
                out["skipped"] = "no_git"
                return out
            if not changed_paths:
                return out
            existing = self.store.get_files_meta()
            pending: list[tuple[str, bool]] = []
            seen: set[str] = set()
            for raw_rel in changed_paths:
                rel = raw_rel.replace("\\", "/")
                if (
                    not rel
                    or rel in seen
                    or Path(rel).is_absolute()
                    or ".." in Path(rel).parts
                ):
                    continue
                seen.add(rel)
                full = self.root / rel
                try:
                    st = full.stat() if full.is_file() else None
                except OSError:
                    st = None
                if (
                    st is None
                    or not _rel_allowed(rel)
                    or self._ignore.ignored(rel)
                    or st.st_size <= 0
                    or st.st_size > config.MAX_FILE_BYTES
                ):
                    if rel in existing:
                        pending.append((rel, False))
                    continue
                meta = existing.get(rel)
                if (
                    meta is not None
                    and meta[0] == st.st_mtime_ns
                    and meta[1] == st.st_size
                ):
                    continue
                pending.append((rel, True))
            if not pending:
                return out
            if len(pending) > config.live_reindex_max_sync_files():
                self.trigger()
                out["background"] = True
                return out
            for rel, exists in pending:
                if not exists:
                    self.store.delete_paths([rel])
                    out["deleted"] += 1
                    changed_done = True
                    continue
                status = self._apply_file(rel)
                if status == "updated":
                    out["updated"] += 1
                    changed_done = True
                elif status == "deleted":
                    out["deleted"] += 1
                    changed_done = True
            if changed_done:
                self.store.meta_set("last_scan_finished_at", str(time.time()))
        finally:
            self._scan_lock.release()
        if changed_done and self._on_change is not None:
            try:
                self._on_change()
            except Exception:  # noqa: BLE001 - embedding wake must never kill search
                pass
        return out

    def _list_files(self) -> list[str]:
        return list_indexable_files(self.root, self._ignore)

    def _run_scan(self, paths: list[str] | None, force: bool) -> None:
        self._set(phase="scanning", total=0, done=0, current="", started_at=time.time(), finished_at=None, last_error=None)
        prefixes = self._resolve_scope(paths) if paths else None
        if prefixes == []:
            self._set(phase="idle", finished_at=time.time())
            return
        current = [rel for rel in self._list_files() if self._in_scope(rel, prefixes)]
        existing = self.store.get_files_meta()
        current_set = set(current)

        changed: list[str] = []
        for rel in current:
            try:
                st = (self.root / rel).stat()
            except OSError:
                continue
            meta = existing.get(rel)
            if force or meta is None or meta[0] != st.st_mtime_ns or meta[1] != st.st_size:
                changed.append(rel)

        # Anything previously indexed in scope that is no longer listed: deleted, ignored,
        # too large, or otherwise filtered out.
        removed = sorted(
            rel for rel in existing if rel not in current_set and self._in_scope(rel, prefixes)
        )

        total = len(changed) + len(removed)
        done = 0
        self._set(phase="indexing", total=total, done=0)
        if removed:
            self.store.delete_paths(removed)
            done += len(removed)
            self._set(done=done)

        for rel in changed:
            self._set(current=rel)
            self._apply_file(rel)
            done += 1
            self._set(done=done)

        self.store.meta_set("last_scan_finished_at", str(time.time()))
        try:
            self.store.rerank_cache_prune()
        except Exception:  # noqa: BLE001 - cache maintenance must not fail indexing
            pass
        self._set(phase="idle", current="", finished_at=time.time())
