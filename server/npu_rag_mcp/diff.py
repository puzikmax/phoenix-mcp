"""Workspace change summary: git status / diff and disk-vs-index drift."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from . import config, ignore
from .chunker import extract_terms
from .indexer import _rel_allowed, list_indexable_files

DEFAULT_DIFF_MATCHES = 10
MAX_DIFF_MATCHES = 50
LINE_MAX_CHARS = 200


def _run_git(root: Path, args: list[str], timeout: float = 20.0) -> bytes | None:
    if not (root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(root)] + args,
            capture_output=True,
            timeout=timeout,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _rules(root: Path) -> ignore.IgnoreRules:
    rules = ignore.IgnoreRules(root)
    rules.refresh()
    return rules


def _git_status_label(code: str) -> str:
    if code == "??":
        return "untracked"
    if "D" in code:
        return "deleted"
    if "A" in code:
        return "added"
    if "R" in code:
        return "renamed"
    if "C" in code:
        return "copied"
    if "M" in code or "T" in code:
        return "modified"
    return "changed"


def _diff_status_label(code: str) -> str:
    c = (code or "?")[:1].upper()
    return {
        "A": "added",
        "D": "deleted",
        "M": "modified",
        "T": "modified",
        "R": "renamed",
        "C": "copied",
    }.get(c, "changed")


def _dedupe(items: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for it in items:
        rel = str(it.get("path") or "")
        if not rel or rel in seen:
            continue
        seen.add(rel)
        out.append(it)
    return sorted(out, key=lambda it: it["path"])


def git_worktree_changes(root: Path) -> list[dict[str, str]] | None:
    """Git working-tree changes (tracked + untracked), or None without git."""
    raw = _run_git(
        root,
        [
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
            "--no-renames",
            "--ignore-submodules=all",
        ],
    )
    if raw is None:
        return None
    rules = _rules(root)
    out: list[dict[str, str]] = []
    for rec in raw.split(b"\0"):
        if len(rec) < 4 or rec[2:3] != b" ":
            continue
        code = rec[:2].decode("ascii", errors="replace")
        if code == "!!":
            continue
        rel = rec[3:].decode("utf-8", errors="replace").replace("\\", "/")
        if not rel or not _rel_allowed(rel) or rules.ignored(rel):
            continue
        out.append({"path": rel, "status": _git_status_label(code)})
    return _dedupe(out)


def git_diff_changes(root: Path, base: str) -> list[dict[str, str]] | None:
    """Files changed between git `base` and the working tree, plus untracked."""
    raw = _run_git(
        root, ["diff", "--name-status", "-z", "--no-renames", base, "--"]
    )
    if raw is None:
        return None
    rules = _rules(root)
    parts = [p for p in raw.split(b"\0") if p]
    out: list[dict[str, str]] = []
    i = 0
    while i < len(parts):
        code = parts[i].decode("ascii", errors="replace").strip()
        if i + 1 >= len(parts):
            break
        first = parts[i + 1].decode("utf-8", errors="replace").replace("\\", "/")
        if code[:1] in ("R", "C") and i + 2 < len(parts):
            rel = parts[i + 2].decode("utf-8", errors="replace").replace("\\", "/")
            i += 3
        else:
            rel = first
            i += 2
        if not rel or not _rel_allowed(rel) or rules.ignored(rel):
            continue
        out.append({"path": rel, "status": _diff_status_label(code)})
    untracked_raw = _run_git(
        root, ["ls-files", "--others", "--exclude-standard", "-z"]
    )
    if untracked_raw:
        seen = {it["path"] for it in out}
        for raw_path in untracked_raw.split(b"\0"):
            if not raw_path:
                continue
            rel = raw_path.decode("utf-8", errors="replace").replace("\\", "/")
            if (
                not rel
                or rel in seen
                or not _rel_allowed(rel)
                or rules.ignored(rel)
            ):
                continue
            seen.add(rel)
            out.append({"path": rel, "status": "untracked"})
    return _dedupe(out)


def index_changes(root: Path, store: Any) -> list[dict[str, str]]:
    """Files whose on-disk state differs from what the index has (or vice versa)."""
    existing = store.get_files_meta()
    current = list_indexable_files(root)
    current_set = set(current)
    out: list[dict[str, str]] = []
    for rel in current:
        try:
            st = (root / rel).stat()
        except OSError:
            continue
        meta = existing.get(rel)
        if meta is None:
            out.append({"path": rel, "status": "new"})
        elif meta[0] != st.st_mtime_ns or meta[1] != st.st_size:
            out.append({"path": rel, "status": "modified"})
    for rel in sorted(existing):
        if rel not in current_set:
            out.append({"path": rel, "status": "deleted"})
    return sorted(out, key=lambda it: it["path"])


def search_changed_lines(
    root: Path,
    changed: list[dict[str, str]],
    query: str,
    *,
    k: int = DEFAULT_DIFF_MATCHES,
) -> list[dict[str, Any]]:
    """Case-insensitive line search restricted to changed files on disk."""
    terms = [t.lower() for t in extract_terms(query)]
    if not terms:
        return []
    matches: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in changed:
        rel = str(item.get("path") or "")
        if not rel or rel in seen:
            continue
        seen.add(rel)
        full = root / rel
        try:
            if not full.is_file():
                continue
            st = full.stat()
            if st.st_size <= 0 or st.st_size > config.MAX_FILE_BYTES:
                continue
            data = full.read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:8192]:
            continue
        text = data.decode("utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            low = line.lower()
            hits = sum(1 for t in terms if t in low)
            if hits <= 0:
                continue
            clean = " ".join(line.split())
            if len(clean) > LINE_MAX_CHARS:
                clean = clean[: LINE_MAX_CHARS - 1] + "…"
            matches.append(
                {"path": rel, "line": lineno, "text": clean, "score": hits}
            )
    matches.sort(
        key=lambda m: (-int(m["score"]), str(m["path"]), int(m["line"]))
    )
    return matches[: max(1, int(k))]


def format_diff(
    *,
    mode: str,
    base: str | None,
    git_items: list[dict[str, str]] | None,
    index_items: list[dict[str, str]] | None,
    notes: list[str] | None = None,
    query: str | None = None,
    matches: list[dict[str, Any]] | None = None,
) -> str:
    selected: dict[str, dict[str, str]] = {}
    if mode in ("all", "git") and git_items is not None:
        for it in git_items:
            selected.setdefault(it["path"], it)
    if mode in ("all", "index") and index_items is not None:
        for it in index_items:
            selected.setdefault(it["path"], it)
    if mode == "git":
        label = f"git diff vs {base}" if base else "git working tree"
        header = f"rag_diff: {len(git_items or [])} changed path(s) · {label}"
    elif mode == "index":
        header = (
            f"rag_diff: {len(index_items or [])} path(s) not indexed · disk vs index"
        )
    else:
        git_count = "n/a" if git_items is None else str(len(git_items))
        header = (
            f"rag_diff: {len(selected)} changed path(s) · git: {git_count} · "
            f"not indexed: {len(index_items or [])}"
        )
    lines = [header]
    for note in notes or []:
        lines.append(f"note: {note}")
    if mode in ("all", "git") and git_items is not None:
        title = f"git diff vs {base}" if base else "git working tree vs HEAD"
        lines.append(f"{title}:")
        if git_items:
            for it in sorted(git_items, key=lambda x: x["path"]):
                lines.append(f"  {it['status']:<9} {it['path']}")
        else:
            lines.append("  (clean)")
    if mode in ("all", "index") and index_items is not None:
        lines.append("not indexed (disk vs index):")
        if index_items:
            for it in sorted(index_items, key=lambda x: x["path"]):
                lines.append(f"  {it['status']:<9} {it['path']}")
        else:
            lines.append("  (index up to date)")
    if query is not None:
        lines.append(f'query "{query}" in changed files:')
        if not selected:
            lines.append("  (no changed files to search)")
        elif not matches:
            lines.append("  (no matching lines)")
        else:
            for m in matches or []:
                lines.append(f"  {m['path']}:{m['line']}: {m['text']}")
    return "\n".join(lines)
