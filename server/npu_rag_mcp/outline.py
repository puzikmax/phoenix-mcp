"""File-level symbol outline (cheap map before rag_read). Stdlib only."""

from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any, Iterable

from . import config
from .chunker import language_for, outline_symbols

DEFAULT_OUTLINE_FILES = 20
MAX_OUTLINE_FILES = 100
DEFAULT_OUTLINE_SYMBOLS = 120
MAX_OUTLINE_SYMBOLS = 500
MAX_OUTLINE_BYTES = config.MAX_FILE_BYTES


def select_files(files: Iterable[str], glob: str | None = None) -> list[str]:
    """Normalize, dedupe and sort workspace-relative paths, then apply fnmatch."""
    out = sorted({str(p).replace("\\", "/") for p in files if str(p).strip()})
    if glob:
        out = [p for p in out if fnmatch.fnmatch(p, glob)]
    return out


def outline_file(
    full: Path,
    rel: str,
    *,
    max_symbols: int = DEFAULT_OUTLINE_SYMBOLS,
) -> dict[str, Any]:
    """Build an outline entry for one file; binary/oversized files are skipped."""
    entry: dict[str, Any] = {
        "path": rel,
        "lines": 0,
        "bytes": 0,
        "symbols": [],
        "total_symbols": 0,
    }
    try:
        st = full.stat()
    except OSError as exc:
        entry["skipped"] = f"unreadable ({type(exc).__name__})"
        return entry
    entry["bytes"] = int(st.st_size)
    if st.st_size > MAX_OUTLINE_BYTES:
        entry["skipped"] = f"too large ({st.st_size} bytes > {MAX_OUTLINE_BYTES})"
        return entry
    try:
        data = full.read_bytes()
    except OSError as exc:
        entry["skipped"] = f"unreadable ({type(exc).__name__})"
        return entry
    if b"\x00" in data[:8192]:
        entry["skipped"] = "binary"
        return entry
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    lang = language_for(rel)
    syms = outline_symbols(text, lang)
    cap = max(1, min(MAX_OUTLINE_SYMBOLS, int(max_symbols)))
    entry.update(
        {
            "lines": len(lines),
            "lang": lang,
            "symbols": syms[:cap],
            "total_symbols": len(syms),
        }
    )
    return entry


def format_outline(
    entries: list[dict[str, Any]],
    notes: list[str] | None = None,
) -> str:
    total_syms = sum(len(e.get("symbols") or []) for e in entries)
    lines = [f"rag_outline: {len(entries)} file(s) · {total_syms} symbol(s)"]
    for note in notes or []:
        lines.append(f"note: {note}")
    if not entries:
        lines.append(
            "no files to outline (the index may be empty; pass path=<file|dir> "
            "or build the index with rag_index)"
        )
        return "\n".join(lines)
    for e in entries:
        lines.append("")
        skipped = e.get("skipped")
        if skipped:
            lines.append(f"{e['path']} (skipped: {skipped})")
            continue
        symbols = e.get("symbols") or []
        total = int(e.get("total_symbols") or len(symbols))
        extra = f" of {total}" if total > len(symbols) else ""
        lines.append(
            f"{e['path']} · {int(e.get('lines') or 0)} lines · "
            f"{len(symbols)}{extra} symbol(s)"
        )
        if not symbols:
            lines.append("  (no symbols detected)")
            continue
        for sym in symbols:
            start = int(sym.get("line") or 0)
            end = int(sym.get("end_line") or start)
            rng = f"{start}-{end}" if end > start else str(start)
            text = str(sym.get("text") or "")
            suffix = f"  ·  {text}" if text else ""
            lines.append(f"  L{rng}  {sym.get('symbol')}{suffix}")
    return "\n".join(lines)
